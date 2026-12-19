//! `PlanetFeature` : passes GPU `planet.generate` (compute, seulement quand le relief change),
//! `planet.lod_select` (compute), `planet.gbuffer` (raster indirect) et `planet.debug_view` (compute, vues de
//! debug → `scene.color`).
use crate::cube::{TILE_QUADS, TILE_VERTICES};
use crate::gpu_terrain::{bounds_bytes, PlanetUniforms, TerrainGpu};
use crate::terrain::Terrain;
use crate::{PlanetStats, SharedPlanetControls};
use glam::DVec3;
use std::cell::{Cell, RefCell};
use std::sync::mpsc;
use std::sync::Arc;
use tess_render::{
    FrameUniforms, GraphBuilder, PassContext, PassKind, RenderFeature, ResolvedResource,
    ResourceId, TextureDesc,
};
use wgpu::util::DeviceExt;

const FRAME_WGSL: &str = include_str!("../../render/src/shaders/frame.wgsl");
const COMMON_WGSL: &str = include_str!("shaders/common.wgsl");
const LOD_SELECT_WGSL: &str = include_str!("shaders/lod_select.wgsli");
const TERRAIN_WGSL: &str = include_str!("shaders/terrain.wgsli");
const DEBUG_VIEW_WGSL: &str = include_str!("shaders/debug_view.wgsli");

/// Capacité de la file de nœuds (multiple de 4).
const NODE_CAPACITY: u32 = 32_768;
/// Capacité de la liste de tuiles dessinées.
const TILE_CAPACITY: u32 = 16_384;
/// En-tête de la file : 8 compteurs + 24 compteurs par niveau.
const QUEUE_HEADER_BYTES: u64 = 128;
/// Deux jeux d'arguments `DrawIndexedIndirectArgs` : liste fine (octet 0) et liste morphée (octet 32).
const DRAW_ARGS_BYTES: u64 = 64;
const COARSE_DRAW_OFFSET: u64 = 32;
const STAGING_BYTES: u64 = QUEUE_HEADER_BYTES + DRAW_ARGS_BYTES;
const STAGING_SLOTS: usize = 3;

pub const PASS_GENERATE: &str = "planet.generate";
pub const PASS_LOD_SELECT: &str = "planet.lod_select";
pub const PASS_GBUFFER: &str = "planet.gbuffer";
pub const PASS_DEBUG_VIEW: &str = "planet.debug_view";

/// Source WGSL complète d'une passe : `frame.wgsl` + `common.wgsl` + passe.
pub fn shader_source(pass: &str) -> String {
    let body = match pass {
        PASS_LOD_SELECT => LOD_SELECT_WGSL,
        PASS_GBUFFER => TERRAIN_WGSL,
        PASS_DEBUG_VIEW => DEBUG_VIEW_WGSL,
        _ => panic!("passe inconnue {pass}"),
    };
    format!("{FRAME_WGSL}\n{COMMON_WGSL}\n{body}")
}

#[derive(Clone, Copy)]
struct Ids {
    albedo: ResourceId,
    normal: ResourceId,
    material: ResourceId,
    depth: ResourceId,
    debug: ResourceId,
    color: ResourceId,
}

enum SlotState {
    Idle,
    Copied,
    Mapping(mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>),
}

struct StagingSlot {
    buffer: wgpu::Buffer,
    state: SlotState,
}

/// Ce qui a servi à remplir la cubemap (régénérée si l'un change).
#[derive(Clone)]
struct GeneratedKey {
    terrain: Arc<Terrain>,
    height_scale_m: f32,
    flat_ocean: bool,
}

impl PartialEq for GeneratedKey {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.terrain, &other.terrain)
            && self.height_scale_m == other.height_scale_m
            && self.flat_ocean == other.flat_ocean
    }
}

struct Runtime {
    frozen_camera: Option<DVec3>,
    /// Relief courant et relief déjà présent dans la cubemap.
    current: Option<GeneratedKey>,
    generated: Option<GeneratedKey>,
    staging: Vec<StagingSlot>,
}

pub struct PlanetFeature {
    controls: SharedPlanetControls,
    width: u32,
    height: u32,
    ids: Cell<Option<Ids>>,
    /// Résultat de `update_uniforms` (passe `planet.generate`) pour `planet.lod_select`.
    reselect: Cell<(bool, u32)>,
    runtime: RefCell<Runtime>,
    uniforms: wgpu::Buffer,
    queue_buffer: wgpu::Buffer,
    draw_args: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    init_pipeline: wgpu::ComputePipeline,
    prepare_pipeline: wgpu::ComputePipeline,
    select_pipeline: wgpu::ComputePipeline,
    terrain_pipeline: wgpu::RenderPipeline,
    debug_pipeline: wgpu::ComputePipeline,
    debug_layout: wgpu::BindGroupLayout,
    setup_bind_group: wgpu::BindGroup,
    select_bind_group: wgpu::BindGroup,
    /// Liste fine puis liste morphée.
    terrain_bind_groups: [wgpu::BindGroup; 2],
    dispatch_args: wgpu::Buffer,
    terrain_gpu: TerrainGpu,
}

fn buffer_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    ty: wgpu::BufferBindingType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_rw(binding: u32) -> wgpu::BindGroupLayoutEntry {
    buffer_entry(
        binding,
        wgpu::ShaderStages::COMPUTE,
        wgpu::BufferBindingType::Storage { read_only: false },
    )
}

fn texture_entry(binding: u32, sample_type: wgpu::TextureSampleType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

/// Indices d'une tuile 65×65 (pas 1), suivis de ceux de la grille paire 33×33 (pas 2) utilisée par les tuiles
/// entièrement morphées. Diagonale (i, j)–(i+1, j+1) partout (cohérente avec le morphing), triangles CCW vus de
/// l'extérieur (le repère de face cubemap est indirect).
fn tile_indices() -> Vec<u16> {
    let mut indices = Vec::with_capacity((TILE_QUADS * TILE_QUADS * 6 * 5 / 4) as usize);
    for step in [1, 2] {
        for j in (0..TILE_QUADS).step_by(step) {
            for i in (0..TILE_QUADS).step_by(step) {
                let s = step as u32;
                let v = |di: u32, dj: u32| ((j + dj * s) * TILE_VERTICES + i + di * s) as u16;
                indices.extend_from_slice(&[v(0, 0), v(1, 1), v(1, 0), v(0, 0), v(0, 1), v(1, 1)]);
            }
        }
    }
    indices
}

fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn resolve<'r>(resources: &'r [ResolvedResource<'r>], id: ResourceId) -> &'r wgpu::TextureView {
    match resources.get(id.0) {
        Some(ResolvedResource::Texture(view)) => view,
        _ => panic!("texture planète non résolue"),
    }
}

fn split_f64(v: DVec3) -> ([f32; 4], [f32; 4]) {
    let high = v.as_vec3();
    let low = (v - high.as_dvec3()).as_vec3();
    ([high.x, high.y, high.z, 0.0], [low.x, low.y, low.z, 0.0])
}

impl PlanetFeature {
    pub fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        controls: SharedPlanetControls,
    ) -> Self {
        let compute = wgpu::ShaderStages::COMPUTE;
        let all = wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE;
        // Même descripteur que le layout du graphe (compatible par valeur, comme DebugPresent).
        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("planet-frame-layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: all,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(
                        std::mem::size_of::<FrameUniforms>() as u64
                    ),
                },
                count: None,
            }],
        });
        let uniform_entry = buffer_entry(0, all, wgpu::BufferBindingType::Uniform);
        let setup_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("planet-lod-setup-layout"),
            entries: &[uniform_entry, storage_rw(1), storage_rw(3), storage_rw(4)],
        });
        let height_entry = |binding, visibility| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            count: None,
        };
        let select_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("planet-lod-select-layout"),
            entries: &[
                uniform_entry,
                storage_rw(1),
                storage_rw(2),
                storage_rw(3),
                buffer_entry(
                    5,
                    compute,
                    wgpu::BufferBindingType::Storage { read_only: true },
                ),
                height_entry(6, compute),
            ],
        });
        let fragment = wgpu::ShaderStages::FRAGMENT;
        let terrain_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("planet-terrain-layout"),
            entries: &[
                uniform_entry,
                buffer_entry(
                    1,
                    wgpu::ShaderStages::VERTEX,
                    wgpu::BufferBindingType::Storage { read_only: true },
                ),
                height_entry(2, wgpu::ShaderStages::VERTEX_FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: fragment,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: fragment,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let float = wgpu::TextureSampleType::Float { filterable: false };
        let debug_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("planet-debug-view-layout"),
            entries: &[
                uniform_entry,
                texture_entry(1, float),
                texture_entry(2, float),
                texture_entry(3, float),
                texture_entry(4, wgpu::TextureSampleType::Depth),
                texture_entry(5, float),
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: compute,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = |label: &str, layout: &wgpu::BindGroupLayout| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(&frame_layout), Some(layout)],
                immediate_size: 0,
            })
        };
        let module = |label: &str, pass: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(shader_source(pass).into()),
            })
        };
        let lod_module = module("planet-lod-select", PASS_LOD_SELECT);
        let compute_pipeline = |label: &str,
                                layout: &wgpu::PipelineLayout,
                                shader: &wgpu::ShaderModule,
                                entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                module: shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let setup_pl = pipeline_layout("planet-lod-setup", &setup_layout);
        let select_pl = pipeline_layout("planet-lod-select", &select_layout);
        let init_pipeline = compute_pipeline("planet-lod-init", &setup_pl, &lod_module, "init");
        let prepare_pipeline =
            compute_pipeline("planet-lod-prepare", &setup_pl, &lod_module, "prepare");
        let select_pipeline =
            compute_pipeline("planet-lod-select", &select_pl, &lod_module, "select_nodes");
        let debug_module = module("planet-debug-view", PASS_DEBUG_VIEW);
        let debug_pl = pipeline_layout("planet-debug-view", &debug_layout);
        let debug_pipeline =
            compute_pipeline("planet-debug-view", &debug_pl, &debug_module, "main");

        let terrain_module = module("planet-terrain", PASS_GBUFFER);
        let terrain_pl = pipeline_layout("planet-terrain", &terrain_layout);
        let target = |format| {
            Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })
        };
        let targets = [
            target(wgpu::TextureFormat::Rgba8UnormSrgb),
            target(wgpu::TextureFormat::Rgba16Float),
            target(wgpu::TextureFormat::Rgba8Unorm),
            target(wgpu::TextureFormat::Rgba16Float),
        ];
        let terrain_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("planet-terrain"),
            layout: Some(&terrain_pl),
            vertex: wgpu::VertexState {
                module: &terrain_module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &terrain_module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &targets,
            }),
            multiview_mask: None,
            cache: None,
        });

        let storage = wgpu::BufferUsages::STORAGE;
        let uniforms = tess_gpu::create_buffer(
            device,
            "planet-uniforms",
            std::mem::size_of::<PlanetUniforms>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let queue_buffer = tess_gpu::create_buffer(
            device,
            "planet-node-queue",
            QUEUE_HEADER_BYTES + u64::from(NODE_CAPACITY) * 16,
            storage | wgpu::BufferUsages::COPY_SRC,
        );
        let tiles = tess_gpu::create_buffer(
            device,
            "planet-tiles",
            u64::from(TILE_CAPACITY) * 32,
            storage,
        );
        let draw_args = tess_gpu::create_buffer(
            device,
            "planet-draw-args",
            DRAW_ARGS_BYTES,
            storage | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_SRC,
        );
        let dispatch_args = tess_gpu::create_buffer(
            device,
            "planet-dispatch-args",
            16,
            storage | wgpu::BufferUsages::INDIRECT,
        );
        let height_bounds = tess_gpu::create_buffer(
            device,
            "planet-height-bounds",
            bounds_bytes(),
            storage | wgpu::BufferUsages::COPY_DST,
        );
        let terrain_gpu = TerrainGpu::new(device, &uniforms, &height_bounds);
        let fields_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("planet-fields"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let indices = tile_indices();
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("planet-tile-indices"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let staging = (0..STAGING_SLOTS)
            .map(|_| StagingSlot {
                buffer: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("planet-stats-readback"),
                    size: STAGING_BYTES,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                state: SlotState::Idle,
            })
            .collect();

        let setup_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("planet-lod-setup"),
            layout: &setup_layout,
            entries: &[
                entry(0, &uniforms),
                entry(1, &queue_buffer),
                entry(3, &draw_args),
                entry(4, &dispatch_args),
            ],
        });
        let select_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("planet-lod-select"),
            layout: &select_layout,
            entries: &[
                entry(0, &uniforms),
                entry(1, &queue_buffer),
                entry(2, &tiles),
                entry(3, &draw_args),
                entry(5, &height_bounds),
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&terrain_gpu.height_view),
                },
            ],
        });
        let list_bytes = u64::from(TILE_CAPACITY) * 16;
        let terrain_bind_groups = [0, list_bytes].map(|offset| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("planet-terrain"),
                layout: &terrain_layout,
                entries: &[
                    entry(0, &uniforms),
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &tiles,
                            offset,
                            size: wgpu::BufferSize::new(list_bytes),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&terrain_gpu.height_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&terrain_gpu.fields_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(&fields_sampler),
                    },
                ],
            })
        });

        Self {
            controls,
            width,
            height,
            ids: Cell::new(None),
            reselect: Cell::new((true, 0)),
            runtime: RefCell::new(Runtime {
                frozen_camera: None,
                current: None,
                generated: None,
                staging,
            }),
            uniforms,
            queue_buffer,
            draw_args,
            index_buffer,
            init_pipeline,
            prepare_pipeline,
            select_pipeline,
            terrain_pipeline,
            debug_pipeline,
            debug_layout,
            setup_bind_group,
            select_bind_group,
            terrain_bind_groups,
            dispatch_args,
            terrain_gpu,
        }
    }
}

impl PlanetFeature {
    /// Met à jour les uniformes (et le relief CPU si besoin) ; renvoie `true` si la sélection doit être
    /// recalculée, et le niveau LOD maximal.
    fn update_uniforms(&self, context: &PassContext<'_, '_>) -> (bool, u32) {
        let mut controls = self.controls.lock().expect("contrôles planète");
        let terrain = controls.current_terrain();
        let settings = controls.settings.clone();
        let params = settings.lod_params();
        let height_scale_m = settings.height_scale_m();
        let camera = context.frame.camera.position;
        let mut runtime = self.runtime.borrow_mut();
        let lod_camera = if settings.freeze_lod {
            *runtime.frozen_camera.get_or_insert(camera)
        } else {
            runtime.frozen_camera = None;
            camera
        };
        runtime.current = Some(GeneratedKey {
            terrain: terrain.clone(),
            height_scale_m: height_scale_m as f32,
            flat_ocean: settings.flat_ocean,
        });
        drop(runtime);
        // Sphère occultante : point le plus bas affiché (mer plate : le niveau 0).
        let lowest = if settings.flat_ocean {
            0.0
        } else {
            f64::from(terrain.min_height_frac()) * height_scale_m
        };
        let (high, low) = split_f64(lod_camera);
        let mut palette = [[0.0f32; 4]; 8];
        for (out, color) in palette.iter_mut().zip(settings.palette) {
            *out = [color[0], color[1], color[2], 1.0];
        }
        let uniforms = PlanetUniforms {
            lod_camera_high: high,
            lod_camera_low: low,
            palette,
            radius_m: params.radius_m as f32,
            height_scale_m: height_scale_m.max(1e-3) as f32,
            occluder_radius_m: (params.radius_m + lowest.min(0.0) - 1.0) as f32,
            lod_factor: params.lod_factor as f32,
            morph_ratio: params.morph_ratio as f32,
            max_level: params.max_level,
            node_capacity: NODE_CAPACITY,
            tile_capacity: TILE_CAPACITY,
            _reserved: 0,
            hill_seed: terrain.hill_seed,
            flat_ocean: u32::from(settings.flat_ocean),
            eval_count: 0,
        };
        context
            .queue
            .write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&uniforms));
        let mut ground =
            f64::from(terrain.height_frac(camera.normalize().as_vec3())) * height_scale_m;
        if settings.flat_ocean {
            ground = ground.max(0.0);
        }
        controls.stats.camera_altitude_m = camera.length() - params.radius_m - ground;
        (!settings.freeze_lod, params.max_level)
    }

    /// Remplit la cubemap d'altitude, les champs et la table des bornes si le relief a changé.
    fn execute_generate(&self, context: &mut PassContext<'_, '_>) {
        let (reselect, max_level) = self.update_uniforms(context);
        self.reselect.set((reselect, max_level));
        let mut runtime = self.runtime.borrow_mut();
        if runtime.generated == runtime.current {
            return;
        }
        let Some(current) = runtime.current.clone() else {
            return;
        };
        if runtime
            .generated
            .as_ref()
            .is_none_or(|g| !Arc::ptr_eq(&g.terrain, &current.terrain))
        {
            self.terrain_gpu.upload(context.queue, &current.terrain);
        }
        self.terrain_gpu.encode_generate(context.encoder);
        runtime.generated = Some(current);
    }

    /// Lecture asynchrone des compteurs de sélection (aucune attente GPU).
    fn poll_readback(&self, encoder: &mut wgpu::CommandEncoder, copy: bool) {
        let mut runtime = self.runtime.borrow_mut();
        let mut copied = !copy;
        for slot in &mut runtime.staging {
            match &slot.state {
                SlotState::Copied => {
                    // La copie a été soumise avec l'image précédente : on peut mapper.
                    let (sender, receiver) = mpsc::channel();
                    slot.buffer
                        .slice(..)
                        .map_async(wgpu::MapMode::Read, move |result| {
                            let _ = sender.send(result);
                        });
                    slot.state = SlotState::Mapping(receiver);
                }
                SlotState::Mapping(receiver) => match receiver.try_recv() {
                    Ok(Ok(())) => {
                        let stats = slot
                            .buffer
                            .slice(..)
                            .get_mapped_range()
                            .ok()
                            .map(|mapped| decode_stats(bytemuck::cast_slice(&mapped)));
                        slot.buffer.unmap();
                        slot.state = SlotState::Idle;
                        if let Some(stats) = stats {
                            let mut controls = self.controls.lock().expect("contrôles planète");
                            let altitude = controls.stats.camera_altitude_m;
                            let generation = controls.stats.generation;
                            controls.stats = PlanetStats {
                                camera_altitude_m: altitude,
                                generation,
                                ..stats
                            };
                        }
                    }
                    Ok(Err(_)) | Err(mpsc::TryRecvError::Disconnected) => {
                        slot.state = SlotState::Idle;
                    }
                    Err(mpsc::TryRecvError::Empty) => {}
                },
                SlotState::Idle if !copied => {
                    encoder.copy_buffer_to_buffer(
                        &self.queue_buffer,
                        0,
                        &slot.buffer,
                        0,
                        QUEUE_HEADER_BYTES,
                    );
                    encoder.copy_buffer_to_buffer(
                        &self.draw_args,
                        0,
                        &slot.buffer,
                        QUEUE_HEADER_BYTES,
                        DRAW_ARGS_BYTES,
                    );
                    slot.state = SlotState::Copied;
                    copied = true;
                }
                SlotState::Idle => {}
            }
        }
    }

    fn execute_lod_select(&self, context: &mut PassContext<'_, '_>) {
        let (reselect, max_level) = self.reselect.get();
        if reselect {
            let mut pass = context
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(PASS_LOD_SELECT),
                    timestamp_writes: None,
                });
            pass.set_bind_group(0, context.frame_uniforms, &[]);
            pass.set_pipeline(&self.init_pipeline);
            pass.set_bind_group(1, &self.setup_bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
            for _ in 0..=max_level {
                pass.set_pipeline(&self.select_pipeline);
                pass.set_bind_group(1, &self.select_bind_group, &[]);
                pass.dispatch_workgroups_indirect(&self.dispatch_args, 0);
                pass.set_pipeline(&self.prepare_pipeline);
                pass.set_bind_group(1, &self.setup_bind_group, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
        }
        self.poll_readback(context.encoder, reselect);
    }

    fn execute_gbuffer(&self, context: &mut PassContext<'_, '_>, ids: Ids) {
        let resources = context.resources;
        let view = |id| resolve(resources, id);
        let color = |view| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })
        };
        let attachments = [
            color(view(ids.albedo)),
            color(view(ids.normal)),
            color(view(ids.material)),
            color(view(ids.debug)),
        ];
        let depth = view(ids.depth);
        let mut pass = context
            .encoder
            .begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(PASS_GBUFFER),
                color_attachments: &attachments,
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        pass.set_pipeline(&self.terrain_pipeline);
        pass.set_bind_group(0, context.frame_uniforms, &[]);
        pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint16);
        for (bind_group, offset) in self.terrain_bind_groups.iter().zip([0, COARSE_DRAW_OFFSET]) {
            pass.set_bind_group(1, bind_group, &[]);
            pass.draw_indexed_indirect(&self.draw_args, offset);
        }
    }

    fn execute_debug_view(&self, context: &mut PassContext<'_, '_>, ids: Ids) {
        let resources = context.resources;
        let view = |id| resolve(resources, id);
        let texture = |binding, id| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view(id)),
        };
        let bind_group = context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(PASS_DEBUG_VIEW),
                layout: &self.debug_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniforms.as_entire_binding(),
                    },
                    texture(1, ids.albedo),
                    texture(2, ids.normal),
                    texture(3, ids.material),
                    texture(4, ids.depth),
                    texture(5, ids.debug),
                    texture(6, ids.color),
                ],
            });
        let mut pass = context
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(PASS_DEBUG_VIEW),
                timestamp_writes: None,
            });
        pass.set_pipeline(&self.debug_pipeline);
        pass.set_bind_group(0, context.frame_uniforms, &[]);
        pass.set_bind_group(1, &bind_group, &[]);
        pass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
    }
}

fn decode_stats(words: &[u32]) -> PlanetStats {
    let drawn_per_level = words[8..32].to_vec();
    let area_fraction = drawn_per_level
        .iter()
        .enumerate()
        .map(|(level, &n)| f64::from(n) / (6.0 * 4f64.powi(level as i32)))
        .sum();
    PlanetStats {
        tested: words[6],
        culled_frustum: words[4],
        culled_horizon: words[5],
        overflow: words[3],
        drawn: words[33] + words[41],
        drawn_morphed: words[41],
        drawn_per_level,
        area_fraction,
        camera_altitude_m: 0.0,
        generation: None,
    }
}

impl RenderFeature for PlanetFeature {
    fn name(&self) -> &'static str {
        "planet"
    }

    fn declare(&self, graph: &mut GraphBuilder) {
        let target = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let desc = |format| TextureDesc::new(self.width, self.height, format, target);
        let generate = graph.add_pass(PASS_GENERATE, PassKind::Compute, false);
        let lod = graph.add_pass(PASS_LOD_SELECT, PassKind::Compute, false);
        graph.depends_on(lod, generate);
        let albedo =
            graph.create_shared("gbuffer.albedo", desc(wgpu::TextureFormat::Rgba8UnormSrgb));
        let normal = graph.create_shared("gbuffer.normal", desc(wgpu::TextureFormat::Rgba16Float));
        let material =
            graph.create_shared("gbuffer.material", desc(wgpu::TextureFormat::Rgba8Unorm));
        let depth = graph.create_shared("scene.depth", desc(wgpu::TextureFormat::Depth32Float));
        // Cible privée : altitude, niveau, morphing, liseré de tuile (vues Altitude / Lod).
        let debug = graph.transient_texture(desc(wgpu::TextureFormat::Rgba16Float));
        let gbuffer = graph.add_pass(PASS_GBUFFER, PassKind::Render, false);
        for resource in [albedo, normal, material, depth, debug] {
            graph.write(gbuffer, resource);
        }
        graph.depends_on(gbuffer, lod);
        graph.depends_on(gbuffer, generate);
        let color = graph.shared("scene.color");
        let debug_view = graph.add_pass(PASS_DEBUG_VIEW, PassKind::Compute, false);
        for resource in [albedo, normal, material, depth, debug] {
            graph.read(debug_view, resource);
        }
        graph.write(debug_view, color);
        self.ids.set(Some(Ids {
            albedo,
            normal,
            material,
            depth,
            debug,
            color,
        }));
    }

    fn execute(&self, context: &mut PassContext<'_, '_>) {
        let ids = self.ids.get().expect("ressources planète déclarées");
        match context.pass_name {
            PASS_GENERATE => self.execute_generate(context),
            PASS_LOD_SELECT => self.execute_lod_select(context),
            PASS_GBUFFER => self.execute_gbuffer(context, ids),
            PASS_DEBUG_VIEW => self.execute_debug_view(context, ids),
            other => panic!("passe planète inconnue {other}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniforms_layout_matches_wgsl() {
        assert_eq!(std::mem::size_of::<PlanetUniforms>(), 208);
    }

    #[test]
    fn composed_shaders_validate_with_naga() {
        let sources = [PASS_LOD_SELECT, PASS_GBUFFER, PASS_DEBUG_VIEW]
            .map(|pass| (pass, shader_source(pass)))
            .into_iter()
            .chain([
                ("generate", crate::gpu_terrain::generation_source(false)),
                ("reduce", crate::gpu_terrain::generation_source(true)),
            ]);
        for (pass, source) in sources {
            let module = naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string_with_path(&source, pass)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string_with_path(&source, pass)));
        }
    }

    #[test]
    fn wgsl_constants_mirror_rust() {
        let lod = shader_source(PASS_LOD_SELECT);
        assert!(lod.contains(&format!(
            "const TABLE_LEVEL: u32 = {}u; // miroir de bounds.rs",
            crate::bounds::TABLE_LEVEL
        )));
        assert!(lod.contains(&format!(
            "const MIN_CULL_LEVEL: u32 = {}u;",
            crate::lod::MIN_CULL_LEVEL
        )));
        assert!(lod.contains(&format!(
            "const CAP_ANGLE_MARGIN: f32 = {:e};",
            crate::lod::CAP_ANGLE_MARGIN
        )));
        let reduce = crate::gpu_terrain::generation_source(true);
        assert!(reduce.contains(&format!(
            "const TABLE_LEVEL: u32 = {}u;",
            crate::bounds::TABLE_LEVEL
        )));
        use crate::terrain as t;
        let generate = crate::gpu_terrain::generation_source(false);
        for (name, value) in [
            ("BEACH_WIDTH", t::BEACH_WIDTH),
            ("BEACH_HEIGHT", t::BEACH_HEIGHT),
            ("STEP_WIDTH", t::STEP_WIDTH),
            ("STEP_HEIGHT", t::STEP_HEIGHT),
            ("RELIEF_FADE", t::RELIEF_FADE),
            ("SHELF_RAMP", t::SHELF_RAMP),
            ("SHELF_DEPTH", t::SHELF_DEPTH),
            ("SHELF_WIDTH", t::SHELF_WIDTH),
            ("DROP_WIDTH", t::DROP_WIDTH),
            ("HILL_HEIGHT", t::HILL_HEIGHT),
            ("HILL_FREQUENCY", t::HILL_FREQUENCY),
            ("LUMP_AMOUNT", t::LUMP_AMOUNT),
            ("LUMP_FREQUENCY", t::LUMP_FREQUENCY),
        ] {
            let line = format!("const {name}: f32 = {value:?};");
            assert!(generate.contains(&line), "{line} absent du WGSL");
        }
        for (name, value) in [
            ("STRUCTURE_CELLS", t::STRUCTURE_CELLS),
            ("APRON", t::APRON),
            ("STRUCTURE_SIDE", t::STRUCTURE_SIDE),
        ] {
            let line = format!("const {name}: u32 = {value}u;");
            assert!(generate.contains(&line), "{line} absent du WGSL");
        }
    }

    #[test]
    fn tile_indices_cover_grid() {
        let indices = tile_indices();
        assert_eq!(indices.len(), 24_576 + 6_144);
        assert!(indices[24_576..].iter().all(|i| {
            let (x, y) = (u32::from(*i) % TILE_VERTICES, u32::from(*i) / TILE_VERTICES);
            x % 2 == 0 && y % 2 == 0
        }));
        assert_eq!(
            u32::from(*indices.iter().max().expect("indices")),
            TILE_VERTICES * TILE_VERTICES - 1
        );
    }
}
