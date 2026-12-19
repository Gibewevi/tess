//! Post-traitement HDR (T1.4) : exposition automatique par histogramme, mode manuel, tone mapping AgX et
//! écriture de l'image finale (`post.output`) dans la cible de présentation.
//!
//! Passes déclarées dans le graphe, dans l'ordre :
//! 1. [`PASS_HISTOGRAM`] (compute) — histogrammes log2 de la luminance de `scene.color` : posemètre pondéré
//!    (centre, surface/ciel/espace d'après `scene.depth`) et comptage brut (hautes lumières) ;
//! 2. [`PASS_EXPOSURE`] (compute, 1 groupe) — moyenne filtrée par percentiles, protection des hautes
//!    lumières, EV100 cible, adaptation ;
//! 3. [`PASS_TONEMAP`] (plein écran) — exposition, AgX, encodage vers la cible importée.
//!
//! L'état d'exposition (EV100 courant) vit dans un buffer GPU persistant possédé par la feature : il survit
//! d'une image à l'autre mais pas à une reconstruction du graphe (redimensionnement), où il repart du premier
//! calcul sans adaptation.
pub mod agx;
pub mod exposure;

pub use agx::AgxLook;

use std::{
    cell::{Cell, RefCell},
    sync::{mpsc, Arc, Mutex},
};
use tess_render::{
    ExposureMode, FrameUniforms, GraphBuilder, PassContext, PassKind, RenderFeature,
    ResolvedResource, ResourceId, TextureDesc,
};

/// Nom de la passe d'histogramme.
pub const PASS_HISTOGRAM: &str = "post.histogram";
/// Nom de la passe d'exposition.
pub const PASS_EXPOSURE: &str = "post.exposure";
/// Nom de la passe de tone mapping.
pub const PASS_TONEMAP: &str = "post.tonemap";
/// Ressource partagée lue (`docs/rendering.md`).
pub const SCENE_COLOR: &str = "scene.color";
/// Profondeur reverse-Z lue par le posemètre (0 = ciel/espace).
pub const SCENE_DEPTH: &str = "scene.depth";

const HISTOGRAM_WORKGROUP: u32 = 16;
const STATE_SIZE: u64 = std::mem::size_of::<GpuExposureState>() as u64;
const READBACK_SLOTS: usize = 3;

/// Réglages modifiables à chaud (panneau egui). Le mode et la compensation viennent de
/// `FrameContext::exposure`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PostSettings {
    pub look: AgxLook,
    /// Vitesse d'adaptation (1/s) quand la scène s'éclaire.
    pub speed_up: f32,
    /// Vitesse d'adaptation (1/s) quand la scène s'assombrit.
    pub speed_down: f32,
    /// Fraction cumulée basse ignorée (pixels les plus sombres).
    pub low_fraction: f32,
    /// Fraction cumulée haute conservée (au-delà : hautes lumières ignorées).
    pub high_fraction: f32,
    /// Plage de l'histogramme, en log2 de luminance (cd/m² dans les unités de scène).
    pub min_log2: f32,
    pub max_log2: f32,
    /// Écart type de la pondération centrale, en demi-hauteurs d'image.
    pub centre_sigma: f32,
    /// Poids minimal loin du centre (1 = mesure uniforme).
    pub centre_edge_weight: f32,
    /// Poids des pixels de ciel (atmosphère) au-dessus du seuil spatial.
    pub sky_weight: f32,
    /// Seuil (log2 cd/m²) sous lequel un pixel de ciel est du fond spatial, exclu du posemètre.
    pub space_floor_log2: f32,
    /// Fraction de l'image la plus lumineuse protégée de la saturation (0 = protection coupée).
    pub highlight_fraction: f32,
    /// Exposition maximale de ces hautes lumières, en EV au-dessus du gris moyen 0,18.
    pub highlight_max_ev: f32,
    /// Éclaircissement appliqué au posemètre (calibrage de l'éclat par défaut, en EV).
    pub meter_bias_ev: f32,
}

impl Default for PostSettings {
    fn default() -> Self {
        Self {
            look: AgxLook::Base,
            speed_up: 1.5,
            speed_down: 0.75,
            low_fraction: 0.10,
            high_fraction: 0.95,
            min_log2: -12.0,
            max_log2: 18.0,
            centre_sigma: 0.6,
            centre_edge_weight: 0.25,
            sky_weight: 0.5,
            space_floor_log2: 5.0,
            highlight_fraction: 0.005,
            highlight_max_ev: 4.0,
            meter_bias_ev: 1.5,
        }
    }
}

/// Dernière mesure d'exposition relue du GPU (2 à 3 images de retard).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExposureReadout {
    pub frame_index: u64,
    pub ev100: f32,
    pub target_ev100: f32,
    /// Moyenne géométrique filtrée de la luminance de scène.
    pub average_luminance: f32,
    /// Facteur appliqué à la radiance avant AgX.
    pub exposure: f32,
    /// Pixels non noirs comptés dans l'histogramme.
    pub pixel_count: u32,
    /// EV100 proposé par le posemètre pondéré (biais compris, avant compensation).
    pub meter_ev100: f32,
    /// EV100 minimal imposé par la protection des hautes lumières (`None` : pas de contrainte).
    pub highlight_ev100: Option<f32>,
}

#[derive(Default)]
struct ControlState {
    settings: PostSettings,
    readout: Option<ExposureReadout>,
}

/// Poignée partagée entre la feature et l'interface : réglages en entrée, mesure en sortie.
#[derive(Clone, Default)]
pub struct PostControls(Arc<Mutex<ControlState>>);

impl PostControls {
    pub fn settings(&self) -> PostSettings {
        self.lock().settings
    }

    pub fn set_settings(&self, settings: PostSettings) {
        self.lock().settings = settings;
    }

    pub fn readout(&self) -> Option<ExposureReadout> {
        self.lock().readout
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, ControlState> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// Paramètres uniformes communs aux trois passes (96 octets, std140).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct PostParams {
    size: [u32; 2],
    min_log2: f32,
    log2_range: f32,
    low_fraction: f32,
    high_fraction: f32,
    dt: f32,
    speed_up: f32,
    speed_down: f32,
    mode: u32,
    manual_ev100: f32,
    compensation_ev: f32,
    look: u32,
    target_is_srgb: u32,
    centre_sigma: f32,
    centre_edge_weight: f32,
    sky_weight: f32,
    space_floor_log2: f32,
    highlight_fraction: f32,
    highlight_max_ev: f32,
    meter_bias_ev: f32,
    _pad: [u32; 3],
}

/// Miroir de `ExposureState` (WGSL).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuExposureState {
    ev100: f32,
    target_ev100: f32,
    average_log2_luminance: f32,
    exposure: f32,
    valid: u32,
    pixel_count: u32,
    meter_ev100: f32,
    highlight_ev100: f32,
}

type MapReceiver = mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>;

enum SlotState {
    Free,
    Copied(u64),
    Mapping(u64, MapReceiver),
}

struct ReadbackSlot {
    buffer: wgpu::Buffer,
    state: SlotState,
}

/// Configuration de la cible de sortie (`post.output`).
#[derive(Clone, Copy, Debug)]
pub struct PostTarget {
    /// Nom de la texture importée par l'hôte (`"surface"` dans le viewer).
    pub name: &'static str,
    pub width: u32,
    pub height: u32,
    pub format: wgpu::TextureFormat,
}

/// Feature de post-traitement : lit `scene.color` (Rgba16Float, `TEXTURE_BINDING`) et écrit la cible importée.
pub struct PostProcess {
    target: PostTarget,
    controls: PostControls,
    scene_id: Cell<Option<ResourceId>>,
    depth_id: Cell<Option<ResourceId>>,
    target_id: Cell<Option<ResourceId>>,
    params_buffer: wgpu::Buffer,
    histogram_buffer: wgpu::Buffer,
    state_buffer: wgpu::Buffer,
    compute_layout: wgpu::BindGroupLayout,
    histogram_pipeline: wgpu::ComputePipeline,
    exposure_pipeline: wgpu::ComputePipeline,
    tonemap_layout: wgpu::BindGroupLayout,
    tonemap_pipeline: wgpu::RenderPipeline,
    readback: RefCell<Vec<ReadbackSlot>>,
}

fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<PostParams>() as u64),
        },
        count: None,
    }
}

fn storage_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    read_only: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn texture_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

/// Vue d'une texture résolue, empruntée au tableau de ressources (et non au contexte entier).
fn texture_view<'a>(
    resources: &'a [ResolvedResource<'a>],
    id: ResourceId,
) -> &'a wgpu::TextureView {
    match resources.get(id.0) {
        Some(ResolvedResource::Texture(view)) => view,
        _ => panic!("texture {id:?} non résolue"),
    }
}

fn create_buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

impl PostProcess {
    pub fn new(device: &wgpu::Device, target: PostTarget, controls: PostControls) -> Self {
        let compute = wgpu::ShaderStages::COMPUTE;
        let fragment = wgpu::ShaderStages::FRAGMENT;
        let compute_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post-exposure-layout"),
            entries: &[
                uniform_entry(0, compute),
                storage_entry(1, compute, false),
                storage_entry(2, compute, false),
                texture_entry(3, compute),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: compute,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let compute_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("post-exposure-pipeline-layout"),
                bind_group_layouts: &[Some(&compute_layout)],
                immediate_size: 0,
            });
        let exposure_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("post-exposure-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/exposure.wgsl").into()),
        });
        let compute_pipeline = |label: &str, entry_point: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&compute_pipeline_layout),
                module: &exposure_shader,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let histogram_pipeline = compute_pipeline("post-histogram-pipeline", "histogram_main");
        let exposure_pipeline = compute_pipeline("post-exposure-pipeline", "exposure_main");

        // Groupe 0 identique à celui du graphe (FrameUniforms), comme DebugPresent.
        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post-frame-layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE,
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
        let tonemap_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post-tonemap-layout"),
            entries: &[
                uniform_entry(0, fragment),
                storage_entry(1, fragment, true),
                texture_entry(2, fragment),
            ],
        });
        let tonemap_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("post-tonemap-pipeline-layout"),
                bind_group_layouts: &[Some(&frame_layout), Some(&tonemap_layout)],
                immediate_size: 0,
            });
        let tonemap_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("post-tonemap-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/tonemap.wgsl").into()),
        });
        let targets = [Some(wgpu::ColorTargetState {
            format: target.format,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let tonemap_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("post-tonemap-pipeline"),
            layout: Some(&tonemap_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &tonemap_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &tonemap_shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &targets,
            }),
            multiview_mask: None,
            cache: None,
        });

        let params_buffer = create_buffer(
            device,
            "post-params",
            std::mem::size_of::<PostParams>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let histogram_buffer = create_buffer(
            device,
            "post-histogram",
            (exposure::HISTOGRAM_BINS * 2 * 4) as u64,
            wgpu::BufferUsages::STORAGE,
        );
        // wgpu initialise les buffers à zéro : `valid = 0` force la première mesure sans adaptation.
        let state_buffer = create_buffer(
            device,
            "post-exposure-state",
            STATE_SIZE,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let readback = (0..READBACK_SLOTS)
            .map(|_| ReadbackSlot {
                buffer: create_buffer(
                    device,
                    "post-exposure-readback",
                    STATE_SIZE,
                    wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                ),
                state: SlotState::Free,
            })
            .collect();

        Self {
            target,
            controls,
            scene_id: Cell::new(None),
            depth_id: Cell::new(None),
            target_id: Cell::new(None),
            params_buffer,
            histogram_buffer,
            state_buffer,
            compute_layout,
            histogram_pipeline,
            exposure_pipeline,
            tonemap_layout,
            tonemap_pipeline,
            readback: RefCell::new(readback),
        }
    }

    pub fn controls(&self) -> &PostControls {
        &self.controls
    }

    fn params(&self, context: &PassContext<'_, '_>) -> PostParams {
        let settings = self.controls.settings();
        let (mode, manual_ev100, compensation_ev) = match context.frame.exposure {
            ExposureMode::Auto { compensation_ev } => (0, 0.0, compensation_ev),
            ExposureMode::Manual { ev100 } => (1, ev100, 0.0),
        };
        PostParams {
            size: [self.target.width, self.target.height],
            min_log2: settings.min_log2,
            log2_range: (settings.max_log2 - settings.min_log2).max(1.0),
            low_fraction: settings.low_fraction.clamp(0.0, 1.0),
            high_fraction: settings.high_fraction.clamp(0.0, 1.0),
            dt: context.frame.dt,
            speed_up: settings.speed_up.max(0.0),
            speed_down: settings.speed_down.max(0.0),
            mode,
            manual_ev100,
            compensation_ev,
            look: settings.look as u32,
            target_is_srgb: u32::from(self.target.format.is_srgb()),
            centre_sigma: settings.centre_sigma.max(1e-3),
            centre_edge_weight: settings.centre_edge_weight.clamp(0.0, 1.0),
            sky_weight: settings.sky_weight.clamp(0.0, 1.0),
            space_floor_log2: settings.space_floor_log2,
            highlight_fraction: settings.highlight_fraction.clamp(0.0, 1.0),
            highlight_max_ev: settings.highlight_max_ev,
            meter_bias_ev: settings.meter_bias_ev,
            _pad: [0; 3],
        }
    }

    fn scene_view<'a>(&self, resources: &'a [ResolvedResource<'a>]) -> &'a wgpu::TextureView {
        texture_view(
            resources,
            self.scene_id.get().expect("scene.color déclarée"),
        )
    }

    fn compute_bind_group(&self, context: &PassContext<'_, '_>) -> wgpu::BindGroup {
        context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("post-exposure-bind-group"),
                layout: &self.compute_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.params_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.histogram_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.state_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(
                            self.scene_view(context.resources),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(texture_view(
                            context.resources,
                            self.depth_id.get().expect("scene.depth déclarée"),
                        )),
                    },
                ],
            })
    }

    fn encode_histogram(&self, context: &mut PassContext<'_, '_>) {
        // Écrit une seule fois par image : les trois passes lisent les mêmes paramètres.
        let params = self.params(context);
        context
            .queue
            .write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(&params));
        let bind_group = self.compute_bind_group(context);
        let mut pass = context
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(PASS_HISTOGRAM),
                timestamp_writes: None,
            });
        pass.set_pipeline(&self.histogram_pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(
            self.target.width.div_ceil(HISTOGRAM_WORKGROUP),
            self.target.height.div_ceil(HISTOGRAM_WORKGROUP),
            1,
        );
    }

    fn encode_exposure(&self, context: &mut PassContext<'_, '_>) {
        let bind_group = self.compute_bind_group(context);
        {
            let mut pass = context
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(PASS_EXPOSURE),
                    timestamp_writes: None,
                });
            pass.set_pipeline(&self.exposure_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        self.update_readback(context);
    }

    /// Relecture asynchrone de l'état d'exposition : copie dans un tampon libre, mapping lancé à l'image
    /// suivante (la copie est alors soumise), lecture dès que le mapping aboutit.
    fn update_readback(&self, context: &mut PassContext<'_, '_>) {
        let frame_index = context.frame.frame_index;
        let mut slots = self.readback.borrow_mut();
        for slot in slots.iter_mut() {
            if let SlotState::Copied(copied) = slot.state {
                if copied < frame_index {
                    let (sender, receiver) = mpsc::channel();
                    slot.buffer
                        .slice(..)
                        .map_async(wgpu::MapMode::Read, move |result| {
                            let _ = sender.send(result);
                        });
                    slot.state = SlotState::Mapping(copied, receiver);
                }
            }
        }
        let _ = context.device.poll(wgpu::PollType::Poll);
        let mut latest: Option<ExposureReadout> = None;
        for slot in slots.iter_mut() {
            let SlotState::Mapping(copied, receiver) = &slot.state else {
                continue;
            };
            let copied = *copied;
            match receiver.try_recv() {
                Ok(Ok(())) => {
                    let state = slot
                        .buffer
                        .slice(..)
                        .get_mapped_range()
                        .ok()
                        .map(|mapped| *bytemuck::from_bytes::<GpuExposureState>(&mapped));
                    slot.buffer.unmap();
                    slot.state = SlotState::Free;
                    if let Some(state) = state.filter(|state| state.valid != 0) {
                        if latest.is_none_or(|readout| readout.frame_index < copied) {
                            latest = Some(ExposureReadout {
                                frame_index: copied,
                                ev100: state.ev100,
                                target_ev100: state.target_ev100,
                                average_luminance: state.average_log2_luminance.exp2(),
                                exposure: state.exposure,
                                pixel_count: state.pixel_count,
                                meter_ev100: state.meter_ev100,
                                highlight_ev100: (state.highlight_ev100 > exposure::NO_EV * 0.5)
                                    .then_some(state.highlight_ev100),
                            });
                        }
                    }
                }
                Ok(Err(_)) | Err(mpsc::TryRecvError::Disconnected) => slot.state = SlotState::Free,
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
        if let Some(latest) = latest {
            let mut controls = self.controls.lock();
            if controls
                .readout
                .is_none_or(|readout| readout.frame_index < latest.frame_index)
            {
                controls.readout = Some(latest);
            }
        }
        if let Some(slot) = slots
            .iter_mut()
            .find(|slot| matches!(slot.state, SlotState::Free))
        {
            context.encoder.copy_buffer_to_buffer(
                &self.state_buffer,
                0,
                &slot.buffer,
                0,
                STATE_SIZE,
            );
            slot.state = SlotState::Copied(frame_index);
        }
    }

    fn encode_tonemap(&self, context: &mut PassContext<'_, '_>) {
        let resources = context.resources;
        let target = texture_view(resources, self.target_id.get().expect("cible déclarée"));
        let bind_group = context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("post-tonemap-bind-group"),
                layout: &self.tonemap_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.params_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.state_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(
                            self.scene_view(context.resources),
                        ),
                    },
                ],
            });
        let attachments = [Some(wgpu::RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })];
        let mut pass = context
            .encoder
            .begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(PASS_TONEMAP),
                color_attachments: &attachments,
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        pass.set_pipeline(&self.tonemap_pipeline);
        pass.set_bind_group(0, context.frame_uniforms, &[]);
        pass.set_bind_group(1, &bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

impl RenderFeature for PostProcess {
    fn name(&self) -> &'static str {
        "post"
    }

    fn declare(&self, graph: &mut GraphBuilder) {
        let scene = graph.shared(SCENE_COLOR);
        let depth = graph.shared(SCENE_DEPTH);
        let target = graph.import_texture(
            self.target.name,
            TextureDesc::new(
                self.target.width,
                self.target.height,
                self.target.format,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            ),
        );
        self.scene_id.set(Some(scene));
        self.depth_id.set(Some(depth));
        self.target_id.set(Some(target));
        let histogram = graph.add_pass(PASS_HISTOGRAM, PassKind::Compute, false);
        graph.read(histogram, scene);
        graph.read(histogram, depth);
        // L'histogramme et l'état sont des buffers persistants hors graphe : dépendances explicites.
        let exposure = graph.add_pass(PASS_EXPOSURE, PassKind::Compute, false);
        graph.depends_on(exposure, histogram);
        let tonemap = graph.add_pass(PASS_TONEMAP, PassKind::Render, false);
        graph.read(tonemap, scene);
        graph.write(tonemap, target);
        graph.depends_on(tonemap, exposure);
    }

    fn execute(&self, context: &mut PassContext<'_, '_>) {
        match context.pass_name {
            PASS_HISTOGRAM => self.encode_histogram(context),
            PASS_EXPOSURE => self.encode_exposure(context),
            PASS_TONEMAP => self.encode_tonemap(context),
            other => unreachable!("passe post inconnue : {other}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_struct_sizes_match_wgsl() {
        assert_eq!(std::mem::size_of::<PostParams>(), 96);
        assert_eq!(std::mem::size_of::<GpuExposureState>(), 32);
    }

    fn normalize(source: &str) -> String {
        source.replace("\r\n", "\n")
    }

    #[test]
    fn tonemap_shader_embeds_frame_wgsl_verbatim() {
        let frame = normalize(include_str!("../../render/src/shaders/frame.wgsl"));
        let tonemap = normalize(include_str!("shaders/tonemap.wgsl"));
        assert!(
            tonemap.starts_with(frame.trim_end()),
            "tonemap.wgsl doit commencer par une copie exacte de frame.wgsl"
        );
    }

    #[test]
    fn shaders_share_struct_declarations() {
        let exposure = normalize(include_str!("shaders/exposure.wgsl"));
        let tonemap = normalize(include_str!("shaders/tonemap.wgsl"));
        for name in ["struct PostParams", "struct ExposureState"] {
            let block = |source: &str| {
                let start = source.find(name).expect("struct présente");
                let end = start + source[start..].find("};").expect("fin de struct");
                source[start..end].to_owned()
            };
            assert_eq!(block(&exposure), block(&tonemap), "{name} divergente");
        }
    }

    #[test]
    fn controls_round_trip() {
        let controls = PostControls::default();
        assert_eq!(controls.settings(), PostSettings::default());
        assert!(controls.readout().is_none());
        let settings = PostSettings {
            look: AgxLook::Punchy,
            ..PostSettings::default()
        };
        controls.clone().set_settings(settings);
        assert_eq!(controls.settings().look, AgxLook::Punchy);
    }
}
