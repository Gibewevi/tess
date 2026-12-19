//! Ressources GPU du relief : grille de structure (upload CPU), cubemap d'altitude R32F 6 × 2049², champs de
//! surface Rgba16F 6 × 1025², table des bornes par réduction ; passes compute de `shaders/generate.wgsli` et
//! `shaders/reduce.wgsli`. Partagé par `PlanetFeature` et les tests CPU = GPU.
use crate::bounds::{table_len, TABLE_LEVEL};
use crate::terrain::{Terrain, CHANNELS, STRUCTURE_SIDE};

const COMMON_WGSL: &str = include_str!("shaders/common.wgsl");
const GENERATE_WGSL: &str = include_str!("shaders/generate.wgsli");
const REDUCE_WGSL: &str = include_str!("shaders/reduce.wgsli");

/// Texels par côté de face de la cubemap d'altitude (cellules 2048, coins alignés).
pub const HEIGHT_SIDE: u32 = 2049;
/// Texels par côté de face des champs de surface.
pub const FIELDS_SIDE: u32 = 1025;
/// Capacité du tampon d'évaluation ponctuelle (tests).
pub const EVAL_CAPACITY: u32 = 4096;

/// Uniformes planète (miroir de `PlanetUniforms` dans `common.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PlanetUniforms {
    pub lod_camera_high: [f32; 4],
    pub lod_camera_low: [f32; 4],
    pub palette: [[f32; 4]; 8],
    pub radius_m: f32,
    pub height_scale_m: f32,
    pub occluder_radius_m: f32,
    pub lod_factor: f32,
    pub morph_ratio: f32,
    pub max_level: u32,
    pub node_capacity: u32,
    pub tile_capacity: u32,
    pub _reserved: u32,
    pub hill_seed: u32,
    pub flat_ocean: u32,
    pub eval_count: u32,
}

/// Source WGSL d'une passe compute de génération (`common.wgsl` + corps).
pub fn generation_source(reduce: bool) -> String {
    format!(
        "{COMMON_WGSL}\n{}",
        if reduce { REDUCE_WGSL } else { GENERATE_WGSL }
    )
}

pub struct TerrainGpu {
    pub height_view: wgpu::TextureView,
    pub fields_view: wgpu::TextureView,
    structure: wgpu::Buffer,
    pub eval_dirs: wgpu::Buffer,
    pub eval_out: wgpu::Buffer,
    gen_bind_group: wgpu::BindGroup,
    reduce_bind_group: wgpu::BindGroup,
    height_pipeline: wgpu::ComputePipeline,
    fields_pipeline: wgpu::ComputePipeline,
    eval_pipeline: wgpu::ComputePipeline,
    leaves_pipeline: wgpu::ComputePipeline,
    parents_pipeline: wgpu::ComputePipeline,
}

fn layout_entry(binding: u32, ty: wgpu::BindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty,
        count: None,
    }
}

fn buffer_type(ty: wgpu::BufferBindingType) -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty,
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

fn storage_texture(format: wgpu::TextureFormat) -> wgpu::BindingType {
    wgpu::BindingType::StorageTexture {
        access: wgpu::StorageTextureAccess::WriteOnly,
        format,
        view_dimension: wgpu::TextureViewDimension::D2Array,
    }
}

fn cube_texture(
    device: &wgpu::Device,
    label: &str,
    side: u32,
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: side,
            height: side,
            depth_or_array_layers: 6,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

fn array_view(texture: &wgpu::Texture) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

fn entry(binding: u32, resource: wgpu::BindingResource<'_>) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource }
}

impl TerrainGpu {
    /// `uniforms` : tampon `PlanetUniforms` ; `bounds` : table des bornes (`table_len()` × 8 octets).
    pub fn new(device: &wgpu::Device, uniforms: &wgpu::Buffer, bounds: &wgpu::Buffer) -> Self {
        let height = cube_texture(
            device,
            "planet-height",
            HEIGHT_SIDE,
            wgpu::TextureFormat::R32Float,
        );
        let fields = cube_texture(
            device,
            "planet-fields",
            FIELDS_SIDE,
            wgpu::TextureFormat::Rgba16Float,
        );
        let height_view = array_view(&height);
        let fields_view = array_view(&fields);
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let structure = tess_gpu::create_buffer(
            device,
            "planet-structure",
            (6 * STRUCTURE_SIDE as usize * STRUCTURE_SIDE as usize * CHANNELS * 4) as u64,
            storage,
        );
        let eval_dirs = tess_gpu::create_buffer(
            device,
            "planet-eval-dirs",
            u64::from(EVAL_CAPACITY) * 16,
            storage,
        );
        let eval_out = tess_gpu::create_buffer(
            device,
            "planet-eval-out",
            u64::from(EVAL_CAPACITY) * 4,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let uniform = buffer_type(wgpu::BufferBindingType::Uniform);
        let read = buffer_type(wgpu::BufferBindingType::Storage { read_only: true });
        let read_write = buffer_type(wgpu::BufferBindingType::Storage { read_only: false });
        let gen_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("planet-generate-layout"),
            entries: &[
                layout_entry(0, uniform),
                layout_entry(1, read),
                layout_entry(2, storage_texture(wgpu::TextureFormat::R32Float)),
                layout_entry(3, storage_texture(wgpu::TextureFormat::Rgba16Float)),
                layout_entry(4, read),
                layout_entry(5, read_write),
            ],
        });
        let reduce_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("planet-reduce-layout"),
            entries: &[
                layout_entry(0, uniform),
                layout_entry(
                    1,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                ),
                layout_entry(2, read_write),
            ],
        });
        let gen_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("planet-generate"),
            layout: &gen_layout,
            entries: &[
                entry(0, uniforms.as_entire_binding()),
                entry(1, structure.as_entire_binding()),
                entry(2, wgpu::BindingResource::TextureView(&height_view)),
                entry(3, wgpu::BindingResource::TextureView(&fields_view)),
                entry(4, eval_dirs.as_entire_binding()),
                entry(5, eval_out.as_entire_binding()),
            ],
        });
        let reduce_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("planet-reduce"),
            layout: &reduce_layout,
            entries: &[
                entry(0, uniforms.as_entire_binding()),
                entry(1, wgpu::BindingResource::TextureView(&height_view)),
                entry(2, bounds.as_entire_binding()),
            ],
        });
        let pipeline = |label: &str, layout: &wgpu::BindGroupLayout, reduce: bool, entry: &str| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(generation_source(reduce).into()),
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[None, Some(layout)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self {
            height_pipeline: pipeline("planet-gen-height", &gen_layout, false, "gen_height"),
            fields_pipeline: pipeline("planet-gen-fields", &gen_layout, false, "gen_fields"),
            eval_pipeline: pipeline("planet-eval", &gen_layout, false, "eval_points"),
            leaves_pipeline: pipeline(
                "planet-reduce-leaves",
                &reduce_layout,
                true,
                "reduce_leaves",
            ),
            parents_pipeline: pipeline(
                "planet-reduce-parents",
                &reduce_layout,
                true,
                "reduce_parents",
            ),
            height_view,
            fields_view,
            structure,
            eval_dirs,
            eval_out,
            gen_bind_group,
            reduce_bind_group,
        }
    }

    /// Envoie la grille de structure du relief CPU.
    pub fn upload(&self, queue: &wgpu::Queue, terrain: &Terrain) {
        queue.write_buffer(
            &self.structure,
            0,
            bytemuck::cast_slice(terrain.structure()),
        );
    }

    /// Cubemap d'altitude, champs de surface puis table des bornes (uniformes à jour requis).
    pub fn encode_generate(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("planet.generate"),
            timestamp_writes: None,
        });
        pass.set_bind_group(1, &self.gen_bind_group, &[]);
        pass.set_pipeline(&self.height_pipeline);
        let groups = HEIGHT_SIDE.div_ceil(8);
        pass.dispatch_workgroups(groups, groups, 6);
        pass.set_pipeline(&self.fields_pipeline);
        let groups = FIELDS_SIDE.div_ceil(8);
        pass.dispatch_workgroups(groups, groups, 6);
        pass.set_bind_group(1, &self.reduce_bind_group, &[]);
        pass.set_pipeline(&self.leaves_pipeline);
        let leaves = 6u32 << (2 * TABLE_LEVEL);
        pass.dispatch_workgroups(leaves.div_ceil(64), 1, 1);
        pass.set_pipeline(&self.parents_pipeline);
        pass.dispatch_workgroups(1, 1, 1);
    }

    /// Évalue `terrain_height` (fraction de R) aux directions de `eval_dirs` (`eval_count` dans les uniformes).
    pub fn encode_eval(&self, encoder: &mut wgpu::CommandEncoder, count: u32) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("planet.eval"),
            timestamp_writes: None,
        });
        pass.set_bind_group(1, &self.gen_bind_group, &[]);
        pass.set_pipeline(&self.eval_pipeline);
        pass.dispatch_workgroups(count.div_ceil(64), 1, 1);
    }
}

/// Taille du tampon de la table des bornes (octets).
pub fn bounds_bytes() -> u64 {
    (table_len() * 8) as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terrain::TerrainParams;
    use glam::Vec3;
    use std::time::Instant;

    struct Gpu {
        device: wgpu::Device,
        queue: wgpu::Queue,
    }

    fn gpu() -> Option<Gpu> {
        if std::env::var("TESS_SKIP_GPU").is_ok_and(|value| value == "1") {
            return None;
        }
        let backends = match std::env::var("TESS_BACKEND")
            .unwrap_or_default()
            .to_lowercase()
            .as_str()
        {
            "vulkan" => wgpu::Backends::VULKAN,
            "dx12" => wgpu::Backends::DX12,
            _ => wgpu::Backends::VULKAN | wgpu::Backends::DX12,
        };
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = backends;
        let instance = wgpu::Instance::new(descriptor);
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .ok()?;
        if adapter.get_info().device_type == wgpu::DeviceType::Cpu {
            return None;
        }
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()?;
        Some(Gpu { device, queue })
    }

    fn read_buffer(gpu: &Gpu, source: &wgpu::Buffer, bytes: u64) -> Vec<f32> {
        let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eval-readback"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(source, 0, &staging, 0, bytes);
        gpu.queue.submit([encoder.finish()]);
        let (sender, receiver) = std::sync::mpsc::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = sender.send(r);
        });
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        receiver.recv().expect("map").expect("map_async");
        let mapped = staging.slice(..).get_mapped_range().expect("plage mappée");
        bytemuck::cast_slice::<u8, f32>(&mapped).to_vec()
    }

    /// CPU (`Terrain::height_frac`) = GPU (`terrain_height`) sur 1 000 directions, et durée de génération
    /// (`cargo test -p tess-planet gpu_ -- --nocapture`).
    #[test]
    fn gpu_height_matches_cpu_and_generation_is_fast() {
        let Some(gpu) = gpu() else {
            eprintln!("pas de GPU : test ignoré");
            return;
        };
        for seed in [1u64, 2, 3] {
            let start = Instant::now();
            let terrain = Terrain::generate(TerrainParams {
                seed,
                ..TerrainParams::default()
            });
            let cpu_ms = start.elapsed().as_secs_f64() * 1e3;
            let uniforms_buffer = tess_gpu::create_buffer(
                &gpu.device,
                "uniforms",
                std::mem::size_of::<PlanetUniforms>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            );
            let bounds = tess_gpu::create_buffer(
                &gpu.device,
                "bounds",
                bounds_bytes(),
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            );
            let terrain_gpu = TerrainGpu::new(&gpu.device, &uniforms_buffer, &bounds);
            let mut state = seed * 977 + 13;
            let dirs: Vec<Vec3> = std::iter::repeat_with(|| {
                let mut next = || tess_core::pcg32(&mut state) as f32 / u32::MAX as f32 * 2.0 - 1.0;
                Vec3::new(next(), next(), next())
            })
            .filter(|v| v.length_squared() > 1e-3 && v.length_squared() <= 1.0)
            .map(Vec3::normalize)
            .take(1000)
            .collect();
            let uniforms = PlanetUniforms {
                lod_camera_high: [0.0; 4],
                lod_camera_low: [0.0; 4],
                palette: [[0.0; 4]; 8],
                radius_m: 100_000.0,
                height_scale_m: 100_000.0,
                occluder_radius_m: 100_000.0,
                lod_factor: 6.0,
                morph_ratio: 0.3,
                max_level: 12,
                node_capacity: 0,
                tile_capacity: 0,
                _reserved: 0,
                hill_seed: terrain.hill_seed,
                flat_ocean: 1,
                eval_count: dirs.len() as u32,
            };
            gpu.queue
                .write_buffer(&uniforms_buffer, 0, bytemuck::bytes_of(&uniforms));
            let packed: Vec<[f32; 4]> = dirs.iter().map(|d| [d.x, d.y, d.z, 0.0]).collect();
            gpu.queue
                .write_buffer(&terrain_gpu.eval_dirs, 0, bytemuck::cast_slice(&packed));
            // Première génération : compilation des pipelines et préchauffage ; la seconde est mesurée.
            for pass in 0..2 {
                let start = Instant::now();
                terrain_gpu.upload(&gpu.queue, &terrain);
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                terrain_gpu.encode_generate(&mut encoder);
                gpu.queue.submit([encoder.finish()]);
                gpu.device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .expect("poll");
                if pass == 1 {
                    println!(
                        "seed {seed}: CPU {cpu_ms:.0} ms ({:?}), upload + GPU {:.1} ms",
                        terrain.stats.phases_ms,
                        start.elapsed().as_secs_f64() * 1e3
                    );
                }
            }
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            terrain_gpu.encode_eval(&mut encoder, dirs.len() as u32);
            gpu.queue.submit([encoder.finish()]);
            let out = read_buffer(&gpu, &terrain_gpu.eval_out, dirs.len() as u64 * 4);
            let worst = dirs
                .iter()
                .zip(&out)
                .map(|(d, g)| (terrain.height_frac(*d) - g).abs())
                .fold(0.0f32, f32::max);
            println!("seed {seed}: écart CPU/GPU max {worst:e} R");
            // ≤ 0,5 m à R = 100 km.
            assert!(worst <= 5e-6, "écart CPU/GPU {worst} R");
            // Bornes GPU cohérentes : niveau 0 couvre la mer plate (≥ −marge) et les sommets.
            let table = read_buffer(&gpu, &bounds, 48);
            let lo = table.chunks(2).map(|b| b[0]).fold(f32::MAX, f32::min);
            let hi = table.chunks(2).map(|b| b[1]).fold(f32::MIN, f32::max);
            assert!((-1.0..=0.0).contains(&lo), "min {lo}");
            assert!(hi > 0.01 * 100_000.0 && hi <= terrain.max_height_frac() * 100_000.0 + 1.0);
        }
    }
}
