//! Prototype jetable T1.5 : champ de cumulus dans une boîte, ray marché en ¼ de résolution de 2560×1440,
//! suréchantillonné et composé sur un ciel simple, rendu hors écran en PNG. Mesure GPU par timestamps.
use anyhow::{anyhow, Context, Result};
use glam::Vec3;
use std::{path::PathBuf, sync::mpsc};

const FULL_W: u32 = 2560;
const FULL_H: u32 = 1440;
const SHAPE_SIZE: u32 = 128;
const DETAIL_SIZE: u32 = 32;
const COVERAGE_SIZE: u32 = 512;
const TIMED_FRAMES: usize = 80;
const WARMUP_FRAMES: usize = 30;
const QUERIES_PER_FRAME: u32 = 6;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    cam_pos: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    cam_fwd: [f32; 4],
    sun_dir: [f32; 4],
    sun_color: [f32; 4],
    sky_zenith: [f32; 4],
    sky_horizon: [f32; 4],
    box_min: [f32; 4],
    box_max: [f32; 4],
    res: [f32; 4],
    tuning: [f32; 4],
}

/// Une configuration d'éclairage à capturer.
struct Shot {
    name: &'static str,
    /// Direction vers le soleil (non normalisée).
    sun_dir: Vec3,
    sun_color: Vec3,
    sky_zenith: Vec3,
    sky_horizon: Vec3,
    exposure: f32,
}

fn shots() -> Vec<Shot> {
    vec![
        Shot {
            name: "sun_front",
            sun_dir: Vec3::new(-1.0, 0.7, 0.65),
            sun_color: Vec3::new(1.0, 0.93, 0.82),
            sky_zenith: Vec3::new(0.08, 0.24, 0.8),
            sky_horizon: Vec3::new(0.45, 0.66, 1.0),
            exposure: 0.6,
        },
        Shot {
            name: "sun_side",
            sun_dir: Vec3::new(1.0, 0.42, -0.15),
            sun_color: Vec3::new(1.0, 0.93, 0.84),
            sky_zenith: Vec3::new(0.08, 0.23, 0.78),
            sky_horizon: Vec3::new(0.45, 0.64, 0.98),
            exposure: 0.5,
        },
        Shot {
            name: "backlit",
            sun_dir: Vec3::new(0.12, 0.1, -1.0),
            sun_color: Vec3::new(1.0, 0.84, 0.66),
            sky_zenith: Vec3::new(0.05, 0.15, 0.6),
            sky_horizon: Vec3::new(1.0, 0.7, 0.45),
            exposure: 0.6,
        },
    ]
}

struct Camera {
    pos: Vec3,
    target: Vec3,
    fov_y_deg: f32,
}

const CAMERA: Camera = Camera {
    pos: Vec3::new(0.0, 6.0, 24.0),
    target: Vec3::new(0.0, 2.0, 0.0),
    fov_y_deg: 48.0,
};
const BOX_MIN: Vec3 = Vec3::new(-16.0, 1.2, -16.0);
const BOX_MAX: Vec3 = Vec3::new(16.0, 3.6, 16.0);

fn make_params(shot: &Shot, low: (u32, u32), frame: u32) -> Params {
    let fwd = (CAMERA.target - CAMERA.pos).normalize();
    let right = fwd.cross(Vec3::Y).normalize();
    let up = right.cross(fwd);
    let tan_half = (CAMERA.fov_y_deg.to_radians() * 0.5).tan();
    let aspect = FULL_W as f32 / FULL_H as f32;
    let sun = shot.sun_dir.normalize();
    Params {
        cam_pos: [CAMERA.pos.x, CAMERA.pos.y, CAMERA.pos.z, frame as f32],
        cam_right: [right.x, right.y, right.z, tan_half * aspect],
        cam_up: [up.x, up.y, up.z, tan_half],
        cam_fwd: [fwd.x, fwd.y, fwd.z, shot.exposure],
        sun_dir: [sun.x, sun.y, sun.z, 0.0125],
        sun_color: [shot.sun_color.x, shot.sun_color.y, shot.sun_color.z, 30.0],
        // w = couverture globale
        sky_zenith: [shot.sky_zenith.x, shot.sky_zenith.y, shot.sky_zenith.z, 1.0],
        // w = extinction max (1/km)
        sky_horizon: [
            shot.sky_horizon.x,
            shot.sky_horizon.y,
            shot.sky_horizon.z,
            20.0,
        ],
        // w = échelle forme (1/km) : une période de 128³ ≈ 4,2 km
        box_min: [BOX_MIN.x, BOX_MIN.y, BOX_MIN.z, 1.0 / 4.2],
        // w = échelle détail (1/km) : une période de 32³ ≈ 1,6 km
        box_max: [BOX_MAX.x, BOX_MAX.y, BOX_MAX.z, 1.0 / 1.6],
        res: [low.0 as f32, low.1 as f32, FULL_W as f32, FULL_H as f32],
        // érosion, ambiance, powder, pas fin (km)
        tuning: [0.1, 0.4, 0.4, 0.02],
    }
}

struct Gpu {
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    timestamps: bool,
}

fn init_gpu() -> Result<Gpu> {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::VULKAN | wgpu::Backends::DX12;
    let instance = wgpu::Instance::new(descriptor);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .map_err(|error| anyhow!("aucun adaptateur GPU : {error}"))?;
    let features = adapter.features() & wgpu::Features::TIMESTAMP_QUERY;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("clouds-box-device"),
        required_features: features,
        ..Default::default()
    }))
    .context("création du device")?;
    Ok(Gpu {
        adapter,
        device,
        queue,
        timestamps: features.contains(wgpu::Features::TIMESTAMP_QUERY),
    })
}

fn storage_texture(
    device: &wgpu::Device,
    label: &str,
    size: (u32, u32, u32),
    dimension: wgpu::TextureDimension,
    format: wgpu::TextureFormat,
    extra: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: size.2,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension,
        format,
        usage: wgpu::TextureUsages::STORAGE_BINDING | extra,
        view_formats: &[],
    })
}

fn compute_pipeline(
    device: &wgpu::Device,
    label: &str,
    source: String,
    entry: &str,
) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: None,
        module: &module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn view_entry(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
}

/// Lecture bloquante d'un buffer `MAP_READ`.
fn read_buffer(gpu: &Gpu, buffer: &wgpu::Buffer) -> Result<Vec<u8>> {
    let (sender, receiver) = mpsc::channel();
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|error| anyhow!("attente GPU : {error}"))?;
    receiver
        .recv()
        .context("callback map_async perdu")?
        .map_err(|error| anyhow!("map_async : {error}"))?;
    let bytes = buffer
        .slice(..)
        .get_mapped_range()
        .map_err(|error| anyhow!("lecture du buffer mappé : {error:?}"))?
        .to_vec();
    buffer.unmap();
    Ok(bytes)
}

/// Timestamps de `slots` images, `QUERIES_PER_FRAME` par image : image i → passe k en [6i+2k, 6i+2k+1]
/// (k = 0 ray march, 1 débruitage, 2 composition).
struct Timer {
    query_set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    period_ns: f64,
    count: u32,
}

impl Timer {
    fn new(gpu: &Gpu, slots: u32) -> Option<Self> {
        if !gpu.timestamps {
            return None;
        }
        let count = QUERIES_PER_FRAME * slots;
        let size = u64::from(count) * u64::from(wgpu::QUERY_SIZE);
        Some(Self {
            query_set: gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("clouds-timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count,
            }),
            resolve: gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("clouds-timestamp-resolve"),
                size,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            readback: gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("clouds-timestamp-readback"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            period_ns: f64::from(gpu.queue.get_timestamp_period()),
            count,
        })
    }

    fn writes(&self, begin: u32) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        Some(wgpu::ComputePassTimestampWrites {
            query_set: &self.query_set,
            beginning_of_pass_write_index: Some(begin),
            end_of_pass_write_index: Some(begin + 1),
        })
    }

    fn resolve(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.resolve_query_set(&self.query_set, 0..self.count, &self.resolve, 0);
        encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.readback, 0, self.resolve.size());
    }

    /// Par image : ms de chacune des 3 passes.
    fn read(&self, gpu: &Gpu) -> Result<Vec<[f64; 3]>> {
        let bytes = read_buffer(gpu, &self.readback)?;
        let (words, _) = bytes.as_chunks::<8>();
        let ticks: Vec<u64> = words.iter().map(|word| u64::from_le_bytes(*word)).collect();
        let ms = |a: u64, b: u64| b.saturating_sub(a) as f64 * self.period_ns / 1.0e6;
        let (frames, _) = ticks.as_chunks::<{ QUERIES_PER_FRAME as usize }>();
        Ok(frames
            .iter()
            .map(|t| [ms(t[0], t[1]), ms(t[2], t[3]), ms(t[4], t[5])])
            .collect())
    }
}

/// Cible basse résolution des nuages et ses groupes de liaison.
struct CloudTarget {
    size: (u32, u32),
    march_group: wgpu::BindGroup,
    denoise_group: wgpu::BindGroup,
    composite_group: wgpu::BindGroup,
}

struct Renderer {
    march: wgpu::ComputePipeline,
    denoise: wgpu::ComputePipeline,
    composite: wgpu::ComputePipeline,
    params: wgpu::Buffer,
    final_tex: wgpu::Texture,
    readback: wgpu::Buffer,
}

impl Renderer {
    fn frame(
        &self,
        gpu: &Gpu,
        target: &CloudTarget,
        params: &Params,
        timer: Option<(&Timer, u32)>,
        capture: bool,
    ) {
        gpu.queue
            .write_buffer(&self.params, 0, bytemuck::bytes_of(params));
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("clouds-frame"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("clouds-march"),
                timestamp_writes: timer.and_then(|(t, slot)| t.writes(QUERIES_PER_FRAME * slot)),
            });
            pass.set_pipeline(&self.march);
            pass.set_bind_group(0, &target.march_group, &[]);
            pass.dispatch_workgroups(target.size.0.div_ceil(8), target.size.1.div_ceil(8), 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("clouds-denoise"),
                timestamp_writes: timer
                    .and_then(|(t, slot)| t.writes(QUERIES_PER_FRAME * slot + 2)),
            });
            pass.set_pipeline(&self.denoise);
            pass.set_bind_group(0, &target.denoise_group, &[]);
            pass.dispatch_workgroups(target.size.0.div_ceil(8), target.size.1.div_ceil(8), 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("clouds-composite"),
                timestamp_writes: timer
                    .and_then(|(t, slot)| t.writes(QUERIES_PER_FRAME * slot + 4)),
            });
            pass.set_pipeline(&self.composite);
            pass.set_bind_group(0, &target.composite_group, &[]);
            pass.dispatch_workgroups(FULL_W.div_ceil(8), FULL_H.div_ceil(8), 1);
        }
        if let Some((timer, slot)) = timer {
            if slot + 1 == timer.count / QUERIES_PER_FRAME {
                timer.resolve(&mut encoder);
            }
        }
        if capture {
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.final_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &self.readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(FULL_W * 4),
                        rows_per_image: Some(FULL_H),
                    },
                },
                wgpu::Extent3d {
                    width: FULL_W,
                    height: FULL_H,
                    depth_or_array_layers: 1,
                },
            );
        }
        gpu.queue.submit(Some(encoder.finish()));
    }
}

/// (médiane, min, max) d'un échantillon.
fn stats(samples: &mut [f64]) -> (f64, f64, f64) {
    samples.sort_by(f64::total_cmp);
    let n = samples.len();
    if n == 0 {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let median = if n % 2 == 1 {
        samples[n / 2]
    } else {
        (samples[n / 2 - 1] + samples[n / 2]) * 0.5
    };
    (median, samples[0], samples[n - 1])
}

fn main() -> Result<()> {
    let gpu = init_gpu()?;
    let info = gpu.adapter.get_info();
    println!("adaptateur : {} ({:?})", info.name, info.backend);
    let device = &gpu.device;

    let noise_src = include_str!("shaders/noise.wgsl").to_owned();
    let clouds_src = include_str!("shaders/clouds.wgsl");

    // --- Bruits générés sur GPU (une fois) ---
    let rgba8 = wgpu::TextureFormat::Rgba8Unorm;
    let sampled = wgpu::TextureUsages::TEXTURE_BINDING;
    let d3 = wgpu::TextureDimension::D3;
    let d2 = wgpu::TextureDimension::D2;
    let shape = storage_texture(
        device,
        "shape-128",
        (SHAPE_SIZE, SHAPE_SIZE, SHAPE_SIZE),
        d3,
        rgba8,
        sampled,
    );
    let detail = storage_texture(
        device,
        "detail-32",
        (DETAIL_SIZE, DETAIL_SIZE, DETAIL_SIZE),
        d3,
        rgba8,
        sampled,
    );
    let coverage = storage_texture(
        device,
        "coverage-512",
        (COVERAGE_SIZE, COVERAGE_SIZE, 1),
        d2,
        rgba8,
        sampled,
    );
    let shape_view = shape.create_view(&Default::default());
    let detail_view = detail.create_view(&Default::default());
    let coverage_view = coverage.create_view(&Default::default());
    {
        let jobs = [
            (
                "gen_shape",
                0,
                &shape_view,
                (SHAPE_SIZE / 4, SHAPE_SIZE / 4, SHAPE_SIZE / 4),
            ),
            (
                "gen_detail",
                1,
                &detail_view,
                (DETAIL_SIZE / 4, DETAIL_SIZE / 4, DETAIL_SIZE / 4),
            ),
            (
                "gen_coverage",
                2,
                &coverage_view,
                (COVERAGE_SIZE / 8, COVERAGE_SIZE / 8, 1),
            ),
        ];
        let timer = Timer::new(&gpu, 1);
        let mut encoder = device.create_command_encoder(&Default::default());
        for (index, (entry, binding, view, groups)) in jobs.iter().enumerate() {
            let pipeline = compute_pipeline(device, entry, noise_src.clone(), entry);
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(entry),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[view_entry(*binding, view)],
            });
            let writes = timer.as_ref().and_then(|t| t.writes(2 * index as u32));
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(entry),
                timestamp_writes: writes,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, groups.2);
        }
        if let Some(timer) = timer.as_ref() {
            timer.resolve(&mut encoder);
        }
        gpu.queue.submit(Some(encoder.finish()));
        if let Some(timer) = timer.as_ref() {
            let [shape_ms, detail_ms, cov_ms] = timer.read(&gpu)?[0];
            println!(
                "génération des bruits (une fois) : forme 128³ {shape_ms:.2} ms, détail 32³ {detail_ms:.2} ms, couverture 512² {cov_ms:.2} ms"
            );
        }
    }

    // --- Pipelines de rendu ---
    let march = compute_pipeline(device, "clouds-march", clouds_src.to_owned(), "march");
    let denoise = compute_pipeline(device, "clouds-denoise", clouds_src.to_owned(), "denoise");
    let composite = compute_pipeline(
        device,
        "clouds-composite",
        clouds_src.to_owned(),
        "composite",
    );
    let params = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("clouds-params"),
        size: std::mem::size_of::<Params>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let repeat_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("repeat-linear"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        address_mode_w: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let clamp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("clamp-linear"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let final_tex = storage_texture(
        device,
        "final-ldr",
        (FULL_W, FULL_H, 1),
        d2,
        rgba8,
        wgpu::TextureUsages::COPY_SRC,
    );
    let final_view = final_tex.create_view(&Default::default());
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("final-readback"),
        size: u64::from(FULL_W * 4 * FULL_H),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let march_layout = march.get_bind_group_layout(0);
    let denoise_layout = denoise.get_bind_group_layout(0);
    let composite_layout = composite.get_bind_group_layout(0);
    let make_target = |size: (u32, u32)| -> CloudTarget {
        let tex = storage_texture(
            device,
            "clouds-lowres",
            (size.0, size.1, 1),
            d2,
            wgpu::TextureFormat::Rgba16Float,
            sampled,
        );
        let view = tex.create_view(&Default::default());
        let filtered = storage_texture(
            device,
            "clouds-lowres-filtered",
            (size.0, size.1, 1),
            d2,
            wgpu::TextureFormat::Rgba16Float,
            sampled,
        );
        let filtered_view = filtered.create_view(&Default::default());
        let denoise_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("denoise-group"),
            layout: &denoise_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                view_entry(6, &view),
                view_entry(7, &filtered_view),
            ],
        });
        let march_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("march-group"),
            layout: &march_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                view_entry(1, &shape_view),
                view_entry(2, &detail_view),
                view_entry(3, &coverage_view),
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&repeat_sampler),
                },
                view_entry(5, &view),
            ],
        });
        let composite_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("composite-group"),
            layout: &composite_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                view_entry(8, &filtered_view),
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::Sampler(&clamp_sampler),
                },
                view_entry(10, &final_view),
            ],
        });
        CloudTarget {
            size,
            march_group,
            denoise_group,
            composite_group,
        }
    };
    // ¼ de résolution = ¼ des pixels (1280×720) ; 1/16 (640×360) mesuré pour comparaison.
    let quarter = make_target((FULL_W / 2, FULL_H / 2));
    let sixteenth = make_target((FULL_W / 4, FULL_H / 4));
    let renderer = Renderer {
        march,
        denoise,
        composite,
        params,
        final_tex,
        readback,
    };
    let timer = Timer::new(&gpu, (WARMUP_FRAMES + TIMED_FRAMES) as u32);
    let out_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("out");
    std::fs::create_dir_all(&out_dir)?;

    for shot in shots() {
        renderer.frame(
            &gpu,
            &quarter,
            &make_params(&shot, quarter.size, 0),
            None,
            true,
        );
        let bytes = read_buffer(&gpu, &renderer.readback)?;
        let path = out_dir.join(format!("{}.png", shot.name));
        image::save_buffer(
            &path,
            &bytes,
            FULL_W,
            FULL_H,
            image::ExtendedColorType::Rgba8,
        )
        .with_context(|| format!("écriture de {}", path.display()))?;
        println!("{} écrit", path.display());

        let Some(timer) = timer.as_ref() else {
            println!("  (timestamps GPU indisponibles)");
            continue;
        };
        for (label, target) in [("1/4 (1280x720)", &quarter), ("1/16 (640x360)", &sixteenth)] {
            // Images soumises d'affilée (GPU chargé, horloges stables), une seule relecture à la fin.
            // Les paramètres sont fixes : le jitter IGN suit l'index d'image écrit avant chaque soumission.
            for frame in 0..(WARMUP_FRAMES + TIMED_FRAMES) as u32 {
                let params = make_params(&shot, target.size, frame);
                renderer.frame(&gpu, target, &params, Some((timer, frame)), false);
            }
            let samples = timer.read(&gpu)?;
            let column =
                |k: usize| -> Vec<f64> { samples[WARMUP_FRAMES..].iter().map(|s| s[k]).collect() };
            let (mut cloud_ms, mut denoise_ms, mut comp_ms) = (column(0), column(1), column(2));
            let (med, min, max) = stats(&mut cloud_ms);
            let (denoise_med, _, _) = stats(&mut denoise_ms);
            let (comp_med, _, _) = stats(&mut comp_ms);
            println!(
                "  {:<10} ray march {label} : médiane {med:.3} ms (min {min:.3}, max {max:.3}) | débruitage {denoise_med:.3} ms | composition 2560x1440 {comp_med:.3} ms | total {:.3} ms [{TIMED_FRAMES} images]",
                shot.name,
                med + denoise_med + comp_med
            );
        }
    }
    Ok(())
}
