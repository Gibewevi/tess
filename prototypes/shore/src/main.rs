//! Prototype jetable T1.6 : rivage d'une île test (champ de distance au rivage par jump flooding,
//! absorption par profondeur, écume statique, liseré « biscuit »). Rendu hors écran 2560×1440 → PNG.
use anyhow::{anyhow, Context, Result};
use glam::Vec3;
use std::{path::PathBuf, sync::mpsc};

const WIDTH: u32 = 2560;
const HEIGHT: u32 = 1440;
/// Résolution de la heightmap et du champ de distance (puissance de deux, cf. `common.wgsl`).
const MAP: u32 = 1024;
const FRAMES: usize = 64;
const WARMUP: usize = 6;

/// Groupes de passes chronométrés (une paire de timestamps chacun).
const TIMED: [&str; 5] = [
    "heightmap",
    "jfa (init + 11 passes)",
    "distance + relief + pack",
    "shade",
    "tonemap",
];

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct ShadeParams {
    cam_pos: [f32; 4],
    cam_fwd: [f32; 4],
    cam_right: [f32; 4],
    /// w = tan(fov_y / 2)
    cam_up: [f32; 4],
    /// w = éclairement solaire (unités linéaires arbitraires)
    sun_dir: [f32; 4],
    /// x = exposition, y = largeur, z = hauteur, w = libre
    misc: [f32; 4],
}

struct View {
    name: &'static str,
    eye: Vec3,
    target: Vec3,
    fov_y_deg: f32,
    /// Élévation et azimut du soleil, en degrés (azimut 0 = −Z, 90 = +X).
    sun_elev: f32,
    sun_azim: f32,
    exposure: f32,
}

impl View {
    fn params(&self) -> ShadeParams {
        let fwd = (self.target - self.eye).normalize();
        let world_up = if fwd.y.abs() > 0.99 {
            Vec3::NEG_Z
        } else {
            Vec3::Y
        };
        let right = fwd.cross(world_up).normalize();
        let up = right.cross(fwd);
        let (elev, azim) = (self.sun_elev.to_radians(), self.sun_azim.to_radians());
        let sun = Vec3::new(
            elev.cos() * azim.sin(),
            elev.sin(),
            -elev.cos() * azim.cos(),
        );
        let tan = (self.fov_y_deg.to_radians() * 0.5).tan();
        ShadeParams {
            cam_pos: self.eye.extend(0.0).into(),
            cam_fwd: fwd.extend(0.0).into(),
            cam_right: right.extend(0.0).into(),
            cam_up: up.extend(tan).into(),
            sun_dir: sun.extend(3.6).into(),
            misc: [self.exposure, WIDTH as f32, HEIGHT as f32, 0.0],
        }
    }
}

fn views() -> Vec<View> {
    vec![
        View {
            name: "shore_top",
            eye: Vec3::new(0.0, 2350.0, 0.0),
            target: Vec3::ZERO,
            fov_y_deg: 38.0,
            sun_elev: 40.0,
            sun_azim: 215.0,
            exposure: 1.0,
        },
        View {
            name: "shore_top_low_sun",
            eye: Vec3::new(0.0, 2350.0, 0.0),
            target: Vec3::ZERO,
            fov_y_deg: 38.0,
            sun_elev: 9.0,
            sun_azim: 240.0,
            exposure: 1.25,
        },
        View {
            name: "shore_grazing",
            eye: Vec3::new(-1150.0, 520.0, 1050.0),
            target: Vec3::new(-80.0, 0.0, 60.0),
            fov_y_deg: 42.0,
            sun_elev: 13.0,
            sun_azim: 72.0,
            exposure: 1.35,
        },
    ]
}

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    timestamps: bool,
    adapter_name: String,
}

fn gpu() -> Result<Gpu> {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::VULKAN | wgpu::Backends::DX12;
    let instance = wgpu::Instance::new(descriptor);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .map_err(|error| anyhow!("aucun adaptateur : {error}"))?;
    let info = adapter.get_info();
    let features = adapter.features() & wgpu::Features::TIMESTAMP_QUERY;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("proto-shore"),
        required_features: features,
        ..Default::default()
    }))
    .context("création du device")?;
    Ok(Gpu {
        device,
        queue,
        timestamps: features.contains(wgpu::Features::TIMESTAMP_QUERY),
        adapter_name: format!("{} ({:?})", info.name, info.backend),
    })
}

const COMMON: &str = include_str!("shaders/common.wgsl");

fn pipeline(device: &wgpu::Device, label: &str, source: &str) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(format!("{COMMON}\n{source}").into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn storage(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    })
}

fn uniform(gpu: &Gpu, label: &str, bytes: &[u8]) -> wgpu::Buffer {
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes.len() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    gpu.queue.write_buffer(&buffer, 0, bytes);
    buffer
}

fn texture(
    device: &wgpu::Device,
    label: &str,
    size: (u32, u32),
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
}

/// Bind group du groupe 0 d'un pipeline à layout automatique ; bindings numérotés dans l'ordre.
fn bind(
    device: &wgpu::Device,
    pipeline: &wgpu::ComputePipeline,
    resources: &[wgpu::BindingResource<'_>],
) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry<'_>> = resources
        .iter()
        .enumerate()
        .map(|(index, resource)| wgpu::BindGroupEntry {
            binding: index as u32,
            resource: resource.clone(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    })
}

struct Dispatch<'a> {
    pipeline: &'a wgpu::ComputePipeline,
    group: &'a wgpu::BindGroup,
    size: (u32, u32),
}

fn median(samples: &mut [f64]) -> f64 {
    samples.sort_by(f64::total_cmp);
    let n = samples.len();
    if n == 0 {
        return f64::NAN;
    }
    if !n.is_multiple_of(2) {
        samples[n / 2]
    } else {
        (samples[n / 2 - 1] + samples[n / 2]) / 2.0
    }
}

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
    let data = buffer
        .slice(..)
        .get_mapped_range()
        .map_err(|error| anyhow!("lecture du buffer mappé : {error:?}"))?
        .to_vec();
    buffer.unmap();
    Ok(data)
}

fn main() -> Result<()> {
    let gpu = gpu()?;
    let device = &gpu.device;
    let out_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("out");
    std::fs::create_dir_all(&out_dir)?;
    println!("adaptateur : {}", gpu.adapter_name);

    let texels = u64::from(MAP * MAP);
    let heights = storage(device, "heights", texels * 4);
    let seeds_a = storage(device, "seeds-a", texels * 8);
    let seeds_b = storage(device, "seeds-b", texels * 8);
    let height_dist = storage(device, "height-distance", texels * 8);
    let height_relief = storage(device, "height-relief", texels * 8);
    let sampled = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;
    let rgba16 = wgpu::TextureFormat::Rgba16Float;
    let pack = texture(device, "terrain-pack", (MAP, MAP), rgba16, sampled);
    let hdr = texture(device, "hdr", (WIDTH, HEIGHT), rgba16, sampled);
    let ldr = texture(
        device,
        "ldr",
        (WIDTH, HEIGHT),
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
    );
    let pack_view = pack.create_view(&Default::default());
    let hdr_view = hdr.create_view(&Default::default());
    let ldr_view = ldr.create_view(&Default::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("pack-linear"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });

    let gen = pipeline(device, "gen", include_str!("shaders/gen.wgsl"));
    let jfa_init = pipeline(device, "jfa-init", include_str!("shaders/jfa_init.wgsl"));
    let jfa_step = pipeline(device, "jfa-step", include_str!("shaders/jfa_step.wgsl"));
    let finalize = pipeline(device, "finalize", include_str!("shaders/finalize.wgsl"));
    let relief = pipeline(device, "relief", include_str!("shaders/relief.wgsl"));
    let pack_pipe = pipeline(device, "pack", include_str!("shaders/pack.wgsl"));
    let shade = pipeline(device, "shade", include_str!("shaders/shade.wgsl"));
    let tonemap = pipeline(device, "tonemap", include_str!("shaders/tonemap.wgsl"));

    let gen_group = bind(device, &gen, &[heights.as_entire_binding()]);
    let init_group = bind(
        device,
        &jfa_init,
        &[heights.as_entire_binding(), seeds_a.as_entire_binding()],
    );
    // JFA+1 : pas 512, 256, …, 1 puis une passe supplémentaire de pas 1.
    let mut steps: Vec<u32> = (0..MAP.trailing_zeros()).map(|i| (MAP / 2) >> i).collect();
    steps.push(1);
    let step_buffers: Vec<wgpu::Buffer> = steps
        .iter()
        .map(|step| uniform(&gpu, "jfa-step", bytemuck::cast_slice(&[*step, 0, 0, 0])))
        .collect();
    let step_groups: Vec<wgpu::BindGroup> = step_buffers
        .iter()
        .enumerate()
        .map(|(index, buffer)| {
            let (src, dst) = if index.is_multiple_of(2) {
                (&seeds_a, &seeds_b)
            } else {
                (&seeds_b, &seeds_a)
            };
            bind(
                device,
                &jfa_step,
                &[
                    buffer.as_entire_binding(),
                    src.as_entire_binding(),
                    dst.as_entire_binding(),
                ],
            )
        })
        .collect();
    let final_seeds = if steps.len().is_multiple_of(2) {
        &seeds_a
    } else {
        &seeds_b
    };
    let finalize_group = bind(
        device,
        &finalize,
        &[
            heights.as_entire_binding(),
            final_seeds.as_entire_binding(),
            height_dist.as_entire_binding(),
        ],
    );
    let relief_group = bind(
        device,
        &relief,
        &[
            height_dist.as_entire_binding(),
            height_relief.as_entire_binding(),
        ],
    );
    let pack_group = bind(
        device,
        &pack_pipe,
        &[
            height_relief.as_entire_binding(),
            wgpu::BindingResource::TextureView(&pack_view),
        ],
    );

    let map_groups = (MAP.div_ceil(8), MAP.div_ceil(8));
    let screen_groups = (WIDTH.div_ceil(8), HEIGHT.div_ceil(8));

    let query_count = (TIMED.len() * 2) as u32;
    let query_bytes = u64::from(query_count) * u64::from(wgpu::QUERY_SIZE);
    let query_set = gpu.timestamps.then(|| {
        device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("shore-timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: query_count,
        })
    });
    let resolve = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("timestamp-resolve"),
        size: query_bytes,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let query_readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("timestamp-readback"),
        size: query_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let period_ns = f64::from(gpu.queue.get_timestamp_period());

    let unpadded = WIDTH * 4;
    let padded =
        unpadded.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let image_readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("image-readback"),
        size: u64::from(padded) * u64::from(HEIGHT),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    for view in views() {
        let params = view.params();
        let params_buffer = uniform(&gpu, "shade-params", bytemuck::bytes_of(&params));
        let shade_group = bind(
            device,
            &shade,
            &[
                params_buffer.as_entire_binding(),
                wgpu::BindingResource::TextureView(&pack_view),
                wgpu::BindingResource::Sampler(&sampler),
                wgpu::BindingResource::TextureView(&hdr_view),
            ],
        );
        let tonemap_group = bind(
            device,
            &tonemap,
            &[
                params_buffer.as_entire_binding(),
                wgpu::BindingResource::TextureView(&hdr_view),
                wgpu::BindingResource::TextureView(&ldr_view),
            ],
        );

        let mut per_pass: Vec<Vec<f64>> = vec![Vec::new(); TIMED.len()];
        for frame in 0..(FRAMES + WARMUP) {
            let mut encoder = device.create_command_encoder(&Default::default());
            let mut jfa = vec![Dispatch {
                pipeline: &jfa_init,
                group: &init_group,
                size: map_groups,
            }];
            jfa.extend(step_groups.iter().map(|group| Dispatch {
                pipeline: &jfa_step,
                group,
                size: map_groups,
            }));
            let timed: [Vec<Dispatch<'_>>; 5] = [
                vec![Dispatch {
                    pipeline: &gen,
                    group: &gen_group,
                    size: map_groups,
                }],
                jfa,
                vec![
                    Dispatch {
                        pipeline: &finalize,
                        group: &finalize_group,
                        size: map_groups,
                    },
                    Dispatch {
                        pipeline: &relief,
                        group: &relief_group,
                        size: map_groups,
                    },
                    Dispatch {
                        pipeline: &pack_pipe,
                        group: &pack_group,
                        size: map_groups,
                    },
                ],
                vec![Dispatch {
                    pipeline: &shade,
                    group: &shade_group,
                    size: screen_groups,
                }],
                vec![Dispatch {
                    pipeline: &tonemap,
                    group: &tonemap_group,
                    size: screen_groups,
                }],
            ];
            for (slot, dispatches) in timed.iter().enumerate() {
                let last = dispatches.len() - 1;
                for (index, dispatch) in dispatches.iter().enumerate() {
                    let edge = index == 0 || index == last;
                    let timestamp_writes = query_set.as_ref().filter(|_| edge).map(|query_set| {
                        wgpu::ComputePassTimestampWrites {
                            query_set,
                            beginning_of_pass_write_index: (index == 0).then_some(slot as u32 * 2),
                            end_of_pass_write_index: (index == last).then_some(slot as u32 * 2 + 1),
                        }
                    });
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some(TIMED[slot]),
                        timestamp_writes,
                    });
                    pass.set_pipeline(dispatch.pipeline);
                    pass.set_bind_group(0, dispatch.group, &[]);
                    pass.dispatch_workgroups(dispatch.size.0, dispatch.size.1, 1);
                }
            }
            if let Some(query_set) = &query_set {
                encoder.resolve_query_set(query_set, 0..query_count, &resolve, 0);
                encoder.copy_buffer_to_buffer(&resolve, 0, &query_readback, 0, query_bytes);
            }
            let capture = frame == 0;
            if capture {
                encoder.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        texture: &ldr,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer: &image_readback,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(padded),
                            rows_per_image: Some(HEIGHT),
                        },
                    },
                    wgpu::Extent3d {
                        width: WIDTH,
                        height: HEIGHT,
                        depth_or_array_layers: 1,
                    },
                );
            }
            gpu.queue.submit(Some(encoder.finish()));

            if capture {
                let pixels = read_buffer(&gpu, &image_readback)?;
                let mut tight = Vec::with_capacity((unpadded * HEIGHT) as usize);
                for row in pixels.chunks_exact(padded as usize) {
                    tight.extend_from_slice(&row[..unpadded as usize]);
                }
                let path = out_dir.join(format!("{}.png", view.name));
                image::save_buffer(
                    &path,
                    &tight,
                    WIDTH,
                    HEIGHT,
                    image::ExtendedColorType::Rgba8,
                )
                .with_context(|| format!("écriture de {}", path.display()))?;
                println!("écrit {}", path.display());
            }
            if query_set.is_some() {
                let bytes = read_buffer(&gpu, &query_readback)?;
                let stamps: Vec<u64> = bytemuck::pod_collect_to_vec(&bytes);
                if frame >= WARMUP {
                    for (slot, samples) in per_pass.iter_mut().enumerate() {
                        let ticks = stamps[slot * 2 + 1].saturating_sub(stamps[slot * 2]);
                        samples.push(ticks as f64 * period_ns / 1.0e6);
                    }
                }
            } else {
                device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .map_err(|error| anyhow!("attente GPU : {error}"))?;
            }
        }

        if gpu.timestamps {
            println!("[{}] médiane GPU sur {FRAMES} images :", view.name);
            let mut total = 0.0;
            for (name, samples) in TIMED.iter().zip(per_pass.iter_mut()) {
                let value = median(samples);
                total += value;
                println!("  {name:<24} {value:7.3} ms");
            }
            println!("  {:<24} {total:7.3} ms", "total");
        } else {
            println!("[{}] timestamps GPU indisponibles", view.name);
        }
    }
    Ok(())
}
