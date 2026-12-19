//! Tests GPU de tess-post (sautés proprement sans GPU matériel ou avec `TESS_SKIP_GPU=1`).
//!
//! Scène synthétique : dégradé horizontal de luminance 1e-3 → 1e5 (log), 6 bandes de teintes. Au-delà de
//! 65 504 (max f16), `scene.color` contient +inf : le pipeline doit rester propre (blanc, pas de NaN/noir).
use glam::{DQuat, DVec3, Mat4, UVec2, Vec2, Vec3};
use std::{cell::Cell, sync::mpsc};
use tess_post::{
    agx::{agx, display_to_linear},
    exposure, AgxLook, PostControls, PostProcess, PostTarget,
};
use tess_render::{
    ExposureMode, FrameContext, GraphBuilder, ImportedTexture, PassContext, PassKind,
    QualityPreset, RenderFeature, RenderGraph, ResourceId, TextureDesc, TimestampProfiler,
};
use tess_world::{CameraState, StarLight};

const TARGET: &str = "test-target";
const TARGET_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const MIN_LOG10: f32 = -3.0;
const MAX_LOG10: f32 = 5.0;
const BANDS: u32 = 6;
const TINTS: [[f32; 3]; 6] = [
    [1.0, 1.0, 1.0],
    [1.0, 0.05, 0.03],
    [0.04, 1.0, 0.05],
    [0.03, 0.06, 1.0],
    [1.0, 0.55, 0.25],
    [0.1, 0.8, 1.0],
];

const GRADIENT_WGSL: &str = r#"
@group(0) @binding(0) var output_texture: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(output_texture);
    if id.x >= size.x || id.y >= size.y {
        return;
    }
    let t = (f32(id.x) + 0.5) / f32(size.x);
    let luminance = pow(10.0, -3.0 + 8.0 * t);
    var tints = array<vec3<f32>, 6>(
        vec3<f32>(1.0, 1.0, 1.0),
        vec3<f32>(1.0, 0.05, 0.03),
        vec3<f32>(0.04, 1.0, 0.05),
        vec3<f32>(0.03, 0.06, 1.0),
        vec3<f32>(1.0, 0.55, 0.25),
        vec3<f32>(0.1, 0.8, 1.0),
    );
    let tint = tints[id.y * 6u / size.y];
    let color = tint * (luminance / dot(tint, vec3<f32>(0.2126, 0.7152, 0.0722)));
    textureStore(output_texture, vec2<i32>(id.xy), vec4<f32>(color, 1.0));
}
"#;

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
    let features = adapter.features()
        & (wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("tess-post-test"),
        required_features: features,
        ..Default::default()
    }))
    .ok()?;
    Some(Gpu { device, queue })
}

struct HdrGradient {
    output: Cell<Option<ResourceId>>,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    width: u32,
    height: u32,
}

impl HdrGradient {
    fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hdr-gradient-layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba16Float,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hdr-gradient-pipeline-layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hdr-gradient-shader"),
            source: wgpu::ShaderSource::Wgsl(GRADIENT_WGSL.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("hdr-gradient-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self {
            output: Cell::new(None),
            pipeline,
            layout,
            width,
            height,
        }
    }
}

impl RenderFeature for HdrGradient {
    fn name(&self) -> &'static str {
        "hdr-gradient"
    }

    fn declare(&self, graph: &mut GraphBuilder) {
        let output = graph.create_shared(
            "scene.color",
            TextureDesc::new(
                self.width,
                self.height,
                wgpu::TextureFormat::Rgba16Float,
                wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            ),
        );
        self.output.set(Some(output));
        let pass = graph.add_pass(self.name(), PassKind::Compute, false);
        graph.write(pass, output);
    }

    fn execute(&self, context: &mut PassContext<'_, '_>) {
        let view = context
            .texture_view(self.output.get().expect("déclarée"))
            .expect("résolue");
        let bind_group = context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hdr-gradient-bind-group"),
                layout: &self.layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                }],
            });
        let mut pass = context
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hdr-gradient"),
                timestamp_writes: None,
            });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
    }
}

struct Harness {
    graph: RenderGraph,
    controls: PostControls,
    target: wgpu::Texture,
    view: wgpu::TextureView,
    width: u32,
    height: u32,
    frame_index: u64,
}

impl Harness {
    fn new(gpu: &Gpu, width: u32, height: u32) -> Self {
        let controls = PostControls::default();
        let post = PostProcess::new(
            &gpu.device,
            PostTarget {
                name: TARGET,
                width,
                height,
                format: TARGET_FORMAT,
            },
            controls.clone(),
        );
        let graph = RenderGraph::new(vec![
            Box::new(HdrGradient::new(&gpu.device, width, height)),
            Box::new(post),
        ])
        .expect("graphe de test valide");
        let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("post-test-target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: TARGET_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target.create_view(&Default::default());
        Self {
            graph,
            controls,
            target,
            view,
            width,
            height,
            frame_index: 0,
        }
    }

    fn frame_context(&self, exposure: ExposureMode) -> FrameContext {
        FrameContext {
            time: self.frame_index as f64 / 60.0,
            dt: 1.0 / 60.0,
            frame_index: self.frame_index,
            camera: CameraState {
                position: DVec3::ZERO,
                orientation: DQuat::IDENTITY,
                fov_y_rad: 1.0,
                near_m: 0.1,
            },
            sun: StarLight {
                direction: DVec3::Y,
                illuminance_lux: 100_000.0,
                temperature_k: 5_778.0,
            },
            exposure,
            resolution: UVec2::new(self.width, self.height),
            quality: QualityPreset::High,
            jitter: Vec2::ZERO,
            prev_view_proj: Mat4::IDENTITY,
        }
    }

    fn encode(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        exposure: ExposureMode,
        timestamps: Option<&tess_render::TimestampFrame>,
    ) {
        let frame = self.frame_context(exposure);
        let imports = [ImportedTexture {
            name: TARGET,
            view: &self.view,
            desc: TextureDesc::new(
                self.width,
                self.height,
                TARGET_FORMAT,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            ),
        }];
        self.graph.encode(
            &gpu.device,
            &gpu.queue,
            encoder,
            &imports,
            &frame,
            timestamps,
        );
        self.frame_index += 1;
    }

    fn run_frame(&mut self, gpu: &Gpu, exposure: ExposureMode) {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        self.encode(gpu, &mut encoder, exposure, None);
        gpu.queue.submit(Some(encoder.finish()));
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("attente GPU");
    }

    fn read_pixels(&self, gpu: &Gpu) -> Vec<u8> {
        let unpadded = self.width * 4;
        let padded = unpadded.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("post-test-readback"),
            size: u64::from(padded) * u64::from(self.height),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        gpu.queue.submit(Some(encoder.finish()));
        let (sender, receiver) = mpsc::channel();
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("attente GPU");
        receiver.recv().unwrap().expect("map_async");
        let mut pixels = Vec::with_capacity((unpadded * self.height) as usize);
        {
            let mapped = readback.slice(..).get_mapped_range().expect("mapping");
            for row in mapped.chunks_exact(padded as usize) {
                pixels.extend_from_slice(&row[..unpadded as usize]);
            }
        }
        readback.unmap();
        pixels
    }
}

fn srgb_encode(linear: f32) -> f32 {
    if linear <= 0.003_130_8 {
        linear * 12.92
    } else {
        1.055 * linear.powf(1.0 / 2.4) - 0.055
    }
}

fn column_luminance(x: u32, width: u32) -> f32 {
    let t = (x as f32 + 0.5) / width as f32;
    10f32.powf(MIN_LOG10 + (MAX_LOG10 - MIN_LOG10) * t)
}

fn band_color(band: usize, luminance: f32) -> Vec3 {
    let tint = Vec3::from(TINTS[band]);
    tint * (luminance / exposure::luminance(tint))
}

#[test]
fn hdr_gradient_is_tone_mapped_smoothly_with_stable_auto_exposure() {
    let Some(gpu) = gpu() else {
        eprintln!("aucun GPU matériel : test sauté");
        return;
    };
    let (width, height) = (1024, 32 * BANDS);
    let mut harness = Harness::new(&gpu, width, height);
    let auto = ExposureMode::Auto {
        compensation_ev: 0.0,
    };
    let mut history = Vec::new();
    for _ in 0..180 {
        harness.run_frame(&gpu, auto);
        if let Some(readout) = harness.controls.readout() {
            history.push(readout);
        }
    }
    let last = *history.last().expect("mesure d'exposition relue");
    assert!(
        last.frame_index + 4 >= harness.frame_index,
        "relecture en retard"
    );

    // Exposition calculée sur CPU depuis la même scène (luminances de colonnes, inf compris).
    let settings = harness.controls.settings();
    let range = settings.max_log2 - settings.min_log2;
    let mut bins = [0u32; exposure::HISTOGRAM_BINS];
    for x in 0..width {
        let lum = column_luminance(x, width);
        for band in 0..BANDS as usize {
            let color = band_color(band, lum);
            // Quantification f16 : au-delà de 65 504, +inf.
            let color = Vec3::select(color.cmpgt(Vec3::splat(65_504.0)), Vec3::INFINITY, color);
            let bin = exposure::luminance_bin(exposure::luminance(color), settings.min_log2, range);
            bins[bin as usize] += 32;
        }
    }
    let average = exposure::average_log2_luminance(
        &bins,
        settings.low_fraction,
        settings.high_fraction,
        settings.min_log2,
        range,
    )
    .unwrap();
    let expected_ev = exposure::ev100_from_log2_luminance(average);
    println!(
        "EV100 GPU {:.3} (cible {:.3}), CPU {:.3}, exposition {:.4e}, pixels {}",
        last.ev100, last.target_ev100, expected_ev, last.exposure, last.pixel_count
    );
    assert!((last.target_ev100 - expected_ev).abs() < 0.15);
    assert!(
        (last.ev100 - last.target_ev100).abs() < 0.02,
        "non convergé"
    );
    // Pas de pompage : sur les 60 dernières mesures, l'EV est figé.
    let tail = &history[history.len() - 60..];
    let (lo, hi) = tail.iter().fold((f32::MAX, f32::MIN), |(lo, hi), r| {
        (lo.min(r.ev100), hi.max(r.ev100))
    });
    assert!(hi - lo < 0.01, "pompage : {lo}..{hi}");

    let pixels = harness.read_pixels(&gpu);
    let pixel = |x: u32, y: u32| {
        let index = ((y * width + x) * 4) as usize;
        [pixels[index], pixels[index + 1], pixels[index + 2]]
    };
    if let Some(dir) = option_env!("CARGO_TARGET_TMPDIR") {
        let path = std::path::Path::new(dir).join("T-1.4-hdr-gradient.png");
        image::save_buffer(
            &path,
            &pixels,
            width,
            height,
            image::ExtendedColorType::Rgba8,
        )
        .expect("écriture PNG");
        println!("capture : {}", path.display());
    }

    // Bande grise : noir à gauche, blanc à droite, monotone, sans marche, conforme à la référence CPU.
    let row = 16;
    let mut previous = 0u8;
    let mut max_step = 0u8;
    let mut max_error = 0f32;
    for x in 0..width {
        let value = pixel(x, row)[0];
        assert!(
            u16::from(value) + 1 >= u16::from(previous),
            "non monotone en x = {x}"
        );
        max_step = max_step.max(value.saturating_sub(previous));
        previous = value;
        let exposed = Vec3::splat(column_luminance(x, width) * last.exposure);
        let expected = srgb_encode(display_to_linear(agx(exposed, AgxLook::Base)).x) * 255.0;
        max_error = max_error.max((expected - f32::from(value)).abs());
    }
    println!("bande grise : pas max {max_step}/255, écart max à la référence CPU {max_error:.2}");
    assert!(pixel(0, row)[0] <= 4, "le bas de la plage doit être noir");
    assert!(max_step <= 6, "saturation brutale : marche de {max_step}");
    assert!(max_error <= 3.0, "écart GPU/CPU {max_error}");

    // Toutes les teintes finissent en blanc doux (y compris +inf en f16), aucune ne retombe au noir.
    for band in 0..BANDS {
        let y = band * 32 + 16;
        let end = pixel(width - 1, y);
        assert!(end.iter().all(|&c| c >= 250), "bande {band} : {end:?}");
        // Au gris moyen exposé, la teinte reste visible (pas de désaturation totale).
        let x_mid = (0..width)
            .find(|&x| column_luminance(x, width) * last.exposure >= 0.18)
            .unwrap();
        let mid = pixel(x_mid, y);
        let spread = mid.iter().max().unwrap() - mid.iter().min().unwrap();
        assert!(
            band == 0 || spread >= 40,
            "bande {band} désaturée : {mid:?}"
        );
    }

    // Mode manuel : EV100 imposé exactement, sans adaptation.
    for _ in 0..4 {
        harness.run_frame(&gpu, ExposureMode::Manual { ev100: 9.5 });
    }
    let manual = harness.controls.readout().unwrap();
    assert_eq!(manual.ev100, 9.5);
    assert!((manual.exposure - exposure::exposure_from_ev100(9.5)).abs() < 1e-9);
}

#[test]
fn post_passes_gpu_cost_at_1440p() {
    let Some(gpu) = gpu() else {
        eprintln!("aucun GPU matériel : test sauté");
        return;
    };
    let mut harness = Harness::new(&gpu, 2560, 1440);
    let mut profiler = TimestampProfiler::new(&gpu.device, &gpu.queue);
    if !profiler.is_available() {
        eprintln!("timestamps GPU indisponibles : mesure sautée");
        return;
    }
    let auto = ExposureMode::Auto {
        compensation_ev: 0.0,
    };
    let mut samples: Vec<Vec<(&'static str, f32)>> = Vec::new();
    for _ in 0..200 {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let frame = profiler.begin_frame(
            &gpu.device,
            harness.frame_index,
            harness.graph.ordered_pass_names(),
        );
        harness.encode(&gpu, &mut encoder, auto, Some(&frame));
        for metrics in profiler.submit_frame(&gpu.device, &gpu.queue, encoder, frame) {
            samples.push(metrics.passes.iter().map(|p| (p.name, p.gpu_ms)).collect());
        }
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("attente GPU");
    }
    assert!(samples.len() > 100);
    let mut total = 0.0;
    for name in [
        tess_post::PASS_HISTOGRAM,
        tess_post::PASS_EXPOSURE,
        tess_post::PASS_TONEMAP,
    ] {
        let mut values: Vec<f32> = samples
            .iter()
            .skip(20)
            .filter_map(|passes| passes.iter().find(|(n, _)| *n == name).map(|(_, ms)| *ms))
            .collect();
        values.sort_by(f32::total_cmp);
        let median = values[values.len() / 2];
        total += median;
        println!("{name} : médiane {median:.4} ms (2560x1440)");
    }
    println!("post total : {total:.4} ms");
}
