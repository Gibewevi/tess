//! Rendu hors écran déterministe, benchmark GPU et validation des shaders WGSL (T0.4).
mod scene;
pub mod shaders;

use anyhow::{anyhow, Context, Result};
use glam::{DQuat, DVec3, Mat4, UVec2, Vec2};
use serde::Serialize;
use std::{path::Path, sync::mpsc, time::Instant};
use tess_render::{
    ExposureMode, FrameContext, FrameMetrics, ImportedTexture, QualityPreset, RenderGraph,
    TextureDesc, TimestampProfiler,
};
use tess_world::{CameraState, StarLight};

pub use scene::{build_graph, TARGET_FORMAT, TARGET_NAME};

/// Résolution figée de la scène de test.
pub const WIDTH: u32 = 2560;
pub const HEIGHT: u32 = 1440;
/// Temps figé passé au compute (secondes).
pub const FIXED_TIME_S: f64 = 1.25;
/// Graine du hash des pixels.
pub const HASH_SEED: u64 = 0;
const BYTES_PER_PIXEL: u32 = 4;

/// Contexte wgpu sans surface.
pub struct HeadlessGpu {
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

impl HeadlessGpu {
    /// Crée un contexte hors écran. `Ok(None)` si aucun GPU utilisable : aucun adaptateur, adaptateur
    /// logiciel (`DeviceType::Cpu`, WARP, llvmpipe…) ou `TESS_SKIP_GPU=1` (CI sans GPU).
    /// Respecte `TESS_BACKEND` (`vulkan` / `dx12`) comme `tess-gpu`.
    pub fn new() -> Result<Option<Self>> {
        if std::env::var("TESS_SKIP_GPU").is_ok_and(|value| value == "1") {
            eprintln!("TESS_SKIP_GPU=1 : rendu GPU sauté");
            return Ok(None);
        }
        let backend = std::env::var("TESS_BACKEND")
            .unwrap_or_default()
            .to_lowercase();
        let backends = match backend.as_str() {
            "vulkan" => wgpu::Backends::VULKAN,
            "dx12" => wgpu::Backends::DX12,
            "" => wgpu::Backends::VULKAN | wgpu::Backends::DX12,
            other => return Err(anyhow!("TESS_BACKEND invalide : {other}")),
        };
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = backends;
        let instance = wgpu::Instance::new(descriptor);
        let adapter =
            match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                ..Default::default()
            })) {
                Ok(adapter) => adapter,
                Err(_) => return Ok(None),
            };
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            eprintln!(
                "adaptateur logiciel ({}) ignoré : traité comme absence de GPU",
                info.name
            );
            return Ok(None);
        }
        let features = adapter.features()
            & (wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("tess-benchmark-device"),
            required_features: features,
            ..Default::default()
        }))
        .context("création du device")?;
        Ok(Some(Self {
            adapter,
            device,
            queue,
        }))
    }
}

/// Image lue depuis le GPU (Rgba8Unorm, lignes compactes sans padding).
pub struct Capture {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
    pub hash: u64,
}

impl Capture {
    pub fn hash_hex(&self) -> String {
        format!("{:016x}", self.hash)
    }

    pub fn save_png(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        image::save_buffer(
            path,
            &self.pixels,
            self.width,
            self.height,
            image::ExtendedColorType::Rgba8,
        )
        .with_context(|| format!("écriture de {}", path.display()))
    }
}

/// Scène fixe : graphe 2 passes + cible hors écran importée.
pub struct Scene {
    graph: RenderGraph,
    target: wgpu::Texture,
    target_view: wgpu::TextureView,
    width: u32,
    height: u32,
}

impl Scene {
    pub fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("bench-offscreen-target"),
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
        let target_view = target.create_view(&Default::default());
        Self {
            graph: build_graph(device, width, height),
            target,
            target_view,
            width,
            height,
        }
    }

    pub fn pass_names(&self) -> Vec<&'static str> {
        self.graph.ordered_pass_names().collect()
    }

    fn frame_context(&self, frame_index: u64) -> FrameContext {
        FrameContext {
            time: FIXED_TIME_S,
            dt: 0.0,
            frame_index,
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
            exposure: ExposureMode::Manual { ev100: 0.0 },
            resolution: UVec2::new(self.width, self.height),
            quality: QualityPreset::High,
            jitter: Vec2::ZERO,
            prev_view_proj: Mat4::IDENTITY,
        }
    }

    /// Encode le graphe dans `encoder` et renvoie les métriques CPU de l'encodage.
    pub fn encode(
        &mut self,
        gpu: &HeadlessGpu,
        encoder: &mut wgpu::CommandEncoder,
        frame_index: u64,
        timestamps: Option<&tess_render::TimestampFrame>,
    ) -> FrameMetrics {
        let frame = self.frame_context(frame_index);
        let imports = [ImportedTexture {
            name: TARGET_NAME,
            view: &self.target_view,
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
        )
    }

    /// Rend une image et la relit via un buffer `MAP_READ` (lignes alignées sur 256 octets).
    pub fn capture(&mut self, gpu: &HeadlessGpu) -> Result<Capture> {
        let unpadded = self.width * BYTES_PER_PIXEL;
        let padded = unpadded.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bench-readback"),
            size: u64::from(padded) * u64::from(self.height),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bench-capture"),
            });
        self.encode(gpu, &mut encoder, 0, None);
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
            .map_err(|error| anyhow!("attente GPU : {error}"))?;
        receiver
            .recv()
            .context("callback map_async perdu")?
            .map_err(|error| anyhow!("map_async : {error}"))?;

        let mut pixels = Vec::with_capacity((unpadded * self.height) as usize);
        {
            let mapped = readback
                .slice(..)
                .get_mapped_range()
                .map_err(|error| anyhow!("lecture du buffer mappé : {error:?}"))?;
            for row in mapped.chunks_exact(padded as usize) {
                pixels.extend_from_slice(&row[..unpadded as usize]);
            }
        }
        readback.unmap();
        let hash = tess_core::xxhash64(&pixels, HASH_SEED);
        Ok(Capture {
            width: self.width,
            height: self.height,
            pixels,
            hash,
        })
    }
}

/// Crée un contexte neuf et capture la scène fixe. `Ok(None)` sans adaptateur.
pub fn capture_fresh() -> Result<Option<Capture>> {
    let Some(gpu) = HeadlessGpu::new()? else {
        return Ok(None);
    };
    let mut scene = Scene::new(&gpu.device, WIDTH, HEIGHT);
    scene.capture(&gpu).map(Some)
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Stats {
    pub median_ms: f64,
    pub p95_ms: f64,
    pub min_ms: f64,
    pub max_ms: f64,
}

impl Stats {
    /// Médiane et P95 (rang le plus proche) d'un échantillon non vide.
    pub fn from_samples(samples: &[f64]) -> Option<Self> {
        if samples.is_empty() {
            return None;
        }
        let mut sorted = samples.to_vec();
        sorted.sort_by(f64::total_cmp);
        let n = sorted.len();
        let median = if n % 2 == 1 {
            sorted[n / 2]
        } else {
            (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
        };
        let p95_rank = ((0.95 * n as f64).ceil() as usize).clamp(1, n);
        Some(Self {
            median_ms: median,
            p95_ms: sorted[p95_rank - 1],
            min_ms: sorted[0],
            max_ms: sorted[n - 1],
        })
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct PassReport {
    pub name: String,
    pub gpu: Stats,
}

#[derive(Clone, Debug, Serialize)]
pub struct BenchmarkReport {
    pub scene: String,
    pub resolution: [u32; 2],
    pub fixed_time_s: f64,
    pub frames: usize,
    pub adapter: String,
    pub backend: String,
    pub driver: String,
    pub os: String,
    pub commit: String,
    pub timestamps_available: bool,
    pub image_hash: String,
    pub passes: Vec<PassReport>,
    pub gpu_total: Option<Stats>,
    /// Temps CPU d'encodage du graphe (mesuré par `RenderGraph::encode`).
    pub cpu_encode: Option<Stats>,
    /// Temps CPU d'une image complète (encodage + soumission + attente GPU).
    pub cpu_frame: Option<Stats>,
}

/// Commit courant : `git rev-parse HEAD` (lecture seule), sinon `TESS_COMMIT`, sinon `unknown`.
pub fn current_commit() -> String {
    std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .map(|text| text.trim().to_owned())
        .filter(|text| !text.is_empty())
        .or_else(|| std::env::var("TESS_COMMIT").ok())
        .unwrap_or_else(|| "unknown".to_owned())
}

/// Rend `frames` images de la scène fixe et agrège les timestamps GPU par passe.
pub fn run_benchmark(gpu: &HeadlessGpu, frames: usize, image_hash: u64) -> BenchmarkReport {
    let mut scene = Scene::new(&gpu.device, WIDTH, HEIGHT);
    let pass_names = scene.pass_names();
    let mut profiler = TimestampProfiler::new(&gpu.device, &gpu.queue);
    let mut cpu_encode = Vec::with_capacity(frames);
    let mut cpu_frame = Vec::with_capacity(frames);
    let mut metrics: Vec<FrameMetrics> = Vec::with_capacity(frames);

    // Le profileur lit N-2 : on prolonge jusqu'à obtenir `frames` mesures GPU (borne de sécurité).
    let max_frames = frames + 16;
    let mut frame_index = 0u64;
    while (frame_index as usize) < max_frames
        && (cpu_frame.len() < frames || (profiler.is_available() && metrics.len() < frames))
    {
        let started = Instant::now();
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bench-frame"),
            });
        let timestamp_frame =
            profiler.begin_frame(&gpu.device, frame_index, pass_names.iter().copied());
        let encoded = scene.encode(gpu, &mut encoder, frame_index, Some(&timestamp_frame));
        let ready = profiler.submit_frame(&gpu.device, &gpu.queue, encoder, timestamp_frame);
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        if cpu_frame.len() < frames {
            cpu_encode.push(f64::from(encoded.cpu_ms));
            cpu_frame.push(started.elapsed().as_secs_f64() * 1_000.0);
        }
        metrics.extend(ready);
        frame_index += 1;
    }
    metrics.truncate(frames);

    let passes = pass_names
        .iter()
        .filter_map(|name| {
            let samples = metrics
                .iter()
                .filter_map(|frame| frame.passes.iter().find(|pass| pass.name == *name))
                .map(|pass| f64::from(pass.gpu_ms))
                .collect::<Vec<_>>();
            Stats::from_samples(&samples).map(|gpu| PassReport {
                name: (*name).to_owned(),
                gpu,
            })
        })
        .collect();
    let totals = metrics
        .iter()
        .map(|frame| f64::from(frame.gpu_total_ms))
        .collect::<Vec<_>>();
    let info = gpu.adapter.get_info();
    BenchmarkReport {
        scene: "gradient-compute + fullscreen-raster (T0.2)".to_owned(),
        resolution: [WIDTH, HEIGHT],
        fixed_time_s: FIXED_TIME_S,
        frames: metrics.len().max(cpu_frame.len()),
        adapter: info.name,
        backend: format!("{:?}", info.backend),
        driver: format!("{} {}", info.driver, info.driver_info)
            .trim()
            .to_owned(),
        os: format!("{} {}", std::env::consts::OS, std::env::consts::ARCH),
        commit: current_commit(),
        timestamps_available: profiler.is_available(),
        image_hash: format!("{image_hash:016x}"),
        passes,
        gpu_total: Stats::from_samples(&totals),
        cpu_encode: Stats::from_samples(&cpu_encode),
        cpu_frame: Stats::from_samples(&cpu_frame),
    }
}

#[cfg(test)]
mod tests {
    use super::Stats;

    #[test]
    fn stats_median_and_p95() {
        let samples = (1..=100).map(f64::from).collect::<Vec<_>>();
        let stats = Stats::from_samples(&samples).unwrap();
        assert_eq!(stats.median_ms, 50.5);
        assert_eq!(stats.p95_ms, 95.0);
        assert_eq!(stats.min_ms, 1.0);
        assert_eq!(stats.max_ms, 100.0);
        assert!(Stats::from_samples(&[]).is_none());
    }
}
