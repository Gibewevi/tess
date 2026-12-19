//! Scènes de référence T1.3 rendues hors écran (planète → éclairage → ciel → post AgX), avec mesure GPU par passe.
//!
//! `cargo run --release -p tess-lighting --example scenes -- [--scene s01|s03|sunset|all] [--out DIR]
//!  [--frames N] [--width W] [--height H] [--recompute-luts] [--set clé=valeur]…`
//!
//! Écrit `DIR/T-1.3-<scène>.png` (défaut `captures/`) et affiche la médiane des timestamps GPU par passe.
use anyhow::{anyhow, bail, Context, Result};
use glam::{DMat3, DQuat, DVec3, Mat4, UVec2, Vec2};
use std::{collections::BTreeMap, path::PathBuf, rc::Rc, sync::mpsc};
use tess_atmosphere::{Atmosphere, AtmosphereControls};
use tess_benchmark::HeadlessGpu;
use tess_lighting::{DeferredLighting, LightingControls};
use tess_planet::{PlanetControls, PlanetFeature};
use tess_post::{PostControls, PostProcess, PostTarget};
use tess_render::{
    ExposureMode, FrameContext, ImportedTexture, QualityPreset, RenderFeature, RenderGraph,
    TextureDesc, TimestampProfiler,
};
use tess_world::{CameraState, StarLight};

const TARGET: &str = "scenes-target";
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// Scène : caméra orbitale (comme le viewer) et soleil (azimut/élévation comme `ViewerSettings`).
struct Scene {
    name: &'static str,
    yaw_deg: f64,
    pitch_deg: f64,
    distance_km: f64,
    sun_azimuth_deg: f64,
    sun_elevation_deg: f64,
}

const SCENES: [Scene; 3] = [
    // S01 : midi, planète entière cadrée comme l'illustration, soleil haut à gauche derrière la caméra.
    Scene {
        name: "S01",
        yaw_deg: 0.0,
        pitch_deg: 17.0,
        distance_km: 285.0,
        sun_azimuth_deg: 40.0,
        sun_elevation_deg: 45.0,
    },
    // S03 : contre-jour, soleil juste derrière la planète → limbe lumineux.
    Scene {
        name: "S03",
        yaw_deg: 0.0,
        pitch_deg: 17.0,
        distance_km: 285.0,
        sun_azimuth_deg: 197.0,
        sun_elevation_deg: -6.0,
    },
    // Crépuscule : terminateur au milieu du disque, soleil rasant à droite.
    Scene {
        name: "sunset",
        yaw_deg: 0.0,
        pitch_deg: 17.0,
        distance_km: 240.0,
        sun_azimuth_deg: 98.0,
        sun_elevation_deg: 10.0,
    },
];

fn camera(scene: &Scene) -> CameraState {
    let (sin_yaw, cos_yaw) = scene.yaw_deg.to_radians().sin_cos();
    let (sin_pitch, cos_pitch) = scene.pitch_deg.to_radians().sin_cos();
    let position =
        DVec3::new(cos_pitch * sin_yaw, sin_pitch, cos_pitch * cos_yaw) * scene.distance_km * 1e3;
    let forward = (-position).normalize();
    let right = forward.cross(DVec3::Y).normalize();
    let up = right.cross(forward);
    CameraState {
        position,
        orientation: DQuat::from_mat3(&DMat3::from_cols(right, up, -forward)).normalize(),
        fov_y_rad: 50f32.to_radians(),
        near_m: 1.0,
    }
}

fn sun(scene: &Scene) -> StarLight {
    let (sin_az, cos_az) = scene.sun_azimuth_deg.to_radians().sin_cos();
    let (sin_el, cos_el) = scene.sun_elevation_deg.to_radians().sin_cos();
    StarLight {
        direction: DVec3::new(cos_el * sin_az, sin_el, cos_el * cos_az),
        illuminance_lux: 100_000.0,
        temperature_k: 5_778.0,
    }
}

struct Options {
    scenes: Vec<&'static Scene>,
    out: PathBuf,
    frames: usize,
    width: u32,
    height: u32,
    recompute: bool,
    /// Surcharges `clé=valeur` des réglages (mise au point) : voir `apply_overrides`.
    overrides: Vec<(String, f32)>,
}

fn parse() -> Result<Options> {
    let mut options = Options {
        scenes: SCENES.iter().collect(),
        out: PathBuf::from("captures"),
        frames: 60,
        width: 2560,
        height: 1440,
        recompute: false,
        overrides: Vec::new(),
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| anyhow!("valeur manquante pour {arg}"))
        };
        match arg.as_str() {
            "--scene" => {
                let name = value()?.to_lowercase();
                options.scenes = SCENES
                    .iter()
                    .filter(|s| name == "all" || s.name.to_lowercase() == name)
                    .collect();
                if options.scenes.is_empty() {
                    bail!("scène inconnue {name}");
                }
            }
            "--out" => options.out = PathBuf::from(value()?),
            "--frames" => options.frames = value()?.parse()?,
            "--width" => options.width = value()?.parse()?,
            "--height" => options.height = value()?.parse()?,
            "--recompute-luts" => options.recompute = true,
            "--set" => {
                let pair = value()?;
                let (key, number) = pair
                    .split_once('=')
                    .ok_or_else(|| anyhow!("--set clé=valeur"))?;
                options.overrides.push((key.to_owned(), number.parse()?));
            }
            other => bail!("argument inconnu {other}"),
        }
    }
    Ok(options)
}

fn apply_overrides(
    overrides: &[(String, f32)],
    atmosphere: &mut tess_atmosphere::AtmosphereSettings,
    lighting: &mut tess_lighting::LightingSettings,
    compensation: &mut f32,
) -> Result<()> {
    for (key, value) in overrides {
        let v = *value;
        match key.as_str() {
            "density" => atmosphere.params.density = v,
            "haze" => atmosphere.params.haze = v,
            "ozone" => atmosphere.params.ozone = v,
            "thickness" => atmosphere.params.thickness_r = v,
            "scale_height" => atmosphere.params.scale_height_r = v,
            "rim" => atmosphere.rim_strength = v,
            "terminator" => atmosphere.terminator_softness_deg = v,
            "ms" => atmosphere.multi_scattering = v,
            "stars" => atmosphere.star_luminance = v,
            "steps" => atmosphere.view_steps = v as u32,
            "debug" => {
                atmosphere.debug = tess_atmosphere::LutDebug::ALL[(v as usize).min(6)];
            }
            "disk_haze" => atmosphere.disk_haze = v,
            "wrap" => lighting.wrap = v,
            "ambient" => lighting.ambient_strength = v,
            "night" => lighting.night_lux = v,
            "glint" => lighting.water_glint = v,
            "sky_reflection" => lighting.water_sky_reflection = v,
            "water_roughness" => lighting.water_roughness = v,
            "ev" => *compensation = v,
            other => bail!("réglage inconnu {other}"),
        }
    }
    Ok(())
}

fn build_graph(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    options: &Options,
    compensation: &mut f32,
    post_controls: &PostControls,
) -> Result<RenderGraph> {
    let planet_controls = std::sync::Arc::new(std::sync::Mutex::new(PlanetControls::default()));
    let radius_controls = planet_controls.clone();
    let radius = Rc::new(move || {
        radius_controls
            .lock()
            .map(|c| c.settings.radius_km * 1e3)
            .unwrap_or(1e5)
    });
    let atmosphere_controls = AtmosphereControls::default();
    let lighting_controls = LightingControls::default();
    let mut settings = atmosphere_controls.settings();
    let mut lighting = lighting_controls.settings();
    settings.always_recompute = options.recompute;
    apply_overrides(
        &options.overrides,
        &mut settings,
        &mut lighting,
        compensation,
    )?;
    atmosphere_controls.set_settings(settings);
    lighting_controls.set_settings(lighting);
    let atmosphere = Atmosphere::new(device, width, height, atmosphere_controls, radius);
    let target = PostTarget {
        name: TARGET,
        width,
        height,
        format: FORMAT,
    };
    let features: Vec<Box<dyn RenderFeature>> = vec![
        atmosphere.luts_feature(),
        Box::new(PlanetFeature::new(device, width, height, planet_controls)),
        Box::new(DeferredLighting::new(
            device,
            width,
            height,
            &atmosphere,
            lighting_controls,
        )),
        atmosphere.sky_feature(),
        Box::new(PostProcess::new(device, target, post_controls.clone())),
    ];
    Ok(RenderGraph::new(features).expect("graphe valide"))
}

fn readback(
    gpu: &HeadlessGpu,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Result<Vec<u8>> {
    let unpadded = width * 4;
    let padded =
        unpadded.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("scenes-readback"),
        size: u64::from(padded) * u64::from(height),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    gpu.queue.submit(Some(encoder.finish()));
    let (sender, receiver) = mpsc::channel();
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| anyhow!("attente GPU : {e}"))?;
    receiver
        .recv()
        .context("map_async perdu")?
        .map_err(|e| anyhow!("map_async : {e}"))?;
    let mut pixels = Vec::with_capacity((unpadded * height) as usize);
    {
        let mapped = buffer
            .slice(..)
            .get_mapped_range()
            .map_err(|e| anyhow!("lecture : {e:?}"))?;
        for row in mapped.chunks_exact(padded as usize) {
            pixels.extend_from_slice(&row[..unpadded as usize]);
        }
    }
    buffer.unmap();
    Ok(pixels)
}

fn render(gpu: &HeadlessGpu, scene: &Scene, options: &Options) -> Result<()> {
    let (width, height) = (options.width, options.height);
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("scenes-target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let mut compensation = 0.0;
    let post_controls = PostControls::default();
    let mut graph = build_graph(
        &gpu.device,
        width,
        height,
        options,
        &mut compensation,
        &post_controls,
    )?;
    let names: Vec<&'static str> = graph.ordered_pass_names().collect();
    let mut profiler = TimestampProfiler::new(&gpu.device, &gpu.queue);
    let mut samples: BTreeMap<&'static str, Vec<f32>> = BTreeMap::new();
    let mut totals = Vec::new();
    let cam = camera(scene);
    let view_proj = cam.proj_reverse_z(width as f32 / height as f32) * cam.view_rotation();
    for frame_index in 0..options.frames as u64 {
        let frame = FrameContext {
            time: frame_index as f64 / 60.0,
            dt: 1.0 / 60.0,
            frame_index,
            camera: cam,
            sun: sun(scene),
            exposure: ExposureMode::Auto {
                compensation_ev: compensation,
            },
            resolution: UVec2::new(width, height),
            quality: QualityPreset::High,
            jitter: Vec2::ZERO,
            prev_view_proj: view_proj as Mat4,
        };
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let timestamps = profiler.begin_frame(&gpu.device, frame_index, names.iter().copied());
        let imports = [ImportedTexture {
            name: TARGET,
            view: &view,
            desc: TextureDesc::new(
                width,
                height,
                FORMAT,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            ),
        }];
        graph.encode(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &imports,
            &frame,
            Some(&timestamps),
        );
        let ready = profiler.submit_frame(&gpu.device, &gpu.queue, encoder, timestamps);
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        for metrics in ready {
            // Les premières images (LUTs, sélection LOD, exposition) ne comptent pas.
            if metrics.frame_index < 4 {
                continue;
            }
            totals.push(metrics.gpu_total_ms);
            for pass in metrics.passes {
                samples.entry(pass.name).or_default().push(pass.gpu_ms);
            }
        }
    }
    let pixels = readback(gpu, &target, width, height)?;
    std::fs::create_dir_all(&options.out)?;
    let path = options.out.join(format!("T-1.3-{}.png", scene.name));
    image::save_buffer(
        &path,
        &pixels,
        width,
        height,
        image::ExtendedColorType::Rgba8,
    )
    .with_context(|| format!("écriture {}", path.display()))?;
    let median = |values: &mut Vec<f32>| {
        values.sort_by(f32::total_cmp);
        values.get(values.len() / 2).copied().unwrap_or(0.0)
    };
    println!("{} → {}", scene.name, path.display());
    if let Some(readout) = post_controls.readout() {
        println!(
            "  exposition : EV100 {:.2}, luminance moyenne {:.3e} cd/m², {} pixels mesurés",
            readout.ev100, readout.average_luminance, readout.pixel_count
        );
    }
    for name in &names {
        if let Some(values) = samples.get_mut(name) {
            println!("  {name:<24} {:7.3} ms", median(values));
        }
    }
    println!("  {:<24} {:7.3} ms", "total", median(&mut totals));
    Ok(())
}

fn main() -> Result<()> {
    let options = parse()?;
    let Some(gpu) = HeadlessGpu::new()? else {
        println!("aucun GPU : rien à rendre");
        return Ok(());
    };
    let info = gpu.adapter.get_info();
    println!("{} ({:?})", info.name, info.backend);
    for scene in &options.scenes {
        render(&gpu, scene, &options)?;
    }
    Ok(())
}
