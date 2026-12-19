//! Atmosphère v0 (T1.3) : modèle Hillaire 2020 à l'échelle miniature (ADR-005), LUTs GPU et passe de ciel.
//!
//! - [`model`] : `AtmosphereModel` (coefficients physiques recalés `β = β_terre × H_terre / H`), couleur du soleil
//!   (corps noir).
//! - [`Atmosphere`] : ressources GPU partagées (LUTs persistantes, uniformes, liaisons de lecture) et deux
//!   `RenderFeature` : [`Atmosphere::luts_feature`] (`atmosphere.luts`, `atmosphere.camera_luts`) et
//!   [`Atmosphere::sky_feature`] (`atmosphere.sky`). `tess-lighting` lit les mêmes LUTs (groupe 1).
pub mod model;

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::{Arc, Mutex, MutexGuard};
use tess_render::{
    FrameContext, FrameUniforms, GraphBuilder, PassContext, PassId, PassKind, RenderFeature,
    ResolvedResource, ResourceId,
};
use tess_world::AtmosphereParams;

pub use model::{blackbody_rgb, AtmosphereModel};

pub const PASS_LUTS: &str = "atmosphere.luts";
pub const PASS_CAMERA_LUTS: &str = "atmosphere.camera_luts";
pub const PASS_SKY: &str = "atmosphere.sky";

/// Tailles des LUTs (cahier §6.2).
pub const TRANSMITTANCE_SIZE: (u32, u32) = (256, 64);
pub const MULTISCATTER_SIZE: u32 = 32;
pub const SKY_VIEW_SIZE: (u32, u32) = (192, 108);
pub const IRRADIANCE_SIZE: u32 = 32;
pub const IRRADIANCE_COEFFICIENTS: u32 = 6;
pub const AERIAL_SIZE: u32 = 32;

const FRAME_WGSL: &str = include_str!("../../render/src/shaders/frame.wgsl");
const COMMON_WGSL: &str = include_str!("shaders/common.wgsli");
const INTEGRATE_WGSL: &str = include_str!("shaders/integrate.wgsli");
const MS_SAMPLE_WGSL: &str = include_str!("shaders/ms_sample.wgsli");
const READ_WGSL: &str = include_str!("shaders/read.wgsli");
const TRANSMITTANCE_WGSL: &str = include_str!("shaders/transmittance_lut.wgsli");
const MULTISCATTER_WGSL: &str = include_str!("shaders/multiscatter_lut.wgsli");
const IRRADIANCE_WGSL: &str = include_str!("shaders/irradiance_lut.wgsli");
const SKY_VIEW_WGSL: &str = include_str!("shaders/sky_view_lut.wgsli");
const AERIAL_WGSL: &str = include_str!("shaders/aerial_lut.wgsli");
const SKY_WGSL: &str = include_str!("shaders/sky.wgsli");

const LUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Programmes WGSL composés (validés par naga en test).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shader {
    Transmittance,
    MultiScattering,
    Irradiance,
    SkyView,
    Aerial,
    Sky,
}

impl Shader {
    pub const ALL: [Shader; 6] = [
        Shader::Transmittance,
        Shader::MultiScattering,
        Shader::Irradiance,
        Shader::SkyView,
        Shader::Aerial,
        Shader::Sky,
    ];
}

/// Source complète d'un programme : frame.wgsl + modules communs + corps.
pub fn shader_source(shader: Shader) -> String {
    match shader {
        Shader::Transmittance => format!("{FRAME_WGSL}\n{COMMON_WGSL}\n{TRANSMITTANCE_WGSL}"),
        Shader::MultiScattering => {
            format!("{FRAME_WGSL}\n{COMMON_WGSL}\n{INTEGRATE_WGSL}\n{MULTISCATTER_WGSL}")
        }
        Shader::Irradiance => lut_source(IRRADIANCE_WGSL),
        Shader::SkyView => lut_source(SKY_VIEW_WGSL),
        Shader::Aerial => lut_source(AERIAL_WGSL),
        Shader::Sky => compose_with_atmosphere(SKY_WGSL),
    }
}

fn lut_source(body: &str) -> String {
    format!("{FRAME_WGSL}\n{COMMON_WGSL}\n{INTEGRATE_WGSL}\n{MS_SAMPLE_WGSL}\n{body}")
}

/// Compose `body` après frame.wgsl et les modules de lecture de l'atmosphère (groupe 1 = [`Atmosphere::read_layout`]).
/// Utilisé par `atmosphere.sky` et `lighting.deferred`.
pub fn compose_with_atmosphere(body: &str) -> String {
    format!("{FRAME_WGSL}\n{COMMON_WGSL}\n{INTEGRATE_WGSL}\n{MS_SAMPLE_WGSL}\n{READ_WGSL}\n{body}")
}

/// Vue de debug des LUTs (affichée plein écran à la place de l'image finale, vue `Final` seulement).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LutDebug {
    #[default]
    None = 0,
    Transmittance = 1,
    MultiScattering = 2,
    SkyView = 3,
    Irradiance = 4,
    AerialScattering = 5,
    AerialTransmittance = 6,
}

impl LutDebug {
    pub const ALL: [LutDebug; 7] = [
        LutDebug::None,
        LutDebug::Transmittance,
        LutDebug::MultiScattering,
        LutDebug::SkyView,
        LutDebug::Irradiance,
        LutDebug::AerialScattering,
        LutDebug::AerialTransmittance,
    ];

    pub fn label(self) -> &'static str {
        match self {
            LutDebug::None => "Aucune",
            LutDebug::Transmittance => "Transmittance 256×64",
            LutDebug::MultiScattering => "Diffusion multiple 32×32",
            LutDebug::SkyView => "Vue du ciel 192×108",
            LutDebug::Irradiance => "Irradiance SH (6 × 32×32)",
            LutDebug::AerialScattering => "Froxels : diffusion",
            LutDebug::AerialTransmittance => "Froxels : transmittance",
        }
    }
}

/// Réglages de l'atmosphère (descripteur + direction artistique), édités par `panels/atmosphere.rs`.
#[derive(Clone, Debug, PartialEq)]
pub struct AtmosphereSettings {
    /// Paramètres physiques du descripteur (fractions de R, ADR-005).
    pub params: AtmosphereParams,
    /// `ArtParams::rim_strength` : renfort du limbe physique (1 = physique).
    pub rim_strength: f32,
    /// Voile de la perspective aérienne au centre du disque vu de l'espace (densité relative du rayon de vue au
    /// nadir, 1 = physique) ; remonte continûment à 1 aux incidences rasantes (limbe physique). ADR-005 : le halo
    /// est un accent, pas un voile qui délave.
    pub disk_haze: f32,
    /// Demi-largeur angulaire de la transition jour/nuit (ombre de la planète), en degrés.
    pub terminator_softness_deg: f32,
    /// Rayon angulaire apparent du soleil (degrés).
    pub sun_angular_radius_deg: f32,
    /// Albédo moyen du sol pour le rebond dans la diffusion multiple et l'irradiance du ciel.
    pub ground_albedo: [f32; 3],
    /// Facteur sur la diffusion multiple (1 = physique).
    pub multi_scattering: f32,
    /// Pas du ray march de vue depuis l'espace (16–32, cahier §6.2).
    pub view_steps: u32,
    /// Luminance de crête des étoiles les plus brillantes (cd/m²) ; 0 = pas d'étoiles.
    pub star_luminance: f32,
    pub debug: LutDebug,
    /// Tranche de froxels affichée en debug.
    pub debug_slice: u32,
    /// Recalcule les LUTs statiques à chaque image (mesure de coût).
    pub always_recompute: bool,
}

impl Default for AtmosphereSettings {
    fn default() -> Self {
        Self {
            params: AtmosphereParams::default(),
            rim_strength: 1.2,
            disk_haze: 0.5,
            terminator_softness_deg: 3.0,
            sun_angular_radius_deg: 0.27,
            ground_albedo: [0.25, 0.3, 0.3],
            multi_scattering: 1.0,
            view_steps: 24,
            star_luminance: 600.0,
            debug: LutDebug::None,
            debug_slice: 8,
            always_recompute: false,
        }
    }
}

/// Mesures relues par le panneau.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AtmosphereReadout {
    /// Nombre de recalculs des LUTs statiques (transmittance, diffusion multiple, irradiance).
    pub static_lut_updates: u64,
    pub camera_altitude_m: f64,
    pub camera_inside: bool,
    pub radius_m: f64,
}

#[derive(Default)]
struct ControlState {
    settings: AtmosphereSettings,
    readout: AtmosphereReadout,
}

/// Poignée partagée panneau ↔ features (clonable, survit aux reconstructions du graphe).
#[derive(Clone, Default)]
pub struct AtmosphereControls {
    inner: Arc<Mutex<ControlState>>,
}

impl AtmosphereControls {
    fn lock(&self) -> MutexGuard<'_, ControlState> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn settings(&self) -> AtmosphereSettings {
        self.lock().settings.clone()
    }

    pub fn set_settings(&self, settings: AtmosphereSettings) {
        self.lock().settings = settings;
    }

    pub fn readout(&self) -> AtmosphereReadout {
        self.lock().readout
    }
}

/// Source du rayon planétaire (m), lue à chaque image (le viewer la relie au réglage de la planète).
pub type RadiusSource = Rc<dyn Fn() -> f64>;

/// Uniformes de l'atmosphère (miroir de `AtmosphereUniforms`, common.wgsli).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct AtmosphereUniforms {
    pub rayleigh_scattering: [f32; 4],
    pub mie_scattering: [f32; 4],
    pub mie_extinction: [f32; 4],
    pub ozone_absorption: [f32; 4],
    pub ground_albedo: [f32; 4],
    pub sun_illuminance: [f32; 4],
    pub sun_direction: [f32; 4],
    pub camera_position: [f32; 4],
    pub style: [f32; 4],
    pub options: [f32; 4],
    pub extra: [f32; 4],
}

impl AtmosphereUniforms {
    pub fn new(
        model: &AtmosphereModel,
        settings: &AtmosphereSettings,
        frame: &FrameContext,
    ) -> Self {
        let sun = frame.sun.direction.normalize_or(glam::DVec3::Y).as_vec3();
        let color = blackbody_rgb(frame.sun.temperature_k);
        let lux = frame.sun.illuminance_lux.max(0.0);
        let camera = frame.camera.position;
        let camera_r = camera.length();
        let top = f64::from(model.top_radius_m);
        let bottom = model.bottom_radius_m;
        let froxel_depth = 2.0
            * (model.top_radius_m.powi(2) - bottom * bottom)
                .max(1.0)
                .sqrt();
        let inside = camera_r < top;
        let extend = |v: [f32; 3], w: f32| [v[0], v[1], v[2], w];
        Self {
            rayleigh_scattering: extend(model.rayleigh_scattering, bottom),
            mie_scattering: extend(model.mie_scattering, model.top_radius_m),
            mie_extinction: extend(model.mie_extinction, model.mie_g),
            ozone_absorption: extend(model.ozone_absorption, model.rayleigh_scale_height_m),
            ground_albedo: extend(settings.ground_albedo, model.mie_scale_height_m),
            sun_illuminance: extend(color.map(|c| c * lux), model.ozone_center_m),
            sun_direction: [sun.x, sun.y, sun.z, model.ozone_half_width_m],
            camera_position: [
                camera.x as f32,
                camera.y as f32,
                camera.z as f32,
                camera_r as f32,
            ],
            style: [
                settings.rim_strength.max(0.0),
                settings.sun_angular_radius_deg.to_radians().max(1e-4),
                settings
                    .terminator_softness_deg
                    .to_radians()
                    .sin()
                    .max(1e-4),
                froxel_depth,
            ],
            options: [
                settings.view_steps.clamp(4, 64) as f32,
                settings.star_luminance.max(0.0),
                settings.debug as u32 as f32,
                settings.multi_scattering.max(0.0),
            ],
            extra: [
                f32::from(u8::from(inside)),
                settings.debug_slice.min(AERIAL_SIZE - 1) as f32,
                settings.disk_haze.clamp(0.0, 1.0),
                0.0,
            ],
        }
    }
}

/// Clé de recalcul des LUTs statiques : elles ne dépendent que du modèle (pas du soleil, appliqué à l'usage).
#[derive(Clone, Copy, PartialEq)]
struct StaticKey {
    model: AtmosphereModel,
    ground_albedo: [f32; 3],
    multi_scattering: f32,
    terminator_softness_deg: f32,
}

fn texture(
    device: &wgpu::Device,
    label: &str,
    size: (u32, u32, u32),
    dimension: wgpu::TextureDimension,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: size.2,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension,
        format: LUT_FORMAT,
        usage: wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());
    (texture, view)
}

fn view_entry(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(
                std::mem::size_of::<AtmosphereUniforms>() as u64
            ),
        },
        count: None,
    }
}

fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn sampled_entry(
    binding: u32,
    dimension: wgpu::TextureViewDimension,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: dimension,
            multisampled: false,
        },
        count: None,
    }
}

fn storage_entry(
    binding: u32,
    dimension: wgpu::TextureViewDimension,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: LUT_FORMAT,
            view_dimension: dimension,
        },
        count: None,
    }
}

/// Layout du groupe 0 identique à celui du graphe (`FrameUniforms`), comme `tess-post`.
pub fn frame_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("atmosphere-frame-layout"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<FrameUniforms>() as u64),
            },
            count: None,
        }],
    })
}

/// Pipeline compute `main` d'un programme composé, groupes [frame, layouts...].
pub fn compute_pipeline(
    device: &wgpu::Device,
    label: &str,
    source: String,
    layouts: &[&wgpu::BindGroupLayout],
) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let layouts: Vec<Option<&wgpu::BindGroupLayout>> = layouts.iter().map(|l| Some(*l)).collect();
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &layouts,
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    })
}

struct LutStep {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    workgroups: (u32, u32, u32),
}

impl LutStep {
    fn dispatch(&self, pass: &mut wgpu::ComputePass<'_>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(1, &self.bind_group, &[]);
        pass.dispatch_workgroups(self.workgroups.0, self.workgroups.1, self.workgroups.2);
    }
}

struct Inner {
    controls: AtmosphereControls,
    radius: RadiusSource,
    width: u32,
    height: u32,
    uniforms: wgpu::Buffer,
    textures: Vec<wgpu::Texture>,
    read_layout: wgpu::BindGroupLayout,
    read_bind_group: wgpu::BindGroup,
    static_steps: [LutStep; 3],
    camera_steps: [LutStep; 2],
    sky_layout: wgpu::BindGroupLayout,
    sky_pipeline: wgpu::ComputePipeline,
    static_key: Cell<Option<StaticKey>>,
    settings: RefCell<AtmosphereSettings>,
    model: Cell<Option<AtmosphereModel>>,
    pass_ids: Cell<[Option<PassId>; 2]>,
    sky_ids: Cell<Option<(ResourceId, ResourceId)>>,
}

/// Ressources GPU de l'atmosphère, partagées entre ses features et `tess-lighting` (clonage bon marché).
#[derive(Clone)]
pub struct Atmosphere {
    inner: Rc<Inner>,
}

impl Atmosphere {
    pub fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        controls: AtmosphereControls,
        radius: RadiusSource,
    ) -> Self {
        use wgpu::TextureDimension as Dim;
        use wgpu::TextureViewDimension as View;
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("atmosphere-uniforms"),
            size: std::mem::size_of::<AtmosphereUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (t_tex, t_view) = texture(
            device,
            "atmosphere-transmittance-lut",
            (TRANSMITTANCE_SIZE.0, TRANSMITTANCE_SIZE.1, 1),
            Dim::D2,
        );
        let (ms_tex, ms_view) = texture(
            device,
            "atmosphere-multiscatter-lut",
            (MULTISCATTER_SIZE, MULTISCATTER_SIZE, 1),
            Dim::D2,
        );
        let (sv_tex, sv_view) = texture(
            device,
            "atmosphere-sky-view-lut",
            (SKY_VIEW_SIZE.0, SKY_VIEW_SIZE.1, 1),
            Dim::D2,
        );
        let (irr_tex, irr_view) = texture(
            device,
            "atmosphere-irradiance-lut",
            (
                IRRADIANCE_SIZE * IRRADIANCE_COEFFICIENTS,
                IRRADIANCE_SIZE,
                1,
            ),
            Dim::D2,
        );
        let (aps_tex, aps_view) = texture(
            device,
            "atmosphere-aerial-scattering",
            (AERIAL_SIZE, AERIAL_SIZE, AERIAL_SIZE),
            Dim::D3,
        );
        let (apt_tex, apt_view) = texture(
            device,
            "atmosphere-aerial-transmittance",
            (AERIAL_SIZE, AERIAL_SIZE, AERIAL_SIZE),
            Dim::D3,
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("atmosphere-lut-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let frame = frame_layout(device);

        let read_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("atmosphere-read-layout"),
            entries: &[
                uniform_entry(0),
                sampler_entry(1),
                sampled_entry(2, View::D2),
                sampled_entry(3, View::D2),
                sampled_entry(4, View::D2),
                sampled_entry(5, View::D2),
                sampled_entry(6, View::D3),
                sampled_entry(7, View::D3),
            ],
        });
        let uniform_binding = wgpu::BindGroupEntry {
            binding: 0,
            resource: uniforms.as_entire_binding(),
        };
        let sampler_binding = wgpu::BindGroupEntry {
            binding: 1,
            resource: wgpu::BindingResource::Sampler(&sampler),
        };
        let read_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("atmosphere-read-bind-group"),
            layout: &read_layout,
            entries: &[
                uniform_binding.clone(),
                sampler_binding.clone(),
                view_entry(2, &t_view),
                view_entry(3, &ms_view),
                view_entry(4, &sv_view),
                view_entry(5, &irr_view),
                view_entry(6, &aps_view),
                view_entry(7, &apt_view),
            ],
        });

        // Étapes de génération : groupe 1 = uniformes (+ échantillonneur et LUTs lues) + sorties en stockage.
        let step = |label: &str,
                    shader: Shader,
                    inputs: &[&wgpu::TextureView],
                    outputs: &[(&wgpu::TextureView, View)],
                    workgroups: (u32, u32, u32)| {
            let mut entries = vec![uniform_entry(0)];
            if !inputs.is_empty() {
                entries.push(sampler_entry(1));
            }
            for (i, _) in inputs.iter().enumerate() {
                entries.push(sampled_entry(2 + i as u32, View::D2));
            }
            for (i, (_, dim)) in outputs.iter().enumerate() {
                entries.push(storage_entry(8 + i as u32, *dim));
            }
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries: &entries,
            });
            let mut bindings = vec![uniform_binding.clone()];
            if !inputs.is_empty() {
                bindings.push(sampler_binding.clone());
            }
            for (i, view) in inputs.iter().enumerate() {
                bindings.push(view_entry(2 + i as u32, view));
            }
            for (i, (view, _)) in outputs.iter().enumerate() {
                bindings.push(view_entry(8 + i as u32, view));
            }
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &layout,
                entries: &bindings,
            });
            let pipeline =
                compute_pipeline(device, label, shader_source(shader), &[&frame, &layout]);
            LutStep {
                pipeline,
                bind_group,
                workgroups,
            }
        };
        let static_steps = [
            step(
                "atmosphere-transmittance",
                Shader::Transmittance,
                &[],
                &[(&t_view, View::D2)],
                (
                    TRANSMITTANCE_SIZE.0.div_ceil(8),
                    TRANSMITTANCE_SIZE.1.div_ceil(8),
                    1,
                ),
            ),
            step(
                "atmosphere-multiscatter",
                Shader::MultiScattering,
                &[&t_view],
                &[(&ms_view, View::D2)],
                (MULTISCATTER_SIZE, MULTISCATTER_SIZE, 1),
            ),
            step(
                "atmosphere-irradiance",
                Shader::Irradiance,
                &[&t_view, &ms_view],
                &[(&irr_view, View::D2)],
                (IRRADIANCE_SIZE, IRRADIANCE_SIZE, 1),
            ),
        ];
        let camera_steps = [
            step(
                "atmosphere-sky-view",
                Shader::SkyView,
                &[&t_view, &ms_view],
                &[(&sv_view, View::D2)],
                (SKY_VIEW_SIZE.0.div_ceil(8), SKY_VIEW_SIZE.1.div_ceil(8), 1),
            ),
            step(
                "atmosphere-aerial-perspective",
                Shader::Aerial,
                &[&t_view, &ms_view],
                &[(&aps_view, View::D3), (&apt_view, View::D3)],
                (AERIAL_SIZE / 4, AERIAL_SIZE / 4, AERIAL_SIZE / 4),
            ),
        ];

        let sky_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("atmosphere-sky-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: View::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: View::D2,
                    },
                    count: None,
                },
            ],
        });
        let sky_pipeline = compute_pipeline(
            device,
            "atmosphere-sky",
            shader_source(Shader::Sky),
            &[&frame, &read_layout, &sky_layout],
        );

        Self {
            inner: Rc::new(Inner {
                controls,
                radius,
                width,
                height,
                uniforms,
                textures: vec![t_tex, ms_tex, sv_tex, irr_tex, aps_tex, apt_tex],
                read_layout,
                read_bind_group,
                static_steps,
                camera_steps,
                sky_layout,
                sky_pipeline,
                static_key: Cell::new(None),
                settings: RefCell::new(AtmosphereSettings::default()),
                model: Cell::new(None),
                pass_ids: Cell::new([None, None]),
                sky_ids: Cell::new(None),
            }),
        }
    }

    /// Feature des passes `atmosphere.luts` et `atmosphere.camera_luts` (à enregistrer avant la planète).
    pub fn luts_feature(&self) -> Box<dyn RenderFeature> {
        Box::new(LutsFeature {
            atmosphere: self.clone(),
        })
    }

    /// Feature de la passe `atmosphere.sky` (à enregistrer après `lighting.deferred`).
    pub fn sky_feature(&self) -> Box<dyn RenderFeature> {
        Box::new(SkyFeature {
            atmosphere: self.clone(),
        })
    }

    /// Layout du groupe 1 de lecture (uniformes, échantillonneur, LUTs) pour les passes qui composent l'image.
    pub fn read_layout(&self) -> &wgpu::BindGroupLayout {
        &self.inner.read_layout
    }

    pub fn read_bind_group(&self) -> &wgpu::BindGroup {
        &self.inner.read_bind_group
    }

    /// Passes des LUTs déclarées (après `luts_feature().declare`) : dépendances explicites des passes lectrices.
    pub fn lut_passes(&self) -> impl Iterator<Item = PassId> {
        self.inner.pass_ids.get().into_iter().flatten()
    }

    pub fn controls(&self) -> &AtmosphereControls {
        &self.inner.controls
    }

    /// Modèle physique de l'image en cours (après `atmosphere.luts`).
    pub fn model(&self) -> Option<AtmosphereModel> {
        self.inner.model.get()
    }

    /// Texture d'une LUT (tests, captures) : 0 transmittance, 1 diffusion multiple, 2 vue du ciel, 3 irradiance,
    /// 4 froxels diffusion, 5 froxels transmittance.
    pub fn lut_texture(&self, index: usize) -> Option<&wgpu::Texture> {
        self.inner.textures.get(index)
    }

    fn execute_luts(&self, context: &mut PassContext<'_, '_>) {
        let inner = &self.inner;
        let settings = inner.controls.settings();
        let radius_m = (inner.radius)();
        let model = AtmosphereModel::new(&settings.params, radius_m);
        let uniforms = AtmosphereUniforms::new(&model, &settings, context.frame);
        context
            .queue
            .write_buffer(&inner.uniforms, 0, bytemuck::bytes_of(&uniforms));
        inner.model.set(Some(model));
        let key = StaticKey {
            model,
            ground_albedo: settings.ground_albedo,
            multi_scattering: settings.multi_scattering,
            terminator_softness_deg: settings.terminator_softness_deg,
        };
        let dirty = settings.always_recompute || inner.static_key.get() != Some(key);
        let camera_r = context.frame.camera.position.length();
        {
            let mut state = inner.controls.lock();
            state.readout.camera_altitude_m = camera_r - radius_m;
            state.readout.camera_inside = camera_r < f64::from(model.top_radius_m);
            state.readout.radius_m = radius_m;
            if dirty {
                state.readout.static_lut_updates += 1;
            }
        }
        *inner.settings.borrow_mut() = settings;
        if !dirty {
            return;
        }
        inner.static_key.set(Some(key));
        let mut pass = context
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(PASS_LUTS),
                timestamp_writes: None,
            });
        pass.set_bind_group(0, context.frame_uniforms, &[]);
        for step in &inner.static_steps {
            step.dispatch(&mut pass);
        }
    }

    fn execute_camera_luts(&self, context: &mut PassContext<'_, '_>) {
        let inner = &self.inner;
        let settings = inner.settings.borrow();
        let inside = inner.controls.readout().camera_inside;
        let debug = matches!(
            settings.debug,
            LutDebug::SkyView | LutDebug::AerialScattering | LutDebug::AerialTransmittance
        );
        if !inside && !debug {
            return;
        }
        let mut pass = context
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(PASS_CAMERA_LUTS),
                timestamp_writes: None,
            });
        pass.set_bind_group(0, context.frame_uniforms, &[]);
        for step in &inner.camera_steps {
            step.dispatch(&mut pass);
        }
    }

    fn execute_sky(&self, context: &mut PassContext<'_, '_>) {
        let inner = &self.inner;
        let (depth, color) = inner.sky_ids.get().expect("ressources du ciel déclarées");
        let view = |id: ResourceId| match context.resources.get(id.0) {
            Some(ResolvedResource::Texture(view)) => *view,
            _ => panic!("texture {id:?} non résolue"),
        };
        let bind_group = context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(PASS_SKY),
                layout: &inner.sky_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(view(depth)),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(view(color)),
                    },
                ],
            });
        let mut pass = context
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(PASS_SKY),
                timestamp_writes: None,
            });
        pass.set_pipeline(&inner.sky_pipeline);
        pass.set_bind_group(0, context.frame_uniforms, &[]);
        pass.set_bind_group(1, &inner.read_bind_group, &[]);
        pass.set_bind_group(2, &bind_group, &[]);
        pass.dispatch_workgroups(inner.width.div_ceil(8), inner.height.div_ceil(8), 1);
    }
}

struct LutsFeature {
    atmosphere: Atmosphere,
}

impl RenderFeature for LutsFeature {
    fn name(&self) -> &'static str {
        "atmosphere.luts"
    }

    fn declare(&self, graph: &mut GraphBuilder) {
        // LUTs persistantes hors graphe : passes à effet de bord, ordonnées par dépendances explicites.
        let luts = graph.add_pass(PASS_LUTS, PassKind::Compute, true);
        let camera = graph.add_pass(PASS_CAMERA_LUTS, PassKind::Compute, true);
        graph.depends_on(camera, luts);
        self.atmosphere
            .inner
            .pass_ids
            .set([Some(luts), Some(camera)]);
    }

    fn execute(&self, context: &mut PassContext<'_, '_>) {
        match context.pass_name {
            PASS_LUTS => self.atmosphere.execute_luts(context),
            PASS_CAMERA_LUTS => self.atmosphere.execute_camera_luts(context),
            other => panic!("passe atmosphère inconnue {other}"),
        }
    }
}

struct SkyFeature {
    atmosphere: Atmosphere,
}

impl RenderFeature for SkyFeature {
    fn name(&self) -> &'static str {
        "atmosphere.sky"
    }

    fn declare(&self, graph: &mut GraphBuilder) {
        let depth = graph.shared("scene.depth");
        let color = graph.shared("scene.color");
        let pass = graph.add_pass(PASS_SKY, PassKind::Compute, false);
        graph.read(pass, depth);
        graph.write(pass, color);
        for lut in self.atmosphere.lut_passes() {
            graph.depends_on(pass, lut);
        }
        self.atmosphere.inner.sky_ids.set(Some((depth, color)));
    }

    fn execute(&self, context: &mut PassContext<'_, '_>) {
        self.atmosphere.execute_sky(context);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniforms_layout_matches_wgsl() {
        assert_eq!(std::mem::size_of::<AtmosphereUniforms>(), 11 * 16);
        let common = include_str!("shaders/common.wgsli");
        let fields = common
            .split("struct AtmosphereUniforms {")
            .nth(1)
            .and_then(|s| s.split("};").next())
            .expect("struct WGSL");
        assert_eq!(fields.matches(": vec4<f32>,").count(), 11);
    }

    #[test]
    fn composed_shaders_validate_with_naga() {
        for shader in Shader::ALL {
            let source = shader_source(shader);
            let name = format!("{shader:?}");
            let module = naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string_with_path(&source, &name)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string_with_path(&source, &name)));
        }
    }

    #[test]
    fn wgsl_sizes_mirror_rust() {
        let common = include_str!("shaders/common.wgsli");
        assert!(common.contains(&format!(
            "TRANSMITTANCE_LUT_SIZE: vec2<f32> = vec2<f32>({}.0, {}.0)",
            TRANSMITTANCE_SIZE.0, TRANSMITTANCE_SIZE.1
        )));
        assert!(common.contains(&format!(
            "MULTISCATTER_LUT_SIZE: f32 = {MULTISCATTER_SIZE}.0"
        )));
        assert!(common.contains(&format!(
            "SKY_VIEW_LUT_SIZE: vec2<f32> = vec2<f32>({}.0, {}.0)",
            SKY_VIEW_SIZE.0, SKY_VIEW_SIZE.1
        )));
        assert!(common.contains(&format!("IRRADIANCE_LUT_SIZE: f32 = {IRRADIANCE_SIZE}.0")));
        assert!(common.contains(&format!("AP_SLICES: f32 = {AERIAL_SIZE}.0")));
    }
}
