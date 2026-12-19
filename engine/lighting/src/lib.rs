//! Éclairage différé v0 (T1.3) : passe `lighting.deferred`, qui produit `scene.color` à partir du G-buffer.
//!
//! Lit `gbuffer.albedo`, `gbuffer.normal`, `gbuffer.material`, `scene.depth` et les LUTs de `tess-atmosphere`
//! (groupe 1) ; écrit la radiance des pixels de surface (cd/m²) avec la perspective aérienne. Les pixels de ciel
//! sont écrits ensuite par `atmosphere.sky`. Voir `shaders/deferred.wgsli`.
use std::cell::Cell;
use std::sync::{Arc, Mutex};
use tess_atmosphere::Atmosphere;
use tess_render::{
    GraphBuilder, PassContext, PassKind, RenderFeature, ResolvedResource, ResourceId, TextureDesc,
};

pub const PASS_DEFERRED: &str = "lighting.deferred";

const DEFERRED_WGSL: &str = include_str!("shaders/deferred.wgsli");

/// Source WGSL complète de `lighting.deferred`.
pub fn shader_source() -> String {
    tess_atmosphere::compose_with_atmosphere(DEFERRED_WGSL)
}

/// Réglages de l'éclairage (direction artistique ADR-005 : sol mat, ombres bleu-lilas, enveloppement léger).
#[derive(Clone, Debug, PartialEq)]
pub struct LightingSettings {
    /// Enveloppement du diffus (0 = Lambert strict).
    pub wrap: f32,
    /// Multiplicateur de l'irradiance du ciel (1 = physique).
    pub ambient_strength: f32,
    /// Teinte appliquée à l'irradiance du ciel (ombres bleu-lilas).
    pub shadow_tint: [f32; 3],
    /// Lumière nocturne froide (étoiles), en lux : ordre de grandeur réel (≈ 0,002 lx) pour que la face de nuit reste
    /// sous le seuil de l'histogramme d'exposition (elle ne doit pas piloter l'exposition).
    pub night_lux: f32,
    pub night_color: [f32; 3],
    /// Reflet du soleil sur l'eau (0 = aucun).
    pub water_glint: f32,
    pub water_roughness: f32,
    /// Reflet du ciel sur l'eau.
    pub water_sky_reflection: f32,
}

impl Default for LightingSettings {
    fn default() -> Self {
        Self {
            wrap: 0.15,
            ambient_strength: 1.0,
            shadow_tint: [0.92, 0.9, 1.08],
            night_lux: 0.002,
            night_color: [0.55, 0.65, 1.0],
            water_glint: 1.0,
            water_roughness: 0.28,
            water_sky_reflection: 1.0,
        }
    }
}

/// Poignée partagée panneau ↔ feature.
#[derive(Clone, Default)]
pub struct LightingControls {
    inner: Arc<Mutex<LightingSettings>>,
}

impl LightingControls {
    pub fn settings(&self) -> LightingSettings {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    pub fn set_settings(&self, settings: LightingSettings) {
        *self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = settings;
    }
}

/// Miroir de `LightingUniforms` (deferred.wgsli).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LightingUniforms {
    pub ambient: [f32; 4],
    pub night: [f32; 4],
    pub water: [f32; 4],
}

impl LightingUniforms {
    pub fn new(settings: &LightingSettings) -> Self {
        let night = settings
            .night_color
            .map(|c| c * settings.night_lux.max(0.0));
        Self {
            ambient: [
                settings.shadow_tint[0],
                settings.shadow_tint[1],
                settings.shadow_tint[2],
                settings.ambient_strength.max(0.0),
            ],
            night: [night[0], night[1], night[2], settings.wrap.clamp(0.0, 1.0)],
            water: [
                settings.water_glint.max(0.0),
                settings.water_roughness.clamp(0.02, 1.0),
                0.02,
                settings.water_sky_reflection.max(0.0),
            ],
        }
    }
}

#[derive(Clone, Copy)]
struct Ids {
    albedo: ResourceId,
    normal: ResourceId,
    material: ResourceId,
    depth: ResourceId,
    color: ResourceId,
}

/// Feature `lighting.deferred` : crée `scene.color` (Rgba16Float, stockage + échantillonnage).
pub struct DeferredLighting {
    atmosphere: Atmosphere,
    controls: LightingControls,
    width: u32,
    height: u32,
    uniforms: wgpu::Buffer,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    ids: Cell<Option<Ids>>,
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

impl DeferredLighting {
    pub fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        atmosphere: &Atmosphere,
        controls: LightingControls,
    ) -> Self {
        let unfilterable = wgpu::TextureSampleType::Float { filterable: false };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lighting-deferred-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<LightingUniforms>() as u64,
                        ),
                    },
                    count: None,
                },
                texture_entry(1, unfilterable),
                texture_entry(2, unfilterable),
                texture_entry(3, unfilterable),
                texture_entry(4, wgpu::TextureSampleType::Depth),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let frame = tess_atmosphere::frame_layout(device);
        let pipeline = tess_atmosphere::compute_pipeline(
            device,
            PASS_DEFERRED,
            shader_source(),
            &[&frame, atmosphere.read_layout(), &layout],
        );
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lighting-uniforms"),
            size: std::mem::size_of::<LightingUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            atmosphere: atmosphere.clone(),
            controls,
            width,
            height,
            uniforms,
            layout,
            pipeline,
            ids: Cell::new(None),
        }
    }
}

impl RenderFeature for DeferredLighting {
    fn name(&self) -> &'static str {
        "lighting"
    }

    fn declare(&self, graph: &mut GraphBuilder) {
        let albedo = graph.shared("gbuffer.albedo");
        let normal = graph.shared("gbuffer.normal");
        let material = graph.shared("gbuffer.material");
        let depth = graph.shared("scene.depth");
        let color = graph.create_shared(
            "scene.color",
            TextureDesc::new(
                self.width,
                self.height,
                wgpu::TextureFormat::Rgba16Float,
                wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            ),
        );
        let pass = graph.add_pass(PASS_DEFERRED, PassKind::Compute, false);
        for resource in [albedo, normal, material, depth] {
            graph.read(pass, resource);
        }
        graph.write(pass, color);
        for lut in self.atmosphere.lut_passes() {
            graph.depends_on(pass, lut);
        }
        self.ids.set(Some(Ids {
            albedo,
            normal,
            material,
            depth,
            color,
        }));
    }

    fn execute(&self, context: &mut PassContext<'_, '_>) {
        let ids = self.ids.get().expect("ressources de l'éclairage déclarées");
        let uniforms = LightingUniforms::new(&self.controls.settings());
        context
            .queue
            .write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&uniforms));
        let resources = context.resources;
        let view = |id: ResourceId| match resources.get(id.0) {
            Some(ResolvedResource::Texture(view)) => *view,
            _ => panic!("texture {id:?} non résolue"),
        };
        let texture = |binding, id| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view(id)),
        };
        let bind_group = context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(PASS_DEFERRED),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniforms.as_entire_binding(),
                    },
                    texture(1, ids.albedo),
                    texture(2, ids.normal),
                    texture(3, ids.material),
                    texture(4, ids.depth),
                    texture(5, ids.color),
                ],
            });
        let mut pass = context
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(PASS_DEFERRED),
                timestamp_writes: None,
            });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, context.frame_uniforms, &[]);
        pass.set_bind_group(1, self.atmosphere.read_bind_group(), &[]);
        pass.set_bind_group(2, &bind_group, &[]);
        pass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniforms_layout_matches_wgsl() {
        assert_eq!(std::mem::size_of::<LightingUniforms>(), 3 * 16);
        let fields = DEFERRED_WGSL
            .split("struct LightingUniforms {")
            .nth(1)
            .and_then(|s| s.split("};").next())
            .expect("struct WGSL");
        assert_eq!(fields.matches(": vec4<f32>,").count(), 3);
    }

    #[test]
    fn composed_shader_validates_with_naga() {
        let source = shader_source();
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string_with_path(&source, PASS_DEFERRED)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string_with_path(&source, PASS_DEFERRED)));
    }
}
