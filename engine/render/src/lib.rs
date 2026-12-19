//! Graphe de rendu et contexte de frame du moteur.

mod debug_present;
mod graph;
mod metrics;

pub use debug_present::DebugPresent;
pub use graph::{
    BufferDesc, CompiledGraph, GraphBuilder, GraphError, ImportedTexture, PassContext, PassId,
    PassKind, RenderFeature, RenderGraph, ResolvedResource, ResourceId, SharedResourceDesc,
    TextureDesc,
};
pub use metrics::{FrameMetrics, PassMetrics, TimestampFrame, TimestampProfiler};

use glam::{Mat4, UVec2, Vec2};
use tess_world::{CameraState, StarLight};

/// Qualité globale du rendu.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QualityPreset {
    Low,
    Medium,
    High,
    Ultra,
    Cinema,
}

/// Mode d'exposition utilisé par les passes de composition.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ExposureMode {
    Auto { compensation_ev: f32 },
    Manual { ev100: f32 },
}

/// Données partagées par toutes les passes d'une image.
#[derive(Clone, Copy, Debug)]
pub struct FrameContext {
    pub time: f64,
    pub dt: f32,
    pub frame_index: u64,
    pub camera: CameraState,
    pub sun: StarLight,
    pub exposure: ExposureMode,
    pub resolution: UVec2,
    pub quality: QualityPreset,
    pub jitter: Vec2,
    pub prev_view_proj: Mat4,
}

/// Vue de diagnostic présentée à la place de l'image finale.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DebugView {
    #[default]
    Final = 0,
    Albedo = 1,
    Normal = 2,
    Depth = 3,
    Altitude = 4,
    Lod = 5,
}

/// Disposition uniforme stable, alignée sur les règles std140/WGSL.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct FrameUniforms {
    pub view: [f32; 16],
    pub proj: [f32; 16],
    pub view_proj: [f32; 16],
    pub inv_view_proj: [f32; 16],
    pub prev_view_proj: [f32; 16],
    pub camera_pos_high: [f32; 4],
    pub camera_pos_low: [f32; 4],
    pub planet_center_rel: [f32; 3],
    pub planet_radius_m: f32,
    pub sun_dir: [f32; 4],
    pub sun_illuminance: f32,
    pub _sun_illuminance_pad: [f32; 3],
    pub sun_color: [f32; 4],
    pub exposure_ev100: f32,
    pub time_s: f32,
    pub frame_index: u32,
    pub _frame_pad: u32,
    pub resolution: [u32; 2],
    pub jitter: [f32; 2],
    pub debug_view: u32,
    pub _debug_pad: [u32; 3],
}

impl FrameUniforms {
    pub fn from_context(frame: &FrameContext, debug_view: DebugView) -> Self {
        let aspect = frame.resolution.x as f32 / frame.resolution.y.max(1) as f32;
        let view = frame.camera.view_rotation();
        let proj = frame.camera.proj_reverse_z(aspect);
        let view_proj = proj * view;
        let position = frame.camera.position;
        let high = position.as_vec3();
        let low = (position - glam::DVec3::from(high)).as_vec3();
        let exposure_ev100 = match frame.exposure {
            ExposureMode::Auto { compensation_ev } => compensation_ev,
            ExposureMode::Manual { ev100 } => ev100,
        };
        Self {
            view: view.to_cols_array(),
            proj: proj.to_cols_array(),
            view_proj: view_proj.to_cols_array(),
            inv_view_proj: view_proj.inverse().to_cols_array(),
            prev_view_proj: frame.prev_view_proj.to_cols_array(),
            camera_pos_high: [high.x, high.y, high.z, 0.0],
            camera_pos_low: [low.x, low.y, low.z, 0.0],
            planet_center_rel: [-high.x - low.x, -high.y - low.y, -high.z - low.z],
            planet_radius_m: 0.0,
            sun_dir: [
                frame.sun.direction.x as f32,
                frame.sun.direction.y as f32,
                frame.sun.direction.z as f32,
                0.0,
            ],
            sun_illuminance: frame.sun.illuminance_lux,
            _sun_illuminance_pad: [0.0; 3],
            sun_color: [1.0, 1.0, 1.0, 0.0],
            exposure_ev100,
            time_s: frame.time as f32,
            frame_index: frame.frame_index as u32,
            _frame_pad: 0,
            resolution: [frame.resolution.x, frame.resolution.y],
            jitter: [frame.jitter.x, frame.jitter.y],
            debug_view: debug_view as u32,
            _debug_pad: [0; 3],
        }
    }
}

#[cfg(test)]
mod uniforms_tests {
    use super::FrameUniforms;

    #[test]
    fn frame_uniforms_match_std140_alignment() {
        assert_eq!(std::mem::align_of::<FrameUniforms>(), 16);
        assert_eq!(std::mem::size_of::<FrameUniforms>(), 464);
    }
}
