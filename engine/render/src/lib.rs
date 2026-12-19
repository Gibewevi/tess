//! Graphe de rendu et contexte de frame du moteur.

mod graph;
mod metrics;

pub use graph::{
    BufferDesc, CompiledGraph, GraphBuilder, GraphError, ImportedTexture, PassContext, PassId,
    PassKind, RenderFeature, RenderGraph, ResolvedResource, ResourceId, TextureDesc,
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
