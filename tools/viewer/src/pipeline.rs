//! Enregistrement central des fonctionnalités dans l'ordre de `docs/rendering.md`.
use tess_render::{RenderFeature, RenderGraph};

/// Pipeline du viewer : la feature de démo produit `scene.color`, puis la feature post (exposition + AgX)
/// écrit la swapchain. Les features P1 s'insèrent avant `post` dans l'ordre LOD, LUTs, G-buffer, lighting, sky.
pub fn build(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    surface_format: wgpu::TextureFormat,
) -> RenderGraph {
    let features: Vec<Box<dyn RenderFeature>> = vec![
        crate::demo::gradient_feature(device, width, height),
        crate::panels::post::feature(device, width, height, surface_format),
    ];
    RenderGraph::new(features).expect("graphe du viewer valide")
}
