//! Enregistrement central des fonctionnalités dans l'ordre de `docs/rendering.md`.
use tess_render::RenderGraph;

/// Pipeline provisoire du viewer : la feature de démo produit `scene.color`, puis DebugPresent l'affiche.
/// Les features P1 seront ajoutées ici dans l'ordre LOD, LUTs, G-buffer, lighting, sky et post.
pub fn build(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    surface_format: wgpu::TextureFormat,
) -> RenderGraph {
    crate::demo::build_demo_graph(device, width, height, surface_format)
}
