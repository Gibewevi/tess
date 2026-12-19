//! Enregistrement central des fonctionnalités dans l'ordre de `docs/rendering.md`.
use tess_render::{RenderFeature, RenderGraph};

/// Pipeline du viewer : la démo produit `scene.color` (fond provisoire), la planète écrit le G-buffer (et ses vues de
/// debug dans `scene.color`), puis la feature post (exposition + AgX) écrit la swapchain. Les features P1 restantes
/// s'insèrent avant `post` dans l'ordre LUTs, lighting, sky.
pub fn build(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    surface_format: wgpu::TextureFormat,
) -> RenderGraph {
    let features: Vec<Box<dyn RenderFeature>> = vec![
        crate::demo::gradient_feature(device, width, height),
        Box::new(tess_planet::PlanetFeature::new(
            device,
            width,
            height,
            crate::panels::planet::controls(),
        )),
        crate::panels::post::feature(device, width, height, surface_format),
    ];
    RenderGraph::new(features).expect("graphe du viewer valide")
}
