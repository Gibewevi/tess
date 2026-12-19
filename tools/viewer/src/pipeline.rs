//! Enregistrement central des fonctionnalités dans l'ordre de `docs/rendering.md`.
use tess_render::{RenderFeature, RenderGraph};

/// Pipeline du viewer : LUTs de l'atmosphère, planète (G-buffer + vues de debug), éclairage différé
/// (`scene.color`, surface), ciel/limbe (`scene.color`, pixels de ciel), puis post (exposition + AgX) vers la swapchain.
pub fn build(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    surface_format: wgpu::TextureFormat,
) -> RenderGraph {
    let atmosphere = crate::panels::atmosphere::features(device, width, height);
    let features: Vec<Box<dyn RenderFeature>> = vec![
        atmosphere.luts,
        Box::new(tess_planet::PlanetFeature::new(
            device,
            width,
            height,
            crate::panels::planet::controls(),
        )),
        atmosphere.lighting,
        atmosphere.sky,
        crate::panels::post::feature(device, width, height, surface_format),
    ];
    RenderGraph::new(features).expect("graphe du viewer valide")
}
