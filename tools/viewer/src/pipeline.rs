//! Enregistrement central des fonctionnalités dans l'ordre de `docs/rendering.md`.
use tess_render::{DebugPresent, RenderFeature, RenderGraph};

/// Pipeline du viewer : la démo produit `scene.color`, les features P1 s'insèrent dans l'ordre LOD, LUTs,
/// G-buffer, lighting, sky et post, puis DebugPresent affiche `scene.color`.
pub fn build(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    surface_format: wgpu::TextureFormat,
) -> RenderGraph {
    let features: Vec<Box<dyn RenderFeature>> = vec![
        crate::demo::demo_feature(device, width, height),
        Box::new(tess_planet::PlanetFeature::new(
            device,
            width,
            height,
            crate::panels::planet::controls(),
        )),
        Box::new(DebugPresent::new(device, width, height, surface_format)),
    ];
    RenderGraph::new(features).expect("graphe du viewer valide")
}
