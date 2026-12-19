//! Sous-panneau « Post / tone mapping » (T1.4) : look AgX, adaptation, histogramme et mesure d'exposition.
//! Le mode (auto/manuel) et la compensation restent dans la section « Exposition » de `ui.rs`
//! (ils passent par `FrameContext::exposure`).
use std::sync::OnceLock;
use tess_post::{AgxLook, PostControls, PostProcess, PostTarget};
use tess_render::RenderFeature;

/// Poignée unique : les réglages survivent aux reconstructions du graphe (redimensionnement).
pub fn controls() -> &'static PostControls {
    static CONTROLS: OnceLock<PostControls> = OnceLock::new();
    CONTROLS.get_or_init(PostControls::default)
}

/// Feature post écrivant la swapchain importée sous le nom `surface`.
pub fn feature(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    surface_format: wgpu::TextureFormat,
) -> Box<dyn RenderFeature> {
    let target = PostTarget {
        name: "surface",
        width,
        height,
        format: surface_format,
    };
    Box::new(PostProcess::new(device, target, controls().clone()))
}

pub fn draw(ui: &mut egui::Ui) {
    let controls = controls();
    let mut settings = controls.settings();
    ui.collapsing("Post / tone mapping (AgX)", |ui| {
        ui.horizontal(|ui| {
            ui.label("Look");
            ui.radio_value(&mut settings.look, AgxLook::Base, "Base");
            ui.radio_value(&mut settings.look, AgxLook::Punchy, "Punchy");
        });
        ui.add(
            egui::Slider::new(&mut settings.speed_up, 0.05..=10.0)
                .logarithmic(true)
                .text("adaptation ↑")
                .suffix(" /s"),
        );
        ui.add(
            egui::Slider::new(&mut settings.speed_down, 0.05..=10.0)
                .logarithmic(true)
                .text("adaptation ↓")
                .suffix(" /s"),
        );
        ui.add(egui::Slider::new(&mut settings.low_fraction, 0.0..=0.9).text("percentile bas"));
        ui.add(egui::Slider::new(&mut settings.high_fraction, 0.1..=1.0).text("percentile haut"));
        settings.high_fraction = settings.high_fraction.max(settings.low_fraction + 0.01);
        ui.add(egui::Slider::new(&mut settings.min_log2, -20.0..=0.0).text("histo min log2"));
        ui.add(egui::Slider::new(&mut settings.max_log2, 4.0..=24.0).text("histo max log2"));
        match controls.readout() {
            Some(readout) => {
                ui.label(format!(
                    "EV100 {:.2} (cible {:.2})",
                    readout.ev100, readout.target_ev100
                ));
                ui.label(format!(
                    "L moyenne {:.3e} cd/m²  ×{:.3e}",
                    readout.average_luminance, readout.exposure
                ));
                ui.label(format!("pixels mesurés {}", readout.pixel_count));
            }
            None => {
                ui.label("Mesure d'exposition en attente…");
            }
        }
    });
    controls.set_settings(settings);
}
