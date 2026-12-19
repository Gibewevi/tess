//! Sous-panneau « Post / tone mapping » (T1.4, T1.7c) : look AgX, adaptation, histogramme, mesure pondérée
//! (centre, ciel, fond spatial, hautes lumières, biais) et mesure d'exposition.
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
        ui.separator();
        ui.label("Mesure pondérée");
        ui.add(
            egui::Slider::new(&mut settings.meter_bias_ev, -3.0..=3.0)
                .text("biais posemètre")
                .suffix(" EV"),
        );
        ui.add(
            egui::Slider::new(&mut settings.centre_sigma, 0.1..=3.0).text("σ centre (½ hauteur)"),
        );
        ui.add(egui::Slider::new(&mut settings.centre_edge_weight, 0.0..=1.0).text("poids bord"));
        ui.add(egui::Slider::new(&mut settings.sky_weight, 0.0..=1.0).text("poids ciel"));
        ui.add(
            egui::Slider::new(&mut settings.space_floor_log2, -12.0..=12.0)
                .text("seuil espace log2 cd/m²"),
        );
        ui.add(
            egui::Slider::new(&mut settings.highlight_fraction, 0.0..=0.2)
                .text("fraction hautes lumières"),
        );
        ui.add(
            egui::Slider::new(&mut settings.highlight_max_ev, 0.0..=6.5)
                .text("hautes lumières max")
                .suffix(" EV"),
        );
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
                let highlight = readout
                    .highlight_ev100
                    .map_or_else(|| "—".to_owned(), |ev| format!("{ev:.2}"));
                ui.label(format!(
                    "posemètre {:.2}  hautes lumières {highlight}",
                    readout.meter_ev100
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
