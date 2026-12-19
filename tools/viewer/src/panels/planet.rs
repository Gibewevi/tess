//! Sous-panneau egui de la planète (T1.1, T1.2) : seed, rayon, relief (mer, montagnes, exagération), LOD, gel de
//! la sélection, statistiques de sélection et de génération.
use std::sync::{Arc, Mutex, OnceLock};
use tess_planet::{PlanetControls, SharedPlanetControls};

/// État partagé panneau ↔ `PlanetFeature`, conservé entre reconstructions du graphe (redimensionnement).
pub fn controls() -> SharedPlanetControls {
    static CONTROLS: OnceLock<SharedPlanetControls> = OnceLock::new();
    CONTROLS
        .get_or_init(|| Arc::new(Mutex::new(PlanetControls::default())))
        .clone()
}

pub fn draw(ui: &mut egui::Ui) {
    let shared = controls();
    let Ok(mut controls) = shared.lock() else {
        return;
    };
    let PlanetControls {
        settings, stats, ..
    } = &mut *controls;
    egui::CollapsingHeader::new("Planète (T1.2)")
        .default_open(true)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("Seed relief");
                ui.add(egui::DragValue::new(&mut settings.seed).speed(1.0));
            });
            ui.add(
                egui::Slider::new(&mut settings.radius_km, 10.0..=1_000.0)
                    .logarithmic(true)
                    .text("rayon")
                    .suffix(" km"),
            );
            ui.add(
                egui::Slider::new(&mut settings.relief_exaggeration, 0.0..=3.0)
                    .text("exagération relief"),
            );
            ui.add(egui::Slider::new(&mut settings.water_fraction, 0.0..=1.0).text("part d'eau"));
            ui.add(egui::Slider::new(&mut settings.mountain_amount, 0.0..=1.0).text("montagnes"));
            ui.checkbox(&mut settings.flat_ocean, "Mer plate (avant l'océan A5)");
            if let Some(generation) = &stats.generation {
                ui.monospace(format!(
                    "génération CPU {:>6.0} ms  terres {:.1} %",
                    generation.cpu_ms,
                    generation.land_fraction * 100.0
                ));
            }
            ui.add(egui::Slider::new(&mut settings.max_level, 0..=18).text("LOD max"));
            ui.add(egui::Slider::new(&mut settings.lod_factor, 2.5..=12.0).text("facteur LOD"));
            ui.checkbox(&mut settings.freeze_lod, "Figer la sélection LOD");
            ui.monospace(format!(
                "altitude caméra {:>10.1} km",
                stats.camera_altitude_m / 1_000.0
            ));
            ui.monospace(format!("nœuds testés    {:>6}", stats.tested));
            ui.monospace(format!(
                "écartés frustum {:>6}  horizon {:>6}",
                stats.culled_frustum, stats.culled_horizon
            ));
            ui.monospace(format!(
                "tuiles dessinées {:>5}  ({:.1} % de la sphère)",
                stats.drawn,
                stats.area_fraction * 100.0
            ));
            ui.monospace(format!("  dont morphées   {:>5}", stats.drawn_morphed));
            if stats.overflow > 0 {
                ui.colored_label(
                    egui::Color32::YELLOW,
                    format!("dépassement de capacité : {}", stats.overflow),
                );
            }
            let levels: Vec<String> = stats
                .drawn_per_level
                .iter()
                .enumerate()
                .filter(|(_, &n)| n > 0)
                .map(|(level, n)| format!("L{level}:{n}"))
                .collect();
            ui.label(levels.join(" "));
        });
}
