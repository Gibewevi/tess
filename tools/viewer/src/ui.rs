//! Panneau egui du viewer et réglages qui alimentent le `FrameContext`.
use glam::DVec3;
use tess_render::{DebugView, ExposureMode, FrameMetrics, QualityPreset};
use tess_world::{PlanetFamily, StarLight};

use crate::orbit::{OrbitCamera, MAX_DISTANCE_M, MIN_DISTANCE_M};

const FAMILIES: [(PlanetFamily, &str); 5] = [
    (PlanetFamily::Archipel, "Archipel"),
    (PlanetFamily::Oceanique, "Océanique"),
    (PlanetFamily::Temperee, "Tempérée"),
    (PlanetFamily::Aride, "Aride"),
    (PlanetFamily::Froide, "Froide"),
];

const QUALITIES: [(QualityPreset, &str); 5] = [
    (QualityPreset::Low, "Low"),
    (QualityPreset::Medium, "Medium"),
    (QualityPreset::High, "High"),
    (QualityPreset::Ultra, "Ultra"),
    (QualityPreset::Cinema, "Cinema"),
];

/// Réglages édités dans le panneau.
#[derive(Clone, Debug, PartialEq)]
pub struct ViewerSettings {
    pub seed: u64,
    pub family: PlanetFamily,
    pub sun_azimuth_deg: f64,
    pub sun_elevation_deg: f64,
    pub sun_illuminance_lux: f32,
    pub sun_temperature_k: f32,
    pub exposure_auto: bool,
    pub auto_compensation_ev: f32,
    pub manual_ev100: f32,
    pub quality: QualityPreset,
    pub debug_view: DebugView,
}

impl Default for ViewerSettings {
    fn default() -> Self {
        Self {
            seed: 1,
            family: PlanetFamily::Temperee,
            sun_azimuth_deg: 30.0,
            sun_elevation_deg: 35.0,
            sun_illuminance_lux: 100_000.0,
            sun_temperature_k: 5_778.0,
            exposure_auto: true,
            auto_compensation_ev: 0.0,
            manual_ev100: 15.0,
            quality: QualityPreset::High,
            debug_view: DebugView::Final,
        }
    }
}

impl ViewerSettings {
    /// Direction unitaire vers le soleil (Y vers le haut ; azimut 0° = +Z, 90° = +X).
    pub fn sun_direction(&self) -> DVec3 {
        let (sin_az, cos_az) = self.sun_azimuth_deg.to_radians().sin_cos();
        let (sin_el, cos_el) = self.sun_elevation_deg.to_radians().sin_cos();
        DVec3::new(cos_el * sin_az, sin_el, cos_el * cos_az)
    }

    pub fn sun(&self) -> StarLight {
        StarLight {
            direction: self.sun_direction(),
            illuminance_lux: self.sun_illuminance_lux,
            temperature_k: self.sun_temperature_k,
        }
    }

    pub fn exposure(&self) -> ExposureMode {
        if self.exposure_auto {
            ExposureMode::Auto {
                compensation_ev: self.auto_compensation_ev,
            }
        } else {
            ExposureMode::Manual {
                ev100: self.manual_ev100,
            }
        }
    }
}

/// Statistiques affichées (dernière mesure GPU disponible, N-2).
#[derive(Default)]
pub struct Stats {
    pub frame_ms: f32,
    pub egui_cpu_ms: f32,
    pub last: Option<FrameMetrics>,
    pub timestamps_available: bool,
}

/// Actions demandées par l'utilisateur pendant l'image.
#[derive(Default)]
pub struct UiActions {
    pub capture: bool,
}

pub fn draw(
    ui: &mut egui::Ui,
    settings: &mut ViewerSettings,
    camera: &mut OrbitCamera,
    stats: &Stats,
    capture_status: &str,
) -> UiActions {
    let mut actions = UiActions::default();
    egui::Panel::left("tess-controls")
        .resizable(false)
        .default_size(300.0)
        .show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.heading("TESS viewer");
                ui.separator();

                ui.label("Planète");
                ui.horizontal(|ui| {
                    ui.label("Seed");
                    ui.add(egui::DragValue::new(&mut settings.seed).speed(1.0));
                });
                let family_name = FAMILIES
                    .iter()
                    .find(|(family, _)| *family == settings.family)
                    .map_or("?", |(_, name)| name);
                egui::ComboBox::from_label("Famille")
                    .selected_text(family_name)
                    .show_ui(ui, |ui| {
                        for (family, name) in FAMILIES {
                            ui.selectable_value(&mut settings.family, family, name);
                        }
                    });
                ui.separator();
                crate::panels::planet::draw(ui);
                crate::panels::atmosphere::draw(ui);
                ui.separator();

                let debug_name = match settings.debug_view {
                    DebugView::Final => "Final",
                    DebugView::Albedo => "Albedo",
                    DebugView::Normal => "Normal",
                    DebugView::Depth => "Depth",
                    DebugView::Altitude => "Altitude",
                    DebugView::Lod => "LOD",
                };
                egui::ComboBox::from_label("Vue de debug")
                    .selected_text(debug_name)
                    .show_ui(ui, |ui| {
                        for (view, name) in [
                            (DebugView::Final, "Final"),
                            (DebugView::Albedo, "Albedo"),
                            (DebugView::Normal, "Normales"),
                            (DebugView::Depth, "Profondeur"),
                            (DebugView::Altitude, "Altitude"),
                            (DebugView::Lod, "LOD"),
                        ] {
                            ui.selectable_value(&mut settings.debug_view, view, name);
                        }
                    });
                ui.separator();

                ui.label("Caméra orbitale (glisser / molette)");
                let mut distance_km = camera.distance_m / 1_000.0;
                let response = ui.add(
                    egui::Slider::new(
                        &mut distance_km,
                        MIN_DISTANCE_M / 1_000.0..=MAX_DISTANCE_M / 1_000.0,
                    )
                    .logarithmic(true)
                    .text("distance")
                    .suffix(" km"),
                );
                if response.changed() {
                    camera.distance_m = distance_km * 1_000.0;
                    camera.stop();
                }
                ui.label(format!(
                    "lacet {:.1}°  tangage {:.1}°",
                    camera.yaw_rad.to_degrees(),
                    camera.pitch_rad.to_degrees()
                ));
                if ui.button("Réinitialiser la caméra").clicked() {
                    *camera = OrbitCamera::default();
                }
                ui.separator();

                ui.label("Soleil");
                ui.add(
                    egui::Slider::new(&mut settings.sun_azimuth_deg, 0.0..=360.0)
                        .text("azimut")
                        .suffix("°"),
                );
                ui.add(
                    egui::Slider::new(&mut settings.sun_elevation_deg, -90.0..=90.0)
                        .text("élévation")
                        .suffix("°"),
                );
                ui.add(
                    egui::Slider::new(&mut settings.sun_illuminance_lux, 1.0..=150_000.0)
                        .logarithmic(true)
                        .text("illuminance")
                        .suffix(" lx"),
                );
                ui.add(
                    egui::Slider::new(&mut settings.sun_temperature_k, 1_500.0..=12_000.0)
                        .text("température")
                        .suffix(" K"),
                );
                ui.separator();

                ui.label("Exposition");
                ui.horizontal(|ui| {
                    ui.radio_value(&mut settings.exposure_auto, true, "Auto");
                    ui.radio_value(&mut settings.exposure_auto, false, "Manuelle");
                });
                if settings.exposure_auto {
                    ui.add(
                        egui::Slider::new(&mut settings.auto_compensation_ev, -5.0..=5.0)
                            .text("compensation")
                            .suffix(" EV"),
                    );
                } else {
                    ui.add(
                        egui::Slider::new(&mut settings.manual_ev100, -2.0..=20.0).text("EV100"),
                    );
                }
                crate::panels::post::draw(ui);
                ui.separator();

                let quality_name = QUALITIES
                    .iter()
                    .find(|(quality, _)| *quality == settings.quality)
                    .map_or("?", |(_, name)| name);
                egui::ComboBox::from_label("Qualité")
                    .selected_text(quality_name)
                    .show_ui(ui, |ui| {
                        for (quality, name) in QUALITIES {
                            ui.selectable_value(&mut settings.quality, quality, name);
                        }
                    });
                ui.separator();

                ui.label("Statistiques");
                ui.monospace(format!("image       {:7.3} ms", stats.frame_ms));
                ui.monospace(format!("egui CPU    {:7.3} ms", stats.egui_cpu_ms));
                match &stats.last {
                    Some(metrics) => {
                        ui.monospace(format!("graphe CPU  {:7.3} ms", metrics.cpu_ms));
                        ui.monospace(format!("GPU total   {:7.3} ms", metrics.gpu_total_ms));
                        for pass in &metrics.passes {
                            ui.monospace(format!("  {:<20} {:7.3} ms", pass.name, pass.gpu_ms));
                        }
                        ui.monospace(format!("(image #{})", metrics.frame_index));
                    }
                    None if !stats.timestamps_available => {
                        ui.label("Timestamps GPU indisponibles.");
                    }
                    None => {
                        ui.label("En attente des mesures GPU…");
                    }
                }
                ui.separator();

                if ui.button("Capture PNG").clicked() {
                    actions.capture = true;
                }
                if !capture_status.is_empty() {
                    ui.label(capture_status);
                }
            });
        });
    actions
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sun_direction_is_unit_and_follows_elevation() {
        let mut settings = ViewerSettings {
            sun_elevation_deg: 90.0,
            ..Default::default()
        };
        assert!((settings.sun_direction() - DVec3::Y).length() < 1e-12);
        settings.sun_elevation_deg = 0.0;
        settings.sun_azimuth_deg = 90.0;
        assert!((settings.sun_direction() - DVec3::X).length() < 1e-12);
        assert!((settings.sun().direction.length() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn exposure_mode_matches_toggle() {
        let mut settings = ViewerSettings::default();
        assert_eq!(
            settings.exposure(),
            ExposureMode::Auto {
                compensation_ev: 0.0
            }
        );
        settings.exposure_auto = false;
        assert_eq!(settings.exposure(), ExposureMode::Manual { ev100: 15.0 });
    }
}
