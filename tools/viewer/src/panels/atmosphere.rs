//! Sous-panneau « Atmosphère & lumière » (T1.3) : paramètres physiques (`AtmosphereParams`, fractions de R),
//! direction artistique (limbe, voile du disque, terminateur, ombres teintées, eau), vues de debug des LUTs.
use std::rc::Rc;
use std::sync::OnceLock;
use tess_atmosphere::{Atmosphere, AtmosphereControls, LutDebug};
use tess_lighting::{DeferredLighting, LightingControls};
use tess_render::RenderFeature;

/// Poignées uniques : les réglages survivent aux reconstructions du graphe (redimensionnement).
pub fn atmosphere_controls() -> &'static AtmosphereControls {
    static CONTROLS: OnceLock<AtmosphereControls> = OnceLock::new();
    CONTROLS.get_or_init(AtmosphereControls::default)
}

pub fn lighting_controls() -> &'static LightingControls {
    static CONTROLS: OnceLock<LightingControls> = OnceLock::new();
    CONTROLS.get_or_init(LightingControls::default)
}

/// Features dans l'ordre du graphe : LUTs (avant la planète), éclairage différé et ciel (après la planète).
pub struct Features {
    pub luts: Box<dyn RenderFeature>,
    pub lighting: Box<dyn RenderFeature>,
    pub sky: Box<dyn RenderFeature>,
}

/// Crée l'atmosphère (rayon lu à chaque image dans les réglages de la planète) et l'éclairage.
pub fn features(device: &wgpu::Device, width: u32, height: u32) -> Features {
    let planet = crate::panels::planet::controls();
    let radius = Rc::new(move || {
        planet
            .lock()
            .map(|controls| controls.settings.radius_km * 1_000.0)
            .unwrap_or(tess_planet::DEFAULT_RADIUS_KM * 1_000.0)
    });
    let atmosphere = Atmosphere::new(device, width, height, atmosphere_controls().clone(), radius);
    Features {
        luts: atmosphere.luts_feature(),
        lighting: Box::new(DeferredLighting::new(
            device,
            width,
            height,
            &atmosphere,
            lighting_controls().clone(),
        )),
        sky: atmosphere.sky_feature(),
    }
}

pub fn draw(ui: &mut egui::Ui) {
    let atmosphere = atmosphere_controls();
    let lighting = lighting_controls();
    let mut a = atmosphere.settings();
    let mut l = lighting.settings();
    egui::CollapsingHeader::new("Atmosphère & lumière (T1.3)")
        .default_open(false)
        .show(ui, |ui| {
            ui.label("Atmosphère (fractions de R, ADR-005)");
            let p = &mut a.params;
            ui.add(egui::Slider::new(&mut p.density, 0.0..=10.0).text("densité (Terre = 1)"));
            ui.add(
                egui::Slider::new(&mut p.scale_height_r, 0.005..=0.05)
                    .logarithmic(true)
                    .text("hauteur d'échelle (× R)"),
            );
            ui.add(egui::Slider::new(&mut p.thickness_r, 0.05..=0.25).text("épaisseur (× R)"));
            ui.add(egui::Slider::new(&mut p.haze, 0.0..=1.0).text("brume (Mie)"));
            ui.add(egui::Slider::new(&mut p.ozone, 0.0..=2.0).text("ozone"));
            ui.horizontal(|ui| {
                ui.label("teinte Rayleigh");
                ui.color_edit_button_rgb(&mut p.rayleigh_tint);
            });
            ui.separator();
            ui.label("Direction artistique");
            ui.add(egui::Slider::new(&mut a.rim_strength, 0.0..=4.0).text("renfort du limbe"));
            ui.add(egui::Slider::new(&mut a.disk_haze, 0.0..=1.0).text("voile du disque"));
            ui.add(
                egui::Slider::new(&mut a.terminator_softness_deg, 0.1..=10.0)
                    .text("douceur du terminateur")
                    .suffix("°"),
            );
            ui.add(
                egui::Slider::new(&mut a.multi_scattering, 0.0..=2.0).text("diffusion multiple"),
            );
            ui.add(egui::Slider::new(&mut a.view_steps, 8..=48).text("pas du ray march"));
            ui.add(
                egui::Slider::new(&mut a.star_luminance, 0.0..=5_000.0)
                    .logarithmic(true)
                    .text("étoiles (cd/m²)"),
            );
            ui.separator();
            ui.label("Éclairage différé");
            ui.add(egui::Slider::new(&mut l.wrap, 0.0..=0.6).text("enveloppement"));
            ui.add(egui::Slider::new(&mut l.ambient_strength, 0.0..=3.0).text("ambiance du ciel"));
            ui.horizontal(|ui| {
                ui.label("teinte des ombres");
                ui.color_edit_button_rgb(&mut l.shadow_tint);
            });
            ui.add(
                egui::Slider::new(&mut l.night_lux, 0.0..=10.0)
                    .logarithmic(true)
                    .text("lumière nocturne (lx)"),
            );
            ui.add(egui::Slider::new(&mut l.water_glint, 0.0..=2.0).text("reflet du soleil (eau)"));
            ui.add(egui::Slider::new(&mut l.water_roughness, 0.05..=0.8).text("rugosité de l'eau"));
            ui.separator();
            let selected = a.debug.label();
            egui::ComboBox::from_label("Vue LUT")
                .selected_text(selected)
                .show_ui(ui, |ui| {
                    for view in LutDebug::ALL {
                        ui.selectable_value(&mut a.debug, view, view.label());
                    }
                });
            if matches!(
                a.debug,
                LutDebug::AerialScattering | LutDebug::AerialTransmittance
            ) {
                ui.add(egui::Slider::new(&mut a.debug_slice, 0..=31).text("tranche"));
            }
            ui.checkbox(
                &mut a.always_recompute,
                "Recalculer les LUTs à chaque image",
            );
            if ui.button("Valeurs par défaut").clicked() {
                a = Default::default();
                l = Default::default();
            }
            let readout = atmosphere.readout();
            ui.monospace(format!(
                "altitude caméra {:>9.1} km ({})",
                readout.camera_altitude_m / 1_000.0,
                if readout.camera_inside {
                    "dans l'atmosphère"
                } else {
                    "espace"
                }
            ));
            ui.monospace(format!("recalculs LUTs  {:>9}", readout.static_lut_updates));
        });
    atmosphere.set_settings(a);
    lighting.set_settings(l);
}
