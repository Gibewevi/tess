//! Modèle physique de l'atmosphère (Hillaire 2020) à l'échelle miniature (ADR-005).
//!
//! Les coefficients terrestres de référence (Hillaire 2020, `AtmosphereParameters` de la démo UE) sont recalés pour
//! que l'épaisseur optique verticale reste terrestre quand la hauteur d'échelle est exprimée en fraction de R :
//! `β = β_terre × (H_terre / H) × density`.
use tess_world::AtmosphereParams;

/// Hauteur d'échelle Rayleigh terrestre (m).
pub const EARTH_RAYLEIGH_SCALE_HEIGHT_M: f32 = 8_000.0;
/// Hauteur d'échelle Mie terrestre (m) ; rapport Mie / Rayleigh = 0,15 (ADR-004).
pub const EARTH_MIE_SCALE_HEIGHT_M: f32 = 1_200.0;
/// Diffusion Rayleigh terrestre au sol (1/m), longueurs d'onde 680 / 550 / 440 nm.
pub const EARTH_RAYLEIGH_SCATTERING: [f32; 3] = [5.802e-6, 13.558e-6, 33.1e-6];
/// Diffusion Mie terrestre au sol (1/m).
pub const EARTH_MIE_SCATTERING: f32 = 3.996e-6;
/// Extinction Mie terrestre au sol (1/m) (diffusion + absorption).
pub const EARTH_MIE_EXTINCTION: f32 = 4.44e-6;
/// Absorption de l'ozone au pic de la couche (1/m).
pub const EARTH_OZONE_ABSORPTION: [f32; 3] = [0.650e-6, 1.881e-6, 0.085e-6];
/// Couche d'ozone terrestre : profil en tente centré à 25 km, demi-largeur 15 km (en unités de H Rayleigh).
pub const OZONE_CENTER_IN_SCALE_HEIGHTS: f32 = 25.0 / 8.0;
pub const OZONE_HALF_WIDTH_IN_SCALE_HEIGHTS: f32 = 15.0 / 8.0;
/// `haze` de référence (défaut ADR-004) qui reproduit la brume terrestre.
pub const REFERENCE_HAZE: f32 = 0.2;
/// Asymétrie de la fonction de phase de Mie (Cornette-Shanks).
pub const MIE_G: f32 = 0.8;

/// Atmosphère physique dérivée de `AtmosphereParams` pour un rayon donné (unités SI, mètres).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AtmosphereModel {
    pub bottom_radius_m: f32,
    pub top_radius_m: f32,
    pub rayleigh_scale_height_m: f32,
    pub mie_scale_height_m: f32,
    pub rayleigh_scattering: [f32; 3],
    pub mie_scattering: [f32; 3],
    pub mie_extinction: [f32; 3],
    pub mie_g: f32,
    pub ozone_absorption: [f32; 3],
    pub ozone_center_m: f32,
    pub ozone_half_width_m: f32,
}

impl AtmosphereModel {
    /// Construit le modèle. Les paramètres sont bornés aux plages du §6.10 (`clamp_to_ranges`).
    pub fn new(params: &AtmosphereParams, radius_m: f64) -> Self {
        let mut params = params.clone();
        params.clamp_to_ranges();
        let radius = radius_m.max(1.0) as f32;
        let rayleigh_h = params.scale_height_r * radius;
        let mie_h = rayleigh_h * (EARTH_MIE_SCALE_HEIGHT_M / EARTH_RAYLEIGH_SCALE_HEIGHT_M);
        // Recalage d'échelle : épaisseur optique verticale β·H constante (ADR-005).
        let rayleigh_scale = params.density * EARTH_RAYLEIGH_SCALE_HEIGHT_M / rayleigh_h;
        let mie_scale =
            params.density * (params.haze / REFERENCE_HAZE) * EARTH_MIE_SCALE_HEIGHT_M / mie_h;
        let ozone_scale =
            params.density * params.ozone * EARTH_RAYLEIGH_SCALE_HEIGHT_M / rayleigh_h;
        let tint = normalized_tint(params.rayleigh_tint);
        Self {
            bottom_radius_m: radius,
            top_radius_m: radius * (1.0 + params.thickness_r),
            rayleigh_scale_height_m: rayleigh_h,
            mie_scale_height_m: mie_h,
            rayleigh_scattering: std::array::from_fn(|i| {
                EARTH_RAYLEIGH_SCATTERING[i] * tint[i] * rayleigh_scale
            }),
            mie_scattering: [EARTH_MIE_SCATTERING * mie_scale; 3],
            mie_extinction: [EARTH_MIE_EXTINCTION * mie_scale; 3],
            mie_g: MIE_G,
            ozone_absorption: EARTH_OZONE_ABSORPTION.map(|a| a * ozone_scale),
            ozone_center_m: OZONE_CENTER_IN_SCALE_HEIGHTS * rayleigh_h,
            ozone_half_width_m: OZONE_HALF_WIDTH_IN_SCALE_HEIGHTS * rayleigh_h,
        }
    }

    pub fn thickness_m(&self) -> f32 {
        self.top_radius_m - self.bottom_radius_m
    }

    /// Épaisseur optique verticale (sol → sommet) par canal, intégrée analytiquement (profil exponentiel tronqué
    /// au sommet, ozone en tente).
    pub fn vertical_optical_depth(&self) -> [f32; 3] {
        let top = self.thickness_m();
        let column = |h: f32| h * (1.0 - (-top / h).exp());
        let rayleigh = column(self.rayleigh_scale_height_m);
        let mie = column(self.mie_scale_height_m);
        let ozone_column = self.ozone_half_width_m; // aire de la tente (hauteur 1, demi-largeur w) = w
        std::array::from_fn(|i| {
            self.rayleigh_scattering[i] * rayleigh
                + self.mie_extinction[i] * mie
                + self.ozone_absorption[i] * ozone_column
        })
    }
}

/// `rayleigh_tint` (coefficients relatifs) normalisé pour garder la luminance de diffusion terrestre : une teinte
/// change la couleur dominante du ciel, pas son intensité.
fn normalized_tint(tint: [f32; 3]) -> [f32; 3] {
    let tint = tint.map(|c| c.max(0.0));
    let weights = EARTH_RAYLEIGH_SCATTERING;
    let reference: f32 = weights.iter().sum();
    let tinted: f32 = weights.iter().zip(tint).map(|(w, t)| w * t).sum();
    if tinted <= 0.0 {
        return [1.0; 3];
    }
    tint.map(|t| t * reference / tinted)
}

/// Couleur d'un corps noir à `temperature_k`, en sRGB linéaire (primaires Rec.709, blanc D65), normalisée à une
/// luminance Y = 1 : `couleur × illuminance_lux` donne un éclairement coloré en lux.
///
/// Intégration de Planck × fonctions colorimétriques CIE 1931 (ajustement multi-lobes de Wyman, Sloan & Shirley
/// 2013) de 380 à 780 nm par pas de 5 nm.
pub fn blackbody_rgb(temperature_k: f32) -> [f32; 3] {
    let temperature = f64::from(temperature_k.clamp(1_000.0, 40_000.0));
    let lobe = |x: f64, mu: f64, s1: f64, s2: f64| {
        let s = if x < mu { s1 } else { s2 };
        (-0.5 * ((x - mu) / s).powi(2)).exp()
    };
    let (mut x, mut y, mut z) = (0.0, 0.0, 0.0);
    let mut lambda_nm = 380.0;
    while lambda_nm <= 780.0 {
        let l = lambda_nm;
        let xb = 1.056 * lobe(l, 599.8, 37.9, 31.0) + 0.362 * lobe(l, 442.0, 16.0, 26.7)
            - 0.065 * lobe(l, 501.1, 20.4, 26.2);
        let yb = 0.821 * lobe(l, 568.8, 46.9, 40.5) + 0.286 * lobe(l, 530.9, 16.3, 31.1);
        let zb = 1.217 * lobe(l, 437.0, 11.8, 36.0) + 0.681 * lobe(l, 459.0, 26.0, 13.8);
        let lambda_m = l * 1e-9;
        let planck =
            1.0 / (lambda_m.powi(5) * ((1.4388e-2 / (lambda_m * temperature)).exp() - 1.0));
        x += xb * planck;
        y += yb * planck;
        z += zb * planck;
        lambda_nm += 5.0;
    }
    let (x, z) = (x / y, z / y);
    let rgb = [
        3.2406 * x - 1.5372 - 0.4986 * z,
        -0.9689 * x + 1.8758 + 0.0415 * z,
        0.0557 * x - 0.2040 + 1.0570 * z,
    ]
    .map(|c: f64| c.max(0.0));
    let luminance = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
    rgb.map(|c| (c / luminance) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn earth_like() -> AtmosphereModel {
        AtmosphereModel::new(&AtmosphereParams::default(), 100_000.0)
    }

    #[test]
    fn miniature_scale_keeps_earth_vertical_optical_depth() {
        let model = earth_like();
        assert!((model.thickness_m() - 12_000.0).abs() < 1.0);
        assert!((model.rayleigh_scale_height_m - 1_500.0).abs() < 1e-3);
        // β·H identique à la Terre (à la troncature près).
        for i in 0..3 {
            let earth = EARTH_RAYLEIGH_SCATTERING[i] * EARTH_RAYLEIGH_SCALE_HEIGHT_M;
            let mini = model.rayleigh_scattering[i] * model.rayleigh_scale_height_m;
            assert!((earth - mini).abs() / earth < 1e-5, "{earth} vs {mini}");
        }
        let earth_mie = EARTH_MIE_EXTINCTION * EARTH_MIE_SCALE_HEIGHT_M;
        let mini_mie = model.mie_extinction[0] * model.mie_scale_height_m;
        assert!((earth_mie - mini_mie).abs() / earth_mie < 1e-5);
        // Épaisseur optique verticale terrestre : bleu ≈ 0,27, rouge ≈ 0,06 (Rayleigh + Mie + ozone).
        let tau = model.vertical_optical_depth();
        assert!(tau[2] > 0.25 && tau[2] < 0.3, "{tau:?}");
        assert!(tau[0] > 0.05 && tau[0] < 0.08, "{tau:?}");
    }

    #[test]
    fn radius_does_not_change_optical_depth() {
        let a = AtmosphereModel::new(&AtmosphereParams::default(), 100_000.0);
        let b = AtmosphereModel::new(&AtmosphereParams::default(), 1_000_000.0);
        for (ta, tb) in a
            .vertical_optical_depth()
            .iter()
            .zip(b.vertical_optical_depth())
        {
            assert!((ta - tb).abs() / ta < 1e-4);
        }
    }

    #[test]
    fn density_and_haze_scale_coefficients() {
        let params = AtmosphereParams {
            density: 2.0,
            haze: 0.4,
            ..Default::default()
        };
        let model = AtmosphereModel::new(&params, 100_000.0);
        let base = earth_like();
        assert!((model.rayleigh_scattering[1] / base.rayleigh_scattering[1] - 2.0).abs() < 1e-4);
        assert!((model.mie_scattering[0] / base.mie_scattering[0] - 4.0).abs() < 1e-4);
    }

    #[test]
    fn tint_changes_colour_not_intensity() {
        let params = AtmosphereParams {
            rayleigh_tint: [2.0, 1.0, 0.5],
            ..Default::default()
        };
        let model = AtmosphereModel::new(&params, 100_000.0);
        let base = earth_like();
        let sum = |m: &AtmosphereModel| m.rayleigh_scattering.iter().sum::<f32>();
        assert!((sum(&model) - sum(&base)).abs() / sum(&base) < 1e-4);
        assert!(model.rayleigh_scattering[0] > base.rayleigh_scattering[0]);
    }

    #[test]
    fn blackbody_is_unit_luminance_and_ordered() {
        let luminance = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        for t in [1_500.0, 3_000.0, 5_778.0, 6_504.0, 12_000.0] {
            let c = blackbody_rgb(t);
            assert!((luminance(c) - 1.0).abs() < 1e-4, "{t}: {c:?}");
        }
        // D65 ≈ 6504 K : quasi blanc.
        let d65 = blackbody_rgb(6_504.0);
        assert!(d65.iter().all(|c| (c - 1.0).abs() < 0.08), "{d65:?}");
        // Soleil 5778 K : blanc légèrement chaud.
        let sun = blackbody_rgb(5_778.0);
        assert!(sun[0] > sun[1] && sun[1] > sun[2], "{sun:?}");
        let warm = blackbody_rgb(3_000.0);
        assert!(warm[0] / warm[2] > sun[0] / sun[2]);
        let cold = blackbody_rgb(12_000.0);
        assert!(cold[2] > cold[0]);
    }
}
