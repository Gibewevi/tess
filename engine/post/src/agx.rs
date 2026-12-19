//! Référence CPU du tone mapping AgX, miroir exact de `shaders/tonemap.wgsl`.
//!
//! Implémentation : AgX de Troy Sobotka (Blender 4), sous la forme « minimale » publiée par Benjamin Wrensch
//! (iolite, 2023) : matrice d'entrée (inset), encodage log2 sur [−12,47 ; +4,03] EV autour du gris moyen 0,18,
//! sigmoïde approchée par un polynôme de degré 6, « look » ASC-CDL optionnel, matrice de sortie (outset).
//! La sortie est encodée pour l'affichage (puissance 2,2) : la linéariser avec [`display_to_linear`] avant une
//! cible sRGB matérielle.
use glam::{Mat3, Vec3};

/// Borne basse de l'encodage log2 (EV relatifs au gris moyen 0,18).
pub const AGX_MIN_EV: f32 = -12.473_93;
/// Borne haute de l'encodage log2.
pub const AGX_MAX_EV: f32 = 4.026_069;

/// Matrice d'entrée AgX (colonnes, comme les constructeurs GLSL/WGSL). Constantes de référence recopiées.
#[allow(clippy::excessive_precision)]
const AGX_INSET: [f32; 9] = [
    0.842_479_06,
    0.042_328_24,
    0.042_375_655,
    0.078_433_6,
    0.878_468_6,
    0.078_433_6,
    0.079_223_745,
    0.079_166_13,
    0.879_142_97,
];

/// Inverse de la matrice d'entrée, appliquée en sortie.
#[allow(clippy::excessive_precision)]
const AGX_OUTSET: [f32; 9] = [
    1.196_879,
    -0.052_896_85,
    -0.052_971_635,
    -0.098_020_88,
    1.151_903_1,
    -0.098_043_45,
    -0.099_029_74,
    -0.098_961_18,
    1.151_073_7,
];

/// Poids de luminance Rec.709 / sRGB.
pub const LUMA_WEIGHTS: Vec3 = Vec3::new(0.2126, 0.7152, 0.0722);

/// Variante esthétique appliquée après la sigmoïde.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AgxLook {
    /// AgX de base, neutre.
    #[default]
    Base = 0,
    /// Plus de contraste (puissance 1,35) et de saturation (×1,4).
    Punchy = 1,
}

/// Approximation polynomiale (degré 6) de la sigmoïde AgX sur [0, 1].
pub fn contrast_approx(x: f32) -> f32 {
    let x2 = x * x;
    let x4 = x2 * x2;
    15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x
        - 0.00232
}

fn apply_look(value: Vec3, look: AgxLook) -> Vec3 {
    match look {
        AgxLook::Base => value,
        AgxLook::Punchy => {
            let luma = value.dot(LUMA_WEIGHTS);
            let powered = value.max(Vec3::ZERO).powf(1.35);
            Vec3::splat(luma) + 1.4 * (powered - Vec3::splat(luma))
        }
    }
}

/// Tone mapping AgX d'une radiance linéaire déjà exposée. Sortie encodée pour l'affichage, dans [0, 1].
pub fn agx(rgb: Vec3, look: AgxLook) -> Vec3 {
    let inset = Mat3::from_cols_array(&AGX_INSET);
    let outset = Mat3::from_cols_array(&AGX_OUTSET);
    // `f32::max` renvoie l'autre opérande si l'un est NaN : NaN et négatifs deviennent noirs.
    let positive = Vec3::new(rgb.x.max(1e-10), rgb.y.max(1e-10), rgb.z.max(1e-10));
    let encoded = inset * positive;
    let log = Vec3::new(encoded.x.log2(), encoded.y.log2(), encoded.z.log2())
        .clamp(Vec3::splat(AGX_MIN_EV), Vec3::splat(AGX_MAX_EV));
    let normalized = (log - Vec3::splat(AGX_MIN_EV)) / (AGX_MAX_EV - AGX_MIN_EV);
    let curved = Vec3::new(
        contrast_approx(normalized.x),
        contrast_approx(normalized.y),
        contrast_approx(normalized.z),
    );
    let looked = apply_look(curved, look);
    (outset * looked).clamp(Vec3::ZERO, Vec3::ONE)
}

/// Décode une valeur d'affichage AgX (puissance 2,2) en linéaire.
pub fn display_to_linear(display: Vec3) -> Vec3 {
    display.max(Vec3::ZERO).powf(2.2)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grey(value: f32) -> f32 {
        agx(Vec3::splat(value), AgxLook::Base).x
    }

    #[test]
    fn black_maps_to_black() {
        let out = agx(Vec3::ZERO, AgxLook::Base);
        assert!(out.max_element() < 0.005, "{out:?}");
    }

    #[test]
    fn middle_grey_maps_near_half_display() {
        let out = agx(Vec3::splat(0.18), AgxLook::Base);
        // Gris : les trois canaux restent égaux (matrices à lignes de somme 1).
        assert!((out.x - out.y).abs() < 1e-3 && (out.y - out.z).abs() < 1e-3);
        assert!((out.x - 0.496).abs() < 0.01, "{out:?}");
    }

    #[test]
    fn grey_ramp_is_monotonic() {
        let mut previous = -1.0;
        for step in 0..=4_000 {
            let value = 10f32.powf(-5.0 + 10.0 * step as f32 / 4_000.0);
            let out = grey(value);
            assert!(
                out >= previous - 1e-6,
                "non monotone à {value} : {out} < {previous}"
            );
            previous = out;
        }
    }

    #[test]
    fn huge_and_invalid_values_stay_finite() {
        for value in [1e4, 1e8, 6.55e4, 1e30, f32::MAX, f32::INFINITY] {
            let out = agx(Vec3::splat(value), AgxLook::Base);
            assert!(
                out.is_finite() && out.min_element() >= 0.98,
                "{value} -> {out:?}"
            );
        }
        for value in [f32::NAN, -1.0, f32::NEG_INFINITY] {
            let out = agx(Vec3::splat(value), AgxLook::Punchy);
            assert!(
                out.is_finite() && out.max_element() < 0.01,
                "{value} -> {out:?}"
            );
        }
    }

    #[test]
    fn bright_saturated_colors_roll_off_to_white() {
        let out = agx(Vec3::new(1_000.0, 0.0, 0.0), AgxLook::Base);
        assert!(out.min_element() > 0.9, "{out:?}");
        // À exposition moyenne, la teinte est conservée.
        let mid = agx(Vec3::new(0.5, 0.02, 0.02), AgxLook::Base);
        assert!(mid.x > mid.y + 0.2 && mid.x > mid.z + 0.2, "{mid:?}");
    }

    #[test]
    fn punchy_adds_contrast_and_saturation() {
        let base = agx(Vec3::splat(0.18), AgxLook::Base);
        let punchy = agx(Vec3::splat(0.18), AgxLook::Punchy);
        assert!(punchy.x < base.x, "gris moyen plus sombre en punchy");
        let color = Vec3::new(0.3, 0.1, 0.05);
        let spread = |v: Vec3| v.max_element() - v.min_element();
        assert!(spread(agx(color, AgxLook::Punchy)) > spread(agx(color, AgxLook::Base)));
    }

    #[test]
    fn polynomial_spans_unit_range() {
        assert!(contrast_approx(0.0).abs() < 0.003);
        assert!((contrast_approx(1.0) - 1.0).abs() < 0.003);
    }
}
