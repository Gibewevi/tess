//! Référence CPU de l'exposition automatique, miroir exact de `shaders/exposure.wgsl`.
//!
//! Conventions (Lagarde & de Rousiers, « Moving Frostbite to PBR », 2014) :
//! - EV100 mesuré par un posemètre réfléchi : `EV100 = log2(L_moy · S / K)`, S = 100, K = 12,5 ;
//! - exposition (facteur appliqué à la radiance) : `H = 1 / (1,2 · 2^EV100)` (saturation du capteur) ;
//! - compensation positive = image plus claire : `EV100_cible = EV100_mesuré − compensation`.
//!
//! La luminance moyenne est la moyenne des log2 sur un histogramme de 256 classes, après rejet des
//! fractions basse et haute (percentiles). La classe 0 reçoit les pixels sous `2^min_log2` (noir, ciel
//! spatial, NaN) et n'entre pas dans la moyenne.
//!
//! Mesure pondérée (T1.7c) : deux histogrammes sont remplis en une passe.
//! - **posemètre** : chaque pixel compte pour un poids entier `round(w · 64)`, `w` = pondération centrale
//!   (gaussienne sur la distance au centre de l'écran, plancher `edge`) × classe du pixel (surface 1 ; ciel
//!   au-dessus du seuil spatial `sky_weight` ; fond spatial — étoiles, noir — exclu). La surface est
//!   reconnue par `scene.depth` (reverse-Z : profondeur > 0) ;
//! - **hautes lumières** : comptage brut de tous les pixels. La luminance au-delà de laquelle se trouve
//!   la fraction `highlight_fraction` de l'image est ramenée au plus à `highlight_max_ev` au-dessus du
//!   gris moyen exposé (0,18) : le limbe en contre-jour ne brûle pas.
//!
//! EV cible = max(EV du posemètre − biais, EV des hautes lumières) − compensation.
use glam::{Vec2, Vec3};

use crate::agx::LUMA_WEIGHTS;

/// Nombre de classes de l'histogramme (classe 0 = noir ignoré).
pub const HISTOGRAM_BINS: usize = 256;
/// Classes utiles (1..=255).
const USEFUL_BINS: f32 = (HISTOGRAM_BINS - 2) as f32;
/// `log2(S / K)` avec S = 100 et K = 12,5.
pub const METER_LOG2_OFFSET: f32 = 3.0;

/// Échelle des poids entiers du posemètre (poids 1 → 64 unités).
pub const WEIGHT_SCALE: f32 = 64.0;
/// Gris moyen exposé de référence (convention AgX : 0,18 → milieu de la plage log).
pub const MIDDLE_GREY: f32 = 0.18;
/// Valeur sentinelle d'un EV absent (pas de contrainte de hautes lumières).
pub const NO_EV: f32 = -1.0e4;

/// Luminance relative Rec.709.
pub fn luminance(rgb: Vec3) -> f32 {
    rgb.dot(LUMA_WEIGHTS)
}

/// Classe d'histogramme d'une luminance ; 0 pour noir, négatif ou NaN.
#[allow(clippy::neg_cmp_op_on_partial_ord)] // voulu : NaN doit échouer le test, comme en WGSL.
pub fn luminance_bin(luminance: f32, min_log2: f32, log2_range: f32) -> u32 {
    // Comparaison écrite pour que NaN tombe dans la classe 0.
    if !(luminance >= min_log2.exp2()) {
        return 0;
    }
    let t = ((luminance.log2() - min_log2) / log2_range).clamp(0.0, 1.0);
    1 + (t * USEFUL_BINS) as u32
}

/// log2 de luminance représentatif (centre) d'une classe utile.
pub fn bin_center_log2(bin: u32, min_log2: f32, log2_range: f32) -> f32 {
    min_log2 + ((bin as f32 - 1.0) + 0.5) / USEFUL_BINS * log2_range
}

/// Moyenne des log2 de luminance entre les fractions cumulées `low` et `high` des pixels non noirs.
/// `None` si aucun pixel utile.
pub fn average_log2_luminance(
    bins: &[u32; HISTOGRAM_BINS],
    low_fraction: f32,
    high_fraction: f32,
    min_log2: f32,
    log2_range: f32,
) -> Option<f32> {
    let total: u32 = bins[1..].iter().sum();
    if total == 0 {
        return None;
    }
    let low = total as f32 * low_fraction;
    let high = total as f32 * high_fraction;
    let mut cumulative = 0.0;
    let mut weighted = 0.0;
    let mut weight_sum = 0.0;
    for (bin, &count) in bins.iter().enumerate().skip(1) {
        let count = count as f32;
        let weight = ((cumulative + count).min(high) - cumulative.max(low)).max(0.0);
        weighted += weight * bin_center_log2(bin as u32, min_log2, log2_range);
        weight_sum += weight;
        cumulative += count;
    }
    (weight_sum > 0.0).then(|| weighted / weight_sum)
}

/// EV100 d'un posemètre réfléchi (K = 12,5) pour une luminance moyenne en log2.
pub fn ev100_from_log2_luminance(average_log2: f32) -> f32 {
    average_log2 + METER_LOG2_OFFSET
}

/// Facteur d'exposition appliqué à la radiance de scène avant tone mapping.
pub fn exposure_from_ev100(ev100: f32) -> f32 {
    (-ev100).exp2() / 1.2
}

/// Pondération centrale d'un pixel : `edge + (1 − edge) · exp(−r² / 2σ²)`, `r` = distance au centre de
/// l'image en demi-hauteurs (cercle, indépendant du rapport d'aspect).
pub fn centre_weight(pixel: Vec2, size: Vec2, sigma: f32, edge: f32) -> f32 {
    let offset = (pixel + 0.5 - size * 0.5) / (0.5 * size.y).max(1.0);
    let sigma = sigma.max(1e-3);
    let edge = edge.clamp(0.0, 1.0);
    edge + (1.0 - edge) * (-offset.length_squared() / (2.0 * sigma * sigma)).exp()
}

/// Poids de posemètre d'un pixel (avant quantification) : surface → pondération centrale ; ciel → idem ×
/// `sky_weight` si sa luminance atteint `2^space_floor_log2`, sinon 0 (fond spatial, étoiles, NaN).
#[allow(clippy::neg_cmp_op_on_partial_ord)] // voulu : NaN doit échouer le test, comme en WGSL.
pub fn meter_weight(
    luminance: f32,
    is_sky: bool,
    centre: f32,
    sky_weight: f32,
    space_floor_log2: f32,
) -> f32 {
    if !is_sky {
        return centre;
    }
    if !(luminance >= space_floor_log2.exp2()) {
        return 0.0;
    }
    centre * sky_weight.clamp(0.0, 1.0)
}

/// Poids entier ajouté à la classe du posemètre.
pub fn quantize_weight(weight: f32) -> u32 {
    (weight.clamp(0.0, 1.0) * WEIGHT_SCALE + 0.5) as u32
}

/// log2 de la luminance des hautes lumières : en descendant depuis la classe la plus haute, centre de la
/// première classe où le cumul dépasse `fraction · frame_pixels`. `None` si `fraction ≤ 0` ou si tous les
/// pixels non noirs tiennent dans ce budget (petites sources : soleil, reflets, étoiles).
pub fn highlight_log2_luminance(
    bins: &[u32; HISTOGRAM_BINS],
    frame_pixels: u32,
    fraction: f32,
    min_log2: f32,
    log2_range: f32,
) -> Option<f32> {
    if fraction <= 0.0 {
        return None;
    }
    let budget = frame_pixels as f32 * fraction;
    let mut cumulative = 0.0;
    for bin in (1..HISTOGRAM_BINS).rev() {
        cumulative += bins[bin] as f32;
        if cumulative > budget {
            return Some(bin_center_log2(bin as u32, min_log2, log2_range));
        }
    }
    None
}

/// EV100 minimal pour que la luminance `highlight_log2` ressorte à `max_ev` au-dessus du gris moyen.
pub fn highlight_ev100(highlight_log2: f32, max_ev: f32) -> f32 {
    highlight_log2 - (1.2 * MIDDLE_GREY).log2() - max_ev
}

/// EV100 cible : posemètre éclairci du biais, borné par la protection des hautes lumières, puis compensé.
pub fn target_ev100(meter_ev100: f32, highlight_ev100: Option<f32>, compensation_ev: f32) -> f32 {
    meter_ev100.max(highlight_ev100.unwrap_or(NO_EV)) - compensation_ev
}

/// Adaptation temporelle exponentielle (indépendante de la cadence d'image). `speed_up` s'applique quand la
/// scène s'éclaire (EV croissant), `speed_down` quand elle s'assombrit. `dt` est borné à 0,5 s.
pub fn adapt_ev100(current: f32, target: f32, dt: f32, speed_up: f32, speed_down: f32) -> f32 {
    let rate = if target > current {
        speed_up
    } else {
        speed_down
    };
    let factor = 1.0 - (-dt.clamp(0.0, 0.5) * rate).exp();
    current + (target - current) * factor
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIN: f32 = -12.0;
    const RANGE: f32 = 30.0;

    #[test]
    fn bin_boundaries() {
        assert_eq!(luminance_bin(0.0, MIN, RANGE), 0);
        assert_eq!(luminance_bin(-5.0, MIN, RANGE), 0);
        assert_eq!(luminance_bin(f32::NAN, MIN, RANGE), 0);
        assert_eq!(luminance_bin(MIN.exp2() * 0.99, MIN, RANGE), 0);
        assert_eq!(luminance_bin(MIN.exp2(), MIN, RANGE), 1);
        assert_eq!(luminance_bin((MIN + RANGE).exp2(), MIN, RANGE), 255);
        assert_eq!(luminance_bin(1e30, MIN, RANGE), 255);
        assert_eq!(luminance_bin(f32::INFINITY, MIN, RANGE), 255);
        // Milieu de la plage : log2 = 3 → t = 0,5 → classe 1 + 127.
        assert_eq!(luminance_bin(8.0, MIN, RANGE), 128);
    }

    #[test]
    fn bin_center_round_trips() {
        for bin in 1..255u32 {
            let center = bin_center_log2(bin, MIN, RANGE);
            assert_eq!(luminance_bin(center.exp2(), MIN, RANGE), bin);
        }
    }

    fn histogram_of(values: &[(f32, u32)]) -> [u32; HISTOGRAM_BINS] {
        let mut bins = [0; HISTOGRAM_BINS];
        for &(lum, count) in values {
            bins[luminance_bin(lum, MIN, RANGE) as usize] += count;
        }
        bins
    }

    #[test]
    fn uniform_image_average_is_its_luminance() {
        let bins = histogram_of(&[(1_000.0, 10_000)]);
        let average = average_log2_luminance(&bins, 0.1, 0.95, MIN, RANGE).unwrap();
        let half_bin = RANGE / USEFUL_BINS * 0.5;
        assert!(
            (average - 1_000f32.log2()).abs() <= half_bin + 1e-4,
            "{average}"
        );
    }

    #[test]
    fn percentiles_reject_outliers_and_black_is_ignored() {
        let bins = histogram_of(&[(0.0, 1_000_000), (1.0, 9_000), (1e5, 900)]);
        let average = average_log2_luminance(&bins, 0.0, 0.9, MIN, RANGE).unwrap();
        assert!(average.abs() < 0.1, "{average}");
        assert_eq!(
            average_log2_luminance(&histogram_of(&[(0.0, 10)]), 0.1, 0.9, MIN, RANGE),
            None
        );
    }

    #[test]
    fn ev100_and_exposure_conventions() {
        // Soleil : L = 4 096 cd/m² → EV100 15 (règle « sunny 16 » à ±1 EV).
        assert!((ev100_from_log2_luminance(4_096f32.log2()) - 15.0).abs() < 1e-5);
        assert!((exposure_from_ev100(0.0) - 1.0 / 1.2).abs() < 1e-6);
        // La luminance moyenne est ramenée à 0,104 (posemètre K = 12,5, saturation 1,2).
        let lum = 2_000.0f32;
        let exposed = lum * exposure_from_ev100(ev100_from_log2_luminance(lum.log2()));
        assert!((exposed - 12.5 / 120.0).abs() < 1e-4, "{exposed}");
    }

    #[test]
    fn centre_weight_falls_off_to_edge_floor() {
        let size = Vec2::new(2560.0, 1440.0);
        let centre = size * 0.5 - 0.5;
        assert!((centre_weight(centre, size, 0.5, 0.25) - 1.0).abs() < 1e-6);
        // À une demi-hauteur, σ = 0,5 : r = 1 → exp(−2).
        let one = centre + Vec2::new(720.0, 0.0);
        let expected = 0.25 + 0.75 * (-2.0f32).exp();
        assert!((centre_weight(one, size, 0.5, 0.25) - expected).abs() < 1e-5);
        // Circulaire : même poids à la même distance verticale.
        let up = centre + Vec2::new(0.0, 720.0);
        assert!((centre_weight(up, size, 0.5, 0.25) - expected).abs() < 1e-5);
        // Coin : tend vers le plancher ; edge = 1 → mesure uniforme.
        assert!((centre_weight(Vec2::ZERO, size, 0.2, 0.25) - 0.25).abs() < 1e-3);
        assert_eq!(centre_weight(Vec2::ZERO, size, 0.5, 1.0), 1.0);
    }

    #[test]
    fn space_background_is_excluded_from_meter() {
        let floor = 5.0; // 32 cd/m²
        assert_eq!(meter_weight(0.0, false, 0.8, 0.5, floor), 0.8);
        assert_eq!(meter_weight(10.0, true, 0.8, 0.5, floor), 0.0);
        assert_eq!(meter_weight(f32::NAN, true, 0.8, 0.5, floor), 0.0);
        assert!((meter_weight(1_000.0, true, 0.8, 0.5, floor) - 0.4).abs() < 1e-6);
        assert_eq!(quantize_weight(1.0), 64);
        assert_eq!(quantize_weight(0.0), 0);
        assert_eq!(quantize_weight(2.0), 64);
        assert_eq!(quantize_weight(0.004), 0);
        assert_eq!(quantize_weight(0.5), 32);
    }

    #[test]
    fn weighted_meter_follows_the_centre() {
        // Disque central clair (poids 64) contre bord sombre (poids 16) de même surface.
        let mut bins = [0u32; HISTOGRAM_BINS];
        bins[luminance_bin(1_000.0, MIN, RANGE) as usize] += 1_000 * 64;
        bins[luminance_bin(1.0, MIN, RANGE) as usize] += 1_000 * 16;
        let average = average_log2_luminance(&bins, 0.0, 1.0, MIN, RANGE).unwrap();
        let expected = 0.8 * 1_000f32.log2();
        assert!((average - expected).abs() < 0.1, "{average} vs {expected}");
    }

    #[test]
    fn highlight_percentile_ignores_small_sources() {
        let frame = 100_000;
        // 1 % de reflet très clair, 10 % de limbe, reste noir.
        let bins = histogram_of(&[(0.0, 89_000), (5_000.0, 10_000), (1e6, 1_000)]);
        let hl = highlight_log2_luminance(&bins, frame, 0.02, MIN, RANGE).unwrap();
        assert!((hl - 5_000f32.log2()).abs() < 0.1, "{hl}");
        // Budget plus grand que tout ce qui est éclairé : pas de contrainte.
        assert_eq!(
            highlight_log2_luminance(&bins, frame, 0.2, MIN, RANGE),
            None
        );
        assert_eq!(
            highlight_log2_luminance(&bins, frame, 0.0, MIN, RANGE),
            None
        );
    }

    #[test]
    fn highlight_protection_bounds_the_target() {
        let lum = 5_000.0f32;
        let ev_hl = highlight_ev100(lum.log2(), 2.0);
        // Exposée, la hautes lumière tombe exactement à 2 EV au-dessus de 0,18.
        let exposed = lum * exposure_from_ev100(ev_hl);
        assert!((exposed - MIDDLE_GREY * 4.0).abs() < 1e-4, "{exposed}");
        // Scène sombre (disque nocturne) : la protection l'emporte ; scène normale : le posemètre.
        assert_eq!(target_ev100(2.0, Some(ev_hl), 0.0), ev_hl);
        assert_eq!(target_ev100(20.0, Some(ev_hl), 0.0), 20.0);
        assert_eq!(target_ev100(10.0, None, 1.0), 9.0);
        assert_eq!(target_ev100(2.0, Some(ev_hl), 1.0), ev_hl - 1.0);
    }

    #[test]
    fn adaptation_converges_without_overshoot() {
        assert_eq!(adapt_ev100(5.0, 10.0, 0.0, 2.0, 1.0), 5.0);
        let mut ev = 0.0;
        let mut previous = ev;
        for _ in 0..600 {
            ev = adapt_ev100(ev, 10.0, 1.0 / 60.0, 1.5, 0.75);
            assert!(ev >= previous && ev <= 10.0);
            previous = ev;
        }
        assert!((ev - 10.0).abs() < 1e-3, "{ev}");
        // Assombrissement plus lent qu'éclaircissement.
        let up = adapt_ev100(0.0, 1.0, 0.1, 1.5, 0.75);
        let down = 1.0 - adapt_ev100(1.0, 0.0, 0.1, 1.5, 0.75);
        assert!(up > down);
        // Un dt aberrant (pause) ne provoque pas de saut instantané.
        assert!(adapt_ev100(0.0, 10.0, 30.0, 1.5, 0.75) < 6.0);
    }
}
