//! Relief provisoire T1.1 : fBm doux (peu d'octaves, basses fréquences) de bruit de gradient 3D sur la sphère
//! unité. Amplitude en fraction du rayon (ADR-005 : planètes-jouets, formes rondes, pas de bruit ridged).
//!
//! Miroir CPU, en f32, des fonctions de `shaders/common.wgsl` (mêmes opérations, même ordre). Le relief stylisé
//! (warping, percentile du niveau de la mer, remappage) est T1.2.
use glam::Vec3;

/// Constante de Lipschitz conservatrice d'une octave de bruit (par unité de coordonnée de bruit).
/// Pente mesurée ≈ 2,8 sur 10⁶ échantillons (test `lipschitz_bound_holds`), marge ×1,6 au moins.
pub const NOISE_LIPSCHITZ: f32 = 5.0;

/// Paramètres du relief provisoire.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReliefParams {
    /// Graine 32 bits du domaine `"detail"`.
    pub seed: u32,
    /// Amplitude maximale (m) : la hauteur reste dans `[−amplitude, +amplitude]`.
    pub amplitude_m: f32,
    /// Fréquence de la première octave (cycles par rayon).
    pub base_frequency: f32,
    /// Rapport d'amplitude entre deux octaves successives.
    pub gain: f32,
    /// Nombre d'octaves (fréquence doublée à chaque octave).
    pub octaves: u32,
}

/// Amplitude du relief provisoire en fraction du rayon (ADR-005 : terres ≈ 0,03 R).
pub const RELIEF_AMPLITUDE_FRACTION: f64 = 0.03;

impl Default for ReliefParams {
    fn default() -> Self {
        Self {
            seed: 0,
            amplitude_m: (RELIEF_AMPLITUDE_FRACTION * crate::DEFAULT_RADIUS_KM * 1_000.0) as f32,
            base_frequency: 1.5,
            gain: 0.5,
            octaves: 6,
        }
    }
}

impl ReliefParams {
    /// Construit les paramètres à partir de la graine planète (sous-graine `"detail"` via `tess-core`).
    pub fn from_seed(seed: u64) -> Self {
        Self {
            seed: tess_core::xxhash64(b"detail", seed) as u32,
            ..Self::default()
        }
    }

    /// Relief proportionné au rayon : amplitude = `RELIEF_AMPLITUDE_FRACTION · R · exaggeration`.
    pub fn for_planet(seed: u64, radius_m: f64, exaggeration: f64) -> Self {
        Self {
            amplitude_m: (RELIEF_AMPLITUDE_FRACTION * radius_m * exaggeration) as f32,
            ..Self::from_seed(seed)
        }
    }

    /// Somme des poids des octaves (normalisation).
    pub fn weight_sum(&self) -> f32 {
        let mut weight = 1.0;
        let mut sum = 0.0;
        for _ in 0..self.octaves {
            sum += weight;
            weight *= self.gain;
        }
        sum
    }

    /// Majorant de `|h(p) − h(q)|` pour `|p − q| ≤ chord` (directions unitaires) : somme sur les octaves de
    /// `amplitude_i · min(2, L·f_i·chord)`.
    pub fn variation_bound(&self, chord: f32) -> f32 {
        let norm = self.amplitude_m / self.weight_sum();
        let mut weight = 1.0;
        let mut frequency = self.base_frequency;
        let mut bound = 0.0;
        for _ in 0..self.octaves {
            bound += norm * weight * (NOISE_LIPSCHITZ * frequency * chord).min(2.0);
            weight *= self.gain;
            frequency *= 2.0;
        }
        bound
    }
}

/// Hash PCG (variante RXS-M-XS 32 bits), identique au WGSL.
pub fn pcg_hash(value: u32) -> u32 {
    let state = value.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

/// Hash d'un coin du réseau : `pcg(pcg(pcg(seed ^ z) ^ y) ^ x)` (le GPU partage les préfixes z, y).
fn hash3(ix: i32, iy: i32, iz: i32, seed: u32) -> u32 {
    let mut h = pcg_hash(seed ^ iz as u32);
    h = pcg_hash(h ^ iy as u32);
    pcg_hash(h ^ ix as u32)
}

/// Gradient de Perlin (12 arêtes du cube, 16 entrées).
fn grad(hash: u32, x: f32, y: f32, z: f32) -> f32 {
    let h = hash & 15;
    let u = if h < 8 { x } else { y };
    let v = if h < 4 {
        y
    } else if h == 12 || h == 14 {
        x
    } else {
        z
    };
    let a = if h & 1 == 0 { u } else { -u };
    let b = if h & 2 == 0 { v } else { -v };
    a + b
}

fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Bruit de gradient 3D, borné à [−1, 1].
pub fn gradient_noise(p: Vec3, seed: u32) -> f32 {
    let cell = p.floor();
    let f = p - cell;
    let (ix, iy, iz) = (cell.x as i32, cell.y as i32, cell.z as i32);
    let (u, v, w) = (fade(f.x), fade(f.y), fade(f.z));
    let corner = |dx: i32, dy: i32, dz: i32| {
        grad(
            hash3(ix + dx, iy + dy, iz + dz, seed),
            f.x - dx as f32,
            f.y - dy as f32,
            f.z - dz as f32,
        )
    };
    let x00 = lerp(corner(0, 0, 0), corner(1, 0, 0), u);
    let x10 = lerp(corner(0, 1, 0), corner(1, 1, 0), u);
    let x01 = lerp(corner(0, 0, 1), corner(1, 0, 1), u);
    let x11 = lerp(corner(0, 1, 1), corner(1, 1, 1), u);
    let y0 = lerp(x00, x10, v);
    let y1 = lerp(x01, x11, v);
    lerp(y0, y1, w).clamp(-1.0, 1.0)
}

/// Altitude (m) au-dessus du rayon nominal dans la direction unitaire `dir`.
pub fn height(dir: Vec3, params: &ReliefParams) -> f32 {
    let mut weight = 1.0;
    let mut frequency = params.base_frequency;
    let mut sum = 0.0;
    let mut seed = params.seed;
    for _ in 0..params.octaves {
        sum += weight * gradient_noise(dir * frequency, seed);
        weight *= params.gain;
        frequency *= 2.0;
        seed = seed.wrapping_add(0x9E37_79B9);
    }
    params.amplitude_m * sum / params.weight_sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo_random_dirs(count: usize) -> impl Iterator<Item = Vec3> {
        let mut state = 0x1234_5678u64;
        std::iter::repeat_with(move || {
            let mut next = || tess_core::pcg32(&mut state) as f32 / u32::MAX as f32 * 2.0 - 1.0;
            Vec3::new(next(), next(), next())
        })
        .filter(|v| v.length_squared() > 1e-4 && v.length_squared() <= 1.0)
        .map(Vec3::normalize)
        .take(count)
    }

    #[test]
    fn noise_is_deterministic_and_bounded() {
        for p in pseudo_random_dirs(10_000) {
            let n = gradient_noise(p * 37.3, 7);
            assert!((-1.0..=1.0).contains(&n));
            assert_eq!(n, gradient_noise(p * 37.3, 7));
        }
        assert_ne!(
            gradient_noise(Vec3::new(0.3, 0.2, 0.1), 1),
            gradient_noise(Vec3::new(0.3, 0.2, 0.1), 2)
        );
    }

    #[test]
    fn lipschitz_bound_holds() {
        let step = 1e-3;
        let mut worst: f32 = 0.0;
        let mut state = 99u64;
        for _ in 0..1_000_000 {
            let mut next = || tess_core::pcg32(&mut state) as f32 / u32::MAX as f32;
            let p = Vec3::new(next(), next(), next()) * 64.0 - 32.0;
            let d = Vec3::new(next() - 0.5, next() - 0.5, next() - 0.5).normalize() * step;
            let slope = (gradient_noise(p + d, 3) - gradient_noise(p, 3)).abs() / step;
            worst = worst.max(slope);
        }
        assert!(
            worst * 1.6 <= NOISE_LIPSCHITZ,
            "pente maximale mesurée {worst}"
        );
    }

    #[test]
    fn height_stays_within_amplitude_and_variation_bound() {
        let params = ReliefParams::from_seed(42);
        let chord = 0.01;
        let bound = params.variation_bound(chord);
        for dir in pseudo_random_dirs(5_000) {
            let h = height(dir, &params);
            assert!(h.abs() <= params.amplitude_m);
            let other = (dir + dir.any_orthonormal_vector() * chord * 0.99).normalize();
            let real_chord = (other - dir).length();
            assert!(real_chord <= chord);
            assert!((height(other, &params) - h).abs() <= bound);
        }
    }

    #[test]
    fn seed_derivation_is_stable() {
        assert_eq!(
            ReliefParams::from_seed(1).seed,
            ReliefParams::from_seed(1).seed
        );
        assert_ne!(
            ReliefParams::from_seed(1).seed,
            ReliefParams::from_seed(2).seed
        );
    }
}
