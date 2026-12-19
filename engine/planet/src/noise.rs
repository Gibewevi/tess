//! Bruit de gradient 3D (Perlin amélioré, hash PCG), miroir CPU en f32 de `shaders/common.wgsl` (mêmes
//! opérations, même ordre) : utilisé par le générateur (`terrain`) et par le détail de collines sur GPU.
use glam::Vec3;

/// Constante de Lipschitz conservatrice d'une octave de bruit (par unité de coordonnée de bruit).
/// Pente mesurée ≈ 2,8 sur 10⁶ échantillons (test `lipschitz_bound_holds`), marge ×1,6 au moins.
pub const NOISE_LIPSCHITZ: f32 = 5.0;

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
}
