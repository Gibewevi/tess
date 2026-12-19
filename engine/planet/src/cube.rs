//! Cube-sphère normalisée à aire quasi égale (« tangent adjusted »), miroir CPU de `shaders/common.wgsl`.
//!
//! Faces dans l'ordre wgpu des cubemaps (+X, −X, +Y, −Y, +Z, −Z). Les coordonnées de face `(u, v)` ∈ [−1, 1]²
//! suivent la convention des cubemaps Vulkan/D3D (`sc`, `tc`) : `dir ∝ n + tan(u·π/4)·s + tan(v·π/4)·t`.
use glam::DVec3;

/// Nombre de faces du cube.
pub const FACE_COUNT: u8 = 6;

/// Axes (normale, axe u, axe v) de chaque face, convention cubemap.
pub const FACE_AXES: [[DVec3; 3]; 6] = [
    [DVec3::X, DVec3::NEG_Z, DVec3::NEG_Y],
    [DVec3::NEG_X, DVec3::Z, DVec3::NEG_Y],
    [DVec3::Y, DVec3::X, DVec3::Z],
    [DVec3::NEG_Y, DVec3::X, DVec3::NEG_Z],
    [DVec3::Z, DVec3::X, DVec3::NEG_Y],
    [DVec3::NEG_Z, DVec3::NEG_X, DVec3::NEG_Y],
];

/// `tan(u·π/4)` symétrique, exact en ±1 (arêtes partagées bit à bit entre faces).
pub fn tangent_adjust(u: f64) -> f64 {
    let a = u.abs();
    let t = if a >= 1.0 {
        1.0
    } else {
        (a * std::f64::consts::FRAC_PI_4).tan()
    };
    t.copysign(u)
}

/// Inverse de [`tangent_adjust`] : `4·atan(c)/π`.
pub fn tangent_unadjust(c: f64) -> f64 {
    c.atan() * 4.0 / std::f64::consts::PI
}

/// Direction unitaire d'un point `(u, v)` de la face `face`.
pub fn face_uv_to_dir(face: u8, u: f64, v: f64) -> DVec3 {
    let [n, s, t] = FACE_AXES[face as usize];
    let a = tangent_adjust(u);
    let b = tangent_adjust(v);
    (n + s * a + t * b) / (1.0 + (a * a + b * b)).sqrt()
}

/// Face et coordonnées `(u, v)` d'une direction (non nécessairement unitaire).
pub fn dir_to_face_uv(dir: DVec3) -> (u8, f64, f64) {
    let abs = dir.abs();
    let face = if abs.x >= abs.y && abs.x >= abs.z {
        if dir.x >= 0.0 {
            0
        } else {
            1
        }
    } else if abs.y >= abs.z {
        if dir.y >= 0.0 {
            2
        } else {
            3
        }
    } else if dir.z >= 0.0 {
        4
    } else {
        5
    };
    let [n, s, t] = FACE_AXES[face as usize];
    let major = dir.dot(n);
    let a = dir.dot(s) / major;
    let b = dir.dot(t) / major;
    (face, tangent_unadjust(a), tangent_unadjust(b))
}

/// Nombre de quads par côté d'une tuile (65×65 sommets).
pub const TILE_QUADS: u32 = 64;
/// Nombre de sommets par côté d'une tuile.
pub const TILE_VERTICES: u32 = TILE_QUADS + 1;
/// Niveau maximal représentable exactement en f32 sur GPU (`64·2^18 = 2^24`).
pub const MAX_LEVEL_LIMIT: u32 = 18;

/// Coordonnée de face d'un indice de sommet global `index` au niveau `level` (exacte en f32 jusqu'à
/// [`MAX_LEVEL_LIMIT`]) : `index · 2/(64·2^level) − 1`.
pub fn grid_coord(index: u32, level: u32) -> f64 {
    f64::from(index) * (2.0 / f64::from(TILE_QUADS << level)) - 1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn face_axes_are_orthonormal_and_inward_oriented() {
        for [n, s, t] in FACE_AXES {
            assert_eq!(n.dot(s), 0.0);
            assert_eq!(n.dot(t), 0.0);
            assert_eq!(s.dot(t), 0.0);
            // Convention cubemap : repère image gauche, s × t pointe vers l'intérieur.
            assert_eq!(s.cross(t), -n);
        }
    }

    #[test]
    fn cube_mapping_round_trip() {
        let mut worst: f64 = 0.0;
        for face in 0..FACE_COUNT {
            for i in 0..=40 {
                for j in 0..=40 {
                    let u = -1.0 + 2.0 * f64::from(i) / 40.0;
                    let v = -1.0 + 2.0 * f64::from(j) / 40.0;
                    let dir = face_uv_to_dir(face, u, v);
                    assert!((dir.length() - 1.0).abs() < 1e-12);
                    let (f2, u2, v2) = dir_to_face_uv(dir);
                    let back = face_uv_to_dir(f2, u2, v2);
                    worst = worst.max((back - dir).length());
                    if i > 0 && i < 40 && j > 0 && j < 40 {
                        assert_eq!(f2, face);
                        assert!((u2 - u).abs() < 1e-12 && (v2 - v).abs() < 1e-12);
                    }
                }
            }
        }
        assert!(worst < 1e-12, "écart aller-retour {worst}");
    }

    #[test]
    fn face_edges_are_shared_exactly() {
        // Chaque sommet d'arête d'une face coïncide exactement avec un sommet de la face voisine.
        let n = 16;
        for face in 0..FACE_COUNT {
            for k in 0..=n {
                let p = -1.0 + 2.0 * f64::from(k) / f64::from(n);
                for (u, v) in [(1.0, p), (-1.0, p), (p, 1.0), (p, -1.0)] {
                    let dir = face_uv_to_dir(face, u, v);
                    let found = (0..FACE_COUNT).filter(|&f| f != face).any(|other| {
                        (0..=n).any(|q| {
                            let w = -1.0 + 2.0 * f64::from(q) / f64::from(n);
                            [(1.0, w), (-1.0, w), (w, 1.0), (w, -1.0)]
                                .into_iter()
                                .any(|(a, b)| face_uv_to_dir(other, a, b) == dir)
                        })
                    });
                    assert!(found, "arête face {face} ({u}, {v}) non partagée");
                }
            }
        }
    }

    #[test]
    fn tangent_adjustment_is_nearly_equal_area() {
        // Rapport des angles solides des cellules extrêmes (centre / coin) d'une grille 32×32.
        let cell = |i: u32, j: u32| {
            let g = |k: u32| -1.0 + 2.0 * f64::from(k) / 32.0;
            let a = face_uv_to_dir(0, g(i), g(j));
            let b = face_uv_to_dir(0, g(i + 1), g(j));
            let c = face_uv_to_dir(0, g(i), g(j + 1));
            (b - a).cross(c - a).length()
        };
        let ratio = cell(16, 16) / cell(0, 0);
        assert!(ratio > 0.6 && ratio < 1.7, "rapport d'aires {ratio}");
    }

    #[test]
    fn grid_coord_is_exact_in_f32() {
        for level in [0, 5, 12, MAX_LEVEL_LIMIT] {
            let last = TILE_QUADS << level;
            for index in [0, 1, 2, last / 2, last - 1, last] {
                let exact = grid_coord(index, level);
                let scale = 2.0f32 / (TILE_QUADS << level) as f32;
                let gpu = index as f32 * scale - 1.0;
                assert_eq!(f64::from(gpu), exact, "niveau {level} indice {index}");
            }
        }
    }
}
