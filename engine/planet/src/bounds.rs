//! Table des bornes d'altitude par tuile (niveaux 0 à [`TABLE_LEVEL`]), calculée sur CPU et envoyée au GPU.
//!
//! Avec le relief ADR-005 (±0,03 R), la borne analytique (`h(centre) ± variation_bound`) sature à toute
//! l'amplitude pour les grandes tuiles : les sommets possibles « dépassent » l'horizon partout et le culling ne
//! retire presque rien. La table donne des bornes serrées et conservatrices : min/max de 17×17 échantillons par
//! tuile du niveau [`TABLE_LEVEL`], élargis de la variation possible entre échantillons voisins, puis agrégés
//! vers les niveaux parents. Les tuiles plus fines intersectent la borne analytique avec celle de leur ancêtre.
//! Elle préfigure la pyramide min/max de la cubemap d'altitude (T1.2).
use crate::cube::{face_uv_to_dir, FACE_COUNT};
use crate::noise::{height, ReliefParams};
use tess_world::TileKey;

/// Niveau le plus fin de la table (6 × 4⁵ = 6 144 tuiles).
pub const TABLE_LEVEL: u32 = 5;
/// Échantillons par côté de tuile au niveau [`TABLE_LEVEL`].
const SAMPLES: u32 = 17;
/// Marge de sécurité sur la corde des cellules (distorsion de la projection dans une tuile).
const CELL_CHORD_SAFETY: f64 = 1.25;
/// Marge absolue (m) : écarts d'arrondi entre l'altitude CPU et les deux évaluations GPU.
const SLACK_M: f32 = 1.0;

/// Index de la tuile `(face, level, x, y)` dans la table (niveaux concaténés).
pub fn table_index(level: u32, face: u32, x: u32, y: u32) -> usize {
    let offset = 6 * ((1usize << (2 * level)) - 1) / 3;
    let n = 1usize << level;
    offset + face as usize * n * n + y as usize * n + x as usize
}

/// Nombre total d'entrées de la table.
pub fn table_len() -> usize {
    table_index(TABLE_LEVEL + 1, 0, 0, 0)
}

/// Bornes `[h_min, h_max]` (m) par tuile, niveaux 0 à [`TABLE_LEVEL`].
#[derive(Clone, Debug, PartialEq)]
pub struct HeightTable {
    pub bounds: Vec<[f32; 2]>,
}

impl HeightTable {
    pub fn build(relief: &ReliefParams) -> Self {
        let n = 1u32 << TABLE_LEVEL;
        let finest: Vec<[f32; 2]> = (0..u32::from(FACE_COUNT) * n * n)
            .into_iter()
            .map(|index| {
                let face = index / (n * n);
                let y = (index / n) % n;
                let x = index % n;
                leaf_bound(face as u8, x, y, relief)
            })
            .collect();
        let mut bounds = vec![[0.0f32; 2]; table_len()];
        let base = table_index(TABLE_LEVEL, 0, 0, 0);
        bounds[base..].copy_from_slice(&finest);
        for level in (0..TABLE_LEVEL).rev() {
            let n = 1u32 << level;
            for face in 0..u32::from(FACE_COUNT) {
                for y in 0..n {
                    for x in 0..n {
                        let mut b = [f32::MAX, f32::MIN];
                        for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                            let c = bounds[table_index(level + 1, face, 2 * x + dx, 2 * y + dy)];
                            b = [b[0].min(c[0]), b[1].max(c[1])];
                        }
                        bounds[table_index(level, face, x, y)] = b;
                    }
                }
            }
        }
        Self { bounds }
    }

    /// Altitude minimale conservatrice de toute la planète (occultant d'horizon).
    pub fn min_height(&self) -> f32 {
        self.bounds[..6]
            .iter()
            .map(|b| b[0])
            .fold(f32::MAX, f32::min)
    }

    /// Borne de la tuile, ou de son ancêtre au niveau [`TABLE_LEVEL`] si elle est plus fine.
    pub fn get(&self, key: TileKey) -> [f32; 2] {
        let level = u32::from(key.level);
        let table_level = level.min(TABLE_LEVEL);
        let shift = level - table_level;
        self.bounds[table_index(
            table_level,
            u32::from(key.face),
            key.x >> shift,
            key.y >> shift,
        )]
    }
}

fn leaf_bound(face: u8, x: u32, y: u32, relief: &ReliefParams) -> [f32; 2] {
    let n = f64::from(1u32 << TABLE_LEVEL);
    let steps = f64::from(SAMPLES - 1);
    let coord = |tile: u32, k: u32| -1.0 + 2.0 * (f64::from(tile) + f64::from(k) / steps) / n;
    let mut lo = f32::MAX;
    let mut hi = f32::MIN;
    for j in 0..SAMPLES {
        for i in 0..SAMPLES {
            let h = height(
                face_uv_to_dir(face, coord(x, i), coord(y, j)).as_vec3(),
                relief,
            );
            lo = lo.min(h);
            hi = hi.max(h);
        }
    }
    // Tout point de la tuile est à moins d'une demi-diagonale de cellule d'un échantillon.
    let c00 = face_uv_to_dir(face, coord(x, 0), coord(y, 0));
    let c11 = face_uv_to_dir(face, coord(x, SAMPLES - 1), coord(y, SAMPLES - 1));
    let cell_half_diagonal = 0.5 * (c11 - c00).length() / steps * CELL_CHORD_SAFETY;
    let margin = relief.variation_bound(cell_half_diagonal as f32) + SLACK_M;
    let amplitude = relief.amplitude_m;
    [(lo - margin).max(-amplitude), (hi + margin).min(amplitude)]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lod::{tile_bound, LodParams};

    #[test]
    fn index_layout_is_dense() {
        assert_eq!(table_index(0, 0, 0, 0), 0);
        assert_eq!(table_index(1, 0, 0, 0), 6);
        assert_eq!(table_index(2, 0, 0, 0), 30);
        assert_eq!(table_len(), 8_190);
    }

    #[test]
    fn table_bounds_contain_dense_samples() {
        let params = LodParams {
            relief: ReliefParams::for_planet(3, 100_000.0, 1.0),
            ..LodParams::default()
        };
        let table = HeightTable::build(&params.relief);
        let mut state = 77u64;
        for _ in 0..300 {
            let mut next = || tess_core::pcg32(&mut state);
            let level = (next() % 9) as u8;
            let n = 1u32 << level;
            let key = TileKey {
                face: (next() % 6) as u8,
                level,
                x: next() % n,
                y: next() % n,
            };
            let [lo, hi] = table.get(key);
            let bound = tile_bound(key, &params, Some(&table));
            for k in 0..200u32 {
                let u = -1.0
                    + 2.0 * (f64::from(key.x) + f64::from(next() % 1000) / 999.0) / f64::from(n);
                let v = -1.0
                    + 2.0 * (f64::from(key.y) + f64::from(next() % 1000) / 999.0) / f64::from(n);
                let h = height(face_uv_to_dir(key.face, u, v).as_vec3(), &params.relief);
                assert!(
                    h >= lo && h <= hi,
                    "tuile {key:?} échantillon {k}: {h} ∉ [{lo}, {hi}]"
                );
                assert!(f64::from(h) >= bound.h_min && f64::from(h) <= bound.h_max);
            }
        }
    }

    #[test]
    fn table_is_tighter_than_analytic_bound() {
        let relief = ReliefParams::for_planet(1, 100_000.0, 1.0);
        let table = HeightTable::build(&relief);
        let spans: f32 = (0..6u8)
            .map(|face| {
                let [lo, hi] = table.get(TileKey {
                    face,
                    level: 3,
                    x: 2,
                    y: 5,
                });
                hi - lo
            })
            .sum::<f32>()
            / 6.0;
        assert!(spans < 1.5 * relief.amplitude_m, "étendue moyenne {spans}");
    }
}
