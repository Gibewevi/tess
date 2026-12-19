//! Bornes d'altitude affichée par tuile, miroir CPU de la réduction GPU (`shaders/reduce.wgsli` et
//! `tile_height_bound` de `lod_select.wgsli`).
//!
//! Sur GPU, la table (niveaux 0 à [`TABLE_LEVEL`]) est une réduction min/max **exacte** des texels de la cubemap
//! d'altitude (les sommets sont des interpolations bilinéaires de ces texels) ; au-delà, la sélection lit
//! directement les texels recouverts par la tuile. Sur CPU (tests, mesures), la même structure est approchée par
//! échantillonnage de `Terrain::height_frac` (5 × 5 points par tuile) élargi de la plus grande variation entre
//! échantillons voisins.
use crate::cube::{face_uv_to_dir, FACE_COUNT};
use crate::terrain::Terrain;
use std::sync::Arc;
use tess_world::TileKey;

/// Niveau le plus fin de la table (6 × 4⁷ = 98 304 tuiles de 16 × 16 cellules de cubemap).
pub const TABLE_LEVEL: u32 = 7;
/// Échantillons par côté de tuile (CPU).
const SAMPLES: u32 = 5;
/// Marge absolue (m), comme `BOUNDS_SLACK` côté GPU.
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

/// Bornes `[h_min, h_max]` (m) d'altitude affichée par tuile, niveaux 0 à [`TABLE_LEVEL`], plus échantillonnage
/// direct pour les tuiles plus fines.
#[derive(Clone, Debug)]
pub struct HeightTable {
    pub bounds: Vec<[f32; 2]>,
    terrain: Arc<Terrain>,
    scale_m: f32,
    flat_ocean: bool,
}

impl HeightTable {
    /// `scale_m` = R × exagération ; `flat_ocean` : la mer est affichée au niveau 0.
    pub fn build(terrain: Arc<Terrain>, scale_m: f32, flat_ocean: bool) -> Self {
        let mut table = Self {
            bounds: vec![[0.0; 2]; table_len()],
            terrain,
            scale_m,
            flat_ocean,
        };
        let n = 1u32 << TABLE_LEVEL;
        let mut leaves = vec![[0.0f32; 2]; (u32::from(FACE_COUNT) * n * n) as usize];
        {
            let this = &table;
            let threads = std::thread::available_parallelism().map_or(4, |t| t.get());
            let chunk = leaves.len().div_ceil(threads);
            std::thread::scope(|scope| {
                for (part, slice) in leaves.chunks_mut(chunk).enumerate() {
                    scope.spawn(move || {
                        for (k, out) in slice.iter_mut().enumerate() {
                            let index = (part * chunk + k) as u32;
                            *out = this.sample_bound(
                                (index / (n * n)) as u8,
                                TABLE_LEVEL,
                                index % n,
                                (index / n) % n,
                            );
                        }
                    });
                }
            });
        }
        let base = table_index(TABLE_LEVEL, 0, 0, 0);
        table.bounds[base..].copy_from_slice(&leaves);
        for level in (0..TABLE_LEVEL).rev() {
            let n = 1u32 << level;
            for face in 0..u32::from(FACE_COUNT) {
                for y in 0..n {
                    for x in 0..n {
                        let mut b = [f32::MAX, f32::MIN];
                        for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                            let c =
                                table.bounds[table_index(level + 1, face, 2 * x + dx, 2 * y + dy)];
                            b = [b[0].min(c[0]), b[1].max(c[1])];
                        }
                        table.bounds[table_index(level, face, x, y)] = b;
                    }
                }
            }
        }
        table
    }

    /// Altitude affichée (m) dans une direction.
    pub fn displayed_height(&self, dir: glam::Vec3) -> f32 {
        let h = self.terrain.height_frac(dir) * self.scale_m;
        if self.flat_ocean {
            h.max(0.0)
        } else {
            h
        }
    }

    /// Altitude minimale conservatrice de toute la planète (occultant d'horizon).
    pub fn min_height(&self) -> f32 {
        self.bounds[..6]
            .iter()
            .map(|b| b[0])
            .fold(f32::MAX, f32::min)
    }

    /// Borne de la tuile : table jusqu'à [`TABLE_LEVEL`], échantillonnage direct au-delà.
    pub fn get(&self, key: TileKey) -> [f32; 2] {
        let level = u32::from(key.level);
        if level <= TABLE_LEVEL {
            self.bounds[table_index(level, u32::from(key.face), key.x, key.y)]
        } else {
            self.sample_bound(key.face, level, key.x, key.y)
        }
    }

    fn sample_bound(&self, face: u8, level: u32, x: u32, y: u32) -> [f32; 2] {
        let n = f64::from(1u32 << level);
        let steps = f64::from(SAMPLES - 1);
        let coord = |tile: u32, k: u32| -1.0 + 2.0 * (f64::from(tile) + f64::from(k) / steps) / n;
        let mut grid = [[0.0f32; SAMPLES as usize]; SAMPLES as usize];
        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        for j in 0..SAMPLES {
            for i in 0..SAMPLES {
                let h =
                    self.displayed_height(face_uv_to_dir(face, coord(x, i), coord(y, j)).as_vec3());
                grid[j as usize][i as usize] = h;
                lo = lo.min(h);
                hi = hi.max(h);
            }
        }
        // Variation possible entre échantillons : plus grand écart entre voisins.
        let mut margin = 0.0f32;
        for j in 0..SAMPLES as usize {
            for i in 0..SAMPLES as usize {
                if i + 1 < SAMPLES as usize {
                    margin = margin.max((grid[j][i + 1] - grid[j][i]).abs());
                }
                if j + 1 < SAMPLES as usize {
                    margin = margin.max((grid[j + 1][i] - grid[j][i]).abs());
                }
            }
        }
        [lo - margin - SLACK_M, hi + margin + SLACK_M]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_layout_is_dense() {
        assert_eq!(table_index(0, 0, 0, 0), 0);
        assert_eq!(table_index(1, 0, 0, 0), 6);
        assert_eq!(table_index(2, 0, 0, 0), 30);
        assert_eq!(table_len(), 131_070);
    }

    #[test]
    fn table_bounds_contain_dense_samples() {
        let table = crate::lod::tests::shared_table();
        let mut state = 77u64;
        for _ in 0..300 {
            let mut next = || tess_core::pcg32(&mut state);
            let level = (next() % 11) as u8;
            let n = 1u32 << level;
            let key = TileKey {
                face: (next() % 6) as u8,
                level,
                x: next() % n,
                y: next() % n,
            };
            let [lo, hi] = table.get(key);
            for k in 0..100u32 {
                let u = -1.0
                    + 2.0 * (f64::from(key.x) + f64::from(next() % 1000) / 999.0) / f64::from(n);
                let v = -1.0
                    + 2.0 * (f64::from(key.y) + f64::from(next() % 1000) / 999.0) / f64::from(n);
                let h = table.displayed_height(face_uv_to_dir(key.face, u, v).as_vec3());
                assert!(
                    h >= lo && h <= hi,
                    "tuile {key:?} échantillon {k}: {h} ∉ [{lo}, {hi}]"
                );
            }
        }
    }
}
