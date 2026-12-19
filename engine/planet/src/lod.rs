//! Sélection CDLOD et culling (frustum + horizon), miroir CPU f64 du compute `planet.lod_select`.
//!
//! Le GPU exécute le même algorithme, niveau par niveau (file en largeur), dans `shaders/lod_select.wgsli`.
//! Cette version sert aux tests (couverture, écart de niveaux, conservativité du culling) et aux mesures.
use crate::bounds::HeightTable;
use crate::cube::{face_uv_to_dir, grid_coord, FACE_COUNT, TILE_QUADS};
use crate::noise::{height, ReliefParams};
use glam::{DMat4, DVec3, DVec4};
use std::collections::VecDeque;
use tess_world::TileKey;

/// Niveau minimal de subdivision, indépendant de la distance : rend le culling efficace en vue planète entière
/// (les grandes tuiles ont des volumes englobants trop grands pour être écartés près du limbe). Les tuiles
/// forcées au-delà de leur distance de LOD sont entièrement morphées (géométrie du niveau parent, grille 33×33).
pub const MIN_CULL_LEVEL: u32 = 4;

/// Paramètres de LOD et de relief partagés CPU/GPU.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LodParams {
    pub radius_m: f64,
    pub relief: ReliefParams,
    /// Rapport distance de subdivision / taille nominale de tuile. ≥ 2,5 (voir `crack_free_ratio`).
    pub lod_factor: f64,
    pub max_level: u32,
    /// Fraction finale de chaque anneau de LOD consacrée au morphing.
    pub morph_ratio: f64,
}

impl Default for LodParams {
    fn default() -> Self {
        Self {
            radius_m: crate::DEFAULT_RADIUS_KM * 1_000.0,
            relief: ReliefParams::default(),
            lod_factor: 6.0,
            max_level: 12,
            morph_ratio: 0.3,
        }
    }
}

impl LodParams {
    /// Rayon de la sphère occultante : point le plus bas du relief (table des bornes), à défaut `R − amplitude`.
    pub fn occluder_radius(&self, table: Option<&HeightTable>) -> f64 {
        let lowest = table.map_or(-f64::from(self.relief.amplitude_m), |t| {
            f64::from(t.min_height())
        });
        self.radius_m + lowest
    }

    /// Taille nominale (longueur d'arc d'arête) d'une tuile au niveau `level`.
    pub fn level_size(&self, level: u32) -> f64 {
        self.radius_m * std::f64::consts::FRAC_PI_2 / f64::from(1u32 << level)
    }

    /// Distance de LOD du niveau `level` : un nœud de niveau `level − 1` se subdivise si son volume englobant
    /// entre dans cette sphère autour de la caméra. Les tuiles de niveau `level` sont entièrement morphées
    /// vers la grille parente à cette distance.
    pub fn range(&self, level: u32) -> f64 {
        if level == 0 {
            f64::INFINITY
        } else {
            self.lod_factor * self.level_size(level)
        }
    }

    /// Début de la zone de morphing du niveau `level`.
    pub fn morph_start(&self, level: u32) -> f64 {
        self.range(level) * (1.0 - 0.5 * self.morph_ratio)
    }
}

/// Volume englobant conservateur d'une tuile (sphère), relief inclus.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TileBound {
    /// Centre de la sphère, repère planète.
    pub center: DVec3,
    pub radius: f64,
    /// Bornes d'altitude conservatrices de la tuile.
    pub h_min: f64,
    pub h_max: f64,
    /// Direction du centre de la tuile et demi-angle du cône contenant la tuile (vue du centre planète).
    pub center_dir: DVec3,
    pub cap_angle: f64,
}

fn tile_dir(key: TileKey, i: u32, j: u32) -> DVec3 {
    let level = u32::from(key.level);
    face_uv_to_dir(
        key.face,
        grid_coord(key.x * TILE_QUADS + i, level),
        grid_coord(key.y * TILE_QUADS + j, level),
    )
}

/// Direction du centre de la tuile.
pub fn tile_center_dir(key: TileKey) -> DVec3 {
    tile_dir(key, TILE_QUADS / 2, TILE_QUADS / 2)
}

/// Directions des 4 coins de la tuile.
pub fn tile_corner_dirs(key: TileKey) -> [DVec3; 4] {
    [
        tile_dir(key, 0, 0),
        tile_dir(key, TILE_QUADS, 0),
        tile_dir(key, 0, TILE_QUADS),
        tile_dir(key, TILE_QUADS, TILE_QUADS),
    ]
}

/// Sphère englobante conservatrice : les arêtes de tuile sont des grands cercles, donc le point le plus éloigné
/// du centre est un coin ; l'altitude est bornée par `h(centre) ± variation_bound(corde max)`, intersecté avec
/// la table des bornes ([`HeightTable`]) quand elle est fournie.
pub fn tile_bound(key: TileKey, params: &LodParams, table: Option<&HeightTable>) -> TileBound {
    let center_dir = tile_center_dir(key);
    let corners = tile_corner_dirs(key);
    let chord = corners
        .iter()
        .map(|c| (*c - center_dir).length())
        .fold(0.0, f64::max);
    let amplitude = f64::from(params.relief.amplitude_m);
    let h_center = f64::from(height(center_dir.as_vec3(), &params.relief));
    let delta = f64::from(params.relief.variation_bound(chord as f32));
    let mut h_min = (h_center - delta).max(-amplitude);
    let mut h_max = (h_center + delta).min(amplitude);
    if let Some(table) = table {
        let [lo, hi] = table.get(key);
        h_min = h_min.max(f64::from(lo));
        h_max = h_max.min(f64::from(hi));
    }
    let r_lo = params.radius_m + h_min;
    let r_hi = params.radius_m + h_max;
    let r_mid = 0.5 * (r_lo + r_hi);
    let center = center_dir * r_mid;
    let radius = corners
        .iter()
        .flat_map(|c| [(*c * r_lo - center).length(), (*c * r_hi - center).length()])
        .fold(r_mid - r_lo, f64::max);
    TileBound {
        center,
        radius,
        h_min,
        h_max,
        center_dir,
        cap_angle: 2.0 * (0.5 * chord).asin(),
    }
}

/// Test d'horizon conservateur : la sphère `(center, radius)` est écartée si elle est entièrement derrière le
/// plan d'horizon de la sphère occultante `r_min` **et** entièrement dans son cône d'ombre (apex caméra).
/// Tout point de cette région est caché : le segment caméra → point traverse le disque des points de tangence,
/// intérieur à l'occultant.
pub fn horizon_occluded(camera: DVec3, r_min: f64, center: DVec3, radius: f64) -> bool {
    let distance = camera.length();
    if distance <= r_min {
        return false;
    }
    let n = camera / distance;
    // Plan d'horizon : perpendiculaire à l'axe, à r_min²/|C| du centre.
    if center.dot(n) + radius >= r_min * r_min / distance {
        return false;
    }
    let sin_a = r_min / distance;
    let cos_a = ((distance - r_min) * (distance + r_min)).sqrt() / distance;
    let v = center - camera;
    let along = -v.dot(n);
    let perp = v.cross(n).length();
    along > 0.0 && along * sin_a - perp * cos_a >= radius
}

/// Marge angulaire (rad) du test de calotte, couvre les arrondis f32 du GPU.
pub const CAP_ANGLE_MARGIN: f64 = 1e-5;

/// Affinage par calotte (« horizon occlusion ») : la tuile est contenue dans la coquille
/// `calotte(center_dir, cap_angle) × [·, r_max]`. Un point de rayon `r` est caché par la sphère `r_min` ssi son
/// angle au point sous-caméra dépasse `acos(r_min/|C|) + acos(r_min/r)` ; ce seuil croît avec `r`, donc la
/// tuile est cachée si `angle(C, centre) − cap_angle > acos(r_min/|C|) + acos(r_min/r_max)`.
pub fn cap_occluded(
    camera: DVec3,
    r_min: f64,
    center_dir: DVec3,
    cap_angle: f64,
    r_max: f64,
) -> bool {
    let distance = camera.length();
    if distance <= r_min {
        return false;
    }
    let angle = (camera.dot(center_dir) / distance).clamp(-1.0, 1.0).acos();
    let limit = (r_min / distance).acos() + (r_min / r_max.max(r_min)).acos();
    angle - cap_angle - CAP_ANGLE_MARGIN > limit
}

/// Test d'horizon complet d'une tuile : sphère englobante (plan + cône) ou calotte.
pub fn tile_occluded(camera: DVec3, r_min: f64, params: &LodParams, bound: &TileBound) -> bool {
    horizon_occluded(camera, r_min, bound.center, bound.radius)
        || cap_occluded(
            camera,
            r_min,
            bound.center_dir,
            bound.cap_angle,
            params.radius_m + bound.h_max,
        )
}

/// Plans du frustum (gauche, droite, bas, haut, proche) extraits d'une matrice vue-projection relative caméra,
/// reverse-Z à plan lointain infini (pas de plan lointain).
#[derive(Clone, Copy, Debug)]
pub struct Frustum {
    pub planes: [DVec4; 5],
}

impl Frustum {
    pub fn from_view_proj(view_proj: DMat4) -> Self {
        let row = |r: usize| view_proj.row(r);
        let planes = [
            row(3) + row(0),
            row(3) - row(0),
            row(3) + row(1),
            row(3) - row(1),
            row(3) - row(2),
        ]
        .map(|p| p / p.truncate().length());
        Self { planes }
    }

    /// Vrai si la sphère (relative caméra) touche le frustum.
    pub fn intersects_sphere(&self, center: DVec3, radius: f64) -> bool {
        self.planes
            .iter()
            .all(|p| p.truncate().dot(center) + p.w >= -radius)
    }
}

/// Résultat de la sélection.
#[derive(Clone, Debug, Default)]
pub struct Selection {
    pub tiles: Vec<TileKey>,
    pub tested: u32,
    pub culled_frustum: u32,
    pub culled_horizon: u32,
}

impl Selection {
    /// Fraction de l'aire de la sphère couverte par les tuiles dessinées (aire quasi égale par niveau).
    pub fn area_fraction(&self) -> f64 {
        self.tiles
            .iter()
            .map(|t| 1.0 / (6.0 * 4f64.powi(i32::from(t.level))))
            .sum()
    }
}

/// Options de culling de la sélection CPU.
#[derive(Clone, Copy, Debug)]
pub struct Culling<'a> {
    pub frustum: Option<&'a Frustum>,
    pub horizon: bool,
}

/// Sélection CDLOD en largeur, identique au compute GPU : un nœud se subdivise si son volume englobant entre
/// dans `range(level + 1)` ; sinon il est dessiné (morphing par sommet).
pub fn select_tiles(
    camera: DVec3,
    culling: Culling<'_>,
    params: &LodParams,
    table: Option<&HeightTable>,
) -> Selection {
    let mut selection = Selection::default();
    let mut queue: VecDeque<TileKey> = (0..FACE_COUNT)
        .map(|face| TileKey {
            face,
            level: 0,
            x: 0,
            y: 0,
        })
        .collect();
    let r_min = params.occluder_radius(table);
    while let Some(key) = queue.pop_front() {
        selection.tested += 1;
        let bound = tile_bound(key, params, table);
        let relative = bound.center - camera;
        if let Some(frustum) = culling.frustum {
            if !frustum.intersects_sphere(relative, bound.radius) {
                selection.culled_frustum += 1;
                continue;
            }
        }
        if culling.horizon && tile_occluded(camera, r_min, params, &bound) {
            selection.culled_horizon += 1;
            continue;
        }
        let level = u32::from(key.level);
        if level < params.max_level
            && (level < MIN_CULL_LEVEL
                || relative.length() - bound.radius < params.range(level + 1))
        {
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                queue.push_back(TileKey {
                    face: key.face,
                    level: key.level + 1,
                    x: key.x * 2 + dx,
                    y: key.y * 2 + dy,
                });
            }
        } else {
            selection.tiles.push(key);
        }
    }
    selection
}

/// Altitude CPU (f64) au-dessus du rayon nominal, pour l'interface `PlanetSurfaceProvider`.
pub fn height_at(dir: DVec3, params: &ReliefParams) -> f64 {
    f64::from(height(dir.normalize().as_vec3(), params))
}

/// Vérifie la condition d'absence de fissure de CDLOD pour une tuile de niveau ≥ 1 : diamètre englobant
/// ≤ (1 − morph_ratio) · range(level). Renvoie le rapport diamètre / borne admissible (≤ 1 attendu).
pub fn crack_free_ratio(key: TileKey, params: &LodParams, table: Option<&HeightTable>) -> f64 {
    let bound = tile_bound(key, params, table);
    let level = u32::from(key.level);
    2.0 * bound.radius / ((1.0 - params.morph_ratio) * params.range(level))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cube::dir_to_face_uv;
    use std::collections::HashSet;
    use std::f64::consts::PI;

    fn table(params: &LodParams) -> HeightTable {
        HeightTable::build(&params.relief)
    }

    fn params() -> LodParams {
        LodParams {
            relief: ReliefParams::for_planet(1, LodParams::default().radius_m, 1.0),
            ..LodParams::default()
        }
    }

    fn key_containing(dir: DVec3, level: u8) -> TileKey {
        let (face, u, v) = dir_to_face_uv(dir);
        let n = 1u32 << level;
        let cell = |c: f64| (((c + 1.0) * 0.5 * f64::from(n)) as u32).min(n - 1);
        TileKey {
            face,
            level,
            x: cell(u),
            y: cell(v),
        }
    }

    fn level_at(set: &HashSet<TileKey>, dir: DVec3, max_level: u32) -> Option<u8> {
        let found: Vec<u8> = (0..=max_level as u8)
            .filter(|&l| set.contains(&key_containing(dir, l)))
            .collect();
        assert!(found.len() <= 1, "recouvrement de tuiles en {dir:?}");
        found.first().copied()
    }

    fn camera_at_altitude(altitude_m: f64, params: &LodParams) -> DVec3 {
        let dir = DVec3::new(0.3, 0.8, 0.5).normalize();
        let ground = height_at(dir, &params.relief).max(0.0);
        dir * (params.radius_m + ground + altitude_m)
    }

    #[test]
    fn selection_covers_sphere_exactly_once_without_culling() {
        let params = params();
        let table = table(&params);
        for altitude in [0.05, 0.5, 2.0] {
            let camera = camera_at_altitude(altitude * params.radius_m, &params);
            let selection = select_tiles(
                camera,
                Culling {
                    frustum: None,
                    horizon: false,
                },
                &params,
                Some(&table),
            );
            assert!((selection.area_fraction() - 1.0).abs() < 1e-9);
            let set: HashSet<TileKey> = selection.tiles.iter().copied().collect();
            assert_eq!(set.len(), selection.tiles.len());
            let mut state = 5u64;
            for _ in 0..2_000 {
                let mut next = || tess_core::pcg32(&mut state) as f64 / f64::from(u32::MAX) - 0.5;
                let dir = DVec3::new(next(), next(), next()).normalize();
                assert!(level_at(&set, dir, params.max_level).is_some());
            }
        }
    }

    #[test]
    fn neighbouring_tiles_differ_by_at_most_one_level() {
        let params = params();
        let table = table(&params);
        let camera = camera_at_altitude(0.05 * params.radius_m, &params);
        let selection = select_tiles(
            camera,
            Culling {
                frustum: None,
                horizon: false,
            },
            &params,
            Some(&table),
        );
        let set: HashSet<TileKey> = selection.tiles.iter().copied().collect();
        // Points de part et d'autre de chaque arête de tuile proche de la caméra.
        for tile in selection.tiles.iter().filter(|t| t.level >= 6) {
            let level = u32::from(tile.level);
            let eps = 1e-3 / f64::from(1u32 << level);
            let n = TILE_QUADS << level;
            for k in [1, 17, 32, 47, 63] {
                let along = tile.x * TILE_QUADS + k;
                let across = [
                    (tile.x * TILE_QUADS, tile.y * TILE_QUADS + k),
                    ((tile.x + 1) * TILE_QUADS, tile.y * TILE_QUADS + k),
                    (along, tile.y * TILE_QUADS),
                    (along, (tile.y + 1) * TILE_QUADS),
                ];
                for (gi, gj) in across {
                    if gi == 0 || gj == 0 || gi == n || gj == n {
                        continue; // arête de face : couverte par le test de couverture
                    }
                    let u = grid_coord(gi, level);
                    let v = grid_coord(gj, level);
                    let a = face_uv_to_dir(tile.face, u - eps, v - eps);
                    let b = face_uv_to_dir(tile.face, u + eps, v + eps);
                    let la = level_at(&set, a, params.max_level).expect("couvert");
                    let lb = level_at(&set, b, params.max_level).expect("couvert");
                    assert!(la.abs_diff(lb) <= 1, "saut de niveaux {la} → {lb}");
                }
            }
        }
    }

    #[test]
    fn bounds_satisfy_crack_free_condition() {
        let params = params();
        let table = table(&params);
        let mut worst: f64 = 0.0;
        for level in 1..=params.max_level as u8 {
            let n = 1u32 << level;
            for face in 0..FACE_COUNT {
                for (x, y) in [(0, 0), (n / 2, n / 2), (n - 1, 0), (n / 3, n / 5)] {
                    let key = TileKey { face, level, x, y };
                    worst = worst.max(crack_free_ratio(key, &params, None));
                    worst = worst.max(crack_free_ratio(key, &params, Some(&table)));
                }
            }
        }
        assert!(worst <= 1.0, "condition CDLOD violée : {worst}");
    }

    #[test]
    fn tile_bound_contains_sampled_terrain() {
        let params = params();
        let table = table(&params);
        for key in [
            TileKey {
                face: 2,
                level: 3,
                x: 5,
                y: 1,
            },
            TileKey {
                face: 4,
                level: 9,
                x: 300,
                y: 17,
            },
            TileKey {
                face: 1,
                level: 0,
                x: 0,
                y: 0,
            },
        ] {
            let bound = tile_bound(key, &params, Some(&table));
            for i in (0..=TILE_QUADS).step_by(4) {
                for j in (0..=TILE_QUADS).step_by(4) {
                    let dir = tile_dir(key, i, j);
                    let h = height_at(dir, &params.relief);
                    assert!(h >= bound.h_min - 1e-3 && h <= bound.h_max + 1e-3);
                    let p = dir * (params.radius_m + h);
                    assert!((p - bound.center).length() <= bound.radius * (1.0 + 1e-9));
                }
            }
        }
    }

    /// Le segment caméra → point touche-t-il la sphère occultante ?
    fn segment_hits_sphere(camera: DVec3, point: DVec3, r: f64) -> bool {
        let d = point - camera;
        let t = (-camera.dot(d) / d.length_squared()).clamp(0.0, 1.0);
        (camera + d * t).length() < r
    }

    #[test]
    fn horizon_test_is_conservative() {
        let r_min = 6_359_000.0;
        let mut state = 11u64;
        let mut culled = 0;
        for _ in 0..20_000 {
            let mut next = || tess_core::pcg32(&mut state) as f64 / f64::from(u32::MAX);
            let camera = DVec3::new(next() - 0.5, next() - 0.5, next() - 0.5).normalize()
                * (r_min + 1_000.0 + next().powi(3) * 3e7);
            let center = DVec3::new(next() - 0.5, next() - 0.5, next() - 0.5).normalize()
                * (r_min + next() * 30_000.0);
            let radius = 10.0 + next().powi(2) * 400_000.0;
            if !horizon_occluded(camera, r_min, center, radius) {
                continue;
            }
            culled += 1;
            // Tout point de la sphère écartée (échantillons sur sa surface) doit être caché.
            for k in 0..64 {
                let mut s = k as u64 * 7 + 3;
                let mut next = || tess_core::pcg32(&mut s) as f64 / f64::from(u32::MAX) - 0.5;
                let offset = DVec3::new(next(), next(), next()).normalize() * radius;
                assert!(
                    segment_hits_sphere(camera, center + offset, r_min),
                    "point visible écarté"
                );
            }
        }
        assert!(culled > 1_000, "trop peu de cas écartés ({culled})");
    }

    #[test]
    fn cap_test_is_conservative() {
        let r_min = 6_359_000.0;
        let r_max = 6_383_000.0;
        let mut state = 23u64;
        let mut culled = 0;
        for _ in 0..20_000 {
            let mut next = || tess_core::pcg32(&mut state) as f64 / f64::from(u32::MAX);
            let camera = DVec3::new(next() - 0.5, next() - 0.5, next() - 0.5).normalize()
                * (r_min + 1_000.0 + next().powi(3) * 3e7);
            let center_dir = DVec3::new(next() - 0.5, next() - 0.5, next() - 0.5).normalize();
            let cap = next().powi(2) * 0.3;
            if !cap_occluded(camera, r_min, center_dir, cap, r_max) {
                continue;
            }
            culled += 1;
            for k in 0..64u64 {
                let mut s = k * 13 + 5;
                let mut next = || tess_core::pcg32(&mut s) as f64 / f64::from(u32::MAX);
                // Point du bord de la calotte (le plus défavorable) à une altitude quelconque.
                let side = center_dir.any_orthonormal_pair();
                let turn = next() * std::f64::consts::TAU;
                let axis = side.0 * turn.cos() + side.1 * turn.sin();
                let dir = center_dir * cap.cos() + axis * cap.sin();
                let point = dir * (r_min + next() * (r_max - r_min));
                assert!(
                    segment_hits_sphere(camera, point, r_min),
                    "point visible écarté"
                );
            }
        }
        assert!(culled > 1_000, "trop peu de cas écartés ({culled})");
    }

    #[test]
    fn horizon_test_keeps_peaks_above_horizon() {
        // Une montagne juste derrière le point de tangence, qui dépasse l'horizon, n'est jamais écartée.
        let r_min = 6_000_000.0;
        let camera = DVec3::new(0.0, 0.0, 7_000_000.0);
        let tangent_angle = (r_min / camera.length()).acos();
        let beyond = tangent_angle + 0.01;
        let peak_dir = DVec3::new(beyond.sin(), 0.0, beyond.cos());
        let peak = peak_dir * (r_min + 60_000.0);
        assert!(!segment_hits_sphere(camera, peak, r_min));
        assert!(!horizon_occluded(camera, r_min, peak, 10.0));
        assert!(!cap_occluded(camera, r_min, peak_dir, 0.0, peak.length()));
        let low = peak_dir * (r_min + 1.0);
        assert!(segment_hits_sphere(camera, low, r_min));
        assert!(horizon_occluded(camera, r_min, low, 0.5));
        assert!(cap_occluded(camera, r_min, peak_dir, 0.0, r_min + 1.0));
    }

    #[test]
    fn whole_planet_view_draws_less_than_half() {
        let params = params();
        let table = table(&params);
        // Vue planète entière : caméra à π R du centre (rayon apparent 18,6°, la planète tient dans le champ
        // de 50°). Relief ADR-005 (±0,03 R) : les sommets restent visibles derrière l'horizon de R_min ; plus
        // loin, la part visible croît (≈ 50,5 % à 4 R), d'où la table de bornes et MIN_CULL_LEVEL = 4.
        let camera = DVec3::new(0.0, 0.3, 0.95).normalize() * PI * params.radius_m;
        let selection = select_tiles(
            camera,
            Culling {
                frustum: None,
                horizon: true,
            },
            &params,
            Some(&table),
        );
        assert!(selection.culled_horizon > 0);
        assert!(selection.area_fraction() < 0.5);
    }

    fn frustum_for(camera: DVec3, forward: DVec3) -> Frustum {
        let right = forward.cross(DVec3::Y).normalize();
        let up = right.cross(forward);
        let orientation =
            glam::DQuat::from_mat3(&glam::DMat3::from_cols(right, up, -forward)).normalize();
        let state = tess_world::CameraState {
            position: camera,
            orientation,
            fov_y_rad: 50f32.to_radians(),
            near_m: 1.0,
        };
        let view_proj = state.proj_reverse_z(16.0 / 9.0) * state.view_rotation();
        Frustum::from_view_proj(view_proj.as_dmat4())
    }

    /// Mesures du rapport (`cargo test -p tess-planet tile_counts -- --nocapture`).
    #[test]
    fn tile_counts_orbit_and_low_altitude() {
        let params = params();
        let table = table(&params);
        let orbit = DVec3::new(0.0, 0.3f64.sin(), 0.3f64.cos()) * PI * params.radius_m;
        let low = camera_at_altitude(0.05 * params.radius_m, &params);
        let tangent = low.cross(DVec3::Y).normalize();
        let horizon_view = (tangent - low.normalize() * 0.05).normalize();
        let cases = [
            ("orbite π R", orbit, -orbit.normalize()),
            ("orbite 4 R", orbit * (4.0 / PI), -orbit.normalize()),
            ("0,05 R, vers le bas", low, -low.normalize()),
            ("0,05 R, vers l'horizon", low, horizon_view),
        ];
        for (name, camera, forward) in cases {
            let frustum = frustum_for(camera, forward);
            let all = select_tiles(
                camera,
                Culling {
                    frustum: None,
                    horizon: false,
                },
                &params,
                Some(&table),
            );
            let culled = select_tiles(
                camera,
                Culling {
                    frustum: Some(&frustum),
                    horizon: true,
                },
                &params,
                Some(&table),
            );
            println!(
                "{name}: candidates {} (aire 100 %), dessinées {} (aire {:.1} %), testés {}, frustum {}, horizon {}",
                all.tiles.len(),
                culled.tiles.len(),
                culled.area_fraction() * 100.0,
                culled.tested,
                culled.culled_frustum,
                culled.culled_horizon
            );
            assert!(culled.tiles.len() < all.tiles.len());
            assert!(culled.tiles.len() < 16_384);
        }
    }
}
