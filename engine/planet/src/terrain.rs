//! Générateur de relief miniature v1 (T1.2, ADR-005 §1 bis) : couches séparées, toutes en fractions du rayon R.
//!
//! 1. **Squelette tectonique** ([`Skeleton`]) : 8 à 13 plaques (Voronoï sphérique sur un domaine déformé),
//!    continentales ou océaniques, chacune animée d'une rotation (vecteur ω) ; le mouvement relatif type chaque
//!    frontière (convergente, divergente, transformante).
//! 2. **Grille de structure** (CPU, 6 × 389² texels avec bordure) : croûte (plaques + bruit continental déformé →
//!    baies, péninsules), chaînes de montagnes arrondies le long des frontières convergentes, arcs insulaires,
//!    chaînes de points chauds (archipels), rifts ; niveau de la mer par percentile (`water_fraction`) ; distance
//!    signée exacte à la côte (segments du trait de côte) ; humidité. Opérations non locales (percentile, distance)
//!    possibles parce que la grille est sur CPU : c'est là que P5 ajoutera rivières et érosion stylisée.
//! 3. **Forme finale** ([`Terrain::height_frac`]) : B-spline cubique de la grille + profil côtier (plage en
//!    palier, plateau continental) + détail de collines basse fréquence. Exécutée à l'identique sur GPU
//!    (`shaders/generate.wgsli`) pour remplir la cubemap d'altitude ; ce module en est le miroir CPU (`height_at`).
//!
//! Tout est fonction pure de `(seed, TerrainParams, GENERATOR_VERSION)` : sous-graines `xxhash64`, PCG32,
//! parallélisme par plages d'indices (résultat indépendant du nombre de threads).
use crate::noise::gradient_noise;
use glam::{DVec3, Vec3};
use std::time::Instant;

/// Cellules de la grille de structure par arête de face (texel ≈ 0,0041 R).
pub const STRUCTURE_CELLS: u32 = 384;
/// Texels de bordure de chaque côté de la face (B-spline à 4×4 échantillons sans changer de face).
pub const APRON: u32 = 2;
/// Texels par côté de la grille de structure (coins alignés + bordure).
pub const STRUCTURE_SIDE: u32 = STRUCTURE_CELLS + 1 + 2 * APRON;
/// Canaux par texel de structure (deux `vec4<f32>` côté GPU).
pub const CHANNELS: usize = 8;

/// Canaux de la grille de structure (fractions de R sauf mention).
pub mod channel {
    /// Distance signée à la côte (+ terre, − mer), bornée à ± [`super::COAST_DISTANCE_MAX`].
    pub const COAST: usize = 0;
    /// Relief des terres au-dessus de la plaine côtière (montagnes + plateaux), ≥ 0.
    pub const RELIEF: usize = 1;
    /// Profondeur du fond océanique loin des côtes, > 0.
    pub const DEPTH: usize = 2;
    /// Masque de montagne 0..1 (roche, neige).
    pub const UPLIFT: usize = 3;
    /// Humidité 0..1 (biomes).
    pub const MOISTURE: usize = 4;
    /// Distance à la frontière de plaque la plus proche.
    pub const BOUNDARY: usize = 5;
    /// Identifiant de plaque (entier stocké en flottant).
    pub const PLATE: usize = 6;
    /// Réservé : distance à la rivière la plus proche (crochet des rivières, P5). Vaut `COAST_DISTANCE_MAX`.
    pub const RIVER: usize = 7;
}

// ---- Profil final (fractions de R), miroir de shaders/generate.wgsli (test `wgsl_constants_mirror_rust`) ----

/// Largeur de la plage (terrasse de sable).
pub const BEACH_WIDTH: f32 = 0.010;
/// Hauteur de la terrasse de plage.
pub const BEACH_HEIGHT: f32 = 0.0020;
/// Largeur de la marche arrondie entre plage et plaine (« palier »).
pub const STEP_WIDTH: f32 = 0.007;
/// Hauteur de la marche.
pub const STEP_HEIGHT: f32 = 0.0045;
/// Distance d'effacement du relief vers le rivage.
pub const RELIEF_FADE: f32 = 0.035;
/// Largeur de la rampe vers le plateau continental immergé.
pub const SHELF_RAMP: f32 = 0.006;
/// Profondeur du plateau continental (eau turquoise).
pub const SHELF_DEPTH: f32 = 0.0035;
/// Largeur du plateau continental.
pub const SHELF_WIDTH: f32 = 0.022;
/// Largeur du talus vers le fond océanique.
pub const DROP_WIDTH: f32 = 0.025;
/// Amplitude des collines (détail basse fréquence, terres seulement).
pub const HILL_HEIGHT: f32 = 0.006;
/// Fréquence des collines (cycles par rayon).
pub const HILL_FREQUENCY: f32 = 8.0;
/// Borne de la distance à la côte stockée.
pub const COAST_DISTANCE_MAX: f32 = 0.06;

// ---- Squelette ----

/// Plaques au plus (taille des tableaux de travail).
const MAX_PLATES: usize = 16;
/// Température du mélange doux de croûte entre plaques (unités de produit scalaire).
const CRUST_TAU: f32 = 0.10;
/// Demi-largeur du fondu de validité d'une paire de plaques (unités de produit scalaire).
const PAIR_DELTA: f32 = 0.012;
/// Gain croûte → potentiel de terre (plaque continentale +, océanique −), sans unité.
const CRUST_WEIGHT: f32 = 0.6;
/// Conversion du potentiel de croûte (sans unité) en altitude (fraction de R) : le potentiel de terre est une
/// altitude, les reliefs tectoniques s'y ajoutent directement (un arc de 0,04 R sur fond océanique émerge).
const LAND_SCALE: f32 = 0.035;
/// Hauteur max des montagnes (saturation douce), fraction de R.
const MOUNTAIN_MAX: f32 = 0.075;
/// Hauteur des plaines intérieures.
const PLAIN_HEIGHT: f32 = 0.012;

/// Paramètres du générateur (issus du `PlanetDescriptor`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerrainParams {
    pub seed: u64,
    /// Fraction de la surface sous la mer (percentile).
    pub water_fraction: f32,
    /// Quantité de montagnes 0..1 (0,2 = référence).
    pub mountain_amount: f32,
}

impl Default for TerrainParams {
    fn default() -> Self {
        Self {
            seed: 1,
            water_fraction: 0.7,
            mountain_amount: 0.2,
        }
    }
}

impl TerrainParams {
    pub fn from_descriptor(descriptor: &tess_world::PlanetDescriptor) -> Self {
        Self {
            seed: descriptor.seed,
            water_fraction: descriptor.water_fraction,
            mountain_amount: descriptor.mountain_amount,
        }
    }
}

/// Plaque tectonique.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plate {
    /// Germe du Voronoï (direction unitaire).
    pub center: Vec3,
    /// Vecteur rotation : vitesse en `p` = `omega × p`.
    pub omega: Vec3,
    pub continental: bool,
}

/// Type de frontière, d'après le mouvement relatif des deux plaques.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundaryKind {
    Convergent,
    Divergent,
    Transform,
}

/// Frontière la plus proche d'un point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundaryInfo {
    /// Plaque contenant le point, plaque voisine.
    pub plates: (usize, usize),
    pub kind: BoundaryKind,
    /// Vitesse de rapprochement (> 0 convergent), unités de ω.
    pub convergence: f32,
    /// Distance à la frontière (fraction de R, domaine déformé).
    pub distance: f32,
}

/// Mont sous-marin / île d'une chaîne de point chaud.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Bump {
    center: Vec3,
    radius: f32,
    height: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Seeds {
    warp: u32,
    warp_fine: u32,
    continent: u32,
    peninsula: u32,
    meander: u32,
    along: u32,
    islands: u32,
    moisture: u32,
    hills: u32,
}

/// Squelette tectonique et graines des couches.
#[derive(Clone, Debug, PartialEq)]
pub struct Skeleton {
    pub plates: Vec<Plate>,
    bumps: Vec<Bump>,
    seeds: Seeds,
    /// `|c_i − c_j|` (corde) pour chaque paire.
    chord: Vec<f32>,
    /// Amplitude des chaînes (fraction de R), d'après `mountain_amount`.
    mountain_height: f32,
}

/// Sous-graine 32 bits d'un domaine (`docs/procedural.md`).
pub fn sub_seed(seed: u64, domain: &[u8]) -> u32 {
    tess_core::xxhash64(domain, seed) as u32
}

struct Rng(tess_core::Pcg32);

impl Rng {
    fn new(seed: u64, domain: &[u8]) -> Self {
        Self(tess_core::Pcg32::new(tess_core::xxhash64(domain, seed), 7))
    }
    fn next(&mut self) -> f32 {
        (self.0.next_u32() >> 8) as f32 / (1u32 << 24) as f32
    }
    fn dir(&mut self) -> Vec3 {
        let z = 2.0 * self.next() - 1.0;
        let phi = std::f32::consts::TAU * self.next();
        let r = (1.0 - z * z).max(0.0).sqrt();
        Vec3::new(r * phi.cos(), z, r * phi.sin())
    }
}

/// Lissage C2 (`smootherstep`) de 0 à 1.
pub fn smooth01(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Cloche à support compact, sommet arrondi (C2) : `(1 − t²)³`.
fn bell(t: f32) -> f32 {
    let s = 1.0 - t * t;
    if s <= 0.0 {
        0.0
    } else {
        s * s * s
    }
}

fn fbm(p: Vec3, seed: u32, octaves: u32) -> f32 {
    let (mut sum, mut amplitude, mut frequency, mut norm) = (0.0, 1.0, 1.0, 0.0);
    for octave in 0..octaves {
        sum += amplitude * gradient_noise(p * frequency, seed.wrapping_add(octave * 0x9E37_79B9));
        norm += amplitude;
        amplitude *= 0.5;
        frequency *= 2.03;
    }
    sum / norm
}

fn vector_noise(p: Vec3, seed: u32) -> Vec3 {
    Vec3::new(
        gradient_noise(p, seed),
        gradient_noise(p + Vec3::splat(31.7), seed ^ 0x68E3_1DA4),
        gradient_noise(p - Vec3::splat(47.3), seed ^ 0xB529_7A4D),
    )
}

impl Skeleton {
    pub fn generate(params: &TerrainParams) -> Self {
        let seed = params.seed;
        let mut rng = Rng::new(seed, b"plates");
        let count = 8 + (rng.0.next_u32() % 6) as usize;
        // Germes répartis sans être réguliers : séparation angulaire minimale décroissante.
        let mut min_angle = 0.8 * (4.0 * std::f32::consts::PI / count as f32).sqrt();
        let mut centers: Vec<Vec3> = Vec::with_capacity(count);
        let mut tries = 0;
        while centers.len() < count {
            let c = rng.dir();
            if centers.iter().all(|o| o.dot(c).clamp(-1.0, 1.0).acos() > min_angle) {
                centers.push(c);
            }
            tries += 1;
            if tries % 200 == 0 {
                min_angle *= 0.92;
            }
        }
        let mut plates: Vec<Plate> = centers
            .iter()
            .map(|&center| Plate {
                center,
                omega: rng.dir() * (0.5 + 0.5 * rng.next()),
                continental: false,
            })
            .collect();
        // Plaques continentales groupées en un ou deux blocs (frontières continent-continent → chaînes
        // intérieures), jusqu'à couvrir ~ la surface émergée visée (+ marge : les côtes ne suivent pas les
        // frontières).
        let areas = plate_areas(&plates);
        let target = (1.0 - params.water_fraction).clamp(0.05, 0.95) * 1.15 + 0.05;
        let clusters = 2 + (rng.0.next_u32() % 2) as usize;
        let mut covered = 0.0;
        let mut seeds_left = clusters;
        while covered < target && plates.iter().any(|p| !p.continental) {
            let free: Vec<usize> = (0..count).filter(|&k| !plates[k].continental).collect();
            let grow = plates.iter().any(|p| p.continental) && (seeds_left == 0 || rng.next() < 0.5);
            let pick = if grow {
                // Plaque libre la plus proche d'un bloc existant.
                *free
                    .iter()
                    .max_by(|&&a, &&b| {
                        let near = |k: usize| {
                            plates
                                .iter()
                                .filter(|p| p.continental)
                                .map(|p| p.center.dot(plates[k].center))
                                .fold(f32::MIN, f32::max)
                        };
                        near(a).total_cmp(&near(b))
                    })
                    .unwrap_or(&free[0])
            } else {
                seeds_left = seeds_left.saturating_sub(1);
                free[(rng.0.next_u32() as usize) % free.len()]
            };
            plates[pick].continental = true;
            covered += areas[pick];
        }
        if plates.iter().all(|p| p.continental) {
            plates[0].continental = false;
        }
        let mut chord = vec![0.0; count * count];
        for i in 0..count {
            for j in 0..count {
                chord[i * count + j] = (plates[i].center - plates[j].center).length().max(1e-4);
            }
        }
        // Chaînes de points chauds sur les plaques océaniques : îles alignées le long du mouvement de la plaque,
        // la plus jeune (haute) en tête.
        let mut bump_rng = Rng::new(seed, b"hotspots");
        let chains = 2 + bump_rng.0.next_u32() % 3;
        let mut bumps = Vec::new();
        for _ in 0..chains {
            let mut start = bump_rng.dir();
            for _ in 0..64 {
                if !plates[nearest_plate(&plates, start)].continental {
                    break;
                }
                start = bump_rng.dir();
            }
            let plate = plates[nearest_plate(&plates, start)];
            let motion = plate.omega.cross(start);
            let trail = if motion.length() > 1e-3 {
                -motion.normalize()
            } else {
                start.any_orthonormal_vector()
            };
            let links = 4 + bump_rng.0.next_u32() % 4;
            for k in 0..links {
                let angle = 0.07 * k as f32 * (0.85 + 0.3 * bump_rng.next());
                let side = start.cross(trail) * 0.015 * (bump_rng.next() - 0.5);
                let center = (start * angle.cos() + trail * angle.sin() + side).normalize();
                let age = k as f32 / links as f32;
                bumps.push(Bump {
                    center,
                    radius: 0.045 * (1.0 - 0.45 * age) * (0.8 + 0.4 * bump_rng.next()),
                    height: 0.07 * (1.0 - 0.6 * age) * (0.85 + 0.3 * bump_rng.next()),
                });
            }
        }
        let amount = params.mountain_amount.clamp(0.0, 1.0);
        Self {
            plates,
            bumps,
            seeds: Seeds {
                warp: sub_seed(seed, b"warp"),
                warp_fine: sub_seed(seed, b"warp-fine"),
                continent: sub_seed(seed, b"continents"),
                peninsula: sub_seed(seed, b"peninsulas"),
                meander: sub_seed(seed, b"meander"),
                along: sub_seed(seed, b"ranges"),
                islands: sub_seed(seed, b"islands"),
                moisture: sub_seed(seed, b"moisture"),
                hills: sub_seed(seed, b"detail"),
            },
            chord,
            mountain_height: 0.055 * (amount / 0.2).sqrt().clamp(0.0, 1.8),
        }
    }

    fn chord(&self, i: usize, j: usize) -> f32 {
        self.chord[i * self.plates.len() + j]
    }

    /// Domaine déformé : les frontières de plaques et les côtes ondulent.
    fn warp(&self, p: Vec3) -> Vec3 {
        let w = vector_noise(p * 1.3, self.seeds.warp) * 0.22
            + vector_noise(p * 3.7, self.seeds.warp_fine) * 0.06;
        (p + w).normalize()
    }

    /// Frontière la plus proche (pour les couches suivantes et le débogage).
    pub fn boundary_at(&self, dir: Vec3) -> BoundaryInfo {
        let q = self.warp(dir.normalize());
        let n = self.plates.len();
        let dots: Vec<f32> = self.plates.iter().map(|p| p.center.dot(q)).collect();
        let i = (0..n)
            .max_by(|&a, &b| dots[a].total_cmp(&dots[b]))
            .unwrap_or(0);
        let (mut best, mut distance) = (i, f32::MAX);
        for j in (0..n).filter(|&j| j != i) {
            let d = (dots[i] - dots[j]) / self.chord(i, j);
            if d < distance {
                distance = d;
                best = j;
            }
        }
        let (convergence, shear) = self.motion(i, best, q);
        let kind = if convergence.abs() < 0.5 * shear {
            BoundaryKind::Transform
        } else if convergence > 0.0 {
            BoundaryKind::Convergent
        } else {
            BoundaryKind::Divergent
        };
        BoundaryInfo {
            plates: (i, best),
            kind,
            convergence,
            distance,
        }
    }

    /// Rapprochement (> 0 : `a` avance vers `b`) et cisaillement de la paire au point `q`.
    fn motion(&self, a: usize, b: usize, q: Vec3) -> (f32, f32) {
        let t = self.plates[b].center - self.plates[a].center;
        let normal = (t - q * q.dot(t)).normalize_or_zero();
        let relative = (self.plates[a].omega - self.plates[b].omega).cross(q);
        let convergence = relative.dot(normal);
        let shear = (relative - normal * convergence).length();
        (convergence, shear)
    }

    /// Champs bruts d'une direction (avant niveau de la mer).
    fn raw(&self, p: Vec3) -> Raw {
        let q = self.warp(p);
        let n = self.plates.len();
        let mut dots = [f32::MIN; MAX_PLATES];
        for (k, plate) in self.plates.iter().enumerate() {
            dots[k] = plate.center.dot(q);
        }
        // Quatre plaques les plus proches (ordre décroissant de produit scalaire).
        let mut top = [usize::MAX; 4];
        for k in 0..n {
            let mut slot = k;
            for entry in top.iter_mut() {
                if *entry == usize::MAX || dots[slot] > dots[*entry] {
                    std::mem::swap(entry, &mut slot);
                    if slot == usize::MAX {
                        break;
                    }
                }
            }
        }
        let first = top[0];

        // Croûte : mélange doux des plaques (continues partout).
        let (mut weight_sum, mut crust) = (0.0, 0.0);
        for (k, plate) in self.plates.iter().enumerate() {
            let w = ((dots[k] - dots[first]) / CRUST_TAU).exp();
            weight_sum += w;
            crust += w * if plate.continental { 1.0 } else { -1.0 };
        }
        crust /= weight_sum;

        // Distance à la frontière : min sur les voisines (continue, nulle sur les frontières).
        let mut boundary = f32::MAX;
        for j in (0..n).filter(|&j| j != first) {
            boundary = boundary.min((dots[first] - dots[j]) / self.chord(first, j));
        }

        // Frontières typées : contributions par paire, pondérées par la validité de la paire (les deux plaques
        // sont les deux plus proches), donc continues aux jonctions triples.
        let meander = gradient_noise(q * 4.0, self.seeds.meander);
        let along = gradient_noise(q * 5.5, self.seeds.along)
            + 0.5 * gradient_noise(q * 11.0, self.seeds.along ^ 0x2545_F491);
        let islands = gradient_noise(q * 17.0, self.seeds.islands);
        let peaks = 0.3 + 0.7 * smoothstep(-0.5, 0.55, along);
        let height = self.mountain_height;
        let (mut mountain, mut sea, mut rift) = (0.0f32, 0.0f32, 0.0f32);
        for x in 0..4 {
            for y in x + 1..4 {
                let (i, j) = (top[x], top[y]);
                if i == usize::MAX || j == usize::MAX {
                    continue;
                }
                let third = top
                    .iter()
                    .filter(|&&k| k != i && k != j && k != usize::MAX)
                    .map(|&k| dots[k])
                    .fold(f32::MIN, f32::max);
                let validity = smoothstep(-PAIR_DELTA, PAIR_DELTA, dots[i].min(dots[j]) - third);
                if validity <= 0.0 {
                    continue;
                }
                let (a, b) = (i.min(j), i.max(j));
                // Coordonnée transversale signée (+ vers a), épine qui serpente.
                let s = (dots[a] - dots[b]) / self.chord(a, b) + 0.02 * meander;
                let (convergence, _) = self.motion(a, b, q);
                let converge = validity * smoothstep(0.1, 0.7, convergence);
                let diverge = validity * smoothstep(0.1, 0.7, -convergence);
                let (ca, cb) = (self.plates[a].continental, self.plates[b].continental);
                match (ca, cb) {
                    (true, true) => {
                        // Collision continentale : grande chaîne centrée, contreforts larges. Les sutures
                        // anciennes (frontières non convergentes) gardent une chaîne basse et ronde.
                        let strength = (0.3 * validity + 0.7 * converge) * (1.0 - diverge);
                        mountain += strength
                            * height
                            * peaks
                            * (bell(s / 0.14) + 0.35 * bell(s / 0.3));
                        rift += diverge * bell(s / 0.05);
                    }
                    (true, false) | (false, true) => {
                        // Subduction sous un continent : chaîne côté continent, fosse côté océan.
                        let side = if ca { 1.0 } else { -1.0 };
                        mountain += converge
                            * height
                            * peaks
                            * (bell((s - side * 0.08) / 0.11) + 0.3 * bell((s - side * 0.11) / 0.24));
                        sea -= converge * 0.02 * bell((s + side * 0.035) / 0.05);
                    }
                    (false, false) => {
                        // Subduction océanique : arc insulaire (archipel) sur la plaque chevauchante.
                        let island = smoothstep(-0.25, 0.35, 0.7 * along + 0.6 * islands);
                        mountain += converge * 0.075 * island * bell((s - 0.045) / 0.035);
                        sea -= converge * 0.02 * bell((s + 0.03) / 0.04);
                        // Dorsale médio-océanique douce.
                        sea += diverge * 0.012 * bell(s / 0.12);
                    }
                }
            }
        }
        for bump in &self.bumps {
            let d = (q - bump.center).length();
            if d < bump.radius {
                mountain += bump.height * bell(d / bump.radius);
            }
        }
        let mountain = MOUNTAIN_MAX * (mountain / MOUNTAIN_MAX).tanh();

        // Potentiel de terre : croûte + bruit continental déformé (baies, péninsules) − rifts.
        let base = LAND_SCALE
            * (CRUST_WEIGHT * crust
                + 1.0 * fbm(q * 1.15, self.seeds.continent, 4)
                + 0.3 * fbm(q * 3.4, self.seeds.peninsula, 2)
                + 0.35 * smoothstep(0.2, 0.9, crust))
            - 0.03 * rift;
        let latitude = p.y.clamp(-1.0, 1.0).asin().abs();
        let moisture = 0.55 + 0.9 * fbm(q * 2.1, self.seeds.moisture, 2)
            - 0.3 * bell((latitude - 0.45) / 0.3);
        Raw {
            base,
            mountain,
            sea,
            boundary,
            plate: first as f32,
            moisture,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Raw {
    /// Potentiel de terre sans les reliefs tectoniques.
    base: f32,
    /// Relief tectonique positif (montagnes, arcs, points chauds), fraction de R.
    mountain: f32,
    /// Relief sous-marin signé (dorsales +, fosses −), fraction de R.
    sea: f32,
    boundary: f32,
    plate: f32,
    moisture: f32,
}

impl Raw {
    fn land(&self) -> f32 {
        self.base + self.mountain
    }
}

fn nearest_plate(plates: &[Plate], dir: Vec3) -> usize {
    (0..plates.len())
        .max_by(|&a, &b| plates[a].center.dot(dir).total_cmp(&plates[b].center.dot(dir)))
        .unwrap_or(0)
}

/// Fractions d'aire des cellules de Voronoï (non déformées), sur une spirale de Fibonacci.
fn plate_areas(plates: &[Plate]) -> Vec<f32> {
    let samples = 4096;
    let mut areas = vec![0.0; plates.len()];
    let golden = std::f32::consts::PI * (3.0 - 5f32.sqrt());
    for k in 0..samples {
        let z = 1.0 - 2.0 * (k as f32 + 0.5) / samples as f32;
        let r = (1.0 - z * z).sqrt();
        let phi = golden * k as f32;
        let dir = Vec3::new(r * phi.cos(), z, r * phi.sin());
        areas[nearest_plate(plates, dir)] += 1.0 / samples as f32;
    }
    areas
}

// ---- Cube (f32, miroir de common.wgsl) ----

const FACE_AXES: [[Vec3; 3]; 6] = [
    [Vec3::X, Vec3::NEG_Z, Vec3::NEG_Y],
    [Vec3::NEG_X, Vec3::Z, Vec3::NEG_Y],
    [Vec3::Y, Vec3::X, Vec3::Z],
    [Vec3::NEG_Y, Vec3::X, Vec3::NEG_Z],
    [Vec3::Z, Vec3::X, Vec3::NEG_Y],
    [Vec3::NEG_Z, Vec3::NEG_X, Vec3::NEG_Y],
];

/// Face canonique et coordonnées `(u, v)` d'une direction, en f32 (miroir de `dir_to_face_uv` WGSL) : les
/// directions identiques bit à bit donnent le même résultat, sur CPU comme sur GPU.
pub fn dir_to_face_uv_f32(dir: Vec3) -> (u32, f32, f32) {
    let a = dir.abs();
    let face = if a.x >= a.y && a.x >= a.z {
        if dir.x >= 0.0 {
            0
        } else {
            1
        }
    } else if a.y >= a.z {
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
    let k = 4.0 / std::f32::consts::PI;
    (
        face,
        (dir.dot(s) / major).atan() * k,
        (dir.dot(t) / major).atan() * k,
    )
}

/// Direction d'un point de face, y compris légèrement au-delà de l'arête (bordure de la grille).
fn face_uv_to_dir_extended(face: usize, u: f64, v: f64) -> DVec3 {
    let axes = crate::cube::FACE_AXES[face];
    let a = (u * std::f64::consts::FRAC_PI_4).tan();
    let b = (v * std::f64::consts::FRAC_PI_4).tan();
    (axes[0] + axes[1] * a + axes[2] * b).normalize()
}

/// Coordonnée de face d'un texel de structure (bordure comprise).
fn structure_coord(index: u32) -> f64 {
    (f64::from(index) - f64::from(APRON)) * 2.0 / f64::from(STRUCTURE_CELLS) - 1.0
}

fn structure_index(face: usize, i: u32, j: u32) -> usize {
    (face * STRUCTURE_SIDE as usize + j as usize) * STRUCTURE_SIDE as usize + i as usize
}

/// Poids de la B-spline cubique uniforme (miroir de `bspline_weights` WGSL).
fn bspline_weights(f: f32) -> [f32; 4] {
    let g = 1.0 - f;
    let f2 = f * f;
    let f3 = f2 * f;
    [
        g * g * g / 6.0,
        (3.0 * f3 - 6.0 * f2 + 4.0) / 6.0,
        (-3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0) / 6.0,
        f3 / 6.0,
    ]
}

/// Remplit `out[k] = f(k)` en parallèle par plages contiguës (résultat indépendant du découpage).
fn parallel_fill<T: Send, F: Fn(usize) -> T + Sync>(out: &mut [T], f: F) {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let chunk = out.len().div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (index, slice) in out.chunks_mut(chunk).enumerate() {
            let f = &f;
            scope.spawn(move || {
                for (k, value) in slice.iter_mut().enumerate() {
                    *value = f(index * chunk + k);
                }
            });
        }
    });
}

/// Statistiques de génération.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GenerationStats {
    pub cpu_ms: f64,
    pub land_fraction: f32,
    pub coast_segments: usize,
    pub max_relief: f32,
    pub max_depth: f32,
    /// Durées CPU (ms) : squelette + champs bruts, niveau de la mer, distance à la côte, finalisation.
    pub phases_ms: [f64; 4],
}

/// Relief généré (CPU) : squelette + grille de structure. Partagé entre le GPU (upload) et `height_at`.
#[derive(Clone, PartialEq)]
pub struct Terrain {
    pub params: TerrainParams,
    pub skeleton: Skeleton,
    /// Seuil du potentiel de terre au niveau de la mer (percentile `water_fraction`).
    pub sea_threshold: f32,
    /// `[face][j][i][canal]`, `STRUCTURE_SIDE`² texels par face.
    grid: Vec<f32>,
    pub hill_seed: u32,
    pub stats: GenerationStats,
}

impl std::fmt::Debug for Terrain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Terrain")
            .field("params", &self.params)
            .field("plates", &self.skeleton.plates.len())
            .field("sea_threshold", &self.sea_threshold)
            .field("stats", &self.stats)
            .finish()
    }
}

impl Terrain {
    pub fn generate(params: TerrainParams) -> Self {
        let start = Instant::now();
        let skeleton = Skeleton::generate(&params);
        let side = STRUCTURE_SIDE as usize;
        let texels = 6 * side * side;
        let mut dirs = vec![Vec3::ZERO; texels];
        parallel_fill(&mut dirs, |k| {
            let face = k / (side * side);
            let j = ((k / side) % side) as u32;
            let i = (k % side) as u32;
            face_uv_to_dir_extended(face, structure_coord(i), structure_coord(j)).as_vec3()
        });
        let mut raw = vec![Raw::default(); texels];
        parallel_fill(&mut raw, |k| skeleton.raw(dirs[k]));
        let mut phases_ms = [0.0; 4];
        let mut mark = Instant::now();
        phases_ms[0] = start.elapsed().as_secs_f64() * 1e3;
        let mut lap = |slot: usize| {
            phases_ms[slot] = mark.elapsed().as_secs_f64() * 1e3;
            mark = Instant::now();
        };

        // Niveau de la mer : percentile pondéré par l'angle solide (texels intérieurs).
        let mut weighted: Vec<(f32, f32)> = Vec::with_capacity(6 * (side - 2 * APRON as usize).pow(2));
        for face in 0..6 {
            for j in APRON..STRUCTURE_SIDE - APRON {
                for i in APRON..STRUCTURE_SIDE - APRON {
                    let a = (structure_coord(i) * std::f64::consts::FRAC_PI_4).tan();
                    let b = (structure_coord(j) * std::f64::consts::FRAC_PI_4).tan();
                    let w = (1.0 + a * a) * (1.0 + b * b) / (1.0 + a * a + b * b).powf(1.5);
                    weighted.push((raw[structure_index(face, i, j)].land(), w as f32));
                }
            }
        }
        weighted.sort_unstable_by(|x, y| x.0.total_cmp(&y.0));
        let total: f64 = weighted.iter().map(|w| f64::from(w.1)).sum();
        let target = total * f64::from(params.water_fraction.clamp(0.0, 1.0));
        let mut acc = 0.0;
        let mut sea_threshold = weighted.last().map_or(0.0, |w| w.0);
        for &(value, w) in &weighted {
            acc += f64::from(w);
            if acc >= target {
                sea_threshold = value;
                break;
            }
        }
        let land_fraction = (1.0 - acc / total) as f32;
        lap(1);

        // Distance signée à la côte : segments du trait de côte (marching squares), puis distance exacte.
        let field: Vec<f32> = raw.iter().map(|r| r.land() - sea_threshold).collect();
        let segments = coast_segments(&field, &dirs);
        let distance = coast_distance(&segments, &dirs);
        lap(2);

        let mut grid = vec![0.0f32; texels * CHANNELS];
        {
            let chunks: Vec<&mut [f32]> = grid.chunks_mut(CHANNELS).collect();
            let mut chunks = chunks;
            parallel_fill_slices(&mut chunks, |k, out| {
                let r = raw[k];
                let coast = distance[k].min(COAST_DISTANCE_MAX).copysign(field[k]);
                // Relief au-dessus de la mer : montagnes au-delà de ce qu'il fallait pour émerger + plaines.
                let emerge = (sea_threshold - r.base).max(0.0);
                let mountain = (r.mountain - emerge).max(0.0);
                let plains = PLAIN_HEIGHT * smoothstep(0.0, 0.6 * LAND_SCALE, r.base - sea_threshold);
                let depth = (0.012 + 0.03 * smoothstep(0.0, 0.6 * LAND_SCALE, sea_threshold - r.base)
                    - r.sea)
                    .clamp(0.004, 0.05);
                let moisture = (r.moisture + 0.25 * (1.0 - smoothstep(0.0, 0.05, coast)))
                    .clamp(0.0, 1.0);
                out[channel::COAST] = coast;
                out[channel::RELIEF] = mountain + plains;
                out[channel::DEPTH] = depth;
                out[channel::UPLIFT] = smoothstep(0.004, 0.04, mountain);
                out[channel::MOISTURE] = moisture;
                out[channel::BOUNDARY] = r.boundary;
                out[channel::PLATE] = r.plate;
                out[channel::RIVER] = COAST_DISTANCE_MAX;
            });
        }
        lap(3);
        let max_relief = grid
            .chunks(CHANNELS)
            .map(|t| t[channel::RELIEF])
            .fold(0.0, f32::max);
        let max_depth = grid
            .chunks(CHANNELS)
            .map(|t| t[channel::DEPTH])
            .fold(0.0, f32::max);
        Self {
            params,
            hill_seed: skeleton.seeds.hills,
            skeleton,
            sea_threshold,
            grid,
            stats: GenerationStats {
                cpu_ms: start.elapsed().as_secs_f64() * 1e3,
                land_fraction,
                coast_segments: segments.len(),
                max_relief,
                max_depth,
                phases_ms,
            },
        }
    }

    /// Grille de structure brute (`[face][j][i][canal]`, `STRUCTURE_SIDE`² texels par face), pour l'upload GPU.
    pub fn structure(&self) -> &[f32] {
        &self.grid
    }

    /// Échantillonne (B-spline cubique) les canaux `0..N` de la grille de structure en `(face, u, v)`.
    /// Miroir exact de `structure_sample` WGSL.
    pub fn sample<const N: usize>(&self, face: u32, u: f32, v: f32) -> [f32; N] {
        let half = STRUCTURE_CELLS as f32 * 0.5;
        let x = (u + 1.0) * half + APRON as f32;
        let y = (v + 1.0) * half + APRON as f32;
        let (xi, yi) = (x.floor(), y.floor());
        let wx = bspline_weights(x - xi);
        let wy = bspline_weights(y - yi);
        let last = STRUCTURE_SIDE as i32 - 1;
        let mut acc = [0.0f32; N];
        for (dj, wyj) in wy.iter().enumerate() {
            let j = (yi as i32 - 1 + dj as i32).clamp(0, last) as u32;
            let mut row = [0.0f32; N];
            for (di, wxi) in wx.iter().enumerate() {
                let i = (xi as i32 - 1 + di as i32).clamp(0, last) as u32;
                let base = structure_index(face as usize, i, j) * CHANNELS;
                for (c, value) in row.iter_mut().enumerate() {
                    *value += wxi * self.grid[base + c];
                }
            }
            for c in 0..N {
                acc[c] += wyj * row[c];
            }
        }
        acc
    }

    /// Altitude en fraction de R (fond marin compris), miroir CPU f32 de `terrain_height` WGSL.
    pub fn height_frac(&self, dir: Vec3) -> f32 {
        let (face, u, v) = dir_to_face_uv_f32(dir);
        let [coast, relief, depth] = self.sample::<3>(face, u, v);
        shape_height(coast, relief, depth, hill_noise(dir, self.hill_seed))
    }

    /// Champs exposés en un point.
    pub fn fields_at(&self, dir: DVec3) -> SurfaceFields {
        let d = dir.normalize().as_vec3();
        let (face, u, v) = dir_to_face_uv_f32(d);
        let s = self.sample::<CHANNELS>(face, u, v);
        let boundary = self.skeleton.boundary_at(d);
        SurfaceFields {
            height_frac: self.height_frac(d),
            coast_distance: s[channel::COAST],
            boundary_distance: s[channel::BOUNDARY],
            uplift: s[channel::UPLIFT],
            moisture: s[channel::MOISTURE],
            plate: boundary.plates.0,
            boundary,
        }
    }

    /// Altitude minimale possible (fraction de R) : fond le plus profond.
    pub fn min_height_frac(&self) -> f32 {
        -self.stats.max_depth.max(SHELF_DEPTH)
    }

    /// Altitude maximale possible (fraction de R).
    pub fn max_height_frac(&self) -> f32 {
        BEACH_HEIGHT + STEP_HEIGHT + self.stats.max_relief + HILL_HEIGHT
    }
}

/// Champs exposés aux couches suivantes (éclairage, eau, nuages, biomes, civilisations).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceFields {
    pub height_frac: f32,
    /// Distance signée à la côte (fraction de R, + terre), bornée à ± `COAST_DISTANCE_MAX`.
    pub coast_distance: f32,
    pub boundary_distance: f32,
    pub uplift: f32,
    pub moisture: f32,
    pub plate: usize,
    pub boundary: BoundaryInfo,
}

/// Collines basse fréquence (fraction de R), miroir de `hill_noise` WGSL.
pub fn hill_noise(dir: Vec3, seed: u32) -> f32 {
    let n = gradient_noise(dir * HILL_FREQUENCY, seed)
        + 0.35 * gradient_noise(dir * (HILL_FREQUENCY * 2.0), seed ^ 0x5BD1_E995);
    HILL_HEIGHT * smooth01(0.35 + 1.3 * n)
}

/// Profil final (fraction de R) : plage en palier, effacement du relief au rivage, plateau continental.
/// Miroir de `shape_height` WGSL.
pub fn shape_height(coast: f32, relief: f32, depth: f32, hills: f32) -> f32 {
    if coast >= 0.0 {
        let beach = BEACH_HEIGHT * smooth01(coast / BEACH_WIDTH);
        let step = STEP_HEIGHT * smooth01((coast - BEACH_WIDTH) / STEP_WIDTH);
        let fade = smooth01((coast - BEACH_WIDTH) / RELIEF_FADE);
        beach + step + fade * (relief + hills)
    } else {
        let c = -coast;
        let shelf = SHELF_DEPTH * smooth01(c / SHELF_RAMP);
        let drop = smooth01((c - SHELF_WIDTH) / DROP_WIDTH);
        -(shelf + drop * (depth - SHELF_DEPTH).max(0.0))
    }
}

fn parallel_fill_slices<F: Fn(usize, &mut [f32]) + Sync>(items: &mut [&mut [f32]], f: F) {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let chunk = items.len().div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (index, slice) in items.chunks_mut(chunk).enumerate() {
            let f = &f;
            scope.spawn(move || {
                for (k, item) in slice.iter_mut().enumerate() {
                    f(index * chunk + k, item);
                }
            });
        }
    });
}

/// Segment du trait de côte (extrémités unitaires).
type Segment = (Vec3, Vec3);

/// Trait de côte par marching squares sur chaque face (bordure comprise) du champ `land − seuil`.
fn coast_segments(field: &[f32], dirs: &[Vec3]) -> Vec<Segment> {
    let side = STRUCTURE_SIDE;
    let mut segments = Vec::new();
    for face in 0..6 {
        for j in 0..side - 1 {
            for i in 0..side - 1 {
                let corners = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)];
                let idx = corners.map(|(a, b)| structure_index(face, a, b));
                let mut points = [Vec3::ZERO; 4];
                let mut count = 0;
                for e in 0..4 {
                    let (k0, k1) = (idx[e], idx[(e + 1) % 4]);
                    let (f0, f1) = (field[k0], field[k1]);
                    if (f0 > 0.0) != (f1 > 0.0) {
                        let t = f0 / (f0 - f1);
                        points[count] = dirs[k0].lerp(dirs[k1], t).normalize();
                        count += 1;
                    }
                }
                match count {
                    2 => segments.push((points[0], points[1])),
                    4 => {
                        // Point selle : appariement selon la valeur au centre.
                        let center: f32 = idx.iter().map(|&k| field[k]).sum::<f32>() * 0.25;
                        if (center > 0.0) == (field[idx[0]] > 0.0) {
                            segments.push((points[0], points[3]));
                            segments.push((points[1], points[2]));
                        } else {
                            segments.push((points[0], points[1]));
                            segments.push((points[2], points[3]));
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    segments
}

fn segment_distance(p: Vec3, (a, b): Segment) -> f32 {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_squared().max(1e-20)).clamp(0.0, 1.0);
    (p - (a + ab * t)).length()
}

/// Distance (corde) de chaque texel au trait de côte, bornée à `COAST_DISTANCE_MAX`. Chaque segment est
/// « tamponné » dans une fenêtre de texels de chaque face qu'il approche (min indépendant de l'ordre).
fn coast_distance(segments: &[Segment], dirs: &[Vec3]) -> Vec<f32> {
    let side = STRUCTURE_SIDE as usize;
    // Angle minimal d'un texel (projection quasi équivalente : ≥ 0,7 × l'angle au centre de face).
    let texel_angle = 0.55 * std::f32::consts::FRAC_PI_2 / STRUCTURE_CELLS as f32;
    let window = (COAST_DISTANCE_MAX / texel_angle).ceil() as i32 + 2;
    let mut faces: Vec<Vec<f32>> = (0..6).map(|_| vec![COAST_DISTANCE_MAX; side * side]).collect();
    std::thread::scope(|scope| {
        for (face, out) in faces.iter_mut().enumerate() {
            scope.spawn(move || {
                let [n, s, t] = FACE_AXES[face];
                let k = 4.0 / std::f32::consts::PI;
                let half = STRUCTURE_CELLS as f32 * 0.5;
                for &segment in segments {
                    let mid = (segment.0 + segment.1).normalize();
                    let major = mid.dot(n);
                    if major < 0.35 {
                        continue;
                    }
                    let u = (mid.dot(s) / major).atan() * k;
                    let v = (mid.dot(t) / major).atan() * k;
                    let ci = ((u + 1.0) * half + APRON as f32).round() as i32;
                    let cj = ((v + 1.0) * half + APRON as f32).round() as i32;
                    let (i0, i1) = ((ci - window).max(0), (ci + window).min(side as i32 - 1));
                    let (j0, j1) = ((cj - window).max(0), (cj + window).min(side as i32 - 1));
                    for j in j0..=j1 {
                        for i in i0..=i1 {
                            let index = j as usize * side + i as usize;
                            let p = dirs[face * side * side + index];
                            let d = segment_distance(p, segment);
                            if d < out[index] {
                                out[index] = d;
                            }
                        }
                    }
                }
            });
        }
    });
    faces.concat()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn terrain(seed: u64) -> Terrain {
        Terrain::generate(TerrainParams {
            seed,
            ..TerrainParams::default()
        })
    }

    #[test]
    fn generation_is_deterministic() {
        let a = terrain(3);
        let b = terrain(3);
        assert!(a.grid == b.grid && a.sea_threshold == b.sea_threshold);
        assert_ne!(terrain(4).grid, a.grid);
    }

    #[test]
    fn water_fraction_is_respected() {
        let t = terrain(1);
        assert!((t.stats.land_fraction - 0.3).abs() < 0.01, "{:?}", t.stats);
        // Mesure indépendante sur la forme finale.
        let mut state = 9u64;
        let mut land = 0;
        let n = 20_000;
        for _ in 0..n {
            let mut next = || tess_core::pcg32(&mut state) as f32 / u32::MAX as f32 * 2.0 - 1.0;
            let d = Vec3::new(next(), next(), next());
            if d.length_squared() < 1e-3 {
                continue;
            }
            if t.height_frac(d.normalize()) > 0.0 {
                land += 1;
            }
        }
        let measured = land as f32 / n as f32;
        assert!((measured - 0.3).abs() < 0.04, "terres {measured}");
    }

    #[test]
    fn heights_stay_in_toy_proportions() {
        for seed in [1, 2, 3] {
            let t = terrain(seed);
            println!("seed {seed}: {:?}", t.stats);
            assert!(t.stats.max_relief <= 0.085);
            assert!(t.max_height_frac() < 0.1 && t.min_height_frac() > -0.06);
        }
    }

    #[test]
    fn coast_profile_is_continuous() {
        for relief in [0.0, 0.03] {
            let up = shape_height(1e-6, relief, 0.02, 0.003);
            let down = shape_height(-1e-6, relief, 0.02, 0.003);
            assert!((up - down).abs() < 1e-6);
        }
    }
}
