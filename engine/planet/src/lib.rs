//! Planète miniature : cube-sphère à aire quasi égale, quadtree CDLOD sur GPU, relief en couches (T1.2).
//!
//! - [`cube`] : projection cube → sphère (« tangent adjusted »), faces dans l'ordre des cubemaps wgpu.
//! - [`terrain`] : générateur ADR-005 §1 bis (plaques, chaînes, côtes, détail), miroir CPU de la génération GPU.
//! - [`noise`] : bruit de gradient 3D, miroir CPU du WGSL.
//! - [`lod`] / [`bounds`] : sélection CDLOD + culling frustum/horizon, bornes d'altitude par tuile (miroir CPU).
//! - [`PlanetFeature`] : `RenderFeature` des passes `planet.generate`, `planet.lod_select`, `planet.gbuffer`,
//!   `planet.debug_view`.
pub mod bounds;
pub mod cube;
mod feature;
pub mod gpu_terrain;
pub mod lod;
pub mod noise;
pub mod terrain;

pub use feature::PlanetFeature;

use glam::DVec3;
use std::sync::{Arc, Mutex};
use tess_world::{PlanetSurfaceProvider, TileHandle, TileKey};

/// Rayon par défaut (ADR-005, planètes-jouets). Toutes les distances (LOD, morphing, relief) sont relatives à R ;
/// le viewer lit le rayon du `PlanetDescriptor` via [`PlanetSettings::from_descriptor`].
pub const DEFAULT_RADIUS_KM: f64 = 100.0;

/// Version du générateur : incrémentée à chaque changement qui modifie le relief produit.
pub const GENERATOR_VERSION: u32 = 2;

/// Réglages de la planète édités par le viewer (sous-panneau `panels/planet.rs`).
#[derive(Clone, Debug, PartialEq)]
pub struct PlanetSettings {
    pub seed: u64,
    pub radius_km: f64,
    /// Exagération artistique du relief (`ArtParams::relief_exaggeration`) : altitude = fraction de R × R ×
    /// exagération.
    pub relief_exaggeration: f32,
    /// Fraction de la surface sous la mer (`PlanetDescriptor::water_fraction`).
    pub water_fraction: f32,
    /// Quantité de montagnes 0..1 (`PlanetDescriptor::mountain_amount`).
    pub mountain_amount: f32,
    /// Palette linéaire (`ArtParams::palette`) : eau profonde, côtière, sable, plaine, hautes terres, roche, neige.
    pub palette: [[f32; 3]; 7],
    /// Mer rendue plate au niveau 0 (en attendant l'océan A5) ; sinon les fonds marins sont dessinés.
    pub flat_ocean: bool,
    pub max_level: u32,
    pub lod_factor: f32,
    /// Fige la sélection LOD (et la caméra de morphing) pour l'inspecter en se déplaçant.
    pub freeze_lod: bool,
}

impl Default for PlanetSettings {
    fn default() -> Self {
        Self {
            seed: 1,
            radius_km: DEFAULT_RADIUS_KM,
            relief_exaggeration: 1.0,
            water_fraction: 0.7,
            mountain_amount: 0.2,
            palette: palette_of(&tess_world::ArtParams::default().palette),
            flat_ocean: true,
            max_level: lod::LodParams::default().max_level,
            lod_factor: lod::LodParams::default().lod_factor as f32,
            freeze_lod: false,
        }
    }
}

impl PlanetSettings {
    /// Réglages issus du descripteur (rayon, graine, exagération du relief).
    pub fn from_descriptor(descriptor: &tess_world::PlanetDescriptor) -> Self {
        Self {
            seed: descriptor.seed,
            radius_km: descriptor.radius_km,
            relief_exaggeration: descriptor.art.relief_exaggeration,
            water_fraction: descriptor.water_fraction,
            mountain_amount: descriptor.mountain_amount,
            palette: palette_of(&descriptor.art.palette),
            ..Self::default()
        }
    }

    /// Paramètres du générateur (ce qui impose de régénérer la grille de structure CPU).
    pub fn terrain_params(&self) -> terrain::TerrainParams {
        terrain::TerrainParams {
            seed: self.seed,
            water_fraction: self.water_fraction,
            mountain_amount: self.mountain_amount,
        }
    }

    /// Mètres par fraction de R (R × exagération).
    pub fn height_scale_m(&self) -> f64 {
        self.radius_km * 1_000.0 * f64::from(self.relief_exaggeration)
    }

    /// Paramètres LOD équivalents (CPU).
    pub fn lod_params(&self) -> lod::LodParams {
        let radius_m = self.radius_km * 1_000.0;
        lod::LodParams {
            radius_m,
            lod_factor: f64::from(self.lod_factor),
            max_level: self.max_level.min(cube::MAX_LEVEL_LIMIT),
            ..lod::LodParams::default()
        }
    }
}

fn palette_of(p: &tess_world::Palette) -> [[f32; 3]; 7] {
    [
        p.deep_water,
        p.shallow_water,
        p.beach,
        p.lowland,
        p.highland,
        p.rock,
        p.snow,
    ]
}

/// Statistiques de sélection relues du GPU (avec quelques images de retard).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlanetStats {
    pub tested: u32,
    pub culled_frustum: u32,
    pub culled_horizon: u32,
    pub drawn: u32,
    /// Dont tuiles entièrement morphées (dessinées avec la grille paire 33×33).
    pub drawn_morphed: u32,
    pub overflow: u32,
    pub drawn_per_level: Vec<u32>,
    /// Fraction de l'aire de la sphère dessinée.
    pub area_fraction: f64,
    /// Altitude de la caméra au-dessus du relief (m), calculée sur CPU.
    pub camera_altitude_m: f64,
    /// Dernière génération : grille de structure CPU (ms) et statistiques du relief.
    pub generation: Option<terrain::GenerationStats>,
}

/// État partagé entre le panneau egui et la feature.
#[derive(Clone, Debug, Default)]
pub struct PlanetControls {
    pub settings: PlanetSettings,
    pub stats: PlanetStats,
    /// Relief CPU courant (conservé entre reconstructions du graphe).
    pub terrain: Option<Arc<terrain::Terrain>>,
}

impl PlanetControls {
    /// Relief CPU des réglages courants (régénéré si graine, mer ou montagnes changent).
    pub fn current_terrain(&mut self) -> Arc<terrain::Terrain> {
        let params = self.settings.terrain_params();
        match &self.terrain {
            Some(t) if t.params == params => t.clone(),
            _ => {
                let t = Arc::new(terrain::Terrain::generate(params));
                self.stats.generation = Some(t.stats);
                self.terrain = Some(t.clone());
                t
            }
        }
    }
}

pub type SharedPlanetControls = Arc<Mutex<PlanetControls>>;

/// Fournisseur de surface P1 : relief généré (CPU, miroir de la cubemap GPU), pas de streaming de tuiles.
#[derive(Clone, Debug)]
pub struct ProceduralSurface {
    pub terrain: Arc<terrain::Terrain>,
    /// Mètres par fraction de R (R × exagération).
    pub height_scale_m: f64,
}

impl PlanetSurfaceProvider for ProceduralSurface {
    fn request_tile(&mut self, key: TileKey) -> TileHandle {
        // Les tuiles sont générées à la volée sur GPU : le handle encode simplement la clé.
        TileHandle(u32::from(key.face) | u32::from(key.level) << 3)
    }

    fn height_at(&self, dir: DVec3) -> f64 {
        // Altitude brute (fond marin compris) ; écart au GPU ≤ 5·10⁻⁶ R (test gpu_terrain).
        f64::from(self.terrain.height_frac(dir.normalize().as_vec3())) * self.height_scale_m
    }
}
