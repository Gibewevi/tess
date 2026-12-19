//! Planète : cube-sphère à aire quasi égale, quadtree CDLOD sur GPU, relief provisoire (T1.1).
//!
//! - [`cube`] : projection cube → sphère (« tangent adjusted »), faces dans l'ordre des cubemaps wgpu.
//! - [`noise`] : relief provisoire (fBm de bruit de gradient), miroir CPU du WGSL.
//! - [`lod`] : sélection CDLOD + culling frustum/horizon, miroir CPU du compute GPU (tests, mesures).
//! - [`PlanetFeature`] : `RenderFeature` des passes `planet.lod_select`, `planet.gbuffer`, `planet.debug_view`.
pub mod bounds;
pub mod cube;
mod feature;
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
pub const GENERATOR_VERSION: u32 = 1;

/// Réglages de la planète édités par le viewer (sous-panneau `panels/planet.rs`).
#[derive(Clone, Debug, PartialEq)]
pub struct PlanetSettings {
    pub seed: u64,
    pub radius_km: f64,
    /// Exagération artistique du relief (`ArtParams::relief_exaggeration`) ; amplitude = 0,03 R × exagération.
    pub relief_exaggeration: f32,
    pub max_level: u32,
    pub lod_factor: f32,
    /// Fige la sélection LOD (et la caméra de morphing) pour l'inspecter en se déplaçant.
    pub freeze_lod: bool,
    /// Aperçu Lambert provisoire en vue Final tant que `lighting.deferred` (T1.3) n'existe pas.
    pub preview_shading: bool,
}

impl Default for PlanetSettings {
    fn default() -> Self {
        Self {
            seed: 1,
            radius_km: DEFAULT_RADIUS_KM,
            relief_exaggeration: 1.0,
            max_level: lod::LodParams::default().max_level,
            lod_factor: lod::LodParams::default().lod_factor as f32,
            freeze_lod: false,
            preview_shading: true,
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
            ..Self::default()
        }
    }

    /// Paramètres LOD/relief équivalents (CPU).
    pub fn lod_params(&self) -> lod::LodParams {
        let radius_m = self.radius_km * 1_000.0;
        lod::LodParams {
            radius_m,
            relief: noise::ReliefParams::for_planet(
                self.seed,
                radius_m,
                f64::from(self.relief_exaggeration),
            ),
            lod_factor: f64::from(self.lod_factor),
            max_level: self.max_level.min(cube::MAX_LEVEL_LIMIT),
            ..lod::LodParams::default()
        }
    }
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
}

/// État partagé entre le panneau egui et la feature.
#[derive(Clone, Debug, Default)]
pub struct PlanetControls {
    pub settings: PlanetSettings,
    pub stats: PlanetStats,
}

pub type SharedPlanetControls = Arc<Mutex<PlanetControls>>;

/// Fournisseur de surface P1 : relief entièrement procédural, pas de streaming de tuiles.
#[derive(Clone, Debug)]
pub struct ProceduralSurface {
    pub params: lod::LodParams,
}

impl PlanetSurfaceProvider for ProceduralSurface {
    fn request_tile(&mut self, key: TileKey) -> TileHandle {
        // Les tuiles sont générées à la volée sur GPU : le handle encode simplement la clé.
        TileHandle(u32::from(key.face) | u32::from(key.level) << 3)
    }

    fn height_at(&self, dir: DVec3) -> f64 {
        lod::height_at(dir, &self.params.relief)
    }
}
