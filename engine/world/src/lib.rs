//! Types partagés de coordonnées et de descripteurs planétaires.
use glam::{DQuat, DVec3, Mat4, Vec3};
use serde::{Deserialize, Serialize};

/// Identifiant stable d'une galaxie.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct GalaxyId(pub u64);
/// Identifiant stable d'un système stellaire.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SystemId(pub u64);
/// Identifiant stable d'un corps céleste.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct BodyId(pub u64);
/// Identifiant stable d'une planète.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct PlanetId(pub u64);

/// Produit un identifiant déterministe à partir d'une graine et d'un domaine.
pub fn derive_id(seed: u64, domain: u64) -> u64 {
    let mut x = seed ^ domain.wrapping_mul(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

/// État de caméra dans le repère inertiel planétaire.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct CameraState {
    pub position: DVec3,
    pub orientation: DQuat,
    pub fov_y_rad: f32,
    pub near_m: f32,
}
impl CameraState {
    /// Matrice de vue sans translation.
    pub fn view_rotation(&self) -> Mat4 {
        Mat4::from_quat(self.orientation.inverse().as_quat())
    }
    /// Projection perspective reverse-Z à plan lointain infini.
    pub fn proj_reverse_z(&self, aspect: f32) -> Mat4 {
        let f = 1.0 / (self.fov_y_rad * 0.5).tan();
        Mat4::from_cols(
            Vec3::new(f / aspect, 0., 0.).extend(0.),
            Vec3::new(0., f, 0.).extend(0.),
            Vec3::new(0., 0., 0.).extend(-1.),
            Vec3::new(0., 0., self.near_m).extend(0.),
        )
    }
    /// Convertit une position monde en coordonnées relatives caméra.
    pub fn to_camera_relative(&self, p: DVec3) -> Vec3 {
        (p - self.position).as_vec3()
    }
}
/// Source lumineuse stellaire.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StarLight {
    pub direction: DVec3,
    pub illuminance_lux: f32,
    pub temperature_k: f32,
}
/// Famille climatique et géologique d'une planète.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlanetFamily {
    Archipel,
    Oceanique,
    Temperee,
    Aride,
    Froide,
}
/// Paramètres climatiques v0, réservés aux extensions.
#[derive(Default, Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ClimateParams {}
/// Paramètres atmosphériques du descripteur v1.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct AtmosphereParams {
    pub density: f32,
    /// Hauteur d'échelle Rayleigh, en fraction du rayon planétaire.
    pub scale_height_r: f32,
    pub rayleigh_tint: [f32; 3],
    pub haze: f32,
    pub ozone: f32,
    /// Épaisseur de l'atmosphère, en fraction du rayon planétaire.
    pub thickness_r: f32,
}
impl Default for AtmosphereParams {
    fn default() -> Self {
        Self {
            density: 1.0,
            scale_height_r: 0.015,
            rayleigh_tint: [1.0, 1.0, 1.0],
            haze: 0.2,
            ozone: 1.0,
            thickness_r: 0.12,
        }
    }
}
impl AtmosphereParams {
    /// Ramène les paramètres numériques aux plages de sécurité du cahier §6.10.
    pub fn clamp_to_ranges(&mut self) {
        self.density = self.density.clamp(0.0, 10.0);
        self.scale_height_r = self.scale_height_r.clamp(0.005, 0.05);
        self.thickness_r = self.thickness_r.clamp(0.05, 0.25);
        self.haze = self.haze.clamp(0.0, 1.0);
        self.ozone = self.ozone.clamp(0.0, 2.0);
    }
}
/// Paramètres de nuages v0, réservés aux extensions.
#[derive(Default, Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct CloudParams {}
/// Paramètres météorologiques v0, réservés aux extensions.
#[derive(Default, Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct WeatherParams {}
/// Paramètres océaniques v0, réservés aux extensions.
#[derive(Default, Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct OceanParams {}
/// Paramètres de civilisation v0, réservés aux extensions.
#[derive(Default, Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct CivParams {}
/// Palette d'illustration en couleurs linéaires.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Palette {
    pub deep_water: [f32; 3],
    pub shallow_water: [f32; 3],
    pub beach: [f32; 3],
    pub lowland: [f32; 3],
    pub highland: [f32; 3],
    pub rock: [f32; 3],
    pub snow: [f32; 3],
}
impl Default for Palette {
    fn default() -> Self {
        Self {
            deep_water: [0.060, 0.361, 0.701],
            shallow_water: [0.212, 0.799, 0.745],
            beach: [0.896, 0.716, 0.423],
            lowland: [0.381, 0.716, 0.084],
            highland: [0.212, 0.539, 0.068],
            rock: [0.716, 0.468, 0.604],
            snow: [0.965, 0.922, 0.939],
        }
    }
}
/// Paramètres artistiques du descripteur v1.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ArtParams {
    pub palette: Palette,
    pub relief_exaggeration: f32,
    pub roundness: f32,
    pub coast_rim: f32,
    pub coast_smoothing_km: f32,
    pub rim_strength: f32,
}
impl Default for ArtParams {
    fn default() -> Self {
        Self {
            palette: Palette::default(),
            relief_exaggeration: 1.0,
            roundness: 0.6,
            coast_rim: 0.5,
            coast_smoothing_km: 30.0,
            rim_strength: 1.0,
        }
    }
}
/// Position galactique composée d'un secteur entier et d'un décalage local en mètres.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GalacticPosition {
    pub sector: [i64; 3],
    pub offset_m: DVec3,
}
impl GalacticPosition {
    /// Renvoie la position en mètres relative au secteur de référence.
    pub fn relative_to_sector(&self, reference: [i64; 3], sector_size_m: f64) -> DVec3 {
        DVec3::new(
            (self.sector[0] - reference[0]) as f64,
            (self.sector[1] - reference[1]) as f64,
            (self.sector[2] - reference[2]) as f64,
        ) * sector_size_m
            + self.offset_m
    }
}
/// Descripteur sérialisable d'une planète, version 0.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct PlanetDescriptor {
    #[serde(default = "descriptor_version")]
    pub version: u32,
    pub id: PlanetId,
    pub seed: u64,
    pub family: PlanetFamily,
    pub radius_km: f64,
    pub axial_tilt_deg: f32,
    pub day_length_s: f32,
    pub sea_level: f32,
    pub water_fraction: f32,
    pub mountain_amount: f32,
    pub climate: ClimateParams,
    #[serde(default)]
    pub atmosphere: AtmosphereParams,
    pub clouds: CloudParams,
    pub weather: WeatherParams,
    pub ocean: OceanParams,
    pub civilization: Option<CivParams>,
    #[serde(default)]
    pub art: ArtParams,
    pub star: StarLight,
}
impl Default for PlanetDescriptor {
    fn default() -> Self {
        Self {
            version: descriptor_version(),
            id: PlanetId(0),
            seed: 0,
            family: PlanetFamily::Temperee,
            radius_km: 100.0,
            axial_tilt_deg: 23.4,
            day_length_s: 86_400.0,
            sea_level: 0.0,
            water_fraction: 0.7,
            mountain_amount: 0.2,
            climate: ClimateParams::default(),
            atmosphere: AtmosphereParams::default(),
            clouds: CloudParams::default(),
            weather: WeatherParams::default(),
            ocean: OceanParams::default(),
            civilization: None,
            art: ArtParams::default(),
            star: StarLight {
                direction: DVec3::Y,
                illuminance_lux: 1.0,
                temperature_k: 5778.0,
            },
        }
    }
}
fn descriptor_version() -> u32 {
    1
}
/// Clé d'une tuile de surface planétaire.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TileKey {
    pub face: u8,
    pub level: u8,
    pub x: u32,
    pub y: u32,
}
/// Handle opaque d'une tuile demandée au fournisseur de surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TileHandle(pub u32);
/// Accès aux tuiles et hauteurs d'une surface planétaire.
pub trait PlanetSurfaceProvider {
    /// Demande le chargement d'une tuile.
    fn request_tile(&mut self, key: TileKey) -> TileHandle;
    /// Échantillonne la hauteur dans la direction donnée.
    fn height_at(&self, dir: DVec3) -> f64;
}

/// Rotation inertielle vers le repère fixe : inclinaison autour de X puis rotation autour de Y.
pub fn planet_fixed_rotation(axial_tilt_deg: f32, time_s: f64, day_length_s: f32) -> DQuat {
    if day_length_s <= 0. {
        return DQuat::IDENTITY;
    }
    let tilt = DQuat::from_rotation_x((axial_tilt_deg as f64).to_radians());
    let angle =
        (std::f64::consts::TAU * time_s / (day_length_s as f64)).rem_euclid(std::f64::consts::TAU);
    let spin = DQuat::from_rotation_y(angle);
    tilt * spin * tilt.inverse()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn camera_precision_at_au() {
        let au = 149_597_870_700.;
        let c = CameraState {
            position: DVec3::splat(au),
            orientation: DQuat::IDENTITY,
            fov_y_rad: 1.,
            near_m: 0.1,
        };
        let p = c.position + DVec3::splat(10_000. / 3.0_f64.sqrt());
        let r = c.to_camera_relative(p);
        assert!((r.as_dvec3() - p + c.position).length() < 0.001);
    }
    #[test]
    fn galactic_position_is_relative_to_reference_sector() {
        let position = GalacticPosition {
            sector: [12, -4, 8],
            offset_m: DVec3::new(2.0, 3.0, 4.0),
        };
        assert_eq!(
            position.relative_to_sector([10, -5, 8], 1_000.0),
            DVec3::new(2_002.0, 1_003.0, 4.0)
        );
    }
    #[test]
    fn ron_round_trip() {
        let d = PlanetDescriptor {
            version: 0,
            id: PlanetId(1),
            seed: 9,
            family: PlanetFamily::Temperee,
            radius_km: 6371.,
            axial_tilt_deg: 23.4,
            day_length_s: 86400.,
            sea_level: 0.,
            water_fraction: 0.7,
            mountain_amount: 0.2,
            climate: Default::default(),
            atmosphere: Default::default(),
            clouds: Default::default(),
            weather: Default::default(),
            ocean: Default::default(),
            civilization: None,
            art: Default::default(),
            star: StarLight {
                direction: DVec3::Y,
                illuminance_lux: 1.,
                temperature_k: 5778.,
            },
        };
        let s = ron::to_string(&d).unwrap();
        assert_eq!(ron::from_str::<PlanetDescriptor>(&s).unwrap(), d);
    }
    #[test]
    fn rotation_and_ids() {
        let q = planet_fixed_rotation(23., 86400., 86400.);
        assert!(q.abs_diff_eq(DQuat::IDENTITY, 1e-12));
        assert_eq!(derive_id(7, 1), derive_id(7, 1));
    }

    #[test]
    fn v1_defaults_and_version() {
        let descriptor = PlanetDescriptor::default();
        assert_eq!(descriptor.radius_km, 100.0);
        let art = ArtParams::default();
        assert_eq!(art.relief_exaggeration, 1.0);
        assert_eq!(art.roundness, 0.6);
        assert_eq!(art.coast_rim, 0.5);
        assert_eq!(art.coast_smoothing_km, 30.0);
        assert_eq!(art.rim_strength, 1.0);
        assert_eq!(
            art.palette,
            Palette {
                deep_water: [0.060, 0.361, 0.701],
                shallow_water: [0.212, 0.799, 0.745],
                beach: [0.896, 0.716, 0.423],
                lowland: [0.381, 0.716, 0.084],
                highland: [0.212, 0.539, 0.068],
                rock: [0.716, 0.468, 0.604],
                snow: [0.965, 0.922, 0.939],
            }
        );
        assert_eq!(
            AtmosphereParams::default(),
            AtmosphereParams {
                density: 1.0,
                scale_height_r: 0.015,
                rayleigh_tint: [1.0; 3],
                haze: 0.2,
                ozone: 1.0,
                thickness_r: 0.12
            }
        );
        assert_eq!(descriptor_version(), 1);
    }

    #[test]
    fn v1_ron_round_trip_with_new_fields() {
        let art = ArtParams::default();
        let ron = ron::to_string(&art).unwrap();
        assert_eq!(ron::from_str::<ArtParams>(&ron).unwrap(), art);
        let atmosphere = AtmosphereParams::default();
        let ron = ron::to_string(&atmosphere).unwrap();
        assert_eq!(ron::from_str::<AtmosphereParams>(&ron).unwrap(), atmosphere);
    }

    #[test]
    fn v0_empty_structs_load_with_v1_defaults() {
        let legacy = r#"(version:0,id:PlanetId(1),seed:9,family:Temperee,radius_km:6371.0,axial_tilt_deg:23.4,day_length_s:86400.0,sea_level:0.0,water_fraction:0.7,mountain_amount:0.2,climate:(),atmosphere:(),clouds:(),weather:(),ocean:(),civilization:None,art:(),star:(direction:(0.0,1.0,0.0),illuminance_lux:1.0,temperature_k:5778.0))"#;
        let descriptor = ron::from_str::<PlanetDescriptor>(legacy).unwrap();
        assert_eq!(descriptor.version, 0);
        assert_eq!(descriptor.atmosphere, AtmosphereParams::default());
        assert_eq!(descriptor.art, ArtParams::default());
    }

    #[test]
    fn atmosphere_values_are_clamped() {
        let mut params = AtmosphereParams {
            density: -1.0,
            scale_height_r: 99.0,
            thickness_r: -1.0,
            haze: -2.0,
            ozone: 5.0,
            ..Default::default()
        };
        params.clamp_to_ranges();
        assert_eq!(params.density, 0.0);
        assert_eq!(params.scale_height_r, 0.05);
        assert_eq!(params.thickness_r, 0.05);
        assert_eq!(params.haze, 0.0);
        assert_eq!(params.ozone, 2.0);

        let mut high = AtmosphereParams {
            scale_height_r: 0.0,
            thickness_r: 1.0,
            ..Default::default()
        };
        high.clamp_to_ranges();
        assert_eq!(high.scale_height_r, 0.005);
        assert_eq!(high.thickness_r, 0.25);
    }
}
