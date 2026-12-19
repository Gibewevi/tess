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
/// Paramètres atmosphériques v0, réservés aux extensions.
#[derive(Default, Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct AtmosphereParams {}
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
/// Paramètres artistiques v0, réservés aux extensions.
#[derive(Default, Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ArtParams {}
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
    pub atmosphere: AtmosphereParams,
    pub clouds: CloudParams,
    pub weather: WeatherParams,
    pub ocean: OceanParams,
    pub civilization: Option<CivParams>,
    pub art: ArtParams,
    pub star: StarLight,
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
}
