//! Caméra orbitale autour de l'origine, avec inertie amortie.
use glam::{DMat3, DQuat, DVec3};
use tess_world::CameraState;

/// Distance minimale au centre (m) : 0,05 R au-dessus d'une planète de rayon 100 km (ADR-005, provisoire :
/// à rendre relative au rayon du descripteur).
pub const MIN_DISTANCE_M: f64 = 1.05e5;
/// Distance maximale au centre (m).
pub const MAX_DISTANCE_M: f64 = 1.0e9;
const PITCH_LIMIT_RAD: f64 = 89.0 * std::f64::consts::PI / 180.0;
/// Taux d'amortissement exponentiel (1/s) : constante de temps ≈ 125 ms.
const DAMPING_PER_S: f64 = 8.0;
/// Rotation totale par pixel de glisser (rad).
const ROTATE_RAD_PER_PIXEL: f64 = 0.005;
/// Variation totale de ln(distance) par cran de molette.
const ZOOM_LOG_PER_LINE: f64 = 0.15;

/// Caméra orbitale (cible = origine). Les entrées injectent une vitesse ; `update` l'intègre puis l'amortit,
/// de sorte que le déplacement total d'une impulsion vaut exactement l'entrée (glisser, molette).
#[derive(Clone, Debug)]
pub struct OrbitCamera {
    pub yaw_rad: f64,
    pub pitch_rad: f64,
    pub distance_m: f64,
    pub fov_y_rad: f32,
    yaw_velocity: f64,
    pitch_velocity: f64,
    log_distance_velocity: f64,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            yaw_rad: 0.0,
            pitch_rad: 0.3,
            distance_m: 3.14e5,
            fov_y_rad: 50f32.to_radians(),
            yaw_velocity: 0.0,
            pitch_velocity: 0.0,
            log_distance_velocity: 0.0,
        }
    }
}

impl OrbitCamera {
    /// Glisser souris en pixels physiques.
    pub fn drag(&mut self, dx_px: f64, dy_px: f64) {
        self.yaw_velocity -= dx_px * ROTATE_RAD_PER_PIXEL * DAMPING_PER_S;
        self.pitch_velocity += dy_px * ROTATE_RAD_PER_PIXEL * DAMPING_PER_S;
    }

    /// Molette en crans (positif = rapprocher).
    pub fn zoom(&mut self, lines: f64) {
        self.log_distance_velocity -= lines * ZOOM_LOG_PER_LINE * DAMPING_PER_S;
    }

    /// Arrête toute inertie.
    pub fn stop(&mut self) {
        self.yaw_velocity = 0.0;
        self.pitch_velocity = 0.0;
        self.log_distance_velocity = 0.0;
    }

    /// Intégration exacte de v·e^(−k·t) sur `dt` secondes.
    pub fn update(&mut self, dt: f64) {
        let dt = dt.clamp(0.0, 0.25);
        let decay = (-DAMPING_PER_S * dt).exp();
        let factor = (1.0 - decay) / DAMPING_PER_S;
        self.yaw_rad =
            (self.yaw_rad + self.yaw_velocity * factor).rem_euclid(std::f64::consts::TAU);
        self.pitch_rad += self.pitch_velocity * factor;
        if self.log_distance_velocity != 0.0 {
            self.distance_m *= (self.log_distance_velocity * factor).exp();
        }
        self.yaw_velocity *= decay;
        self.pitch_velocity *= decay;
        self.log_distance_velocity *= decay;
        if self.pitch_rad.abs() > PITCH_LIMIT_RAD {
            self.pitch_rad = self.pitch_rad.clamp(-PITCH_LIMIT_RAD, PITCH_LIMIT_RAD);
            self.pitch_velocity = 0.0;
        }
        if !(MIN_DISTANCE_M..=MAX_DISTANCE_M).contains(&self.distance_m) {
            self.distance_m = self.distance_m.clamp(MIN_DISTANCE_M, MAX_DISTANCE_M);
            self.log_distance_velocity = 0.0;
        }
    }

    /// Position dans le repère planétaire (Y vers le haut), en mètres.
    pub fn position(&self) -> DVec3 {
        let (sin_yaw, cos_yaw) = self.yaw_rad.sin_cos();
        let (sin_pitch, cos_pitch) = self.pitch_rad.sin_cos();
        DVec3::new(cos_pitch * sin_yaw, sin_pitch, cos_pitch * cos_yaw) * self.distance_m
    }

    /// Rotation caméra → monde : l'axe local −Z vise l'origine, +Y reste proche du haut du monde.
    pub fn orientation(&self) -> DQuat {
        let forward = (-self.position()).normalize();
        let right = forward.cross(DVec3::Y).normalize();
        let up = right.cross(forward);
        DQuat::from_mat3(&DMat3::from_cols(right, up, -forward)).normalize()
    }

    pub fn camera_state(&self) -> CameraState {
        CameraState {
            position: self.position(),
            orientation: self.orientation(),
            fov_y_rad: self.fov_y_rad,
            near_m: 1.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settle(camera: &mut OrbitCamera) {
        for _ in 0..600 {
            camera.update(1.0 / 60.0);
        }
    }

    #[test]
    fn looks_at_origin() {
        let mut camera = OrbitCamera {
            yaw_rad: 1.1,
            pitch_rad: -0.4,
            ..Default::default()
        };
        camera.update(0.0);
        let state = camera.camera_state();
        let forward = state.orientation * DVec3::NEG_Z;
        let to_origin = (-state.position).normalize();
        assert!(forward.dot(to_origin) > 1.0 - 1e-9);
        assert!((state.orientation * DVec3::Y).y > 0.0);
    }

    #[test]
    fn drag_impulse_total_matches_input() {
        let mut camera = OrbitCamera::default();
        let yaw0 = camera.yaw_rad;
        camera.drag(-100.0, 0.0);
        settle(&mut camera);
        assert!((camera.yaw_rad - yaw0 - 100.0 * ROTATE_RAD_PER_PIXEL).abs() < 1e-6);
    }

    #[test]
    fn zoom_is_multiplicative_and_clamped() {
        let mut camera = OrbitCamera::default();
        let d0 = camera.distance_m;
        camera.zoom(1.0);
        settle(&mut camera);
        assert!((camera.distance_m / d0 - (-ZOOM_LOG_PER_LINE).exp()).abs() < 1e-6);
        camera.zoom(1_000.0);
        settle(&mut camera);
        assert_eq!(camera.distance_m, MIN_DISTANCE_M);
        camera.zoom(-1_000.0);
        settle(&mut camera);
        assert_eq!(camera.distance_m, MAX_DISTANCE_M);
    }

    #[test]
    fn pitch_is_clamped() {
        let mut camera = OrbitCamera::default();
        camera.drag(0.0, 1.0e5);
        settle(&mut camera);
        assert!(camera.pitch_rad <= PITCH_LIMIT_RAD);
        assert!(camera.position().is_finite());
    }
}
