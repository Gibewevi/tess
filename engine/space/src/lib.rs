//! Données galactiques et éphémérides, sans rendu.
use glam::DVec3;
use serde::{Deserialize, Serialize};
use tess_world::{BodyId, GalaxyId, SystemId};

/// Ensemble de systèmes stellaires d'une galaxie.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Galaxy {
    pub id: GalaxyId,
    pub systems: Vec<StarSystem>,
}
/// Système stellaire contenant ses corps célestes.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StarSystem {
    pub id: SystemId,
    pub galaxy: GalaxyId,
    pub bodies: Vec<CelestialBody>,
}
/// Modèle d'orbite simple exprimé dans le repère du parent.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum Orbit {
    Fixed {
        position: DVec3,
    },
    Circular {
        radius_m: f64,
        period_s: f64,
        phase_rad: f64,
    },
}
/// Corps céleste avec parent orbital optionnel.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CelestialBody {
    pub id: BodyId,
    pub parent: Option<BodyId>,
    pub orbit: Orbit,
}
impl Orbit {
    /// Position relative du corps à l'instant demandé.
    pub fn position_at(&self, time_s: f64) -> DVec3 {
        match *self {
            Self::Fixed { position } => position,
            Self::Circular {
                radius_m,
                period_s,
                phase_rad,
            } => {
                let a = phase_rad + std::f64::consts::TAU * time_s / period_s;
                DVec3::new(radius_m * a.cos(), 0., radius_m * a.sin())
            }
        }
    }
}
impl CelestialBody {
    /// Position absolue obtenue en cumulant les positions de ses parents.
    pub fn position_at(&self, time_s: f64, bodies: &[CelestialBody]) -> DVec3 {
        let own = self.orbit.position_at(time_s);
        self.parent
            .and_then(|p| bodies.iter().find(|b| b.id == p))
            .map_or(own, |parent| parent.position_at(time_s, bodies) + own)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parent_chain_and_circular_periodicity() {
        let star = CelestialBody {
            id: BodyId(1),
            parent: None,
            orbit: Orbit::Fixed {
                position: DVec3::ZERO,
            },
        };
        let planet = CelestialBody {
            id: BodyId(2),
            parent: Some(star.id),
            orbit: Orbit::Circular {
                radius_m: 10.0,
                period_s: 100.0,
                phase_rad: 0.0,
            },
        };
        let moon = CelestialBody {
            id: BodyId(3),
            parent: Some(planet.id),
            orbit: Orbit::Circular {
                radius_m: 2.0,
                period_s: 10.0,
                phase_rad: 0.0,
            },
        };
        let bodies = [star, planet, moon];
        let p0 = bodies[2].position_at(0.0, &bodies);
        let p1 = bodies[2].position_at(100.0, &bodies);
        assert!(p0.abs_diff_eq(p1, 1e-10));
        assert!(bodies[2].position_at(0.0, &bodies).abs_diff_eq(
            bodies[1].position_at(0.0, &bodies) + DVec3::new(2.0, 0.0, 0.0),
            1e-10
        ));
    }
}
