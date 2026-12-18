# Contrats v0 (ADR-003)

Signatures normatives. Les noms et types de premier niveau ne changent pas sans ADR. Les implémentations peuvent
ajouter des méthodes privées ou des champs privés.

## engine/world (A7)
```rust
pub struct GalaxyId(pub u64);  pub struct SystemId(pub u64);
pub struct BodyId(pub u64);    pub struct PlanetId(pub u64);
// derive: Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize

pub struct CameraState {
    pub position: DVec3,        // mètres, repère planète inertiel
    pub orientation: DQuat,
    pub fov_y_rad: f32,
    pub near_m: f32,            // reverse-Z, lointain infini
}
impl CameraState {
    pub fn view_rotation(&self) -> Mat4;                 // sans translation
    pub fn proj_reverse_z(&self, aspect: f32) -> Mat4;
    pub fn to_camera_relative(&self, p: DVec3) -> Vec3;
}

pub struct StarLight { pub direction: DVec3 /* vers l'étoile, normalisé */, pub illuminance_lux: f32, pub temperature_k: f32 }

pub enum PlanetFamily { Archipel, Oceanique, Temperee, Aride, Froide }

pub struct PlanetDescriptor {
    pub version: u32, pub id: PlanetId, pub seed: u64,
    pub family: PlanetFamily,
    pub radius_km: f64, pub axial_tilt_deg: f32, pub day_length_s: f32,
    pub sea_level: f32, pub water_fraction: f32, pub mountain_amount: f32,
    pub climate: ClimateParams, pub atmosphere: AtmosphereParams,
    pub clouds: CloudParams, pub weather: WeatherParams, pub ocean: OceanParams,
    pub civilization: Option<CivParams>,
    pub art: ArtParams,
    pub star: StarLight,
}
// Sous-structures : #[derive(Default, Clone, Debug, Serialize, Deserialize)] vides en v0.

pub struct TileKey { pub face: u8, pub level: u8, pub x: u32, pub y: u32 }
pub struct TileHandle(pub u32);
pub trait PlanetSurfaceProvider {
    fn request_tile(&mut self, key: TileKey) -> TileHandle;
    fn height_at(&self, dir: DVec3) -> f64;
}
```

## engine/render (A1)
```rust
pub enum QualityPreset { Low, Medium, High, Ultra, Cinema }
pub enum ExposureMode { Auto { compensation_ev: f32 }, Manual { ev100: f32 } }

pub struct FrameContext {
    pub time: f64, pub dt: f32, pub frame_index: u64,
    pub camera: CameraState, pub sun: StarLight, pub exposure: ExposureMode,
    pub resolution: UVec2, pub quality: QualityPreset,
    pub jitter: Vec2, pub prev_view_proj: Mat4,
}

pub trait RenderFeature {
    fn name(&self) -> &'static str;
    fn declare(&self, g: &mut GraphBuilder);
    fn execute(&self, ctx: &mut PassContext);
}

pub struct PassMetrics { pub name: &'static str, pub gpu_ms: f32 }
pub struct FrameMetrics { pub frame_index: u64, pub cpu_ms: f32, pub gpu_total_ms: f32, pub passes: Vec<PassMetrics> }
```

## API publique du moteur (cible, implémentée progressivement)
`create_planet(PlanetDescriptor) -> PlanetHandle`, `set_camera(CameraState)`, `set_star(StarLight)`, `set_time(f64)`,
`render_frame()`, `capture(CaptureRequest) -> Image`, `metrics() -> FrameMetrics`. Civilisations : voir cahier §4.2.
