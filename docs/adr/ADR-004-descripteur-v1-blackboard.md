# ADR-004 — PlanetDescriptor v1, ressources partagées du graphe et FrameUniforms

- Statut : **Accepté** (D1 + AR1/AR2/AR3, 2026-12-19). Prérequis de P1.
- Références : ADR-003, `docs/rendering.md`, `docs/procedural.md`, cahier §4.2, §6.1, §6.2, §6.10.

## 1. PlanetDescriptor v1 (`engine/world`, A7)
`version` passe à **1**. Les sous-structures suivantes reçoivent leurs premiers champs ; les autres restent vides.
Toutes dérivent `Default` avec les valeurs indiquées, et un descripteur v0 se charge encore (champs manquants = défaut,
`#[serde(default)]`).

```rust
pub struct ArtParams {
    pub palette: Palette,            // couleurs linéaires [f32; 3]
    pub relief_exaggeration: f32,    // 4.0
    pub roundness: f32,              // 0.6  (0 = relief brut, 1 = très arrondi)
    pub coast_rim: f32,              // 0.5  (bourrelet clair des côtes)
    pub coast_smoothing_km: f32,     // 30.0
    pub rim_strength: f32,           // 1.0  (renfort artistique du limbe, §6.2)
}
pub struct Palette {                 // défaut = palette « illustration »
    pub deep_water: [f32; 3], pub shallow_water: [f32; 3], pub beach: [f32; 3],
    pub lowland: [f32; 3], pub highland: [f32; 3], pub rock: [f32; 3], pub snow: [f32; 3],
}
pub struct AtmosphereParams {        // §6.10
    pub density: f32,                // 1.0 (Terre)
    pub scale_height_km: f32,        // 8.0 (Rayleigh) ; Mie = scale_height_km × 0,15
    pub rayleigh_tint: [f32; 3],     // coefficients relatifs, défaut Terre normalisé
    pub haze: f32,                   // 0.2
    pub ozone: f32,                  // 1.0
    pub thickness_km: f32,           // 100.0 (coquille)
}
```
Les plages « belles » et les garde-fous viendront de `engine/beauty` (P3+) ; v1 se contente de `clamp` aux plages du §6.10.

## 2. Ressources partagées du graphe (`engine/render`, A1)
`GraphBuilder::create_shared(name: &'static str, desc) -> ResourceId` et `GraphBuilder::shared(name) -> ResourceId`
(erreur de compilation du graphe si le nom est inconnu ou créé deux fois). L'ordre de déclaration des features reste
libre : la résolution des noms se fait à la compilation du graphe. Noms normatifs : `docs/rendering.md`.

## 3. FrameUniforms (`engine/render`, A1)
Buffer uniforme unique, mis à jour une fois par image depuis `FrameContext`, exposé à toutes les passes au groupe de
liaison 0 (`@group(0) @binding(0)`), avec sa déclaration WGSL dans `engine/render/shaders/frame.wgsl` (incluse par
concaténation de source).
Contenu : `view` (rotation seule), `proj`, `view_proj`, `inv_view_proj`, `prev_view_proj`, `camera_pos_high/low`
(f64 découpé en deux f32 pour les rares calculs qui en ont besoin), `planet_center_rel`, `planet_radius_m`,
`sun_dir`, `sun_illuminance`, `sun_color`, `exposure_ev100`, `time_s`, `frame_index`, `resolution`, `jitter`,
`debug_view`. Alignement std140 vérifié par test (`bytemuck` + `assert_eq!(size_of, ...)`).

## 4. DebugView
`enum DebugView { Final, Albedo, Normal, Depth, Altitude, Lod, ... }` dans `engine/render`, extensible par ADR léger.
