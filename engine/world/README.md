# tess-world

Rôle : types partagés de coordonnées, caméra et description de planète (ADR-002, ADR-003). Propriétaire : A7.

## Interfaces
- IDs `GalaxyId`, `SystemId`, `BodyId`, `PlanetId` (u64) ; `derive_id(seed, domain)` déterministe (splitmix provisoire).
- `CameraState` : `view_rotation()` sans translation, `proj_reverse_z(aspect)` (reverse-Z, lointain infini, RH),
  `to_camera_relative(p)` f64 → f32.
- `GalacticPosition` (secteur `[i64; 3]` + décalage f64) et `relative_to_sector`.
- `StarLight`, `PlanetFamily`, `PlanetDescriptor` v0 (sous-structures vides `Default`), sérialisable RON.
- `TileKey`, `TileHandle`, trait `PlanetSurfaceProvider` (implémenté par `engine/planet` en P1).
- `planet_fixed_rotation(tilt, t, day_length)` : rotation propre autour de l'axe incliné.

## Limites
- Hash provisoire local : basculer sur le hash de `tess-core` (T0.1) dès sa fusion.
- Sous-structures de `PlanetDescriptor` vides : à remplir par ADR des pôles en P1+.
