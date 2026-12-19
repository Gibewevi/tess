# tess-world

Rôle : types partagés de coordonnées, caméra et description de planète (ADR-002, ADR-003, ADR-005). Propriétaire : A7.

## Interfaces
- IDs `GalaxyId`, `SystemId`, `BodyId`, `PlanetId` (u64) ; `derive_id(seed, domain)` déterministe (splitmix provisoire).
- `CameraState` : `view_rotation()` sans translation, `proj_reverse_z(aspect)` (reverse-Z, lointain infini, RH),
  `to_camera_relative(p)` f64 → f32.
- `GalacticPosition` (secteur `[i64; 3]` + décalage f64) et `relative_to_sector`.
- `PlanetDescriptor::default()` utilise un rayon de 100 km et des paramètres de planète tempérée.
- `ArtParams`, `Palette` et `AtmosphereParams` fournissent les défauts miniatures d'ADR-005 ; la palette est linéaire.
- `AtmosphereParams` exprime épaisseur et hauteur d'échelle en fractions du rayon (`thickness_r`, `scale_height_r`).
  `clamp_to_ranges()` borne densité (0–10), épaisseur (0,05–0,25 R), hauteur (0,005–0,05 R), brume (0–1) et ozone (0–2).
- `TileKey`, `TileHandle`, trait `PlanetSurfaceProvider` (implémenté par `engine/planet` en P1).
- `planet_fixed_rotation(tilt, t, day_length)` : rotation propre autour de l'axe incliné.

## Limites
- Hash provisoire local : basculer sur le hash de `tess-core` (T0.1) dès sa fusion.
- Sous-structures de `PlanetDescriptor` vides : à remplir par ADR des pôles en P1+.
- Les champs d'atmosphère renommés ne garantissent pas la compatibilité avec d'anciens fichiers RON utilisant les unités kilométriques.
