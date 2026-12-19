# ADR-003 — Render graph et contrats structurants v0

- Statut : **Accepté** (D1 + AR1, 2026-12-18). Toute évolution = nouvel ADR (ou amendement) validé par D1.
- Références : cahier §4.2, §5. Contrats détaillés : `docs/contracts/contracts_v0.md`.

## Emplacement des contrats
| Contrat | Crate | Propriétaire |
|---|---|---|
| `FrameContext`, `QualityPreset`, `ExposureMode` | `engine/render` | A1 |
| `RenderFeature`, `GraphBuilder`, `PassContext` | `engine/render` | A1 |
| `CameraState`, IDs, `StarLight`, `PlanetDescriptor` v0 et ses sous-structures | `engine/world` | A7 |
| `PlanetSurfaceProvider` | `engine/world` (trait seulement ; implémentation dans `engine/planet` en P1) | A7 |

Dépendances entre crates (sens unique) : `core ← gpu ← render`, `core ← world ← space`, `render → world` (pour `CameraState`).
Aucun crate `engine/*` ne dépend de `tools/*`.

## Render graph v0
- Graphe **recompilé à chaque changement de configuration** (résolution, preset, activation d'une feature ou d'une vue de
  debug) et réutilisé tel quel entre ces changements, compilé en liste ordonnée. *Amendement D1 du 2026-12-19, constaté
  à la revue de T0.2 : moins coûteux que la reconstruction à chaque image et sans perte de souplesse.*
- Chaque `RenderFeature` **déclare** ses ressources (textures/buffers transitoires ou importés) en lecture/écriture via
  `GraphBuilder`, puis **exécute** avec un `PassContext` (encoder, ressources résolues, `FrameContext`).
- Le graphe : tri topologique par dépendances lecture-après-écriture, élimination des passes dont aucune sortie n'est
  consommée (sauf passes marquées `side_effect`), allocation des ressources transitoires depuis un pool réutilisé
  entre images (clé = descripteur), insertion automatique des transitions (wgpu gère les barrières ; le graphe garantit
  l'ordre et l'absence d'aliasing illégal).
- **Un couple de timestamps GPU par passe**, résolu de façon asynchrone (lecture N-2 images) et exposé dans `FrameMetrics`.
- Passes compute et raster traitées uniformément (`PassKind::Compute | Render`).

## PlanetDescriptor v0
Structure figée dans ses champs de premier niveau (cahier §4.2) ; les sous-structures (`ClimateParams`,
`AtmosphereParams`, …) sont **vides ou minimales en v0** avec `Default`, et seront remplies par ADR par les pôles
concernés en P1+. Sérialisation RON, champ `version: u32` obligatoire (v0 = 0).
