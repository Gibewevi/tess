# ADR-001 — Pile technique

- Statut : **Accepté** (D1 + AR1, 2026-12-18). Contestable par RFC (§11.8) ; changement de langage ou d'API GPU = accord du propriétaire.
- Références : cahier §3, §13.

## Décision
| Sujet | Choix |
|---|---|
| Langage | Rust stable, édition 2021, workspace Cargo unique (`engine/*`, `tools/*`, membres par glob) |
| GPU | `wgpu` (back-ends Vulkan et DX12 seulement en P0), shaders WGSL validés par `naga` |
| Fenêtre / entrées | `winit` |
| Maths | `glam` (f32 GPU, f64 CPU — `DVec3`, `DMat4`) |
| UI debug | `egui` + `egui-wgpu` + `egui-winit` (font partie de la famille egui, autorisées par cet ADR) |
| Profilage | requêtes de timestamps GPU par passe (`wgpu::Features::TIMESTAMP_QUERY`) + `tracy-client` côté CPU (feature `profile`) |
| Utilitaires | serde, ron, toml, image, rayon, anyhow, thiserror, log, tracing, tracing-subscriber, bytemuck, pollster (bloc sur futures wgpu) |
| Hash déterministe | implémentation maison PCG32 + xxhash64 dans `engine/core` (pas de dépendance) |

`pollster`, `tracing-subscriber`, `egui-wgpu`, `egui-winit`, `tracy-client` sont ajoutés à la liste autorisée par le présent ADR.
`serde_json` est ajouté le 2026-12-19 (amendement D1) : les rapports de benchmark doivent être en JSON (§7).
Les versions sont fixées une fois pour toutes dans `[workspace.dependencies]` du `Cargo.toml` racine ; un crate n'ajoute
jamais une version locale.

## Limites connues
- wgpu : pas de mesh shaders, ray tracing expérimental → pipeline entièrement compute + raster classique ; RT matériel
  uniquement derrière un drapeau, jamais requis.
- Timestamps : précision dépendante du pilote ; `TIMESTAMP_QUERY_INSIDE_PASSES` non garanti → on mesure par passe entière.
- Pas de bindless garanti sur DX12 via wgpu → atlas/tableaux de textures.
- Formats : `Rgba16Float` comme cible HDR partout (§6.8) ; `R32Float` filtrable non garanti → filtrage manuel si absent.

## Portabilité future (consoles)
Hors périmètre en phase 1 (décision propriétaire, par RFC, après P7). Pour ne pas fermer la porte : aucune
fonctionnalité native propre à un back-end (extensions Vulkan, API DX12 brute via `as_hal`) en dehors de `engine/gpu`,
et shaders uniquement en WGSL.

## Alternatives écartées
Vulkan/DX12 natifs (coût x3, deux back-ends à maintenir), moteurs existants (interdits), Bevy (interdit).
