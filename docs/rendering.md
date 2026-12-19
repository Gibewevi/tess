# Architecture de rendu (AR2) — v1, P1

Statut : accepté par D1 le 2026-12-19. Références : cahier §5, §6.2, §6.8 ; ADR-003 ; ADR-004.

## Conventions
- Repère : main droite, Y haut, caméra regarde vers −Z. Rendu **camera-relative** (ADR-002) : aucune position absolue
  sur le GPU ; la planète est centrée en `planet_center_rel = (0 − camera_pos)` en f32.
- Profondeur : `Depth32Float`, **reverse-Z, plan lointain infini** (`CameraState::proj_reverse_z`). Clear = 0, test `Greater`.
- Couleur de scène : **HDR linéaire `Rgba16Float`** partout jusqu'au tone mapping. Aucune passe n'écrit en sRGB sauf la
  dernière (swapchain).
- Unités photométriques : soleil en lux (`StarLight::illuminance_lux`, ≈ 100 000 lx), radiance de scène dans ces
  unités ; l'exposition (EV100) ramène l'image dans [0, 1] avant tone mapping. Jamais de « × 0,0001 » caché ailleurs.
- Couleur du soleil : corps noir à `temperature_k`, puis filtrée par la transmittance atmosphérique (A3).

## Ressources partagées entre features (noms du « blackboard » du graphe, T1.0a)
| Nom | Format | Écrit par | Lu par |
|---|---|---|---|
| `frame.uniforms` | buffer uniforme `FrameUniforms` | engine/render (avant le graphe) | tous |
| `gbuffer.albedo` | `Rgba8UnormSrgb` (rgb = albédo, a = occlusion) | terrain (A2), océan (A5), civ | éclairage |
| `gbuffer.normal` | `Rgba16Float` (xyz = normale monde, w = rugosité) | idem | éclairage |
| `gbuffer.material` | `Rgba8Unorm` (r = id matériau, g = masque eau, b = émission nuit, a = libre) | idem | éclairage, océan |
| `scene.depth` | `Depth32Float` reverse-Z | idem | éclairage, atmosphère, nuages, TAA |
| `scene.color` | `Rgba16Float` | éclairage (A3) | atmosphère, nuages, post |
| `post.output` | format de la swapchain | post (A6) | egui, capture |

Une feature **crée** une ressource partagée avec `create_shared(nom, desc)` et une autre la **retrouve** avec
`shared(nom)`. Toute ressource partagée nouvelle s'ajoute ici (AR2) avant d'être codée.

## Ordre des passes en P1 (sous-ensemble du §5)
1. `planet.lod_select` (compute, A2) — sélection CDLOD + culling frustum/horizon → arguments de dessin indirect. 0,5 ms.
2. `atmosphere.luts` (compute, A3) — transmittance, diffusion multiple, irradiance (SH) : seulement si les paramètres
   changent. `atmosphere.camera_luts` (compute, A3) — sky-view et froxels de perspective aérienne : seulement si la
   caméra est dans l'atmosphère. 0,65 ms par recalcul, ~0 sinon (mesuré T1.3).
3. `planet.gbuffer` (raster, A2) — tuiles en dessin indirect → G-buffer. 2,5 ms.
4. `lighting.deferred` (compute, A3) — soleil (Lambert v0 puis BRDF), ambiance → `scene.color` **et** perspective
   aérienne (RGB) des pixels de surface (`depth > 0`). 1,2 ms.
5. `atmosphere.sky` (compute, A3) — ciel, limbe, soleil, étoiles : écrit seulement les pixels de ciel (`depth == 0`)
   de `scene.color`, sans le relire. 1,5 ms.

Écart T1.3 : la perspective aérienne est appliquée dans `lighting.deferred` (fonctions WGSL partagées de
`tess-atmosphere`) plutôt que dans `atmosphere.sky`, ce qui évite qu'une passe lise et écrive `scene.color`
(interdit par le graphe) et une copie plein écran. Les nuages (P2) devront s'insérer entre 4 et 5 ou relire
`scene.color` via une ressource dédiée.
6. `post.exposure` + `post.tonemap` (A6) — histogramme, exposition auto, AgX → `post.output`. 0,8 ms.
7. egui (A8), capture.

## Intégration dans le viewer
`tools/viewer/src/pipeline.rs` (A8) liste les features dans l'ordre ci-dessus. Chaque ticket P1 a le droit d'ajouter
**sa** ligne d'enregistrement dans ce fichier et **son** sous-panneau egui dans `tools/viewer/src/panels/<module>.rs`.
D3 résout les conflits à la fusion.

## Vues de debug (§7)
Chaque feature expose ses vues isolées (albédo, normales, altitude, LOD, transmittance…) via un enum `DebugView`
commun (engine/render) ; la passe post affiche la vue choisie à la place de l'image finale.
