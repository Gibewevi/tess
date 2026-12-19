# tess-viewer

Démonstrateur : render graph (LUTs d'atmosphère → terrain planétaire T1.1 `tess-planet` → éclairage différé et ciel T1.3 → post AgX vers la swapchain) + overlay egui. Propriétaire : A8 Outils.

## Utilisation

- `cargo run -p tess-viewer` ; backend via `TESS_BACKEND=vulkan|dx12` (voir `tess-gpu`).
- `TESS_AUTOCAPTURE=1` : capture la première image présentée dans `captures/`, puis le viewer continue.
- Caméra orbitale (cible = origine) : glisser gauche = rotation, molette = zoom continu (multiplicatif), inertie
  amortie (constante ≈ 125 ms). egui reçoit les événements en premier : pas de caméra quand la souris est sur le panneau.

## Interfaces / structure

- `main.rs` : boucle winit, egui-winit + egui-wgpu ; l'overlay egui est la **passe finale** sur la swapchain (après le
  graphe). Construit un `FrameContext` complet à chaque image (caméra, soleil, exposition, qualité, `prev_view_proj`).
- `pipeline.rs` : point d'enregistrement des features, dans l'ordre de `docs/rendering.md` : `atmosphere.luts`,
  `PlanetFeature` (G-buffer + `scene.depth`, vues Lod/Altitude), `lighting.deferred` (crée `scene.color`),
  `atmosphere.sky` (pixels de ciel), puis `tess-post`
  (exposition auto/manuelle + AgX) qui écrit la swapchain (`post.output`).
- `panels/planet.rs` : réglages `tess-planet` partagés (`SharedPlanetControls`) : graine relief, rayon (10–1 000 km,
  défaut 100 km, ADR-005), exagération du relief (× 0,03 R), LOD max, facteur LOD, figer la sélection LOD, aperçu
  Lambert ; stats de sélection (nœuds testés, écartés frustum/horizon, tuiles dessinées par niveau, altitude).
- `panels/mod.rs` : point d'accueil des sous-panneaux egui par feature.
- `panels/post.rs` : feature post (poignée `PostControls` globale, conservée entre reconstructions du graphe) et
  sous-panneau « Post / tone mapping » (look, adaptation, percentiles, plage, mesure EV100), sous « Exposition ».
- `ui.rs` : `ViewerSettings` (seed, `PlanetFamily`, soleil azimut/élévation/lux/K, `ExposureMode`, `QualityPreset`),
  panneau gauche, stats (image, egui CPU, CPU du graphe, GPU total et par passe via `TimestampProfiler`).
- `orbit.rs` : `OrbitCamera` → `CameraState` (−Z local vise l'origine, distance 105–1 000 000 km, défaut 314 km :
  0,05 R d'altitude minimale et vue planète entière pour R = 100 km, ADR-005).
- `panels/atmosphere.rs` : features `tess-atmosphere` + `tess-lighting` (poignées globales conservées entre
  reconstructions, rayon relu dans les réglages planète) et sous-panneau « Atmosphère & lumière » (paramètres
  physiques, limbe, voile, terminateur, ombres teintées, eau, vue LUT, recalcul forcé, altitude caméra).
  La démo de dégradé T0.2 (`demo.rs`) est retirée : `scene.color` vient de l'éclairage.
- Bouton « Capture PNG » → `tess_capture::readback_rgba8` sur l'image swapchain (usage `COPY_SRC` ajouté si supporté),
  PNG écrit sur un thread : `captures/<AAAAMMJJ-HHMMSS>-seed<seed>.png` (heure UTC).

## Limites

- Bornes de distance de l'orbite en constantes pour R = 100 km : à dériver du rayon du `PlanetDescriptor` (A8).

- Seed et famille ne sont pas encore dans `FrameContext` (ils iront dans `PlanetDescriptor`).
- La passe egui est hors graphe : pas de timestamp GPU pour elle (seul son coût CPU est affiché).
- Les stats GPU ont 2 images de retard (lecture N-2). Capture bloquante (attente GPU) au moment du clic.
- Dépendance `tess-capture` en chemin local (absente de `[workspace.dependencies]`).
