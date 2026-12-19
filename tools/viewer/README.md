# tess-viewer

Démonstrateur : démo du render graph (compute dégradé → `scene.color` → post AgX vers la swapchain) + overlay egui. Propriétaire : A8 Outils.

## Utilisation

- `cargo run -p tess-viewer` ; backend via `TESS_BACKEND=vulkan|dx12` (voir `tess-gpu`).
- `TESS_AUTOCAPTURE=1` : capture la première image présentée dans `captures/`, puis le viewer continue.
- Caméra orbitale (cible = origine) : glisser gauche = rotation, molette = zoom continu (multiplicatif), inertie
  amortie (constante ≈ 125 ms). egui reçoit les événements en premier : pas de caméra quand la souris est sur le panneau.

## Interfaces / structure

- `main.rs` : boucle winit, egui-winit + egui-wgpu ; l'overlay egui est la **passe finale** sur la swapchain (après le
  graphe). Construit un `FrameContext` complet à chaque image (caméra, soleil, exposition, qualité, `prev_view_proj`).
- `pipeline.rs` : point d'enregistrement des features, dans l'ordre de `docs/rendering.md` ; actuellement la démo
  fournit `scene.color`, puis `tess-post` (exposition auto/manuelle + AgX) écrit la swapchain (`post.output`).
- `panels/mod.rs` : point d'accueil des sous-panneaux egui par feature.
- `panels/post.rs` : feature post (poignée `PostControls` globale, conservée entre reconstructions du graphe) et
  sous-panneau « Post / tone mapping » (look, adaptation, percentiles, plage, mesure EV100), sous « Exposition ».
- `ui.rs` : `ViewerSettings` (seed, `PlanetFamily`, soleil azimut/élévation/lux/K, `ExposureMode`, `QualityPreset`),
  panneau gauche, stats (image, egui CPU, CPU du graphe, GPU total et par passe via `TimestampProfiler`).
- `orbit.rs` : `OrbitCamera` → `CameraState` (−Z local vise l'origine, distance 6 500–1 000 000 km).
- `demo.rs` : feature compute de démo (`gradient_feature`) écrivant `scene.color`. La sélection `DebugView` est exposée dans le panneau ; les
  différentes vues s'activeront quand les features correspondantes existeront.
- Bouton « Capture PNG » → `tess_capture::readback_rgba8` sur l'image swapchain (usage `COPY_SRC` ajouté si supporté),
  PNG écrit sur un thread : `captures/<AAAAMMJJ-HHMMSS>-seed<seed>.png` (heure UTC).

## Limites

- La démo n'utilise pas la caméra ni le soleil ; son dégradé est LDR (0,1–0,8), l'exposition auto le ramène au
  gris moyen.
- Seed et famille ne sont pas encore dans `FrameContext` (ils iront dans `PlanetDescriptor`).
- La passe egui est hors graphe : pas de timestamp GPU pour elle (seul son coût CPU est affiché).
- Les stats GPU ont 2 images de retard (lecture N-2). Capture bloquante (attente GPU) au moment du clic.
- Dépendance `tess-capture` en chemin local (absente de `[workspace.dependencies]`).
