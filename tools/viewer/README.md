# tess-viewer

Démonstrateur : démo du render graph T0.2 (compute dégradé → raster plein écran) + overlay egui. Propriétaire : A8 Outils.

## Utilisation

- `cargo run -p tess-viewer` ; backend via `TESS_BACKEND=vulkan|dx12` (voir `tess-gpu`).
- `TESS_AUTOCAPTURE=1` : capture la première image présentée dans `captures/`, puis le viewer continue.
- Caméra orbitale (cible = origine) : glisser gauche = rotation, molette = zoom continu (multiplicatif), inertie
  amortie (constante ≈ 125 ms). egui reçoit les événements en premier : pas de caméra quand la souris est sur le panneau.

## Interfaces / structure

- `main.rs` : boucle winit, egui-winit + egui-wgpu ; l'overlay egui est la **passe finale** sur la swapchain (après le
  graphe). Construit un `FrameContext` complet à chaque image (caméra, soleil, exposition, qualité, `prev_view_proj`).
- `ui.rs` : `ViewerSettings` (seed, `PlanetFamily`, soleil azimut/élévation/lux/K, `ExposureMode`, `QualityPreset`),
  panneau gauche, stats (image, egui CPU, CPU du graphe, GPU total et par passe via `TimestampProfiler`).
- `orbit.rs` : `OrbitCamera` → `CameraState` (−Z local vise l'origine, distance 6 500–1 000 000 km).
- `demo.rs` : features de démo du graphe T0.2.
- Bouton « Capture PNG » → `tess_capture::readback_rgba8` sur l'image swapchain (usage `COPY_SRC` ajouté si supporté),
  PNG écrit sur un thread : `captures/<AAAAMMJJ-HHMMSS>-seed<seed>.png` (heure UTC).

## Limites

- La démo n'utilise ni la caméra, ni le soleil, ni l'exposition : seules les valeurs du `FrameContext` sont prêtes.
- Seed et famille ne sont pas encore dans `FrameContext` (ils iront dans `PlanetDescriptor`).
- La passe egui est hors graphe : pas de timestamp GPU pour elle (seul son coût CPU est affiché).
- Les stats GPU ont 2 images de retard (lecture N-2). Capture bloquante (attente GPU) au moment du clic.
- Dépendance `tess-capture` en chemin local (absente de `[workspace.dependencies]`).
