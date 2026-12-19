# tess-benchmark

Capture hors écran déterministe, benchmark GPU par passe et validation naga des shaders WGSL (T0.4).
Propriétaire : A9 QA/perf.

## Rôle

- Scène fixe : graphe `tess-render` de 2 passes reprises de la démo T0.2 (`gradient-compute` écrit un dégradé
  Rgba16Float à temps figé `1.25 s` → `fullscreen-raster` vers une cible Rgba8Unorm importée), 2560×1440, sans fenêtre.
- Readback par buffer `MAP_READ` (lignes alignées sur 256 octets), hash `tess_core::xxhash64` (graine 0) des pixels
  compacts, PNG dans `bench-out/scene.png`.
- Benchmark : 120 images, `TimestampProfiler` → médiane/P95/min/max GPU par passe et total, CPU d'encodage du graphe et
  CPU d'image complète ; rapport `bench-out/report.json` (adaptateur, back-end, pilote, OS, commit, résolution, hash).

## Interfaces

- Bin : `cargo run --release -p tess-benchmark [-- --frames N --out DIR --require-gpu]` ; deux captures dans des
  contextes neufs, échec si les pixels diffèrent. Sans adaptateur : message et sortie 0 (sauf `--require-gpu`).
- `cargo run -p tess-benchmark -- --validate-shaders` : parse + valide tous les `*.wgsl` du dépôt (hors `target/`,
  dossiers cachés, `bench-out/`, `captures/`), code de sortie non nul en cas d'erreur.
- Lib : `HeadlessGpu::new()` (respecte `TESS_BACKEND`, `Ok(None)` sans adaptateur), `Scene`, `capture_fresh()`,
  `run_benchmark()`, `Stats::from_samples()` (P95 au rang le plus proche), module `shaders`.
- Tests : `tests/determinism.rs` (2 rendus → hash identiques, saute sans GPU), validation de tous les shaders du dépôt.
- Commit : `git rev-parse HEAD` en lecture seule, sinon `TESS_COMMIT`, sinon `unknown`.

## Limites

- Les shaders sont des copies de `tools/viewer/src/shaders/` : une évolution de la démo n'est pas suivie
  automatiquement (la validation naga couvre les deux copies).
- Le hash est comparé sur le même adaptateur/pilote ; l'égalité inter-GPU n'est pas garantie (constatée Vulkan = DX12
  sur RTX 3090).
- Sans `TIMESTAMP_QUERY_INSIDE_ENCODERS`, `passes` est vide et seuls les temps CPU sont produits.
