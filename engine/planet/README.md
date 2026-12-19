# tess-planet

Terrain planétaire T1.1 : cube-sphère ajustée en tangente, quadtree CDLOD avec morphing, culling horizon + frustum
sur GPU, relief provisoire. Propriétaire : A2 Terrain.

## Échelle (ADR-005)

Planètes-jouets : rayon par défaut `DEFAULT_RADIUS_KM = 100`, lu du `PlanetDescriptor`
(`PlanetSettings::from_descriptor`). Tout est relatif à R : distances de LOD (`range(L) = lod_factor · R·π/2 / 2^L`),
zone de morphing, bornes de culling, amplitude du relief (`0,03 R × relief_exaggeration`). Aucun 6 371 km en dur.

## Interfaces

- `PlanetFeature::new(device, controls)` : `RenderFeature` à 3 passes.
  - `planet.lod_select` (compute) : sélection CDLOD en largeur, un niveau par dispatch indirect ; écrit deux listes
    de dessin indirect (tuiles fines 65×65 et tuiles entièrement morphées 33×33).
  - `planet.gbuffer` (raster) : écrit `gbuffer.albedo` (Rgba8UnormSrgb), `gbuffer.normal` (Rgba16Float),
    `gbuffer.material` (Rgba8Unorm) et `scene.depth` (Depth32Float, reverse-Z, compare `Greater`).
  - `planet.debug_view` (compute) : vues `Lod` et `Altitude` (et albedo/normale/profondeur) et aperçu Lambert
    provisoire dans `scene.color` (Rgba16Float storage).
- `PlanetSettings` / `PlanetControls` / `SharedPlanetControls` : réglages (graine, rayon, exagération, LOD max,
  facteur LOD, gel de la sélection, aperçu) et stats (`PlanetStats`) relues de façon asynchrone (3 slots).
- `ProceduralSurface` : implémentation `PlanetSurfaceProvider` (altitude CPU du relief provisoire).
- Modules publics de référence CPU : `cube` (projection, `face_uv_to_dir` / `dir_to_face_uv`), `lod` (bornes de
  tuile, tests d'horizon, frustum, `select_tiles`), `bounds` (table min/max d'altitude par tuile, niveaux 0–5).

## Algorithmes

- Positions relatives caméra calculées par sommet en f32 double (`hi`/`lo`, two-product fma) : les sommets partagés
  sont bit-identiques, pas de fissure. Le morphing replie chaque sommet impair vers un voisin pair canonique et
  vaut exactement la position du niveau parent à morph = 1 (pas de T-jonction).
- Subdivision : `level < MIN_CULL_LEVEL (4)` ou `|S−C| − ρ < range(level+1)` ; condition sans fissure
  `2ρ ≤ (1 − morph_ratio) · range(L)` vérifiée par test.
- Bornes d'altitude par tuile : `h(centre) ± L·corde` (borne de Lipschitz analytique, `NOISE_LIPSCHITZ = 5`)
  intersectée avec la table `bounds` (17×17 échantillons par tuile de niveau 5 + marge Lipschitz par cellule).
- Horizon (conservateur) : sphère occultante `R + h_min(planète)` ; tuile écartée si sa sphère englobante est derrière
  le plan d'horizon **et** dans le cône d'ombre, ou si sa calotte est au-delà de l'angle d'horizon des sommets
  `acos(R_min/|C|) + acos(R_min/r_max)`.
- Relief provisoire : fBm de bruit de gradient 3D, 6 octaves, gain 0,5, fréquence de base 1,5, amplitude 0,03 R ;
  normales analytiques par sommet. Pas de bruit ridged. Remplacé par la cubemap d'altitude en T1.2.

## Limites

- Relief et table de bornes provisoires (T1.2 : cubemap d'altitude + pyramide min/max).
- Équivalence bit à bit bruit CPU / GPU non testée (tolérance couverte par la marge `SLACK_M` et les bornes).
- `planet.debug_view` écrit `scene.color` : à retirer quand l'éclairage (A3) prendra la main.
- `frame.wgsl` inclus par chemin relatif (`../../render/src/shaders/frame.wgsl`) ; les `.wgsli` composés sont validés
  par un test naga du crate (le validateur du benchmark ne lit que les `.wgsl`).
