# tess-planet

Terrain planétaire : cube-sphère ajustée en tangente, quadtree CDLOD avec morphing, culling horizon + frustum sur
GPU (T1.1) ; générateur de relief en couches ADR-005 §1 bis et cubemap d'altitude générée en compute (T1.2).
Propriétaire : A2 Terrain.

## Échelle (ADR-005)

Planètes-jouets : rayon par défaut `DEFAULT_RADIUS_KM = 100`, lu du `PlanetDescriptor`
(`PlanetSettings::from_descriptor` : `seed`, `radius_km`, `water_fraction`, `mountain_amount`,
`art.relief_exaggeration`, `art.palette`). Tout est relatif à R : distances de LOD, morphing, culling, et le relief
lui-même (le générateur travaille en fractions de R ; altitude en mètres = fraction × R × exagération). Ordres de
grandeur : plaines côtières ~0,01–0,03 R, grandes chaînes 0,06–0,08 R, collines ≤ 0,004 R, plateau continental
0,0035 R, plaine abyssale ~0,03 R. Aucun 6 371 km en dur.

## Interfaces

- `PlanetFeature::new(device, controls)` : `RenderFeature` à 4 passes.
  - `planet.generate` (compute) : ne travaille que si le relief a changé (graine, mer, montagnes, exagération,
    mer plate) ; envoie la grille de structure CPU puis remplit la cubemap d'altitude, les champs de surface et la
    table des bornes. Coût nul les autres images.
  - `planet.lod_select` (compute) : sélection CDLOD en largeur, dispatch indirect par niveau, deux listes de dessin
    indirect (65×65 et 33×33 morphées). Bornes d'altitude : table GPU (niveaux 0–7), fenêtre de texels au-delà.
  - `planet.gbuffer` (raster) : écrit `gbuffer.albedo` (rgb albédo, a occlusion = 1), `gbuffer.normal`
    (xyz normale par pixel, w rugosité 0,9 sol / 0,2 eau), `gbuffer.material` (r id 1 sol / 2 eau, g masque d'eau)
    et `scene.depth` (reverse-Z).
  - `planet.debug_view` (compute) : vues Albedo, Normal, Depth, Altitude, Lod → `scene.color`. **En vue Final elle
    n'écrit rien** : `lighting.deferred` (A3) produit `scene.color`.
- `PlanetSettings` / `PlanetControls` / `SharedPlanetControls` : réglages (graine, rayon, part d'eau, montagnes,
  exagération, palette, mer plate, LOD) ; `PlanetControls::current_terrain()` met en cache le relief CPU ; stats
  (`PlanetStats`, dont `generation: GenerationStats`).
- `ProceduralSurface { terrain, height_scale_m }` : `PlanetSurfaceProvider` (altitude CPU, = GPU à 5·10⁻⁶ R près).
- `terrain` (référence CPU, miroir de `shaders/generate.wgsli`) : `Terrain::generate(TerrainParams)`,
  `height_frac(dir)`, `fields_at(dir) -> SurfaceFields` (altitude, distance signée à la côte, distance à la
  frontière de plaque, soulèvement, humidité, plaque, frontière typée), `Skeleton` (plaques, `boundary_at`).
- `gpu_terrain::TerrainGpu` : ressources et passes compute de génération (utilisable hors `PlanetFeature`, ex. tests).
- `cube`, `lod`, `bounds` : projection, sélection et bornes de tuile CPU (`HeightTable`).

## Générateur (ADR-005 §1 bis)

Fonction pure de (graine, descripteur, `GENERATOR_VERSION = 2`). Deux étages :

1. **Grille de structure CPU** (6 faces × 389² texels, 8 canaux, ~0,4–0,5 s en threads `std::thread::scope`) :
   tout ce qui n'est pas local.
   - Squelette tectonique : 8–13 plaques de Voronoï sphérique déformé (domain warp), regroupées en 2–3 amas
     continentaux ; mouvement = rotation (ω) par plaque ; frontières typées (convergente, divergente,
     transformante) par vitesse relative. Validité des paires de plaques C¹ (produit de smoothsteps sur un
     minimum lissé, support compact) : pas de pli aux jonctions triples.
   - **Altitude absolue, indépendante du niveau de la mer** : hypsométrie (plaine abyssale −0,032 R → talus →
     plate-forme continentale) + chaînes **arrondies** (cloches (1−t²)³, jamais de bruit ridged) le long des
     frontières convergentes (sutures continent-continent, cordillères océan-continent, arcs insulaires), points
     chauds en dômes, rifts doux ; fonds sculptés : dorsales médio-océaniques à vallée axiale ronde, fosses de
     subduction, collines abyssales, canyons gaussiens sur les talus.
   - **Niveau de la mer = percentile `water_fraction` de cette altitude**, sur toute la plage 0–1 : 0 → planète
     sèche (les anciens fonds sont visibles), 1 → planète océan (niveau au-dessus du point le plus haut : aucun
     sommet n'émerge). Part d'eau mesurée = paramètre à ± 0,1 % (test).
   - Distance signée exacte à la côte (segments de marching squares, ± 0,06 R), axe médian adouci loin du rivage.
   - Canaux : côte, altitude − mer (signée), masque océanique, soulèvement, humidité, distance à la frontière,
     plaque, rivières (réservé).
2. **Profil et détail GPU** (`generate.wgsli`, miroir `terrain::shape_height`) : B-spline cubique de la grille,
   bosses arrondies sur les montagnes (`LUMP_*`, masquées par le soulèvement), rampe de plage douce unique
   (`BEACH_*`, `STEP_*`, sans terrasse), relief estompé près de la côte (`RELIEF_FADE`), plateau continental puis
   talus ; collines basse fréquence (`HILL_*`). Cubemap 6 × 2049² R32F (texels aux sommets du niveau 5 : arêtes de
   faces bit-identiques), champs 6 × 1025² Rgba16F.

Couleur (`terrain.wgsli`, par pixel, palette `ArtParams`) : prairie veloutée (vert de la palette légèrement
désaturé et refroidi), plaines sèches blondes selon l'humidité (anciens fonds émergés plus secs), contreforts,
roche lavande et sommets blancs selon le soulèvement et la pente (pas selon l'altitude absolue), calottes
polaires, halo clair doux au rivage ; eau en dégradé continu turquoise → bleu (distance à la côte + profondeur),
écume douce. Sol mat. Normales par différences finies de la cubemap.

Mer plate (`flat_ocean`, défaut) : la surface affichée est `max(h, 0)` en attendant l'océan (A5) ; le fond reste
dans la cubemap et dans `ProceduralSurface`.

## Outils

- `cargo run --release -p tess-planet --example terrain_preview -- <seed> out.ppm [yaw] [pitch] [zoom]` : aperçu CPU
  orthographique ; `<seed> out.ppm map` : carte + frontières de plaques ; `<seed> x view` : cadrage représentatif ;
  `<seed> x land` : part de terres mesurée ; `<seed> out.ppm creases` : carte de courbure (détection de plis) ;
  `TESS_WATER=0.3` fixe la part d'eau.
- `cargo test -p tess-planet gpu_ -- --nocapture` : CPU = GPU sur 1 000 directions et temps de génération
  (ignoré sans GPU ou avec `TESS_SKIP_GPU=1`).

## Limites

- Rivières : non générées ; canal `RIVER` réservé dans la grille (crochet pour un tracé par écoulement sur la grille).
- La grille de structure (≈ 0,23° par texel) limite la finesse des côtes : pas d'îlot de moins de ~0,5 % de R.
- `frame.wgsl` inclus par chemin relatif ; les `.wgsli` composés sont validés par un test naga du crate.
