# Architecture procédurale (AR3) — v1, P1

Statut : accepté par D1 le 2026-12-19. Références : cahier §1.3, §1.4, §3 (déterminisme), §6.1 ; ADR-002 ; ADR-004.

## Déterminisme
- Toute génération = fonction pure de `(seed, PlanetDescriptor, GENERATOR_VERSION)`. `GENERATOR_VERSION: u32` est une
  constante de `engine/planet`, incrémentée à chaque changement qui modifie le résultat.
- Sous-graines par domaine : `sub_seed = xxhash64(seed, b"<domaine>")` via `tess-core` (domaines : `"continents"`,
  `"warp"`, `"detail"`, `"plates"`, `"palette"`…). Jamais de `rand`, jamais d'ordre de parcours dépendant de threads.
- Bruits : implémentation maison (Perlin/simplex 3D sur la sphère unité, gradients tirés de PCG32) **identique en WGSL et
  en Rust** pour les fonctions utilisées par `height_at`. Les tests comparent CPU et GPU sur ≥ 1 000 directions
  (écart ≤ 0,5 m).

## Géométrie
- Cube-sphère normalisée avec la projection à aire quasi égale (« tangent adjusted » : `u' = tan(u·π/4)`), 6 faces
  dans l'ordre wgpu des cubemaps : +X, −X, +Y, −Y, +Z, −Z.
- Quadtree par face, tuiles 65×65 sommets, CDLOD avec morphing ; `TileKey { face, level, x, y }` (ADR-003).
- **Échelle miniature (ADR-005)** : rayon par défaut `radius_km = 100` ; toutes les formes sont exprimées en
  fractions du rayon R (plateau ≈ 0,034 R, collines ≈ 0,008 R, dômes de montagne, îlots ≤ 0,0085 R).
  `ArtParams::relief_exaggeration` = multiplicateur global, défaut 1,0.

## Données générées (P1 : relief v0)
- Cubemap d'altitude `R32Float` 6 × 2048² (preset Haut ; 1024² en Moyen) générée en compute au chargement, en mètres
  au-dessus du rayon nominal. Le détail fin au-delà de la résolution de la cubemap est procédural, à la volée, dans le
  vertex shader (même fonction de bruit, octaves supplémentaires).
- Relief v0 (référence : `docs/research/R2-003-analyse-sandbox-odyssey.md`, à reproduire puis dépasser) :
  1. **Continents en galettes** : direction déformée par domain warping basse fréquence, somme de masses gaussiennes
     espacées + bruit de côte (2 octaves) ; seuil calé pour respecter `water_fraction` (percentile).
  2. **Distance signée à la côte** (champ continu, filtré) : pilote le profil plage basse → falaise douce → plateau,
     l'effacement des collines et des dômes près des côtes, l'écume et le bourrelet clair.
  3. **Collines de prairie** : 1 octave, remappage `clamp(n·1,6+0,1,0,1)^1,5`, amplitude ≈ 0,008 R.
  4. **Montagnes** : grappes de 2–3 dômes `h·(1−q)²·(1+0,6q)` soudés (`max + 0,25·(Σ−max)`), dans les terres profondes.
  5. **Îlots** : disques paraboliques seuls / haricot / chapelet.
  Interdits : bruit ridged, érosion, octaves hautes fréquences visibles depuis l'orbite.
- Couleurs v0 : palette `ArtParams` interpolée par altitude, latitude et pente, mélange doux, micro-variation de teinte
  par bruit. Harmonie de palette et garde-fous de beauté : `engine/beauty` en P3+ ; en P1, palette fixe inspirée de
  l'illustration et de SandboxOdyssey (ADR-005 §5 : pastel saturé, montagnes mauves), recalibrée après AgX.

## Temps de génération
Budget G4 : ≤ 10 s par planète au total. Cible P1 : relief v0 + couleurs ≤ 1 s sur RTX 3090.
