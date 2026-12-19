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
- Rayon par défaut `radius_km = 6371`. Le relief est exagéré pour la lisibilité depuis l'orbite par
  `ArtParams::relief_exaggeration` (défaut 4) : c'est un paramètre artistique, pas physique.

## Données générées (P1 : relief v0)
- Cubemap d'altitude `R32Float` 6 × 2048² (preset Haut ; 1024² en Moyen) générée en compute au chargement, en mètres
  au-dessus du rayon nominal. Le détail fin au-delà de la résolution de la cubemap est procédural, à la volée, dans le
  vertex shader (même fonction de bruit, octaves supplémentaires).
- Relief v0 : fBm + domain warping basse fréquence ; niveau de la mer choisi par **percentile** de l'histogramme
  d'altitude pour respecter `water_fraction` ; stylisation (§6.1 étape 6) : remappage doux (courbe smoothstep réglable),
  arrondi des sommets, bourrelet clair le long des côtes, côtes lissées à grande échelle.
- Couleurs v0 : palette `ArtParams` interpolée par altitude, latitude et pente, mélange doux, micro-variation de teinte
  par bruit. Harmonie de palette et garde-fous de beauté : `engine/beauty` en P3+ ; en P1, palette fixe inspirée de
  l'illustration (vert tendre, plages claires, eaux turquoise).

## Temps de génération
Budget G4 : ≤ 10 s par planète au total. Cible P1 : relief v0 + couleurs ≤ 1 s sur RTX 3090.
