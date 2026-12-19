# proto-shore (T1.6, prototype jetable)

Rôle : valider l'approche rivage du cahier §6.4 avant P4 (A5 Océans). Pas une API : rien ici n'est importé par le moteur.

## Lancer
`cargo run --release -p proto-shore` → `prototypes/shore/out/shore_top.png`, `shore_top_low_sun.png`,
`shore_grazing.png` (2560×1440) et médianes GPU par passe (timestamps, 64 images après 6 de chauffe).

## Chaîne (tout en compute, `src/shaders/`)
1. `gen` : heightmap 1024² (2 m/texel) de la forme côtière (plage, lagon, tombant).
2. `jfa_init` + 11 × `jfa_step` : champ de distance au rivage (graines au sous-texel sur les passages à zéro, JFA+1).
3. `finalize` (distance signée + bourrelet « biscuit »), `relief` (collines pilotées par la distance floutée),
   `pack` (texture `Rgba16Float` filtrable : h, distance, gradient).
4. `shade` : lancer de rayon sur la heightmap → HDR linéaire (sol, eau, écume) ; `tonemap` : ACES + sRGB + tramage.

## Limites
Scène plane (pas de sphère), ciel stylisé, 1 échantillon/pixel (silhouettes crénelées), écume statique, unités
d'éclairage arbitraires. Voir `docs/research/R2-002-rivage.md`.
