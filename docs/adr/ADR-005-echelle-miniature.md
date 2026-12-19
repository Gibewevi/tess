# ADR-005 — Échelle miniature : des planètes-jouets, pas des Terres

Statut : **accepté** le 2026-12-19 (décision du propriétaire, rédigée par D1/AR3). Remplace la section « Géométrie »
de `docs/procedural.md` (rayon 6 371 km, exagération ×4) et complète ADR-002.

## Contexte
P1 était parti sur une planète de taille terrestre (rayon 6 371 km, relief ×4). À cette échelle, les montagnes font
~0,5 % du rayon : elles disparaissent depuis l'orbite, et les techniques qui suivent (fBm multi-octaves, échelles
réelles) tirent vers le photoréalisme froid, que le cahier classe parmi les risques (§1.3, tableau des risques).
Le propriétaire a fixé la direction : **« ce sera grossier, plus petit, mais très mignon, avec un éclairage
incroyable, des effets d'atmosphère somptueux, une volumétrie de pointe »**. Son prototype Godot
SandboxOdyssey-3D sert de référence de **ton** (pas de conception) (analyse : `docs/research/R2-003-analyse-sandbox-odyssey.md`).

## Décision
1. **Proportions de jouet, exprimées en fractions du rayon R.** Les amplitudes sont définies en unités de R, jamais
   en mètres « réalistes » : terres émergées ≈ 0,03 R au-dessus de la mer, grands reliefs jusqu'à ≈ 0,06–0,08 R,
   collines ≈ 0,005–0,01 R. Les formes sont **rondes** (aucune arête vive) et lisibles depuis l'orbite.

   **SandboxOdyssey est une référence de ton, pas de conception.** Le propriétaire précise que ce prototype était
   mal conçu (montagnes en dômes isolés, continents en galettes gaussiennes, structure ad hoc) : on n'en recopie ni
   les formules ni l'architecture. On en garde le ressenti : proportions de jouet, rondeur, plages lisibles,
   palette pastel. Le générateur TESS doit être nettement meilleur en conception et en potentiel (voir point 1 bis).

1 bis. **Conception du générateur (base durable, extensible jusqu'à P5)** — pipeline en couches séparées, toutes
   déterministes, toutes en fractions de R, pilotées par `ArtParams` et la famille :
   - **Squelette tectonique simplifié** : quelques plaques (Voronoï sphérique à frontières déformées), plaques
     continentales vs océaniques, mouvement relatif → frontières convergentes / divergentes / transformantes. C'est
     la structure que P5 enrichira (tectonique complète), pas un jetable.
   - **Géographie variée** : masses continentales issues des plaques, plateau continental, baies, péninsules,
     archipels le long des arcs, mers intérieures — et non des taches rondes.
   - **Vraies chaînes de montagnes** le long des frontières convergentes : épine continue avec sommets et cols,
     contreforts, profil transversal **arrondi** (cloche douce, jamais ridged), variation le long de la chaîne ;
     plateaux et bassins en arrière-pays ; dorsales et fosses douces sous l'océan.
   - **Champ de distance signée à la côte** (continu, filtré) : plages en palier, bourrelet clair, effacement des
     reliefs près du rivage, écume (cf. prototype T1.6).
   - **Détail** : collines et vallons à basse fréquence, séparés du signal de forme ; amplitude et pente bornées par
     biome pour que le détail ne casse jamais la silhouette.
   - **Fond marin conçu comme une vraie géographie** : talus continentaux, fosses aux subductions, dorsales aux
     frontières divergentes, plaines abyssales, canyons — arrondis comme le reste. `water_fraction` est un paramètre
     artistique sur **toute la plage 0–1** (décision du propriétaire) : à 0 % la planète est sèche et l'ancien fond marin
     doit être beau et lisible (canyons, crevasses) ; à 100 % c'est une planète océan ; entre les deux, archipels
     (≈ 0,85–0,95) ou mers intérieures (≈ 0,2–0,4). Niveau de la mer par percentile, écart mesuré ≤ ± 2 %.
   - Chaque couche expose ses champs (plaques, distance aux frontières, distance côte, biome) pour l'éclairage, l'eau,
     les nuages (P3), les biomes et les civilisations (P5).

2. **Rayon par défaut : `radius_km = 100`.** La valeur absolue ne change pas le look (tout est relatif à R) ; 100 km
   garde la précision f32 confortable côté GPU et des distances de caméra lisibles. `relief_exaggeration` devient un
   multiplicateur artistique global, **défaut 1,0** (1 = proportions de référence ci-dessus).
3. **Atmosphère proportionnée à la planète** : épaisseur ≈ **0,10–0,15 R**, hauteur d'échelle Rayleigh ≈ 0,01–0,02 R.
   Les coefficients de diffusion sont recalés pour garder une épaisseur optique proche de la Terre :
   `β = β_terre × (H_terre / H)`. La physique (Hillaire 2020, conservation d'énergie) reste intacte : seule l'échelle
   change. Le halo doit rester un **accent pastel**, jamais un voile qui délave la planète.
4. **Bruits : peu d'octaves, basses fréquences, au service des structures ci-dessus.** **Interdits** pour le relief :
   bruit ridged, érosion réaliste visible depuis l'orbite (ravines, deltas), octaves hautes fréquences visibles depuis
   l'orbite. Une érosion **stylisée** (adoucissement, vallées larges et rondes) reste permise si elle arrondit.
5. **Palette pastel saturée** fixée à la main par famille (référence tempérée, sRGB) : eau profonde `#45a2da`, eau
   côtière `#7fe7e0`, sable `#f3dcae`, herbe `#a6dc52`, montagne mauve `#dcb6cc`, neige `#fbf6f8`. Elle est recalibrée
   **après** AgX (contrôle des verts/turquoises et des blancs), pas copiée brute.
6. **Matières** : pas de spéculaire sur le sol (velours mat), ombres teintées bleu-lilas, éclairage enveloppant léger ;
   l'eau garde Fresnel et reflet du soleil (c'est de la lumière, pas de la forme).

## Ce que TESS fait mieux que le prototype
L'ambition se porte entièrement sur la **lumière** : atmosphère physique multi-diffusion, crépuscules, perspective
aérienne, nuages volumétriques en chou-fleur (P3), rayons volumétriques, ombres douces, HDR + AgX. Les formes restent
simples et rondes ; la lumière les rend précieuses. Le cahier reste valable (« mignon, pas cartoon » : ni contour noir,
ni cel-shading, ni aplats).

## Conséquences
- `procedural.md` (section Géométrie) et les tickets T1.1, T1.2, T1.3 sont révisés en conséquence.
- Ticket **T1.0e** (A7) : défauts du descripteur (`radius_km = 100`, `relief_exaggeration = 1.0`, palette pastel,
  `AtmosphereParams` en fractions de R).
- Le zoom « jusqu'à ~5 km d'altitude » de P1 devient « jusqu'à ~0,05 R » (vue rasante au-dessus des prairies).
- ADR-002 inchangé (mètres f64, camera-relative) : il suffit largement à cette échelle.
