# R1-001 — Ombres des bâtiments à basse altitude (5–20 km)

- Auteur : R1 (veille), 2026-12-19. Source : revue externe (avis d'un autre modèle) + analyse D1.
- Statut : **trou identifié dans le cahier v3.0** → **RFC-001 obligatoire avant le début de P3** (civilisations).
- Sections concernées : §5 (passes 3–5), §6.5 (ombres), §6.6 (rendu des civilisations, bâtiments 3D < 20 km).

## Problème
Le cahier prévoit les ombres du relief (horizon maps ou ray march écran) et la carte d'ombre des nuages. Rien ne
couvre les **bâtiments 3D instanciés** vus entre 5 et 20 km d'altitude. Les cascades de shadow maps (CSM) visent une
caméra à hauteur d'homme et sont surdimensionnées ici ; le ray march écran ne voit pas ce qui est hors champ.

## Critère d'acceptation proposé pour la RFC
À 5 km d'altitude (scènes S07, S13), l'ombre des bâtiments est **visible, douce et cohérente avec la direction du
soleil**, sans popping au zoom ni scintillement pendant la rotation de la planète, dans le budget de la passe 5
(+0,3 ms max au preset Haut).

## Pistes à départager par prototype (R2)
1. **Shadow map dédiée** (≈ 1024²) centrée sur l'empreinte visible au sol, activée seulement sous ~20 km.
   - Point de vigilance : la planète tourne en continu, donc une mise à jour toutes les 10–20 images fait « nager »
     les ombres. Il faut aligner la projection sur la grille de texels (texel snapping) et répartir la mise à jour par
     tuiles plutôt que geler l'image entière.
2. **Ombre précalculée par tuile** dans le champ d'occupation.
   - Point de vigilance : incompatible avec une précalculation **à la génération**, car les villes naissent et grandissent
     en direct (§6.6). Si on retient cette piste, le précalcul se fait **à chaque modification du champ d'occupation**
     (compute GPU, amorti), et il reste lié à l'heure : il ne peut servir que d'occlusion ambiante ou de base.
3. **Hybride** : occlusion ambiante précalculée à chaque modification (contact, pied des bâtiments) + ombre solaire
   dynamique (piste 1). C'est la piste la plus probable pour le style « maquette miniature ».
4. À évaluer aussi : ombres en ray march dans le champ de hauteur des villes (heightfield), réutilisant le chemin
   des ombres du relief. Pas de nouvelle carte, coût proportionnel à la surface visible.

## Suite
- R2 : prototype comparatif (captures S13 à 5 km + mesures) au début de P3.
- AR2 : rédige RFC-001 avec la décision ; D1 tranche ; DOC1 publie la v3.1 du cahier.
