# ADR-005 — Échelle miniature : des planètes-jouets, pas des Terres

Statut : **accepté** le 2026-12-19 (décision du propriétaire, rédigée par D1/AR3). Remplace la section « Géométrie »
de `docs/procedural.md` (rayon 6 371 km, exagération ×4) et complète ADR-002.

## Contexte
P1 était parti sur une planète de taille terrestre (rayon 6 371 km, relief ×4). À cette échelle, les montagnes font
~0,5 % du rayon : elles disparaissent depuis l'orbite, et les techniques qui suivent (fBm multi-octaves, échelles
réelles) tirent vers le photoréalisme froid, que le cahier classe parmi les risques (§1.3, tableau des risques).
Le propriétaire a fixé la direction : **« ce sera grossier, plus petit, mais très mignon, avec un éclairage
incroyable, des effets d'atmosphère somptueux, une volumétrie de pointe »**. Son prototype Godot
SandboxOdyssey-3D sert de référence de formes (analyse : `docs/research/R2-003-analyse-sandbox-odyssey.md`).

## Décision
1. **Proportions de jouet, exprimées en fractions du rayon R.** Toutes les formes du relief sont définies en
   unités de R, jamais en mètres « réalistes » :
   - plateau continental (terres) : **≈ 0,034 R** au-dessus de la mer (0,028 à 0,036 selon la famille) ;
   - plages en palier : plage basse puis « falaise douce » vers le plateau, pilotées par la distance signée à la côte ;
   - collines de prairie : **≈ 0,008 R**, une octave, effacées près des côtes ;
   - montagnes : grappes de 2–3 **dômes** (`h·(1−q)²·(1+0,6q)`), soudés, jamais de crêtes ;
   - îlots : disques paraboliques ≤ 0,0085 R, seuls, en haricot ou en chapelet.
2. **Rayon par défaut : `radius_km = 100`.** La valeur absolue ne change pas le look (tout est relatif à R) ; 100 km
   garde la précision f32 confortable côté GPU et des distances de caméra lisibles. `relief_exaggeration` devient un
   multiplicateur artistique global, **défaut 1,0** (1 = proportions de référence ci-dessus).
3. **Atmosphère proportionnée à la planète** : épaisseur ≈ **0,10–0,15 R**, hauteur d'échelle Rayleigh ≈ 0,01–0,02 R.
   Les coefficients de diffusion sont recalés pour garder une épaisseur optique proche de la Terre :
   `β = β_terre × (H_terre / H)`. La physique (Hillaire 2020, conservation d'énergie) reste intacte : seule l'échelle
   change. Le halo doit rester un **accent pastel**, jamais un voile qui délave la planète.
4. **Bruits : peu d'octaves, basses fréquences.** Côte : 2 octaves ; collines : 1 octave. **Interdits** pour le relief :
   bruit ridged, érosion hydraulique/thermique, octaves hautes fréquences visibles depuis l'orbite.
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
