# R2-002 — Rivage : champ de distance, absorption, écume (prototype T1.6)

- Auteur : A5 Océans, 2026-12-18. Référent : AR2. Prototype : `prototypes/shore/` (jetable).
- Sections du cahier : §6.4 (océans et rivages), §1.1 (liseré « biscuit »), §1.3 (style).
- Captures : `prototypes/shore/out/shore_top.png` (vue de dessus, soleil 40°), `shore_top_low_sun.png` (dessus,
  soleil 9°), `shore_grazing.png` (vue oblique basse, soleil rasant 13°, reflet solaire). 2560×1440, RTX 3090, Vulkan.

## Approche retenue
1. **Heightmap** 1024² à 2 m/texel (île de ~1,4 km, formes basses fréquences avec déformation de domaine). La forme
   côtière seule (plage, lagon ~2,6 m, tombant à ~60 m) est générée avant le champ de distance.
2. **Champ de distance au rivage par jump flooding (JFA+1)** sur GPU :
   - graines = passages à zéro de la heightmap, **positionnés au sous-texel** par interpolation linéaire sur les arêtes
     vers les 4 voisins (pas au centre des texels : sinon la distance est en escalier et l'écume « crénelée ») ;
   - 10 passes de pas 512 → 1 puis une passe de pas 1 supplémentaire (corrige la plupart des erreurs du JFA) ;
   - distance signée (> 0 en mer, < 0 à terre), stockée avec h et le gradient dans une texture `Rgba16Float`
     filtrable (filtrage bilinéaire matériel au shading).
3. **Usages du champ de distance** (c'est lui qui rend la côte « dessinée » sans contour) :
   - écume : bande principale de 2 à ~10–24 m (largeur selon la pente du fond), bandes secondaires parallèles à la
     côte (`cos` de la distance, phase perturbée par un bruit monde), écume de récif selon pente × faible profondeur ;
   - terre : sable mouillé (0–8 m), bourrelet clair « biscuit » (+1,4 m vers 12 m, nul au trait de côte), plage dont la
     largeur dépend du bruit et de la pente côtière, puis herbe ;
   - **relief intérieur piloté par la distance** : rampe 10 → 210 m multipliée par des dômes ronds. Garantit une côte
     douce sans falaise, quelle que soit la forme.
4. **Eau** : Fresnel Schlick (F0 = 0,02), reflet GGX dont la rugosité croît avec l'empreinte du pixel, réfraction avec
   une itération de parallaxe vers le fond, absorption par extinction spectrale (σ = 0,46 / 0,085 / 0,052 m⁻¹) sur
   le trajet de vue et sur le trajet soleil → fond, diffusion de colonne (bleu profond) + lueur turquoise de faible
   fond + terme de contre-jour (sous-surface approchée). Le turquoise n'est pas peint : il **émerge** du sable clair
   vu à travers 0,5–3 m d'eau qui absorbe le rouge.

## Transition plage/eau sans liseré lumineux
Ce qui crée un liseré systématique, et ce qui l'a supprimé dans le prototype :
- **Fresnel et reflet solaire au contact** : multipliés par `smoothstep(0, 0,35 m, profondeur)`. Sans cela, la mince
  pellicule d'eau reflète le ciel et dessine une ligne claire tout autour de l'île.
- **Écume collée au trait de côte** : elle commence à 2 m du rivage (rampe 2 → 6 m) et reste cassée par le bruit ;
  jamais une ligne continue.
- **Albédo commun** (`SHORE_WET`) pour le sable mouillé émergé et le fond sous 0 cm d'eau : pas de saut de couleur au
  passage terre → eau.
- **Pente du fond douce au rivage** (~2 m de fond atteints vers 60 m du bord) : le dégradé sable mouillé → turquoise clair →
  turquoise s'étale sur plusieurs pixels au lieu de sauter.
- Mesure (profil de luminance à travers la côte, vue de dessus) : la seule pointe est un flocon d'écume (non
  systématique) ; sable sec ≈ 200, sable mouillé ≈ 182, eau 134 → 170, pas de pic au trait de côte.

## Pièges rencontrés (à retenir pour P4)
- **Axe médian** : la distance du JFA n'est que C0 sur l'axe médian (là où le rivage le plus proche change). Toute
  fonction de la distance qui varie encore à cet endroit crée des **plis droits visibles** dans l'éclairage. Solution
  du prototype : flouter la distance (gaussienne ~50 m) avant de piloter le relief, et saturer les rampes avant l'axe.
  Les usages près du rivage (écume, plage) ne sont pas concernés.
- **Lancer de rayon au trait de côte** : un pas qui saute le contact sol/eau fait shader de la terre comme de l'eau →
  liseré crénelé. Corrigé en testant la terre sous le point d'entrée dans l'eau. En raster (P4), le même piège existe
  sous forme de désaccord entre le maillage terrain et le plan d'eau : l'eau doit lire la profondeur
  (`scene.depth`/heightmap) et non un masque binaire.
- **Bruit d'écume haute fréquence** : à 1 m/pixel, une octave de 2 m produit un pointillé (« bruit visible », interdit
  §1.3). Les fbm d'écume et de rides éteignent les octaves plus fines que l'empreinte du pixel (`fbm_filtered`).
- **Collines près de la côte** : des dômes non masqués par la distance donnent des faces nord raides qui, à l'ombre,
  ressemblent à des trous noirs. Le masque par distance règle le problème.

## Coût mesuré (RTX 3090, Vulkan, 2560×1440, médiane de 64 images)
| Passe | ms |
|---|---|
| heightmap 1024² | 0,10 |
| JFA (init + 11 passes) 1024² | 0,44 |
| distance signée + relief (flou 9×9) + pack | 0,16 |
| shading complet (lancer de rayon terrain + ombres douces + eau + écume) | 1,44 – 1,63 |
| tone mapping | 0,04 |

- Le champ de distance coûte **~0,6 ms pour 1 M texels**, mais il n'a **pas** à être recalculé chaque image : il
  dépend seulement du relief, donc il se calcule à la génération (ou à la modification) d'une tuile.
- Le shading inclut le lancer de rayon du terrain et ses ombres, qui n'existeront pas sous cette forme en P4
  (raster CDLOD + éclairage différé). Estimation de la part eau + écume : < 0,5 ms plein écran (une dizaine de fbm
  filtrés et 3 lectures de texture par pixel), à confirmer dans la vraie passe.

## Recommandations pour P4 (engine/ocean)
1. **Distance au rivage par tuile, à la génération** : JFA en compute dans l'espace de la face du cube de chaque tuile
   CDLOD, avec une **bordure** (apron) d'au moins la portée utile (~300 m au niveau le plus fin, plus aux niveaux
   grossiers) pour éviter les coutures entre tuiles. Stocker `r16float` (distance signée, mètres, saturée) à côté de
   la heightmap de tuile ; JFA+1 et graines au sous-texel obligatoires.
2. **Portée variable selon le LOD** : à l'orbite seule une bande de ~1–2 km compte (turquoise + liseré) ; au sol,
   quelques centaines de mètres. Saturer la distance à cette portée simplifie le JFA (moins de passes).
3. **Écume** : garder le principe « bandes fonctions de la distance × bruit monde filtré » ; pour l'animation demandée
   par §6.4, faire défiler la **phase** des bandes vers la côte (`dist + vitesse × t`) plutôt que le bruit : l'écume
   reste stable dans l'espace et ne scintille pas. Atténuer par l'empreinte du pixel à l'orbite.
4. **Contact** : reprendre tels quels l'extinction du Fresnel/glint sur les 35 premiers cm, l'albédo commun sable
   mouillé/fond et l'absence d'écume sur les 2 premiers mètres. Le masque d'eau du G-buffer (`gbuffer.material.g`)
   devrait être une **profondeur** (ou un coefficient continu), pas un booléen.
5. **Biscuit** : le bourrelet et la plage claire relèvent du terrain (A2) mais dépendent du même champ ; demander à A2
   de lire la distance de tuile plutôt que de la recalculer (ressource partagée à déclarer dans `docs/rendering.md`).
6. **Relief piloté par la distance** : proposer à A2 la rampe « distance floutée × relief » ; elle garantit les côtes
   douces du §1.3 sans retoucher les générateurs.
7. Absorption : garder σ spectral par planète (paramètre de descripteur) ; il fixe à lui seul la teinte des lagons.

## Limites du prototype
Scène plane, ciel stylisé (placeholder de l'atmosphère A3), éclairage en unités arbitraires (pas encore les lux du
contrat AR2), 1 échantillon par pixel (silhouettes crénelées en vue oblique), écume et rides statiques, pas de
caustiques animées ni de vagues de Gerstner, pas d'ombre de l'île sur la colonne d'eau au-delà de l'ombre de surface.
