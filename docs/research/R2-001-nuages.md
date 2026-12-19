# R2-001 — Nuages volumétriques : prototype « boîte de cumulus » (T1.5)

Auteur : A4 (Nuages & météo). Référent : AR2. Prototype : `prototypes/clouds_box/` (jetable).
Cahier : §1.3 (style), §6.3 (nuages). Captures : `prototypes/clouds_box/out/{sun_front,sun_side,backlit}.png`.

## 1. Ce qui a été fait

Une boîte de 32 × 32 km (base 1,2 km, sommet 3,6 km) vue d'un peu au-dessus (caméra à 6 km), ray marchée en
compute à **¼ des pixels de 2560×1440 (1280×720)**, débruitée, suréchantillonnée puis composée sur un ciel dégradé.
Tout est en compute, HDR linéaire (`Rgba16Float`) jusqu'au tone map final (ACES ajusté, prototype seulement).

| Étape | Choix retenu |
|---|---|
| Bruits (GPU, une fois) | Perlin-Worley 128³ rgba8 (r = Perlin remappé par Worley, gba = FBM de Worley 4/8/16/32 cellules), Worley 32³ (érosion), couverture 512² (cellules de Worley + Perlin). Tous périodiques. Coût : 1,9–2,1 ms (forme), 0,03 ms (détail), 0,3 ms (couverture). |
| Forme | Couverture 2D × profil vertical : **base plate** (rampe 4 % de l'épaisseur) et **sommet en dôme** dont la hauteur suit un champ de distance au cœur de la cellule rendu sphérique (`sqrt(1 − (1 − g)²)`) ; sinon le champ de Worley est conique et donne des « pains de sucre ». Remap de Schneider (`remap(base, 1 − cov, 1)`), érosion de détail faible (0,10), inversée en haut (bosses) et directe en bas (volutes). |
| Gonflement | `smoothstep(0, 0.35, d)` sur la densité finale : intérieur vite opaque, bord en rampe douce → dômes lisibles, bords doux. |
| Éclairage | Beer-Lambert, intégration analytique par pas (Hillaire), double Henyey-Greenstein (g = 0,8 / −0,25, poids 0,7), diffusion multiple par 4 octaves de Wrenninge (a = b = c = 0,5), marche vers le soleil de 6 pas croissants (×1,8, 1,65 km), powder de Schneider dépendant de la vue, ambiance constante dominée par le zénith (ombres bleu/violet), perspective aérienne simple. |
| Ray march | Mode grossier (0,18 km, croissant avec t) sur la couverture 2D + densité sans détail ; à l'entrée, **recul d'un gros pas entier** puis pas fin 20 m croissant avec t ; retour au mode grossier après 2 gros pas vides ; sortie à T < 0,01 ; 320 pas max. |
| Anti-bruit | Jitter IGN (interleaved gradient noise) du départ du rayon et du départ de la marche lumière, puis filtre 3×3 (1-2-1) pondéré par la transmittance en ¼ rés. Suréchantillonnage Catmull-Rom 9 lectures **borné au min/max des 4 voisins** (sinon liserés sombres colorés). Tramage ±½ LSB avant 8 bits. |

## 2. Coûts mesurés (RTX 3090, Vulkan, timestamps, médiane de 80 images après 30 de chauffe)

| Plan | Ray march ¼ (1280×720) | Débruitage ¼ | Composition 2560×1440 | Total | Ray march 1/16 (640×360) |
|---|---|---|---|---|---|
| Soleil de face (¾ avant) | 0,74 ms | 0,04 ms | 0,10 ms | **0,87 ms** | 0,59 ms |
| Soleil de côté | 0,65 ms | 0,03 ms | 0,09 ms | **0,77 ms** | 0,50 ms |
| Contre-jour | 0,68 ms | 0,03 ms | 0,09 ms | **0,80 ms** | 0,52 ms |

Mêmes rayons sans nuages (couverture 0) : 0,08 ms → la marche grossière à vide est négligeable.

**Constat important** : passer de ¼ à 1/16 de résolution ne fait gagner que ~25 % (pas 4×), et réduire la limite
de pas de 320 à 128 ne change rien. Le coût est dominé par la **bande passante mémoire de la texture de forme**
(128³ rgba8 = 8 Mo, plus que les 6 Mo de L2 de la 3090) : à 1/16, les rayons voisins sont plus éloignés et la
cohérence de cache s'effondre. C'est donc la taille et l'organisation des textures de bruit, pas le nombre de
pixels, qui pilote le coût. Budget §6.3 largement tenu (< 1 ms) mais la scène est petite : en vue orbitale avec
des milliers de cellules à l'écran, le coût par rayon touché sera du même ordre et la couverture d'écran plus grande.

## 3. Ce qui a marché / pas marché

- **Marche** : Perlin-Worley + Worley + remap de Schneider donnent du chou-fleur crédible. Le champ « dôme »
  sphérique et la base plate sont ce qui rend les cumulus « mignons » (maquette) plutôt que des patatoïdes.
- **Marche** : ambiance tirée du zénith → ombres bleues de jour, violettes en contre-jour ; jamais grises ni brunes.
  Liseré argenté net en contre-jour grâce au lobe avant + octaves.
- **Marche** : IGN + 3×3 pondéré suffit à une image fixe propre en ¼ rés. sans accumulation temporelle.
- **Piège corrigé** : reculer de 0,6 gros pas à l'entrée et compter le vide en nombre de pas fins faisait
  alterner les modes (ping-pong) et ratait la peau du nuage → trame IGN très visible. Recul d'un pas entier et
  seuil de vide en distance : trame disparue.
- **Piège corrigé** : Catmull-Rom non borné → anneaux sombres colorés au bord des silhouettes.
- **Limite** : soleil strictement dans le dos = nuages plats (c'est physique). Le plan « de face » est donc un
  ¾ avant (soleil derrière-gauche, 30° de hauteur) ; l'angle héros du §1.4 devra éviter le plein dos.
- **Limite** : quelques « miettes » isolées et des flancs encore un peu verticaux sur les grandes cellules ;
  le profil vertical par type (cumulus, stratocumulus, cumulonimbus) du §6.3 n'est pas encore modélisé.
- **Limite** : aucune ombre des nuages au sol, aucune animation, tone map ACES provisoire (P1 : AgX dans post).

## 4. Recommandations pour P3 (`engine/clouds`)

1. **Textures** : stocker la forme en un seul canal précombiné (Perlin-Worley déjà remappé par le FBM bas
   : `R8Unorm` 128³ = 2 Mo, tient en L2) et le détail en `R8Unorm` 32³ ; générer des **mips** et choisir le niveau
   selon la distance et le pas. C'est le premier levier de coût mesuré ici, avant la résolution.
2. **¼ de résolution + damier 4×4 + reprojection** (§6.3) : chaque image ne trace qu'1 pixel sur 16 du tampon ¼
   (≈ 58 k rayons à 1440p) ; les autres sont reprojetés avec la profondeur pondérée par la transmittance (déjà
   calculée ici, `depth_acc / weight_acc`) et bornés par voisinage (clamp de couleur YCoCg). Coût attendu de
   l'ordre de 0,1–0,2 ms, mais **attention** : vu la non-linéarité mesurée (cache), viser un ordre de parcours
   cohérent (le pixel tracé dans chaque tuile 4×4 change selon une séquence de Bayer, la tuile reste groupée).
   Historique invalidé explicitement sur saut de caméra ou de soleil ; jitter IGN décalé par image (déjà
   paramétré par `frame`) pour que l'accumulation remplace le 3×3 (garder le 3×3 sur les pixels désocclus).
3. **Saut d'espace vide** : conserver la marche grossière sur la carte météo 2D seule ; en planétaire, ajouter un
   test coque sphérique et un pas grossier proportionnel à la distance (le pas croissant ici est linéaire en t).
4. **Éclairage** : garder double HG + octaves Wrenninge + powder vue-dépendant ; remplacer l'ambiance constante
   par la SH ciel de A3 et la couleur du soleil par la transmittance atmosphérique (§6.3). La marche lumière à
   6 pas suffit ; une carte d'ombre des nuages (§6.3) pourra servir aussi à l'ombre interne lointaine.
5. **Forme** : garder le champ dôme sphérique dans la carte météo (canal dédié), plus un canal « type » pour les
   profils verticaux. Ajouter le curl noise 2D (§6.3) pour casser les flancs verticaux.
6. **Bruit** : IGN + reprojection suffit, pas besoin de texture de bruit bleu (aucune dépendance ni fichier).

## 5. Reproduire

`cargo run --release -p proto-clouds-box` (≈ 10 s) : écrit les 3 PNG et imprime les temps par passe.
