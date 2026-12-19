# proto-clouds-box (T1.5, prototype jetable)

Champ de cumulus dans une boîte (32 × 32 km, base 1,2 km, sommet 3,6 km), ray marché en compute à ¼ de
résolution de 2560×1440 (1280×720), débruité, suréchantillonné (Catmull-Rom borné) et composé sur un ciel
dégradé simple. Rendu hors écran, aucune fenêtre.

```
cargo run --release -p proto-clouds-box
```

Écrit `out/sun_front.png`, `out/sun_side.png`, `out/backlit.png` et affiche les temps GPU (timestamps, médiane
sur 80 images après 30 de chauffe) des passes ray march, débruitage et composition, à ¼ et à 1/16 de résolution.

- `src/shaders/noise.wgsl` : Perlin-Worley 128³, Worley 32³, couverture 512² (compute, une fois).
- `src/shaders/clouds.wgsl` : un module, trois points d'entrée (liaisons disjointes, dispositions automatiques) :
  `march` (densité, ray march adaptatif, Beer, double HG, powder, octaves), `denoise` (3×3 pondéré par la
  transmittance), `composite` (Catmull-Rom borné, ciel, tone map ACES ajusté, sRGB, tramage). Chaque fichier
  WGSL est autonome pour la validation naga de `tess-benchmark`.

Limites : code de R&D, paramètres en dur dans `make_params`, pas de reprojection temporelle, pas de carte
d'ombre, pas d'intégration au graphe de rendu. Conclusions : `docs/research/R2-001-nuages.md`.
