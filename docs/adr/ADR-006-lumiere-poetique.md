# ADR-006 — Lumière poétique : le magnifique avant le réaliste

Statut : **accepté** le 2026-12-19 (décision du propriétaire, rédigée par D1/AR2). Amende cahier §1.3 (« on stylise
formes et couleurs, jamais la cohérence de la lumière ») et complète ADR-005.

## Décision du propriétaire
> L'atmosphère doit être considérablement améliorée, avec des couleurs somptueuses autour du globe qui évoluent selon
> la lumière. Le résultat doit être poétique : nous ne cherchons pas forcément un éclairage réaliste, mais avant tout
> magnifique. Pour les levers et couchers de soleil, on peut prendre des libertés artistiques en créant des
> transitions douces et des lumières colorées.

## Conséquences
1. **Base physique + couche artistique.** Les LUTs Hillaire restent la base (cohérence spatiale, perspective aérienne,
   pas de halo plat). Par-dessus, une couche **art-directable** pilotée par l'angle du soleil : rampes de couleurs du
   limbe, bande du terminateur (rose / pêche / or → lilas / violet → bleu profond), teinte de la brume et de
   l'ambiance. Tous les paramètres sont exposés (descripteur et panneau), avec des préréglages.
2. **La conservation d'énergie n'est plus un interdit absolu** pour l'atmosphère et l'ambiance : on peut colorer,
   renforcer, adoucir, tant que le résultat reste cohérent dans l'espace et dans le temps (pas de saut, pas de
   scintillement) et que le HDR + AgX tient les hautes lumières.
3. **Restent interdits** : halo uniforme plat, bandes visibles, terres délavées, ombres noires bouchées, filtre radial
   2D pour les rayons.
4. Le juge reste le propriétaire (gates) ; D2 vérifie le ton à chaque itération.
