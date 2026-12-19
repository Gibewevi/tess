# tess-post

Post-traitement HDR (T1.4) : exposition automatique par histogramme, mode manuel, tone mapping AgX, écriture de
l'image finale dans la cible de présentation. Propriétaire : A6 Image.

## Interfaces

- `PostProcess::new(device, PostTarget { name, width, height, format }, PostControls)` : `RenderFeature` qui lit
  la ressource partagée `scene.color` (`Rgba16Float`, usage `TEXTURE_BINDING` exigé du producteur) et écrit la
  texture importée `name` (`"surface"` dans le viewer). Cette cible importée **est** `post.output`
  (`docs/rendering.md`) : pas de copie intermédiaire.
- Passes (noms exportés) : `post.histogram` (compute 16×16, histogramme log2 de luminance, 256 classes, atomiques
  en mémoire partagée), `post.exposure` (compute, 1 groupe de 256 : moyenne filtrée par percentiles, EV100,
  adaptation temporelle, remise à zéro de l'histogramme), `post.tonemap` (plein écran : exposition, AgX, encodage).
- Exposition : `FrameContext::exposure`. `Auto { compensation_ev }` : `EV100 = log2(L_moy·100/12,5) − compensation`
  (posemètre réfléchi K = 12,5, moyenne des log2 entre les percentiles bas/haut, classe 0 = pixels sous
  `2^min_log2` ignorés). `Manual { ev100 }` : EV imposé, sans adaptation. Facteur appliqué :
  `H = 1 / (1,2 · 2^EV100)`. Adaptation exponentielle indépendante de la cadence, plus lente à l'assombrissement.
- `PostControls` (clonable, `Arc<Mutex>`) : `settings()/set_settings(PostSettings)` (look AgX `Base`/`Punchy`,
  vitesses d'adaptation, percentiles, plage de l'histogramme) et `readout()` → `ExposureReadout` (EV100, cible,
  luminance moyenne, facteur, pixels comptés), relu du GPU de façon asynchrone (2–3 images de retard).
- AgX : AgX de Troy Sobotka, forme minimale de B. Wrensch (inset, log2 [−12,47 ; +4,03] EV, sigmoïde polynomiale
  degré 6, look ASC-CDL, outset). Sortie encodée affichage (γ 2,2), linéarisée si la cible est `*Srgb`.
- `agx` et `exposure` : références CPU testées, miroirs exacts des shaders.
- Vues de debug : si `FrameUniforms::debug_view != Final`, la passe affiche `scene.color` borné, sans exposition ni
  tone mapping (comportement repris de `DebugPresent`).

## Limites

- `tonemap.wgsl` commence par une copie verbatim de `engine/render/src/shaders/frame.wgsl` (pour la validation naga
  fichier par fichier) ; un test échoue si les deux divergent.
- L'état d'exposition repart de zéro (sans adaptation) à chaque reconstruction du graphe (redimensionnement).
- `FrameUniforms::exposure_ev100` n'est pas l'EV réellement appliqué en mode auto (calculé sur GPU) ; `tess-post` ne
  le lit pas.
- Pas de bloom, TAA, LUT d'étalonnage ni dithering en P1. L'encodage γ 2,2 diffère légèrement de l'OETF sRGB
  matérielle près du noir (≤ 1 niveau sur 255 mesuré).
- Les vues de debug n'affichent encore que `scene.color` ; les ressources des features (G-buffer…) seront
  branchées quand elles existeront.
