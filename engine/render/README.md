# tess-render

Graphe de rendu v0, contexte partagé par image, pool de ressources transitoires et mesures GPU.
Propriétaire : A1 Core/RHI.

## Interfaces

- `FrameContext` suit `contracts_v0.md` et transporte `tess_world::CameraState` et `StarLight`.
- `RenderFeature` déclare ses passes avec `GraphBuilder`, puis les encode avec `PassContext`.
- `GraphBuilder` déclare textures/buffers temporaires, textures importées et ressources partagées nommées avec
  `create_shared` / `shared`. Les références partagées sont résolues à la compilation, sans dépendre de l'ordre des
  features ; un nom inconnu ou dupliqué fait échouer la compilation.
- `RenderGraph::new` compile les dépendances lecture-après-écriture, ordonne les passes, détecte les cycles et élimine
  les passes sans sortie observée. Les passes `side_effect` et les écritures vers une ressource importée sont conservées.
- `RenderGraph::encode` résout les ressources depuis le pool partagé entre images et encode les passes dans l'ordre
  compilé. Les transitions GPU sont suivies par wgpu ; le graphe ne réutilise pas une ressource physique entre deux
  ressources logiques de la même image.
- Le graphe met à jour une fois par image un buffer `FrameUniforms` au groupe 0, avec la déclaration WGSL dans
  `src/shaders/frame.wgsl`. Les passes reçoivent son bind group et son layout via `PassContext`.
- `DebugView` est stocké par le graphe. `DebugPresent` affiche `scene.color` avec clamp vers la swapchain ; les vues
  propres aux features seront raccordées quand elles produiront leurs ressources.
- `TimestampProfiler` résout une paire de queries par passe et lit la frame N-2 de façon asynchrone. Les résultats
  arrivent en `FrameMetrics` avec le nom et le temps GPU de chaque passe.

## Limites

- Le pool prend en charge les textures 2D simples et les buffers ; les allocations d'une image ne sont pas aliasées.
- Les timestamps nécessitent `TIMESTAMP_QUERY` et `TIMESTAMP_QUERY_INSIDE_ENCODERS`. Sans ces capacités, le graphe
  reste exécutable mais ne fournit pas de temps GPU.
- L'API de déclaration reste volontairement minimale : pas de vues partielles, mipmaps, profondeur ni aliasing temporel.
- `FrameUniforms` réserve les paramètres de planète/soleil ; la couleur du soleil est blanche et le rayon planétaire vaut
  zéro jusqu'à l'arrivée des descripteurs et passes dédiées. `DebugPresent` ne fait pas de tone mapping.
