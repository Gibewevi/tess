# tess-gpu

RHI wgpu et gestion du périphérique et de la surface de présentation. Propriétaire : A1 Core/RHI.

## Interfaces

- `GpuContext::new` sélectionne Vulkan ou DX12 via `TESS_BACKEND`, crée l'instance, l'adaptateur, le device et la queue.
- `TIMESTAMP_QUERY` et `TIMESTAMP_QUERY_INSIDE_ENCODERS` sont activées quand l'adaptateur les expose.
- `SurfaceTarget` configure une surface sRGB, la redimensionne et acquiert les images à présenter.
- `GpuContext::recreate_surface_target` recrée la surface après une perte (`SurfaceStatus::Lost`).
- `create_buffer` et `create_texture_2d` fournissent les helpers RHI utilisés par les pools du moteur.
- `clear_frame` reste un helper de diagnostic qui efface puis présente une image.

## Limites

- La configuration choisit le premier format sRGB et le premier mode de présentation pris en charge.
- Les helpers ne couvrent que les buffers non mappés et les textures 2D sans mipmaps ni multisampling ; les cas avancés
  utilisent directement les descripteurs wgpu.
