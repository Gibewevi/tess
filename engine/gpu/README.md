# tess-gpu

RHI wgpu : `GpuContext::new` sélectionne Vulkan ou DX12 via `TESS_BACKEND`, crée
l'adaptateur, le device et la queue et active TIMESTAMP_QUERY si disponible.
`SurfaceTarget` configure une surface sRGB et la redimensionne. `clear_frame`
efface puis présente une image. Les helpers génériques de buffers et textures
restent à ajouter.
