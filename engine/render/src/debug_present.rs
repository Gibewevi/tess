use crate::{GraphBuilder, PassContext, PassKind, RenderFeature, ResourceId, TextureDesc};

/// Passe provisoire de présentation/clamp de `scene.color` vers la swapchain.
pub struct DebugPresent {
    source: std::cell::Cell<Option<ResourceId>>,
    surface: std::cell::Cell<Option<ResourceId>>,
    pipeline: wgpu::RenderPipeline,
    source_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
}

impl DebugPresent {
    pub fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> Self {
        let source_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("debug-present-source-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("debug-present-frame-layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(
                        std::mem::size_of::<crate::FrameUniforms>() as u64,
                    ),
                },
                count: None,
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("debug-present-pipeline-layout"),
            bind_group_layouts: &[Some(&frame_layout), Some(&source_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("debug-present-shader"),
            source: wgpu::ShaderSource::Wgsl(
                format!(
                    "{}\n{}",
                    include_str!("shaders/frame.wgsl"),
                    include_str!("shaders/debug_present.wgsl")
                )
                .into(),
            ),
        });
        let targets = [Some(wgpu::ColorTargetState {
            format,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("debug-present-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &targets,
            }),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor::default());
        Self {
            source: std::cell::Cell::new(None),
            surface: std::cell::Cell::new(None),
            pipeline,
            source_layout,
            sampler,
            width,
            height,
            format,
        }
    }
}

impl RenderFeature for DebugPresent {
    fn name(&self) -> &'static str {
        "debug-present"
    }
    fn declare(&self, graph: &mut GraphBuilder) {
        let source = graph.shared("scene.color");
        let surface = graph.import_texture(
            "surface",
            TextureDesc::new(
                self.width,
                self.height,
                self.format,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            ),
        );
        self.source.set(Some(source));
        self.surface.set(Some(surface));
        let pass = graph.add_pass(self.name(), PassKind::Render, false);
        graph.read(pass, source);
        graph.write(pass, surface);
    }
    fn execute(&self, context: &mut PassContext<'_, '_>) {
        let source_id = self.source.get().expect("source déclarée");
        let surface_id = self.surface.get().expect("surface déclarée");
        let source = match context.resources.get(source_id.0) {
            Some(crate::ResolvedResource::Texture(view)) => *view,
            _ => panic!("source résolue"),
        };
        let surface = match context.resources.get(surface_id.0) {
            Some(crate::ResolvedResource::Texture(view)) => *view,
            _ => panic!("surface résolue"),
        };
        let bind_group = context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("debug-present-source"),
                layout: &self.source_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(source),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });
        let attachments = [Some(wgpu::RenderPassColorAttachment {
            view: surface,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })];
        let mut pass = context
            .encoder
            .begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("debug-present"),
                color_attachments: &attachments,
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, context.frame_uniforms, &[]);
        pass.set_bind_group(1, &bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}
