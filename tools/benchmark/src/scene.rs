//! Scène de test fixe : compute (dégradé Rgba16Float) puis raster plein écran vers une cible Rgba8Unorm.
//! Reprend la démo T0.2 de `tools/viewer`, sans fenêtre et avec un temps figé.
use std::{cell::Cell, rc::Rc};
use tess_render::{
    GraphBuilder, PassContext, PassKind, RenderFeature, RenderGraph, ResolvedResource, ResourceId,
    TextureDesc,
};

/// Nom de la texture importée qui reçoit l'image finale.
pub const TARGET_NAME: &str = "offscreen-target";
/// Format de la cible hors écran.
pub const TARGET_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// Usage déclaré au graphe pour la cible importée.
pub const TARGET_GRAPH_USAGE: wgpu::TextureUsages = wgpu::TextureUsages::RENDER_ATTACHMENT;

struct SharedResources {
    gradient: Cell<Option<ResourceId>>,
    target: Cell<Option<ResourceId>>,
}

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct GradientParams {
    time_seconds: f32,
    width: u32,
    height: u32,
    padding: u32,
}

struct GradientCompute {
    resources: Rc<SharedResources>,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    uniform: wgpu::Buffer,
    width: u32,
    height: u32,
}

impl GradientCompute {
    fn new(device: &wgpu::Device, resources: Rc<SharedResources>, width: u32, height: u32) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bench-gradient-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bench-gradient-pipeline-layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bench-gradient-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gradient_compute.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("bench-gradient-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bench-gradient-parameters"),
            size: std::mem::size_of::<GradientParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            resources,
            pipeline,
            layout,
            uniform,
            width,
            height,
        }
    }
}

impl RenderFeature for GradientCompute {
    fn name(&self) -> &'static str {
        "gradient-compute"
    }

    fn declare(&self, graph: &mut GraphBuilder) {
        let output = graph.transient_texture(TextureDesc::new(
            self.width,
            self.height,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        ));
        self.resources.gradient.set(Some(output));
        let pass = graph.add_pass(self.name(), PassKind::Compute, false);
        graph.write(pass, output);
    }

    fn execute(&self, context: &mut PassContext<'_, '_>) {
        let output = self.resources.gradient.get().expect("texture déclarée");
        let view = context
            .texture_view(output)
            .expect("texture de sortie résolue");
        let params = GradientParams {
            time_seconds: context.frame.time as f32,
            width: self.width,
            height: self.height,
            padding: 0,
        };
        context
            .queue
            .write_buffer(&self.uniform, 0, bytemuck::bytes_of(&params));
        let bind_group = context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bench-gradient-bind-group"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.uniform.as_entire_binding(),
                    },
                ],
            });
        let mut pass = context
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gradient-compute"),
                timestamp_writes: None,
            });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
    }
}

struct FullscreenRaster {
    resources: Rc<SharedResources>,
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    width: u32,
    height: u32,
}

impl FullscreenRaster {
    fn new(device: &wgpu::Device, resources: Rc<SharedResources>, width: u32, height: u32) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bench-raster-layout"),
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
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bench-raster-pipeline-layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bench-raster-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/present.wgsl").into()),
        });
        let targets = [Some(wgpu::ColorTargetState {
            format: TARGET_FORMAT,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("bench-raster-pipeline"),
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
            resources,
            pipeline,
            layout,
            sampler,
            width,
            height,
        }
    }
}

impl RenderFeature for FullscreenRaster {
    fn name(&self) -> &'static str {
        "fullscreen-raster"
    }

    fn declare(&self, graph: &mut GraphBuilder) {
        let target = graph.import_texture(
            TARGET_NAME,
            TextureDesc::new(self.width, self.height, TARGET_FORMAT, TARGET_GRAPH_USAGE),
        );
        self.resources.target.set(Some(target));
        let gradient = self
            .resources
            .gradient
            .get()
            .expect("compute déclarée avant le raster");
        let pass = graph.add_pass(self.name(), PassKind::Render, false);
        graph.read(pass, gradient);
        graph.write(pass, target);
    }

    fn execute(&self, context: &mut PassContext<'_, '_>) {
        let gradient = self.resources.gradient.get().expect("texture déclarée");
        let target = self.resources.target.get().expect("cible déclarée");
        let source_view = match context.resources.get(gradient.0) {
            Some(ResolvedResource::Texture(view)) => view,
            _ => panic!("texture source résolue"),
        };
        let target_view = match context.resources.get(target.0) {
            Some(ResolvedResource::Texture(view)) => view,
            _ => panic!("cible importée résolue"),
        };
        let bind_group = context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bench-raster-bind-group"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(source_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });
        let attachments = [Some(wgpu::RenderPassColorAttachment {
            view: target_view,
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
                label: Some("fullscreen-raster"),
                color_attachments: &attachments,
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// Construit le graphe de 2 passes de la scène de test.
pub fn build_graph(device: &wgpu::Device, width: u32, height: u32) -> RenderGraph {
    let resources = Rc::new(SharedResources {
        gradient: Cell::new(None),
        target: Cell::new(None),
    });
    let compute = GradientCompute::new(device, resources.clone(), width, height);
    let raster = FullscreenRaster::new(device, resources, width, height);
    RenderGraph::new(vec![Box::new(compute), Box::new(raster)]).expect("graphe de test valide")
}
