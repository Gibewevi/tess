//! Démo du render graph T0.2 : compute (dégradé) puis raster plein écran vers la swapchain.
use std::{cell::Cell, rc::Rc};
use tess_render::{
    DebugPresent, GraphBuilder, PassContext, PassKind, RenderFeature, RenderGraph, ResourceId,
    TextureDesc,
};

struct SharedResources {
    gradient: Cell<Option<ResourceId>>,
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
            label: Some("gradient-compute-layout"),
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
            label: Some("gradient-compute-pipeline-layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gradient-compute-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gradient_compute.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gradient-compute-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let uniform = tess_gpu::create_buffer(
            device,
            "gradient-parameters",
            std::mem::size_of::<GradientParams>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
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
        let output = graph.create_shared(
            "scene.color",
            TextureDesc::new(
                self.width,
                self.height,
                wgpu::TextureFormat::Rgba16Float,
                wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            ),
        );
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
                label: Some("gradient-compute-bind-group"),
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

pub fn build_demo_graph(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    surface_format: wgpu::TextureFormat,
) -> RenderGraph {
    let resources = Rc::new(SharedResources {
        gradient: Cell::new(None),
    });
    let compute = GradientCompute::new(device, resources.clone(), width, height);
    let present = DebugPresent::new(device, width, height, surface_format);
    RenderGraph::new(vec![Box::new(compute), Box::new(present)]).expect("graphe de démo valide")
}
