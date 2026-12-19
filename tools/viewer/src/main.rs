use glam::{DQuat, DVec3, Mat4, UVec2, Vec2};
use std::{cell::Cell, rc::Rc, sync::Arc, time::Instant};
use tess_render::{
    ExposureMode, FrameContext, FrameMetrics, GraphBuilder, ImportedTexture, PassContext, PassKind,
    QualityPreset, RenderFeature, RenderGraph, ResourceId, TextureDesc,
};
use tess_world::{CameraState, StarLight};
use winit::{
    application::ApplicationHandler,
    dpi::PhysicalSize,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, EventLoop},
    window::{Window, WindowAttributes, WindowId},
};

#[derive(Default)]
struct Viewer {
    window: Option<Arc<Window>>,
    gpu: Option<tess_gpu::GpuContext>,
    target: Option<tess_gpu::SurfaceTarget>,
    graph: Option<RenderGraph>,
    timestamps: Option<tess_render::TimestampProfiler>,
    start: Option<Instant>,
    previous_frame: Option<Instant>,
    frame_index: u64,
}

impl ApplicationHandler for Viewer {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let window = Arc::new(
            event_loop
                .create_window(
                    WindowAttributes::default()
                        .with_title("TESS — initialisation")
                        .with_inner_size(PhysicalSize::new(2560, 1440)),
                )
                .expect("création fenêtre"),
        );
        match pollster::block_on(tess_gpu::GpuContext::new(window.clone())) {
            Ok((gpu, mut target)) => {
                let size = window.inner_size();
                target.resize(&gpu.device, size.width, size.height);
                self.graph = Some(build_demo_graph(
                    &gpu.device,
                    size.width,
                    size.height,
                    target.config.format,
                ));
                self.timestamps =
                    Some(tess_render::TimestampProfiler::new(&gpu.device, &gpu.queue));
                if !self.timestamps.as_ref().unwrap().is_available() {
                    tracing::warn!("les timestamps GPU ne sont pas disponibles sur cet adaptateur");
                }
                self.gpu = Some(gpu);
                self.target = Some(target);
            }
            Err(error) => {
                tracing::error!(%error, "initialisation GPU échouée");
                event_loop.exit();
                return;
            }
        }
        self.window = Some(window);
        self.start = Some(Instant::now());
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        if self.window.as_ref().is_none_or(|window| window.id() != id) {
            return;
        }
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => self.resize(size),
            WindowEvent::RedrawRequested => self.render_frame(),
            _ => {}
        }
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }
}

impl Viewer {
    fn resize(&mut self, size: PhysicalSize<u32>) {
        if size.width == 0 || size.height == 0 {
            return;
        }
        if let (Some(gpu), Some(target)) = (&self.gpu, &mut self.target) {
            target.resize(&gpu.device, size.width, size.height);
            self.graph = Some(build_demo_graph(
                &gpu.device,
                size.width,
                size.height,
                target.config.format,
            ));
        }
    }

    fn render_frame(&mut self) {
        let (Some(gpu), Some(target), Some(graph), Some(timestamps), Some(start)) = (
            self.gpu.as_ref(),
            self.target.as_ref(),
            self.graph.as_mut(),
            self.timestamps.as_mut(),
            self.start,
        ) else {
            return;
        };
        let frame = match target.acquire() {
            wgpu::CurrentSurfaceTexture::Success(frame)
            | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => return,
            wgpu::CurrentSurfaceTexture::Outdated => {
                self.resize_current_surface();
                return;
            }
            wgpu::CurrentSurfaceTexture::Lost => {
                self.recreate_lost_surface();
                return;
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                tracing::error!("échec de validation de la surface");
                return;
            }
        };
        let view = frame.texture.create_view(&Default::default());
        let now = Instant::now();
        let dt = self
            .previous_frame
            .replace(now)
            .map(|previous| now.duration_since(previous).as_secs_f32())
            .unwrap_or(0.0);
        let width = target.config.width;
        let height = target.config.height;
        let frame_context = FrameContext {
            time: start.elapsed().as_secs_f64(),
            dt,
            frame_index: self.frame_index,
            camera: CameraState {
                position: DVec3::ZERO,
                orientation: DQuat::IDENTITY,
                fov_y_rad: 1.0,
                near_m: 0.1,
            },
            sun: StarLight {
                direction: DVec3::Y,
                illuminance_lux: 100_000.0,
                temperature_k: 5_778.0,
            },
            exposure: ExposureMode::Manual { ev100: 0.0 },
            resolution: UVec2::new(width, height),
            quality: QualityPreset::High,
            jitter: Vec2::ZERO,
            prev_view_proj: Mat4::IDENTITY,
        };
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tess-frame"),
            });
        let timestamp_frame =
            timestamps.begin_frame(&gpu.device, self.frame_index, graph.ordered_pass_names());
        let imports = [ImportedTexture {
            name: "surface",
            view: &view,
            desc: TextureDesc::new(
                width,
                height,
                target.config.format,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            ),
        }];
        graph.encode(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &imports,
            &frame_context,
            Some(&timestamp_frame),
        );
        let ready = timestamps.submit_frame(&gpu.device, &gpu.queue, encoder, timestamp_frame);
        gpu.queue.present(frame);
        self.frame_index += 1;
        for metrics in ready {
            self.update_metrics(metrics);
        }
    }

    fn update_metrics(&mut self, metrics: FrameMetrics) {
        tracing::info!(
            frame = metrics.frame_index,
            gpu_total_ms = metrics.gpu_total_ms,
            passes = ?metrics.passes,
            "mesures GPU"
        );
        if let Some(window) = &self.window {
            let passes = metrics
                .passes
                .iter()
                .map(|pass| format!("{} {:.3} ms", pass.name, pass.gpu_ms))
                .collect::<Vec<_>>()
                .join(" | ");
            window.set_title(&format!(
                "TESS | total {:.3} ms | {}",
                metrics.gpu_total_ms, passes
            ));
        }
    }

    fn resize_current_surface(&mut self) {
        let Some(window) = &self.window else { return };
        let size = window.inner_size();
        if size.width > 0 && size.height > 0 {
            self.resize(size);
        }
    }

    fn recreate_lost_surface(&mut self) {
        let (Some(window), Some(gpu)) = (&self.window, &self.gpu) else {
            return;
        };
        let size = window.inner_size();
        if size.width == 0 || size.height == 0 {
            return;
        }
        match gpu.recreate_surface_target(window.clone(), size.width, size.height) {
            Ok(target) => {
                self.graph = Some(build_demo_graph(
                    &gpu.device,
                    size.width,
                    size.height,
                    target.config.format,
                ));
                self.target = Some(target);
            }
            Err(error) => tracing::error!(%error, "recréation de la surface échouée"),
        }
    }
}

struct SharedResources {
    gradient: Cell<Option<ResourceId>>,
    surface: Cell<Option<ResourceId>>,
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

struct PresentRaster {
    resources: Rc<SharedResources>,
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
}

impl PresentRaster {
    fn new(
        device: &wgpu::Device,
        resources: Rc<SharedResources>,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("present-raster-layout"),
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
            label: Some("present-raster-pipeline-layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("present-raster-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/present.wgsl").into()),
        });
        let targets = [Some(wgpu::ColorTargetState {
            format,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("present-raster-pipeline"),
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
            format,
        }
    }
}

impl RenderFeature for PresentRaster {
    fn name(&self) -> &'static str {
        "fullscreen-present"
    }

    fn declare(&self, graph: &mut GraphBuilder) {
        let surface = graph.import_texture(
            "surface",
            TextureDesc::new(
                self.width,
                self.height,
                self.format,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            ),
        );
        self.resources.surface.set(Some(surface));
        let gradient = self
            .resources
            .gradient
            .get()
            .expect("compute déclarée avant le raster");
        let pass = graph.add_pass(self.name(), PassKind::Render, false);
        graph.read(pass, gradient);
        graph.write(pass, surface);
    }

    fn execute(&self, context: &mut PassContext<'_, '_>) {
        let gradient = self.resources.gradient.get().expect("texture déclarée");
        let surface = self.resources.surface.get().expect("surface déclarée");
        let source_view = match context.resources.get(gradient.0) {
            Some(tess_render::ResolvedResource::Texture(view)) => view,
            _ => panic!("texture source résolue"),
        };
        let surface_view = match context.resources.get(surface.0) {
            Some(tess_render::ResolvedResource::Texture(view)) => view,
            _ => panic!("surface importée résolue"),
        };
        let bind_group = context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("present-raster-bind-group"),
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
            view: surface_view,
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
                label: Some("fullscreen-present"),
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

fn build_demo_graph(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    surface_format: wgpu::TextureFormat,
) -> RenderGraph {
    let resources = Rc::new(SharedResources {
        gradient: Cell::new(None),
        surface: Cell::new(None),
    });
    let compute = GradientCompute::new(device, resources.clone(), width, height);
    let raster = PresentRaster::new(device, resources, width, height, surface_format);
    RenderGraph::new(vec![Box::new(compute), Box::new(raster)]).expect("graphe de démo valide")
}

fn main() {
    tess_core::init_logging();
    tess_core::install_crash_handler();
    let event_loop = EventLoop::new().expect("event loop");
    let mut viewer = Viewer::default();
    event_loop.run_app(&mut viewer).expect("boucle viewer");
}
