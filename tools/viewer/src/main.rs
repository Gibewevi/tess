//! Viewer TESS : démo du render graph + overlay egui (réglages, stats, capture PNG).
mod demo;
mod orbit;
mod ui;

use glam::{Mat4, UVec2, Vec2};
use std::{
    path::PathBuf,
    sync::Arc,
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use tess_render::{FrameContext, FrameMetrics, ImportedTexture, RenderGraph, TextureDesc};
use winit::{
    application::ApplicationHandler,
    dpi::PhysicalSize,
    event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent},
    event_loop::{ActiveEventLoop, EventLoop},
    window::{Window, WindowAttributes, WindowId},
};

/// Pixels de défilement fin équivalant à un cran de molette.
const PIXELS_PER_WHEEL_LINE: f64 = 50.0;
const CAPTURE_DIR: &str = "captures";

/// Ressources GPU, recréées ensemble.
struct Gfx {
    gpu: tess_gpu::GpuContext,
    target: tess_gpu::SurfaceTarget,
    graph: RenderGraph,
    timestamps: tess_render::TimestampProfiler,
    egui_renderer: egui_wgpu::Renderer,
    capture_supported: bool,
}

#[derive(Default)]
struct Viewer {
    window: Option<Arc<Window>>,
    gfx: Option<Gfx>,
    egui_ctx: egui::Context,
    egui_state: Option<egui_winit::State>,
    settings: ui::ViewerSettings,
    camera: orbit::OrbitCamera,
    stats: ui::Stats,
    start: Option<Instant>,
    previous_frame: Option<Instant>,
    frame_index: u64,
    prev_view_proj: Option<Mat4>,
    dragging: bool,
    last_cursor: Option<(f64, f64)>,
    capture_requested: bool,
    capture_status: String,
}

/// Ajoute `COPY_SRC` à la swapchain si l'adaptateur le permet (nécessaire au readback de capture).
fn enable_surface_copy(gpu: &tess_gpu::GpuContext, target: &mut tess_gpu::SurfaceTarget) -> bool {
    let caps = target.surface.get_capabilities(&gpu.adapter);
    let supported = caps.usages.contains(wgpu::TextureUsages::COPY_SRC);
    if supported {
        target.config.usage |= wgpu::TextureUsages::COPY_SRC;
    }
    supported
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
                        .with_title("TESS — viewer")
                        .with_inner_size(PhysicalSize::new(2560, 1440)),
                )
                .expect("création fenêtre"),
        );
        match pollster::block_on(tess_gpu::GpuContext::new(window.clone())) {
            Ok((gpu, mut target)) => {
                let size = window.inner_size();
                let capture_supported = enable_surface_copy(&gpu, &mut target);
                if !capture_supported {
                    tracing::warn!("la swapchain ne permet pas COPY_SRC : capture indisponible");
                }
                target.resize(&gpu.device, size.width, size.height);
                let graph = demo::build_demo_graph(
                    &gpu.device,
                    size.width,
                    size.height,
                    target.config.format,
                );
                let timestamps = tess_render::TimestampProfiler::new(&gpu.device, &gpu.queue);
                if !timestamps.is_available() {
                    tracing::warn!("les timestamps GPU ne sont pas disponibles sur cet adaptateur");
                }
                self.stats.timestamps_available = timestamps.is_available();
                let egui_renderer = egui_wgpu::Renderer::new(
                    &gpu.device,
                    target.config.format,
                    egui_wgpu::RendererOptions::default(),
                );
                let max_texture_side = gpu.device.limits().max_texture_dimension_2d as usize;
                self.egui_state = Some(egui_winit::State::new(
                    self.egui_ctx.clone(),
                    egui::ViewportId::ROOT,
                    &window,
                    Some(window.scale_factor() as f32),
                    None,
                    Some(max_texture_side),
                ));
                self.gfx = Some(Gfx {
                    gpu,
                    target,
                    graph,
                    timestamps,
                    egui_renderer,
                    capture_supported,
                });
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
        let Some(window) = self.window.clone() else {
            return;
        };
        if window.id() != id {
            return;
        }
        // egui reçoit l'événement en premier ; la caméra ne voit que ce qu'egui ne consomme pas.
        let egui_consumed = self
            .egui_state
            .as_mut()
            .is_some_and(|state| state.on_window_event(&window, &event).consumed);
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => self.resize(size),
            WindowEvent::RedrawRequested => self.render_frame(),
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } => match state {
                ElementState::Pressed => {
                    self.dragging = !egui_consumed && !self.egui_ctx.is_pointer_over_egui();
                    if self.dragging {
                        self.camera.stop();
                    }
                }
                ElementState::Released => self.dragging = false,
            },
            WindowEvent::CursorMoved { position, .. } => {
                let current = (position.x, position.y);
                if let (true, Some(last)) = (self.dragging, self.last_cursor) {
                    self.camera.drag(current.0 - last.0, current.1 - last.1);
                }
                self.last_cursor = Some(current);
            }
            WindowEvent::CursorLeft { .. } => self.last_cursor = None,
            WindowEvent::MouseWheel { delta, .. }
                if !egui_consumed && !self.egui_ctx.is_pointer_over_egui() =>
            {
                let lines = match delta {
                    MouseScrollDelta::LineDelta(_, y) => f64::from(y),
                    MouseScrollDelta::PixelDelta(pixels) => pixels.y / PIXELS_PER_WHEEL_LINE,
                };
                self.camera.zoom(lines);
            }
            _ => {}
        }
        window.request_redraw();
    }
}

impl Viewer {
    fn resize(&mut self, size: PhysicalSize<u32>) {
        if size.width == 0 || size.height == 0 {
            return;
        }
        if let Some(gfx) = &mut self.gfx {
            gfx.target.resize(&gfx.gpu.device, size.width, size.height);
            gfx.graph = demo::build_demo_graph(
                &gfx.gpu.device,
                size.width,
                size.height,
                gfx.target.config.format,
            );
        }
    }

    fn render_frame(&mut self) {
        let (Some(window), Some(gfx), Some(start)) =
            (self.window.clone(), self.gfx.as_ref(), self.start)
        else {
            return;
        };
        let frame = match gfx.target.acquire() {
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
        let now = Instant::now();
        let dt = self
            .previous_frame
            .replace(now)
            .map(|previous| now.duration_since(previous).as_secs_f32())
            .unwrap_or(0.0);
        self.stats.frame_ms = dt * 1_000.0;

        // Interface egui : met à jour réglages et caméra avant de construire le FrameContext.
        let egui_start = Instant::now();
        let Some(egui_state) = self.egui_state.as_mut() else {
            return;
        };
        let raw_input = egui_state.take_egui_input(&window);
        let mut actions = ui::UiActions::default();
        let mut full_output = self.egui_ctx.run_ui(raw_input, |ui| {
            actions = ui::draw(
                ui,
                &mut self.settings,
                &mut self.camera,
                &self.stats,
                &self.capture_status,
            );
        });
        egui_state.handle_platform_output(&window, full_output.platform_output);
        let paint_jobs = self
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);
        self.stats.egui_cpu_ms = egui_start.elapsed().as_secs_f32() * 1_000.0;
        if actions.capture {
            self.capture_requested = true;
        }
        self.camera.update(f64::from(dt));

        let Some(gfx) = self.gfx.as_mut() else {
            full_output.textures_delta.clear();
            return;
        };
        let width = gfx.target.config.width;
        let height = gfx.target.config.height;
        let camera = self.camera.camera_state();
        let view_proj =
            camera.proj_reverse_z(width as f32 / height.max(1) as f32) * camera.view_rotation();
        let frame_context = FrameContext {
            time: start.elapsed().as_secs_f64(),
            dt,
            frame_index: self.frame_index,
            camera,
            sun: self.settings.sun(),
            exposure: self.settings.exposure(),
            resolution: UVec2::new(width, height),
            quality: self.settings.quality,
            jitter: Vec2::ZERO,
            prev_view_proj: self.prev_view_proj.replace(view_proj).unwrap_or(view_proj),
        };

        let device = &gfx.gpu.device;
        let queue = &gfx.gpu.queue;
        let view = frame.texture.create_view(&Default::default());
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("tess-frame"),
        });
        let timestamp_frame =
            gfx.timestamps
                .begin_frame(device, self.frame_index, gfx.graph.ordered_pass_names());
        let imports = [ImportedTexture {
            name: "surface",
            view: &view,
            desc: TextureDesc::new(
                width,
                height,
                gfx.target.config.format,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            ),
        }];
        gfx.graph.encode(
            device,
            queue,
            &mut encoder,
            &imports,
            &frame_context,
            Some(&timestamp_frame),
        );

        // Passe finale : overlay egui sur la swapchain (hors graphe, non mesurée par les timestamps).
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [width, height],
            pixels_per_point: full_output.pixels_per_point,
        };
        for (id, deltas) in &full_output.textures_delta.set {
            for delta in deltas {
                gfx.egui_renderer.update_texture(device, queue, *id, delta);
            }
        }
        let callback_commands =
            gfx.egui_renderer
                .update_buffers(device, queue, &mut encoder, &paint_jobs, &screen);
        {
            let attachments = [Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })];
            let mut pass = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("egui-overlay"),
                    color_attachments: &attachments,
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                })
                .forget_lifetime();
            gfx.egui_renderer.render(&mut pass, &paint_jobs, &screen);
        }
        if !callback_commands.is_empty() {
            queue.submit(callback_commands);
        }
        let ready = gfx
            .timestamps
            .submit_frame(device, queue, encoder, timestamp_frame);

        if self.capture_requested {
            self.capture_requested = false;
            self.capture_status = if gfx.capture_supported {
                capture_frame(
                    device,
                    queue,
                    &frame.texture,
                    width,
                    height,
                    self.settings.seed,
                )
            } else {
                "Capture indisponible (swapchain sans COPY_SRC)".to_owned()
            };
        }
        queue.present(frame);
        for id in &full_output.textures_delta.free {
            gfx.egui_renderer.free_texture(id);
        }
        // Deltas appliqués : egui exige un `clear` explicite avant destruction.
        full_output.textures_delta.clear();
        self.frame_index += 1;
        for metrics in ready {
            self.update_metrics(metrics);
        }
    }

    fn update_metrics(&mut self, metrics: FrameMetrics) {
        tracing::debug!(
            frame = metrics.frame_index,
            gpu_total_ms = metrics.gpu_total_ms,
            passes = ?metrics.passes,
            "mesures GPU"
        );
        self.stats.last = Some(metrics);
    }

    fn resize_current_surface(&mut self) {
        let Some(window) = &self.window else { return };
        let size = window.inner_size();
        if size.width > 0 && size.height > 0 {
            self.resize(size);
        }
    }

    fn recreate_lost_surface(&mut self) {
        let (Some(window), Some(gfx)) = (&self.window, &mut self.gfx) else {
            return;
        };
        let size = window.inner_size();
        if size.width == 0 || size.height == 0 {
            return;
        }
        match gfx
            .gpu
            .recreate_surface_target(window.clone(), size.width, size.height)
        {
            Ok(mut target) => {
                gfx.capture_supported = enable_surface_copy(&gfx.gpu, &mut target);
                target.resize(&gfx.gpu.device, size.width, size.height);
                gfx.graph = demo::build_demo_graph(
                    &gfx.gpu.device,
                    size.width,
                    size.height,
                    target.config.format,
                );
                gfx.target = target;
            }
            Err(error) => tracing::error!(%error, "recréation de la surface échouée"),
        }
    }
}

/// Lit l'image présentée (bloquant) puis écrit le PNG sur un thread séparé. Retourne un statut pour l'UI.
fn capture_frame(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
    seed: u64,
) -> String {
    let rgba = match tess_capture::readback_rgba8(device, queue, texture, width, height) {
        Ok(rgba) => rgba,
        Err(error) => {
            tracing::error!(%error, "readback de capture échoué");
            return format!("Capture échouée : {error}");
        }
    };
    let unix_seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs());
    let path = PathBuf::from(CAPTURE_DIR).join(tess_capture::capture_file_name(unix_seconds, seed));
    let status = format!("Capture : {}", path.display());
    std::thread::spawn(move || {
        let result = std::fs::create_dir_all(CAPTURE_DIR)
            .map_err(|error| error.to_string())
            .and_then(|()| {
                tess_capture::save_png(&path, width, height, &rgba)
                    .map_err(|error| error.to_string())
            });
        match result {
            Ok(()) => tracing::info!(path = %path.display(), "capture écrite"),
            Err(error) => {
                tracing::error!(%error, path = %path.display(), "écriture de capture échouée")
            }
        }
    });
    status
}

fn main() {
    tess_core::init_logging();
    tess_core::install_crash_handler();
    let event_loop = EventLoop::new().expect("event loop");
    let mut viewer = Viewer {
        // TESS_AUTOCAPTURE=1 : capture la première image présentée, puis le viewer continue.
        capture_requested: std::env::var("TESS_AUTOCAPTURE").is_ok_and(|value| value == "1"),
        ..Default::default()
    };
    event_loop.run_app(&mut viewer).expect("boucle viewer");
}
