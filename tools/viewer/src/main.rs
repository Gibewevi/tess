use std::sync::Arc;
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
    start: Option<std::time::Instant>,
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
                        .with_title("TESS")
                        .with_inner_size(PhysicalSize::new(2560, 1440)),
                )
                .expect("création fenêtre"),
        );
        match pollster::block_on(tess_gpu::GpuContext::new(window.clone())) {
            Ok((gpu, mut target)) => {
                let size = window.inner_size();
                target.resize(&gpu.device, size.width, size.height);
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
        self.start = Some(std::time::Instant::now());
    }
    fn window_event(&mut self, event_loop: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        if self.window.as_ref().is_none_or(|w| w.id() != id) {
            return;
        }
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let (Some(gpu), Some(target)) = (&self.gpu, &mut self.target) {
                    target.resize(&gpu.device, size.width, size.height);
                }
            }
            WindowEvent::RedrawRequested => {
                if let (Some(gpu), Some(target), Some(start)) =
                    (&self.gpu, &self.target, self.start)
                {
                    let phase = start.elapsed().as_secs_f32() * 0.15;
                    let color = wgpu::Color {
                        r: 0.03 + phase.sin().abs() as f64 * 0.04,
                        g: 0.04,
                        b: 0.08,
                        a: 1.0,
                    };
                    match tess_gpu::clear_frame(gpu, target, color) {
                        Ok(()) => {}
                        Err(tess_gpu::SurfaceStatus::Lost | tess_gpu::SurfaceStatus::Outdated) => {
                            let size = self.window.as_ref().unwrap().inner_size();
                            self.target.as_mut().unwrap().resize(
                                &gpu.device,
                                size.width,
                                size.height,
                            );
                        }
                        Err(
                            tess_gpu::SurfaceStatus::Timeout | tess_gpu::SurfaceStatus::Occluded,
                        ) => {}
                        Err(tess_gpu::SurfaceStatus::Validation) => {
                            tracing::error!("validation surface")
                        }
                    }
                }
                if let Some(window) = &self.window {
                    window.request_redraw();
                }
            }
            _ => {}
        }
    }
}

fn main() {
    tess_core::init_logging();
    std::panic::set_hook(Box::new(|info| {
        let _ = std::fs::create_dir_all("crash");
        let path = format!("crash/panic-{}.txt", chrono_placeholder());
        let _ = std::fs::write(path, info.to_string());
    }));
    let event_loop = EventLoop::new().expect("event loop");
    let mut viewer = Viewer::default();
    event_loop.run_app(&mut viewer).expect("boucle viewer");
}
fn chrono_placeholder() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}
