//! Initialisation wgpu et gestion de la surface de présentation.
use anyhow::{anyhow, Context, Result};
use std::sync::Arc;
use winit::window::Window;

pub struct GpuContext {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

impl GpuContext {
    pub async fn new(window: Arc<Window>) -> Result<(Self, SurfaceTarget)> {
        let backend = std::env::var("TESS_BACKEND")
            .unwrap_or_default()
            .to_lowercase();
        let backends = match backend.as_str() {
            "vulkan" => wgpu::Backends::VULKAN,
            "dx12" => wgpu::Backends::DX12,
            "" => wgpu::Backends::VULKAN | wgpu::Backends::DX12,
            other => return Err(anyhow!("TESS_BACKEND invalide : {other}")),
        };
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = backends;
        let instance = wgpu::Instance::new(descriptor);
        let surface = instance.create_surface(window.clone())?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                ..Default::default()
            })
            .await
            .context("aucun adaptateur compatible")?;
        let available = adapter.features();
        let features = available
            & (wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("tess-device"),
                required_features: features,
                ..Default::default()
            })
            .await?;
        let info = adapter.get_info();
        tracing::info!(adapter = %info.name, backend = ?info.backend, ?features, "adaptateur wgpu initialisé");
        let context = Self {
            instance,
            adapter,
            device,
            queue,
        };
        let target = context.create_surface_target_from(surface, 1, 1)?;
        Ok((context, target))
    }

    /// Recrée la surface après `SurfaceStatus::Lost` en conservant le device.
    pub fn recreate_surface_target(
        &self,
        window: Arc<Window>,
        width: u32,
        height: u32,
    ) -> Result<SurfaceTarget> {
        let surface = self.instance.create_surface(window)?;
        self.create_surface_target_from(surface, width, height)
    }

    fn create_surface_target_from(
        &self,
        surface: wgpu::Surface<'static>,
        width: u32,
        height: u32,
    ) -> Result<SurfaceTarget> {
        let caps = surface.get_capabilities(&self.adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(wgpu::TextureFormat::is_srgb)
            .or_else(|| caps.formats.first().copied())
            .ok_or_else(|| anyhow!("aucun format de surface"))?;
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: width.max(1),
            height: height.max(1),
            present_mode: caps
                .present_modes
                .first()
                .copied()
                .unwrap_or(wgpu::PresentMode::Fifo),
            alpha_mode: caps
                .alpha_modes
                .first()
                .copied()
                .unwrap_or(wgpu::CompositeAlphaMode::Auto),
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        Ok(SurfaceTarget { surface, config })
    }
}

pub struct SurfaceTarget {
    pub surface: wgpu::Surface<'static>,
    pub config: wgpu::SurfaceConfiguration,
}

/// Crée un buffer RHI non mappé.
pub fn create_buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

/// Crée une texture 2D simple, sans mipmap ni multisampling.
pub fn create_texture_2d(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
}

impl SurfaceTarget {
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        if width > 0 && height > 0 {
            self.config.width = width;
            self.config.height = height;
            self.surface.configure(device, &self.config);
        }
    }
    pub fn acquire(&self) -> wgpu::CurrentSurfaceTexture {
        self.surface.get_current_texture()
    }
}

#[derive(Debug, Clone, Copy)]
pub enum SurfaceStatus {
    Timeout,
    Occluded,
    Outdated,
    Lost,
    Validation,
}

pub fn clear_frame(
    context: &GpuContext,
    target: &SurfaceTarget,
    color: wgpu::Color,
) -> Result<(), SurfaceStatus> {
    let frame = match target.acquire() {
        wgpu::CurrentSurfaceTexture::Success(frame) => frame,
        wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
        wgpu::CurrentSurfaceTexture::Timeout => return Err(SurfaceStatus::Timeout),
        wgpu::CurrentSurfaceTexture::Occluded => return Err(SurfaceStatus::Occluded),
        wgpu::CurrentSurfaceTexture::Outdated => return Err(SurfaceStatus::Outdated),
        wgpu::CurrentSurfaceTexture::Lost => return Err(SurfaceStatus::Lost),
        wgpu::CurrentSurfaceTexture::Validation => return Err(SurfaceStatus::Validation),
    };
    let view = frame.texture.create_view(&Default::default());
    let mut encoder = context
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("clear-frame"),
        });
    {
        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("clear"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(color),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
    }
    context.queue.submit(Some(encoder.finish()));
    context.queue.present(frame);
    Ok(())
}
