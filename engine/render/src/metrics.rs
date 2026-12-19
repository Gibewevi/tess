use std::{cell::Cell, collections::VecDeque, sync::mpsc};

#[derive(Clone, Debug, PartialEq)]
pub struct PassMetrics {
    pub name: &'static str,
    pub gpu_ms: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FrameMetrics {
    pub frame_index: u64,
    pub cpu_ms: f32,
    pub gpu_total_ms: f32,
    pub passes: Vec<PassMetrics>,
}

/// Ressources de timestamps pour une image avant résolution asynchrone.
pub struct TimestampFrame {
    frame_index: u64,
    pass_names: Vec<&'static str>,
    query_set: Option<wgpu::QuerySet>,
    resolve_buffer: Option<wgpu::Buffer>,
    readback_buffer: Option<wgpu::Buffer>,
    cpu_ms: Cell<f32>,
}

impl TimestampFrame {
    pub(crate) fn query_set(&self) -> Option<&wgpu::QuerySet> {
        self.query_set.as_ref()
    }

    pub(crate) fn set_cpu_ms(&self, cpu_ms: f32) {
        self.cpu_ms.set(cpu_ms);
    }
}

struct PendingFrame {
    frame_index: u64,
    pass_names: Vec<&'static str>,
    cpu_ms: f32,
    readback_buffer: wgpu::Buffer,
    map_result: Option<mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
}

/// Résout les queries et mappe les résultats après deux images, sans attente GPU bloquante.
pub struct TimestampProfiler {
    enabled: bool,
    timestamp_period_ns: f32,
    pending: VecDeque<PendingFrame>,
}

impl TimestampProfiler {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let required =
            wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        Self {
            enabled: device.features().contains(required),
            timestamp_period_ns: queue.get_timestamp_period(),
            pending: VecDeque::new(),
        }
    }

    pub fn is_available(&self) -> bool {
        self.enabled
    }

    pub fn begin_frame(
        &self,
        device: &wgpu::Device,
        frame_index: u64,
        pass_names: impl IntoIterator<Item = &'static str>,
    ) -> TimestampFrame {
        let pass_names = pass_names.into_iter().collect::<Vec<_>>();
        if !self.enabled || pass_names.is_empty() {
            return TimestampFrame {
                frame_index,
                pass_names,
                query_set: None,
                resolve_buffer: None,
                readback_buffer: None,
                cpu_ms: Cell::new(0.0),
            };
        }

        let query_count = (pass_names.len() * 2) as u32;
        let byte_size = u64::from(query_count) * u64::from(wgpu::QUERY_SIZE);
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("tess-frame-timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: query_count,
        });
        let resolve_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tess-timestamp-resolve"),
            size: byte_size,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tess-timestamp-readback"),
            size: byte_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        TimestampFrame {
            frame_index,
            pass_names,
            query_set: Some(query_set),
            resolve_buffer: Some(resolve_buffer),
            readback_buffer: Some(readback_buffer),
            cpu_ms: Cell::new(0.0),
        }
    }

    /// Soumet les commandes et déclenche la lecture des résultats de N-2.
    pub fn submit_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut encoder: wgpu::CommandEncoder,
        frame: TimestampFrame,
    ) -> Vec<FrameMetrics> {
        if let (Some(query_set), Some(resolve_buffer), Some(readback_buffer)) = (
            frame.query_set.as_ref(),
            frame.resolve_buffer.as_ref(),
            frame.readback_buffer.as_ref(),
        ) {
            let count = (frame.pass_names.len() * 2) as u32;
            encoder.resolve_query_set(query_set, 0..count, resolve_buffer, 0);
            encoder.copy_buffer_to_buffer(
                resolve_buffer,
                0,
                readback_buffer,
                0,
                u64::from(count) * u64::from(wgpu::QUERY_SIZE),
            );
        }
        queue.submit(Some(encoder.finish()));

        if let (Some(_resolve_buffer), Some(readback_buffer)) =
            (frame.resolve_buffer, frame.readback_buffer)
        {
            self.pending.push_back(PendingFrame {
                frame_index: frame.frame_index,
                pass_names: frame.pass_names,
                cpu_ms: frame.cpu_ms.get(),
                readback_buffer,
                map_result: None,
            });
        }

        let current_frame = self
            .pending
            .back()
            .map(|pending| pending.frame_index)
            .unwrap_or(frame.frame_index);
        for pending in &mut self.pending {
            if pending.map_result.is_none()
                && pending.frame_index.saturating_add(2) <= current_frame
            {
                let (sender, receiver) = mpsc::channel();
                pending
                    .readback_buffer
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |result| {
                        let _ = sender.send(result);
                    });
                pending.map_result = Some(receiver);
            }
        }
        let _ = device.poll(wgpu::PollType::Poll);

        let mut ready = Vec::new();
        while let Some(result) = self
            .pending
            .front()
            .and_then(|pending| pending.map_result.as_ref())
            .map(mpsc::Receiver::try_recv)
        {
            match result {
                Ok(Ok(())) => {
                    let pending = self.pending.pop_front().expect("frame présent");
                    if let Some(metrics) = self.read_metrics(&pending) {
                        ready.push(metrics);
                    }
                }
                Ok(Err(_)) | Err(mpsc::TryRecvError::Disconnected) => {
                    let _ = self.pending.pop_front();
                }
                Err(mpsc::TryRecvError::Empty) => break,
            }
        }
        ready
    }

    fn read_metrics(&self, pending: &PendingFrame) -> Option<FrameMetrics> {
        let mapped = pending.readback_buffer.slice(..).get_mapped_range().ok()?;
        let (timestamp_bytes, _) = mapped.as_chunks::<8>();
        let timestamps = timestamp_bytes
            .iter()
            .map(|bytes| u64::from_le_bytes(*bytes))
            .collect::<Vec<_>>();
        let mut passes = Vec::with_capacity(pending.pass_names.len());
        for (index, name) in pending.pass_names.iter().enumerate() {
            let start = timestamps[index * 2];
            let end = timestamps[index * 2 + 1];
            let gpu_ms =
                end.saturating_sub(start) as f64 * self.timestamp_period_ns as f64 / 1_000_000.0;
            passes.push(PassMetrics {
                name,
                gpu_ms: gpu_ms as f32,
            });
        }
        let gpu_total_ms =
            if let (Some(first), Some(last)) = (timestamps.first(), timestamps.last()) {
                last.saturating_sub(*first) as f64 * self.timestamp_period_ns as f64 / 1_000_000.0
            } else {
                0.0
            } as f32;
        drop(mapped);
        pending.readback_buffer.unmap();
        Some(FrameMetrics {
            frame_index: pending.frame_index,
            cpu_ms: pending.cpu_ms,
            gpu_total_ms,
            passes,
        })
    }
}
