//! API de capture des images produites par le moteur.
use std::path::Path;

/// Enregistre une image RGBA8 au format PNG.
pub fn save_png(
    path: impl AsRef<Path>,
    width: u32,
    height: u32,
    rgba8: &[u8],
) -> anyhow::Result<()> {
    anyhow::ensure!(
        rgba8.len() == width as usize * height as usize * 4,
        "taille RGBA invalide"
    );
    image::save_buffer_with_format(
        path,
        rgba8,
        width,
        height,
        image::ColorType::Rgba8,
        image::ImageFormat::Png,
    )?;
    Ok(())
}

/// Copie une texture wgpu 8 bits à 4 canaux vers une mémoire CPU RGBA8.
///
/// L'alignement des lignes est supprimé ; les formats BGRA (swapchain Windows typique) sont convertis en RGBA.
/// La texture doit avoir l'usage `COPY_SRC`. Appel bloquant (attend le GPU).
pub fn readback_rgba8(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
) -> anyhow::Result<Vec<u8>> {
    let format = texture.format();
    anyhow::ensure!(
        is_rgba8_like(format),
        "format de texture non pris en charge pour la capture : {format:?}"
    );
    let row_bytes = width
        .checked_mul(4)
        .ok_or_else(|| anyhow::anyhow!("largeur invalide"))?;
    let padded =
        row_bytes.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("capture-readback"),
        size: u64::from(padded) * u64::from(height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("capture-readback"),
    });
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    rx.recv()
        .map_err(|e| anyhow::anyhow!(e.to_string()))?
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    let mapped = slice
        .get_mapped_range()
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    let mut rgba = Vec::with_capacity(row_bytes as usize * height as usize);
    for row in mapped.chunks_exact(padded as usize).take(height as usize) {
        rgba.extend_from_slice(&row[..row_bytes as usize]);
    }
    drop(mapped);
    buffer.unmap();
    if matches!(
        format,
        wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
    ) {
        bgra_to_rgba_in_place(&mut rgba);
    }
    Ok(rgba)
}

fn is_rgba8_like(format: wgpu::TextureFormat) -> bool {
    matches!(
        format,
        wgpu::TextureFormat::Rgba8Unorm
            | wgpu::TextureFormat::Rgba8UnormSrgb
            | wgpu::TextureFormat::Bgra8Unorm
            | wgpu::TextureFormat::Bgra8UnormSrgb
    )
}

/// Échange les canaux rouge et bleu d'une image 8 bits à 4 canaux.
pub fn bgra_to_rgba_in_place(pixels: &mut [u8]) {
    for pixel in pixels.as_chunks_mut::<4>().0 {
        pixel.swap(0, 2);
    }
}

/// Horodatage UTC `AAAAMMJJ-HHMMSS` à partir de secondes Unix (std uniquement, pas de fuseau local).
pub fn utc_timestamp(unix_seconds: u64) -> String {
    let days = (unix_seconds / 86_400) as i64;
    let seconds_of_day = unix_seconds % 86_400;
    let (year, month, day) = civil_from_days(days);
    format!(
        "{year:04}{month:02}{day:02}-{:02}{:02}{:02}",
        seconds_of_day / 3_600,
        (seconds_of_day / 60) % 60,
        seconds_of_day % 60
    )
}

/// Nom de fichier de capture `<AAAAMMJJ-HHMMSS>-seed<seed>.png`.
pub fn capture_file_name(unix_seconds: u64, seed: u64) -> String {
    format!("{}-seed{seed}.png", utc_timestamp(unix_seconds))
}

/// Conversion jours depuis 1970-01-01 → date grégorienne (algorithme de H. Hinnant).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = yoe + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamp_epoch_and_known_dates() {
        assert_eq!(utc_timestamp(0), "19700101-000000");
        // 2000-02-29 12:34:56 UTC
        assert_eq!(utc_timestamp(951_827_696), "20000229-123456");
        // 2026-12-18 23:59:59 UTC
        assert_eq!(utc_timestamp(1_797_638_399), "20261218-235959");
    }

    #[test]
    fn capture_name_contains_seed() {
        assert_eq!(capture_file_name(0, 42), "19700101-000000-seed42.png");
    }

    #[test]
    fn bgra_swizzle() {
        let mut pixels = vec![1, 2, 3, 4, 5, 6, 7, 8];
        bgra_to_rgba_in_place(&mut pixels);
        assert_eq!(pixels, vec![3, 2, 1, 4, 7, 6, 5, 8]);
    }

    #[test]
    fn save_png_rejects_bad_size() {
        let path = std::env::temp_dir().join("tess-capture-bad-size.png");
        assert!(save_png(&path, 2, 2, &[0; 4]).is_err());
    }

    #[test]
    fn save_png_writes_file() {
        let path = std::env::temp_dir().join("tess-capture-test.png");
        save_png(&path, 2, 1, &[255, 0, 0, 255, 0, 255, 0, 255]).unwrap();
        assert!(std::fs::metadata(&path).unwrap().len() > 0);
        let _ = std::fs::remove_file(path);
    }
}
