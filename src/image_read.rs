//! Raster image detection, MIME validation, dimension sniffing, and blob registration hooks
//! for multimodal `read_file` responses (`ContentBlock::ImageRef`).

use std::sync::Arc;

use oms_contracts::BlobRef;
use oms_provider_support::media::{
    AllowedImageMime, MAX_INLINE_IMAGE_BYTES, validate_image_media_type,
};
use oms_sdk::SdkError;

/// Default maximum raster image size loaded by `read_file` (5 MiB).
///
/// Configurable up to [`oms_provider_support::media::MAX_INLINE_IMAGE_BYTES`] (20 MiB).
pub const DEFAULT_MAX_IMAGE_READ_BYTES: usize = 5 * 1024 * 1024;

/// Optional host callback invoked when `read_file` loads a raster image and emits a
/// [`oms_contracts::ContentBlock::ImageRef`], allowing the host/session store to persist
/// the raw bytes under `blob_ref` for downstream provider resolution.
///
/// Arguments: `(blob_ref, canonical_media_type, raw_image_bytes)`.
pub type ImageBlobRecorder =
    Arc<dyn Fn(&BlobRef, &str, &[u8]) -> Result<(), SdkError> + Send + Sync>;

/// Pixel dimensions sniffed from a raster image header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageDimensions {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
}

/// Clamp caller-configured max image bytes into `[1, MAX_INLINE_IMAGE_BYTES]`.
pub(crate) const fn clamp_max_image_bytes(requested: usize) -> usize {
    if requested == 0 {
        1
    } else if requested > MAX_INLINE_IMAGE_BYTES {
        MAX_INLINE_IMAGE_BYTES
    } else {
        requested
    }
}

/// Returns `true` when `path` carries a supported raster image filename extension
/// (`.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`).
pub(crate) fn has_image_extension(path: &str) -> bool {
    extension_mime(path).is_some()
}

/// Expected MIME type implied by a path's extension, if it is a supported raster image type.
fn extension_mime(path: &str) -> Option<AllowedImageMime> {
    let file_name = path.rsplit('/').next().unwrap_or(path);
    let (stem, ext) = file_name.rsplit_once('.')?;
    if stem.is_empty() {
        return None;
    }
    if ext.eq_ignore_ascii_case("png") {
        Some(AllowedImageMime::Png)
    } else if ext.eq_ignore_ascii_case("jpg") || ext.eq_ignore_ascii_case("jpeg") {
        Some(AllowedImageMime::Jpeg)
    } else if ext.eq_ignore_ascii_case("webp") {
        Some(AllowedImageMime::Webp)
    } else if ext.eq_ignore_ascii_case("gif") {
        Some(AllowedImageMime::Gif)
    } else {
        None
    }
}

/// Detect canonical raster image MIME strictly from full file magic headers.
///
/// Uses full canonical magic sequences (`\x89PNG\r\n\x1a\n`, `FF D8 FF`, `RIFF....WEBP`,
/// `GIF87a`/`GIF89a`) and validates the result through [`validate_image_media_type`].
pub fn sniff_raster_image_mime(bytes: &[u8]) -> Option<AllowedImageMime> {
    let candidate = if bytes.starts_with(&[0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]) {
        "image/png"
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        "image/jpeg"
    } else if bytes.len() >= 12
        && bytes.get(..4) == Some(b"RIFF".as_slice())
        && bytes.get(8..12) == Some(b"WEBP".as_slice())
    {
        "image/webp"
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        "image/gif"
    } else {
        return None;
    };

    validate_image_media_type(candidate).ok()
}

/// Best-effort pixel dimension extraction for PNG, GIF, WebP (VP8X/VP8/VP8L), and JPEG headers.
pub fn sniff_image_dimensions(bytes: &[u8], mime: AllowedImageMime) -> Option<ImageDimensions> {
    match mime {
        AllowedImageMime::Png => sniff_png_dimensions(bytes),
        AllowedImageMime::Gif => sniff_gif_dimensions(bytes),
        AllowedImageMime::Webp => sniff_webp_dimensions(bytes),
        AllowedImageMime::Jpeg => sniff_jpeg_dimensions(bytes),
    }
}

fn sniff_png_dimensions(bytes: &[u8]) -> Option<ImageDimensions> {
    // Signature (8) + IHDR length (4) + "IHDR" (4) + width (4) + height (4) = 24 bytes.
    if bytes.get(12..16) != Some(b"IHDR".as_slice()) {
        return None;
    }
    let width = u32::from_be_bytes(bytes.get(16..20)?.try_into().ok()?);
    let height = u32::from_be_bytes(bytes.get(20..24)?.try_into().ok()?);
    (width > 0 && height > 0).then_some(ImageDimensions { width, height })
}

fn sniff_gif_dimensions(bytes: &[u8]) -> Option<ImageDimensions> {
    let width = u32::from(u16::from_le_bytes(bytes.get(6..8)?.try_into().ok()?));
    let height = u32::from(u16::from_le_bytes(bytes.get(8..10)?.try_into().ok()?));
    (width > 0 && height > 0).then_some(ImageDimensions { width, height })
}

fn sniff_webp_dimensions(bytes: &[u8]) -> Option<ImageDimensions> {
    let chunk = bytes.get(12..16)?;
    if chunk == b"VP8X" {
        let w0 = u32::from(*bytes.get(24)?);
        let w1 = u32::from(*bytes.get(25)?);
        let w2 = u32::from(*bytes.get(26)?);
        let h0 = u32::from(*bytes.get(27)?);
        let h1 = u32::from(*bytes.get(28)?);
        let h2 = u32::from(*bytes.get(29)?);
        let width = (w0 | (w1 << 8) | (w2 << 16)).saturating_add(1);
        let height = (h0 | (h1 << 8) | (h2 << 16)).saturating_add(1);
        return Some(ImageDimensions { width, height });
    }
    if chunk == b"VP8 " && bytes.get(23..26) == Some([0x9D, 0x01, 0x2A].as_slice()) {
        let width = u32::from(u16::from_le_bytes(bytes.get(26..28)?.try_into().ok()?) & 0x3FFF);
        let height = u32::from(u16::from_le_bytes(bytes.get(28..30)?.try_into().ok()?) & 0x3FFF);
        return (width > 0 && height > 0).then_some(ImageDimensions { width, height });
    }
    if chunk == b"VP8L" && bytes.get(20) == Some(&0x2F) {
        let packed = u32::from_le_bytes(bytes.get(21..25)?.try_into().ok()?);
        let width = (packed & 0x3FFF).saturating_add(1);
        let height = ((packed >> 14) & 0x3FFF).saturating_add(1);
        return Some(ImageDimensions { width, height });
    }
    None
}

fn sniff_jpeg_dimensions(bytes: &[u8]) -> Option<ImageDimensions> {
    let mut cursor: usize = 2;
    let max_scan = bytes.len().min(64 * 1024);
    while cursor.saturating_add(4) <= max_scan {
        if *bytes.get(cursor)? != 0xFF {
            return None;
        }
        while cursor < max_scan && *bytes.get(cursor)? == 0xFF {
            cursor = cursor.saturating_add(1);
        }
        let marker = *bytes.get(cursor)?;
        cursor = cursor.saturating_add(1);
        // Standalone markers without length payload (SOI, EOI, RST0..7, TEM).
        if matches!(marker, 0x01 | 0xD0..=0xD9) {
            continue;
        }
        let seg_len = usize::from(u16::from_be_bytes(
            bytes
                .get(cursor..cursor.saturating_add(2))?
                .try_into()
                .ok()?,
        ));
        if seg_len < 2 {
            return None;
        }
        // SOF0..SOF3, SOF5..SOF7, SOF9..SOF11, SOF13..SOF15 carry height/width.
        let is_sof = matches!(
            marker,
            0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF
        );
        if is_sof {
            let height = u32::from(u16::from_be_bytes(
                bytes
                    .get(cursor.saturating_add(3)..cursor.saturating_add(5))?
                    .try_into()
                    .ok()?,
            ));
            let width = u32::from(u16::from_be_bytes(
                bytes
                    .get(cursor.saturating_add(5)..cursor.saturating_add(7))?
                    .try_into()
                    .ok()?,
            ));
            return (width > 0 && height > 0).then_some(ImageDimensions { width, height });
        }
        cursor = cursor.checked_add(seg_len)?;
    }
    None
}
