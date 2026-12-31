// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Common multimodal wire image parser shared across `/v1/chat/completions`, `/v1/messages`,
//! and `/v1/responses` (`#![forbid(unsafe_code)]`, `0` external crates):
//! - Supports `data:image/{png,jpeg,jpg,bmp,ppm,x-ms-bmp,x-portable-pixmap};base64,...`
//! - Supports `sensory://<slot>` reading CRC32C-verified RGB24 frames from `DHSENS02`
//!   [`daehand::MultiSlotSensoryRing`] (`daehan_slab::sensory_multi_ring`)
//! - Fails closed (`HTTP 400`) on remote `http(s)://` URLs, unsupported MIME types,
//!   engaged sensory kill-switch, or text-only models (`!supports_vision`).

use std::path::Path;

use daehan_contract::OpenAiErrorCode;
use daehan_core::{decode_base64, JsonValue, RgbImage};
use daehan_slab::parse_sensory_uri;
use daehand::MultiSlotSensoryRing;

/// Self-contained fail-closed multimodal wire image decode error (`HTTP 400` class).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WireImageError {
    pub code: OpenAiErrorCode,
    pub http_status: u16,
    pub message: String,
}

impl WireImageError {
    #[must_use]
    pub fn new(code: OpenAiErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            http_status: code.http_status(),
            message: message.into(),
        }
    }
}

/// Canonical Qwen3.6 vision placeholder tokens inserted into message text per image.
pub const VISION_PLACEHOLDER: &str = "<|vision_start|><|image_pad|><|vision_end|>";
/// Hard Fail-Closed maximum decoded images permitted in a single HTTP inference request.
pub const MAX_IMAGES_PER_REQUEST: usize = 8;
/// Hard Fail-Closed HTTP body ceiling for multimodal requests containing images (`32 MiB`).
pub const MAX_MULTIMODAL_BODY_BYTES: usize = 32 * 1024 * 1024;

/// Strictly allowlist pure-Rust image MIME types supported by `daehan-core::image_codec`.
#[must_use]
pub fn is_supported_image_mime(mime: &str) -> bool {
    matches!(
        mime.trim().to_ascii_lowercase().as_str(),
        "image/png"
            | "image/jpeg"
            | "image/jpg"
            | "image/bmp"
            | "image/ppm"
            | "image/x-ms-bmp"
            | "image/x-portable-pixmap"
    )
}

/// Fast pre-parse heuristic indicating whether an HTTP JSON payload carries multimodal image parts
/// (used strictly to gate the `4 MiB` text vs `32 MiB` multimodal body ceiling).
#[must_use]
pub fn body_hints_multimodal_image(body: &str) -> bool {
    body.contains("data:image/")
        || body.contains("sensory://")
        || body.contains("\"image_url\"")
        || body.contains("\"input_image\"")
        || (body.contains("\"source\"") && body.contains("\"media_type\""))
}

fn load_sensory_slot_image(
    slot_uri: &str,
    sensory_ring_path: Option<&Path>,
) -> Result<RgbImage, WireImageError> {
    let slot = parse_sensory_uri(slot_uri).ok_or_else(|| {
        WireImageError::new(
            OpenAiErrorCode::InvalidRequest,
            format!("invalid sensory:// URI '{slot_uri}'"),
        )
    })?;
    let ring_path = sensory_ring_path.ok_or_else(|| {
        WireImageError::new(
            OpenAiErrorCode::InvalidRequest,
            format!(
                "sensory://{slot} requested but no multi-slot sensory ring path is configured"
            ),
        )
    })?;
    let ring = MultiSlotSensoryRing::open_existing_auto(ring_path).map_err(|e| {
        WireImageError::new(
            OpenAiErrorCode::InvalidRequest,
            format!("failed to open multi-slot sensory ring for sensory://{slot}: {e}"),
        )
    })?;
    let (_seq, img) = ring.read_rgb_image(slot).map_err(|e| {
        WireImageError::new(
            OpenAiErrorCode::InvalidRequest,
            format!("failed to read sensory://{slot}: {e}"),
        )
    })?;
    Ok(img)
}

fn verify_mime_magic(mime: &str, raw: &[u8]) -> Result<(), WireImageError> {
    let matches_magic = match mime {
        "image/png" => raw.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]),
        "image/jpeg" | "image/jpg" => raw.starts_with(&[0xFF, 0xD8, 0xFF]),
        "image/bmp" | "image/x-ms-bmp" => raw.starts_with(b"BM"),
        "image/ppm" | "image/x-portable-pixmap" => {
            raw.starts_with(b"P6") || raw.starts_with(b"P3")
        }
        _ => false,
    };
    if !matches_magic {
        return Err(WireImageError::new(
            OpenAiErrorCode::InvalidRequest,
            format!("MIME-to-magic mismatch: declared '{mime}' does not match payload magic bytes"),
        ));
    }
    Ok(())
}

/// Parse and decode a single OpenAI (`image_url` / `input_image`) URL string into [`RgbImage`].
/// Accepts strictly `data:image/{png,jpeg,jpg,bmp,ppm,x-ms-bmp,x-portable-pixmap};base64,...` or `sensory://<slot>`.
pub fn decode_wire_image_url(
    raw_url: &str,
    supports_vision: bool,
    sensory_ring_path: Option<&Path>,
) -> Result<RgbImage, WireImageError> {
    if !supports_vision {
        return Err(WireImageError::new(
            OpenAiErrorCode::UnsupportedModality,
            "image modality is not supported by active text-only model",
        ));
    }
    let trimmed = raw_url.trim();
    let low = trimmed.to_ascii_lowercase();
    if low.starts_with("http://") || low.starts_with("https://") {
        return Err(WireImageError::new(
            OpenAiErrorCode::InvalidRequest,
            "remote http(s):// image URLs are rejected fail-closed; use data:image/*;base64 or sensory://<slot>",
        ));
    }
    if trimmed.starts_with("sensory://") {
        return load_sensory_slot_image(trimmed, sensory_ring_path);
    }
    if let Some(rest) = trimmed.strip_prefix("data:") {
        let (meta, payload) = rest.split_once(',').ok_or_else(|| {
            WireImageError::new(
                OpenAiErrorCode::InvalidRequest,
                "malformed image data URI (missing ',' separator)",
            )
        })?;
        let meta_lower = meta.to_ascii_lowercase();
        if !meta_lower.contains(";base64") {
            return Err(WireImageError::new(
                OpenAiErrorCode::InvalidRequest,
                "only ';base64' image data URIs are supported",
            ));
        }
        let mime = meta_lower.split(';').next().unwrap_or("").trim();
        if !is_supported_image_mime(mime) {
            return Err(WireImageError::new(
                OpenAiErrorCode::InvalidRequest,
                format!(
                    "unsupported image MIME type '{mime}' (supported: image/png, image/jpeg, image/jpg, image/bmp, image/ppm, image/x-ms-bmp, image/x-portable-pixmap)"
                ),
            ));
        }
        let raw = decode_base64(payload.trim()).map_err(|e| {
            WireImageError::new(
                OpenAiErrorCode::InvalidRequest,
                format!("invalid base64 image payload: {e}"),
            )
        })?;
        verify_mime_magic(mime, &raw)?;
        return RgbImage::from_image_bytes(&raw).map_err(|e| {
            WireImageError::new(
                OpenAiErrorCode::InvalidRequest,
                format!("invalid base64 image payload: {e}"),
            )
        });
    }
    Err(WireImageError::new(
        OpenAiErrorCode::InvalidRequest,
        "unsupported image URL scheme (expected data:image/...;base64,... or sensory://<slot>)",
    ))
}

/// Parse and decode an Anthropic `/v1/messages` `{"type":"image","source":{...}}` content block.
pub fn decode_anthropic_image_block(
    block: &JsonValue,
    supports_vision: bool,
    sensory_ring_path: Option<&Path>,
) -> Result<RgbImage, WireImageError> {
    if !supports_vision {
        return Err(WireImageError::new(
            OpenAiErrorCode::UnsupportedModality,
            "image modality is not supported by active text-only model",
        ));
    }
    let source = block.get("source").ok_or_else(|| {
        WireImageError::new(
            OpenAiErrorCode::InvalidRequest,
            "image block missing 'source' object",
        )
    })?;
    let src_type = source
        .get("type")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    match src_type {
        "base64" => {
            let media_type = source
                .get("media_type")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| {
                    WireImageError::new(
                        OpenAiErrorCode::InvalidRequest,
                        "image source missing 'media_type'",
                    )
                })?;
            if !is_supported_image_mime(media_type) {
                return Err(WireImageError::new(
                    OpenAiErrorCode::InvalidRequest,
                    format!(
                        "unsupported image media_type '{media_type}' (supported: image/png, image/jpeg, image/jpg, image/bmp, image/ppm)"
                    ),
                ));
            }
            let data = source
                .get("data")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| {
                    WireImageError::new(
                        OpenAiErrorCode::InvalidRequest,
                        "image source missing base64 'data'",
                    )
                })?;
            let uri = format!("data:{};base64,{data}", media_type.trim().to_ascii_lowercase());
            decode_wire_image_url(&uri, supports_vision, sensory_ring_path)
        }
        "sensory" => {
            let uri = if let Some(u) = source.get("url").and_then(JsonValue::as_str) {
                u.to_owned()
            } else if let Some(slot) = source.get("slot").and_then(JsonValue::as_str) {
                if slot.starts_with("sensory://") {
                    slot.to_owned()
                } else {
                    format!("sensory://{slot}")
                }
            } else {
                return Err(WireImageError::new(
                    OpenAiErrorCode::InvalidRequest,
                    "sensory image source missing 'slot' or 'url'",
                ));
            };
            decode_wire_image_url(&uri, supports_vision, sensory_ring_path)
        }
        "url" => {
            let url = source
                .get("url")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| {
                    WireImageError::new(
                        OpenAiErrorCode::InvalidRequest,
                        "image source missing 'url'",
                    )
                })?;
            if url.trim().starts_with("sensory://") {
                decode_wire_image_url(url, supports_vision, sensory_ring_path)
            } else {
                Err(WireImageError::new(
                    OpenAiErrorCode::InvalidRequest,
                    "remote image source.type 'url' is rejected fail-closed; use base64 or sensory://<slot>",
                ))
            }
        }
        other => Err(WireImageError::new(
            OpenAiErrorCode::InvalidRequest,
            format!("unsupported Anthropic image source.type '{other}'"),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use daehan_core::encode_base64;

    #[test]
    fn wire_image_parser_accepts_png_bmp_ppm_and_rejects_remote_or_jpeg_or_text_only() {
        let img = RgbImage::deterministic_test_pattern(4, 4, 17);
        let png_uri = format!("data:image/png;base64,{}", encode_base64(&img.to_png_rgb8_bytes()));
        assert_eq!(decode_wire_image_url(&png_uri, true, None).unwrap(), img);

        let bmp_uri = format!("data:image/x-ms-bmp;base64,{}", encode_base64(&img.to_bmp_24_bytes()));
        assert_eq!(decode_wire_image_url(&bmp_uri, true, None).unwrap(), img);

        let ppm_uri = format!(
            "data:image/x-portable-pixmap;base64,{}",
            encode_base64(&img.to_ppm_p6_bytes())
        );
        assert_eq!(decode_wire_image_url(&ppm_uri, true, None).unwrap(), img);

        // Text-only model fails closed (400 UnsupportedModality)
        let text_err = decode_wire_image_url(&png_uri, false, None).unwrap_err();
        assert_eq!(text_err.http_status, 400);
        assert_eq!(text_err.code, OpenAiErrorCode::UnsupportedModality);

        // Remote HTTP(S) URL fails closed (400)
        assert_eq!(
            decode_wire_image_url("https://example.com/cam.png", true, None).unwrap_err().http_status,
            400
        );
        // Unsupported MIME (image/webp) fails closed (400)
        let bad_mime = format!("data:image/webp;base64,{}", encode_base64(&img.to_png_rgb8_bytes()));
        assert_eq!(decode_wire_image_url(&bad_mime, true, None).unwrap_err().http_status, 400);
        // MIME-to-magic mismatch (PNG bytes labeled image/jpeg) fails closed (400)
        let mismatch_mime = format!("data:image/jpeg;base64,{}", encode_base64(&img.to_png_rgb8_bytes()));
        assert_eq!(decode_wire_image_url(&mismatch_mime, true, None).unwrap_err().http_status, 400);
    }
}
