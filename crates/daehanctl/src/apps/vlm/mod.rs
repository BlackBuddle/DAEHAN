// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Sibling L4 `VLM` multimodal application layer isolated strictly inside `daehanctl`
//! (`#![forbid(unsafe_code)]`, `0` external crates):
//! - [`resize_grid`]: `32x32` (`patch_size=16, spatial_merge_size=2`) `smart_resize_grid` preventing
//!   `27L ViT` patch explosion on 1080p/4K dual-camera frames.
//! - [`wire_images`]: Shared `/v1/chat/completions`, `/v1/messages`, `/v1/responses` image parser
//!   supporting `data:image/{png,bmp,ppm,x-ms-bmp,x-portable-pixmap};base64,...` and `sensory://<slot>`.
//! - [`grounding`]: Pure Qwen-VL `[0..1000]` normalized bbox/point unprojection to original camera pixels.

pub mod grounding;
pub mod resize_grid;
pub mod wire_images;

pub use grounding::{
    parse_qwen_vl_grounding_boxes, parse_qwen_vl_grounding_points, unproject_bbox_1000,
    unproject_point_1000, GroundedBox, GroundedPoint, PixelBbox, PixelPoint,
};
pub use resize_grid::{
    smart_resize_for_slot_cap, smart_resize_grid, SmartResizeMeta, DEFAULT_VLM_MAX_PIXELS,
    DEFAULT_VLM_MIN_PIXELS, VIT_GRID_FACTOR, VIT_PATCH_SIZE, VIT_SPATIAL_MERGE_SIZE,
};
pub use wire_images::{
    body_hints_multimodal_image, decode_anthropic_image_block, decode_wire_image_url,
    is_supported_image_mime, MAX_IMAGES_PER_REQUEST, MAX_MULTIMODAL_BODY_BYTES, VISION_PLACEHOLDER,
};
