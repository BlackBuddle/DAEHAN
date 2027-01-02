// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure-Rust wire contracts for the 8th crate `daehan-comp` (Layer 3 Wayland/DRM/EGL
//! compositor): `SeatOwner`, monotonic `lease_epoch`, `WsSurfaceDescriptor`,
//! `PasswordRoiBlackout` (rect validation + pixel zeroization), `AiSurfaceEvent`,
//! all 8 `CompProtocolId`s, and deterministic JSON-encodable `CompSnapshot` (`0` unsafe, `0` IO).

use core::fmt::{self, Write as _};

use crate::guard_harness::GuardMode;
use crate::os_bus::MAX_PARALLEL_WORKSPACES;

pub const COMP_WIRE_MAGIC: [u8; 4] = *b"DHC1";
pub const COMP_WIRE_VERSION: u16 = 1;
pub const COMP_MAX_SURFACE_DIM: u32 = 16_384;
pub const COMP_MAX_PIP_FPS: u16 = 144;
pub const COMP_DEFAULT_PIP_FPS: u16 = 60;
pub const COMP_DEFAULT_REFRESH_HZ: u16 = 144;
pub const COMP_TAKEOVER_SLA_US: u64 = 10_000;
pub const COMP_MAX_BLACKOUT_ROIS: usize = 32;
pub const COMP_DEFAULT_WAYLAND_DISPLAY: &str = "daehan-0";
pub const COMP_DEFAULT_CONTROL_SOCKET: &str = "daehan-comp.sock";
pub const COMP_FOURCC_XRGB8888: u32 = u32::from_le_bytes(*b"XR24");
pub const COMP_FOURCC_ARGB8888: u32 = u32::from_le_bytes(*b"AR24");
pub const COMP_FOURCC_NV12: u32 = u32::from_le_bytes(*b"NV12");
pub const COMP_NV12_NEUTRAL_CHROMA: u8 = 0x80;

/// Derives required primary-plane bytes-per-pixel for a supported DRM FourCC format.
pub const fn expected_bpp_for_fourcc(fourcc: u32) -> Result<u32, CompWireError> {
    match fourcc {
        COMP_FOURCC_XRGB8888 | COMP_FOURCC_ARGB8888 => Ok(4),
        COMP_FOURCC_NV12 => Ok(1),
        _ => Err(CompWireError::UnsupportedFourcc { fourcc }),
    }
}

/// Active seat input ownership state for a workspace (`WS0..WS8`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SeatOwner {
    #[default]
    AiParallel = 0,
    HumanTakeover = 1,
}

impl SeatOwner {
    #[must_use]
    pub const fn as_u8(self) -> u8 { self as u8 }
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw { 0 => Some(Self::AiParallel), 1 => Some(Self::HumanTakeover), _ => None }
    }
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self { Self::AiParallel => "ai_parallel", Self::HumanTakeover => "human_takeover" }
    }
    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "ai_parallel" | "ai" => Some(Self::AiParallel),
            "human_takeover" | "human" => Some(Self::HumanTakeover),
            _ => None,
        }
    }
}

/// Active rendering/display backend mode of `daehan-comp`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CompBackendKind {
    #[default]
    Sim = 0,
    NestedWayland = 1,
    DrmKms = 2,
}

impl CompBackendKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self { Self::Sim => "sim", Self::NestedWayland => "nested", Self::DrmKms => "drm-kms" }
    }
    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "sim" | "simulation" => Some(Self::Sim),
            "nested" | "nested-wayland" | "wayland" => Some(Self::NestedWayland),
            "drm-kms" | "drm" | "kms" => Some(Self::DrmKms),
            _ => None,
        }
    }
}

/// All 8 required Wayland / DAEHAN compositor protocol families.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CompProtocolId {
    WlCore = 0,
    XdgShell = 1,
    LinuxDmabufV1 = 2,
    ZwlrLayerShellV1 = 3,
    ZwpTextInputV3 = 4,
    WlDataDevice = 5,
    XwaylandBridge = 6,
    DaehanAiSurfaceV1 = 7,
}

impl CompProtocolId {
    pub const ALL: [Self; 8] = [
        Self::WlCore, Self::XdgShell, Self::LinuxDmabufV1, Self::ZwlrLayerShellV1,
        Self::ZwpTextInputV3, Self::WlDataDevice, Self::XwaylandBridge, Self::DaehanAiSurfaceV1,
    ];
    #[must_use]
    pub const fn as_u8(self) -> u8 { self as u8 }
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::WlCore), 1 => Some(Self::XdgShell),
            2 => Some(Self::LinuxDmabufV1), 3 => Some(Self::ZwlrLayerShellV1),
            4 => Some(Self::ZwpTextInputV3), 5 => Some(Self::WlDataDevice),
            6 => Some(Self::XwaylandBridge), 7 => Some(Self::DaehanAiSurfaceV1),
            _ => None,
        }
    }
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WlCore => "wl_compositor/shm/seat/output",
            Self::XdgShell => "xdg_shell",
            Self::LinuxDmabufV1 => "linux-dmabuf-v1",
            Self::ZwlrLayerShellV1 => "zwlr_layer_shell_v1",
            Self::ZwpTextInputV3 => "zwp_text_input_v3",
            Self::WlDataDevice => "wl_data_device",
            Self::XwaylandBridge => "xwayland_bridge",
            Self::DaehanAiSurfaceV1 => "daehan_ai_surface_v1",
        }
    }
    #[must_use]
    pub const fn wire_interface(self) -> &'static str {
        match self {
            Self::WlCore => "wl_compositor",
            Self::XdgShell => "xdg_wm_base",
            Self::LinuxDmabufV1 => "zwp_linux_dmabuf_v1",
            Self::ZwlrLayerShellV1 => "zwlr_layer_shell_v1",
            Self::ZwpTextInputV3 => "zwp_text_input_manager_v3",
            Self::WlDataDevice => "wl_data_device_manager",
            Self::XwaylandBridge => "daehan_xwayland_bridge_v1",
            Self::DaehanAiSurfaceV1 => "daehan_ai_surface_v1",
        }
    }
    #[must_use]
    pub const fn max_version(self) -> u32 {
        match self {
            Self::WlCore | Self::XdgShell => 6,
            Self::LinuxDmabufV1 | Self::ZwlrLayerShellV1 => 4,
            Self::WlDataDevice => 3,
            Self::ZwpTextInputV3 | Self::XwaylandBridge | Self::DaehanAiSurfaceV1 => 1,
        }
    }
    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "wl_compositor/shm/seat/output" | "wl_compositor" | "wl_core" => Some(Self::WlCore),
            "xdg_shell" | "xdg_wm_base" => Some(Self::XdgShell),
            "linux-dmabuf-v1" | "zwp_linux_dmabuf_v1" => Some(Self::LinuxDmabufV1),
            "zwlr_layer_shell_v1" | "layer_shell" => Some(Self::ZwlrLayerShellV1),
            "zwp_text_input_v3" | "zwp_text_input_manager_v3" | "fcitx5" => Some(Self::ZwpTextInputV3),
            "wl_data_device" | "wl_data_device_manager" => Some(Self::WlDataDevice),
            "xwayland_bridge" | "daehan_xwayland_bridge_v1" | "xwayland" => Some(Self::XwaylandBridge),
            "daehan_ai_surface_v1" => Some(Self::DaehanAiSurfaceV1),
            _ => None,
        }
    }
}

/// Fail-closed validation errors for `comp_wire` contracts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompWireError {
    InvalidWorkspaceId { workspace_id: u8 },
    InvalidFrameDimensions { width: u32, height: u32 },
    InvalidBlackoutRect { x: u32, y: u32, width: u32, height: u32 },
    BlackoutOutOfBounds { x: u32, y: u32, width: u32, height: u32, frame_width: u32, frame_height: u32 },
    UnsupportedBytesPerPixel { bpp: u32 },
    UnsupportedFourcc { fourcc: u32 },
    FourccBppMismatch { fourcc: u32, expected_bpp: u32, actual_bpp: u32 },
    InvalidStride { stride_bytes: u32, min_stride_bytes: u32 },
    BufferTooSmall { actual_bytes: usize, required_bytes: usize },
    TooManyBlackoutRois { count: usize, max: usize },
    ArithmeticOverflow,
}

impl fmt::Display for CompWireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidWorkspaceId { workspace_id } => write!(f, "invalid workspace_id {workspace_id} (expected 0..={MAX_PARALLEL_WORKSPACES})"),
            Self::InvalidFrameDimensions { width, height } => write!(f, "invalid frame dimensions {width}x{height} (max {COMP_MAX_SURFACE_DIM})"),
            Self::InvalidBlackoutRect { x, y, width, height } => write!(f, "invalid password blackout rect ({x},{y},{width}x{height})"),
            Self::BlackoutOutOfBounds { x, y, width, height, frame_width, frame_height } => write!(f, "password blackout rect ({x},{y},{width}x{height}) exceeds {frame_width}x{frame_height}"),
            Self::UnsupportedBytesPerPixel { bpp } => write!(f, "unsupported bytes_per_pixel {bpp} (expected 1, 3, or 4)"),
            Self::UnsupportedFourcc { fourcc } => write!(f, "unsupported DRM fourcc 0x{fourcc:08x}"),
            Self::FourccBppMismatch { fourcc, expected_bpp, actual_bpp } => write!(f, "fourcc 0x{fourcc:08x} requires bpp={expected_bpp}, got {actual_bpp}"),
            Self::InvalidStride { stride_bytes, min_stride_bytes } => write!(f, "stride_bytes {stride_bytes} < required {min_stride_bytes}"),
            Self::BufferTooSmall { actual_bytes, required_bytes } => write!(f, "pixel buffer too small ({actual_bytes} < {required_bytes} bytes)"),
            Self::TooManyBlackoutRois { count, max } => write!(f, "too many password blackout ROIs ({count} > {max})"),
            Self::ArithmeticOverflow => write!(f, "compositor geometry arithmetic overflow"),
        }
    }
}

/// Sensitive password/PIN ROI that MUST be zeroized before PiP/VLM frame export.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PasswordRoiBlackout {
    pub surface_id: u32,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub active: bool,
}

impl PasswordRoiBlackout {
    #[must_use]
    pub const fn new(surface_id: u32, x: u32, y: u32, width: u32, height: u32) -> Self {
        Self { surface_id, x, y, width, height, active: true }
    }

    /// Fail-closed rectangle validation against frame bounds.
    pub fn validate(&self, frame_width: u32, frame_height: u32) -> Result<(), CompWireError> {
        if frame_width == 0 || frame_height == 0 || frame_width > COMP_MAX_SURFACE_DIM || frame_height > COMP_MAX_SURFACE_DIM {
            return Err(CompWireError::InvalidFrameDimensions { width: frame_width, height: frame_height });
        }
        if self.width == 0 || self.height == 0 {
            return Err(CompWireError::InvalidBlackoutRect { x: self.x, y: self.y, width: self.width, height: self.height });
        }
        let x1 = self.x.checked_add(self.width).ok_or(CompWireError::ArithmeticOverflow)?;
        let y1 = self.y.checked_add(self.height).ok_or(CompWireError::ArithmeticOverflow)?;
        if x1 > frame_width || y1 > frame_height {
            return Err(CompWireError::BlackoutOutOfBounds {
                x: self.x, y: self.y, width: self.width, height: self.height, frame_width, frame_height,
            });
        }
        Ok(())
    }

    fn validate_pixel_layout(&self, buf_len: usize, frame_width: u32, frame_height: u32, stride_bytes: u32, bpp: u32) -> Result<(usize, usize), CompWireError> {
        self.validate(frame_width, frame_height)?;
        if !matches!(bpp, 1 | 3 | 4) {
            return Err(CompWireError::UnsupportedBytesPerPixel { bpp });
        }
        let min_stride = frame_width.checked_mul(bpp).ok_or(CompWireError::ArithmeticOverflow)?;
        if stride_bytes < min_stride {
            return Err(CompWireError::InvalidStride { stride_bytes, min_stride_bytes: min_stride });
        }
        let required_bytes = usize::try_from(
            u64::from(stride_bytes).checked_mul(u64::from(frame_height)).ok_or(CompWireError::ArithmeticOverflow)?,
        ).map_err(|_| CompWireError::ArithmeticOverflow)?;
        if buf_len < required_bytes {
            return Err(CompWireError::BufferTooSmall { actual_bytes: buf_len, required_bytes });
        }
        let row_offset = usize::try_from(u64::from(self.x) * u64::from(bpp)).map_err(|_| CompWireError::ArithmeticOverflow)?;
        let row_span = usize::try_from(u64::from(self.width) * u64::from(bpp)).map_err(|_| CompWireError::ArithmeticOverflow)?;
        Ok((row_offset, row_span))
    }

    /// Zeroizes every pixel byte inside this ROI in-place (`0u8`), returning exact bytes wiped.
    pub fn zeroize_pixels(&self, frame_pixels: &mut [u8], frame_width: u32, frame_height: u32, stride_bytes: u32, bpp: u32) -> Result<usize, CompWireError> {
        let (row_offset, row_span) = self.validate_pixel_layout(frame_pixels.len(), frame_width, frame_height, stride_bytes, bpp)?;
        if !self.active { return Ok(0); }
        let stride = stride_bytes as usize;
        let mut wiped = 0usize;
        for row in self.y..(self.y + self.height) {
            let start = (row as usize).checked_mul(stride).and_then(|b| b.checked_add(row_offset)).ok_or(CompWireError::ArithmeticOverflow)?;
            let end = start.checked_add(row_span).ok_or(CompWireError::ArithmeticOverflow)?;
            frame_pixels[start..end].fill(0);
            wiped = wiped.checked_add(row_span).ok_or(CompWireError::ArithmeticOverflow)?;
        }
        Ok(wiped)
    }

    /// Verifies that zero non-zero residual bytes remain inside an active password ROI.
    pub fn verify_zeroized(&self, frame_pixels: &[u8], frame_width: u32, frame_height: u32, stride_bytes: u32, bpp: u32) -> Result<bool, CompWireError> {
        let (row_offset, row_span) = self.validate_pixel_layout(frame_pixels.len(), frame_width, frame_height, stride_bytes, bpp)?;
        if !self.active { return Ok(true); }
        let stride = stride_bytes as usize;
        for row in self.y..(self.y + self.height) {
            let start = (row as usize).checked_mul(stride).and_then(|b| b.checked_add(row_offset)).ok_or(CompWireError::ArithmeticOverflow)?;
            let end = start.checked_add(row_span).ok_or(CompWireError::ArithmeticOverflow)?;
            if frame_pixels[start..end].iter().any(|&b| b != 0) { return Ok(false); }
        }
        Ok(true)
    }

    fn validate_nv12_layout(&self, buf_len: usize, frame_width: u32, frame_height: u32, stride_bytes: u32) -> Result<(usize, usize, usize, usize, usize), CompWireError> {
        self.validate(frame_width, frame_height)?;
        if frame_width % 2 != 0 || frame_height % 2 != 0 {
            return Err(CompWireError::InvalidFrameDimensions { width: frame_width, height: frame_height });
        }
        if stride_bytes < frame_width {
            return Err(CompWireError::InvalidStride { stride_bytes, min_stride_bytes: frame_width });
        }
        let y_plane_bytes = usize::try_from(
            u64::from(stride_bytes).checked_mul(u64::from(frame_height)).ok_or(CompWireError::ArithmeticOverflow)?,
        ).map_err(|_| CompWireError::ArithmeticOverflow)?;
        let uv_plane_bytes = (stride_bytes as usize).checked_mul((frame_height / 2) as usize).ok_or(CompWireError::ArithmeticOverflow)?;
        let required_bytes = y_plane_bytes.checked_add(uv_plane_bytes).ok_or(CompWireError::ArithmeticOverflow)?;
        if buf_len < required_bytes {
            return Err(CompWireError::BufferTooSmall { actual_bytes: buf_len, required_bytes });
        }
        let (cx0, cx1) = ((self.x / 2) as usize, (self.x + self.width).div_ceil(2) as usize);
        let (cy0, cy1) = ((self.y / 2) as usize, (self.y + self.height).div_ceil(2) as usize);
        Ok((y_plane_bytes, cy0, cy1, cx0 * 2, (cx1 - cx0) * 2))
    }

    /// FourCC-aware ROI blackout: `XRGB8888`/`ARGB8888` zeroizes 4 B/px (`0x00`); `NV12`
    /// zeroizes `Y = 0x00` AND neutralizes the 2x2 subsampled `UV` plane to `0x80`.
    pub fn zeroize_pixels_for_fourcc(&self, frame_pixels: &mut [u8], frame_width: u32, frame_height: u32, stride_bytes: u32, fourcc: u32) -> Result<usize, CompWireError> {
        match fourcc {
            COMP_FOURCC_XRGB8888 | COMP_FOURCC_ARGB8888 => self.zeroize_pixels(frame_pixels, frame_width, frame_height, stride_bytes, 4),
            COMP_FOURCC_NV12 => {
                let (uv_base, cy0, cy1, uv_off, uv_span) = self.validate_nv12_layout(frame_pixels.len(), frame_width, frame_height, stride_bytes)?;
                if !self.active { return Ok(0); }
                let y_wiped = self.zeroize_pixels(frame_pixels, frame_width, frame_height, stride_bytes, 1)?;
                let stride = stride_bytes as usize;
                let mut uv_wiped = 0usize;
                for cy in cy0..cy1 {
                    let start = uv_base.checked_add(cy * stride + uv_off).ok_or(CompWireError::ArithmeticOverflow)?;
                    let end = start.checked_add(uv_span).ok_or(CompWireError::ArithmeticOverflow)?;
                    frame_pixels[start..end].fill(COMP_NV12_NEUTRAL_CHROMA);
                    uv_wiped = uv_wiped.checked_add(uv_span).ok_or(CompWireError::ArithmeticOverflow)?;
                }
                y_wiped.checked_add(uv_wiped).ok_or(CompWireError::ArithmeticOverflow)
            }
            _ => Err(CompWireError::UnsupportedFourcc { fourcc }),
        }
    }

    /// FourCC-aware post-blackout verifier (`0x00` for RGB/Y, plus `0x80` for `NV12` UV chroma).
    pub fn verify_zeroized_for_fourcc(&self, frame_pixels: &[u8], frame_width: u32, frame_height: u32, stride_bytes: u32, fourcc: u32) -> Result<bool, CompWireError> {
        match fourcc {
            COMP_FOURCC_XRGB8888 | COMP_FOURCC_ARGB8888 => self.verify_zeroized(frame_pixels, frame_width, frame_height, stride_bytes, 4),
            COMP_FOURCC_NV12 => {
                let (uv_base, cy0, cy1, uv_off, uv_span) = self.validate_nv12_layout(frame_pixels.len(), frame_width, frame_height, stride_bytes)?;
                if !self.active { return Ok(true); }
                if !self.verify_zeroized(frame_pixels, frame_width, frame_height, stride_bytes, 1)? { return Ok(false); }
                let stride = stride_bytes as usize;
                for cy in cy0..cy1 {
                    let start = uv_base.checked_add(cy * stride + uv_off).ok_or(CompWireError::ArithmeticOverflow)?;
                    let end = start.checked_add(uv_span).ok_or(CompWireError::ArithmeticOverflow)?;
                    if frame_pixels[start..end].iter().any(|&b| b != COMP_NV12_NEUTRAL_CHROMA) { return Ok(false); }
                }
                Ok(true)
            }
            _ => Err(CompWireError::UnsupportedFourcc { fourcc }),
        }
    }

    #[must_use]
    pub fn to_json(&self) -> String {
        format!("{{\"surface_id\":{},\"x\":{},\"y\":{},\"width\":{},\"height\":{},\"active\":{}}}", self.surface_id, self.x, self.y, self.width, self.height, self.active)
    }
}

/// Atomically pre-validates and zeroizes all active password ROIs before PiP/VLM export.
pub fn zeroize_password_rois(rois: &[PasswordRoiBlackout], frame_pixels: &mut [u8], frame_width: u32, frame_height: u32, stride_bytes: u32, bpp: u32) -> Result<usize, CompWireError> {
    if rois.len() > COMP_MAX_BLACKOUT_ROIS {
        return Err(CompWireError::TooManyBlackoutRois { count: rois.len(), max: COMP_MAX_BLACKOUT_ROIS });
    }
    for roi in rois {
        let _ = roi.validate_pixel_layout(frame_pixels.len(), frame_width, frame_height, stride_bytes, bpp)?;
    }
    let mut total = 0usize;
    for roi in rois {
        total = total.saturating_add(roi.zeroize_pixels(frame_pixels, frame_width, frame_height, stride_bytes, bpp)?);
    }
    Ok(total)
}

/// Atomically pre-validates and applies FourCC-aware password ROI blackout (`XRGB`/`ARGB` + `NV12`).
pub fn zeroize_password_rois_for_fourcc(rois: &[PasswordRoiBlackout], frame_pixels: &mut [u8], frame_width: u32, frame_height: u32, stride_bytes: u32, fourcc: u32) -> Result<usize, CompWireError> {
    if rois.len() > COMP_MAX_BLACKOUT_ROIS {
        return Err(CompWireError::TooManyBlackoutRois { count: rois.len(), max: COMP_MAX_BLACKOUT_ROIS });
    }
    let expected_bpp = expected_bpp_for_fourcc(fourcc)?;
    for roi in rois {
        if fourcc == COMP_FOURCC_NV12 {
            let _ = roi.validate_nv12_layout(frame_pixels.len(), frame_width, frame_height, stride_bytes)?;
        } else {
            let _ = roi.validate_pixel_layout(frame_pixels.len(), frame_width, frame_height, stride_bytes, expected_bpp)?;
        }
    }
    let mut total = 0usize;
    for roi in rois {
        total = total.saturating_add(roi.zeroize_pixels_for_fourcc(frame_pixels, frame_width, frame_height, stride_bytes, fourcc)?);
    }
    Ok(total)
}

/// Workspace surface & PiP/DMA-BUF descriptor shared between `daehan-comp` and `daehanctl`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WsSurfaceDescriptor {
    pub workspace_id: u8,
    pub surface_id: u32,
    pub app_id: String,
    pub title: String,
    pub width: u32,
    pub height: u32,
    pub stride_bytes: u32,
    pub fourcc: u32,
    pub dmabuf_fd: i32,
    pub dmabuf_modifier: u64,
    pub fullscreen: bool,
    pub opaque: bool,
    pub direct_scanout_eligible: bool,
    pub seat_owner: SeatOwner,
    pub lease_epoch: u64,
    pub last_frame_ms: u64,
    pub frame_seq: u64,
    pub blackout_active: bool,
    pub password_rois: Vec<PasswordRoiBlackout>,
    pub xwayland: bool,
}

impl WsSurfaceDescriptor {
    pub fn validate(&self) -> Result<(), CompWireError> {
        if usize::from(self.workspace_id) > MAX_PARALLEL_WORKSPACES {
            return Err(CompWireError::InvalidWorkspaceId { workspace_id: self.workspace_id });
        }
        if self.width == 0 || self.height == 0 || self.width > COMP_MAX_SURFACE_DIM || self.height > COMP_MAX_SURFACE_DIM {
            return Err(CompWireError::InvalidFrameDimensions { width: self.width, height: self.height });
        }
        let bpp = expected_bpp_for_fourcc(self.fourcc)?;
        if self.fourcc == COMP_FOURCC_NV12 && (self.width % 2 != 0 || self.height % 2 != 0) {
            return Err(CompWireError::InvalidFrameDimensions { width: self.width, height: self.height });
        }
        let min_stride = self.width.checked_mul(bpp).ok_or(CompWireError::ArithmeticOverflow)?;
        if self.stride_bytes < min_stride {
            return Err(CompWireError::InvalidStride { stride_bytes: self.stride_bytes, min_stride_bytes: min_stride });
        }
        if self.password_rois.len() > COMP_MAX_BLACKOUT_ROIS {
            return Err(CompWireError::TooManyBlackoutRois { count: self.password_rois.len(), max: COMP_MAX_BLACKOUT_ROIS });
        }
        for roi in &self.password_rois {
            roi.validate(self.width, self.height)?;
        }
        Ok(())
    }

    #[must_use]
    pub fn to_json(&self) -> String {
        let mut app_esc = String::new();
        let mut title_esc = String::new();
        json_escape_into(&self.app_id, &mut app_esc);
        json_escape_into(&self.title, &mut title_esc);
        let mut out = String::with_capacity(320);
        let _ = write!(
            out,
            "{{\"workspace_id\":{},\"surface_id\":{},\"app_id\":\"{}\",\"title\":\"{}\",\"width\":{},\"height\":{},\"stride_bytes\":{},\"fourcc\":{},\"dmabuf_fd\":{},\"dmabuf_modifier\":{},\"fullscreen\":{},\"opaque\":{},\"direct_scanout_eligible\":{},\"seat_owner\":\"{}\",\"lease_epoch\":{},\"last_frame_ms\":{},\"frame_seq\":{},\"blackout_active\":{},\"xwayland\":{},\"password_rois\":[",
            self.workspace_id, self.surface_id, app_esc, title_esc, self.width, self.height,
            self.stride_bytes, self.fourcc, self.dmabuf_fd, self.dmabuf_modifier, self.fullscreen,
            self.opaque, self.direct_scanout_eligible, self.seat_owner.as_str(), self.lease_epoch,
            self.last_frame_ms, self.frame_seq, self.blackout_active, self.xwayland
        );
        for (i, roi) in self.password_rois.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&roi.to_json());
        }
        out.push_str("]}");
        out
    }
}

/// Structured compositor events emitted by `daehan_ai_surface_v1` and spinal seat controls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AiSurfaceEvent {
    ProtocolBound { protocol: CompProtocolId, object_id: u32, version: u32 },
    FrameExported { workspace_id: u8, surface_id: u32, frame_seq: u64, dmabuf_fd: i32, blackout_bytes_zeroized: usize, timestamp_ms: u64 },
    PasswordBlackoutApplied { workspace_id: u8, surface_id: u32, roi_count: usize, zeroized_bytes: usize },
    DirectScanoutChanged { workspace_id: u8, active: bool, reason: String },
    SeatTakeover { workspace_id: u8, previous_owner: SeatOwner, new_owner: SeatOwner, lease_epoch: u64, takeover_latency_us: u64, yield_marker_ev_key_zero: bool },
    SeatHandback { workspace_id: u8, lease_epoch: u64, efference_baseline_reset: bool },
    StaleInputDropped { workspace_id: u8, packet_epoch: u64, active_epoch: u64 },
    ClipboardPolicyEvaluated { src_workspace: u8, dst_workspace: u8, mode: GuardMode, allowed: bool, reason: String },
}

impl AiSurfaceEvent {
    #[must_use]
    pub const fn event_kind(&self) -> &'static str {
        match self {
            Self::ProtocolBound { .. } => "protocol_bound",
            Self::FrameExported { .. } => "frame_exported",
            Self::PasswordBlackoutApplied { .. } => "password_blackout_applied",
            Self::DirectScanoutChanged { .. } => "direct_scanout_changed",
            Self::SeatTakeover { .. } => "seat_takeover",
            Self::SeatHandback { .. } => "seat_handback",
            Self::StaleInputDropped { .. } => "stale_input_dropped",
            Self::ClipboardPolicyEvaluated { .. } => "clipboard_policy_evaluated",
        }
    }

    #[must_use]
    pub fn to_json(&self) -> String {
        match self {
            Self::ProtocolBound { protocol, object_id, version } => format!(
                "{{\"kind\":\"protocol_bound\",\"protocol\":\"{}\",\"object_id\":{},\"version\":{}}}",
                protocol.as_str(), object_id, version
            ),
            Self::FrameExported {
                workspace_id, surface_id, frame_seq, dmabuf_fd, blackout_bytes_zeroized, timestamp_ms,
            } => format!(
                "{{\"kind\":\"frame_exported\",\"workspace_id\":{},\"surface_id\":{},\"frame_seq\":{},\"dmabuf_fd\":{},\"blackout_bytes_zeroized\":{},\"timestamp_ms\":{}}}",
                workspace_id, surface_id, frame_seq, dmabuf_fd, blackout_bytes_zeroized, timestamp_ms
            ),
            Self::PasswordBlackoutApplied { workspace_id, surface_id, roi_count, zeroized_bytes } => format!(
                "{{\"kind\":\"password_blackout_applied\",\"workspace_id\":{},\"surface_id\":{},\"roi_count\":{},\"zeroized_bytes\":{}}}",
                workspace_id, surface_id, roi_count, zeroized_bytes
            ),
            Self::DirectScanoutChanged { workspace_id, active, reason } => {
                let mut esc = String::new();
                json_escape_into(reason, &mut esc);
                format!("{{\"kind\":\"direct_scanout_changed\",\"workspace_id\":{},\"active\":{},\"reason\":\"{}\"}}", workspace_id, active, esc)
            }
            Self::SeatTakeover {
                workspace_id, previous_owner, new_owner, lease_epoch, takeover_latency_us, yield_marker_ev_key_zero,
            } => format!(
                "{{\"kind\":\"seat_takeover\",\"workspace_id\":{},\"previous_owner\":\"{}\",\"new_owner\":\"{}\",\"lease_epoch\":{},\"takeover_latency_us\":{},\"yield_marker_ev_key_zero\":{}}}",
                workspace_id, previous_owner.as_str(), new_owner.as_str(), lease_epoch, takeover_latency_us, yield_marker_ev_key_zero
            ),
            Self::SeatHandback { workspace_id, lease_epoch, efference_baseline_reset } => format!(
                "{{\"kind\":\"seat_handback\",\"workspace_id\":{},\"lease_epoch\":{},\"efference_baseline_reset\":{}}}",
                workspace_id, lease_epoch, efference_baseline_reset
            ),
            Self::StaleInputDropped { workspace_id, packet_epoch, active_epoch } => format!(
                "{{\"kind\":\"stale_input_dropped\",\"workspace_id\":{},\"packet_epoch\":{},\"active_epoch\":{}}}",
                workspace_id, packet_epoch, active_epoch
            ),
            Self::ClipboardPolicyEvaluated { src_workspace, dst_workspace, mode, allowed, reason } => {
                let mut esc = String::new();
                json_escape_into(reason, &mut esc);
                format!(
                    "{{\"kind\":\"clipboard_policy_evaluated\",\"src_workspace\":{},\"dst_workspace\":{},\"mode\":\"{}\",\"allowed\":{},\"reason\":\"{}\"}}",
                    src_workspace, dst_workspace, mode.as_str(), allowed, esc
                )
            }
        }
    }
}

/// Deterministic compositor state snapshot for `/v1/os/compositor` & `--self-check`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompSnapshot {
    pub attached: bool,
    pub status: String,
    pub backend: CompBackendKind,
    pub wayland_display: String,
    pub socket_path: String,
    pub seat_owner: SeatOwner,
    pub lease_epoch: u64,
    pub direct_scanout: bool,
    pub target_refresh_hz: u16,
    pub pip_fps: u16,
    pub guard_mode: GuardMode,
    pub xwayland_running: bool,
    pub bound_protocols: Vec<CompProtocolId>,
    pub surfaces: Vec<WsSurfaceDescriptor>,
    pub stale_packets_dropped: u64,
    pub last_takeover_latency_us: u64,
    pub blackout_zeroizations_total: u64,
}

impl CompSnapshot {
    #[must_use]
    pub fn detached(socket_path: impl Into<String>) -> Self {
        Self {
            attached: false, status: "detached".to_owned(), backend: CompBackendKind::Sim,
            wayland_display: COMP_DEFAULT_WAYLAND_DISPLAY.to_owned(), socket_path: socket_path.into(),
            seat_owner: SeatOwner::AiParallel, lease_epoch: 1, direct_scanout: false,
            target_refresh_hz: COMP_DEFAULT_REFRESH_HZ, pip_fps: COMP_DEFAULT_PIP_FPS,
            guard_mode: GuardMode::Audit, xwayland_running: false, bound_protocols: Vec::new(),
            surfaces: Vec::new(), stale_packets_dropped: 0, last_takeover_latency_us: 0,
            blackout_zeroizations_total: 0,
        }
    }

    #[must_use]
    pub fn to_json(&self) -> String {
        let (mut st_esc, mut wd_esc, mut sp_esc) = (String::new(), String::new(), String::new());
        json_escape_into(&self.status, &mut st_esc);
        json_escape_into(&self.wayland_display, &mut wd_esc);
        json_escape_into(&self.socket_path, &mut sp_esc);
        let mut out = String::with_capacity(512 + self.surfaces.len() * 256);
        let _ = write!(
            out,
            "{{\"attached\":{},\"status\":\"{}\",\"backend\":\"{}\",\"wayland_display\":\"{}\",\"socket_path\":\"{}\",\"seat_owner\":\"{}\",\"lease_epoch\":{},\"direct_scanout\":{},\"target_refresh_hz\":{},\"pip_fps\":{},\"guard_mode\":\"{}\",\"xwayland_running\":{},\"stale_packets_dropped\":{},\"last_takeover_latency_us\":{},\"blackout_zeroizations_total\":{},\"bound_protocols\":[",
            self.attached, st_esc, self.backend.as_str(), wd_esc, sp_esc, self.seat_owner.as_str(),
            self.lease_epoch, self.direct_scanout, self.target_refresh_hz, self.pip_fps,
            self.guard_mode.as_str(), self.xwayland_running, self.stale_packets_dropped,
            self.last_takeover_latency_us, self.blackout_zeroizations_total
        );
        let mut protos = self.bound_protocols.clone();
        protos.sort();
        protos.dedup();
        for (i, p) in protos.iter().enumerate() {
            if i > 0 { out.push(','); }
            let _ = write!(out, "\"{}\"", p.as_str());
        }
        out.push_str("],\"surfaces\":[");
        let mut surfs = self.surfaces.clone();
        surfs.sort_by_key(|s| (s.workspace_id, s.surface_id));
        for (i, s) in surfs.iter().enumerate() {
            if i > 0 { out.push(','); }
            out.push_str(&s.to_json());
        }
        out.push_str("]}");
        out
    }
}

/// Pure-Rust RFC 8259 string escaping helper (`0` external crates).
pub fn json_escape_into(raw: &str, out: &mut String) {
    for ch in raw.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let code = c as u32;
                let hex = b"0123456789abcdef";
                out.push_str("\\u00");
                out.push(hex[((code >> 4) & 0xF) as usize] as char);
                out.push(hex[(code & 0xF) as usize] as char);
            }
            c => out.push(c),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_protocol_ids_and_seat_owner_roundtrip() {
        assert_eq!(CompProtocolId::ALL.len(), 8);
        for proto in CompProtocolId::ALL {
            assert_eq!(CompProtocolId::from_u8(proto.as_u8()), Some(proto));
            assert_eq!(CompProtocolId::parse_str(proto.as_str()), Some(proto));
            assert_eq!(CompProtocolId::parse_str(proto.wire_interface()), Some(proto));
            assert!(proto.max_version() >= 1);
        }
        for owner in [SeatOwner::AiParallel, SeatOwner::HumanTakeover] {
            assert_eq!(SeatOwner::from_u8(owner.as_u8()), Some(owner));
            assert_eq!(SeatOwner::parse_str(owner.as_str()), Some(owner));
        }
    }

    #[test]
    fn test_password_roi_validation_and_pixel_zeroization() {
        let mut frame = vec![0xA5u8; 64 * 32 * 4];
        let roi = PasswordRoiBlackout::new(10, 8, 4, 16, 8);
        let wiped = roi.zeroize_pixels(&mut frame, 64, 32, 64 * 4, 4).unwrap();
        assert_eq!(wiped, 16 * 8 * 4);
        assert_eq!(roi.verify_zeroized(&frame, 64, 32, 64 * 4, 4), Ok(true));
        assert_eq!(frame[0], 0xA5);
        assert_eq!(frame[(31 * 64 + 63) * 4], 0xA5);

        let bad = PasswordRoiBlackout::new(10, 60, 4, 8, 8);
        let mut frame2 = vec![0x77u8; 64 * 32 * 4];
        assert!(matches!(
            bad.zeroize_pixels(&mut frame2, 64, 32, 64 * 4, 4),
            Err(CompWireError::BlackoutOutOfBounds { .. })
        ));
        assert!(frame2.iter().all(|&b| b == 0x77));
    }

    #[test]
    fn test_comp_snapshot_deterministic_json() {
        let mut snap = CompSnapshot::detached("/run/daehan/daehan-comp.sock");
        snap.attached = true;
        snap.status = "sim_ready".to_owned();
        snap.bound_protocols = vec![
            CompProtocolId::DaehanAiSurfaceV1,
            CompProtocolId::WlCore,
            CompProtocolId::XdgShell,
        ];
        let j1 = snap.to_json();
        assert_eq!(j1, snap.to_json());
        assert!(j1.contains("\"attached\":true"));
        assert!(j1.contains("\"wl_compositor/shm/seat/output\",\"xdg_shell\",\"daehan_ai_surface_v1\""));
    }

    #[test]
    fn test_nv12_password_roi_neutralizes_y_and_uv_planes() {
        let (w, h, stride) = (64u32, 32u32, 64u32);
        let y_len = (stride * h) as usize;
        let mut frame = vec![0xE5u8; y_len + (stride * (h / 2)) as usize];
        let roi = PasswordRoiBlackout::new(11, 3, 5, 5, 3);
        let wiped = zeroize_password_rois_for_fourcc(&[roi], &mut frame, w, h, stride, COMP_FOURCC_NV12).unwrap();
        assert_eq!(wiped, 5 * 3 + 2 * 6);
        assert_eq!(roi.verify_zeroized_for_fourcc(&frame, w, h, stride, COMP_FOURCC_NV12), Ok(true));
        frame[y_len + 2 * (stride as usize) + 2] = 0x11;
        assert_eq!(roi.verify_zeroized_for_fourcc(&frame, w, h, stride, COMP_FOURCC_NV12), Ok(false));
    }
}
