// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Safe DMA-BUF zero-copy CUDA external-memory importer (`0 unsafe`).
//!
//! All dynamic `dlsym` FFI (`cuImportExternalMemory`, `cuExternalMemoryGetMappedBuffer`,
//! `cuDestroyExternalMemory`) and RAII `Drop` cleanup live strictly inside `cuda_driver_ffi.rs`.
//! This module enforces fail-closed descriptor validation and clean `CpuFallback` telemetry.

use core::fmt;

use daehan_contract::os_bus::{ParallelWorkspaceId, MAX_PARALLEL_WORKSPACES};
use daehan_core::fovea_tiles::{ActionRoiHint, TileRect};
use daehan_core::multiws_fovea_sched::{
    MultiWsFoveaScheduler, MultiWsTickReport, WsFrameInput,
};

use crate::cuda_driver_ffi::{CudaDriverApi, CudaImportedExternalMemory};

/// Maximum validated frame dimension (`16,384` px) to prevent integer overflow / absurd allocations.
pub const MAX_DMABUF_FRAME_DIM: u32 = 16_384;

/// FourCC code for `DRM_FORMAT_XRGB8888` (`'X','R','2','4'`).
pub const DRM_FORMAT_XRGB8888: u32 = u32::from_le_bytes(*b"XR24");
/// FourCC code for `DRM_FORMAT_ARGB8888` (`'A','R','2','4'`).
pub const DRM_FORMAT_ARGB8888: u32 = u32::from_le_bytes(*b"AR24");
/// FourCC code for `DRM_FORMAT_NV12` (`'N','V','1','2'`).
pub const DRM_FORMAT_NV12: u32 = u32::from_le_bytes(*b"NV12");

/// Descriptor for an externally exported Linux DMA-BUF video/compositor frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DmabufFrameDesc {
    pub fd: i32,
    pub width: u32,
    pub height: u32,
    pub stride_bytes: u32,
    pub size_bytes: u64,
    pub offset_bytes: u64,
    pub fourcc: u32,
}

/// Active import transport mode chosen for a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DmabufImportMode {
    ZeroCopyCuda,
    CpuFallback,
}

/// Cumulative runtime telemetry for [`DmabufZeroCopyImporter`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DmabufImportTelemetry {
    pub imports_attempted: u64,
    pub zero_copy_succeeded: u64,
    pub fallback_count: u64,
    pub last_error: Option<String>,
    pub last_device_ptr: u64,
}

/// Fail-closed validation or runtime import error for DMA-BUF frames.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DmabufImportError {
    InvalidFd { fd: i32 },
    InvalidDimensions { width: u32, height: u32 },
    StrideTooSmall { stride_bytes: u32, width: u32 },
    ZeroSize,
    SizeOverflow,
    BufferTooSmall {
        size_bytes: u64,
        offset_bytes: u64,
        required_plane_bytes: u64,
    },
    CudaImportUnavailable { reason: String },
}

impl fmt::Display for DmabufImportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidFd { fd } => write!(f, "invalid DMA-BUF fd ({fd} < 0)"),
            Self::InvalidDimensions { width, height } => {
                write!(f, "invalid DMA-BUF frame dimensions ({width}x{height})")
            }
            Self::StrideTooSmall {
                stride_bytes,
                width,
            } => write!(
                f,
                "DMA-BUF stride_bytes ({stride_bytes}) < width ({width})"
            ),
            Self::ZeroSize => write!(f, "DMA-BUF size_bytes must be non-zero"),
            Self::SizeOverflow => write!(f, "DMA-BUF plane byte size arithmetic overflow"),
            Self::BufferTooSmall {
                size_bytes,
                offset_bytes,
                required_plane_bytes,
            } => write!(
                f,
                "DMA-BUF size_bytes ({size_bytes}) < offset ({offset_bytes}) + plane ({required_plane_bytes})"
            ),
            Self::CudaImportUnavailable { reason } => {
                write!(f, "CUDA zero-copy DMA-BUF import unavailable: {reason}")
            }
        }
    }
}

impl std::error::Error for DmabufImportError {}

/// Imported frame handle holding either a live RAII CUDA external-memory mapping or a clean
/// `CpuFallback` marker.
#[derive(Debug)]
pub struct DmabufImportedFrame {
    pub mode: DmabufImportMode,
    pub desc: DmabufFrameDesc,
    pub device_ptr: u64,
    _cuda_mem: Option<CudaImportedExternalMemory>,
}

impl DmabufImportedFrame {
    #[inline]
    #[must_use]
    pub const fn mode(&self) -> DmabufImportMode {
        self.mode
    }

    #[inline]
    #[must_use]
    pub const fn device_ptr(&self) -> u64 {
        self.device_ptr
    }

    #[inline]
    #[must_use]
    pub const fn is_zero_copy(&self) -> bool {
        matches!(self.mode, DmabufImportMode::ZeroCopyCuda) && self.device_ptr != 0
    }
}

/// Safe DMA-BUF zero-copy importer delegating CUDA Driver FFI strictly to [`CudaDriverApi`].
pub struct DmabufZeroCopyImporter {
    api: CudaDriverApi,
    telemetry: DmabufImportTelemetry,
}

impl Default for DmabufZeroCopyImporter {
    fn default() -> Self {
        Self::new()
    }
}

impl DmabufZeroCopyImporter {
    /// Create an importer probing runtime `libcuda.so.1` external memory symbols cleanly.
    #[must_use]
    pub fn new() -> Self {
        Self::with_api(CudaDriverApi::probe_runtime())
    }

    /// Create an importer with an explicit [`CudaDriverApi`] instance (e.g., `unavailable()`).
    #[must_use]
    pub fn with_api(api: CudaDriverApi) -> Self {
        Self {
            api,
            telemetry: DmabufImportTelemetry::default(),
        }
    }

    /// Returns `true` iff runtime CUDA external memory symbols are loaded.
    #[inline]
    #[must_use]
    pub fn supports_zero_copy(&self) -> bool {
        self.api.supports_dmabuf_external_memory()
    }

    /// Read cumulative import & fallback telemetry.
    #[inline]
    #[must_use]
    pub const fn telemetry(&self) -> &DmabufImportTelemetry {
        &self.telemetry
    }

    /// Fail-closed validation of [`DmabufFrameDesc`] geometry and bounds.
    pub fn validate_desc(desc: &DmabufFrameDesc) -> Result<u64, DmabufImportError> {
        if desc.fd < 0 {
            return Err(DmabufImportError::InvalidFd { fd: desc.fd });
        }
        if desc.width == 0
            || desc.height == 0
            || desc.width > MAX_DMABUF_FRAME_DIM
            || desc.height > MAX_DMABUF_FRAME_DIM
        {
            return Err(DmabufImportError::InvalidDimensions {
                width: desc.width,
                height: desc.height,
            });
        }
        let min_stride = match desc.fourcc {
            DRM_FORMAT_XRGB8888 | DRM_FORMAT_ARGB8888 => desc
                .width
                .checked_mul(4)
                .ok_or(DmabufImportError::SizeOverflow)?,
            _ => desc.width,
        };
        if desc.stride_bytes < min_stride {
            return Err(DmabufImportError::StrideTooSmall {
                stride_bytes: desc.stride_bytes,
                width: desc.width,
            });
        }
        if desc.size_bytes == 0 {
            return Err(DmabufImportError::ZeroSize);
        }
        let luma_plane_bytes = u64::from(desc.stride_bytes)
            .checked_mul(u64::from(desc.height))
            .ok_or(DmabufImportError::SizeOverflow)?;
        let required_plane_bytes = if desc.fourcc == DRM_FORMAT_NV12 {
            let uv_rows = (u64::from(desc.height) + 1) / 2;
            let uv_bytes = u64::from(desc.stride_bytes)
                .checked_mul(uv_rows)
                .ok_or(DmabufImportError::SizeOverflow)?;
            luma_plane_bytes
                .checked_add(uv_bytes)
                .ok_or(DmabufImportError::SizeOverflow)?
        } else {
            luma_plane_bytes
        };
        let required_total = desc
            .offset_bytes
            .checked_add(required_plane_bytes)
            .ok_or(DmabufImportError::SizeOverflow)?;
        if desc.size_bytes < required_total {
            return Err(DmabufImportError::BufferTooSmall {
                size_bytes: desc.size_bytes,
                offset_bytes: desc.offset_bytes,
                required_plane_bytes,
            });
        }
        Ok(required_plane_bytes)
    }

    /// Attempt strict zero-copy CUDA import.
    ///
    /// Fails closed on invalid descriptors or unavailable CUDA external memory symbols while
    /// updating [`DmabufImportTelemetry`].
    pub fn import_frame(
        &mut self,
        desc: &DmabufFrameDesc,
    ) -> Result<DmabufImportedFrame, DmabufImportError> {
        self.telemetry.imports_attempted = self.telemetry.imports_attempted.saturating_add(1);
        if let Err(err) = Self::validate_desc(desc) {
            self.telemetry.fallback_count = self.telemetry.fallback_count.saturating_add(1);
            self.telemetry.last_error = Some(err.to_string());
            self.telemetry.last_device_ptr = 0;
            return Err(err);
        }

        match self
            .api
            .import_dmabuf_fd(desc.fd, desc.size_bytes, desc.offset_bytes)
        {
            Ok(mem) => {
                let d_ptr = mem.device_ptr();
                self.telemetry.zero_copy_succeeded =
                    self.telemetry.zero_copy_succeeded.saturating_add(1);
                self.telemetry.last_error = None;
                self.telemetry.last_device_ptr = d_ptr;
                Ok(DmabufImportedFrame {
                    mode: DmabufImportMode::ZeroCopyCuda,
                    desc: *desc,
                    device_ptr: d_ptr,
                    _cuda_mem: Some(mem),
                })
            }
            Err(reason) => {
                self.telemetry.fallback_count = self.telemetry.fallback_count.saturating_add(1);
                self.telemetry.last_error = Some(reason.clone());
                self.telemetry.last_device_ptr = 0;
                Err(DmabufImportError::CudaImportUnavailable { reason })
            }
        }
    }

    /// Attempt zero-copy CUDA import with graceful [`DmabufImportMode::CpuFallback`] degradation.
    ///
    /// Still fails closed (`Err`) on invalid [`DmabufFrameDesc`] inputs (`fd < 0`, zero dims,
    /// short stride, insufficient `size_bytes`). On valid descriptors where CUDA external memory
    /// is unavailable or fails at driver level, records fallback telemetry and returns
    /// `Ok(DmabufImportedFrame { mode: DmabufImportMode::CpuFallback, .. })`.
    pub fn import_frame_or_fallback(
        &mut self,
        desc: &DmabufFrameDesc,
    ) -> Result<DmabufImportedFrame, DmabufImportError> {
        match self.import_frame(desc) {
            Ok(frame) => Ok(frame),
            Err(DmabufImportError::CudaImportUnavailable { .. }) => Ok(DmabufImportedFrame {
                mode: DmabufImportMode::CpuFallback,
                desc: *desc,
                device_ptr: 0,
                _cuda_mem: None,
            }),
            Err(validation_err) => Err(validation_err),
        }
    }

    /// Batch-import up to `MAX_PARALLEL_WORKSPACES` (`WS1..WS8`) DMA-BUF descriptors safely.
    ///
    /// Every valid descriptor delegates to [`Self::import_frame_or_fallback`], preserving the
    /// safe `dup(fd)` invariant inside `cuda_driver_ffi.rs` (`0` `unsafe` in this module).
    /// Invalid descriptors are rejected fail-closed into `rejected` without aborting healthy slots.
    #[must_use]
    pub fn import_multiws_batch(
        &mut self,
        batch: &MultiWsFrameBatch<'_>,
    ) -> (
        Vec<MultiWsImportedSlot>,
        Vec<(ParallelWorkspaceId, DmabufImportError)>,
    ) {
        let mut imported = Vec::with_capacity(batch.slots.len());
        let mut rejected = Vec::new();
        for slot in &batch.slots {
            match self.import_frame_or_fallback(&slot.desc) {
                Ok(frame) => imported.push(MultiWsImportedSlot {
                    ws_id: slot.ws_id,
                    frame,
                }),
                Err(err) => rejected.push((slot.ws_id, err)),
            }
        }
        (imported, rejected)
    }

    /// Import a multi-workspace (`WS1..WS8`) DMA-BUF batch and schedule `27L ViT` fovea tiles via
    /// [`MultiWsFoveaScheduler`] (`0` `unsafe`, safe `dup(fd)` invariant preserved).
    ///
    /// When `scheduler.is_quiesced()` is true (Game Mode or fullscreen `WS0`), skips CUDA external
    /// memory import (`0` GPU ViT work, `0` silent model unload) while still validating descriptors
    /// fail-closed.
    #[must_use]
    pub fn schedule_multiws_fovea(
        &mut self,
        scheduler: &mut MultiWsFoveaScheduler,
        batch: &MultiWsFrameBatch<'_>,
    ) -> MultiWsScheduledBatch {
        if scheduler.is_quiesced() {
            let mut rejected_slots = Vec::new();
            for slot in &batch.slots {
                if let Err(err) = Self::validate_desc(&slot.desc) {
                    rejected_slots.push((slot.ws_id, err));
                }
            }
            let schedule = scheduler.schedule_tick(batch.now_ms, &[]);
            return MultiWsScheduledBatch {
                imported_slots: Vec::new(),
                rejected_slots,
                schedule,
            };
        }

        let mut imported_slots = Vec::with_capacity(batch.slots.len());
        let mut rejected_slots = Vec::new();
        let mut ws_inputs = Vec::with_capacity(batch.slots.len());
        for slot in &batch.slots {
            match self.import_frame_or_fallback(&slot.desc) {
                Ok(frame) => {
                    ws_inputs.push(WsFrameInput {
                        ws_id: slot.ws_id,
                        width: frame.desc.width,
                        height: frame.desc.height,
                        luma: slot.luma,
                        fovea_roi: slot.fovea_roi,
                        expected_actions: slot.expected_actions,
                        focus_prior: slot.focus_prior,
                        modal_alert_hint: slot.modal_alert_hint,
                    });
                    imported_slots.push(MultiWsImportedSlot {
                        ws_id: slot.ws_id,
                        frame,
                    });
                }
                Err(err) => rejected_slots.push((slot.ws_id, err)),
            }
        }
        let schedule = scheduler.schedule_tick(batch.now_ms, &ws_inputs);
        MultiWsScheduledBatch {
            imported_slots,
            rejected_slots,
            schedule,
        }
    }
}

/// One workspace slot (`WS1..WS8`) inside a [`MultiWsFrameBatch`].
#[derive(Debug, Clone)]
pub struct MultiWsFrameSlot<'a> {
    pub ws_id: ParallelWorkspaceId,
    pub desc: DmabufFrameDesc,
    pub luma: &'a [u8],
    pub fovea_roi: Option<TileRect>,
    pub expected_actions: &'a [ActionRoiHint],
    pub focus_prior: f64,
    pub modal_alert_hint: bool,
}

/// Validated multi-workspace (`WS1..WS8`) DMA-BUF frame batch for fovea scheduling (`0` unsafe).
#[derive(Debug, Clone)]
pub struct MultiWsFrameBatch<'a> {
    pub now_ms: u64,
    pub slots: Vec<MultiWsFrameSlot<'a>>,
}

impl<'a> MultiWsFrameBatch<'a> {
    #[must_use]
    pub fn new(now_ms: u64) -> Self {
        Self {
            now_ms,
            slots: Vec::with_capacity(MAX_PARALLEL_WORKSPACES),
        }
    }

    /// Construct a batch validating `ws_id in 1..=8`, uniqueness, and `<= 8` slot ceiling.
    pub fn with_slots(
        now_ms: u64,
        slots: Vec<MultiWsFrameSlot<'a>>,
    ) -> Result<Self, DmabufImportError> {
        let mut batch = Self::new(now_ms);
        for slot in slots {
            batch.push_slot(slot)?;
        }
        Ok(batch)
    }

    /// Append one workspace slot, rejecting invalid/duplicate `ws_id` or `> 8` slots fail-closed.
    pub fn push_slot(&mut self, slot: MultiWsFrameSlot<'a>) -> Result<(), DmabufImportError> {
        if !slot.ws_id.is_valid()
            || self.slots.len() >= MAX_PARALLEL_WORKSPACES
            || self.slots.iter().any(|s| s.ws_id == slot.ws_id)
        {
            return Err(DmabufImportError::InvalidDimensions {
                width: u32::from(slot.ws_id.get()),
                height: 0,
            });
        }
        self.slots.push(slot);
        Ok(())
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }
}

/// Imported DMA-BUF slot paired with its owning [`ParallelWorkspaceId`].
#[derive(Debug)]
pub struct MultiWsImportedSlot {
    pub ws_id: ParallelWorkspaceId,
    pub frame: DmabufImportedFrame,
}

/// Combined result of multi-WS DMA-BUF batch import and Whittle-AoII fovea scheduling.
#[derive(Debug)]
pub struct MultiWsScheduledBatch {
    pub imported_slots: Vec<MultiWsImportedSlot>,
    pub rejected_slots: Vec<(ParallelWorkspaceId, DmabufImportError)>,
    pub schedule: MultiWsTickReport,
}

impl MultiWsScheduledBatch {
    #[inline]
    #[must_use]
    pub fn zero_copy_slot_count(&self) -> usize {
        self.imported_slots
            .iter()
            .filter(|s| s.frame.is_zero_copy())
            .count()
    }

    #[inline]
    #[must_use]
    pub fn cpu_fallback_slot_count(&self) -> usize {
        self.imported_slots
            .iter()
            .filter(|s| matches!(s.frame.mode(), DmabufImportMode::CpuFallback))
            .count()
    }

    #[inline]
    #[must_use]
    pub fn all_slots_valid(&self) -> bool {
        self.rejected_slots.is_empty()
    }
}

/// Safe free-function entry point wiring [`DmabufZeroCopyImporter`] and [`MultiWsFoveaScheduler`].
#[must_use]
pub fn schedule_multiws_fovea(
    importer: &mut DmabufZeroCopyImporter,
    scheduler: &mut MultiWsFoveaScheduler,
    batch: &MultiWsFrameBatch<'_>,
) -> MultiWsScheduledBatch {
    importer.schedule_multiws_fovea(scheduler, batch)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_desc() -> DmabufFrameDesc {
        DmabufFrameDesc {
            fd: 7,
            width: 1280,
            height: 768,
            stride_bytes: 1280 * 4,
            size_bytes: 1280 * 4 * 768,
            offset_bytes: 0,
            fourcc: DRM_FORMAT_XRGB8888,
        }
    }

    #[test]
    fn test_descriptor_validation_fail_closed() {
        let mut d = valid_desc();
        assert!(DmabufZeroCopyImporter::validate_desc(&d).is_ok());

        d.fd = -1;
        assert_eq!(
            DmabufZeroCopyImporter::validate_desc(&d),
            Err(DmabufImportError::InvalidFd { fd: -1 })
        );

        let mut d_stride = valid_desc();
        d_stride.stride_bytes = 640;
        assert!(matches!(
            DmabufZeroCopyImporter::validate_desc(&d_stride),
            Err(DmabufImportError::StrideTooSmall { .. })
        ));

        let mut d_small = valid_desc();
        d_small.size_bytes = 1024;
        assert!(matches!(
            DmabufZeroCopyImporter::validate_desc(&d_small),
            Err(DmabufImportError::BufferTooSmall { .. })
        ));
    }

    #[test]
    fn test_cpu_fallback_telemetry_when_driver_unavailable() {
        let mut imp = DmabufZeroCopyImporter::with_api(CudaDriverApi::unavailable());
        assert!(!imp.supports_zero_copy());

        let frame = imp
            .import_frame_or_fallback(&valid_desc())
            .expect("valid desc degrades to CpuFallback");
        assert_eq!(frame.mode(), DmabufImportMode::CpuFallback);
        assert_eq!(frame.device_ptr(), 0);
        assert!(!frame.is_zero_copy());
        assert_eq!(imp.telemetry().imports_attempted, 1);
        assert_eq!(imp.telemetry().zero_copy_succeeded, 0);
        assert_eq!(imp.telemetry().fallback_count, 1);
        assert!(imp.telemetry().last_error.is_some());
    }

    #[test]
    fn test_multiws_batch_bounds_and_quiesce_wiring() {
        let mut imp = DmabufZeroCopyImporter::with_api(CudaDriverApi::unavailable());
        let mut sched = MultiWsFoveaScheduler::default();
        let luma = vec![42u8; 256 * 128];
        let desc = DmabufFrameDesc {
            fd: 9,
            width: 256,
            height: 128,
            stride_bytes: 256 * 4,
            size_bytes: 256 * 4 * 128,
            offset_bytes: 0,
            fourcc: DRM_FORMAT_XRGB8888,
        };
        let mut batch = MultiWsFrameBatch::new(100);
        let ws1 = ParallelWorkspaceId::new(1).unwrap();
        let slot = MultiWsFrameSlot {
            ws_id: ws1,
            desc,
            luma: &luma,
            fovea_roi: None,
            expected_actions: &[],
            focus_prior: 1.0,
            modal_alert_hint: false,
        };
        batch.push_slot(slot.clone()).expect("ws1 ok");
        assert!(batch.push_slot(slot).is_err(), "duplicate ws_id rejected");

        let out = schedule_multiws_fovea(&mut imp, &mut sched, &batch);
        assert!(out.all_slots_valid() && out.cpu_fallback_slot_count() == 1);
        assert!(out.schedule.conservation_ok && !out.schedule.quiesced);

        sched.set_game_mode_active(true);
        let q = imp.schedule_multiws_fovea(&mut sched, &batch);
        assert!(q.schedule.quiesced && q.schedule.gpu_share_pct == 0.0 && q.imported_slots.is_empty());
    }
}
