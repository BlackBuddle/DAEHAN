// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `WS1..WS8` 60 FPS zero-copy `DMA-BUF` PiP frame registry, pre-export password ROI blackout
//! zeroization, and fullscreen `WS0` `144 Hz` Direct Scanout eligibility detector
//! (`0` unsafe, `0` `std::net`, `0` external crates).

use core::fmt;
use std::collections::BTreeMap;

use daehan_contract::comp_wire::{
    expected_bpp_for_fourcc, zeroize_password_rois_for_fourcc, AiSurfaceEvent, CompWireError,
    PasswordRoiBlackout, WsSurfaceDescriptor, COMP_DEFAULT_PIP_FPS, COMP_DEFAULT_REFRESH_HZ,
    COMP_MAX_BLACKOUT_ROIS, COMP_MAX_PIP_FPS,
};
use daehan_contract::os_bus::MAX_PARALLEL_WORKSPACES;

/// Fail-closed errors from PiP frame export and password ROI enforcement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PipError {
    InvalidPipWorkspaceId { workspace_id: u8 },
    Wire(CompWireError),
    BlackoutResidualBytesDetected { workspace_id: u8, roi_index: usize },
    TooManyRois { workspace_id: u8, count: usize },
}

impl From<CompWireError> for PipError {
    fn from(e: CompWireError) -> Self {
        Self::Wire(e)
    }
}

impl fmt::Display for PipError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPipWorkspaceId { workspace_id } => {
                write!(
                    f,
                    "invalid PiP workspace_id {workspace_id} (expected 1..={MAX_PARALLEL_WORKSPACES})"
                )
            }
            Self::Wire(e) => write!(f, "PiP wire validation failed: {e}"),
            Self::BlackoutResidualBytesDetected {
                workspace_id,
                roi_index,
            } => write!(
                f,
                "fail-closed abort: non-zero residual byte in ws{workspace_id} password ROI #{roi_index}"
            ),
            Self::TooManyRois {
                workspace_id,
                count,
            } => write!(
                f,
                "ws{workspace_id} password ROI count {count} exceeds ceiling {COMP_MAX_BLACKOUT_ROIS}"
            ),
        }
    }
}

impl std::error::Error for PipError {}

/// Canonical reason explaining the `WS0` Direct Scanout decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectScanoutReason {
    EligibleFullscreenDmabuf,
    NoActiveWs0Surface,
    NotFullscreen,
    ResolutionMismatch,
    NonOpaqueSurface,
    NoScanoutCapableDmabuf,
    OccludedByLayerShellOverlay,
    PipOverlayActiveOnWs0,
    PasswordBlackoutRequiresCompositing,
}

impl DirectScanoutReason {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EligibleFullscreenDmabuf => "eligible_fullscreen_dmabuf",
            Self::NoActiveWs0Surface => "no_active_ws0_surface",
            Self::NotFullscreen => "not_fullscreen",
            Self::ResolutionMismatch => "resolution_mismatch",
            Self::NonOpaqueSurface => "non_opaque_surface",
            Self::NoScanoutCapableDmabuf => "no_scanout_capable_dmabuf",
            Self::OccludedByLayerShellOverlay => "occluded_by_layer_shell_overlay",
            Self::PipOverlayActiveOnWs0 => "pip_overlay_active_on_ws0",
            Self::PasswordBlackoutRequiresCompositing => "password_blackout_requires_compositing",
        }
    }
}

/// Result of evaluating fullscreen `WS0` Direct Scanout eligibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectScanoutDecision {
    pub eligible: bool,
    pub reason: DirectScanoutReason,
    pub target_refresh_hz: u16,
}

/// Receipt returned after a validated zero-copy `DMA-BUF` PiP export.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipExportReceipt {
    pub workspace_id: u8,
    pub surface_id: u32,
    pub frame_seq: u64,
    pub zero_copy_dmabuf: bool,
    pub dmabuf_fd: i32,
    pub blackout_applied: bool,
    pub blackout_roi_count: usize,
    pub blackout_zeroized_bytes: usize,
    pub paced_within_budget: bool,
    pub timestamp_ms: u64,
}

/// Per-workspace PiP frame state tracked for `WS1..WS8`.
#[derive(Debug, Clone)]
pub struct PipWorkspaceSlot {
    pub workspace_id: u8,
    pub latest_surface: Option<WsSurfaceDescriptor>,
    pub registered_password_rois: Vec<PasswordRoiBlackout>,
    pub frame_seq: u64,
    pub last_export_ms: u64,
    pub total_exports: u64,
    pub total_zeroized_bytes: u64,
}

impl PipWorkspaceSlot {
    const fn new(workspace_id: u8) -> Self {
        Self {
            workspace_id,
            latest_surface: None,
            registered_password_rois: Vec::new(),
            frame_seq: 0,
            last_export_ms: 0,
            total_exports: 0,
            total_zeroized_bytes: 0,
        }
    }
}

/// Registry for `WS1..WS8` 60 FPS 0-copy `DMA-BUF` PiP exports + `WS0` Direct Scanout detector.
#[derive(Debug)]
pub struct PipObserverRegistry {
    slots: BTreeMap<u8, PipWorkspaceSlot>,
    target_pip_fps: u16,
    target_refresh_hz: u16,
    last_direct_scanout: bool,
    blackout_zeroizations_total: u64,
}

impl Default for PipObserverRegistry {
    fn default() -> Self {
        Self::new(COMP_DEFAULT_PIP_FPS, COMP_DEFAULT_REFRESH_HZ)
    }
}

impl PipObserverRegistry {
    #[must_use]
    pub fn new(target_pip_fps: u16, target_refresh_hz: u16) -> Self {
        let mut slots = BTreeMap::new();
        for ws in 1..=(MAX_PARALLEL_WORKSPACES as u8) {
            slots.insert(ws, PipWorkspaceSlot::new(ws));
        }
        Self {
            slots,
            target_pip_fps: target_pip_fps.clamp(1, COMP_MAX_PIP_FPS),
            target_refresh_hz: target_refresh_hz.max(30),
            last_direct_scanout: false,
            blackout_zeroizations_total: 0,
        }
    }

    #[must_use]
    pub const fn target_pip_fps(&self) -> u16 {
        self.target_pip_fps
    }

    #[must_use]
    pub const fn min_frame_interval_ms(&self) -> u64 {
        1000 / (self.target_pip_fps as u64)
    }

    #[must_use]
    pub const fn direct_scanout_active(&self) -> bool {
        self.last_direct_scanout
    }

    #[must_use]
    pub const fn blackout_zeroizations_total(&self) -> u64 {
        self.blackout_zeroizations_total
    }

    #[must_use]
    pub fn slot(&self, workspace_id: u8) -> Option<&PipWorkspaceSlot> {
        self.slots.get(&workspace_id)
    }

    /// Registers a password ROI blackout on `WS1..WS8` that will be zeroized before every PiP export.
    pub fn register_password_roi(
        &mut self,
        workspace_id: u8,
        roi: PasswordRoiBlackout,
    ) -> Result<(), PipError> {
        let slot = self
            .slots
            .get_mut(&workspace_id)
            .ok_or(PipError::InvalidPipWorkspaceId { workspace_id })?;
        if slot.registered_password_rois.len() >= COMP_MAX_BLACKOUT_ROIS {
            return Err(PipError::TooManyRois {
                workspace_id,
                count: slot.registered_password_rois.len() + 1,
            });
        }
        slot.registered_password_rois.push(roi);
        Ok(())
    }

    /// Clears explicitly registered password ROIs on `WS1..WS8`.
    pub fn clear_password_rois(&mut self, workspace_id: u8) -> Result<(), PipError> {
        let slot = self
            .slots
            .get_mut(&workspace_id)
            .ok_or(PipError::InvalidPipWorkspaceId { workspace_id })?;
        slot.registered_password_rois.clear();
        Ok(())
    }

    /// Exports a `WS1..WS8` PiP frame after mandatory fail-closed password ROI zeroization
    /// (`0` residual non-zero bytes guaranteed BEFORE frame publication).
    pub fn export_pip_frame(
        &mut self,
        workspace_id: u8,
        frame_pixels: &mut [u8],
        mut desc: WsSurfaceDescriptor,
        bpp: u32,
        now_ms: u64,
        events_out: &mut Vec<AiSurfaceEvent>,
    ) -> Result<PipExportReceipt, PipError> {
        if workspace_id < 1 || usize::from(workspace_id) > MAX_PARALLEL_WORKSPACES {
            return Err(PipError::InvalidPipWorkspaceId { workspace_id });
        }
        desc.workspace_id = workspace_id;
        desc.validate()?;
        let expected_bpp = expected_bpp_for_fourcc(desc.fourcc)?;
        if bpp != expected_bpp {
            return Err(PipError::Wire(CompWireError::FourccBppMismatch {
                fourcc: desc.fourcc,
                expected_bpp,
                actual_bpp: bpp,
            }));
        }

        let slot = self
            .slots
            .get_mut(&workspace_id)
            .ok_or(PipError::InvalidPipWorkspaceId { workspace_id })?;

        let mut merged_rois = desc.password_rois.clone();
        for &roi in &slot.registered_password_rois {
            if !merged_rois.contains(&roi) {
                merged_rois.push(roi);
            }
        }
        if merged_rois.len() > COMP_MAX_BLACKOUT_ROIS {
            return Err(PipError::TooManyRois {
                workspace_id,
                count: merged_rois.len(),
            });
        }

        // Step 1: Mandatory fail-closed FourCC-aware zeroization BEFORE export
        // (`XRGB8888`/`ARGB8888` 4 B/px `0x00`; `NV12` `Y=0x00` + 2x2 subsampled `UV=0x80`).
        let zeroized_bytes = if merged_rois.is_empty() {
            0
        } else {
            zeroize_password_rois_for_fourcc(
                &merged_rois,
                frame_pixels,
                desc.width,
                desc.height,
                desc.stride_bytes,
                desc.fourcc,
            )?
        };

        // Step 2: Mandatory post-zeroization verification (`0` residual bytes / neutral UV).
        for (idx, roi) in merged_rois.iter().enumerate() {
            let clean = roi.verify_zeroized_for_fourcc(
                frame_pixels,
                desc.width,
                desc.height,
                desc.stride_bytes,
                desc.fourcc,
            )?;
            if !clean {
                return Err(PipError::BlackoutResidualBytesDetected {
                    workspace_id,
                    roi_index: idx,
                });
            }
        }

        let active_roi_count = merged_rois.iter().filter(|r| r.active).count();
        let blackout_applied = active_roi_count > 0;
        if blackout_applied {
            self.blackout_zeroizations_total = self.blackout_zeroizations_total.saturating_add(1);
            events_out.push(AiSurfaceEvent::PasswordBlackoutApplied {
                workspace_id,
                surface_id: desc.surface_id,
                roi_count: active_roi_count,
                zeroized_bytes,
            });
        }

        let min_interval = 1000 / u64::from(self.target_pip_fps);
        let paced_within_budget =
            slot.total_exports == 0 || now_ms.saturating_sub(slot.last_export_ms) >= min_interval;

        slot.frame_seq = slot.frame_seq.saturating_add(1);
        slot.last_export_ms = now_ms;
        slot.total_exports = slot.total_exports.saturating_add(1);
        slot.total_zeroized_bytes = slot
            .total_zeroized_bytes
            .saturating_add(zeroized_bytes as u64);

        desc.frame_seq = slot.frame_seq;
        desc.last_frame_ms = now_ms;
        desc.blackout_active = blackout_applied;
        desc.password_rois = merged_rois;
        let dmabuf_fd = desc.dmabuf_fd;
        let zero_copy_dmabuf = dmabuf_fd >= 0;
        let surface_id = desc.surface_id;
        let frame_seq = desc.frame_seq;
        slot.latest_surface = Some(desc);

        events_out.push(AiSurfaceEvent::FrameExported {
            workspace_id,
            surface_id,
            frame_seq,
            dmabuf_fd,
            blackout_bytes_zeroized: zeroized_bytes,
            timestamp_ms: now_ms,
        });

        Ok(PipExportReceipt {
            workspace_id,
            surface_id,
            frame_seq,
            zero_copy_dmabuf,
            dmabuf_fd,
            blackout_applied,
            blackout_roi_count: active_roi_count,
            blackout_zeroized_bytes: zeroized_bytes,
            paced_within_budget,
            timestamp_ms: now_ms,
        })
    }

    /// Evaluates whether primary fullscreen `WS0` qualifies for zero-copy `144 Hz` Direct Scanout.
    pub fn evaluate_ws0_direct_scanout(
        &mut self,
        ws0: Option<&WsSurfaceDescriptor>,
        output_width: u32,
        output_height: u32,
        occluding_layer_count: usize,
        pip_overlay_on_ws0: bool,
        events_out: &mut Vec<AiSurfaceEvent>,
    ) -> DirectScanoutDecision {
        let decision = match ws0 {
            None => DirectScanoutDecision {
                eligible: false,
                reason: DirectScanoutReason::NoActiveWs0Surface,
                target_refresh_hz: self.target_refresh_hz,
            },
            Some(s) if !s.fullscreen => DirectScanoutDecision {
                eligible: false,
                reason: DirectScanoutReason::NotFullscreen,
                target_refresh_hz: self.target_refresh_hz,
            },
            Some(s) if s.width != output_width || s.height != output_height => {
                DirectScanoutDecision {
                    eligible: false,
                    reason: DirectScanoutReason::ResolutionMismatch,
                    target_refresh_hz: self.target_refresh_hz,
                }
            }
            Some(s) if !s.opaque => DirectScanoutDecision {
                eligible: false,
                reason: DirectScanoutReason::NonOpaqueSurface,
                target_refresh_hz: self.target_refresh_hz,
            },
            Some(s) if s.dmabuf_fd < 0 => DirectScanoutDecision {
                eligible: false,
                reason: DirectScanoutReason::NoScanoutCapableDmabuf,
                target_refresh_hz: self.target_refresh_hz,
            },
            Some(_) if occluding_layer_count > 0 => DirectScanoutDecision {
                eligible: false,
                reason: DirectScanoutReason::OccludedByLayerShellOverlay,
                target_refresh_hz: self.target_refresh_hz,
            },
            Some(_) if pip_overlay_on_ws0 => DirectScanoutDecision {
                eligible: false,
                reason: DirectScanoutReason::PipOverlayActiveOnWs0,
                target_refresh_hz: self.target_refresh_hz,
            },
            Some(s) if s.blackout_active || s.password_rois.iter().any(|r| r.active) => {
                DirectScanoutDecision {
                    eligible: false,
                    reason: DirectScanoutReason::PasswordBlackoutRequiresCompositing,
                    target_refresh_hz: self.target_refresh_hz,
                }
            }
            Some(_) => DirectScanoutDecision {
                eligible: true,
                reason: DirectScanoutReason::EligibleFullscreenDmabuf,
                target_refresh_hz: self.target_refresh_hz,
            },
        };

        if decision.eligible != self.last_direct_scanout {
            self.last_direct_scanout = decision.eligible;
            events_out.push(AiSurfaceEvent::DirectScanoutChanged {
                workspace_id: 0,
                active: decision.eligible,
                reason: decision.reason.as_str().to_owned(),
            });
        }
        decision
    }

    /// Returns snapshots of all active `WS1..WS8` PiP surfaces in deterministic workspace order.
    #[must_use]
    pub fn exported_surfaces(&self) -> Vec<WsSurfaceDescriptor> {
        self.slots
            .values()
            .filter_map(|s| s.latest_surface.clone())
            .collect()
    }
}
