#![deny(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! 8th Crate `daehan-comp`: Layer 3 Sovereign pure-Rust Wayland/DRM/EGL Compositor
//! (`0` external crates, `0` `std::net`, `unsafe` strictly quarantined to `drm_egl_ffi.rs`).
//!
//! - All 8 Wayland / DAEHAN protocol state machines (`wl_compositor/shm/seat/output`,
//!   `xdg_shell`, `linux-dmabuf-v1`, `zwlr_layer_shell_v1`, `zwp_text_input_v3` `fcitx5`,
//!   `wl_data_device` gated by `GuardHarness`, on-demand `xwayland_bridge`, and
//!   `daehan_ai_surface_v1`).
//! - `WS1..WS8` 60 FPS zero-copy `DMA-BUF` PiP frame registry with mandatory pre-export
//!   password ROI blackout zeroization (`0` residual bytes).
//! - Fullscreen `WS0` `144 Hz` Direct Scanout eligibility detector.
//! - `< 10 ms` human Takeover (`lease_epoch + 1`, deterministic stale-epoch drop, `EV_KEY=0`
//!   yield marker) + Handback (efference-copy baseline reset).

pub use daehan_contract;
pub use daehan_contract::WORKSPACE_VERSION;
pub use daehan_core;

pub mod drm_egl_ffi;
pub mod pip_observer;
pub mod protocols_core;
pub mod protocols_shell_ime;
pub mod seat_takeover;
pub mod wire_socket;
pub mod xwayland_bridge;

pub use drm_egl_ffi::{
    probe_drm_egl_runtime, probe_nested_wayland_host, recv_fd_with_payload, send_fd_with_payload,
    DrmEglProbeReport, DrmEglRuntime, DynamicLibProbe, FfiTransportError, NestedHostProbe,
    MAX_SCM_RIGHTS_FDS,
};
pub use pip_observer::{
    DirectScanoutDecision, DirectScanoutReason, PipError, PipExportReceipt, PipObserverRegistry,
    PipWorkspaceSlot,
};
pub use protocols_core::{
    msg_registry_bind, validate_buffer_geometry, CommittedBuffer, CoreProtocolState, ProtocolError,
    SurfaceRecord, WireObjectKind, WL_DISPLAY_OBJECT_ID,
};
pub use protocols_shell_ime::{
    ClipboardDataSource, ClipboardTransferOutcome, CompGuardHarness, ImeContentPurpose,
    LayerShellLayer, LayerSurfaceState, ShellImeState, TextInputV3State, COMP_GUARD_AUDIT_RING_CAP,
};
pub use seat_takeover::{
    AiInputPacket, BoundProtocolHandles, HandbackReceipt, InputDispatchOutcome, SeatError,
    SeatLeaseController, SelfCheckReport, SimCompositorBackend, TakeoverReceipt,
    WorkspaceLeaseState, YieldMarker, LINUX_EV_KEY,
};
pub use wire_socket::{
    Dhc1ControlFrame, SimWireBus, WireError, WireMessage, WirePayloadReader, WirePayloadWriter,
    DHC1_MAX_PAYLOAD_BYTES, WAYLAND_WIRE_HEADER_BYTES, WAYLAND_WIRE_MAX_MSG_BYTES,
};
pub use xwayland_bridge::{
    XwaylandBridge, XwaylandError, XwaylandLaunchDescriptor, XwaylandState, XwaylandWindowRecord,
    DEFAULT_XWAYLAND_BINARY,
};
