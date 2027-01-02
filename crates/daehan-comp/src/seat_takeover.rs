// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `< 10 ms` human `SeatOwner` Takeover (`lease_epoch + 1`, deterministic stale-epoch AI input
//! drop, `EV_KEY=0` yield marker), Handback (efference-copy baseline reset), and unprivileged
//! `SimCompositorBackend` coordinator (`0` unsafe, `0` `std::net`, `0` external crates).

use core::fmt;
use std::collections::BTreeMap;
use std::time::Instant;

use daehan_contract::comp_wire::{
    AiSurfaceEvent, CompBackendKind, CompProtocolId, CompSnapshot, PasswordRoiBlackout, SeatOwner,
    WsSurfaceDescriptor, COMP_DEFAULT_CONTROL_SOCKET, COMP_DEFAULT_PIP_FPS,
    COMP_DEFAULT_REFRESH_HZ, COMP_DEFAULT_WAYLAND_DISPLAY, COMP_FOURCC_XRGB8888,
    COMP_TAKEOVER_SLA_US,
};
use daehan_contract::guard_harness::{GuardMode, GuardProfile};
use daehan_contract::os_bus::MAX_PARALLEL_WORKSPACES;
use daehan_contract::sleep_format::BoundedGuiOp;

use crate::drm_egl_ffi::DrmEglRuntime;
use crate::pip_observer::{DirectScanoutDecision, PipError, PipExportReceipt, PipObserverRegistry};
use crate::protocols_core::{
    msg_registry_bind, CoreProtocolState, ProtocolError, WireObjectKind, EV_REGISTRY_GLOBAL,
    OP_AI_SURF_BIND_WORKSPACE, OP_AI_SURF_REGISTER_PASSWORD_ROI, OP_COMPOSITOR_CREATE_SURFACE,
    OP_DISPLAY_GET_REGISTRY, OP_DMABUF_CREATE_PARAMS, OP_DMABUF_PARAMS_ADD,
    OP_DMABUF_PARAMS_CREATE_IMMED, OP_SEAT_GET_KEYBOARD, OP_SEAT_GET_POINTER, OP_SURFACE_ATTACH,
    OP_SURFACE_COMMIT, OP_XDG_SURFACE_ACK_CONFIGURE, OP_XDG_SURFACE_GET_TOPLEVEL,
    OP_XDG_TOPLEVEL_SET_APP_ID, OP_XDG_TOPLEVEL_SET_FULLSCREEN, OP_XDG_TOPLEVEL_SET_TITLE,
    OP_XDG_WM_BASE_GET_XDG_SURFACE, WL_DISPLAY_OBJECT_ID,
};
use crate::protocols_shell_ime::{
    ImeContentPurpose, LayerShellLayer, ShellImeState, OP_DATA_DEVICE_REQUEST_PASTE,
    OP_DATA_DEVICE_SET_SELECTION, OP_DATA_MGR_CREATE_DATA_SOURCE, OP_DATA_MGR_GET_DATA_DEVICE,
    OP_DATA_SOURCE_OFFER, OP_DATA_SOURCE_SET_PAYLOAD, OP_LAYER_SHELL_GET_LAYER_SURFACE,
    OP_LAYER_SURFACE_SET_VISIBLE, OP_TEXT_INPUT_COMMIT, OP_TEXT_INPUT_COMMIT_STRING,
    OP_TEXT_INPUT_ENABLE, OP_TEXT_INPUT_MGR_GET_TEXT_INPUT, OP_TEXT_INPUT_PREEDIT_STRING,
    OP_TEXT_INPUT_SET_CONTENT_TYPE,
};
use crate::wire_socket::{SimWireBus, WireMessage, WirePayloadReader, WirePayloadWriter};
use crate::xwayland_bridge::{XwaylandBridge, OP_XWAYLAND_REQUEST_START};

pub const LINUX_EV_KEY: u16 = 0x01;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct YieldMarker {
    pub workspace_id: u8,
    pub lease_epoch: u64,
    pub ev_type: u16,
    pub ev_code: u16,
    pub ev_value: i32,
    pub syn_report: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AiInputPacket {
    pub workspace_id: u8,
    pub lease_epoch: u64,
    pub op: BoundedGuiOp,
    pub seq: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputDispatchOutcome {
    Accepted { workspace_id: u8, lease_epoch: u64, seq: u64 },
    DroppedStaleEpoch { workspace_id: u8, packet_epoch: u64, active_epoch: u64, active_owner: SeatOwner },
    RejectedInvalidOp { workspace_id: u8 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TakeoverReceipt {
    pub workspace_id: u8,
    pub previous_owner: SeatOwner,
    pub new_owner: SeatOwner,
    pub previous_epoch: u64,
    pub lease_epoch: u64,
    pub takeover_latency_us: u64,
    pub within_10ms_sla: bool,
    pub yield_markers: Vec<YieldMarker>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HandbackReceipt {
    pub workspace_id: u8,
    pub previous_owner: SeatOwner,
    pub new_owner: SeatOwner,
    pub previous_epoch: u64,
    pub lease_epoch: u64,
    pub efference_generation: u64,
    pub efference_baseline_reset: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkspaceLeaseState {
    pub workspace_id: u8,
    pub owner: SeatOwner,
    pub lease_epoch: u64,
    pub efference_generation: u64,
    pub efference_baseline_reset_count: u64,
    pub pressed_ai_keycodes: Vec<u16>,
    pub accepted_packets: u64,
    pub stale_packets_dropped: u64,
    pub last_takeover_latency_us: u64,
}

impl WorkspaceLeaseState {
    fn new(workspace_id: u8) -> Self {
        Self {
            workspace_id,
            owner: if workspace_id == 0 { SeatOwner::HumanTakeover } else { SeatOwner::AiParallel },
            lease_epoch: 1,
            efference_generation: 1,
            efference_baseline_reset_count: 0,
            pressed_ai_keycodes: Vec::new(),
            accepted_packets: 0,
            stale_packets_dropped: 0,
            last_takeover_latency_us: 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SeatError {
    InvalidWorkspaceId { workspace_id: u8 },
}

impl fmt::Display for SeatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidWorkspaceId { workspace_id } => {
                write!(f, "invalid workspace_id {workspace_id} (expected 0..={MAX_PARALLEL_WORKSPACES})")
            }
        }
    }
}

impl std::error::Error for SeatError {}

/// Monotonic `lease_epoch` seat controller enforcing `< 10 ms` Takeover & Handback invariants.
#[derive(Debug)]
pub struct SeatLeaseController {
    workspaces: BTreeMap<u8, WorkspaceLeaseState>,
    total_stale_dropped: u64,
    last_takeover_latency_us: u64,
    last_active_ws: u8,
}

impl Default for SeatLeaseController {
    fn default() -> Self { Self::new() }
}

impl SeatLeaseController {
    #[must_use]
    pub fn new() -> Self {
        let mut workspaces = BTreeMap::new();
        for ws in 0..=(MAX_PARALLEL_WORKSPACES as u8) {
            workspaces.insert(ws, WorkspaceLeaseState::new(ws));
        }
        Self { workspaces, total_stale_dropped: 0, last_takeover_latency_us: 0, last_active_ws: 1 }
    }

    #[must_use]
    pub fn state(&self, workspace_id: u8) -> Option<&WorkspaceLeaseState> { self.workspaces.get(&workspace_id) }
    #[must_use]
    pub const fn total_stale_dropped(&self) -> u64 { self.total_stale_dropped }
    #[must_use]
    pub const fn last_takeover_latency_us(&self) -> u64 { self.last_takeover_latency_us }

    pub fn dispatch_ai_input(
        &mut self,
        packet: AiInputPacket,
        events_out: &mut Vec<AiSurfaceEvent>,
    ) -> Result<InputDispatchOutcome, SeatError> {
        let st = self.workspaces.get_mut(&packet.workspace_id)
            .ok_or(SeatError::InvalidWorkspaceId { workspace_id: packet.workspace_id })?;
        if !packet.op.is_valid() {
            return Ok(InputDispatchOutcome::RejectedInvalidOp { workspace_id: packet.workspace_id });
        }
        if st.owner != SeatOwner::AiParallel || packet.lease_epoch != st.lease_epoch {
            st.stale_packets_dropped = st.stale_packets_dropped.saturating_add(1);
            self.total_stale_dropped = self.total_stale_dropped.saturating_add(1);
            events_out.push(AiSurfaceEvent::StaleInputDropped {
                workspace_id: packet.workspace_id, packet_epoch: packet.lease_epoch, active_epoch: st.lease_epoch,
            });
            return Ok(InputDispatchOutcome::DroppedStaleEpoch {
                workspace_id: packet.workspace_id, packet_epoch: packet.lease_epoch,
                active_epoch: st.lease_epoch, active_owner: st.owner,
            });
        }
        match packet.op {
            BoundedGuiOp::KeyTap { keycode } => {
                if !st.pressed_ai_keycodes.contains(&keycode) && st.pressed_ai_keycodes.len() < 32 {
                    st.pressed_ai_keycodes.push(keycode);
                }
            }
            BoundedGuiOp::ReleaseAll => st.pressed_ai_keycodes.clear(),
            BoundedGuiOp::PointerMove { .. } | BoundedGuiOp::ButtonClick { .. } => {}
        }
        st.accepted_packets = st.accepted_packets.saturating_add(1);
        Ok(InputDispatchOutcome::Accepted {
            workspace_id: packet.workspace_id, lease_epoch: st.lease_epoch, seq: packet.seq,
        })
    }

    pub fn takeover(
        &mut self,
        workspace_id: u8,
        events_out: &mut Vec<AiSurfaceEvent>,
    ) -> Result<TakeoverReceipt, SeatError> {
        let t0 = Instant::now();
        let st = self.workspaces.get_mut(&workspace_id).ok_or(SeatError::InvalidWorkspaceId { workspace_id })?;
        let (previous_owner, previous_epoch) = (st.owner, st.lease_epoch);
        st.owner = SeatOwner::HumanTakeover;
        st.lease_epoch = st.lease_epoch.saturating_add(1);
        let new_epoch = st.lease_epoch;
        let mut yield_markers: Vec<YieldMarker> = st.pressed_ai_keycodes.drain(..).map(|kc| YieldMarker {
            workspace_id, lease_epoch: new_epoch, ev_type: LINUX_EV_KEY, ev_code: kc, ev_value: 0, syn_report: true,
        }).collect();
        yield_markers.push(YieldMarker {
            workspace_id, lease_epoch: new_epoch, ev_type: LINUX_EV_KEY, ev_code: 0, ev_value: 0, syn_report: true,
        });
        let latency_us = t0.elapsed().as_micros() as u64;
        st.last_takeover_latency_us = latency_us;
        self.last_takeover_latency_us = latency_us;
        self.last_active_ws = workspace_id;
        events_out.push(AiSurfaceEvent::SeatTakeover {
            workspace_id, previous_owner, new_owner: SeatOwner::HumanTakeover,
            lease_epoch: new_epoch, takeover_latency_us: latency_us, yield_marker_ev_key_zero: true,
        });
        Ok(TakeoverReceipt {
            workspace_id, previous_owner, new_owner: SeatOwner::HumanTakeover,
            previous_epoch, lease_epoch: new_epoch, takeover_latency_us: latency_us,
            within_10ms_sla: latency_us < COMP_TAKEOVER_SLA_US, yield_markers,
        })
    }

    pub fn handback(
        &mut self,
        workspace_id: u8,
        events_out: &mut Vec<AiSurfaceEvent>,
    ) -> Result<HandbackReceipt, SeatError> {
        let st = self.workspaces.get_mut(&workspace_id).ok_or(SeatError::InvalidWorkspaceId { workspace_id })?;
        let (previous_owner, previous_epoch) = (st.owner, st.lease_epoch);
        st.owner = SeatOwner::AiParallel;
        st.lease_epoch = st.lease_epoch.saturating_add(1);
        st.efference_generation = st.efference_generation.saturating_add(1);
        st.efference_baseline_reset_count = st.efference_baseline_reset_count.saturating_add(1);
        st.pressed_ai_keycodes.clear();
        self.last_active_ws = workspace_id;
        events_out.push(AiSurfaceEvent::SeatHandback {
            workspace_id, lease_epoch: st.lease_epoch, efference_baseline_reset: true,
        });
        Ok(HandbackReceipt {
            workspace_id, previous_owner, new_owner: SeatOwner::AiParallel,
            previous_epoch, lease_epoch: st.lease_epoch,
            efference_generation: st.efference_generation, efference_baseline_reset: true,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BoundProtocolHandles {
    pub registry_id: u32,
    pub compositor_id: u32,
    pub shm_id: u32,
    pub seat_id: u32,
    pub output_id: u32,
    pub xdg_wm_base_id: u32,
    pub dmabuf_id: u32,
    pub layer_shell_id: u32,
    pub text_input_mgr_id: u32,
    pub data_device_mgr_id: u32,
    pub xwayland_bridge_id: u32,
    pub ai_surface_id: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelfCheckReport {
    pub self_check_passed: bool,
    pub protocols_bound: usize,
    pub clipboard_enforce_blocked: bool,
    pub clipboard_audit_allowed: bool,
    pub password_roi_zeroized_bytes: usize,
    pub password_roi_residual_bytes: usize,
    pub direct_scanout_unoccluded: bool,
    pub direct_scanout_occluded: bool,
    pub takeover_latency_us: u64,
    pub stale_packets_dropped: u64,
    pub handback_efference_reset: bool,
    pub xwayland_external_spawns: u64,
    pub snapshot: CompSnapshot,
}

impl SelfCheckReport {
    #[must_use]
    pub fn to_json(&self) -> String {
        format!(
            "{{\"self_check_passed\":{},\"protocols_bound\":{},\"clipboard_enforce_blocked\":{},\"clipboard_audit_allowed\":{},\"password_roi_zeroized_bytes\":{},\"password_roi_residual_bytes\":{},\"direct_scanout_unoccluded\":{},\"direct_scanout_occluded\":{},\"takeover_latency_us\":{},\"stale_packets_dropped\":{},\"handback_efference_reset\":{},\"xwayland_external_spawns\":{},\"snapshot\":{}}}",
            self.self_check_passed, self.protocols_bound, self.clipboard_enforce_blocked,
            self.clipboard_audit_allowed, self.password_roi_zeroized_bytes,
            self.password_roi_residual_bytes, self.direct_scanout_unoccluded,
            self.direct_scanout_occluded, self.takeover_latency_us, self.stale_packets_dropped,
            self.handback_efference_reset, self.xwayland_external_spawns, self.snapshot.to_json()
        )
    }
}

/// Unprivileged pure-Rust deterministic compositor backend for `--mode sim` and E2-Spine tests.
pub struct SimCompositorBackend {
    pub runtime: DrmEglRuntime,
    pub bus: SimWireBus,
    pub core: CoreProtocolState,
    pub shell_ime: ShellImeState,
    pub xwayland: XwaylandBridge,
    pub pip: PipObserverRegistry,
    pub seat: SeatLeaseController,
    pub wayland_display: String,
    pub socket_path: String,
    pub backend: CompBackendKind,
}

impl Default for SimCompositorBackend {
    fn default() -> Self { Self::new(GuardMode::Audit) }
}

impl SimCompositorBackend {
    #[must_use]
    pub fn new(guard_mode: GuardMode) -> Self {
        Self {
            runtime: DrmEglRuntime::probe_or_sim(),
            bus: SimWireBus::new(),
            core: CoreProtocolState::new(1920, 1080, COMP_DEFAULT_REFRESH_HZ),
            shell_ime: ShellImeState::new(GuardProfile::Desktop, guard_mode),
            xwayland: XwaylandBridge::sim_default(),
            pip: PipObserverRegistry::new(COMP_DEFAULT_PIP_FPS, COMP_DEFAULT_REFRESH_HZ),
            seat: SeatLeaseController::new(),
            wayland_display: COMP_DEFAULT_WAYLAND_DISPLAY.to_owned(),
            socket_path: format!("/run/daehan/{COMP_DEFAULT_CONTROL_SOCKET}"),
            backend: CompBackendKind::Sim,
        }
    }

    pub fn send_and_dispatch(&mut self, msg: &WireMessage) -> Result<Vec<WireMessage>, ProtocolError> {
        self.bus.send_client_to_server(msg)?;
        let decoded = self.bus.recv_client_to_server()?.ok_or(ProtocolError::InvalidArgument {
            reason: "empty SimWireBus c2s queue".to_owned(),
        })?;
        let replies = self.dispatch_decoded(&decoded)?;
        let mut out = Vec::with_capacity(replies.len());
        for reply in &replies {
            self.bus.send_server_to_client(reply)?;
            if let Some(got) = self.bus.recv_server_to_client()? {
                out.push(got);
            }
        }
        Ok(out)
    }

    fn send_w(&mut self, obj: u32, op: u16, f: impl FnOnce(&mut WirePayloadWriter)) -> Result<Vec<WireMessage>, String> {
        let mut w = WirePayloadWriter::new();
        f(&mut w);
        self.send_and_dispatch(&WireMessage::new(obj, op, w.into_bytes())).map_err(|e| e.to_string())
    }

    fn dispatch_decoded(&mut self, msg: &WireMessage) -> Result<Vec<WireMessage>, ProtocolError> {
        let kind = self.core.object_kind(msg.object_id).ok_or(ProtocolError::UnknownObject { object_id: msg.object_id })?;
        match kind {
            WireObjectKind::ZwlrLayerShell | WireObjectKind::ZwlrLayerSurface
            | WireObjectKind::ZwpTextInputManager | WireObjectKind::ZwpTextInput
            | WireObjectKind::WlDataDeviceManager | WireObjectKind::WlDataSource
            | WireObjectKind::WlDataDevice => self.shell_ime.handle_wire_message(&mut self.core, msg),
            WireObjectKind::XwaylandBridge => self.xwayland.handle_wire_message(&mut self.core, msg),
            _ => self.core.handle_wire_message(msg),
        }
    }

    pub fn bind_all_eight_protocols(&mut self) -> Result<BoundProtocolHandles, ProtocolError> {
        let mut w = WirePayloadWriter::new();
        w.put_u32(2);
        let globals = self.send_and_dispatch(&WireMessage::new(WL_DISPLAY_OBJECT_ID, OP_DISPLAY_GET_REGISTRY, w.into_bytes()))?;
        let mut handles = BoundProtocolHandles { registry_id: 2, ..Default::default() };
        let mut next_id = 10u32;
        for ev in &globals {
            if ev.opcode != EV_REGISTRY_GLOBAL { continue; }
            let mut r = WirePayloadReader::new(&ev.payload);
            let (name, iface, ver) = (r.get_u32()?, r.get_str()?, r.get_u32()?);
            let obj_id = next_id;
            next_id += 1;
            let _ = self.send_and_dispatch(&msg_registry_bind(2, name, &iface, ver, obj_id))?;
            match iface.as_str() {
                "wl_compositor" => handles.compositor_id = obj_id,
                "wl_shm" => handles.shm_id = obj_id,
                "wl_seat" => handles.seat_id = obj_id,
                "wl_output" => handles.output_id = obj_id,
                "xdg_wm_base" => handles.xdg_wm_base_id = obj_id,
                "zwp_linux_dmabuf_v1" => handles.dmabuf_id = obj_id,
                "zwlr_layer_shell_v1" => handles.layer_shell_id = obj_id,
                "zwp_text_input_manager_v3" => handles.text_input_mgr_id = obj_id,
                "wl_data_device_manager" => handles.data_device_mgr_id = obj_id,
                "daehan_xwayland_bridge_v1" => handles.xwayland_bridge_id = obj_id,
                "daehan_ai_surface_v1" => handles.ai_surface_id = obj_id,
                _ => {}
            }
        }
        Ok(handles)
    }

    pub fn evaluate_ws0_direct_scanout(
        &mut self,
        ws0: Option<&WsSurfaceDescriptor>,
        pip_overlay_on_ws0: bool,
    ) -> DirectScanoutDecision {
        let occluding = self.shell_ime.occluding_overlay_count();
        self.pip.evaluate_ws0_direct_scanout(
            ws0, self.core.output_width, self.core.output_height, occluding, pip_overlay_on_ws0, &mut self.core.events,
        )
    }

    /// Exports a `WS1..WS8` PiP frame after automatically merging:
    /// 1. `CoreProtocolState.surfaces[desc.surface_id].password_rois` registered over
    ///    `daehan_ai_surface_v1`, and
    /// 2. Any active `zwp_text_input_v3` `Password | Pin` focus on `desc.surface_id`
    ///    (blacking out the entire surface fail-safe when no explicit ROI is registered).
    pub fn export_pip_frame(
        &mut self,
        workspace_id: u8,
        frame_pixels: &mut [u8],
        mut desc: WsSurfaceDescriptor,
        bpp: u32,
        now_ms: u64,
    ) -> Result<PipExportReceipt, PipError> {
        if let Some(surface) = self.core.surface(desc.surface_id) {
            for &roi in &surface.password_rois {
                if !desc.password_rois.contains(&roi) {
                    desc.password_rois.push(roi);
                }
            }
        }
        let has_explicit_active_roi = desc.password_rois.iter().any(|r| r.active)
            || self.pip.slot(workspace_id).is_some_and(|slot| {
                slot.registered_password_rois
                    .iter()
                    .any(|r| r.active && r.surface_id == desc.surface_id)
            });
        if self.shell_ime.is_password_ime_active_for_surface(desc.surface_id)
            && !has_explicit_active_roi
        {
            desc.password_rois.push(PasswordRoiBlackout::new(
                desc.surface_id,
                0,
                0,
                desc.width,
                desc.height,
            ));
        }
        self.pip
            .export_pip_frame(workspace_id, frame_pixels, desc, bpp, now_ms, &mut self.core.events)
    }

    #[must_use]
    pub fn snapshot(&self) -> CompSnapshot {
        let (seat_owner, lease_epoch) = self.seat.state(self.seat.last_active_ws)
            .or_else(|| self.seat.state(1))
            .map(|s| (s.owner, s.lease_epoch))
            .unwrap_or((SeatOwner::AiParallel, 1));
        let mut surfaces = self.pip.exported_surfaces();
        for s in &mut surfaces {
            if let Some(ls) = self.seat.state(s.workspace_id) {
                s.seat_owner = ls.owner;
                s.lease_epoch = ls.lease_epoch;
            }
        }
        CompSnapshot {
            attached: true, status: "sim_ready".to_owned(), backend: self.backend,
            wayland_display: self.wayland_display.clone(), socket_path: self.socket_path.clone(),
            seat_owner, lease_epoch, direct_scanout: self.pip.direct_scanout_active(),
            target_refresh_hz: self.core.output_refresh_hz, pip_fps: self.pip.target_pip_fps(),
            guard_mode: self.shell_ime.guard.mode(), xwayland_running: self.xwayland.is_running(),
            bound_protocols: self.core.bound_protocols(), surfaces,
            stale_packets_dropped: self.seat.total_stale_dropped(),
            last_takeover_latency_us: self.seat.last_takeover_latency_us(),
            blackout_zeroizations_total: self.pip.blackout_zeroizations_total(),
        }
    }

    pub fn run_self_check(&mut self) -> Result<SelfCheckReport, String> {
        let h = self.bind_all_eight_protocols().map_err(|e| format!("8-protocol handshake: {e}"))?;
        self.send_w(h.seat_id, OP_SEAT_GET_POINTER, |w| { w.put_u32(100); })?;
        self.send_w(h.seat_id, OP_SEAT_GET_KEYBOARD, |w| { w.put_u32(101); })?;
        for sid in [200u32, 201u32, 202u32] {
            self.send_w(h.compositor_id, OP_COMPOSITOR_CREATE_SURFACE, |w| { w.put_u32(sid); })?;
        }
        // XDG fullscreen + DMA-BUF commit on WS0 surface 200
        self.send_w(h.xdg_wm_base_id, OP_XDG_WM_BASE_GET_XDG_SURFACE, |w| { w.put_u32(210).put_u32(200); })?;
        let cfg = self.send_w(210, OP_XDG_SURFACE_GET_TOPLEVEL, |w| { w.put_u32(211); })?;
        let serial = WirePayloadReader::new(&cfg[0].payload).get_u32().map_err(|e| e.to_string())?;
        self.send_w(210, OP_XDG_SURFACE_ACK_CONFIGURE, |w| { w.put_u32(serial); })?;
        self.send_w(211, OP_XDG_TOPLEVEL_SET_TITLE, |w| { w.put_str("DAEHAN WS0"); })?;
        self.send_w(211, OP_XDG_TOPLEVEL_SET_APP_ID, |w| { w.put_str("daehan.ws0.primary"); })?;
        self.send_w(211, OP_XDG_TOPLEVEL_SET_FULLSCREEN, |_| {})?;
        self.send_w(h.dmabuf_id, OP_DMABUF_CREATE_PARAMS, |w| { w.put_u32(220); })?;
        let mut dw = WirePayloadWriter::new();
        dw.put_u32(0).put_u32(0).put_u32(1920 * 4).put_u32(0).put_u32(0);
        self.send_and_dispatch(&WireMessage::with_fds(220, OP_DMABUF_PARAMS_ADD, dw.into_bytes(), vec![42])).map_err(|e| e.to_string())?;
        self.send_w(220, OP_DMABUF_PARAMS_CREATE_IMMED, |w| { w.put_u32(221).put_u32(1920).put_u32(1080).put_u32(COMP_FOURCC_XRGB8888).put_u32(0); })?;
        self.send_w(200, OP_SURFACE_ATTACH, |w| { w.put_u32(221).put_i32(0).put_i32(0); })?;
        self.send_w(200, OP_SURFACE_COMMIT, |_| {})?;
        // daehan_ai_surface_v1 + zwp_text_input_v3 + wl_data_device + xwayland_bridge
        self.send_w(h.ai_surface_id, OP_AI_SURF_BIND_WORKSPACE, |w| { w.put_u32(201).put_u32(1); })?;
        self.send_w(h.ai_surface_id, OP_AI_SURF_REGISTER_PASSWORD_ROI, |w| { w.put_u32(201).put_u32(4).put_u32(4).put_u32(16).put_u32(8); })?;
        self.send_w(h.text_input_mgr_id, OP_TEXT_INPUT_MGR_GET_TEXT_INPUT, |w| { w.put_u32(240).put_u32(h.seat_id); })?;
        self.send_w(240, OP_TEXT_INPUT_ENABLE, |_| {})?;
        self.send_w(240, OP_TEXT_INPUT_SET_CONTENT_TYPE, |w| { w.put_u32(0).put_u32(ImeContentPurpose::Normal as u32); })?;
        self.send_w(240, OP_TEXT_INPUT_PREEDIT_STRING, |w| { w.put_str("daehan").put_i32(0).put_i32(6); })?;
        self.send_w(240, OP_TEXT_INPUT_COMMIT_STRING, |w| { w.put_str("DAEHAN"); })?;
        self.send_w(240, OP_TEXT_INPUT_COMMIT, |_| {})?;
        self.send_w(h.data_device_mgr_id, OP_DATA_MGR_CREATE_DATA_SOURCE, |w| { w.put_u32(250); })?;
        self.send_w(h.data_device_mgr_id, OP_DATA_MGR_GET_DATA_DEVICE, |w| { w.put_u32(251).put_u32(h.seat_id); })?;
        self.send_w(250, OP_DATA_SOURCE_OFFER, |w| { w.put_str("text/plain"); })?;
        self.send_w(250, OP_DATA_SOURCE_SET_PAYLOAD, |w| { w.put_u32(1).put_u32(0).put_array(b"cross-ws"); })?;
        self.send_w(251, OP_DATA_DEVICE_SET_SELECTION, |w| { w.put_u32(250).put_u32(1); })?;

        self.shell_ime.guard.set_mode(GuardMode::Enforce);
        let r_enf = self.send_w(251, OP_DATA_DEVICE_REQUEST_PASTE, |w| { w.put_u32(2).put_str("text/plain").put_u32(0); })?;
        let clipboard_enforce_blocked = WirePayloadReader::new(&r_enf[0].payload).get_u32().unwrap_or(1) == 0;
        self.shell_ime.guard.set_mode(GuardMode::Audit);
        let r_aud = self.send_w(251, OP_DATA_DEVICE_REQUEST_PASTE, |w| { w.put_u32(2).put_str("text/plain").put_u32(0); })?;
        let clipboard_audit_allowed = WirePayloadReader::new(&r_aud[0].payload).get_u32().unwrap_or(0) == 1;
        self.send_w(h.xwayland_bridge_id, OP_XWAYLAND_REQUEST_START, |_| {})?;

        // PiP export + PasswordRoiBlackout zeroization (auto-merged from core surface 201 wire ROI)
        let mut frame = vec![0xD5u8; 64 * 32 * 4];
        let roi = PasswordRoiBlackout::new(201, 4, 4, 16, 8);
        let ws1_desc = WsSurfaceDescriptor {
            workspace_id: 1, surface_id: 201, app_id: "daehan.ws1".to_owned(), title: "WS1".to_owned(),
            width: 64, height: 32, stride_bytes: 64 * 4, fourcc: COMP_FOURCC_XRGB8888, dmabuf_fd: 51,
            dmabuf_modifier: 0, fullscreen: false, opaque: true, direct_scanout_eligible: false,
            seat_owner: SeatOwner::AiParallel, lease_epoch: 1, last_frame_ms: 0, frame_seq: 0,
            blackout_active: false, password_rois: Vec::new(), xwayland: false,
        };
        let pip_rcpt = self.export_pip_frame(1, &mut frame, ws1_desc, 4, 16).map_err(|e| e.to_string())?;
        let password_roi_residual_bytes = usize::from(roi.verify_zeroized(&frame, 64, 32, 64 * 4, 4) != Ok(true));

        // Direct Scanout toggle via zwlr_layer_shell_v1
        let ws0_desc = WsSurfaceDescriptor {
            workspace_id: 0, surface_id: 200, app_id: "daehan.ws0".to_owned(), title: "WS0".to_owned(),
            width: 1920, height: 1080, stride_bytes: 1920 * 4, fourcc: COMP_FOURCC_XRGB8888, dmabuf_fd: 42,
            dmabuf_modifier: 0, fullscreen: true, opaque: true, direct_scanout_eligible: true,
            seat_owner: SeatOwner::HumanTakeover, lease_epoch: 1, last_frame_ms: 16, frame_seq: 1,
            blackout_active: false, password_rois: Vec::new(), xwayland: false,
        };
        let direct_scanout_unoccluded = self.evaluate_ws0_direct_scanout(Some(&ws0_desc), false).eligible;
        self.send_w(h.layer_shell_id, OP_LAYER_SHELL_GET_LAYER_SURFACE, |w| {
            w.put_u32(230).put_u32(202).put_u32(h.output_id).put_u32(LayerShellLayer::Overlay as u32).put_str("daehan-hud");
        })?;
        let direct_scanout_occluded = self.evaluate_ws0_direct_scanout(Some(&ws0_desc), false).eligible;
        self.send_w(230, OP_LAYER_SURFACE_SET_VISIBLE, |w| { w.put_u32(0); })?;
        let _ = self.evaluate_ws0_direct_scanout(Some(&ws0_desc), false);

        // < 10 ms Takeover -> stale drop -> Handback
        let _ = self.seat.dispatch_ai_input(
            AiInputPacket { workspace_id: 1, lease_epoch: 1, op: BoundedGuiOp::KeyTap { keycode: 30 }, seq: 1 },
            &mut self.core.events,
        ).map_err(|e| e.to_string())?;
        let tk = self.seat.takeover(1, &mut self.core.events).map_err(|e| e.to_string())?;
        let stale = self.seat.dispatch_ai_input(
            AiInputPacket { workspace_id: 1, lease_epoch: 1, op: BoundedGuiOp::PointerMove { x_px: 10, y_px: 10 }, seq: 2 },
            &mut self.core.events,
        ).map_err(|e| e.to_string())?;
        let hb = self.seat.handback(1, &mut self.core.events).map_err(|e| e.to_string())?;

        let passed = self.core.bound_protocols().len() == CompProtocolId::ALL.len()
            && clipboard_enforce_blocked && clipboard_audit_allowed
            && pip_rcpt.blackout_zeroized_bytes == 16 * 8 * 4 && password_roi_residual_bytes == 0
            && direct_scanout_unoccluded && !direct_scanout_occluded
            && tk.within_10ms_sla && tk.lease_epoch == 2
            && matches!(stale, InputDispatchOutcome::DroppedStaleEpoch { .. })
            && hb.lease_epoch == 3 && hb.efference_baseline_reset
            && self.xwayland.external_process_spawns() == 0;

        Ok(SelfCheckReport {
            self_check_passed: passed, protocols_bound: self.core.bound_protocols().len(),
            clipboard_enforce_blocked, clipboard_audit_allowed,
            password_roi_zeroized_bytes: pip_rcpt.blackout_zeroized_bytes, password_roi_residual_bytes,
            direct_scanout_unoccluded, direct_scanout_occluded, takeover_latency_us: tk.takeover_latency_us,
            stale_packets_dropped: self.seat.total_stale_dropped(),
            handback_efference_reset: hb.efference_baseline_reset,
            xwayland_external_spawns: self.xwayland.external_process_spawns(),
            snapshot: self.snapshot(),
        })
    }
}
