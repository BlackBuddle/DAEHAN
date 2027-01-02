// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Unmocked E2-Spine verification for Wave 2 Track W9-C (`daehan-comp` 8th crate):
//! 1. All 8 Wayland / DAEHAN protocol binary wire handshakes over `SimWireBus`.
//! 2. `GuardHarness` (`Off | Audit | Enforce`) gating of cross-workspace `wl_data_device` clipboard.
//! 3. `WS1..WS8` 60 FPS 0-copy `DMA-BUF` PiP export & pre-export password ROI zeroization (`0` residual).
//! 4. Fullscreen `WS0` `144 Hz` Direct Scanout eligibility detector & layer-shell occlusion toggle.
//! 5. `< 10 ms` human Takeover -> `lease_epoch + 1` stale packet drop -> `EV_KEY=0` yield -> Handback reset.
//! 6. Compiled `daehan-comp --mode sim --self-check` exit 0 & honest `--backend nested|drm-kms` probe.

use std::process::Command;

use daehan_comp::drm_egl_ffi::{
    finalize_scm_rights_control_buf, LINUX_MSG_CTRUNC, LINUX_SCM_RIGHTS, LINUX_SOL_SOCKET,
};
use daehan_comp::protocols_core::{
    OP_AI_SURF_BIND_WORKSPACE, OP_AI_SURF_NOTIFY_GAME_MODE, OP_AI_SURF_REGISTER_PASSWORD_ROI,
    OP_AI_SURF_REQUEST_PIP_EXPORT, OP_COMPOSITOR_CREATE_SURFACE, OP_DMABUF_CREATE_PARAMS,
    OP_DMABUF_PARAMS_ADD, OP_DMABUF_PARAMS_CREATE_IMMED, OP_SEAT_GET_KEYBOARD,
    OP_SEAT_GET_POINTER, OP_SHM_CREATE_POOL, OP_SHM_POOL_CREATE_BUFFER, OP_SURFACE_ATTACH,
    OP_SURFACE_COMMIT, OP_XDG_SURFACE_ACK_CONFIGURE, OP_XDG_SURFACE_GET_TOPLEVEL,
    OP_XDG_TOPLEVEL_SET_APP_ID, OP_XDG_TOPLEVEL_SET_FULLSCREEN, OP_XDG_TOPLEVEL_SET_TITLE,
    OP_XDG_WM_BASE_GET_XDG_SURFACE,
};
use daehan_comp::protocols_shell_ime::{
    ImeContentPurpose, LayerShellLayer, OP_DATA_DEVICE_REQUEST_PASTE,
    OP_DATA_DEVICE_SET_SELECTION, OP_DATA_MGR_CREATE_DATA_SOURCE, OP_DATA_MGR_GET_DATA_DEVICE,
    OP_DATA_SOURCE_OFFER, OP_DATA_SOURCE_SET_PAYLOAD, OP_LAYER_SHELL_GET_LAYER_SURFACE,
    OP_LAYER_SURFACE_ACK_CONFIGURE, OP_LAYER_SURFACE_DESTROY, OP_LAYER_SURFACE_SET_SIZE,
    OP_LAYER_SURFACE_SET_VISIBLE, OP_TEXT_INPUT_COMMIT, OP_TEXT_INPUT_COMMIT_STRING,
    OP_TEXT_INPUT_DESTROY, OP_TEXT_INPUT_ENABLE, OP_TEXT_INPUT_MGR_GET_TEXT_INPUT,
    OP_TEXT_INPUT_PREEDIT_STRING, OP_TEXT_INPUT_SET_CONTENT_TYPE,
    OP_TEXT_INPUT_SET_CURSOR_RECTANGLE,
};
use daehan_comp::xwayland_bridge::{
    XwaylandState, OP_XWAYLAND_MAP_WINDOW, OP_XWAYLAND_REQUEST_START, OP_XWAYLAND_UNMAP_WINDOW,
};
use daehan_comp::{
    AiInputPacket, DirectScanoutReason, FfiTransportError, InputDispatchOutcome, PipError,
    ProtocolError, SimCompositorBackend, WireMessage, WirePayloadReader, WirePayloadWriter,
    LINUX_EV_KEY,
};
use daehan_contract::comp_wire::{
    AiSurfaceEvent, CompProtocolId, CompWireError, PasswordRoiBlackout, SeatOwner,
    WsSurfaceDescriptor, COMP_FOURCC_NV12, COMP_FOURCC_XRGB8888, COMP_NV12_NEUTRAL_CHROMA,
    COMP_TAKEOVER_SLA_US,
};
use daehan_contract::guard_harness::{GuardMode, GuardVerdict};
use daehan_contract::sleep_format::BoundedGuiOp;
use daehan_core::{parse_json, JsonValue};

fn wire(obj: u32, op: u16, f: impl FnOnce(&mut WirePayloadWriter)) -> WireMessage {
    let mut w = WirePayloadWriter::new();
    f(&mut w);
    WireMessage::new(obj, op, w.into_bytes())
}

fn wire_fds(obj: u32, op: u16, fds: Vec<i32>, f: impl FnOnce(&mut WirePayloadWriter)) -> WireMessage {
    let mut w = WirePayloadWriter::new();
    f(&mut w);
    WireMessage::with_fds(obj, op, w.into_bytes(), fds)
}

fn make_ws_surface(ws_id: u8, surface_id: u32, w: u32, h: u32, fd: i32) -> WsSurfaceDescriptor {
    WsSurfaceDescriptor {
        workspace_id: ws_id, surface_id, app_id: format!("daehan.ws{ws_id}.app"),
        title: format!("Workspace {ws_id}"), width: w, height: h, stride_bytes: w * 4,
        fourcc: COMP_FOURCC_XRGB8888, dmabuf_fd: fd, dmabuf_modifier: 0,
        fullscreen: ws_id == 0, opaque: true, direct_scanout_eligible: ws_id == 0,
        seat_owner: if ws_id == 0 { SeatOwner::HumanTakeover } else { SeatOwner::AiParallel },
        lease_epoch: 1, last_frame_ms: 0, frame_seq: 0, blackout_active: false,
        password_rois: Vec::new(), xwayland: false,
    }
}

#[test]
fn test_all_eight_protocol_handshakes_over_binary_wire() {
    let mut comp = SimCompositorBackend::new(GuardMode::Enforce);
    let h = comp.bind_all_eight_protocols().expect("all 8 protocols bind");
    assert!(comp.core.all_eight_protocols_bound());
    assert_eq!(comp.core.bound_protocols().len(), CompProtocolId::ALL.len());
    assert!(comp.bus.total_c2s_bytes() > 0 && comp.bus.total_s2c_bytes() > 0);

    // 1) wl_compositor + wl_shm + wl_seat
    comp.send_and_dispatch(&wire(h.seat_id, OP_SEAT_GET_POINTER, |w| { w.put_u32(100); })).unwrap();
    comp.send_and_dispatch(&wire(h.seat_id, OP_SEAT_GET_KEYBOARD, |w| { w.put_u32(101); })).unwrap();
    for sid in [200u32, 201u32, 202u32] {
        comp.send_and_dispatch(&wire(h.compositor_id, OP_COMPOSITOR_CREATE_SURFACE, |w| { w.put_u32(sid); })).unwrap();
    }
    comp.send_and_dispatch(&wire_fds(h.shm_id, OP_SHM_CREATE_POOL, vec![9], |w| { w.put_u32(205).put_u32(64 * 32 * 4); })).unwrap();
    comp.send_and_dispatch(&wire(205, OP_SHM_POOL_CREATE_BUFFER, |w| {
        w.put_u32(206).put_u32(0).put_u32(64).put_u32(32).put_u32(64 * 4).put_u32(COMP_FOURCC_XRGB8888);
    })).unwrap();

    // 2) xdg_shell handshake + configure ack
    comp.send_and_dispatch(&wire(h.xdg_wm_base_id, OP_XDG_WM_BASE_GET_XDG_SURFACE, |w| { w.put_u32(210).put_u32(200); })).unwrap();
    let cfg = comp.send_and_dispatch(&wire(210, OP_XDG_SURFACE_GET_TOPLEVEL, |w| { w.put_u32(211); })).unwrap();
    let serial = WirePayloadReader::new(&cfg[0].payload).get_u32().unwrap();
    comp.send_and_dispatch(&wire(210, OP_XDG_SURFACE_ACK_CONFIGURE, |w| { w.put_u32(serial); })).unwrap();
    comp.send_and_dispatch(&wire(211, OP_XDG_TOPLEVEL_SET_TITLE, |w| { w.put_str("DAEHAN Terminal"); })).unwrap();
    comp.send_and_dispatch(&wire(211, OP_XDG_TOPLEVEL_SET_APP_ID, |w| { w.put_str("org.daehan.terminal"); })).unwrap();
    comp.send_and_dispatch(&wire(211, OP_XDG_TOPLEVEL_SET_FULLSCREEN, |_| {})).unwrap();
    let s200 = comp.core.surface(200).unwrap();
    assert_eq!(s200.acked_serial, serial);
    assert!(s200.fullscreen && s200.title == "DAEHAN Terminal");

    // 3) linux-dmabuf-v1 handshake + fail-closed missing fd rejection
    comp.send_and_dispatch(&wire(h.dmabuf_id, OP_DMABUF_CREATE_PARAMS, |w| { w.put_u32(220); })).unwrap();
    assert!(matches!(
        comp.send_and_dispatch(&wire(220, OP_DMABUF_PARAMS_ADD, |w| { w.put_u32(0).put_u32(0).put_u32(1920 * 4).put_u32(0).put_u32(0); })),
        Err(ProtocolError::InvalidArgument { .. })
    ));
    comp.send_and_dispatch(&wire_fds(220, OP_DMABUF_PARAMS_ADD, vec![33], |w| {
        w.put_u32(0).put_u32(0).put_u32(1920 * 4).put_u32(0).put_u32(0);
    })).unwrap();
    comp.send_and_dispatch(&wire(220, OP_DMABUF_PARAMS_CREATE_IMMED, |w| {
        w.put_u32(221).put_u32(1920).put_u32(1080).put_u32(COMP_FOURCC_XRGB8888).put_u32(0);
    })).unwrap();
    comp.send_and_dispatch(&wire(200, OP_SURFACE_ATTACH, |w| { w.put_u32(221).put_i32(0).put_i32(0); })).unwrap();
    comp.send_and_dispatch(&wire(200, OP_SURFACE_COMMIT, |_| {})).unwrap();
    let committed = comp.core.surface(200).unwrap().committed_buffer.unwrap();
    assert!(committed.is_dmabuf && committed.dmabuf_fd == 33);

    // 4) zwlr_layer_shell_v1 handshake
    let lr = comp.send_and_dispatch(&wire(h.layer_shell_id, OP_LAYER_SHELL_GET_LAYER_SURFACE, |w| {
        w.put_u32(230).put_u32(202).put_u32(h.output_id).put_u32(LayerShellLayer::Overlay as u32).put_str("daehan-hud");
    })).unwrap();
    let lserial = WirePayloadReader::new(&lr[0].payload).get_u32().unwrap();
    comp.send_and_dispatch(&wire(230, OP_LAYER_SURFACE_SET_SIZE, |w| { w.put_u32(320).put_u32(48); })).unwrap();
    comp.send_and_dispatch(&wire(230, OP_LAYER_SURFACE_ACK_CONFIGURE, |w| { w.put_u32(lserial); })).unwrap();
    assert_eq!(comp.shell_ime.occluding_overlay_count(), 1);

    // 5) zwp_text_input_v3 (fcitx5 preedit/commit + Password content_purpose)
    comp.send_and_dispatch(&wire(h.text_input_mgr_id, OP_TEXT_INPUT_MGR_GET_TEXT_INPUT, |w| { w.put_u32(240).put_u32(h.seat_id); })).unwrap();
    comp.send_and_dispatch(&wire(240, OP_TEXT_INPUT_ENABLE, |_| {})).unwrap();
    comp.send_and_dispatch(&wire(240, OP_TEXT_INPUT_SET_CURSOR_RECTANGLE, |w| { w.put_i32(100).put_i32(200).put_i32(2).put_i32(24); })).unwrap();
    comp.send_and_dispatch(&wire(240, OP_TEXT_INPUT_SET_CONTENT_TYPE, |w| { w.put_u32(0).put_u32(ImeContentPurpose::Password as u32); })).unwrap();
    comp.send_and_dispatch(&wire(240, OP_TEXT_INPUT_PREEDIT_STRING, |w| { w.put_str("fcitx5-preedit").put_i32(0).put_i32(14); })).unwrap();
    comp.send_and_dispatch(&wire(240, OP_TEXT_INPUT_COMMIT_STRING, |w| { w.put_str("fcitx5-committed"); })).unwrap();
    let done = comp.send_and_dispatch(&wire(240, OP_TEXT_INPUT_COMMIT, |_| {})).unwrap();
    assert_eq!(WirePayloadReader::new(&done[0].payload).get_u32().unwrap(), 1);
    assert!(comp.shell_ime.any_password_ime_active());
    assert_eq!(comp.shell_ime.text_input(240).unwrap().last_committed_text, "fcitx5-committed");

    // 6) wl_data_device bind
    comp.send_and_dispatch(&wire(h.data_device_mgr_id, OP_DATA_MGR_CREATE_DATA_SOURCE, |w| { w.put_u32(250); })).unwrap();
    comp.send_and_dispatch(&wire(h.data_device_mgr_id, OP_DATA_MGR_GET_DATA_DEVICE, |w| { w.put_u32(251).put_u32(h.seat_id); })).unwrap();

    // 7) xwayland_bridge on-demand sim lifecycle (0 OS spawns)
    assert_eq!(*comp.xwayland.state(), XwaylandState::Dormant);
    let xw = comp.send_and_dispatch(&wire(h.xwayland_bridge_id, OP_XWAYLAND_REQUEST_START, |_| {})).unwrap();
    let mut xr = WirePayloadReader::new(&xw[0].payload);
    assert_eq!((xr.get_u32().unwrap(), xr.get_str().unwrap(), xr.get_u32().unwrap()), (1, ":1".to_owned(), 1));
    comp.send_and_dispatch(&wire(h.xwayland_bridge_id, OP_XWAYLAND_MAP_WINDOW, |w| {
        w.put_u32(0x1000_0001).put_u32(201).put_u32(3).put_u32(800).put_u32(600).put_u32(0);
    })).unwrap();
    assert_eq!(comp.xwayland.mapped_window_count(), 1);
    assert!(comp.core.surface(201).unwrap().xwayland);
    comp.send_and_dispatch(&wire(h.xwayland_bridge_id, OP_XWAYLAND_UNMAP_WINDOW, |w| { w.put_u32(0x1000_0001); })).unwrap();
    assert!(comp.xwayland.reap_if_idle());
    assert_eq!(*comp.xwayland.state(), XwaylandState::Dormant);
    assert_eq!(comp.xwayland.external_process_spawns(), 0);

    // 8) daehan_ai_surface_v1 + fail-closed WS9
    comp.send_and_dispatch(&wire(h.ai_surface_id, OP_AI_SURF_BIND_WORKSPACE, |w| { w.put_u32(201).put_u32(2); })).unwrap();
    comp.send_and_dispatch(&wire(h.ai_surface_id, OP_AI_SURF_REGISTER_PASSWORD_ROI, |w| { w.put_u32(201).put_u32(8).put_u32(8).put_u32(32).put_u32(16); })).unwrap();
    comp.send_and_dispatch(&wire(h.ai_surface_id, OP_AI_SURF_REQUEST_PIP_EXPORT, |w| { w.put_u32(2).put_u32(60); })).unwrap();
    comp.send_and_dispatch(&wire(h.ai_surface_id, OP_AI_SURF_NOTIFY_GAME_MODE, |w| { w.put_u32(1); })).unwrap();
    assert!(comp.core.game_mode_active);
    assert!(matches!(
        comp.send_and_dispatch(&wire(h.ai_surface_id, OP_AI_SURF_BIND_WORKSPACE, |w| { w.put_u32(201).put_u32(9); })),
        Err(ProtocolError::InvalidArgument { .. })
    ));
}

#[test]
fn test_guard_harness_clipboard_gating_off_audit_enforce() {
    let mut comp = SimCompositorBackend::new(GuardMode::Enforce);
    let h = comp.bind_all_eight_protocols().unwrap();
    comp.send_and_dispatch(&wire(h.data_device_mgr_id, OP_DATA_MGR_CREATE_DATA_SOURCE, |w| { w.put_u32(300); })).unwrap();
    comp.send_and_dispatch(&wire(h.data_device_mgr_id, OP_DATA_MGR_GET_DATA_DEVICE, |w| { w.put_u32(301).put_u32(h.seat_id); })).unwrap();
    comp.send_and_dispatch(&wire(300, OP_DATA_SOURCE_OFFER, |w| { w.put_str("text/plain"); })).unwrap();
    comp.send_and_dispatch(&wire(300, OP_DATA_SOURCE_SET_PAYLOAD, |w| { w.put_u32(1).put_u32(0).put_array(b"ws1-sensitive-clip"); })).unwrap();
    comp.send_and_dispatch(&wire(301, OP_DATA_DEVICE_SET_SELECTION, |w| { w.put_u32(300).put_u32(1); })).unwrap();

    // Enforce: cross-WS WS1 -> WS2 blocks with 0 leaked bytes + audit entry
    let r = comp.send_and_dispatch(&wire(301, OP_DATA_DEVICE_REQUEST_PASTE, |w| { w.put_u32(2).put_str("text/plain").put_u32(0); })).unwrap();
    let mut rr = WirePayloadReader::new(&r[0].payload);
    assert_eq!(rr.get_u32().unwrap(), 0);
    assert_eq!(rr.get_str().unwrap(), "cross_workspace_clipboard_blocked");
    assert!(rr.get_array().unwrap().is_empty());
    assert_eq!(comp.shell_ime.guard.audit_count(), 1);

    // Same-WS allowed; operator-approved cross-WS allowed
    let same = comp.shell_ime.request_clipboard_paste(&mut comp.core, 1, "text/plain", false).unwrap();
    assert_eq!(same.verdict, GuardVerdict::Allow);
    assert_eq!(same.payload.as_deref(), Some(&b"ws1-sensitive-clip"[..]));
    let approved = comp.shell_ime.request_clipboard_paste(&mut comp.core, 2, "text/plain", true).unwrap();
    assert_eq!(approved.verdict, GuardVerdict::Allow);

    // Password-sensitive selection MUST stay blocked cross-WS under Enforce
    comp.send_and_dispatch(&wire(300, OP_DATA_SOURCE_SET_PAYLOAD, |w| { w.put_u32(1).put_u32(1).put_array(b"hunter2-token"); })).unwrap();
    let pwd_blocked = comp.shell_ime.request_clipboard_paste(&mut comp.core, 2, "text/plain", true).unwrap();
    assert!(pwd_blocked.verdict.is_blocked() && pwd_blocked.payload.is_none());

    // Audit allows with audit log; Off allows with 0 new audit logs
    comp.send_and_dispatch(&wire(300, OP_DATA_SOURCE_SET_PAYLOAD, |w| { w.put_u32(1).put_u32(0).put_array(b"audit-clip"); })).unwrap();
    let n0 = comp.shell_ime.guard.audit_count();
    comp.shell_ime.guard.set_mode(GuardMode::Audit);
    let aud = comp.shell_ime.request_clipboard_paste(&mut comp.core, 3, "text/plain", false).unwrap();
    assert!(matches!(aud.verdict, GuardVerdict::AuditAllow { .. }) && aud.payload.as_deref() == Some(&b"audit-clip"[..]));
    assert_eq!(comp.shell_ime.guard.audit_count(), n0 + 1);

    let n1 = comp.shell_ime.guard.audit_count();
    comp.shell_ime.guard.set_mode(GuardMode::Off);
    let off = comp.shell_ime.request_clipboard_paste(&mut comp.core, 4, "text/plain", false).unwrap();
    assert_eq!(off.verdict, GuardVerdict::Allow);
    assert_eq!(comp.shell_ime.guard.audit_count(), n1);
}

#[test]
fn test_pip_ws1_to_ws8_and_password_roi_zeroization_zero_residual_bytes() {
    let mut comp = SimCompositorBackend::new(GuardMode::Audit);
    let (w, h, stride) = (64u32, 32u32, 64u32 * 4);
    let roi_a = PasswordRoiBlackout::new(501, 4, 4, 16, 8);
    let roi_b = PasswordRoiBlackout::new(501, 32, 16, 12, 6);
    comp.pip.register_password_roi(1, roi_a).unwrap();

    for ws in 1..=8u8 {
        let mut pixels = vec![0xE7u8; (stride * h) as usize];
        let mut desc = make_ws_surface(ws, 500 + u32::from(ws), w, h, 60 + i32::from(ws));
        if ws == 1 { desc.password_rois.push(roi_b); }
        let rcpt = comp.pip.export_pip_frame(ws, &mut pixels, desc, 4, 16 * u64::from(ws), &mut comp.core.events).unwrap();
        assert!(rcpt.zero_copy_dmabuf && rcpt.frame_seq == 1);
        if ws == 1 {
            assert!(rcpt.blackout_applied && rcpt.blackout_roi_count == 2);
            assert_eq!(rcpt.blackout_zeroized_bytes, (16 * 8 + 12 * 6) * 4);
            assert_eq!(roi_a.verify_zeroized(&pixels, w, h, stride, 4), Ok(true));
            assert_eq!(roi_b.verify_zeroized(&pixels, w, h, stride, 4), Ok(true));
            assert_eq!(pixels[0], 0xE7);
            assert_eq!(pixels[((h - 1) * stride + (w - 1) * 4) as usize], 0xE7);
        } else {
            assert!(!rcpt.blackout_applied && rcpt.blackout_zeroized_bytes == 0);
        }
    }
    assert_eq!(comp.pip.exported_surfaces().len(), 8);

    // Out-of-bounds password ROI fails closed without advancing frame_seq or mutating pixels
    let mut bad_frame = vec![0x55u8; (stride * h) as usize];
    let mut bad_desc = make_ws_surface(2, 502, w, h, 62);
    bad_desc.password_rois.push(PasswordRoiBlackout::new(502, 60, 4, 16, 8));
    assert!(matches!(
        comp.pip.export_pip_frame(2, &mut bad_frame, bad_desc, 4, 200, &mut comp.core.events),
        Err(PipError::Wire(CompWireError::BlackoutOutOfBounds { .. }))
    ));
    assert_eq!(comp.pip.slot(2).unwrap().frame_seq, 1);
    assert!(bad_frame.iter().all(|&b| b == 0x55));

    let mut dummy = vec![0u8; (stride * h) as usize];
    assert!(matches!(
        comp.pip.export_pip_frame(0, &mut dummy, make_ws_surface(0, 1, w, h, 10), 4, 1, &mut comp.core.events),
        Err(PipError::InvalidPipWorkspaceId { workspace_id: 0 })
    ));
}

#[test]
fn test_ws0_fullscreen_direct_scanout_detector() {
    let mut comp = SimCompositorBackend::new(GuardMode::Audit);
    let h = comp.bind_all_eight_protocols().unwrap();
    comp.send_and_dispatch(&wire(h.compositor_id, OP_COMPOSITOR_CREATE_SURFACE, |w| { w.put_u32(700); })).unwrap();

    let ws0 = make_ws_surface(0, 700, 1920, 1080, 77);
    let d1 = comp.evaluate_ws0_direct_scanout(Some(&ws0), false);
    assert!(d1.eligible && d1.reason == DirectScanoutReason::EligibleFullscreenDmabuf && d1.target_refresh_hz == 144);

    let mut windowed = ws0.clone();
    windowed.fullscreen = false;
    assert_eq!(comp.evaluate_ws0_direct_scanout(Some(&windowed), false).reason, DirectScanoutReason::NotFullscreen);

    comp.send_and_dispatch(&wire(h.layer_shell_id, OP_LAYER_SHELL_GET_LAYER_SURFACE, |w| {
        w.put_u32(701).put_u32(700).put_u32(h.output_id).put_u32(LayerShellLayer::Overlay as u32).put_str("solace-pill");
    })).unwrap();
    assert_eq!(
        comp.evaluate_ws0_direct_scanout(Some(&ws0), false).reason,
        DirectScanoutReason::OccludedByLayerShellOverlay
    );
    comp.send_and_dispatch(&wire(701, OP_LAYER_SURFACE_SET_VISIBLE, |w| { w.put_u32(0); })).unwrap();
    assert!(comp.evaluate_ws0_direct_scanout(Some(&ws0), false).eligible);
    assert_eq!(comp.evaluate_ws0_direct_scanout(Some(&ws0), true).reason, DirectScanoutReason::PipOverlayActiveOnWs0);
}

#[test]
fn test_sub_10ms_takeover_epoch_drop_yield_marker_and_handback_reset() {
    let mut comp = SimCompositorBackend::new(GuardMode::Audit);
    let init = comp.seat.state(1).unwrap().clone();
    assert_eq!((init.owner, init.lease_epoch, init.efference_generation), (SeatOwner::AiParallel, 1, 1));

    for (seq, kc) in [(1u64, 30u16), (2u64, 48u16)] {
        let out = comp.seat.dispatch_ai_input(
            AiInputPacket { workspace_id: 1, lease_epoch: 1, op: BoundedGuiOp::KeyTap { keycode: kc }, seq },
            &mut comp.core.events,
        ).unwrap();
        assert_eq!(out, InputDispatchOutcome::Accepted { workspace_id: 1, lease_epoch: 1, seq });
    }

    let tk = comp.seat.takeover(1, &mut comp.core.events).unwrap();
    assert!(tk.within_10ms_sla && tk.takeover_latency_us < COMP_TAKEOVER_SLA_US);
    assert_eq!((tk.previous_owner, tk.new_owner, tk.lease_epoch), (SeatOwner::AiParallel, SeatOwner::HumanTakeover, 2));
    assert_eq!(tk.yield_markers.len(), 3);
    assert!(tk.yield_markers.iter().all(|m| m.ev_type == LINUX_EV_KEY && m.ev_value == 0 && m.syn_report));

    for stale_epoch in [1u64, 2u64] {
        let drop_res = comp.seat.dispatch_ai_input(
            AiInputPacket { workspace_id: 1, lease_epoch: stale_epoch, op: BoundedGuiOp::ButtonClick { button: 1, x_px: 120, y_px: 80 }, seq: 10 + stale_epoch },
            &mut comp.core.events,
        ).unwrap();
        assert_eq!(drop_res, InputDispatchOutcome::DroppedStaleEpoch {
            workspace_id: 1, packet_epoch: stale_epoch, active_epoch: 2, active_owner: SeatOwner::HumanTakeover,
        });
    }
    assert_eq!(comp.seat.total_stale_dropped(), 2);

    let hb = comp.seat.handback(1, &mut comp.core.events).unwrap();
    assert_eq!((hb.new_owner, hb.lease_epoch, hb.efference_generation), (SeatOwner::AiParallel, 3, 2));
    assert!(hb.efference_baseline_reset);

    let stale_after = comp.seat.dispatch_ai_input(
        AiInputPacket { workspace_id: 1, lease_epoch: 2, op: BoundedGuiOp::PointerMove { x_px: 5, y_px: 5 }, seq: 20 },
        &mut comp.core.events,
    ).unwrap();
    assert!(matches!(stale_after, InputDispatchOutcome::DroppedStaleEpoch { packet_epoch: 2, active_epoch: 3, .. }));
    let ok_after = comp.seat.dispatch_ai_input(
        AiInputPacket { workspace_id: 1, lease_epoch: 3, op: BoundedGuiOp::PointerMove { x_px: 5, y_px: 5 }, seq: 21 },
        &mut comp.core.events,
    ).unwrap();
    assert_eq!(ok_after, InputDispatchOutcome::Accepted { workspace_id: 1, lease_epoch: 3, seq: 21 });
    assert!(comp.core.events.iter().any(|e| matches!(e, AiSurfaceEvent::SeatTakeover { yield_marker_ev_key_zero: true, .. })));
    assert!(comp.core.events.iter().any(|e| matches!(e, AiSurfaceEvent::SeatHandback { efference_baseline_reset: true, .. })));
}

#[test]
fn test_daehan_comp_cli_sim_self_check_and_honest_hw_backend_probes() {
    let bin = env!("CARGO_BIN_EXE_daehan-comp");
    let out = Command::new(bin).args(["--mode", "sim", "--self-check"]).output().expect("spawn --self-check");
    assert!(out.status.success(), "exit={:?} stderr={}", out.status.code(), String::from_utf8_lossy(&out.stderr));
    let parsed = parse_json(String::from_utf8(out.stdout).unwrap().trim()).expect("valid self-check JSON");
    assert_eq!(parsed.get("self_check_passed"), Some(&JsonValue::Bool(true)));
    assert_eq!(parsed.get("protocols_bound").and_then(|v| v.as_i64()), Some(8));
    assert_eq!(parsed.get("password_roi_residual_bytes").and_then(|v| v.as_i64()), Some(0));
    assert_eq!(parsed.get("xwayland_external_spawns").and_then(|v| v.as_i64()), Some(0));
    assert!(parsed.get("takeover_latency_us").and_then(|v| v.as_i64()).unwrap_or(99_999) < 10_000);
    let snap = parsed.get("snapshot").expect("snapshot present");
    assert_eq!(snap.get("attached"), Some(&JsonValue::Bool(true)));
    assert_eq!(snap.get("bound_protocols").and_then(|v| v.as_array()).map(|a| a.len()), Some(8));

    for backend in ["drm-kms", "nested"] {
        let probe_out = Command::new(bin).args(["--backend", backend]).output().expect("spawn backend probe");
        assert_ne!(probe_out.status.code(), Some(101), "daehan-comp --backend {backend} panicked");
        let j = parse_json(String::from_utf8(probe_out.stdout).unwrap().trim()).expect("valid probe JSON");
        assert_eq!(j.get("backend").and_then(|v| v.as_str()), Some(backend));
        assert!(j.get("probe").is_some());
    }
}

fn append_cmsg(buf: &mut Vec<u8>, level: i32, ty: i32, data: &[u8]) {
    let align = core::mem::align_of::<usize>();
    let hdr_sz = core::mem::size_of::<usize>() + 8;
    let hdr_aligned = (hdr_sz + align - 1) & !(align - 1);
    let cmsg_len = hdr_aligned + data.len();
    buf.extend_from_slice(&cmsg_len.to_ne_bytes());
    buf.extend_from_slice(&level.to_ne_bytes());
    buf.extend_from_slice(&ty.to_ne_bytes());
    while buf.len() % align != 0 {
        buf.push(0);
    }
    buf.extend_from_slice(data);
    while buf.len() % align != 0 {
        buf.push(0);
    }
}

#[test]
fn test_regression_major1_scm_rights_excess_multi_cmsg_and_ctrunc_closes_all_fds() {
    // (a) Odd max_fds=1 padding slack: kernel installs 2 FDs; excess FD MUST be closed immediately.
    let mut cbuf_slack = Vec::new();
    let mut fds2 = Vec::new();
    fds2.extend_from_slice(&10i32.to_ne_bytes());
    fds2.extend_from_slice(&11i32.to_ne_bytes());
    append_cmsg(&mut cbuf_slack, LINUX_SOL_SOCKET, LINUX_SCM_RIGHTS, &fds2);
    let mut closed = Vec::new();
    let got = finalize_scm_rights_control_buf(&cbuf_slack, 0, 1, |fd| closed.push(fd)).unwrap();
    assert_eq!(got, vec![10]);
    assert_eq!(closed, vec![11]);

    // (b) Multiple cmsghdr chain: SCM_CREDENTIALS + SCM_RIGHTS([20,21]) + SCM_RIGHTS([22,23]).
    let mut cbuf_multi = Vec::new();
    append_cmsg(&mut cbuf_multi, LINUX_SOL_SOCKET, 2 /* SCM_CREDENTIALS */, &[0u8; 12]);
    let mut d1 = Vec::new();
    d1.extend_from_slice(&20i32.to_ne_bytes());
    d1.extend_from_slice(&21i32.to_ne_bytes());
    append_cmsg(&mut cbuf_multi, LINUX_SOL_SOCKET, LINUX_SCM_RIGHTS, &d1);
    let mut d2 = Vec::new();
    d2.extend_from_slice(&22i32.to_ne_bytes());
    d2.extend_from_slice(&23i32.to_ne_bytes());
    append_cmsg(&mut cbuf_multi, LINUX_SOL_SOCKET, LINUX_SCM_RIGHTS, &d2);
    closed.clear();
    let got2 = finalize_scm_rights_control_buf(&cbuf_multi, 0, 2, |fd| closed.push(fd)).unwrap();
    assert_eq!(got2, vec![20, 21]);
    assert_eq!(closed, vec![22, 23]);

    // (c) MSG_CTRUNC flag: close BOTH excess AND collected FDs and return error.
    let mut cbuf_trunc = Vec::new();
    let mut d3 = Vec::new();
    for fd in [30i32, 31, 32] {
        d3.extend_from_slice(&fd.to_ne_bytes());
    }
    append_cmsg(&mut cbuf_trunc, LINUX_SOL_SOCKET, LINUX_SCM_RIGHTS, &d3);
    closed.clear();
    let err = finalize_scm_rights_control_buf(&cbuf_trunc, LINUX_MSG_CTRUNC, 2, |fd| closed.push(fd));
    assert_eq!(err, Err(FfiTransportError::ControlMessageTruncated { discarded_fds: 2 }));
    assert_eq!(closed, vec![32, 30, 31]);

    // (d) Malformed cmsg_len < hdr_aligned and usize::MAX overflow never panic or loop.
    let mut bad = Vec::new();
    bad.extend_from_slice(&4usize.to_ne_bytes());
    bad.extend_from_slice(&LINUX_SOL_SOCKET.to_ne_bytes());
    bad.extend_from_slice(&LINUX_SCM_RIGHTS.to_ne_bytes());
    assert_eq!(finalize_scm_rights_control_buf(&bad, 0, 4, |_| {}).unwrap(), Vec::<i32>::new());
    let mut ovf = Vec::new();
    ovf.extend_from_slice(&usize::MAX.to_ne_bytes());
    ovf.extend_from_slice(&LINUX_SOL_SOCKET.to_ne_bytes());
    ovf.extend_from_slice(&LINUX_SCM_RIGHTS.to_ne_bytes());
    assert_eq!(finalize_scm_rights_control_buf(&ovf, 0, 4, |_| {}).unwrap(), Vec::<i32>::new());
}

#[test]
fn test_regression_major2_clipboard_wire_forgery_and_u32_ws_truncation() {
    let mut comp = SimCompositorBackend::new(GuardMode::Enforce);
    let h = comp.bind_all_eight_protocols().unwrap();
    comp.send_and_dispatch(&wire(h.compositor_id, OP_COMPOSITOR_CREATE_SURFACE, |w| { w.put_u32(400); })).unwrap();
    comp.send_and_dispatch(&wire(h.data_device_mgr_id, OP_DATA_MGR_CREATE_DATA_SOURCE, |w| { w.put_u32(401); })).unwrap();
    comp.send_and_dispatch(&wire(h.data_device_mgr_id, OP_DATA_MGR_GET_DATA_DEVICE, |w| { w.put_u32(402).put_u32(h.seat_id); })).unwrap();
    comp.send_and_dispatch(&wire(401, OP_DATA_SOURCE_OFFER, |w| { w.put_str("text/plain"); })).unwrap();
    comp.send_and_dispatch(&wire(401, OP_DATA_SOURCE_SET_PAYLOAD, |w| { w.put_u32(1).put_u32(0).put_array(b"ws1-secret-doc"); })).unwrap();
    comp.send_and_dispatch(&wire(402, OP_DATA_DEVICE_SET_SELECTION, |w| { w.put_u32(401).put_u32(1); })).unwrap();

    // Untrusted client sends forged wire approved=1 -> MUST be blocked under Enforce!
    let forged = comp.send_and_dispatch(&wire(402, OP_DATA_DEVICE_REQUEST_PASTE, |w| {
        w.put_u32(2).put_str("text/plain").put_u32(1);
    })).unwrap();
    let mut fr = WirePayloadReader::new(&forged[0].payload);
    assert_eq!(fr.get_u32().unwrap(), 0);
    assert_eq!(fr.get_str().unwrap(), "cross_workspace_clipboard_blocked");
    assert!(fr.get_array().unwrap().is_empty());

    // Privileged single-use ticket allows EXACTLY ONE wire paste, then expires.
    comp.shell_ime.grant_operator_clipboard_approval(1, 2).unwrap();
    assert!(comp.shell_ime.has_operator_clipboard_approval(1, 2));
    let granted = comp.send_and_dispatch(&wire(402, OP_DATA_DEVICE_REQUEST_PASTE, |w| {
        w.put_u32(2).put_str("text/plain").put_u32(0);
    })).unwrap();
    let mut gr = WirePayloadReader::new(&granted[0].payload);
    assert_eq!(gr.get_u32().unwrap(), 1);
    assert_eq!(gr.get_str().unwrap(), "allowed");
    assert_eq!(gr.get_array().unwrap(), b"ws1-secret-doc");
    assert!(!comp.shell_ime.has_operator_clipboard_approval(1, 2));

    // Replaying paste with forged approved=1 MUST fail closed again.
    let replay = comp.send_and_dispatch(&wire(402, OP_DATA_DEVICE_REQUEST_PASTE, |w| {
        w.put_u32(2).put_str("text/plain").put_u32(1);
    })).unwrap();
    assert_eq!(WirePayloadReader::new(&replay[0].payload).get_u32().unwrap(), 0);

    // Password-sensitive selection MUST remain blocked even if operator ticket was granted.
    comp.send_and_dispatch(&wire(401, OP_DATA_SOURCE_SET_PAYLOAD, |w| { w.put_u32(1).put_u32(1).put_array(b"pw-token"); })).unwrap();
    comp.shell_ime.grant_operator_clipboard_approval(1, 2).unwrap();
    let pw_res = comp.send_and_dispatch(&wire(402, OP_DATA_DEVICE_REQUEST_PASTE, |w| {
        w.put_u32(2).put_str("text/plain").put_u32(1);
    })).unwrap();
    let mut pr = WirePayloadReader::new(&pw_res[0].payload);
    assert_eq!(pr.get_u32().unwrap(), 0);
    assert_eq!(pr.get_str().unwrap(), "password_field_clipboard_blocked");
    assert!(pr.get_array().unwrap().is_empty());

    // u32 -> u8 truncation attacks (257 == 0x101 -> 1, 256 == 0x100 -> 0) MUST fail closed.
    for raw_ws in [9u32, 256u32, 257u32, u32::MAX] {
        assert!(matches!(
            comp.send_and_dispatch(&wire(402, OP_DATA_DEVICE_REQUEST_PASTE, |w| {
                w.put_u32(raw_ws).put_str("text/plain").put_u32(0);
            })),
            Err(ProtocolError::InvalidArgument { .. })
        ));
        assert!(matches!(
            comp.send_and_dispatch(&wire(401, OP_DATA_SOURCE_SET_PAYLOAD, |w| {
                w.put_u32(raw_ws).put_u32(0).put_array(b"x");
            })),
            Err(ProtocolError::InvalidArgument { .. })
        ));
        assert!(matches!(
            comp.send_and_dispatch(&wire(h.xwayland_bridge_id, OP_XWAYLAND_MAP_WINDOW, |w| {
                w.put_u32(0x2000_0001).put_u32(400).put_u32(raw_ws).put_u32(640).put_u32(480).put_u32(0);
            })),
            Err(ProtocolError::InvalidArgument { .. })
        ));
    }
    assert_eq!(comp.xwayland.mapped_window_count(), 0);
}

#[test]
fn test_regression_major3_fourcc_bpp_nv12_uv_and_auto_merge_wire_ime_blackout() {
    let mut comp = SimCompositorBackend::new(GuardMode::Enforce);
    let h = comp.bind_all_eight_protocols().unwrap();
    for sid in [601u32, 602u32, 603u32] {
        comp.send_and_dispatch(&wire(h.compositor_id, OP_COMPOSITOR_CREATE_SURFACE, |w| { w.put_u32(sid); })).unwrap();
    }

    // (a) XRGB8888 with mismatched bpp=1 MUST fail closed without mutating pixels.
    let (w, ht) = (64u32, 32u32);
    let mut rgb_bad = vec![0xCCu8; (w * ht * 4) as usize];
    let mut bad_bpp_desc = make_ws_surface(1, 601, w, ht, 81);
    bad_bpp_desc.password_rois.push(PasswordRoiBlackout::new(601, 4, 4, 16, 8));
    assert!(matches!(
        comp.export_pip_frame(1, &mut rgb_bad, bad_bpp_desc, 1, 16),
        Err(PipError::Wire(CompWireError::FourccBppMismatch { expected_bpp: 4, actual_bpp: 1, .. }))
    ));
    assert!(rgb_bad.iter().all(|&b| b == 0xCC));
    assert_eq!(comp.pip.slot(1).unwrap().frame_seq, 0);

    // (b) Unsupported FourCC fails closed.
    let mut unk_desc = make_ws_surface(1, 601, w, ht, 81);
    unk_desc.fourcc = 0xDEAD_BEEF;
    assert!(matches!(
        comp.export_pip_frame(1, &mut rgb_bad, unk_desc, 4, 16),
        Err(PipError::Wire(CompWireError::UnsupportedFourcc { fourcc: 0xDEAD_BEEF }))
    ));

    // (c) NV12 password ROI zeroizes Y=0x00 AND neutralizes 2x2 subsampled UV=0x80.
    let nv12_y = (w * ht) as usize;
    let mut nv12 = vec![0xEEu8; nv12_y + (w * (ht / 2)) as usize];
    let nv12_roi = PasswordRoiBlackout::new(601, 3, 5, 5, 3);
    let mut nv12_desc = make_ws_surface(2, 601, w, ht, 82);
    nv12_desc.fourcc = COMP_FOURCC_NV12;
    nv12_desc.stride_bytes = w;
    nv12_desc.password_rois.push(nv12_roi);
    let rcpt_nv12 = comp.export_pip_frame(2, &mut nv12, nv12_desc.clone(), 1, 32).unwrap();
    assert!(rcpt_nv12.blackout_applied && rcpt_nv12.blackout_zeroized_bytes == 5 * 3 + 2 * 6);
    assert_eq!(nv12_roi.verify_zeroized_for_fourcc(&nv12, w, ht, w, COMP_FOURCC_NV12), Ok(true));
    assert_eq!(nv12[0], 0xEE);
    assert_eq!(nv12[nv12_y + 2 * (w as usize) + 2], COMP_NV12_NEUTRAL_CHROMA);
    assert_eq!(nv12[nv12_y], 0xEE);
    // NV12 missing UV plane fails closed atomically with 0 bytes mutated.
    let mut nv12_short = vec![0xAAu8; nv12_y];
    assert!(matches!(
        comp.export_pip_frame(2, &mut nv12_short, nv12_desc, 1, 48),
        Err(PipError::Wire(CompWireError::BufferTooSmall { .. }))
    ));
    assert!(nv12_short.iter().all(|&b| b == 0xAA));

    // (d) Wire-registered daehan_ai_surface_v1 password ROI auto-merges into SimCompositorBackend::export_pip_frame.
    comp.send_and_dispatch(&wire(h.ai_surface_id, OP_AI_SURF_REGISTER_PASSWORD_ROI, |w| {
        w.put_u32(601).put_u32(8).put_u32(4).put_u32(16).put_u32(8);
    })).unwrap();
    let mut ws3_frame = vec![0x7Au8; (w * ht * 4) as usize];
    let ws3_desc = make_ws_surface(3, 601, w, ht, 83);
    let rcpt3 = comp.export_pip_frame(3, &mut ws3_frame, ws3_desc, 4, 64).unwrap();
    assert!(rcpt3.blackout_applied && rcpt3.blackout_zeroized_bytes == 16 * 8 * 4);
    assert_eq!(
        PasswordRoiBlackout::new(601, 8, 4, 16, 8).verify_zeroized(&ws3_frame, w, ht, w * 4, 4),
        Ok(true)
    );

    // (e) Active zwp_text_input_v3 Pin/Password focus blacks out entire surface fail-safe when no ROI registered.
    comp.send_and_dispatch(&wire(h.text_input_mgr_id, OP_TEXT_INPUT_MGR_GET_TEXT_INPUT, |w| {
        w.put_u32(640).put_u32(h.seat_id);
    })).unwrap();
    comp.send_and_dispatch(&wire(640, OP_TEXT_INPUT_ENABLE, |_| {})).unwrap();
    comp.send_and_dispatch(&wire(640, OP_TEXT_INPUT_SET_CONTENT_TYPE, |w| {
        w.put_u32(0).put_u32(ImeContentPurpose::Pin as u32);
    })).unwrap();
    comp.send_and_dispatch(&wire(640, OP_TEXT_INPUT_COMMIT, |_| {})).unwrap();
    assert!(comp.shell_ime.focus_text_input(640, Some(602)));

    let mut ws4_frame = vec![0x99u8; (w * ht * 4) as usize];
    let rcpt4 = comp.export_pip_frame(4, &mut ws4_frame, make_ws_surface(4, 602, w, ht, 84), 4, 80).unwrap();
    assert!(rcpt4.blackout_applied && rcpt4.blackout_zeroized_bytes == (w * ht * 4) as usize);
    assert!(ws4_frame.iter().all(|&b| b == 0));

    // Unrelated unfocused surface 603 on WS5 is NOT falsely blacked out.
    let mut ws5_frame = vec![0x42u8; (w * ht * 4) as usize];
    let rcpt5 = comp.export_pip_frame(5, &mut ws5_frame, make_ws_surface(5, 603, w, ht, 85), 4, 96).unwrap();
    assert!(!rcpt5.blackout_applied && ws5_frame.iter().all(|&b| b == 0x42));
}

#[test]
fn test_regression_nit1_layer_surface_and_text_input_destroy_reuses_object_ids() {
    let mut comp = SimCompositorBackend::new(GuardMode::Audit);
    let h = comp.bind_all_eight_protocols().unwrap();
    comp.send_and_dispatch(&wire(h.compositor_id, OP_COMPOSITOR_CREATE_SURFACE, |w| { w.put_u32(800); })).unwrap();

    // zwlr_layer_surface_v1 destroy removes ID from core.objects so ID 830 can be safely reused.
    comp.send_and_dispatch(&wire(h.layer_shell_id, OP_LAYER_SHELL_GET_LAYER_SURFACE, |w| {
        w.put_u32(830).put_u32(800).put_u32(h.output_id).put_u32(LayerShellLayer::Top as u32).put_str("hud-1");
    })).unwrap();
    comp.send_and_dispatch(&wire(830, OP_LAYER_SURFACE_DESTROY, |_| {})).unwrap();
    assert!(comp.core.object_kind(830).is_none());
    comp.send_and_dispatch(&wire(h.layer_shell_id, OP_LAYER_SHELL_GET_LAYER_SURFACE, |w| {
        w.put_u32(830).put_u32(800).put_u32(h.output_id).put_u32(LayerShellLayer::Overlay as u32).put_str("hud-2");
    })).unwrap();
    assert_eq!(comp.shell_ime.layer_surface(830).unwrap().namespace, "hud-2");

    // zwp_text_input_v3 destroy removes ID from core.objects so ID 840 can be safely reused.
    comp.send_and_dispatch(&wire(h.text_input_mgr_id, OP_TEXT_INPUT_MGR_GET_TEXT_INPUT, |w| {
        w.put_u32(840).put_u32(h.seat_id);
    })).unwrap();
    comp.send_and_dispatch(&wire(840, OP_TEXT_INPUT_DESTROY, |_| {})).unwrap();
    assert!(comp.core.object_kind(840).is_none());
    comp.send_and_dispatch(&wire(h.text_input_mgr_id, OP_TEXT_INPUT_MGR_GET_TEXT_INPUT, |w| {
        w.put_u32(840).put_u32(h.seat_id);
    })).unwrap();
    assert!(comp.shell_ime.text_input(840).is_some());
}
