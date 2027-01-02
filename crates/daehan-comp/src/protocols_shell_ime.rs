// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Shell, IME (`fcitx5`), and GuardHarness-gated Clipboard Wayland protocol state machines
//! (`0` unsafe, `0` `std::net`, `0` external crates): `zwlr_layer_shell_v1`, `zwp_text_input_v3`,
//! and `wl_data_device` (`GuardHarness(Off|Audit|Enforce)`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::time::Instant;

use daehan_contract::comp_wire::AiSurfaceEvent;
use daehan_contract::guard_harness::{
    GuardAuditEvent, GuardCheckKind, GuardMode, GuardProfile, GuardVerdict,
};
use daehan_contract::os_bus::MAX_PARALLEL_WORKSPACES;

use crate::protocols_core::{CoreProtocolState, ProtocolError, WireObjectKind};
use crate::wire_socket::{WireMessage, WirePayloadReader, WirePayloadWriter};

pub const COMP_GUARD_AUDIT_RING_CAP: usize = 256;

pub const OP_LAYER_SHELL_GET_LAYER_SURFACE: u16 = 0;
pub const OP_LAYER_SURFACE_SET_SIZE: u16 = 0;
pub const OP_LAYER_SURFACE_SET_ANCHOR: u16 = 1;
pub const OP_LAYER_SURFACE_SET_EXCLUSIVE_ZONE: u16 = 2;
pub const OP_LAYER_SURFACE_SET_KB_INTERACTIVITY: u16 = 4;
pub const OP_LAYER_SURFACE_ACK_CONFIGURE: u16 = 6;
pub const OP_LAYER_SURFACE_DESTROY: u16 = 7;
pub const OP_LAYER_SURFACE_SET_VISIBLE: u16 = 8;
pub const EV_LAYER_SURFACE_CONFIGURE: u16 = 0;

pub const OP_TEXT_INPUT_MGR_GET_TEXT_INPUT: u16 = 1;
pub const OP_TEXT_INPUT_DESTROY: u16 = 0;
pub const OP_TEXT_INPUT_ENABLE: u16 = 1;
pub const OP_TEXT_INPUT_DISABLE: u16 = 2;
pub const OP_TEXT_INPUT_SET_SURROUNDING_TEXT: u16 = 3;
pub const OP_TEXT_INPUT_SET_CONTENT_TYPE: u16 = 5;
pub const OP_TEXT_INPUT_SET_CURSOR_RECTANGLE: u16 = 6;
pub const OP_TEXT_INPUT_COMMIT: u16 = 7;
pub const OP_TEXT_INPUT_PREEDIT_STRING: u16 = 8;
pub const OP_TEXT_INPUT_COMMIT_STRING: u16 = 9;
pub const EV_TEXT_INPUT_DONE: u16 = 5;

pub const OP_DATA_MGR_CREATE_DATA_SOURCE: u16 = 0;
pub const OP_DATA_MGR_GET_DATA_DEVICE: u16 = 1;
pub const OP_DATA_SOURCE_OFFER: u16 = 0;
pub const OP_DATA_SOURCE_SET_PAYLOAD: u16 = 3;
pub const OP_DATA_DEVICE_SET_SELECTION: u16 = 1;
pub const OP_DATA_DEVICE_REQUEST_PASTE: u16 = 2;
pub const EV_DATA_DEVICE_PASTE_RESULT: u16 = 10;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LayerShellLayer {
    Background = 0,
    Bottom = 1,
    Top = 2,
    Overlay = 3,
}

impl LayerShellLayer {
    #[must_use]
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Background),
            1 => Some(Self::Bottom),
            2 => Some(Self::Top),
            3 => Some(Self::Overlay),
            _ => None,
        }
    }

    #[must_use]
    pub const fn occludes_fullscreen_ws0(self) -> bool {
        matches!(self, Self::Top | Self::Overlay)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerSurfaceState {
    pub object_id: u32,
    pub surface_id: u32,
    pub layer: LayerShellLayer,
    pub namespace: String,
    pub width: u32,
    pub height: u32,
    pub anchor_mask: u32,
    pub exclusive_zone: i32,
    pub keyboard_interactivity: u32,
    pub visible: bool,
    pub configured_serial: u32,
    pub acked_serial: u32,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImeContentPurpose {
    Normal = 0,
    Alpha = 1,
    Digits = 2,
    Number = 3,
    Phone = 4,
    Url = 5,
    Email = 6,
    Name = 7,
    Password = 8,
    Pin = 9,
}

impl ImeContentPurpose {
    #[must_use]
    pub const fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Alpha,
            2 => Self::Digits,
            3 => Self::Number,
            4 => Self::Phone,
            5 => Self::Url,
            6 => Self::Email,
            7 => Self::Name,
            8 => Self::Password,
            9 => Self::Pin,
            _ => Self::Normal,
        }
    }

    #[must_use]
    pub const fn is_password_sensitive(self) -> bool {
        matches!(self, Self::Password | Self::Pin)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextInputV3State {
    pub object_id: u32,
    pub seat_id: u32,
    pub focused_surface_id: Option<u32>,
    pub pending_enabled: bool,
    pub enabled: bool,
    pub pending_surrounding: String,
    pub surrounding_text: String,
    pub pending_content_hint: u32,
    pub pending_content_purpose: ImeContentPurpose,
    pub content_hint: u32,
    pub content_purpose: ImeContentPurpose,
    pub pending_cursor_rect: (i32, i32, i32, i32),
    pub cursor_rect: (i32, i32, i32, i32),
    pub preedit_text: String,
    pub preedit_cursor_begin: i32,
    pub preedit_cursor_end: i32,
    pub last_committed_text: String,
    pub commit_serial: u32,
}

impl TextInputV3State {
    fn new(object_id: u32, seat_id: u32) -> Self {
        Self {
            object_id, seat_id, focused_surface_id: None,
            pending_enabled: false, enabled: false,
            pending_surrounding: String::new(), surrounding_text: String::new(),
            pending_content_hint: 0, pending_content_purpose: ImeContentPurpose::Normal,
            content_hint: 0, content_purpose: ImeContentPurpose::Normal,
            pending_cursor_rect: (0, 0, 0, 0), cursor_rect: (0, 0, 0, 0),
            preedit_text: String::new(), preedit_cursor_begin: 0, preedit_cursor_end: 0,
            last_committed_text: String::new(), commit_serial: 0,
        }
    }

    #[must_use]
    pub const fn is_password_active(&self) -> bool {
        self.enabled && self.content_purpose.is_password_sensitive()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClipboardDataSource {
    pub object_id: u32,
    pub src_workspace: u8,
    pub mime_types: Vec<String>,
    pub payload: Vec<u8>,
    pub password_sensitive: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClipboardTransferOutcome {
    pub verdict: GuardVerdict,
    pub src_workspace: u8,
    pub dst_workspace: u8,
    pub mime_type: String,
    pub payload: Option<Vec<u8>>,
}

/// Detachable `GuardHarness` (`Off | Audit | Enforce`) gating cross-workspace clipboard transfers.
#[derive(Debug, Clone)]
pub struct CompGuardHarness {
    profile: GuardProfile,
    mode: GuardMode,
    audit_ring: VecDeque<GuardAuditEvent>,
    next_seq: u64,
    epoch_start: Instant,
}

impl CompGuardHarness {
    #[must_use]
    pub fn new(profile: GuardProfile, mode: GuardMode) -> Self {
        Self { profile, mode, audit_ring: VecDeque::with_capacity(64), next_seq: 1, epoch_start: Instant::now() }
    }

    #[must_use]
    pub fn for_profile(profile: GuardProfile) -> Self {
        Self::new(profile, GuardMode::default_for_profile(profile))
    }

    #[must_use]
    pub const fn mode(&self) -> GuardMode { self.mode }
    #[must_use]
    pub const fn profile(&self) -> GuardProfile { self.profile }
    pub fn set_mode(&mut self, mode: GuardMode) { self.mode = mode; }

    fn push_audit(&mut self, check_kind: GuardCheckKind, reason: String, detail: String) {
        if self.audit_ring.len() >= COMP_GUARD_AUDIT_RING_CAP {
            let _ = self.audit_ring.pop_front();
        }
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        self.audit_ring.push_back(GuardAuditEvent {
            seq, mono_ms: self.epoch_start.elapsed().as_millis() as u64,
            check_kind, mode: self.mode, reason, detail,
        });
    }

    pub fn evaluate_clipboard_transfer(
        &mut self,
        src_workspace: u8,
        dst_workspace: u8,
        mime_type: &str,
        password_sensitive: bool,
        explicit_operator_approved: bool,
    ) -> GuardVerdict {
        if password_sensitive && src_workspace != dst_workspace {
            let detail = format!("password_clipboard ws{src_workspace}->ws{dst_workspace} mime={mime_type}");
            return match self.mode {
                GuardMode::Off => GuardVerdict::Allow,
                GuardMode::Audit => {
                    let reason = "password_field_clipboard_audit_allow".to_owned();
                    self.push_audit(GuardCheckKind::PasswordField, reason.clone(), detail);
                    GuardVerdict::AuditAllow { reason }
                }
                GuardMode::Enforce => {
                    let reason = "password_field_clipboard_blocked".to_owned();
                    self.push_audit(GuardCheckKind::PasswordField, reason.clone(), detail);
                    GuardVerdict::Block { reason }
                }
            };
        }
        if src_workspace == dst_workspace || explicit_operator_approved {
            return GuardVerdict::Allow;
        }
        let detail = format!("cross_ws_clipboard ws{src_workspace}->ws{dst_workspace} mime={mime_type}");
        match self.mode {
            GuardMode::Off => GuardVerdict::Allow,
            GuardMode::Audit => {
                let reason = "cross_workspace_clipboard_audit_allow".to_owned();
                self.push_audit(GuardCheckKind::TaintApproval, reason.clone(), detail);
                GuardVerdict::AuditAllow { reason }
            }
            GuardMode::Enforce => {
                let reason = "cross_workspace_clipboard_blocked".to_owned();
                self.push_audit(GuardCheckKind::TaintApproval, reason.clone(), detail);
                GuardVerdict::Block { reason }
            }
        }
    }

    #[must_use]
    pub fn audit_events(&self) -> Vec<GuardAuditEvent> { self.audit_ring.iter().cloned().collect() }
    #[must_use]
    pub fn audit_count(&self) -> usize { self.audit_ring.len() }
}

#[derive(Debug)]
pub struct ShellImeState {
    pub guard: CompGuardHarness,
    layer_surfaces: BTreeMap<u32, LayerSurfaceState>,
    text_inputs: BTreeMap<u32, TextInputV3State>,
    data_sources: BTreeMap<u32, ClipboardDataSource>,
    data_devices: BTreeMap<u32, u32>,
    active_selection_source: Option<u32>,
    operator_clipboard_approvals: BTreeSet<(u8, u8)>,
    pub last_transfer: Option<ClipboardTransferOutcome>,
}

impl Default for ShellImeState {
    fn default() -> Self { Self::new(GuardProfile::Desktop, GuardMode::Audit) }
}

impl ShellImeState {
    #[must_use]
    pub fn new(profile: GuardProfile, mode: GuardMode) -> Self {
        Self {
            guard: CompGuardHarness::new(profile, mode),
            layer_surfaces: BTreeMap::new(),
            text_inputs: BTreeMap::new(),
            data_sources: BTreeMap::new(),
            data_devices: BTreeMap::new(),
            active_selection_source: None,
            operator_clipboard_approvals: BTreeSet::new(),
            last_transfer: None,
        }
    }

    #[must_use]
    pub fn occluding_overlay_count(&self) -> usize {
        self.layer_surfaces.values().filter(|ls| ls.visible && ls.layer.occludes_fullscreen_ws0()).count()
    }
    #[must_use]
    pub fn layer_surface(&self, id: u32) -> Option<&LayerSurfaceState> { self.layer_surfaces.get(&id) }
    #[must_use]
    pub fn text_input(&self, id: u32) -> Option<&TextInputV3State> { self.text_inputs.get(&id) }
    #[must_use]
    pub fn any_password_ime_active(&self) -> bool { self.text_inputs.values().any(TextInputV3State::is_password_active) }

    /// Returns `true` if any active `zwp_text_input_v3` (`Password | Pin`) is focused on `surface_id`.
    #[must_use]
    pub fn is_password_ime_active_for_surface(&self, surface_id: u32) -> bool {
        self.text_inputs
            .values()
            .any(|ti| ti.is_password_active() && ti.focused_surface_id == Some(surface_id))
    }

    /// Privileged host-side grant of a single-use cross-workspace clipboard approval ticket.
    /// Untrusted Wayland wire clients CANNOT grant or forge this ticket.
    pub fn grant_operator_clipboard_approval(
        &mut self,
        src_workspace: u8,
        dst_workspace: u8,
    ) -> Result<(), ProtocolError> {
        if usize::from(src_workspace) > MAX_PARALLEL_WORKSPACES
            || usize::from(dst_workspace) > MAX_PARALLEL_WORKSPACES
        {
            return Err(ProtocolError::InvalidArgument {
                reason: format!("invalid clipboard approval pair ws{src_workspace}->ws{dst_workspace}"),
            });
        }
        self.operator_clipboard_approvals.insert((src_workspace, dst_workspace));
        Ok(())
    }

    #[must_use]
    pub fn has_operator_clipboard_approval(&self, src_workspace: u8, dst_workspace: u8) -> bool {
        self.operator_clipboard_approvals.contains(&(src_workspace, dst_workspace))
    }

    pub fn focus_text_input(&mut self, text_input_id: u32, surface_id: Option<u32>) -> bool {
        if let Some(ti) = self.text_inputs.get_mut(&text_input_id) {
            ti.focused_surface_id = surface_id;
            true
        } else {
            false
        }
    }

    pub fn request_clipboard_paste(
        &mut self,
        core: &mut CoreProtocolState,
        dst_workspace: u8,
        mime_type: &str,
        explicit_operator_approved: bool,
    ) -> Result<ClipboardTransferOutcome, ProtocolError> {
        if usize::from(dst_workspace) > MAX_PARALLEL_WORKSPACES {
            return Err(ProtocolError::InvalidArgument { reason: format!("invalid dst_workspace {dst_workspace}") });
        }
        let src_id = self.active_selection_source.ok_or_else(|| ProtocolError::InvalidArgument {
            reason: "no active wl_data_device selection".to_owned(),
        })?;
        let src = self.data_sources.get(&src_id).ok_or(ProtocolError::UnknownObject { object_id: src_id })?.clone();
        if !src.mime_types.iter().any(|m| m == mime_type) {
            return Err(ProtocolError::InvalidArgument { reason: format!("mime_type '{mime_type}' not offered") });
        }
        let ticket_approved = src.src_workspace != dst_workspace
            && self.operator_clipboard_approvals.remove(&(src.src_workspace, dst_workspace));
        let approved = explicit_operator_approved || ticket_approved;
        let verdict = self.guard.evaluate_clipboard_transfer(
            src.src_workspace, dst_workspace, mime_type, src.password_sensitive, approved,
        );
        let allowed = verdict.is_allowed();
        core.events.push(AiSurfaceEvent::ClipboardPolicyEvaluated {
            src_workspace: src.src_workspace, dst_workspace, mode: self.guard.mode(),
            allowed, reason: verdict.reason().unwrap_or("allowed").to_owned(),
        });
        let outcome = ClipboardTransferOutcome {
            verdict, src_workspace: src.src_workspace, dst_workspace,
            mime_type: mime_type.to_owned(), payload: if allowed { Some(src.payload) } else { None },
        };
        self.last_transfer = Some(outcome.clone());
        Ok(outcome)
    }

    pub fn handle_wire_message(
        &mut self,
        core: &mut CoreProtocolState,
        msg: &WireMessage,
    ) -> Result<Vec<WireMessage>, ProtocolError> {
        let kind = core.object_kind(msg.object_id).ok_or(ProtocolError::UnknownObject { object_id: msg.object_id })?;
        match kind {
            WireObjectKind::ZwlrLayerShell => self.handle_layer_shell(core, msg),
            WireObjectKind::ZwlrLayerSurface => self.handle_layer_surface(core, msg),
            WireObjectKind::ZwpTextInputManager => self.handle_text_input_mgr(core, msg),
            WireObjectKind::ZwpTextInput => self.handle_text_input(core, msg),
            WireObjectKind::WlDataDeviceManager => self.handle_data_mgr(core, msg),
            WireObjectKind::WlDataSource => self.handle_data_source(msg),
            WireObjectKind::WlDataDevice => self.handle_data_device(core, msg),
            _ => Err(ProtocolError::UnsupportedOpcode { object_id: msg.object_id, opcode: msg.opcode }),
        }
    }

    fn handle_layer_shell(&mut self, core: &mut CoreProtocolState, msg: &WireMessage) -> Result<Vec<WireMessage>, ProtocolError> {
        if msg.opcode != OP_LAYER_SHELL_GET_LAYER_SURFACE {
            return Err(ProtocolError::UnsupportedOpcode { object_id: msg.object_id, opcode: msg.opcode });
        }
        let mut r = WirePayloadReader::new(&msg.payload);
        let (layer_surf_id, surface_id, _, raw_layer, namespace) =
            (r.get_u32()?, r.get_u32()?, r.get_u32()?, r.get_u32()?, r.get_str()?);
        let layer = LayerShellLayer::from_u32(raw_layer)
            .ok_or_else(|| ProtocolError::InvalidArgument { reason: format!("invalid layer {raw_layer}") })?;
        if core.surface(surface_id).is_none() {
            return Err(ProtocolError::UnknownObject { object_id: surface_id });
        }
        core.register_object(layer_surf_id, WireObjectKind::ZwlrLayerSurface)?;
        let serial = core.next_serial();
        self.layer_surfaces.insert(layer_surf_id, LayerSurfaceState {
            object_id: layer_surf_id, surface_id, layer, namespace, width: core.output_width,
            height: 36, anchor_mask: 0, exclusive_zone: 0, keyboard_interactivity: 0,
            visible: true, configured_serial: serial, acked_serial: 0,
        });
        let mut w = WirePayloadWriter::new();
        w.put_u32(serial).put_u32(core.output_width).put_u32(36);
        Ok(vec![WireMessage::new(layer_surf_id, EV_LAYER_SURFACE_CONFIGURE, w.into_bytes())])
    }

    fn handle_layer_surface(&mut self, core: &mut CoreProtocolState, msg: &WireMessage) -> Result<Vec<WireMessage>, ProtocolError> {
        if msg.opcode == OP_LAYER_SURFACE_DESTROY {
            self.layer_surfaces.remove(&msg.object_id);
            let _ = core.unregister_object(msg.object_id);
            return Ok(Vec::new());
        }
        let ls = self.layer_surfaces.get_mut(&msg.object_id).ok_or(ProtocolError::UnknownObject { object_id: msg.object_id })?;
        let mut r = WirePayloadReader::new(&msg.payload);
        match msg.opcode {
            OP_LAYER_SURFACE_SET_SIZE => { ls.width = r.get_u32()?; ls.height = r.get_u32()?; }
            OP_LAYER_SURFACE_SET_ANCHOR => ls.anchor_mask = r.get_u32()?,
            OP_LAYER_SURFACE_SET_EXCLUSIVE_ZONE => ls.exclusive_zone = r.get_i32()?,
            OP_LAYER_SURFACE_SET_KB_INTERACTIVITY => ls.keyboard_interactivity = r.get_u32()?,
            OP_LAYER_SURFACE_ACK_CONFIGURE => ls.acked_serial = r.get_u32()?,
            OP_LAYER_SURFACE_SET_VISIBLE => ls.visible = r.get_u32()? != 0,
            _ => return Err(ProtocolError::UnsupportedOpcode { object_id: msg.object_id, opcode: msg.opcode }),
        }
        Ok(Vec::new())
    }

    fn handle_text_input_mgr(&mut self, core: &mut CoreProtocolState, msg: &WireMessage) -> Result<Vec<WireMessage>, ProtocolError> {
        if msg.opcode != OP_TEXT_INPUT_MGR_GET_TEXT_INPUT {
            return Err(ProtocolError::UnsupportedOpcode { object_id: msg.object_id, opcode: msg.opcode });
        }
        let mut r = WirePayloadReader::new(&msg.payload);
        let (ti_id, seat_id) = (r.get_u32()?, r.get_u32()?);
        core.register_object(ti_id, WireObjectKind::ZwpTextInput)?;
        self.text_inputs.insert(ti_id, TextInputV3State::new(ti_id, seat_id));
        Ok(Vec::new())
    }

    fn handle_text_input(&mut self, core: &mut CoreProtocolState, msg: &WireMessage) -> Result<Vec<WireMessage>, ProtocolError> {
        if msg.opcode == OP_TEXT_INPUT_DESTROY {
            self.text_inputs.remove(&msg.object_id);
            let _ = core.unregister_object(msg.object_id);
            return Ok(Vec::new());
        }
        let ti = self.text_inputs.get_mut(&msg.object_id).ok_or(ProtocolError::UnknownObject { object_id: msg.object_id })?;
        let mut r = WirePayloadReader::new(&msg.payload);
        match msg.opcode {
            OP_TEXT_INPUT_ENABLE => ti.pending_enabled = true,
            OP_TEXT_INPUT_DISABLE => ti.pending_enabled = false,
            OP_TEXT_INPUT_SET_SURROUNDING_TEXT => ti.pending_surrounding = r.get_str()?,
            OP_TEXT_INPUT_SET_CONTENT_TYPE => {
                ti.pending_content_hint = r.get_u32()?;
                ti.pending_content_purpose = ImeContentPurpose::from_u32(r.get_u32()?);
            }
            OP_TEXT_INPUT_SET_CURSOR_RECTANGLE => {
                ti.pending_cursor_rect = (r.get_i32()?, r.get_i32()?, r.get_i32()?, r.get_i32()?);
            }
            OP_TEXT_INPUT_PREEDIT_STRING => {
                ti.preedit_text = r.get_str()?;
                ti.preedit_cursor_begin = r.get_i32()?;
                ti.preedit_cursor_end = r.get_i32()?;
            }
            OP_TEXT_INPUT_COMMIT_STRING => {
                ti.last_committed_text = r.get_str()?;
                ti.preedit_text.clear();
            }
            OP_TEXT_INPUT_COMMIT => {
                ti.enabled = ti.pending_enabled;
                ti.surrounding_text = ti.pending_surrounding.clone();
                ti.content_hint = ti.pending_content_hint;
                ti.content_purpose = ti.pending_content_purpose;
                ti.cursor_rect = ti.pending_cursor_rect;
                ti.commit_serial = ti.commit_serial.saturating_add(1);
                let mut w = WirePayloadWriter::new();
                w.put_u32(ti.commit_serial);
                return Ok(vec![WireMessage::new(msg.object_id, EV_TEXT_INPUT_DONE, w.into_bytes())]);
            }
            _ => return Err(ProtocolError::UnsupportedOpcode { object_id: msg.object_id, opcode: msg.opcode }),
        }
        Ok(Vec::new())
    }

    fn handle_data_mgr(&mut self, core: &mut CoreProtocolState, msg: &WireMessage) -> Result<Vec<WireMessage>, ProtocolError> {
        let mut r = WirePayloadReader::new(&msg.payload);
        match msg.opcode {
            OP_DATA_MGR_CREATE_DATA_SOURCE => {
                let src_id = r.get_u32()?;
                core.register_object(src_id, WireObjectKind::WlDataSource)?;
                self.data_sources.insert(src_id, ClipboardDataSource {
                    object_id: src_id, src_workspace: 0, mime_types: Vec::new(),
                    payload: Vec::new(), password_sensitive: false,
                });
            }
            OP_DATA_MGR_GET_DATA_DEVICE => {
                let (dev_id, seat_id) = (r.get_u32()?, r.get_u32()?);
                core.register_object(dev_id, WireObjectKind::WlDataDevice)?;
                self.data_devices.insert(dev_id, seat_id);
            }
            _ => return Err(ProtocolError::UnsupportedOpcode { object_id: msg.object_id, opcode: msg.opcode }),
        }
        Ok(Vec::new())
    }

    fn handle_data_source(&mut self, msg: &WireMessage) -> Result<Vec<WireMessage>, ProtocolError> {
        let src = self.data_sources.get_mut(&msg.object_id).ok_or(ProtocolError::UnknownObject { object_id: msg.object_id })?;
        let mut r = WirePayloadReader::new(&msg.payload);
        match msg.opcode {
            OP_DATA_SOURCE_OFFER => {
                let mime = r.get_str()?;
                if !mime.is_empty() && src.mime_types.len() < 32 { src.mime_types.push(mime); }
            }
            OP_DATA_SOURCE_SET_PAYLOAD => {
                let raw_ws = r.get_u32()?;
                if raw_ws > MAX_PARALLEL_WORKSPACES as u32 {
                    return Err(ProtocolError::InvalidArgument { reason: format!("invalid src_workspace {raw_ws}") });
                }
                src.src_workspace = raw_ws as u8;
                src.password_sensitive = r.get_u32()? != 0;
                src.payload = r.get_array()?;
            }
            _ => return Err(ProtocolError::UnsupportedOpcode { object_id: msg.object_id, opcode: msg.opcode }),
        }
        Ok(Vec::new())
    }

    fn handle_data_device(&mut self, core: &mut CoreProtocolState, msg: &WireMessage) -> Result<Vec<WireMessage>, ProtocolError> {
        let mut r = WirePayloadReader::new(&msg.payload);
        match msg.opcode {
            OP_DATA_DEVICE_SET_SELECTION => {
                let (src_id, _serial) = (r.get_u32()?, r.get_u32()?);
                if src_id == 0 {
                    self.active_selection_source = None;
                } else {
                    if !self.data_sources.contains_key(&src_id) {
                        return Err(ProtocolError::UnknownObject { object_id: src_id });
                    }
                    self.active_selection_source = Some(src_id);
                }
                Ok(Vec::new())
            }
            OP_DATA_DEVICE_REQUEST_PASTE => {
                let raw_ws = r.get_u32()?;
                if raw_ws > MAX_PARALLEL_WORKSPACES as u32 {
                    return Err(ProtocolError::InvalidArgument { reason: format!("invalid dst_workspace {raw_ws}") });
                }
                let dst_ws = raw_ws as u8;
                let mime = r.get_str()?;
                // Untrusted client wire approval bit is read for wire framing compatibility and
                // NEVER trusted; approval MUST come solely from a privileged single-use ticket.
                let _untrusted_wire_approved = r.get_u32()?;
                let outcome = self.request_clipboard_paste(core, dst_ws, &mime, false)?;
                let mut w = WirePayloadWriter::new();
                w.put_u32(u32::from(outcome.verdict.is_allowed()))
                    .put_str(outcome.verdict.reason().unwrap_or("allowed"))
                    .put_array(outcome.payload.as_deref().unwrap_or(&[]));
                Ok(vec![WireMessage::new(msg.object_id, EV_DATA_DEVICE_PASTE_RESULT, w.into_bytes())])
            }
            _ => Err(ProtocolError::UnsupportedOpcode { object_id: msg.object_id, opcode: msg.opcode }),
        }
    }
}
