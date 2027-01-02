// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Core Wayland & DAEHAN protocol state machines (`0` unsafe, `0` `std::net`, `0` external crates):
//! `wl_display`/`wl_registry` (all 8 globals), `wl_compositor`/`wl_shm`/`wl_seat`/`wl_output`,
//! `xdg_shell`, `linux-dmabuf-v1`, and `daehan_ai_surface_v1`.

use core::fmt;
use std::collections::{BTreeMap, BTreeSet};

use daehan_contract::comp_wire::{
    AiSurfaceEvent, CompProtocolId, PasswordRoiBlackout, COMP_DEFAULT_PIP_FPS,
    COMP_DEFAULT_REFRESH_HZ, COMP_FOURCC_ARGB8888, COMP_FOURCC_NV12, COMP_FOURCC_XRGB8888,
    COMP_MAX_BLACKOUT_ROIS, COMP_MAX_PIP_FPS, COMP_MAX_SURFACE_DIM,
};
use daehan_contract::os_bus::MAX_PARALLEL_WORKSPACES;

use crate::wire_socket::{WireError, WireMessage, WirePayloadReader, WirePayloadWriter};

pub const WL_DISPLAY_OBJECT_ID: u32 = 1;
pub const OP_DISPLAY_SYNC: u16 = 0;
pub const OP_DISPLAY_GET_REGISTRY: u16 = 1;
pub const OP_REGISTRY_BIND: u16 = 0;
pub const EV_REGISTRY_GLOBAL: u16 = 0;
pub const EV_CALLBACK_DONE: u16 = 0;

pub const OP_COMPOSITOR_CREATE_SURFACE: u16 = 0;
pub const OP_SURFACE_DESTROY: u16 = 0;
pub const OP_SURFACE_ATTACH: u16 = 1;
pub const OP_SURFACE_DAMAGE: u16 = 2;
pub const OP_SURFACE_COMMIT: u16 = 6;
pub const OP_SURFACE_SET_OPAQUE: u16 = 7;

pub const OP_SHM_CREATE_POOL: u16 = 0;
pub const OP_SHM_POOL_CREATE_BUFFER: u16 = 0;
pub const OP_SEAT_GET_POINTER: u16 = 0;
pub const OP_SEAT_GET_KEYBOARD: u16 = 1;

pub const OP_XDG_WM_BASE_GET_XDG_SURFACE: u16 = 2;
pub const OP_XDG_WM_BASE_PONG: u16 = 3;
pub const OP_XDG_SURFACE_GET_TOPLEVEL: u16 = 1;
pub const OP_XDG_SURFACE_ACK_CONFIGURE: u16 = 4;
pub const EV_XDG_SURFACE_CONFIGURE: u16 = 0;
pub const OP_XDG_TOPLEVEL_SET_TITLE: u16 = 2;
pub const OP_XDG_TOPLEVEL_SET_APP_ID: u16 = 3;
pub const OP_XDG_TOPLEVEL_SET_FULLSCREEN: u16 = 11;
pub const OP_XDG_TOPLEVEL_UNSET_FULLSCREEN: u16 = 12;

pub const OP_DMABUF_CREATE_PARAMS: u16 = 1;
pub const OP_DMABUF_PARAMS_ADD: u16 = 1;
pub const OP_DMABUF_PARAMS_CREATE_IMMED: u16 = 3;

pub const OP_AI_SURF_BIND_WORKSPACE: u16 = 0;
pub const OP_AI_SURF_REGISTER_PASSWORD_ROI: u16 = 1;
pub const OP_AI_SURF_CLEAR_PASSWORD_ROIS: u16 = 2;
pub const OP_AI_SURF_REQUEST_PIP_EXPORT: u16 = 3;
pub const OP_AI_SURF_NOTIFY_GAME_MODE: u16 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WireObjectKind {
    WlDisplay,
    WlRegistry,
    WlCompositor,
    WlShm,
    WlShmPool,
    WlSeat,
    WlOutput,
    WlSurface,
    WlBuffer,
    XdgWmBase,
    XdgSurface,
    XdgToplevel,
    LinuxDmabuf,
    LinuxDmabufParams,
    DaehanAiSurface,
    ZwlrLayerShell,
    ZwlrLayerSurface,
    ZwpTextInputManager,
    ZwpTextInput,
    WlDataDeviceManager,
    WlDataDevice,
    WlDataSource,
    XwaylandBridge,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProtocolError {
    Wire(WireError),
    UnknownObject { object_id: u32 },
    DuplicateObjectId { object_id: u32 },
    InvalidObjectId { object_id: u32 },
    UnknownGlobal { name: u32, interface: String },
    UnsupportedVersion { interface: String, requested: u32, max: u32 },
    UnsupportedOpcode { object_id: u32, opcode: u16 },
    InvalidArgument { reason: String },
}

impl From<WireError> for ProtocolError {
    fn from(e: WireError) -> Self { Self::Wire(e) }
}

impl fmt::Display for ProtocolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Wire(e) => write!(f, "wire error: {e}"),
            Self::UnknownObject { object_id } => write!(f, "unknown object id {object_id}"),
            Self::DuplicateObjectId { object_id } => write!(f, "duplicate object id {object_id}"),
            Self::InvalidObjectId { object_id } => write!(f, "invalid object id {object_id}"),
            Self::UnknownGlobal { name, interface } => write!(f, "unknown global #{name} ({interface})"),
            Self::UnsupportedVersion { interface, requested, max } => {
                write!(f, "unsupported version {requested} for {interface} (max {max})")
            }
            Self::UnsupportedOpcode { object_id, opcode } => {
                write!(f, "unsupported opcode {opcode} on object {object_id}")
            }
            Self::InvalidArgument { reason } => write!(f, "invalid protocol argument: {reason}"),
        }
    }
}

impl std::error::Error for ProtocolError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommittedBuffer {
    pub buffer_id: u32,
    pub width: u32,
    pub height: u32,
    pub stride_bytes: u32,
    pub fourcc: u32,
    pub dmabuf_fd: i32,
    pub dmabuf_modifier: u64,
    pub is_dmabuf: bool,
}

#[derive(Debug, Clone, Default)]
struct DmabufParamsDraft {
    fd: Option<i32>,
    offset: u32,
    stride: u32,
    modifier: u64,
    plane_count: u32,
}

#[derive(Debug, Clone)]
pub struct SurfaceRecord {
    pub surface_id: u32,
    pub workspace_id: u8,
    pub app_id: String,
    pub title: String,
    pub pending_buffer_id: Option<u32>,
    pub committed_buffer: Option<CommittedBuffer>,
    pub pending_opaque: bool,
    pub opaque: bool,
    pub fullscreen: bool,
    pub damage_rects: Vec<(i32, i32, i32, i32)>,
    pub commit_count: u64,
    pub configured_serial: u32,
    pub acked_serial: u32,
    pub password_rois: Vec<PasswordRoiBlackout>,
    pub xwayland: bool,
}

impl SurfaceRecord {
    fn new(surface_id: u32) -> Self {
        Self {
            surface_id,
            workspace_id: 0,
            app_id: String::new(),
            title: String::new(),
            pending_buffer_id: None,
            committed_buffer: None,
            pending_opaque: true,
            opaque: true,
            fullscreen: false,
            damage_rects: Vec::new(),
            commit_count: 0,
            configured_serial: 0,
            acked_serial: 0,
            password_rois: Vec::new(),
            xwayland: false,
        }
    }
}

#[derive(Debug)]
pub struct CoreProtocolState {
    pub output_width: u32,
    pub output_height: u32,
    pub output_refresh_hz: u16,
    pub pip_fps: u16,
    pub game_mode_active: bool,
    pub seat_pointer_ids: Vec<u32>,
    pub seat_keyboard_ids: Vec<u32>,
    objects: BTreeMap<u32, WireObjectKind>,
    bound_protocols: BTreeSet<CompProtocolId>,
    shm_pools: BTreeMap<u32, (i32, u32)>,
    buffers: BTreeMap<u32, CommittedBuffer>,
    dmabuf_params: BTreeMap<u32, DmabufParamsDraft>,
    surfaces: BTreeMap<u32, SurfaceRecord>,
    xdg_surface_to_wl: BTreeMap<u32, u32>,
    toplevel_to_wl: BTreeMap<u32, u32>,
    next_serial: u32,
    pub events: Vec<AiSurfaceEvent>,
}

impl Default for CoreProtocolState {
    fn default() -> Self { Self::new(1920, 1080, COMP_DEFAULT_REFRESH_HZ) }
}

impl CoreProtocolState {
    #[must_use]
    pub fn new(output_width: u32, output_height: u32, output_refresh_hz: u16) -> Self {
        let mut objects = BTreeMap::new();
        objects.insert(WL_DISPLAY_OBJECT_ID, WireObjectKind::WlDisplay);
        Self {
            output_width: output_width.clamp(1, COMP_MAX_SURFACE_DIM),
            output_height: output_height.clamp(1, COMP_MAX_SURFACE_DIM),
            output_refresh_hz: output_refresh_hz.max(30),
            pip_fps: COMP_DEFAULT_PIP_FPS,
            game_mode_active: false,
            seat_pointer_ids: Vec::new(),
            seat_keyboard_ids: Vec::new(),
            objects,
            bound_protocols: BTreeSet::new(),
            shm_pools: BTreeMap::new(),
            buffers: BTreeMap::new(),
            dmabuf_params: BTreeMap::new(),
            surfaces: BTreeMap::new(),
            xdg_surface_to_wl: BTreeMap::new(),
            toplevel_to_wl: BTreeMap::new(),
            next_serial: 1,
            events: Vec::new(),
        }
    }

    pub fn register_object(&mut self, object_id: u32, kind: WireObjectKind) -> Result<(), ProtocolError> {
        if object_id == 0 {
            return Err(ProtocolError::InvalidObjectId { object_id });
        }
        if self.objects.contains_key(&object_id) {
            return Err(ProtocolError::DuplicateObjectId { object_id });
        }
        self.objects.insert(object_id, kind);
        Ok(())
    }

    pub fn unregister_object(&mut self, object_id: u32) -> Option<WireObjectKind> {
        if object_id == WL_DISPLAY_OBJECT_ID {
            return None;
        }
        self.objects.remove(&object_id)
    }

    #[must_use]
    pub fn object_kind(&self, object_id: u32) -> Option<WireObjectKind> { self.objects.get(&object_id).copied() }
    #[must_use]
    pub fn bound_protocols(&self) -> Vec<CompProtocolId> { self.bound_protocols.iter().copied().collect() }
    #[must_use]
    pub fn all_eight_protocols_bound(&self) -> bool {
        CompProtocolId::ALL.iter().all(|p| self.bound_protocols.contains(p))
    }
    #[must_use]
    pub fn surface(&self, surface_id: u32) -> Option<&SurfaceRecord> { self.surfaces.get(&surface_id) }
    pub fn surface_mut(&mut self, surface_id: u32) -> Option<&mut SurfaceRecord> { self.surfaces.get_mut(&surface_id) }
    #[must_use]
    pub fn surfaces(&self) -> &BTreeMap<u32, SurfaceRecord> { &self.surfaces }

    #[must_use]
    pub fn next_serial(&mut self) -> u32 {
        let s = self.next_serial;
        self.next_serial = self.next_serial.saturating_add(1);
        s
    }

    pub fn handle_wire_message(&mut self, msg: &WireMessage) -> Result<Vec<WireMessage>, ProtocolError> {
        let kind = self.object_kind(msg.object_id).ok_or(ProtocolError::UnknownObject { object_id: msg.object_id })?;
        match kind {
            WireObjectKind::WlDisplay => self.handle_display(msg),
            WireObjectKind::WlRegistry => self.handle_registry(msg),
            WireObjectKind::WlCompositor => self.handle_compositor(msg),
            WireObjectKind::WlSurface => self.handle_surface(msg),
            WireObjectKind::WlShm => self.handle_shm(msg),
            WireObjectKind::WlShmPool => self.handle_shm_pool(msg),
            WireObjectKind::WlSeat => self.handle_seat(msg),
            WireObjectKind::XdgWmBase => self.handle_xdg_wm_base(msg),
            WireObjectKind::XdgSurface => self.handle_xdg_surface(msg),
            WireObjectKind::XdgToplevel => self.handle_xdg_toplevel(msg),
            WireObjectKind::LinuxDmabuf => self.handle_dmabuf(msg),
            WireObjectKind::LinuxDmabufParams => self.handle_dmabuf_params(msg),
            WireObjectKind::DaehanAiSurface => self.handle_ai_surface(msg),
            _ => Err(ProtocolError::UnsupportedOpcode { object_id: msg.object_id, opcode: msg.opcode }),
        }
    }

    fn handle_display(&mut self, msg: &WireMessage) -> Result<Vec<WireMessage>, ProtocolError> {
        let mut r = WirePayloadReader::new(&msg.payload);
        match msg.opcode {
            OP_DISPLAY_SYNC => {
                let cb_id = r.get_u32()?;
                if cb_id == 0 { return Err(ProtocolError::InvalidObjectId { object_id: cb_id }); }
                let mut w = WirePayloadWriter::new();
                w.put_u32(self.next_serial());
                Ok(vec![WireMessage::new(cb_id, EV_CALLBACK_DONE, w.into_bytes())])
            }
            OP_DISPLAY_GET_REGISTRY => {
                let reg_id = r.get_u32()?;
                self.register_object(reg_id, WireObjectKind::WlRegistry)?;
                let globals: &[(u32, &str, u32)] = &[
                    (1, "wl_compositor", 6), (2, "wl_shm", 1), (3, "wl_seat", 8), (4, "wl_output", 4),
                    (5, CompProtocolId::XdgShell.wire_interface(), 6),
                    (6, CompProtocolId::LinuxDmabufV1.wire_interface(), 4),
                    (7, CompProtocolId::ZwlrLayerShellV1.wire_interface(), 4),
                    (8, CompProtocolId::ZwpTextInputV3.wire_interface(), 1),
                    (9, CompProtocolId::WlDataDevice.wire_interface(), 3),
                    (10, CompProtocolId::XwaylandBridge.wire_interface(), 1),
                    (11, CompProtocolId::DaehanAiSurfaceV1.wire_interface(), 1),
                ];
                Ok(globals.iter().map(|&(name, iface, ver)| {
                    let mut w = WirePayloadWriter::new();
                    w.put_u32(name).put_str(iface).put_u32(ver);
                    WireMessage::new(reg_id, EV_REGISTRY_GLOBAL, w.into_bytes())
                }).collect())
            }
            _ => Err(ProtocolError::UnsupportedOpcode { object_id: msg.object_id, opcode: msg.opcode }),
        }
    }

    fn handle_registry(&mut self, msg: &WireMessage) -> Result<Vec<WireMessage>, ProtocolError> {
        if msg.opcode != OP_REGISTRY_BIND {
            return Err(ProtocolError::UnsupportedOpcode { object_id: msg.object_id, opcode: msg.opcode });
        }
        let mut r = WirePayloadReader::new(&msg.payload);
        let (name, iface, version, new_id) = (r.get_u32()?, r.get_str()?, r.get_u32()?, r.get_u32()?);
        let (kind, proto, max_ver) = match (name, iface.as_str()) {
            (1, "wl_compositor") => (WireObjectKind::WlCompositor, CompProtocolId::WlCore, 6),
            (2, "wl_shm") => (WireObjectKind::WlShm, CompProtocolId::WlCore, 1),
            (3, "wl_seat") => (WireObjectKind::WlSeat, CompProtocolId::WlCore, 8),
            (4, "wl_output") => (WireObjectKind::WlOutput, CompProtocolId::WlCore, 4),
            (5, "xdg_wm_base") => (WireObjectKind::XdgWmBase, CompProtocolId::XdgShell, 6),
            (6, "zwp_linux_dmabuf_v1") => (WireObjectKind::LinuxDmabuf, CompProtocolId::LinuxDmabufV1, 4),
            (7, "zwlr_layer_shell_v1") => (WireObjectKind::ZwlrLayerShell, CompProtocolId::ZwlrLayerShellV1, 4),
            (8, "zwp_text_input_manager_v3") => (WireObjectKind::ZwpTextInputManager, CompProtocolId::ZwpTextInputV3, 1),
            (9, "wl_data_device_manager") => (WireObjectKind::WlDataDeviceManager, CompProtocolId::WlDataDevice, 3),
            (10, "daehan_xwayland_bridge_v1") => (WireObjectKind::XwaylandBridge, CompProtocolId::XwaylandBridge, 1),
            (11, "daehan_ai_surface_v1") => (WireObjectKind::DaehanAiSurface, CompProtocolId::DaehanAiSurfaceV1, 1),
            _ => return Err(ProtocolError::UnknownGlobal { name, interface: iface }),
        };
        if version == 0 || version > max_ver {
            return Err(ProtocolError::UnsupportedVersion { interface: iface, requested: version, max: max_ver });
        }
        self.register_object(new_id, kind)?;
        self.bound_protocols.insert(proto);
        self.events.push(AiSurfaceEvent::ProtocolBound { protocol: proto, object_id: new_id, version });
        if kind == WireObjectKind::WlOutput {
            let mut w = WirePayloadWriter::new();
            w.put_u32(self.output_width).put_u32(self.output_height).put_u32(u32::from(self.output_refresh_hz) * 1000);
            return Ok(vec![WireMessage::new(new_id, 1, w.into_bytes())]);
        }
        Ok(Vec::new())
    }

    fn handle_compositor(&mut self, msg: &WireMessage) -> Result<Vec<WireMessage>, ProtocolError> {
        if msg.opcode != OP_COMPOSITOR_CREATE_SURFACE {
            return Err(ProtocolError::UnsupportedOpcode { object_id: msg.object_id, opcode: msg.opcode });
        }
        let surf_id = WirePayloadReader::new(&msg.payload).get_u32()?;
        self.register_object(surf_id, WireObjectKind::WlSurface)?;
        self.surfaces.insert(surf_id, SurfaceRecord::new(surf_id));
        Ok(Vec::new())
    }

    fn handle_surface(&mut self, msg: &WireMessage) -> Result<Vec<WireMessage>, ProtocolError> {
        let mut r = WirePayloadReader::new(&msg.payload);
        match msg.opcode {
            OP_SURFACE_DESTROY => { self.surfaces.remove(&msg.object_id); self.objects.remove(&msg.object_id); }
            OP_SURFACE_ATTACH => {
                let (buf_id, _, _) = (r.get_u32()?, r.get_i32()?, r.get_i32()?);
                if buf_id != 0 && !self.buffers.contains_key(&buf_id) {
                    return Err(ProtocolError::UnknownObject { object_id: buf_id });
                }
                if let Some(s) = self.surfaces.get_mut(&msg.object_id) {
                    s.pending_buffer_id = if buf_id == 0 { None } else { Some(buf_id) };
                }
            }
            OP_SURFACE_DAMAGE => {
                let rect = (r.get_i32()?, r.get_i32()?, r.get_i32()?, r.get_i32()?);
                if let Some(s) = self.surfaces.get_mut(&msg.object_id) {
                    if s.damage_rects.len() < 64 { s.damage_rects.push(rect); }
                }
            }
            OP_SURFACE_SET_OPAQUE => {
                let opaque = r.get_u32()? != 0;
                if let Some(s) = self.surfaces.get_mut(&msg.object_id) { s.pending_opaque = opaque; }
            }
            OP_SURFACE_COMMIT => {
                let resolved = self.surfaces.get(&msg.object_id).and_then(|s| s.pending_buffer_id).and_then(|id| self.buffers.get(&id).copied());
                if let Some(s) = self.surfaces.get_mut(&msg.object_id) {
                    if let Some(buf) = resolved { s.committed_buffer = Some(buf); }
                    s.opaque = s.pending_opaque;
                    s.commit_count = s.commit_count.saturating_add(1);
                    s.damage_rects.clear();
                }
            }
            _ => return Err(ProtocolError::UnsupportedOpcode { object_id: msg.object_id, opcode: msg.opcode }),
        }
        Ok(Vec::new())
    }

    fn handle_shm(&mut self, msg: &WireMessage) -> Result<Vec<WireMessage>, ProtocolError> {
        if msg.opcode != OP_SHM_CREATE_POOL {
            return Err(ProtocolError::UnsupportedOpcode { object_id: msg.object_id, opcode: msg.opcode });
        }
        let mut r = WirePayloadReader::new(&msg.payload);
        let (pool_id, size) = (r.get_u32()?, r.get_u32()?);
        let fd = msg.fds.first().copied().unwrap_or(-1);
        if size == 0 || fd < 0 {
            return Err(ProtocolError::InvalidArgument { reason: "wl_shm::create_pool requires size > 0 and fd >= 0".to_owned() });
        }
        self.register_object(pool_id, WireObjectKind::WlShmPool)?;
        self.shm_pools.insert(pool_id, (fd, size));
        Ok(Vec::new())
    }

    fn handle_shm_pool(&mut self, msg: &WireMessage) -> Result<Vec<WireMessage>, ProtocolError> {
        if msg.opcode != OP_SHM_POOL_CREATE_BUFFER {
            return Err(ProtocolError::UnsupportedOpcode { object_id: msg.object_id, opcode: msg.opcode });
        }
        let &(pool_fd, pool_size) = self.shm_pools.get(&msg.object_id).ok_or(ProtocolError::UnknownObject { object_id: msg.object_id })?;
        let mut r = WirePayloadReader::new(&msg.payload);
        let (buf_id, offset, width, height, stride, format) =
            (r.get_u32()?, r.get_u32()?, r.get_u32()?, r.get_u32()?, r.get_u32()?, r.get_u32()?);
        validate_buffer_geometry(width, height, stride, format)?;
        let required = u64::from(offset)
            .checked_add(u64::from(stride).checked_mul(u64::from(height)).ok_or_else(|| ProtocolError::InvalidArgument { reason: "shm stride*height overflow".to_owned() })?)
            .ok_or_else(|| ProtocolError::InvalidArgument { reason: "shm offset overflow".to_owned() })?;
        if required > u64::from(pool_size) {
            return Err(ProtocolError::InvalidArgument { reason: format!("wl_shm buffer exceeds pool ({required} > {pool_size})") });
        }
        self.register_object(buf_id, WireObjectKind::WlBuffer)?;
        self.buffers.insert(buf_id, CommittedBuffer {
            buffer_id: buf_id, width, height, stride_bytes: stride, fourcc: format,
            dmabuf_fd: pool_fd, dmabuf_modifier: 0, is_dmabuf: false,
        });
        Ok(Vec::new())
    }

    fn handle_seat(&mut self, msg: &WireMessage) -> Result<Vec<WireMessage>, ProtocolError> {
        let id = WirePayloadReader::new(&msg.payload).get_u32()?;
        if id == 0 { return Err(ProtocolError::InvalidObjectId { object_id: id }); }
        match msg.opcode {
            OP_SEAT_GET_POINTER => self.seat_pointer_ids.push(id),
            OP_SEAT_GET_KEYBOARD => self.seat_keyboard_ids.push(id),
            _ => return Err(ProtocolError::UnsupportedOpcode { object_id: msg.object_id, opcode: msg.opcode }),
        }
        Ok(Vec::new())
    }

    fn handle_xdg_wm_base(&mut self, msg: &WireMessage) -> Result<Vec<WireMessage>, ProtocolError> {
        let mut r = WirePayloadReader::new(&msg.payload);
        match msg.opcode {
            OP_XDG_WM_BASE_GET_XDG_SURFACE => {
                let (xdg_id, surf_id) = (r.get_u32()?, r.get_u32()?);
                if !self.surfaces.contains_key(&surf_id) {
                    return Err(ProtocolError::UnknownObject { object_id: surf_id });
                }
                self.register_object(xdg_id, WireObjectKind::XdgSurface)?;
                self.xdg_surface_to_wl.insert(xdg_id, surf_id);
            }
            OP_XDG_WM_BASE_PONG => { let _ = r.get_u32()?; }
            _ => return Err(ProtocolError::UnsupportedOpcode { object_id: msg.object_id, opcode: msg.opcode }),
        }
        Ok(Vec::new())
    }

    fn handle_xdg_surface(&mut self, msg: &WireMessage) -> Result<Vec<WireMessage>, ProtocolError> {
        let surf_id = *self.xdg_surface_to_wl.get(&msg.object_id).ok_or(ProtocolError::UnknownObject { object_id: msg.object_id })?;
        let mut r = WirePayloadReader::new(&msg.payload);
        match msg.opcode {
            OP_XDG_SURFACE_GET_TOPLEVEL => {
                let top_id = r.get_u32()?;
                self.register_object(top_id, WireObjectKind::XdgToplevel)?;
                self.toplevel_to_wl.insert(top_id, surf_id);
                let serial = self.next_serial();
                if let Some(s) = self.surfaces.get_mut(&surf_id) { s.configured_serial = serial; }
                let mut w = WirePayloadWriter::new();
                w.put_u32(serial);
                Ok(vec![WireMessage::new(msg.object_id, EV_XDG_SURFACE_CONFIGURE, w.into_bytes())])
            }
            OP_XDG_SURFACE_ACK_CONFIGURE => {
                let serial = r.get_u32()?;
                if let Some(s) = self.surfaces.get_mut(&surf_id) { s.acked_serial = serial; }
                Ok(Vec::new())
            }
            _ => Err(ProtocolError::UnsupportedOpcode { object_id: msg.object_id, opcode: msg.opcode }),
        }
    }

    fn handle_xdg_toplevel(&mut self, msg: &WireMessage) -> Result<Vec<WireMessage>, ProtocolError> {
        let surf_id = *self.toplevel_to_wl.get(&msg.object_id).ok_or(ProtocolError::UnknownObject { object_id: msg.object_id })?;
        let mut r = WirePayloadReader::new(&msg.payload);
        let s = self.surfaces.get_mut(&surf_id).ok_or(ProtocolError::UnknownObject { object_id: surf_id })?;
        match msg.opcode {
            OP_XDG_TOPLEVEL_SET_TITLE => s.title = r.get_str()?,
            OP_XDG_TOPLEVEL_SET_APP_ID => s.app_id = r.get_str()?,
            OP_XDG_TOPLEVEL_SET_FULLSCREEN => s.fullscreen = true,
            OP_XDG_TOPLEVEL_UNSET_FULLSCREEN => s.fullscreen = false,
            _ => return Err(ProtocolError::UnsupportedOpcode { object_id: msg.object_id, opcode: msg.opcode }),
        }
        Ok(Vec::new())
    }

    fn handle_dmabuf(&mut self, msg: &WireMessage) -> Result<Vec<WireMessage>, ProtocolError> {
        if msg.opcode != OP_DMABUF_CREATE_PARAMS {
            return Err(ProtocolError::UnsupportedOpcode { object_id: msg.object_id, opcode: msg.opcode });
        }
        let params_id = WirePayloadReader::new(&msg.payload).get_u32()?;
        self.register_object(params_id, WireObjectKind::LinuxDmabufParams)?;
        self.dmabuf_params.insert(params_id, DmabufParamsDraft::default());
        Ok(Vec::new())
    }

    fn handle_dmabuf_params(&mut self, msg: &WireMessage) -> Result<Vec<WireMessage>, ProtocolError> {
        let mut r = WirePayloadReader::new(&msg.payload);
        match msg.opcode {
            OP_DMABUF_PARAMS_ADD => {
                let fd = msg.fds.first().copied().unwrap_or(-1);
                if fd < 0 {
                    return Err(ProtocolError::InvalidArgument { reason: "linux-dmabuf-v1::add requires fd >= 0".to_owned() });
                }
                let (plane_idx, offset, stride, mod_hi, mod_lo) =
                    (r.get_u32()?, r.get_u32()?, r.get_u32()?, r.get_u32()?, r.get_u32()?);
                if plane_idx > 3 || stride == 0 {
                    return Err(ProtocolError::InvalidArgument { reason: "invalid dmabuf plane_idx or stride".to_owned() });
                }
                let draft = self.dmabuf_params.get_mut(&msg.object_id).ok_or(ProtocolError::UnknownObject { object_id: msg.object_id })?;
                if plane_idx == 0 {
                    draft.fd = Some(fd);
                    draft.offset = offset;
                    draft.stride = stride;
                    draft.modifier = (u64::from(mod_hi) << 32) | u64::from(mod_lo);
                }
                draft.plane_count = draft.plane_count.saturating_add(1);
            }
            OP_DMABUF_PARAMS_CREATE_IMMED => {
                let (buf_id, width, height, format, _) =
                    (r.get_u32()?, r.get_u32()?, r.get_u32()?, r.get_u32()?, r.get_u32()?);
                let draft = self.dmabuf_params.remove(&msg.object_id).ok_or(ProtocolError::UnknownObject { object_id: msg.object_id })?;
                let fd = draft.fd.ok_or_else(|| ProtocolError::InvalidArgument { reason: "dmabuf missing plane 0 fd".to_owned() })?;
                validate_buffer_geometry(width, height, draft.stride, format)?;
                self.register_object(buf_id, WireObjectKind::WlBuffer)?;
                self.buffers.insert(buf_id, CommittedBuffer {
                    buffer_id: buf_id, width, height, stride_bytes: draft.stride, fourcc: format,
                    dmabuf_fd: fd, dmabuf_modifier: draft.modifier, is_dmabuf: true,
                });
            }
            _ => return Err(ProtocolError::UnsupportedOpcode { object_id: msg.object_id, opcode: msg.opcode }),
        }
        Ok(Vec::new())
    }

    fn handle_ai_surface(&mut self, msg: &WireMessage) -> Result<Vec<WireMessage>, ProtocolError> {
        let mut r = WirePayloadReader::new(&msg.payload);
        match msg.opcode {
            OP_AI_SURF_BIND_WORKSPACE => {
                let (surf_id, ws_id) = (r.get_u32()?, r.get_u32()?);
                if ws_id as usize > MAX_PARALLEL_WORKSPACES {
                    return Err(ProtocolError::InvalidArgument { reason: format!("workspace_id {ws_id} > {MAX_PARALLEL_WORKSPACES}") });
                }
                let s = self.surfaces.get_mut(&surf_id).ok_or(ProtocolError::UnknownObject { object_id: surf_id })?;
                s.workspace_id = ws_id as u8;
            }
            OP_AI_SURF_REGISTER_PASSWORD_ROI => {
                let (surf_id, x, y, w, h) = (r.get_u32()?, r.get_u32()?, r.get_u32()?, r.get_u32()?, r.get_u32()?);
                let s = self.surfaces.get_mut(&surf_id).ok_or(ProtocolError::UnknownObject { object_id: surf_id })?;
                if s.password_rois.len() >= COMP_MAX_BLACKOUT_ROIS || w == 0 || h == 0 {
                    return Err(ProtocolError::InvalidArgument { reason: "invalid password ROI count or dimensions".to_owned() });
                }
                s.password_rois.push(PasswordRoiBlackout::new(surf_id, x, y, w, h));
            }
            OP_AI_SURF_CLEAR_PASSWORD_ROIS => {
                let surf_id = r.get_u32()?;
                let s = self.surfaces.get_mut(&surf_id).ok_or(ProtocolError::UnknownObject { object_id: surf_id })?;
                s.password_rois.clear();
            }
            OP_AI_SURF_REQUEST_PIP_EXPORT => {
                let (_, fps) = (r.get_u32()?, r.get_u32()?);
                if fps == 0 || fps > u32::from(COMP_MAX_PIP_FPS) {
                    return Err(ProtocolError::InvalidArgument { reason: format!("invalid pip_fps {fps}") });
                }
                self.pip_fps = fps as u16;
            }
            OP_AI_SURF_NOTIFY_GAME_MODE => self.game_mode_active = r.get_u32()? != 0,
            _ => return Err(ProtocolError::UnsupportedOpcode { object_id: msg.object_id, opcode: msg.opcode }),
        }
        Ok(Vec::new())
    }
}

pub fn validate_buffer_geometry(width: u32, height: u32, stride: u32, fourcc: u32) -> Result<(), ProtocolError> {
    if width == 0 || height == 0 || width > COMP_MAX_SURFACE_DIM || height > COMP_MAX_SURFACE_DIM {
        return Err(ProtocolError::InvalidArgument { reason: format!("invalid buffer dimensions {width}x{height}") });
    }
    let min_stride = match fourcc {
        COMP_FOURCC_XRGB8888 | COMP_FOURCC_ARGB8888 => width.saturating_mul(4),
        COMP_FOURCC_NV12 => width,
        _ => width,
    };
    if stride < min_stride {
        return Err(ProtocolError::InvalidArgument { reason: format!("buffer stride {stride} < {min_stride}") });
    }
    Ok(())
}

#[must_use]
pub fn msg_registry_bind(registry_id: u32, global_name: u32, interface: &str, version: u32, new_id: u32) -> WireMessage {
    let mut w = WirePayloadWriter::new();
    w.put_u32(global_name).put_str(interface).put_u32(version).put_u32(new_id);
    WireMessage::new(registry_id, OP_REGISTRY_BIND, w.into_bytes())
}
