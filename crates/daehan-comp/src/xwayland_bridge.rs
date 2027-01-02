// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! On-demand `/usr/bin/Xwayland` rootless X11 bridge lifecycle state machine & descriptor
//! (`0` unsafe, `0` `std::net`, `0` shell calls, NEVER spawns an external process in `--mode sim`).

use core::fmt;
use std::collections::BTreeMap;
use std::path::Path;
use std::process::{Child, Command, Stdio};

use daehan_contract::os_bus::MAX_PARALLEL_WORKSPACES;

use crate::protocols_core::{CoreProtocolState, ProtocolError, WireObjectKind};
use crate::wire_socket::{WireMessage, WirePayloadReader, WirePayloadWriter};

/// Canonical Linux path to the Xwayland rootless X11 server binary.
pub const DEFAULT_XWAYLAND_BINARY: &str = "/usr/bin/Xwayland";

// xwayland_bridge wire opcodes
pub const OP_XWAYLAND_REQUEST_START: u16 = 0;
pub const OP_XWAYLAND_MAP_WINDOW: u16 = 1;
pub const OP_XWAYLAND_UNMAP_WINDOW: u16 = 2;
pub const OP_XWAYLAND_STOP: u16 = 3;
pub const EV_XWAYLAND_READY: u16 = 0;

/// Lifecycle state of the on-demand Xwayland bridge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum XwaylandState {
    Dormant,
    Starting,
    Ready {
        display_num: u32,
        display_name: String,
        pid: Option<u32>,
        simulated: bool,
    },
    Stopping,
    Unavailable {
        reason: String,
    },
}

/// Immutable launch specification for on-demand `/usr/bin/Xwayland` execution (`0` shell).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XwaylandLaunchDescriptor {
    pub binary_path: String,
    pub display_num: u32,
    pub rootless: bool,
    pub listen_fd: Option<i32>,
    pub wm_fd: Option<i32>,
    pub seat_id: String,
    pub sim_mode: bool,
}

impl XwaylandLaunchDescriptor {
    #[must_use]
    pub fn for_display(display_num: u32, sim_mode: bool) -> Self {
        Self {
            binary_path: DEFAULT_XWAYLAND_BINARY.to_owned(),
            display_num,
            rootless: true,
            listen_fd: None,
            wm_fd: None,
            seat_id: "seat_daehan".to_owned(),
            sim_mode,
        }
    }

    #[must_use]
    pub fn display_name(&self) -> String {
        format!(":{}", self.display_num)
    }

    /// Builds exact direct-exec argv for `/usr/bin/Xwayland` (`0` shell expansion).
    #[must_use]
    pub fn build_argv(&self) -> Vec<String> {
        let mut argv = vec![self.display_name()];
        if self.rootless {
            argv.push("-rootless".to_owned());
        }
        argv.push("-terminate".to_owned());
        argv.push("-noreset".to_owned());
        if let Some(fd) = self.listen_fd {
            if fd >= 0 {
                argv.push("-listenfd".to_owned());
                argv.push(fd.to_string());
            }
        }
        if let Some(wm) = self.wm_fd {
            if wm >= 0 {
                argv.push("-wm".to_owned());
                argv.push(wm.to_string());
            }
        }
        argv
    }
}

/// Mapped X11 window associated with a compositor `wl_surface`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XwaylandWindowRecord {
    pub x11_window_id: u32,
    pub surface_id: u32,
    pub workspace_id: u8,
    pub width: u32,
    pub height: u32,
    pub override_redirect: bool,
}

/// Fail-closed lifecycle errors for [`XwaylandBridge`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum XwaylandError {
    BinaryUnavailable { path: String, reason: String },
    InvalidWindowSpec { reason: String },
    SpawnFailed { reason: String },
}

impl fmt::Display for XwaylandError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BinaryUnavailable { path, reason } => {
                write!(f, "Xwayland binary '{path}' unavailable: {reason}")
            }
            Self::InvalidWindowSpec { reason } => write!(f, "invalid Xwayland window spec: {reason}"),
            Self::SpawnFailed { reason } => write!(f, "failed to spawn Xwayland: {reason}"),
        }
    }
}

impl std::error::Error for XwaylandError {}

/// On-demand `/usr/bin/Xwayland` lifecycle state machine (`0` spawns in `--mode sim`).
#[derive(Debug)]
pub struct XwaylandBridge {
    descriptor: XwaylandLaunchDescriptor,
    state: XwaylandState,
    mapped_windows: BTreeMap<u32, XwaylandWindowRecord>,
    child: Option<Child>,
    start_requests: u64,
    external_process_spawns: u64,
}

impl XwaylandBridge {
    #[must_use]
    pub fn new(descriptor: XwaylandLaunchDescriptor) -> Self {
        Self {
            descriptor,
            state: XwaylandState::Dormant,
            mapped_windows: BTreeMap::new(),
            child: None,
            start_requests: 0,
            external_process_spawns: 0,
        }
    }

    #[must_use]
    pub fn sim_default() -> Self {
        Self::new(XwaylandLaunchDescriptor::for_display(1, true))
    }

    #[must_use]
    pub const fn descriptor(&self) -> &XwaylandLaunchDescriptor {
        &self.descriptor
    }

    #[must_use]
    pub const fn state(&self) -> &XwaylandState {
        &self.state
    }

    #[must_use]
    pub const fn is_running(&self) -> bool {
        matches!(self.state, XwaylandState::Ready { .. })
    }

    #[must_use]
    pub const fn external_process_spawns(&self) -> u64 {
        self.external_process_spawns
    }

    #[must_use]
    pub const fn start_requests(&self) -> u64 {
        self.start_requests
    }

    #[must_use]
    pub fn mapped_window_count(&self) -> usize {
        self.mapped_windows.len()
    }

    /// Starts Xwayland on demand. In `sim_mode`, performs a pure in-memory transition with
    /// strictly `0` external OS process spawns.
    pub fn request_on_demand_start(&mut self) -> Result<&XwaylandState, XwaylandError> {
        self.start_requests = self.start_requests.saturating_add(1);
        if matches!(self.state, XwaylandState::Ready { .. }) {
            return Ok(&self.state);
        }
        self.state = XwaylandState::Starting;
        if self.descriptor.sim_mode {
            self.state = XwaylandState::Ready {
                display_num: self.descriptor.display_num,
                display_name: self.descriptor.display_name(),
                pid: None,
                simulated: true,
            };
            return Ok(&self.state);
        }

        let bin = Path::new(&self.descriptor.binary_path);
        if !bin.is_file() {
            let reason = format!("{} not found on host", self.descriptor.binary_path);
            self.state = XwaylandState::Unavailable {
                reason: reason.clone(),
            };
            return Err(XwaylandError::BinaryUnavailable {
                path: self.descriptor.binary_path.clone(),
                reason,
            });
        }

        let argv = self.descriptor.build_argv();
        let child = Command::new(bin)
            .args(&argv)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| {
                let reason = e.to_string();
                self.state = XwaylandState::Unavailable {
                    reason: reason.clone(),
                };
                XwaylandError::SpawnFailed { reason }
            })?;
        let pid = child.id();
        self.child = Some(child);
        self.external_process_spawns = self.external_process_spawns.saturating_add(1);
        self.state = XwaylandState::Ready {
            display_num: self.descriptor.display_num,
            display_name: self.descriptor.display_name(),
            pid: Some(pid),
            simulated: false,
        };
        Ok(&self.state)
    }

    /// Maps an X11 client window onto an existing Wayland surface (auto-starting Xwayland if dormant).
    pub fn map_window(
        &mut self,
        core: &mut CoreProtocolState,
        rec: XwaylandWindowRecord,
    ) -> Result<(), XwaylandError> {
        if rec.x11_window_id == 0 || rec.width == 0 || rec.height == 0 {
            return Err(XwaylandError::InvalidWindowSpec {
                reason: "x11_window_id, width, and height must be non-zero".to_owned(),
            });
        }
        if usize::from(rec.workspace_id) > MAX_PARALLEL_WORKSPACES {
            return Err(XwaylandError::InvalidWindowSpec {
                reason: format!("workspace_id {} out of range", rec.workspace_id),
            });
        }
        let _ = self.request_on_demand_start()?;
        if let Some(s) = core.surface_mut(rec.surface_id) {
            s.xwayland = true;
            s.workspace_id = rec.workspace_id;
        }
        self.mapped_windows.insert(rec.x11_window_id, rec);
        Ok(())
    }

    /// Unmaps an X11 window, returning `true` if it existed.
    pub fn unmap_window(&mut self, x11_window_id: u32) -> bool {
        self.mapped_windows.remove(&x11_window_id).is_some()
    }

    /// Stops Xwayland when no mapped X11 windows remain (`on-demand idle reap`).
    pub fn reap_if_idle(&mut self) -> bool {
        if self.mapped_windows.is_empty() && self.is_running() {
            self.stop();
            true
        } else {
            false
        }
    }

    /// Cleanly transitions Xwayland back to `Dormant` and reaps any live child process.
    pub fn stop(&mut self) {
        self.state = XwaylandState::Stopping;
        if let Some(mut ch) = self.child.take() {
            let _ = ch.kill();
            let _ = ch.wait();
        }
        self.mapped_windows.clear();
        self.state = XwaylandState::Dormant;
    }

    /// Dispatches a `daehan_xwayland_bridge_v1` binary wire message.
    pub fn handle_wire_message(
        &mut self,
        core: &mut CoreProtocolState,
        msg: &WireMessage,
    ) -> Result<Vec<WireMessage>, ProtocolError> {
        if core.object_kind(msg.object_id) != Some(WireObjectKind::XwaylandBridge) {
            return Err(ProtocolError::UnknownObject {
                object_id: msg.object_id,
            });
        }
        let mut r = WirePayloadReader::new(&msg.payload);
        match msg.opcode {
            OP_XWAYLAND_REQUEST_START => {
                self.request_on_demand_start()
                    .map_err(|e| ProtocolError::InvalidArgument {
                        reason: e.to_string(),
                    })?;
                let mut w = WirePayloadWriter::new();
                w.put_u32(self.descriptor.display_num)
                    .put_str(&self.descriptor.display_name())
                    .put_u32(if self.descriptor.sim_mode { 1 } else { 0 });
                Ok(vec![WireMessage::new(
                    msg.object_id,
                    EV_XWAYLAND_READY,
                    w.into_bytes(),
                )])
            }
            OP_XWAYLAND_MAP_WINDOW => {
                let x11_window_id = r.get_u32()?;
                let surface_id = r.get_u32()?;
                let raw_ws = r.get_u32()?;
                if raw_ws > MAX_PARALLEL_WORKSPACES as u32 {
                    return Err(ProtocolError::InvalidArgument {
                        reason: format!("workspace_id {raw_ws} out of range"),
                    });
                }
                let workspace_id = raw_ws as u8;
                let width = r.get_u32()?;
                let height = r.get_u32()?;
                let override_redirect = r.get_u32()? != 0;
                self.map_window(
                    core,
                    XwaylandWindowRecord {
                        x11_window_id,
                        surface_id,
                        workspace_id,
                        width,
                        height,
                        override_redirect,
                    },
                )
                .map_err(|e| ProtocolError::InvalidArgument {
                    reason: e.to_string(),
                })?;
                Ok(Vec::new())
            }
            OP_XWAYLAND_UNMAP_WINDOW => {
                let x11_window_id = r.get_u32()?;
                let _ = self.unmap_window(x11_window_id);
                Ok(Vec::new())
            }
            OP_XWAYLAND_STOP => {
                self.stop();
                Ok(Vec::new())
            }
            _ => Err(ProtocolError::UnsupportedOpcode {
                object_id: msg.object_id,
                opcode: msg.opcode,
            }),
        }
    }
}

impl Drop for XwaylandBridge {
    fn drop(&mut self) {
        if let Some(mut ch) = self.child.take() {
            let _ = ch.kill();
            let _ = ch.wait();
        }
    }
}
