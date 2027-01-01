// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! MCP/CLI-free parallel isolated workspace pool (`N <= 8`, `daehan-virt-1..=8`,
//! `ID_SEAT=seat_daehan`) with concurrent `std::thread::scope` input dispatch,
//! zero `seat0` interference, and structured OS app surface discovery
//! (`#![forbid(unsafe_code)]`, `0` external crates, `0` shell calls).

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use daehan_contract::{
    OsAppSurface, ParallelInputBatch, ParallelInputOp, ParallelInputResult, ParallelWorkspaceId,
    ParallelWorkspaceSpec, ParallelWorkspaceStatus, WorkspaceBackendKind,
    DAEHAN_PARALLEL_SEAT_ID, MAX_PARALLEL_WORKSPACES,
};

use crate::error::GateError;

const STDOUT_CHANNEL_CAP: usize = 256;
const DEFAULT_SEND_LINE_READ_TIMEOUT_MS: u64 = 1_500;
const DEFAULT_SEND_BYTES_READ_TIMEOUT_MS: u64 = 250;
const DEFAULT_KEY_CHORD_READ_TIMEOUT_MS: u64 = 300;
const MAX_WAIT_READ_TIMEOUT_MS: u64 = 30_000;
const MAX_OUTPUT_PREVIEW_BYTES: usize = 256;

const BANNED_SHELL_BASENAMES: &[&str] = &[
    "sh", "bash", "zsh", "dash", "cmd", "cmd.exe", "powershell", "powershell.exe", "pwsh", "pwsh.exe",
];

fn validate_program_no_shell(program: &str) -> Result<(), GateError> {
    let trimmed = program.trim();
    if trimmed.is_empty() {
        return Err(GateError::InvalidCfg("parallel workspace program must not be empty".into()));
    }
    if trimmed.contains('\0') || trimmed.contains('\r') || trimmed.contains('\n') {
        return Err(GateError::BidiOrControlChar("parallel workspace program contains disallowed control byte".into()));
    }
    let basename = Path::new(trimmed)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(trimmed)
        .to_ascii_lowercase();
    if BANNED_SHELL_BASENAMES.contains(&basename.as_str()) {
        return Err(GateError::InvalidCfg(format!(
            "direct shell spawning is forbidden in ParallelWorkspacePool ('{trimmed}')"
        )));
    }
    Ok(())
}

fn validate_env_pairs(env_pairs: &[(String, String)]) -> Result<(), GateError> {
    for (k, v) in env_pairs {
        if k.trim().is_empty() || k.contains('\0') || k.contains('=') || v.contains('\0') {
            return Err(GateError::InvalidCfg(format!("invalid environment variable entry '{k}'")));
        }
        if k.eq_ignore_ascii_case("ID_SEAT") && v.eq_ignore_ascii_case("seat0") {
            return Err(GateError::PermissionDenied("parallel workspaces are strictly isolated from seat0".into()));
        }
    }
    Ok(())
}

fn decode_hex_bytes(hex: &str) -> Result<Vec<u8>, String> {
    let clean: String = hex.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    if clean.len() % 2 != 0 {
        return Err("hex payload length must be even".into());
    }
    let mut out = Vec::with_capacity(clean.len() / 2);
    let bytes = clean.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let hi = (bytes[i] as char)
            .to_digit(16)
            .ok_or_else(|| format!("invalid hex digit at offset {i}"))?;
        let lo = (bytes[i + 1] as char)
            .to_digit(16)
            .ok_or_else(|| format!("invalid hex digit at offset {}", i + 1))?;
        out.push(((hi << 4) | lo) as u8);
        i += 2;
    }
    Ok(out)
}

fn truncate_preview(s: &str) -> String {
    if s.len() <= MAX_OUTPUT_PREVIEW_BYTES {
        return s.to_owned();
    }
    let mut end = MAX_OUTPUT_PREVIEW_BYTES;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_owned()
}

fn encode_key_chord_payload(keys: &[String], helper_protocol: bool) -> Result<Vec<u8>, String> {
    if keys.is_empty() {
        return Err("KeyChord keys list must not be empty".into());
    }
    let joined = keys.join("+");
    if helper_protocol {
        return Ok(format!("KEYCHORD {joined}\n").into_bytes());
    }
    let norm = joined.to_ascii_lowercase();
    match norm.as_str() {
        "ctrl+c" => Ok(vec![0x03]),
        "ctrl+d" => Ok(vec![0x04]),
        "enter" | "return" => Ok(b"\n".to_vec()),
        "tab" => Ok(b"\t".to_vec()),
        "esc" | "escape" => Ok(vec![0x1B]),
        _ => Ok(format!("KEYCHORD:{joined}\n").into_bytes()),
    }
}

struct ManagedWorkspace {
    spec: ParallelWorkspaceSpec,
    wayland_display: String,
    seat_id: String,
    pid: u32,
    alive: bool,
    helper_protocol: bool,
    inputs_dispatched: u64,
    last_output_preview: String,
    child: Child,
    stdin: Option<ChildStdin>,
    stdout_rx: Receiver<String>,
    reader_handle: Option<JoinHandle<()>>,
}

impl ManagedWorkspace {
    fn refresh_alive(&mut self) -> bool {
        if !self.alive {
            return false;
        }
        self.alive = matches!(self.child.try_wait(), Ok(None));
        self.alive
    }

    fn status_snapshot(&self) -> ParallelWorkspaceStatus {
        ParallelWorkspaceStatus {
            id: self.spec.id,
            label: self.spec.label.clone(),
            backend: self.spec.backend,
            wayland_display: self.wayland_display.clone(),
            seat_id: self.seat_id.clone(),
            pid: self.pid,
            alive: self.alive,
            seat0_isolated: true,
            inputs_dispatched: self.inputs_dispatched,
            last_output_preview: self.last_output_preview.clone(),
        }
    }

    fn read_lines_bounded(&mut self, timeout_ms: u64) -> Result<String, String> {
        let mut lines = Vec::new();
        match self
            .stdout_rx
            .recv_timeout(Duration::from_millis(timeout_ms))
        {
            Ok(first) => {
                lines.push(first);
                while let Ok(more) = self.stdout_rx.try_recv() {
                    lines.push(more);
                    if lines.len() >= STDOUT_CHANNEL_CAP {
                        break;
                    }
                }
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => {
                self.alive = false;
                if lines.is_empty() {
                    return Err("workspace stdout closed".into());
                }
            }
        }
        let joined = lines.join("\n");
        if !joined.is_empty() {
            self.last_output_preview = truncate_preview(&joined);
        }
        Ok(joined)
    }

    fn write_and_read(&mut self, bytes: &[u8], timeout_ms: u64) -> Result<String, String> {
        let Some(stdin) = self.stdin.as_mut() else {
            return Err("workspace stdin is closed".into());
        };
        if let Err(e) = stdin.write_all(bytes).and_then(|()| stdin.flush()) {
            self.alive = false;
            return Err(format!("stdin write failed: {e}"));
        }
        self.inputs_dispatched = self.inputs_dispatched.saturating_add(1);
        self.read_lines_bounded(timeout_ms)
    }

    fn execute_op(&mut self, op: &ParallelInputOp) -> ParallelInputResult {
        let t0 = Instant::now();
        if !self.refresh_alive() {
            return ParallelInputResult {
                workspace_id: self.spec.id,
                ok: false,
                output: String::new(),
                error: Some("workspace process is no longer alive".into()),
                elapsed_us: t0.elapsed().as_micros() as u64,
            };
        }

        let outcome: Result<String, String> = match op {
            ParallelInputOp::SendLine { text } => {
                if text.contains('\0') {
                    Err("SendLine payload contains NUL byte".into())
                } else {
                    let wire = if self.helper_protocol {
                        format!("SENDLINE {}\n", text.replace(['\r', '\n'], " "))
                    } else {
                        format!("{text}\n")
                    };
                    self.write_and_read(wire.as_bytes(), DEFAULT_SEND_LINE_READ_TIMEOUT_MS)
                }
            }
            ParallelInputOp::SendBytes { data_hex } => decode_hex_bytes(data_hex).and_then(|raw| {
                if self.helper_protocol {
                    let line = format!("SENDBYTES {}\n", data_hex.trim());
                    self.write_and_read(line.as_bytes(), DEFAULT_SEND_BYTES_READ_TIMEOUT_MS)
                } else {
                    self.write_and_read(&raw, DEFAULT_SEND_BYTES_READ_TIMEOUT_MS)
                }
            }),
            ParallelInputOp::KeyChord { keys } => {
                encode_key_chord_payload(keys, self.helper_protocol).and_then(|payload| {
                    self.write_and_read(&payload, DEFAULT_KEY_CHORD_READ_TIMEOUT_MS)
                })
            }
            ParallelInputOp::WaitRead { timeout_ms } => {
                self.read_lines_bounded((*timeout_ms).clamp(1, MAX_WAIT_READ_TIMEOUT_MS))
            }
        };

        let _ = self.refresh_alive();
        let elapsed_us = t0.elapsed().as_micros() as u64;
        match outcome {
            Ok(output) => ParallelInputResult {
                workspace_id: self.spec.id,
                ok: true,
                output,
                error: None,
                elapsed_us,
            },
            Err(err) => ParallelInputResult {
                workspace_id: self.spec.id,
                ok: false,
                output: String::new(),
                error: Some(err),
                elapsed_us,
            },
        }
    }

    fn shutdown(&mut self) {
        if let Some(mut stdin) = self.stdin.take() {
            if self.helper_protocol {
                let _ = stdin.write_all(b"QUIT\n");
                let _ = stdin.flush();
            }
            drop(stdin);
        }
        let mut exited = matches!(self.child.try_wait(), Ok(Some(_)));
        if !exited {
            for _ in 0..10 {
                thread::sleep(Duration::from_millis(10));
                if matches!(self.child.try_wait(), Ok(Some(_))) {
                    exited = true;
                    break;
                }
            }
        }
        if !exited {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
        self.alive = false;
        if let Some(handle) = self.reader_handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for ManagedWorkspace {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Manages up to `MAX_PARALLEL_WORKSPACES` (`8`) isolated agent workspaces (`daehan-virt-1..=8`,
/// `ID_SEAT=seat_daehan`) with concurrent input dispatch immune to `seat0` human activity.
pub struct ParallelWorkspacePool {
    workspaces: BTreeMap<ParallelWorkspaceId, ManagedWorkspace>,
    helper_bin: Option<PathBuf>,
}

impl ParallelWorkspacePool {
    #[must_use]
    pub fn new() -> Self {
        Self {
            workspaces: BTreeMap::new(),
            helper_bin: None,
        }
    }

    /// Configures an optional compiled Linux `probes/linux_parallel_seat_helper` binary
    /// for `Pty` and `HeadlessWayland` workspace backends.
    #[must_use]
    pub fn with_helper_bin(helper_bin: PathBuf) -> Self {
        Self {
            workspaces: BTreeMap::new(),
            helper_bin: Some(helper_bin),
        }
    }

    #[must_use]
    pub fn helper_bin(&self) -> Option<&Path> {
        self.helper_bin.as_deref()
    }

    #[must_use]
    pub fn workspace_count(&self) -> usize {
        self.workspaces.len()
    }

    /// Spawns a new isolated workspace bound to `spec.id` (`1..=8`).
    pub fn spawn_workspace(
        &mut self,
        spec: ParallelWorkspaceSpec,
    ) -> Result<ParallelWorkspaceStatus, GateError> {
        if !spec.id.is_valid() {
            return Err(GateError::InvalidCfg(format!(
                "workspace id {} out of valid range 1..={MAX_PARALLEL_WORKSPACES}",
                spec.id.get()
            )));
        }
        if self.workspaces.contains_key(&spec.id) {
            return Err(GateError::QuotaExceeded(format!(
                "workspace id {} is already active",
                spec.id.get()
            )));
        }
        if self.workspaces.len() >= MAX_PARALLEL_WORKSPACES {
            return Err(GateError::QuotaExceeded(format!(
                "maximum parallel workspaces ({MAX_PARALLEL_WORKSPACES}) reached"
            )));
        }
        validate_program_no_shell(&spec.program)?;
        validate_env_pairs(&spec.env_pairs)?;

        let wayland_display = spec
            .wayland_display
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| spec.id.default_wayland_display());
        let seat_id = DAEHAN_PARALLEL_SEAT_ID.to_owned();

        let (mut cmd, helper_protocol) = match spec.backend {
            WorkspaceBackendKind::PipedInteractive => {
                let mut c = Command::new(&spec.program);
                c.args(&spec.args);
                (c, false)
            }
            WorkspaceBackendKind::Pty | WorkspaceBackendKind::HeadlessWayland => {
                #[cfg(target_os = "linux")]
                {
                    let helper = self.helper_bin.as_ref().ok_or_else(|| {
                        GateError::ExecError(format!(
                            "backend '{}' requires a configured linux_parallel_seat_helper binary",
                            spec.backend.as_str()
                        ))
                    })?;
                    if !helper.exists() {
                        return Err(GateError::ExecError(format!(
                            "linux_parallel_seat_helper binary not found at '{}'",
                            helper.display()
                        )));
                    }
                    let mode_arg = match spec.backend {
                        WorkspaceBackendKind::Pty => "pty",
                        WorkspaceBackendKind::HeadlessWayland => "wayland",
                        WorkspaceBackendKind::PipedInteractive => unreachable!(),
                    };
                    let mut c = Command::new(helper);
                    c.arg("--mode")
                        .arg(mode_arg)
                        .arg("--display")
                        .arg(&wayland_display)
                        .arg("--seat")
                        .arg(&seat_id)
                        .arg("--")
                        .arg(&spec.program)
                        .args(&spec.args);
                    (c, true)
                }
                #[cfg(not(target_os = "linux"))]
                {
                    return Err(GateError::ExecError(format!(
                        "backend '{}' requires Linux + linux_parallel_seat_helper (use PipedInteractive on this host)",
                        spec.backend.as_str()
                    )));
                }
            }
        };

        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        for (k, v) in &spec.env_pairs {
            if matches!(
                k.as_str(),
                "WAYLAND_DISPLAY"
                    | "ID_SEAT"
                    | "DAEHAN_WORKSPACE_ID"
                    | "DAEHAN_SEAT0_ISOLATED"
            ) {
                continue;
            }
            cmd.env(k, v);
        }
        cmd.env("WAYLAND_DISPLAY", &wayland_display)
            .env("ID_SEAT", &seat_id)
            .env("DAEHAN_WORKSPACE_ID", spec.id.get().to_string())
            .env("DAEHAN_SEAT0_ISOLATED", "1");

        let mut child = cmd.spawn().map_err(|e| {
            GateError::ExecError(format!(
                "failed to spawn workspace {} ('{}'): {e}",
                spec.id.get(),
                spec.program
            ))
        })?;
        let pid = child.id();
        let stdin = child.stdin.take();
        let stdout = child.stdout.take().ok_or_else(|| {
            let _ = child.kill();
            let _ = child.wait();
            GateError::ExecError("workspace child stdout pipe unavailable".into())
        })?;

        let (tx, rx) = mpsc::sync_channel::<String>(STDOUT_CHANNEL_CAP);
        let ws_num = spec.id.get();
        let reader_handle = thread::Builder::new()
            .name(format!("dh-ws-rd-{ws_num}"))
            .spawn(move || {
                let mut reader = BufReader::new(stdout);
                let mut line = String::new();
                loop {
                    line.clear();
                    match reader.read_line(&mut line) {
                        Ok(0) => break,
                        Ok(_) => {
                            let clean = line.trim_end_matches(['\r', '\n']).to_owned();
                            if tx.send(clean).is_err() {
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
            })
            .map_err(|e| {
                let _ = child.kill();
                let _ = child.wait();
                GateError::ExecError(format!("failed to spawn workspace stdout reader: {e}"))
            })?;

        let managed = ManagedWorkspace {
            spec: spec.clone(),
            wayland_display,
            seat_id,
            pid,
            alive: true,
            helper_protocol,
            inputs_dispatched: 0,
            last_output_preview: String::new(),
            child,
            stdin,
            stdout_rx: rx,
            reader_handle: Some(reader_handle),
        };
        let status = managed.status_snapshot();
        self.workspaces.insert(spec.id, managed);
        Ok(status)
    }

    /// Closes, kills, and reaps the workspace identified by `id`.
    pub fn close_workspace(&mut self, id: ParallelWorkspaceId) -> bool {
        if let Some(mut ws) = self.workspaces.remove(&id) {
            ws.shutdown();
            true
        } else {
            false
        }
    }

    /// Returns snapshots of all active workspaces, refreshing child liveness first.
    pub fn list_workspaces(&mut self) -> Vec<ParallelWorkspaceStatus> {
        let mut out = Vec::with_capacity(self.workspaces.len());
        for ws in self.workspaces.values_mut() {
            let _ = ws.refresh_alive();
            out.push(ws.status_snapshot());
        }
        out
    }

    /// Read-only snapshot of active workspaces without mutating child handles.
    #[must_use]
    pub fn list_workspaces_readonly(&self) -> Vec<ParallelWorkspaceStatus> {
        self.workspaces
            .values()
            .map(ManagedWorkspace::status_snapshot)
            .collect()
    }

    /// Dispatches a batch of operations across multiple distinct workspaces **concurrently**
    /// using `std::thread::scope`.
    ///
    /// `batch.seat0_human_active == true` NEVER pauses, drops, or interferes with any
    /// workspace in this pool because all workspaces are isolated on `ID_SEAT=seat_daehan`.
    pub fn dispatch_parallel_batch(
        &mut self,
        batch: ParallelInputBatch,
    ) -> Vec<ParallelInputResult> {
        let _seat0_ignored_for_isolated_pool = batch.seat0_human_active;
        let total = batch.ops.len();
        if total == 0 {
            return Vec::new();
        }

        let mut grouped: BTreeMap<ParallelWorkspaceId, Vec<(usize, ParallelInputOp)>> =
            BTreeMap::new();
        let mut missing: Vec<(usize, ParallelInputResult)> = Vec::new();

        for (idx, (ws_id, op)) in batch.ops.into_iter().enumerate() {
            if self.workspaces.contains_key(&ws_id) {
                grouped.entry(ws_id).or_default().push((idx, op));
            } else {
                missing.push((
                    idx,
                    ParallelInputResult {
                        workspace_id: ws_id,
                        ok: false,
                        output: String::new(),
                        error: Some(format!("workspace {} not found", ws_id.get())),
                        elapsed_us: 0,
                    },
                ));
            }
        }

        let mut indexed_results: Vec<(usize, ParallelInputResult)> = Vec::with_capacity(total);
        indexed_results.extend(missing);

        let per_ws_results: Vec<Vec<(usize, ParallelInputResult)>> = thread::scope(|scope| {
            let mut handles = Vec::with_capacity(grouped.len());
            for (ws_id, ws) in &mut self.workspaces {
                if let Some(ops) = grouped.remove(ws_id) {
                    handles.push(scope.spawn(move || {
                        let mut local = Vec::with_capacity(ops.len());
                        for (orig_idx, op) in ops {
                            let res = ws.execute_op(&op);
                            local.push((orig_idx, res));
                        }
                        local
                    }));
                }
            }
            let mut collected = Vec::with_capacity(handles.len());
            for handle in handles {
                if let Ok(chunk) = handle.join() {
                    collected.push(chunk);
                }
            }
            collected
        });

        for chunk in per_ws_results {
            indexed_results.extend(chunk);
        }
        indexed_results.sort_by_key(|(idx, _)| *idx);
        indexed_results.into_iter().map(|(_, r)| r).collect()
    }

    /// Discovers structured OS application and bus surfaces (`0` MCP, `0` shell calls).
    #[must_use]
    pub fn discover_os_app_surfaces(&self) -> Vec<OsAppSurface> {
        let mut surfaces = Vec::with_capacity(self.workspaces.len() + 3);
        for ws in self.workspaces.values() {
            surfaces.push(OsAppSurface {
                id: format!("ws-{}", ws.spec.id.get()),
                kind: format!("workspace:{}", ws.spec.backend.as_str()),
                title: ws.spec.label.clone(),
                wayland_display: Some(ws.wayland_display.clone()),
                pid: Some(ws.pid),
                affordances: vec![
                    "stdin".to_owned(),
                    "stdout".to_owned(),
                    "key_chord".to_owned(),
                    "seat0_isolated".to_owned(),
                ],
            });
        }

        #[cfg(target_os = "linux")]
        {
            if let Ok(display) = std::env::var("WAYLAND_DISPLAY") {
                if !display.trim().is_empty() {
                    let socket_present = std::env::var("XDG_RUNTIME_DIR")
                        .ok()
                        .map(|dir| Path::new(&dir).join(&display).exists())
                        .unwrap_or(false);
                    let mut aff = vec!["wayland_display".to_owned()];
                    if socket_present {
                        aff.push("socket_ready".to_owned());
                    }
                    surfaces.push(OsAppSurface {
                        id: format!("linux-wayland:{display}"),
                        kind: "wayland_compositor".to_owned(),
                        title: format!("Wayland ({display})"),
                        wayland_display: Some(display),
                        pid: None,
                        affordances: aff,
                    });
                }
            }
            if let Ok(dbus_addr) = std::env::var("DBUS_SESSION_BUS_ADDRESS") {
                if !dbus_addr.trim().is_empty() {
                    surfaces.push(OsAppSurface {
                        id: "linux-dbus-session".to_owned(),
                        kind: "dbus_session".to_owned(),
                        title: "D-Bus Session Bus".to_owned(),
                        wayland_display: None,
                        pid: None,
                        affordances: vec!["dbus_call".to_owned(), "service_introspect".to_owned()],
                    });
                }
            }
            if let Ok(atspi_addr) = std::env::var("AT_SPI_BUS_ADDRESS") {
                if !atspi_addr.trim().is_empty() {
                    surfaces.push(OsAppSurface {
                        id: "linux-at-spi".to_owned(),
                        kind: "at_spi_bus".to_owned(),
                        title: "AT-SPI Accessibility Bus".to_owned(),
                        wayland_display: None,
                        pid: None,
                        affordances: vec!["accessibility_tree".to_owned(), "semantic_action".to_owned()],
                    });
                }
            }
        }

        surfaces
    }

    /// Terminates and reaps all active workspaces cleanly.
    pub fn shutdown_all(&mut self) {
        let mut drained = BTreeMap::new();
        std::mem::swap(&mut self.workspaces, &mut drained);
        for (_, mut ws) in drained {
            ws.shutdown();
        }
    }
}

impl Default for ParallelWorkspacePool {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for ParallelWorkspacePool {
    fn drop(&mut self) {
        self.shutdown_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rejects_shell_binaries_and_seat0_env_override() {
        assert!(validate_program_no_shell("sh").is_err());
        assert!(validate_program_no_shell("/bin/bash").is_err());
        assert!(validate_program_no_shell("cmd.exe").is_err());
        assert!(validate_program_no_shell("pwsh").is_err());
        assert!(validate_program_no_shell("python3").is_ok());

        let bad_env = vec![("ID_SEAT".to_owned(), "seat0".to_owned())];
        assert!(validate_env_pairs(&bad_env).is_err());
        let good_env = vec![("DAEHAN_ROLE".to_owned(), "worker".to_owned())];
        assert!(validate_env_pairs(&good_env).is_ok());
    }

    #[test]
    fn test_decodes_hex_bytes_strictly() {
        assert_eq!(decode_hex_bytes("48 69 0a").unwrap(), b"Hi\n");
        assert!(decode_hex_bytes("abc").is_err());
        assert!(decode_hex_bytes("zz").is_err());
    }
}
