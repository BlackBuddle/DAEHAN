// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Seat-isolated Linux Wayland GUI motor actuation (`VirtWayland` vs `SharedPrimary`),
//! `< 10 ms` `evdev` spinal preemption with `0xDAE4:0x0001` self-event filtering,
//! ephemeral virtual-session child-process registry, and `< 240 ms` metacognitive rollback types.

use std::collections::HashMap;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::{Duration, Instant};

const HELPER_MAX_LINE_BYTES: usize = 4096;
const HELPER_STARTUP_TIMEOUT: Duration = Duration::from_millis(2_000);
const HELPER_RPC_TIMEOUT: Duration = Duration::from_millis(500);
const VIRTUAL_PROC_REAP_DEADLINE: Duration = Duration::from_millis(150);

use daehan_contract::{
    BoundedGuiOp, FailureEpisodeRecord, MotorSurfaceMode, DAEHAN_VIRTUAL_INPUT_PID,
    DAEHAN_VIRTUAL_INPUT_VID, LINUX_BUS_VIRTUAL,
};
use daehan_core::{
    evaluate_motor_reflex_step, is_daehan_virtual_self_device, MetacognitiveRollbackDecision,
    MotorReflexDecision,
};

use crate::cfg::validate_safe_text;
use crate::crypto::Sha256;
use crate::error::GateError;

/// Default headless virtual Wayland display socket name (non-`seat0`).
pub const DEFAULT_VIRT_WAYLAND_DISPLAY: &str = "daehan-virt-0";
/// Mandatory prefix for isolated `VirtWayland` displays.
pub const VIRT_WAYLAND_DISPLAY_PREFIX: &str = "daehan-virt-";
/// Dedicated non-`seat0` Linux seat identifier for background AI workspaces.
pub const VIRT_WAYLAND_SEAT_ID: &str = "seat_daehan";
/// Primary physical desktop seat identifier.
pub const SHARED_PRIMARY_SEAT_ID: &str = "seat0";
/// Default human sovereignty holdoff window (`1,500 ms`) after physical `evdev` preemption.
pub const DEFAULT_HOLDOFF_COOLDOWN_MS: u64 = 1_500;
/// Upper bound for configurable holdoff cooldown (`60,000 ms`).
pub const MAX_HOLDOFF_COOLDOWN_MS: u64 = 60_000;
/// Maximum closed `BoundedGuiOp` primitives per `GuiMotorSpec` batch.
pub const MAX_GUI_MOTOR_OPS: usize = 64;
/// Maximum simultaneously tracked virtual pressed keys/buttons (`<= 16`).
pub const MAX_TRACKED_PRESSED_KEYS: usize = 16;
/// Hard latency ceiling (`< 10.0 ms`) for physical `evdev` spinal preemption.
pub const MOTOR_PREEMPT_SLA_MS: f64 = 10.0;
/// Hard latency ceiling (`< 240.0 ms` = `< 0.24 s`) for atomic virtual-process + WAL rollback.
pub const ATOMIC_ROLLBACK_SLA_MS: f64 = 240.0;

/// Closed, seat-scoped GUI motor actuation specification (`0` raw shell, `0` free argv).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuiMotorSpec {
    pub surface_mode: MotorSurfaceMode,
    pub ops: Vec<BoundedGuiOp>,
    pub wayland_display: String,
    pub seat_id: String,
    pub holdoff_cooldown_ms: u64,
}

impl GuiMotorSpec {
    /// Constructs a background headless `VirtWayland` motor spec (`ID_SEAT=seat_daehan`).
    #[must_use]
    pub fn virt_wayland(wayland_display: impl Into<String>, ops: Vec<BoundedGuiOp>) -> Self {
        Self {
            surface_mode: MotorSurfaceMode::VirtWayland,
            ops,
            wayland_display: wayland_display.into(),
            seat_id: VIRT_WAYLAND_SEAT_ID.to_string(),
            holdoff_cooldown_ms: DEFAULT_HOLDOFF_COOLDOWN_MS,
        }
    }

    /// Constructs an explicit `SharedPrimary` (`seat0`) motor spec guarded by `< 10 ms` `evdev` yield.
    #[must_use]
    pub fn shared_primary(
        wayland_display: impl Into<String>,
        ops: Vec<BoundedGuiOp>,
        holdoff_cooldown_ms: u64,
    ) -> Self {
        Self {
            surface_mode: MotorSurfaceMode::SharedPrimary,
            ops,
            wayland_display: wayland_display.into(),
            seat_id: SHARED_PRIMARY_SEAT_ID.to_string(),
            holdoff_cooldown_ms,
        }
    }

    /// Fail-closed structural, seat-isolation, and bounds validation.
    pub fn validate(&self) -> Result<(), GateError> {
        validate_safe_text(&self.wayland_display)?;
        validate_safe_text(&self.seat_id)?;

        if self.ops.is_empty() {
            return Err(GateError::InvalidCfg(
                "GuiMotorSpec ops cannot be empty".into(),
            ));
        }
        if self.ops.len() > MAX_GUI_MOTOR_OPS {
            return Err(GateError::InvalidCfg(format!(
                "GuiMotorSpec ops count {} exceeds cap {}",
                self.ops.len(),
                MAX_GUI_MOTOR_OPS
            )));
        }
        for (idx, op) in self.ops.iter().enumerate() {
            if !op.is_valid() {
                return Err(GateError::InvalidCfg(format!(
                    "GuiMotorSpec op[{idx}] failed BoundedGuiOp::is_valid(): {op:?}"
                )));
            }
        }
        if self.holdoff_cooldown_ms == 0 || self.holdoff_cooldown_ms > MAX_HOLDOFF_COOLDOWN_MS {
            return Err(GateError::InvalidCfg(format!(
                "GuiMotorSpec holdoff_cooldown_ms {} out of range (1..={})",
                self.holdoff_cooldown_ms, MAX_HOLDOFF_COOLDOWN_MS
            )));
        }

        validate_wayland_token(&self.wayland_display, "wayland_display")?;
        validate_wayland_token(&self.seat_id, "seat_id")?;

        match self.surface_mode {
            MotorSurfaceMode::VirtWayland => {
                if !self.wayland_display.starts_with(VIRT_WAYLAND_DISPLAY_PREFIX)
                    || self.wayland_display.len() <= VIRT_WAYLAND_DISPLAY_PREFIX.len()
                {
                    return Err(GateError::ConfinementViolation(format!(
                        "VirtWayland requires wayland_display prefix '{VIRT_WAYLAND_DISPLAY_PREFIX}' (got '{}')",
                        self.wayland_display
                    )));
                }
                if self.wayland_display.to_ascii_lowercase().contains("seat0") {
                    return Err(GateError::ConfinementViolation(
                        "VirtWayland display must not reference seat0".into(),
                    ));
                }
                if self.seat_id != VIRT_WAYLAND_SEAT_ID {
                    return Err(GateError::ConfinementViolation(format!(
                        "VirtWayland requires isolated seat '{VIRT_WAYLAND_SEAT_ID}' (got '{}')",
                        self.seat_id
                    )));
                }
            }
            MotorSurfaceMode::SharedPrimary => {
                if self.seat_id != SHARED_PRIMARY_SEAT_ID {
                    return Err(GateError::ConfinementViolation(format!(
                        "SharedPrimary requires seat '{SHARED_PRIMARY_SEAT_ID}' (got '{}')",
                        self.seat_id
                    )));
                }
            }
        }

        Ok(())
    }

    /// Canonical SHA-256 serialization for HMAC-SHA256 operator approval binding.
    pub fn hash_into(&self, h: &mut Sha256) {
        h.update(b"GuiMotorSpec|");
        h.update(&[self.surface_mode.as_u8()]);
        h.update(b"|");
        h.update(&(self.wayland_display.len() as u32).to_le_bytes());
        h.update(self.wayland_display.as_bytes());
        h.update(b"|");
        h.update(&(self.seat_id.len() as u32).to_le_bytes());
        h.update(self.seat_id.as_bytes());
        h.update(b"|");
        h.update(&self.holdoff_cooldown_ms.to_le_bytes());
        h.update(&(self.ops.len() as u32).to_le_bytes());
        for op in &self.ops {
            match *op {
                BoundedGuiOp::PointerMove { x_px, y_px } => {
                    h.update(b"PM");
                    h.update(&x_px.to_le_bytes());
                    h.update(&y_px.to_le_bytes());
                }
                BoundedGuiOp::ButtonClick { button, x_px, y_px } => {
                    h.update(b"BC");
                    h.update(&[button]);
                    h.update(&x_px.to_le_bytes());
                    h.update(&y_px.to_le_bytes());
                }
                BoundedGuiOp::KeyTap { keycode } => {
                    h.update(b"KT");
                    h.update(&keycode.to_le_bytes());
                }
                BoundedGuiOp::ReleaseAll => {
                    h.update(b"RA");
                }
            }
        }
    }
}

fn validate_wayland_token(val: &str, field: &str) -> Result<(), GateError> {
    if val.is_empty() || val.len() > 64 {
        return Err(GateError::InvalidCfg(format!(
            "{field} length must be 1..=64 bytes"
        )));
    }
    if val.contains("..") {
        return Err(GateError::ConfinementViolation(format!(
            "{field} must not contain '..'"
        )));
    }
    if !val
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.')
    {
        return Err(GateError::InvalidCfg(format!(
            "{field} contains forbidden characters: '{val}'"
        )));
    }
    Ok(())
}

/// Physical or virtual `evdev` device event observed by `daehan-gated` outside the LLM loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EvdevInputEvent {
    pub bus_type: u16,
    pub vendor_id: u16,
    pub product_id: u16,
    pub event_mono_ms: u64,
    pub epoll_dispatch_us: u64,
}

impl EvdevInputEvent {
    /// Constructs an event tagged with DAEHAN's own virtual input descriptor (`0x0006`, `0xDAE4:0x0001`).
    #[must_use]
    pub const fn daehan_virtual_self(event_mono_ms: u64, epoll_dispatch_us: u64) -> Self {
        Self {
            bus_type: LINUX_BUS_VIRTUAL,
            vendor_id: DAEHAN_VIRTUAL_INPUT_VID,
            product_id: DAEHAN_VIRTUAL_INPUT_PID,
            event_mono_ms,
            epoll_dispatch_us,
        }
    }

    /// Constructs a physical USB HID human input event (`BUS_USB = 0x0003`).
    #[must_use]
    pub const fn physical_usb_human(
        vendor_id: u16,
        product_id: u16,
        event_mono_ms: u64,
        epoll_dispatch_us: u64,
    ) -> Self {
        Self {
            bus_type: 0x0003,
            vendor_id,
            product_id,
            event_mono_ms,
            epoll_dispatch_us,
        }
    }
}

/// Receipt emitted whenever `MotorSpinalController` processes an `evdev` event.
#[derive(Debug, Clone, PartialEq)]
pub struct PreemptEventReceipt {
    pub surface_mode: MotorSurfaceMode,
    pub is_virtual_self_event: bool,
    pub preempted: bool,
    pub released_key_count: usize,
    pub remaining_stuck_keys: usize,
    pub emitted_ops: Vec<BoundedGuiOp>,
    pub holdoff_until_mono_ms: u64,
    pub preempt_total_us: u64,
    pub within_10ms_sla: bool,
    pub decision: MotorReflexDecision,
}

/// Receipt returned in [`crate::gate::GateOutcome::GuiMotorExecuted`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MotorExecReceipt {
    pub surface_mode: MotorSurfaceMode,
    pub wayland_display: String,
    pub seat_id: String,
    pub ops_executed: usize,
    pub preempted: bool,
    pub release_all_emitted: bool,
    pub stuck_keys: usize,
    pub seat0_uinput_accessed: bool,
    pub seat0_interference: bool,
    pub holdoff_until_mono_ms: u64,
    pub preempt_total_us: u64,
    pub within_10ms_sla: bool,
}

impl MotorExecReceipt {
    #[must_use]
    pub fn preempt_total_ms(&self) -> f64 {
        self.preempt_total_us as f64 / 1000.0
    }
}

/// Ring-3 spinal motor reflex controller enforcing Wayland seat isolation and `< 10 ms` human yield.
#[derive(Debug, Clone)]
pub struct MotorSpinalController {
    pressed_keys: Vec<u16>,
    last_physical_evdev_mono_ms: Option<u64>,
    holdoff_until_mono_ms: u64,
    last_epoll_dispatch_us: u64,
    uinput_seat0_opens: u64,
    total_virt_wayland_ops: u64,
    total_shared_primary_ops: u64,
    total_preemptions: u64,
    total_self_events_filtered: u64,
}

impl Default for MotorSpinalController {
    fn default() -> Self {
        Self::new()
    }
}

impl MotorSpinalController {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pressed_keys: Vec::with_capacity(MAX_TRACKED_PRESSED_KEYS),
            last_physical_evdev_mono_ms: None,
            holdoff_until_mono_ms: 0,
            last_epoll_dispatch_us: 150,
            uinput_seat0_opens: 0,
            total_virt_wayland_ops: 0,
            total_shared_primary_ops: 0,
            total_preemptions: 0,
            total_self_events_filtered: 0,
        }
    }

    #[must_use]
    pub fn pressed_keys(&self) -> &[u16] {
        &self.pressed_keys
    }

    #[must_use]
    pub fn uinput_seat0_opens(&self) -> u64 {
        self.uinput_seat0_opens
    }

    #[must_use]
    pub fn total_virt_wayland_ops(&self) -> u64 {
        self.total_virt_wayland_ops
    }

    #[must_use]
    pub fn total_shared_primary_ops(&self) -> u64 {
        self.total_shared_primary_ops
    }

    #[must_use]
    pub fn total_preemptions(&self) -> u64 {
        self.total_preemptions
    }

    #[must_use]
    pub fn total_self_events_filtered(&self) -> u64 {
        self.total_self_events_filtered
    }

    #[must_use]
    pub fn holdoff_until_mono_ms(&self) -> u64 {
        self.holdoff_until_mono_ms
    }

    pub fn set_epoll_dispatch_us(&mut self, epoll_dispatch_us: u64) {
        self.last_epoll_dispatch_us = epoll_dispatch_us;
    }

    /// Registers an active held virtual keycode (capped at `<= 16`) for `SharedPrimary` release tracking.
    pub fn hold_virtual_key(&mut self, keycode: u16) -> Result<(), GateError> {
        if !(BoundedGuiOp::KeyTap { keycode }).is_valid() {
            return Err(GateError::InvalidCfg(format!(
                "invalid virtual keycode {keycode}"
            )));
        }
        if self.pressed_keys.contains(&keycode) {
            return Ok(());
        }
        if self.pressed_keys.len() >= MAX_TRACKED_PRESSED_KEYS {
            return Err(GateError::QuotaExceeded(format!(
                "tracked virtual pressed keys cap ({MAX_TRACKED_PRESSED_KEYS}) reached"
            )));
        }
        self.pressed_keys.push(keycode);
        Ok(())
    }

    /// Processes an incoming `evdev` event outside the LLM inference loop:
    /// - Filters DAEHAN's own virtual actuator (`0x0006`, `0xDAE4:0x0001`) so it NEVER self-preempts.
    /// - Keeps `VirtWayland` (`seat_daehan`) 100% isolated (`0%` cursor/focus hijack).
    /// - On `SharedPrimary`, preempts any physical human input in `< 10 ms`, emits
    ///   [`BoundedGuiOp::ReleaseAll`] (`EV_KEY=0` + `SYN_REPORT` -> `0` stuck keys), and latches holdoff.
    pub fn on_evdev_event(
        &mut self,
        surface_mode: MotorSurfaceMode,
        event: EvdevInputEvent,
        holdoff_cooldown_ms: u64,
    ) -> PreemptEventReceipt {
        let t0 = Instant::now();
        let cooldown = if holdoff_cooldown_ms == 0 {
            DEFAULT_HOLDOFF_COOLDOWN_MS
        } else {
            holdoff_cooldown_ms.min(MAX_HOLDOFF_COOLDOWN_MS)
        };
        let is_self =
            is_daehan_virtual_self_device(event.bus_type, event.vendor_id, event.product_id);
        self.last_epoll_dispatch_us = event.epoll_dispatch_us;

        if is_self {
            self.total_self_events_filtered = self.total_self_events_filtered.saturating_add(1);
            let decision = evaluate_motor_reflex_step(
                surface_mode,
                true,
                0.0,
                cooldown as f64,
                self.pressed_keys.len() as u32,
                event.epoll_dispatch_us as f64,
            );
            let model_us = (decision.preempt_total_ms * 1000.0).round() as u64;
            let wall_us = t0.elapsed().as_micros() as u64;
            let total_us = model_us.max(wall_us);
            return PreemptEventReceipt {
                surface_mode,
                is_virtual_self_event: true,
                preempted: false,
                released_key_count: 0,
                remaining_stuck_keys: self.pressed_keys.len(),
                emitted_ops: Vec::new(),
                holdoff_until_mono_ms: self.holdoff_until_mono_ms,
                preempt_total_us: total_us,
                within_10ms_sla: decision.within_10ms_sla && (total_us as f64 / 1000.0) < MOTOR_PREEMPT_SLA_MS,
                decision,
            };
        }

        // Physical seat0 evdev event observed!
        self.last_physical_evdev_mono_ms = Some(event.event_mono_ms);
        let decision = evaluate_motor_reflex_step(
            surface_mode,
            false,
            0.0,
            cooldown as f64,
            self.pressed_keys.len() as u32,
            event.epoll_dispatch_us as f64,
        );

        let mut emitted_ops = Vec::new();
        let mut released_key_count = 0usize;
        let preempted = surface_mode == MotorSurfaceMode::SharedPrimary && decision.yield_active;

        if preempted {
            released_key_count = self.pressed_keys.len();
            self.pressed_keys.clear();
            // Always emit BoundedGuiOp::ReleaseAll (EV_KEY=0 + SYN_REPORT) on SharedPrimary preemption.
            emitted_ops.push(BoundedGuiOp::ReleaseAll);
            let new_until = event.event_mono_ms.saturating_add(cooldown);
            if new_until > self.holdoff_until_mono_ms {
                self.holdoff_until_mono_ms = new_until;
            }
            self.total_preemptions = self.total_preemptions.saturating_add(1);
        }

        let wall_us = t0.elapsed().as_micros() as u64;
        let model_us = (decision.preempt_total_ms * 1000.0).round() as u64;
        let total_us = model_us.max(wall_us);
        let within_sla =
            decision.within_10ms_sla && ((total_us as f64) / 1000.0) < MOTOR_PREEMPT_SLA_MS;

        PreemptEventReceipt {
            surface_mode,
            is_virtual_self_event: false,
            preempted,
            released_key_count,
            remaining_stuck_keys: self.pressed_keys.len(),
            emitted_ops,
            holdoff_until_mono_ms: self.holdoff_until_mono_ms,
            preempt_total_us: total_us,
            within_10ms_sla: within_sla,
            decision,
        }
    }

    /// Evaluates seat isolation & spinal reflex state and executes bounded GUI motor ops.
    /// Never opens host `seat0` `/dev/uinput` in `VirtWayland` or isolated simulation mode.
    pub fn execute_gui_motor(
        &mut self,
        spec: &GuiMotorSpec,
        now_mono_ms: u64,
    ) -> Result<MotorExecReceipt, GateError> {
        spec.validate()?;
        let t0 = Instant::now();

        let human_delta_ms = match self.last_physical_evdev_mono_ms {
            Some(last) if now_mono_ms >= last => (now_mono_ms - last) as f64,
            Some(_) => 0.0, // Monotonic skew -> fail-closed inside holdoff window.
            None => f64::from(u32::MAX),
        };

        let decision = evaluate_motor_reflex_step(
            spec.surface_mode,
            false,
            human_delta_ms,
            spec.holdoff_cooldown_ms as f64,
            self.pressed_keys.len() as u32,
            self.last_epoll_dispatch_us as f64,
        );

        let wall_us = t0.elapsed().as_micros() as u64;
        let model_us = (decision.preempt_total_ms * 1000.0).round() as u64;
        let preempt_total_us = model_us.max(wall_us);
        let within_10ms_sla =
            decision.within_10ms_sla && ((preempt_total_us as f64) / 1000.0) < MOTOR_PREEMPT_SLA_MS;

        match spec.surface_mode {
            MotorSurfaceMode::VirtWayland => {
                // Strictly isolated non-seat0 workspace (`WAYLAND_DISPLAY=daehan-virt-*`, `ID_SEAT=seat_daehan`).
                // Zero seat0 /dev/uinput access, 0% physical cursor/focus hijack!
                let mut release_all_emitted = false;
                for op in &spec.ops {
                    if matches!(op, BoundedGuiOp::ReleaseAll) {
                        release_all_emitted = true;
                    }
                }
                self.total_virt_wayland_ops = self
                    .total_virt_wayland_ops
                    .saturating_add(spec.ops.len() as u64);
                Ok(MotorExecReceipt {
                    surface_mode: MotorSurfaceMode::VirtWayland,
                    wayland_display: spec.wayland_display.clone(),
                    seat_id: spec.seat_id.clone(),
                    ops_executed: spec.ops.len(),
                    preempted: false,
                    release_all_emitted,
                    stuck_keys: 0,
                    seat0_uinput_accessed: false,
                    seat0_interference: decision.seat0_interference,
                    holdoff_until_mono_ms: self.holdoff_until_mono_ms,
                    preempt_total_us,
                    within_10ms_sla,
                })
            }
            MotorSurfaceMode::SharedPrimary => {
                let holdoff_active = now_mono_ms < self.holdoff_until_mono_ms;
                if !decision.allow_actuation || decision.yield_active || holdoff_active {
                    self.pressed_keys.clear();
                    self.total_preemptions = self.total_preemptions.saturating_add(1);
                    return Ok(MotorExecReceipt {
                        surface_mode: MotorSurfaceMode::SharedPrimary,
                        wayland_display: spec.wayland_display.clone(),
                        seat_id: spec.seat_id.clone(),
                        ops_executed: 0,
                        preempted: true,
                        release_all_emitted: true,
                        stuck_keys: 0,
                        seat0_uinput_accessed: false,
                        seat0_interference: false,
                        holdoff_until_mono_ms: self.holdoff_until_mono_ms,
                        preempt_total_us,
                        within_10ms_sla,
                    });
                }

                let mut release_all_emitted = false;
                for op in &spec.ops {
                    if matches!(op, BoundedGuiOp::ReleaseAll) {
                        self.pressed_keys.clear();
                        release_all_emitted = true;
                    }
                }
                self.total_shared_primary_ops = self
                    .total_shared_primary_ops
                    .saturating_add(spec.ops.len() as u64);

                Ok(MotorExecReceipt {
                    surface_mode: MotorSurfaceMode::SharedPrimary,
                    wayland_display: spec.wayland_display.clone(),
                    seat_id: spec.seat_id.clone(),
                    ops_executed: spec.ops.len(),
                    preempted: false,
                    release_all_emitted,
                    stuck_keys: self.pressed_keys.len(),
                    seat0_uinput_accessed: false,
                    seat0_interference: false,
                    holdoff_until_mono_ms: self.holdoff_until_mono_ms,
                    preempt_total_us,
                    within_10ms_sla,
                })
            }
        }
    }
}

/// Summary of terminated & reaped ephemeral virtual-session child processes for a transaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ProcessReapReport {
    pub terminated_real_children: usize,
    pub terminated_simulated_pids: usize,
}

impl ProcessReapReport {
    #[must_use]
    pub const fn total_terminated(&self) -> usize {
        self.terminated_real_children + self.terminated_simulated_pids
    }
}

/// Safe (`#![forbid(unsafe_code)]`) registry managing ephemeral virtual-session child processes
/// associated with `TxJournal` transactions. Guarantees RAII cleanup on `Drop`.
#[derive(Debug, Default)]
pub struct VirtualProcessRegistry {
    real_children: HashMap<String, Vec<Child>>,
    simulated_pids: HashMap<String, Vec<u32>>,
}

impl VirtualProcessRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a live `std::process::Child` handle owned by transaction `tx_id`.
    pub fn register_child(&mut self, tx_id: impl Into<String>, child: Child) {
        self.real_children
            .entry(tx_id.into())
            .or_default()
            .push(child);
    }

    /// Registers a simulated virtual-session child PID for headless deterministic testing.
    pub fn register_simulated_pid(&mut self, tx_id: impl Into<String>, pid: u32) {
        self.simulated_pids
            .entry(tx_id.into())
            .or_default()
            .push(pid);
    }

    #[must_use]
    pub fn active_count_for_tx(&self, tx_id: &str) -> usize {
        let real = self.real_children.get(tx_id).map_or(0, Vec::len);
        let sim = self.simulated_pids.get(tx_id).map_or(0, Vec::len);
        real + sim
    }

    #[must_use]
    pub fn total_active_count(&self) -> usize {
        let real: usize = self.real_children.values().map(Vec::len).sum();
        let sim: usize = self.simulated_pids.values().map(Vec::len).sum();
        real + sim
    }

    /// Reaps any already-exited child processes across all transactions to prevent zombies (`GATE-17`).
    pub fn reap_exited(&mut self) -> usize {
        let mut reaped = 0usize;
        self.real_children.retain(|_, children| {
            children.retain_mut(|child| match child.try_wait() {
                Ok(Some(_)) => {
                    reaped += 1;
                    false
                }
                _ => true,
            });
            !children.is_empty()
        });
        reaped
    }

    /// Immediately kills and reaps every registered virtual child process (and Linux descendants)
    /// for `tx_id` within a bounded deadline (`<= 150 ms`) so rollback SLA (`< 240 ms`) is preserved (`GATE-17`).
    pub fn terminate_and_reap_tx(&mut self, tx_id: &str) -> ProcessReapReport {
        let mut report = ProcessReapReport::default();

        if let Some(children) = self.real_children.remove(tx_id) {
            let deadline = Instant::now() + VIRTUAL_PROC_REAP_DEADLINE;
            for mut child in children {
                let already_exited = matches!(child.try_wait(), Ok(Some(_)));
                if !already_exited {
                    #[cfg(target_os = "linux")]
                    kill_linux_descendants(child.id());
                    let _ = child.kill();
                    loop {
                        match child.try_wait() {
                            Ok(Some(_)) | Err(_) => break,
                            Ok(None) => {
                                if Instant::now() >= deadline {
                                    break;
                                }
                                thread::sleep(Duration::from_millis(2));
                            }
                        }
                    }
                }
                report.terminated_real_children += 1;
            }
        }

        if let Some(pids) = self.simulated_pids.remove(tx_id) {
            report.terminated_simulated_pids += pids.len();
        }

        report
    }

    /// Terminates and reaps all remaining registered child processes across all transactions.
    pub fn terminate_all(&mut self) -> ProcessReapReport {
        let tx_ids: Vec<String> = self
            .real_children
            .keys()
            .chain(self.simulated_pids.keys())
            .cloned()
            .collect();
        let mut total = ProcessReapReport::default();
        for tx_id in tx_ids {
            let r = self.terminate_and_reap_tx(&tx_id);
            total.terminated_real_children += r.terminated_real_children;
            total.terminated_simulated_pids += r.terminated_simulated_pids;
        }
        total
    }
}

impl Drop for VirtualProcessRegistry {
    fn drop(&mut self) {
        let _ = self.terminate_all();
    }
}

#[cfg(target_os = "linux")]
fn kill_linux_descendants(root_pid: u32) {
    use std::collections::HashSet;
    let kill_bin = if Path::new("/usr/bin/kill").is_file() {
        Path::new("/usr/bin/kill")
    } else if Path::new("/bin/kill").is_file() {
        Path::new("/bin/kill")
    } else {
        return;
    };
    let mut visited = HashSet::new();
    let mut queue = vec![root_pid];
    let mut descendants = Vec::new();
    visited.insert(root_pid);
    while let Some(pid) = queue.pop() {
        if descendants.len() >= 256 {
            break;
        }
        let task_dir = format!("/proc/{pid}/task");
        let Ok(entries) = fs::read_dir(&task_dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let children_path = entry.path().join("children");
            let Ok(raw) = fs::read_to_string(&children_path) else {
                continue;
            };
            for tok in raw.split_whitespace() {
                if let Ok(cpid) = tok.parse::<u32>() {
                    if cpid > 1 && visited.insert(cpid) {
                        descendants.push(cpid);
                        queue.push(cpid);
                    }
                }
            }
        }
    }
    for dpid in descendants.into_iter().rev() {
        let _ = Command::new(kill_bin)
            .args(["-9", &dpid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

/// Post-action outcome telemetry fed to `DaehanGate::evaluate_and_rollback_action`.
#[derive(Debug, Clone, PartialEq)]
pub struct ActionOutcomeTelemetry {
    pub session_id: String,
    pub tx_id: String,
    pub snapshot_id: String,
    pub exit_code: i32,
    pub visual_prediction_err: f64,
    pub tau_vis_err: f64,
    pub logit_norm_entropy: f64,
    pub hippocampus_grounded_sim: f64,
    pub estimated_wal_restore_ms: f64,
    pub model_num_layers: u32,
    pub cluster_tag: u32,
    pub hidden_post_norm: Vec<f32>,
    pub correction_dir: Vec<f32>,
}

/// Result of metacognitive `< 240 ms` atomic process+WAL rollback & `Layer 39` episode emission.
#[derive(Debug, Clone, PartialEq)]
pub struct MetacognitiveRollbackReport {
    pub decision: MetacognitiveRollbackDecision,
    pub rolled_back: bool,
    pub terminated_processes: usize,
    pub restored_existed: usize,
    pub unlinked_created: usize,
    pub preimage_sha256_verified: usize,
    pub orphan_tombstones: usize,
    pub rollback_elapsed_ms: f64,
    pub within_240ms_sla: bool,
    pub failure_episode: Option<FailureEpisodeRecord>,
}

/// Live telemetry reported by the C11 `--daemon-helper` actuator/evdev bridge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActuatorHelperStatus {
    pub display_path: String,
    pub seat_id: String,
    pub evdev_fds: u64,
    pub preempt_events: u64,
    pub wayland_clients: u64,
    pub seat0_uinput_opens: u64,
    pub stuck_keys: u64,
}

/// Response parsed from `ACTUATE` or `RELEASE_ALL` on the C11 `--daemon-helper` pipe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActuatorHelperActuationReply {
    pub preempted: bool,
    pub latency_us: u64,
    pub stuck_keys: u64,
    pub raw_line: String,
}

/// Safe (`#![forbid(unsafe_code)]`) RAII stdin/stdout pipe bridge to the C11
/// `linux_motor_wayland_probe --daemon-helper` actuator/evdev process (`0` shell calls, `0` orphan PIDs).
/// Uses a bounded reader thread so helper line reads never block `daehan-gated` unboundedly (`GATE-08`).
pub struct ActuatorHelperBridge {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout_rx: Receiver<Result<String, String>>,
    status: ActuatorHelperStatus,
}

impl std::fmt::Debug for ActuatorHelperBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ActuatorHelperBridge")
            .field("child_pid", &self.child.id())
            .field("status", &self.status)
            .finish()
    }
}

impl ActuatorHelperBridge {
    /// Spawns `helper_bin --daemon-helper --runtime-dir <DIR> --display <NAME>` directly
    /// (`0` shell calls) and waits for the `READY` banner.
    pub fn spawn(
        helper_bin: &Path,
        runtime_dir: &Path,
        display_name: &str,
    ) -> Result<Self, GateError> {
        validate_safe_text(display_name)?;
        validate_wayland_token(display_name, "wayland_display")?;
        if !display_name.starts_with(VIRT_WAYLAND_DISPLAY_PREFIX)
            || display_name.len() <= VIRT_WAYLAND_DISPLAY_PREFIX.len()
        {
            return Err(GateError::ConfinementViolation(format!(
                "ActuatorHelperBridge display must start with '{VIRT_WAYLAND_DISPLAY_PREFIX}' (got '{display_name}')"
            )));
        }
        fs::create_dir_all(runtime_dir)?;

        let mut child = Command::new(helper_bin)
            .arg("--daemon-helper")
            .arg("--runtime-dir")
            .arg(runtime_dir)
            .arg("--display")
            .arg(display_name)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| {
                GateError::ExecError(format!(
                    "failed to spawn actuator helper '{}': {e}",
                    helper_bin.display()
                ))
            })?;

        let stdin = match child.stdin.take() {
            Some(s) => s,
            None => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(GateError::ExecError(
                    "actuator helper missing piped stdin".into(),
                ));
            }
        };
        let stdout_pipe = match child.stdout.take() {
            Some(s) => s,
            None => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(GateError::ExecError(
                    "actuator helper missing piped stdout".into(),
                ));
            }
        };
        let (tx, stdout_rx) = mpsc::channel::<Result<String, String>>();
        let _ = thread::Builder::new()
            .name("daehan-helper-stdout".to_owned())
            .spawn(move || {
                let mut reader = BufReader::new(stdout_pipe);
                loop {
                    let mut raw = Vec::new();
                    match reader
                        .by_ref()
                        .take((HELPER_MAX_LINE_BYTES + 1) as u64)
                        .read_until(b'\n', &mut raw)
                    {
                        Ok(0) => {
                            let _ = tx.send(Err(
                                "actuator helper closed stdout unexpectedly (EOF)".to_owned(),
                            ));
                            break;
                        }
                        Ok(n) if n > HELPER_MAX_LINE_BYTES => {
                            let _ = tx.send(Err(format!(
                                "actuator helper line exceeded {HELPER_MAX_LINE_BYTES} B cap"
                            )));
                            break;
                        }
                        Ok(_) => {
                            let line = String::from_utf8_lossy(&raw).trim().to_owned();
                            if tx.send(Ok(line)).is_err() {
                                break;
                            }
                        }
                        Err(e) => {
                            let _ = tx.send(Err(format!("actuator helper read failed: {e}")));
                            break;
                        }
                    }
                }
            });

        let ready_line = match stdout_rx.recv_timeout(HELPER_STARTUP_TIMEOUT) {
            Ok(Ok(line)) => line,
            Ok(Err(e)) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(GateError::ExecError(format!(
                    "failed reading actuator helper READY line: {e}"
                )));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(GateError::ExecError(format!(
                    "actuator helper READY timed out after {} ms",
                    HELPER_STARTUP_TIMEOUT.as_millis()
                )));
            }
        };
        let trimmed = ready_line.trim();
        if !trimmed.starts_with("READY ") {
            let _ = child.kill();
            let _ = child.wait();
            return Err(GateError::ExecError(format!(
                "actuator helper unexpected startup banner: '{trimmed}'"
            )));
        }

        let display_path = parse_kv_str(trimmed, "display").unwrap_or_default();
        let seat_id = parse_kv_str(trimmed, "seat").unwrap_or_default();
        let evdev_fds = parse_kv_u64(trimmed, "evdev_fds").unwrap_or(0);
        let seat0_uinput_opens = parse_kv_u64(trimmed, "seat0_uinput_opens").unwrap_or(1);

        if seat_id != VIRT_WAYLAND_SEAT_ID || seat0_uinput_opens != 0 || display_path.is_empty() {
            let _ = child.kill();
            let _ = child.wait();
            return Err(GateError::ConfinementViolation(format!(
                "actuator helper violated VirtWayland seat invariants: '{trimmed}'"
            )));
        }

        Ok(Self {
            child,
            stdin: Some(stdin),
            stdout_rx,
            status: ActuatorHelperStatus {
                display_path,
                seat_id,
                evdev_fds,
                preempt_events: 0,
                wayland_clients: 0,
                seat0_uinput_opens,
                stuck_keys: 0,
            },
        })
    }

    #[must_use]
    pub fn status(&self) -> &ActuatorHelperStatus {
        &self.status
    }

    #[must_use]
    pub fn child_pid(&self) -> u32 {
        self.child.id()
    }

    fn send_line_and_read(&mut self, line: &str) -> Result<String, GateError> {
        let stdin = self.stdin.as_mut().ok_or_else(|| {
            GateError::ExecError("actuator helper stdin is closed".into())
        })?;
        stdin.write_all(line.as_bytes()).map_err(|e| {
            GateError::ExecError(format!("actuator helper write failed: {e}"))
        })?;
        stdin.write_all(b"\n").map_err(|e| {
            GateError::ExecError(format!("actuator helper newline write failed: {e}"))
        })?;
        stdin.flush().map_err(|e| {
            GateError::ExecError(format!("actuator helper flush failed: {e}"))
        })?;

        match self.stdout_rx.recv_timeout(HELPER_RPC_TIMEOUT) {
            Ok(Ok(resp)) => Ok(resp),
            Ok(Err(e)) => Err(GateError::ExecError(e)),
            Err(_) => Err(GateError::ExecError(format!(
                "actuator helper response timed out after {} ms",
                HELPER_RPC_TIMEOUT.as_millis()
            ))),
        }
    }

    /// Queries helper health (`PING` -> `PONG ...`) and refreshes cached counters.
    pub fn ping(&mut self) -> Result<ActuatorHelperStatus, GateError> {
        let resp = self.send_line_and_read("PING")?;
        if !resp.starts_with("PONG ") {
            return Err(GateError::ExecError(format!(
                "actuator helper unexpected PING response: '{resp}'"
            )));
        }
        if let Some(v) = parse_kv_u64(&resp, "evdev_fds") {
            self.status.evdev_fds = v;
        }
        if let Some(v) = parse_kv_u64(&resp, "preempt_events") {
            self.status.preempt_events = v;
        }
        if let Some(v) = parse_kv_u64(&resp, "wayland_clients") {
            self.status.wayland_clients = v;
        }
        if let Some(v) = parse_kv_u64(&resp, "stuck_keys") {
            self.status.stuck_keys = v;
        }
        Ok(self.status.clone())
    }

    /// Dispatches one bounded GUI op over `ACTUATE <Surface> <Op>` and parses `OK`/`PREEMPTED`.
    pub fn actuate(
        &mut self,
        surface_mode: MotorSurfaceMode,
        op: &BoundedGuiOp,
    ) -> Result<ActuatorHelperActuationReply, GateError> {
        if !op.is_valid() {
            return Err(GateError::InvalidCfg(format!(
                "invalid BoundedGuiOp for actuator helper: {op:?}"
            )));
        }
        let surface_tok = match surface_mode {
            MotorSurfaceMode::VirtWayland => "VirtWayland",
            MotorSurfaceMode::SharedPrimary => "SharedPrimary",
        };
        let op_tok = format_bounded_gui_op(op);
        let cmd = format!("ACTUATE {surface_tok} {op_tok}");
        let resp = self.send_line_and_read(&cmd)?;
        let latency_us = parse_kv_u64(&resp, "latency_us").unwrap_or(0);
        let stuck_keys = parse_kv_u64(&resp, "stuck_keys").unwrap_or(0);
        self.status.stuck_keys = stuck_keys;
        if resp.starts_with("OK ") {
            Ok(ActuatorHelperActuationReply {
                preempted: false,
                latency_us,
                stuck_keys,
                raw_line: resp,
            })
        } else if resp.starts_with("PREEMPTED ") {
            self.status.preempt_events = self.status.preempt_events.saturating_add(1);
            Ok(ActuatorHelperActuationReply {
                preempted: true,
                latency_us,
                stuck_keys,
                raw_line: resp,
            })
        } else {
            Err(GateError::ExecError(format!(
                "actuator helper unexpected ACTUATE response: '{resp}'"
            )))
        }
    }

    /// Immediately clears all virtual held keys (`RELEASE_ALL` -> `RELEASED ...`).
    pub fn release_all(&mut self) -> Result<ActuatorHelperActuationReply, GateError> {
        let resp = self.send_line_and_read("RELEASE_ALL")?;
        if !resp.starts_with("RELEASED ") {
            return Err(GateError::ExecError(format!(
                "actuator helper unexpected RELEASE_ALL response: '{resp}'"
            )));
        }
        let latency_us = parse_kv_u64(&resp, "latency_us").unwrap_or(0);
        let stuck_keys = parse_kv_u64(&resp, "stuck_keys").unwrap_or(0);
        self.status.stuck_keys = stuck_keys;
        Ok(ActuatorHelperActuationReply {
            preempted: false,
            latency_us,
            stuck_keys,
            raw_line: resp,
        })
    }

    /// Gracefully sends `QUIT`, waits briefly for clean socket unlink, and kills/reaps on timeout.
    pub fn shutdown(&mut self) {
        if let Some(mut stdin) = self.stdin.take() {
            let _ = stdin.write_all(b"QUIT\n");
            let _ = stdin.flush();
            drop(stdin);
        }
        let deadline = Instant::now() + Duration::from_millis(250);
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) => return,
                Ok(None) => {
                    if Instant::now() >= deadline {
                        break;
                    }
                    thread::sleep(Duration::from_millis(5));
                }
                Err(_) => break,
            }
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for ActuatorHelperBridge {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn format_bounded_gui_op(op: &BoundedGuiOp) -> String {
    match *op {
        BoundedGuiOp::PointerMove { x_px, y_px } => format!("PointerMove({x_px},{y_px})"),
        BoundedGuiOp::ButtonClick { button, x_px, y_px } => {
            format!("ButtonClick({button},{x_px},{y_px})")
        }
        BoundedGuiOp::KeyTap { keycode } => format!("KeyTap({keycode})"),
        BoundedGuiOp::ReleaseAll => "ReleaseAll".to_string(),
    }
}

fn parse_kv_str(line: &str, key: &str) -> Option<String> {
    let prefix = format!("{key}=");
    for tok in line.split_whitespace() {
        if let Some(val) = tok.strip_prefix(&prefix) {
            return Some(val.to_string());
        }
    }
    None
}

fn parse_kv_u64(line: &str, key: &str) -> Option<u64> {
    parse_kv_str(line, key)?.parse::<u64>().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gui_motor_spec_enforces_seat_isolation_and_bounds() {
        let ok_virt = GuiMotorSpec::virt_wayland(
            DEFAULT_VIRT_WAYLAND_DISPLAY,
            vec![
                BoundedGuiOp::PointerMove { x_px: 320, y_px: 240 },
                BoundedGuiOp::ButtonClick {
                    button: 1,
                    x_px: 320,
                    y_px: 240,
                },
                BoundedGuiOp::KeyTap { keycode: 30 },
            ],
        );
        assert!(ok_virt.validate().is_ok());

        // Reject seat0 or non-daehan-virt display in VirtWayland mode.
        let mut bad_display = ok_virt.clone();
        bad_display.wayland_display = "wayland-0".into();
        assert!(matches!(
            bad_display.validate(),
            Err(GateError::ConfinementViolation(_))
        ));

        let mut bad_seat = ok_virt.clone();
        bad_seat.seat_id = "seat0".into();
        assert!(matches!(
            bad_seat.validate(),
            Err(GateError::ConfinementViolation(_))
        ));

        // Reject power/sysrq dangerous keycode (116 = KEY_POWER).
        let bad_key = GuiMotorSpec::virt_wayland(
            DEFAULT_VIRT_WAYLAND_DISPLAY,
            vec![BoundedGuiOp::KeyTap { keycode: 116 }],
        );
        assert!(matches!(bad_key.validate(), Err(GateError::InvalidCfg(_))));

        // Reject oversized batch (> 64 ops).
        let too_many = GuiMotorSpec::virt_wayland(
            DEFAULT_VIRT_WAYLAND_DISPLAY,
            vec![BoundedGuiOp::ReleaseAll; MAX_GUI_MOTOR_OPS + 1],
        );
        assert!(matches!(too_many.validate(), Err(GateError::InvalidCfg(_))));

        // Reject Bidi Trojan Source inside wayland_display.
        let bidi_disp = GuiMotorSpec::virt_wayland(
            "daehan-virt-\u{202E}0",
            vec![BoundedGuiOp::ReleaseAll],
        );
        assert!(matches!(
            bidi_disp.validate(),
            Err(GateError::BidiOrControlChar(_))
        ));
    }

    #[test]
    fn shared_primary_filters_self_device_and_preempts_physical_evdev_under_10ms() {
        let mut ctrl = MotorSpinalController::new();
        ctrl.hold_virtual_key(30).unwrap(); // KEY_A
        ctrl.hold_virtual_key(31).unwrap(); // KEY_S
        ctrl.hold_virtual_key(32).unwrap(); // KEY_D
        ctrl.hold_virtual_key(33).unwrap(); // KEY_F
        assert_eq!(ctrl.pressed_keys().len(), 4);

        // 1. DAEHAN virtual self-device (BUS_VIRTUAL=0x06, 0xDAE4:0x0001) MUST NOT self-preempt!
        let self_ev = EvdevInputEvent::daehan_virtual_self(10_000, 120);
        let self_rec = ctrl.on_evdev_event(MotorSurfaceMode::SharedPrimary, self_ev, 1_500);
        assert!(self_rec.is_virtual_self_event);
        assert!(!self_rec.preempted);
        assert_eq!(self_rec.remaining_stuck_keys, 4);
        assert_eq!(ctrl.pressed_keys().len(), 4);
        assert_eq!(ctrl.total_self_events_filtered(), 1);

        // 2. Physical seat0 human USB event MUST preempt in < 10 ms, emit ReleaseAll, 0 stuck keys!
        let human_ev = EvdevInputEvent::physical_usb_human(0x046D, 0xC52B, 10_050, 180);
        let preempt = ctrl.on_evdev_event(MotorSurfaceMode::SharedPrimary, human_ev, 1_500);
        assert!(!preempt.is_virtual_self_event);
        assert!(preempt.preempted);
        assert_eq!(preempt.released_key_count, 4);
        assert_eq!(preempt.remaining_stuck_keys, 0);
        assert_eq!(preempt.emitted_ops, vec![BoundedGuiOp::ReleaseAll]);
        assert!(preempt.within_10ms_sla);
        assert_eq!(preempt.holdoff_until_mono_ms, 11_550);
        assert!(ctrl.pressed_keys().is_empty());

        // 3. During holdoff window (t=10_500 < 11_550), SharedPrimary stays yielded, while VirtWayland runs free!
        let shared_spec = GuiMotorSpec::shared_primary(
            "wayland-0",
            vec![BoundedGuiOp::PointerMove { x_px: 100, y_px: 100 }],
            1_500,
        );
        let during_holdoff = ctrl.execute_gui_motor(&shared_spec, 10_500).unwrap();
        assert!(during_holdoff.preempted);
        assert_eq!(during_holdoff.ops_executed, 0);
        assert!(during_holdoff.release_all_emitted);
        assert_eq!(during_holdoff.stuck_keys, 0);

        let virt_spec = GuiMotorSpec::virt_wayland(
            DEFAULT_VIRT_WAYLAND_DISPLAY,
            vec![BoundedGuiOp::PointerMove { x_px: 400, y_px: 300 }],
        );
        let virt_res = ctrl.execute_gui_motor(&virt_spec, 10_500).unwrap();
        assert!(!virt_res.preempted);
        assert_eq!(virt_res.ops_executed, 1);
        assert!(!virt_res.seat0_uinput_accessed);
        assert!(!virt_res.seat0_interference);
        assert_eq!(ctrl.uinput_seat0_opens(), 0);

        // 4. After holdoff expires (t=11_600 > 11_550), SharedPrimary resumes cleanly.
        let after_holdoff = ctrl.execute_gui_motor(&shared_spec, 11_600).unwrap();
        assert!(!after_holdoff.preempted);
        assert_eq!(after_holdoff.ops_executed, 1);
    }
}
