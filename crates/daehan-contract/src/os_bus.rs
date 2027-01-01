// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure-Rust OS Bus contracts for parallel isolated workspaces (`1..=8`), concurrent
//! multi-workspace input dispatch, port scanning/allocation/proxying, and OS surface
//! discovery (`0` unsafe, `0` OS I/O).

/// Maximum number of concurrent isolated parallel workspaces (`daehan-virt-1..=8`).
pub const MAX_PARALLEL_WORKSPACES: usize = 8;

/// Canonical non-`seat0` virtual seat identifier for parallel agent workspaces.
pub const DAEHAN_PARALLEL_SEAT_ID: &str = "seat_daehan";

/// Prefix for isolated virtual Wayland displays (`daehan-virt-1..=8`).
pub const DAEHAN_PARALLEL_DISPLAY_PREFIX: &str = "daehan-virt-";

/// Validated parallel workspace identifier in `1..=MAX_PARALLEL_WORKSPACES`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ParallelWorkspaceId(pub u8);

impl ParallelWorkspaceId {
    #[must_use]
    pub const fn new(id: u8) -> Option<Self> {
        if id >= 1 && (id as usize) <= MAX_PARALLEL_WORKSPACES {
            Some(Self(id))
        } else {
            None
        }
    }

    #[must_use]
    pub const fn get(self) -> u8 {
        self.0
    }

    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.0 >= 1 && (self.0 as usize) <= MAX_PARALLEL_WORKSPACES
    }

    #[must_use]
    pub fn default_wayland_display(self) -> String {
        format!("{DAEHAN_PARALLEL_DISPLAY_PREFIX}{}", self.0)
    }
}

/// Execution backend kind for an isolated parallel workspace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WorkspaceBackendKind {
    /// Cross-platform direct binary spawn with piped stdin/stdout (`0` shell calls).
    PipedInteractive,
    /// Linux POSIX pseudo-terminal (`openpty`) via bounded C11 helper.
    Pty,
    /// Linux headless Wayland compositor session (`WAYLAND_DISPLAY=daehan-virt-N`).
    HeadlessWayland,
}

impl WorkspaceBackendKind {
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::PipedInteractive => 0,
            Self::Pty => 1,
            Self::HeadlessWayland => 2,
        }
    }

    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::PipedInteractive),
            1 => Some(Self::Pty),
            2 => Some(Self::HeadlessWayland),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PipedInteractive => "piped_interactive",
            Self::Pty => "pty",
            Self::HeadlessWayland => "headless_wayland",
        }
    }

    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "piped_interactive" | "piped" => Some(Self::PipedInteractive),
            "pty" => Some(Self::Pty),
            "headless_wayland" | "wayland" => Some(Self::HeadlessWayland),
            _ => None,
        }
    }
}

/// Specification for spawning an isolated parallel workspace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParallelWorkspaceSpec {
    pub id: ParallelWorkspaceId,
    pub label: String,
    pub backend: WorkspaceBackendKind,
    pub program: String,
    pub args: Vec<String>,
    pub env_pairs: Vec<(String, String)>,
    pub wayland_display: Option<String>,
}

/// Runtime status snapshot of an active parallel workspace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParallelWorkspaceStatus {
    pub id: ParallelWorkspaceId,
    pub label: String,
    pub backend: WorkspaceBackendKind,
    pub wayland_display: String,
    pub seat_id: String,
    pub pid: u32,
    pub alive: bool,
    pub seat0_isolated: bool,
    pub inputs_dispatched: u64,
    pub last_output_preview: String,
}

/// Atomic input operation dispatched to a target parallel workspace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParallelInputOp {
    SendLine { text: String },
    SendBytes { data_hex: String },
    KeyChord { keys: Vec<String> },
    WaitRead { timeout_ms: u64 },
}

/// Batch of concurrent operations dispatched across one or more parallel workspaces.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParallelInputBatch {
    pub ops: Vec<(ParallelWorkspaceId, ParallelInputOp)>,
    pub seat0_human_active: bool,
}

/// Per-operation execution result returned by [`ParallelInputBatch`] dispatch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParallelInputResult {
    pub workspace_id: ParallelWorkspaceId,
    pub ok: bool,
    pub output: String,
    pub error: Option<String>,
    pub elapsed_us: u64,
}

/// Live or managed network port entry reported by `OsPortController::scan_ports`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OsPortEntry {
    pub proto: String,
    pub local_addr: String,
    pub local_port: u16,
    pub state: String,
    pub pid: Option<u32>,
    pub managed_by_daehan: bool,
}

/// Request to reserve a free localhost port (with automatic conflict avoidance).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OsPortAllocRequest {
    pub preferred_port: Option<u16>,
    pub label: String,
}

/// Result of a localhost free-port allocation request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OsPortAllocResult {
    pub allocated_port: u16,
    pub preferred_port: Option<u16>,
    pub conflict_avoided: bool,
    pub label: String,
}

/// Request to launch a managed localhost TCP forwarding proxy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OsPortProxyRequest {
    pub listen_port: Option<u16>,
    pub target_port: u16,
    pub label: String,
}

/// Structured OS application/bus surface discovered without MCP or visual scraping.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OsAppSurface {
    pub id: String,
    pub kind: String,
    pub title: String,
    pub wayland_display: Option<String>,
    pub pid: Option<u32>,
    pub affordances: Vec<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_workspace_id_bounds_and_backend_parse() {
        assert_eq!(ParallelWorkspaceId::new(0), None);
        assert_eq!(ParallelWorkspaceId::new(9), None);
        let ws1 = ParallelWorkspaceId::new(1).unwrap();
        let ws8 = ParallelWorkspaceId::new(8).unwrap();
        assert!(ws1.is_valid());
        assert!(ws8.is_valid());
        assert_eq!(ws1.default_wayland_display(), "daehan-virt-1");
        assert_eq!(ws8.default_wayland_display(), "daehan-virt-8");
        for kind in [
            WorkspaceBackendKind::PipedInteractive,
            WorkspaceBackendKind::Pty,
            WorkspaceBackendKind::HeadlessWayland,
        ] {
            assert_eq!(WorkspaceBackendKind::parse_str(kind.as_str()), Some(kind));
            assert_eq!(WorkspaceBackendKind::from_u8(kind.as_u8()), Some(kind));
        }
    }
}
