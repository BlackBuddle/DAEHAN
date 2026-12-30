// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Manual-`@cli`-only confined subscription CLI bridge (`U3-4`, `docs/INVARIANTS.md` Clause 20):
//! - Disabled by default (`enabled: false`), requiring explicit `--ack-user-tos` enablement.
//! - Unattended / daemon / `ReActLoopGuard` / cascade auto-escalation is STRICTLY FORBIDDEN
//!   (always returns `HTTP 403` / [`EgressVerdict::DenyManualCliOnly`]).
//! - Enforces all six confinement controls:
//!   1. Fresh empty `0700` per-turn temporary `cwd` (deleted on `Drop`, `0` host `CLAUDE.md`/`.mcp.json`).
//!   2. Isolated `0700` `HOME` & `XDG_CONFIG_HOME` sandbox profile (`0` host MCP/hooks).
//!   3. Prompt delivered strictly via `stdin` (`0` prompt bytes in `argv`).
//!   4. Spawns strictly through `daehan-gated` `IpcGateOp::SpawnConfinedReadOnlyCli` Landlock confinement.
//!   5. Startup verification of per-vendor tool/MCP-disable flags (auto-disables fail-closed on error).
//!   6. Generalized `redact_secrets()` scrubbing + `max_concurrent_cli = 2` + RAII timeout kill guard.

use std::fmt;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use daehan_contract::{
    EgressVerdict, ProviderKind, ProviderOrigin, SpawnConfinedReadOnlyCliPayload,
    SpawnConfinedReadOnlyCliResult,
};
use daehan_core::redact_secrets;
use daehan_gate::GateSocketClient;

/// Hard cap on simultaneous confined `@cli` subprocesses (`spec.md` §4.2.6).
pub const MAX_CONCURRENT_CLI_PROCS: usize = 2;
/// Default TTFB timeout (`15 s`) for confined `@cli` turns.
pub const DEFAULT_CLI_TTFB_TIMEOUT_MS: u64 = 15_000;
/// Default turn timeout (`120 s`) for confined `@cli` turns.
pub const DEFAULT_CLI_TURN_TIMEOUT_MS: u64 = 120_000;

/// Explicit user-intent context required to invoke [`SubscriptionCliBridge`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CliInvocationContext {
    pub is_interactive_user_opt_in: bool,
    pub explicit_cli_prefix: bool,
    pub is_unattended_background: bool,
    pub react_loop_auto_escalation: bool,
}

impl CliInvocationContext {
    #[must_use]
    pub const fn interactive_manual_opt_in() -> Self {
        Self {
            is_interactive_user_opt_in: true,
            explicit_cli_prefix: true,
            is_unattended_background: false,
            react_loop_auto_escalation: false,
        }
    }

    #[must_use]
    pub const fn unattended_background() -> Self {
        Self {
            is_interactive_user_opt_in: false,
            explicit_cli_prefix: false,
            is_unattended_background: true,
            react_loop_auto_escalation: false,
        }
    }

    #[must_use]
    pub const fn is_permitted_manual_cli(&self) -> bool {
        self.is_interactive_user_opt_in
            && self.explicit_cli_prefix
            && !self.is_unattended_background
            && !self.react_loop_auto_escalation
    }
}

/// Fail-closed error returned by [`SubscriptionCliBridge`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliBridgeError {
    DeniedManualCliOnly {
        http_status: u16,
        verdict: EgressVerdict,
        reason: String,
    },
    BridgeDisabled(String),
    ConcurrencyLimitReached,
    ConfinementRejected(String),
    ExecutionFailed(String),
}

impl fmt::Display for CliBridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DeniedManualCliOnly { reason, .. } => {
                write!(f, "manual @cli opt-in required (HTTP 403): {reason}")
            }
            Self::BridgeDisabled(msg) => write!(f, "subscription CLI bridge disabled: {msg}"),
            Self::ConcurrencyLimitReached => write!(
                f,
                "max concurrent @cli processes ({MAX_CONCURRENT_CLI_PROCS}) reached"
            ),
            Self::ConfinementRejected(msg) => write!(f, "CLI confinement rejected: {msg}"),
            Self::ExecutionFailed(msg) => write!(f, "confined CLI execution failed: {msg}"),
        }
    }
}

impl std::error::Error for CliBridgeError {}

/// Verified outcome of a single confined manual `@cli` turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfinedCliTurnOutput {
    pub provider_kind: ProviderKind,
    pub origin: ProviderOrigin,
    pub result: SpawnConfinedReadOnlyCliResult,
    pub isolated_home_dir: PathBuf,
    pub empty_cwd_was_cleaned: bool,
}

/// Configuration for a single vendor [`SubscriptionCliBridge`].
#[derive(Debug, Clone)]
pub struct SubscriptionCliConfig {
    pub provider_kind: ProviderKind,
    pub resolved_binary_path: PathBuf,
    pub cli_sandbox_root: PathBuf,
    pub gate_agent_sock: Option<PathBuf>,
    pub enabled: bool,
    pub user_tos_acknowledged: bool,
    pub fixed_flags_override: Option<Vec<String>>,
    pub ttfb_timeout_ms: u64,
    pub turn_timeout_ms: u64,
}

impl SubscriptionCliConfig {
    /// Disabled-by-default constructor (`enabled: false`, `user_tos_acknowledged: false`).
    pub fn disabled_default(
        provider_kind: ProviderKind,
        resolved_binary_path: PathBuf,
        cli_sandbox_root: PathBuf,
    ) -> Result<Self, CliBridgeError> {
        if !provider_kind.is_subscription_cli() {
            return Err(CliBridgeError::ConfinementRejected(format!(
                "provider {:?} is not a subscription CLI vendor",
                provider_kind
            )));
        }
        Ok(Self {
            provider_kind,
            resolved_binary_path,
            cli_sandbox_root,
            gate_agent_sock: None,
            enabled: false,
            user_tos_acknowledged: false,
            fixed_flags_override: None,
            ttfb_timeout_ms: DEFAULT_CLI_TTFB_TIMEOUT_MS,
            turn_timeout_ms: DEFAULT_CLI_TURN_TIMEOUT_MS,
        })
    }

    #[must_use]
    pub const fn vendor_id(&self) -> &'static str {
        match self.provider_kind {
            ProviderKind::ClaudeCli => "claude",
            ProviderKind::CodexCli => "codex",
            ProviderKind::GeminiCli => "gemini",
            _ => "unknown",
        }
    }
}

/// Canonical per-vendor zero-tool / empty-MCP read-only CLI flags (`spec.md` §4.2.2).
#[must_use]
pub fn default_vendor_disable_flags(
    provider_kind: ProviderKind,
    isolated_home_dir: &Path,
) -> Vec<String> {
    let empty_mcp = isolated_home_dir.join("empty_mcp.json");
    let empty_mcp_str = empty_mcp.to_string_lossy().into_owned();
    match provider_kind {
        ProviderKind::ClaudeCli => vec![
            "--print".to_owned(),
            "--tools".to_owned(),
            "none".to_owned(),
            "--strict-mcp-config".to_owned(),
            "--mcp-config".to_owned(),
            empty_mcp_str,
        ],
        ProviderKind::CodexCli => vec![
            "exec".to_owned(),
            "--sandbox".to_owned(),
            "read-only".to_owned(),
            "--skip-git-repo-check".to_owned(),
        ],
        ProviderKind::GeminiCli => vec![
            "--sandbox".to_owned(),
            "--output-format".to_owned(),
            "text".to_owned(),
        ],
        _ => Vec::new(),
    }
}

/// Required tool/MCP-disable and read-only flags that MUST appear in `--help` output
/// during [`SubscriptionCliBridge::verify_startup_flags`] (`spec.md` §4.2.2(5)).
#[must_use]
pub fn required_vendor_help_flags(provider_kind: ProviderKind) -> &'static [&'static str] {
    match provider_kind {
        ProviderKind::ClaudeCli => &[
            "--print",
            "--tools",
            "--strict-mcp-config",
            "--mcp-config",
        ],
        ProviderKind::CodexCli => &["--sandbox", "--skip-git-repo-check"],
        ProviderKind::GeminiCli => &["--sandbox", "--output-format"],
        _ => &[],
    }
}

/// Maximum bytes retained per stream during `--help` startup flag probing (`256 KiB`).
/// Excess bytes are drained and discarded so children can NEVER deadlock on OS pipe buffers.
const MAX_HELP_PROBE_CAPTURE_BYTES: usize = 256 * 1024;

fn drain_pipe_bounded<R: Read>(mut reader: R, cap: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut scratch = [0u8; 4096];
    loop {
        match reader.read(&mut scratch) {
            Ok(0) => break,
            Ok(n) => {
                let rem = cap.saturating_sub(out.len());
                if rem > 0 {
                    out.extend_from_slice(&scratch[..n.min(rem)]);
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    out
}

struct ProbeChildKillGuard(Option<Child>);

impl ProbeChildKillGuard {
    fn new(child: Child) -> Self {
        Self(Some(child))
    }

    fn as_mut(&mut self) -> Option<&mut Child> {
        self.0.as_mut()
    }

    fn kill_and_reap(&mut self) {
        if let Some(mut c) = self.0.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

impl Drop for ProbeChildKillGuard {
    fn drop(&mut self) {
        self.kill_and_reap();
    }
}

fn help_text_supports_flag(help_text: &str, flag: &str) -> bool {
    let bytes = help_text.as_bytes();
    let fbytes = flag.as_bytes();
    if fbytes.is_empty() || bytes.len() < fbytes.len() {
        return false;
    }
    let is_flag_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'-' || b == b'_';
    for idx in 0..=bytes.len() - fbytes.len() {
        if &bytes[idx..idx + fbytes.len()] == fbytes {
            let left_ok = idx == 0 || !is_flag_ident(bytes[idx - 1]);
            let right_idx = idx + fbytes.len();
            let right_ok = right_idx == bytes.len() || !is_flag_ident(bytes[right_idx]);
            if left_ok && right_ok {
                return true;
            }
        }
    }
    false
}

fn run_startup_help_probe(
    bin: &Path,
    probe_args: &[&str],
    profile_dir: &Path,
) -> Result<String, CliBridgeError> {
    let mut cmd = Command::new(bin);
    cmd.args(probe_args)
        .current_dir(profile_dir)
        .env_clear()
        .env("HOME", profile_dir)
        .env("XDG_CONFIG_HOME", profile_dir)
        .env("NO_COLOR", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        for k in ["SystemRoot", "WINDIR", "PATHEXT", "COMSPEC"] {
            if let Ok(v) = std::env::var(k) {
                cmd.env(k, v);
            }
        }
        cmd.env("USERPROFILE", profile_dir);
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| CliBridgeError::BridgeDisabled(format!("CLI startup probe spawn failed: {e}")))?;

    // Drain stdout and stderr concurrently BEFORE waiting so output > OS pipe buffer never deadlocks.
    let child_stdout = child.stdout.take();
    let child_stderr = child.stderr.take();
    let stdout_handle = thread::spawn(move || {
        child_stdout
            .map(|r| drain_pipe_bounded(r, MAX_HELP_PROBE_CAPTURE_BYTES))
            .unwrap_or_default()
    });
    let stderr_handle = thread::spawn(move || {
        child_stderr
            .map(|r| drain_pipe_bounded(r, MAX_HELP_PROBE_CAPTURE_BYTES))
            .unwrap_or_default()
    });

    let mut guard = ProbeChildKillGuard::new(child);
    let deadline = Instant::now() + Duration::from_secs(5);
    let status = loop {
        match guard.as_mut().map(Child::try_wait) {
            Some(Ok(Some(st))) => {
                let _ = guard.0.take();
                break st;
            }
            Some(Ok(None)) => {
                if Instant::now() >= deadline {
                    guard.kill_and_reap();
                    let _ = stdout_handle.join();
                    let _ = stderr_handle.join();
                    return Err(CliBridgeError::BridgeDisabled(
                        "CLI startup probe timed out".to_owned(),
                    ));
                }
                thread::sleep(Duration::from_millis(5));
            }
            Some(Err(e)) => {
                guard.kill_and_reap();
                let _ = stdout_handle.join();
                let _ = stderr_handle.join();
                return Err(CliBridgeError::BridgeDisabled(format!(
                    "CLI startup probe wait failed: {e}"
                )));
            }
            None => {
                let _ = stdout_handle.join();
                let _ = stderr_handle.join();
                return Err(CliBridgeError::BridgeDisabled(
                    "CLI startup probe child handle missing".to_owned(),
                ));
            }
        }
    };

    let out_bytes = stdout_handle.join().unwrap_or_default();
    let err_bytes = stderr_handle.join().unwrap_or_default();
    if !status.success() {
        return Err(CliBridgeError::BridgeDisabled(format!(
            "CLI startup {:?} probe exited with {:?}",
            probe_args,
            status.code()
        )));
    }

    let mut combined = String::from_utf8_lossy(&out_bytes).into_owned();
    if !err_bytes.is_empty() {
        combined.push('\n');
        combined.push_str(&String::from_utf8_lossy(&err_bytes));
    }
    Ok(combined)
}

fn set_dir_0700(dir: &Path) -> Result<(), CliBridgeError> {
    fs::create_dir_all(dir)
        .map_err(|e| CliBridgeError::ConfinementRejected(format!("mkdir '{}': {e}", dir.display())))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700)).map_err(|e| {
            CliBridgeError::ConfinementRejected(format!("chmod 0700 '{}': {e}", dir.display()))
        })?;
    }
    Ok(())
}

struct TempRunDirGuard(PathBuf);

impl Drop for TempRunDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct ConcurrencySlotGuard<'a>(&'a AtomicUsize);

impl Drop for ConcurrencySlotGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Manual-`@cli`-only confined bridge for local subscription CLIs (`claude`, `codex`, `gemini`).
pub struct SubscriptionCliBridge {
    config: SubscriptionCliConfig,
    flags_verified: bool,
    active_procs: AtomicUsize,
    run_seq: AtomicU64,
}

impl SubscriptionCliBridge {
    #[must_use]
    pub fn new(config: SubscriptionCliConfig) -> Self {
        Self {
            config,
            flags_verified: false,
            active_procs: AtomicUsize::new(0),
            run_seq: AtomicU64::new(1),
        }
    }

    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.config.enabled && self.config.user_tos_acknowledged && self.flags_verified
    }

    #[must_use]
    pub const fn provider_kind(&self) -> ProviderKind {
        self.config.provider_kind
    }

    /// Enable this bridge ONLY after explicit `--ack-user-tos` AND startup binary/flag verification.
    pub fn enable_with_tos_ack(&mut self, ack_user_tos: bool) -> Result<(), CliBridgeError> {
        if !ack_user_tos {
            self.config.enabled = false;
            self.flags_verified = false;
            return Err(CliBridgeError::BridgeDisabled(
                "--ack-user-tos is required to enable manual @cli subscription bridge".to_owned(),
            ));
        }
        self.verify_startup_flags()?;
        self.config.user_tos_acknowledged = true;
        self.config.enabled = true;
        Ok(())
    }

    /// Ensure the isolated `0700` `profile_<vendor>/` exists with empty MCP/hooks config (`0` host MCP).
    pub fn prepare_isolated_profile_dir(&self) -> Result<PathBuf, CliBridgeError> {
        set_dir_0700(&self.config.cli_sandbox_root)?;
        let profile_dir = self
            .config
            .cli_sandbox_root
            .join(format!("profile_{}", self.config.vendor_id()));
        set_dir_0700(&profile_dir)?;
        let empty_mcp = profile_dir.join("empty_mcp.json");
        if !empty_mcp.exists() {
            fs::write(&empty_mcp, b"{\"mcpServers\":{}}\n").map_err(|e| {
                CliBridgeError::ConfinementRejected(format!("write empty_mcp.json: {e}"))
            })?;
        }
        Ok(profile_dir)
    }

    /// Startup verification of the installed vendor CLI binary and tool/MCP-disable flag behavior
    /// (`spec.md` §4.2.5). Marks the bridge disabled fail-closed if verification fails.
    pub fn verify_startup_flags(&mut self) -> Result<(), CliBridgeError> {
        self.flags_verified = false;
        let bin = &self.config.resolved_binary_path;
        if !bin.is_absolute() || !bin.is_file() {
            self.config.enabled = false;
            return Err(CliBridgeError::BridgeDisabled(format!(
                "CLI binary '{}' does not exist or is not absolute",
                bin.display()
            )));
        }
        let stem = bin
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if matches!(
            stem.as_str(),
            "sh" | "bash" | "zsh" | "dash" | "ksh" | "cmd" | "powershell" | "pwsh"
        ) {
            self.config.enabled = false;
            return Err(CliBridgeError::ConfinementRejected(
                "shell binary forbidden for SubscriptionCliBridge".to_owned(),
            ));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if let Some(parent) = bin.parent() {
                if let Ok(meta) = fs::metadata(parent) {
                    if (meta.permissions().mode() & 0o002) != 0 {
                        self.config.enabled = false;
                        return Err(CliBridgeError::ConfinementRejected(
                            "refusing CLI binary in world-writable PATH directory".to_owned(),
                        ));
                    }
                }
            }
        }

        let profile_dir = self.prepare_isolated_profile_dir()?;
        let mut combined_help = match run_startup_help_probe(bin, &["--help"], &profile_dir) {
            Ok(text) => text,
            Err(e) => {
                self.config.enabled = false;
                return Err(e);
            }
        };

        let required_flags = required_vendor_help_flags(self.config.provider_kind);
        if required_flags.is_empty() {
            self.config.enabled = false;
            return Err(CliBridgeError::ConfinementRejected(format!(
                "unsupported subscription CLI vendor {:?}",
                self.config.provider_kind
            )));
        }

        // For Codex (`codex exec --sandbox read-only --skip-git-repo-check`), subcommand flags
        // may live under `codex exec --help` rather than top-level `codex --help`.
        if self.config.provider_kind == ProviderKind::CodexCli
            && required_flags
                .iter()
                .any(|f| !help_text_supports_flag(&combined_help, f))
            && help_text_supports_flag(&combined_help, "exec")
        {
            if let Ok(sub_help) = run_startup_help_probe(bin, &["exec", "--help"], &profile_dir) {
                combined_help.push('\n');
                combined_help.push_str(&sub_help);
            }
        }

        for req_flag in required_flags {
            if !help_text_supports_flag(&combined_help, req_flag) {
                self.config.enabled = false;
                return Err(CliBridgeError::BridgeDisabled(format!(
                    "CLI '{}' --help does not advertise required tool/MCP-disable flag '{}'",
                    bin.display(),
                    req_flag
                )));
            }
        }

        if let Some(ref overrides) = self.config.fixed_flags_override {
            for flag in overrides {
                if flag.starts_with("--") && !help_text_supports_flag(&combined_help, flag) {
                    self.config.enabled = false;
                    return Err(CliBridgeError::BridgeDisabled(format!(
                        "CLI '{}' --help does not advertise configured override flag '{}'",
                        bin.display(),
                        flag
                    )));
                }
            }
        }

        self.flags_verified = true;
        Ok(())
    }

    /// Execute one manual-`@cli` turn strictly through `daehan-gated` confinement.
    ///
    /// - Rejects any non-interactive, unattended, or `ReActLoopGuard` auto-escalation (`HTTP 403`).
    /// - Spawns inside a fresh empty `0700` `run_<nonce>` directory (cleaned on `Drop`),
    ///   with isolated `HOME`/`XDG_CONFIG_HOME`, `stdin`-only prompt (`0` `argv` prompt bytes),
    ///   and `redact_secrets()` scrubbing.
    pub fn invoke_manual_turn(
        &self,
        session_id: &str,
        ctx: CliInvocationContext,
        prompt_utf8: &str,
    ) -> Result<ConfinedCliTurnOutput, CliBridgeError> {
        if !ctx.is_permitted_manual_cli() {
            return Err(CliBridgeError::DeniedManualCliOnly {
                http_status: 403,
                verdict: EgressVerdict::DenyManualCliOnly,
                reason:
                    "SubscriptionCliBridge forbids unattended, background, or ReAct auto-escalation"
                        .to_owned(),
            });
        }
        if !self.is_enabled() {
            return Err(CliBridgeError::BridgeDisabled(format!(
                "{} is disabled or failed startup flag verification",
                self.config.provider_kind.as_str()
            )));
        }
        if prompt_utf8.trim().is_empty() {
            return Err(CliBridgeError::ConfinementRejected(
                "CLI prompt must be non-empty".to_owned(),
            ));
        }

        let prev = self.active_procs.fetch_add(1, Ordering::AcqRel);
        if prev >= MAX_CONCURRENT_CLI_PROCS {
            self.active_procs.fetch_sub(1, Ordering::AcqRel);
            return Err(CliBridgeError::ConcurrencyLimitReached);
        }
        let _slot_guard = ConcurrencySlotGuard(&self.active_procs);

        let profile_dir = self.prepare_isolated_profile_dir()?;
        let seq = self.run_seq.fetch_add(1, Ordering::Relaxed);
        let run_dir = self
            .config
            .cli_sandbox_root
            .join(format!("run_{}_{}_{}", self.config.vendor_id(), std::process::id(), seq));
        let _ = fs::remove_dir_all(&run_dir);
        set_dir_0700(&run_dir)?;
        let run_guard = TempRunDirGuard(run_dir.clone());

        let fixed_flags_argv = self
            .config
            .fixed_flags_override
            .clone()
            .unwrap_or_else(|| default_vendor_disable_flags(self.config.provider_kind, &profile_dir));

        let payload = SpawnConfinedReadOnlyCliPayload {
            request_id: seq,
            vendor_id: self.config.vendor_id().to_owned(),
            resolved_binary_path: self.config.resolved_binary_path.to_string_lossy().into_owned(),
            fixed_flags_argv,
            empty_temp_cwd: run_dir.to_string_lossy().into_owned(),
            isolated_home_dir: profile_dir.to_string_lossy().into_owned(),
            stdin_prompt_utf8: prompt_utf8.to_owned(),
            ttfb_timeout_ms: self.config.ttfb_timeout_ms,
            turn_timeout_ms: self.config.turn_timeout_ms,
        };
        payload
            .validate_confinement()
            .map_err(|e| CliBridgeError::ConfinementRejected(e.to_string()))?;

        let Some(ref gate_sock) = self.config.gate_agent_sock else {
            return Err(CliBridgeError::ConfinementRejected(
                "daehan-gated agent.sock is required for confined @cli execution (direct in-process CLI spawn is forbidden)"
                    .to_owned(),
            ));
        };

        let mut client = GateSocketClient::connect_agent(
            gate_sock,
            Duration::from_millis(self.config.turn_timeout_ms.saturating_add(5_000)),
        )
        .map_err(|e| CliBridgeError::ExecutionFailed(redact_secrets(&e)))?;
        let mut res = client
            .spawn_confined_readonly_cli(session_id, payload)
            .map_err(|e| CliBridgeError::ExecutionFailed(redact_secrets(&e)))?;

        // Defense-in-depth scrubbing at bridge boundary as well.
        res.redacted_stdout_utf8 = redact_secrets(&res.redacted_stdout_utf8);
        res.redacted_stderr_utf8 = redact_secrets(&res.redacted_stderr_utf8);

        drop(run_guard);
        let empty_cwd_was_cleaned = !run_dir.exists();

        Ok(ConfinedCliTurnOutput {
            provider_kind: self.config.provider_kind,
            origin: ProviderOrigin::ExternalUntrusted,
            result: res,
            isolated_home_dir: profile_dir,
            empty_cwd_was_cleaned,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compile_mock_cli_binary(dir: &Path, name: &str, src: &str) -> PathBuf {
        let src_path = dir.join(format!("{name}.rs"));
        let bin_name = if cfg!(windows) {
            format!("{name}.exe")
        } else {
            name.to_owned()
        };
        let bin_path = dir.join(bin_name);
        fs::write(&src_path, src).expect("write mock cli source");
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let st = Command::new(rustc)
            .arg("-O")
            .arg(&src_path)
            .arg("-o")
            .arg(&bin_path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .expect("invoke rustc for mock cli binary");
        assert!(st.success(), "rustc failed to compile mock cli '{name}'");
        bin_path
    }

    fn temp_bridge_dir(tag: &str) -> PathBuf {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .join("target")
            .join("test_tmp")
            .join(format!("daehan_cli_bridge_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir test dir");
        dir
    }

    #[test]
    fn verify_startup_flags_rejects_missing_vendor_flags_and_drains_large_help_without_deadlock() {
        let root = temp_bridge_dir("m01_flags");
        let sandbox = root.join("sandbox");

        // 1. Mock CLI missing `--strict-mcp-config` and `--mcp-config` MUST fail closed!
        let incomplete_bin = compile_mock_cli_binary(
            &root,
            "mock_cli_missing_flags",
            r#"fn main() {
                println!("Usage: mock-claude [OPTIONS]");
                println!("  --print   Print response");
                println!("  --tools   Tool allowlist");
            }"#,
        );
        let cfg_bad = SubscriptionCliConfig::disabled_default(
            ProviderKind::ClaudeCli,
            incomplete_bin,
            sandbox.clone(),
        )
        .expect("config");
        let mut bridge_bad = SubscriptionCliBridge::new(cfg_bad);
        let err = bridge_bad
            .enable_with_tos_ack(true)
            .expect_err("CLI missing required MCP-disable flags MUST fail closed");
        assert!(
            matches!(err, CliBridgeError::BridgeDisabled(ref m) if m.contains("--strict-mcp-config")),
            "expected BridgeDisabled mentioning --strict-mcp-config, got {err:?}"
        );
        assert!(!bridge_bad.is_enabled());

        // 2. Mock CLI emitting > 512 KiB across BOTH stdout and stderr (> OS pipe buffer!)
        //    with all required Claude disable flags MUST drain concurrently without deadlock!
        let huge_help_bin = compile_mock_cli_binary(
            &root,
            "mock_cli_huge_help",
            r#"use std::io::Write;
            fn main() {
                let mut out = std::io::stdout().lock();
                let mut err = std::io::stderr().lock();
                writeln!(out, "Usage: mock-claude [OPTIONS]").unwrap();
                writeln!(out, "  --print               Print mode").unwrap();
                writeln!(out, "  --tools <mode>        Disable tools").unwrap();
                writeln!(out, "  --strict-mcp-config   Strict MCP isolation").unwrap();
                writeln!(out, "  --mcp-config <file>   MCP config path").unwrap();
                let pad = "X".repeat(4096);
                for _ in 0..80 {
                    writeln!(out, "{pad}").unwrap();
                    writeln!(err, "{pad}").unwrap();
                }
            }"#,
        );
        let cfg_huge = SubscriptionCliConfig::disabled_default(
            ProviderKind::ClaudeCli,
            huge_help_bin,
            sandbox.clone(),
        )
        .expect("config");
        let mut bridge_huge = SubscriptionCliBridge::new(cfg_huge);
        let t0 = Instant::now();
        bridge_huge
            .enable_with_tos_ack(true)
            .expect("large --help output MUST drain concurrently without pipe deadlock");
        assert!(bridge_huge.is_enabled());
        assert!(
            t0.elapsed() < Duration::from_secs(4),
            "startup probe should complete quickly without hitting 5s timeout"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn invoke_manual_turn_fails_closed_when_gate_agent_sock_is_none() {
        let root = temp_bridge_dir("m03_nosock");
        let sandbox = root.join("sandbox");
        let valid_bin = compile_mock_cli_binary(
            &root,
            "mock_cli_valid_nosock",
            r#"fn main() {
                println!("--print --tools --strict-mcp-config --mcp-config");
            }"#,
        );
        let cfg = SubscriptionCliConfig::disabled_default(
            ProviderKind::ClaudeCli,
            valid_bin,
            sandbox,
        )
        .expect("config");
        assert!(cfg.gate_agent_sock.is_none());

        let mut bridge = SubscriptionCliBridge::new(cfg);
        bridge.enable_with_tos_ack(true).expect("flags verified");

        let err = bridge
            .invoke_manual_turn(
                "sess-nosock",
                CliInvocationContext::interactive_manual_opt_in(),
                "hello",
            )
            .expect_err("gate_agent_sock == None MUST fail closed without in-process CLI spawn");
        assert!(
            matches!(err, CliBridgeError::ConfinementRejected(ref m) if m.contains("agent.sock")),
            "expected ConfinementRejected mentioning agent.sock, got {err:?}"
        );

        let _ = fs::remove_dir_all(&root);
    }
}
