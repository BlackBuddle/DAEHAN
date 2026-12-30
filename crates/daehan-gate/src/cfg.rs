use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use daehan_contract::MotorSurfaceMode;

use crate::confinement::SandboxRoot;
use crate::crypto::Sha256;
use crate::error::GateError;
use crate::motor::GuiMotorSpec;
use crate::taint::ActionTier;

/// Maximum execution time for a single closed `SafeExecSpec` child process (`GATE-08`).
const SAFE_EXEC_TIMEOUT: Duration = Duration::from_secs(10);
/// Maximum captured stdout or stderr bytes per `SafeExecSpec` invocation (`GATE-08`).
const SAFE_EXEC_MAX_OUTPUT_BYTES: usize = 32 * 1024;

/// Rejects ASCII control characters (`\0`, `\r`, `\n`, C0/DEL) and Unicode Bidi override/isolate
/// characters (`U+202A..=U+202E`, `U+2066..=U+2069`, plus `U+200E`, `U+200F`, `U+061C`) (`[N3]`).
pub fn validate_safe_text(input: &str) -> Result<(), GateError> {
    for ch in input.chars() {
        let cp = ch as u32;
        if cp < 0x20 || cp == 0x7F {
            return Err(GateError::BidiOrControlChar(format!(
                "disallowed control character U+{cp:04X}"
            )));
        }
        if matches!(
            cp,
            0x202A..=0x202E | 0x2066..=0x2069 | 0x200E | 0x200F | 0x061C
        ) {
            return Err(GateError::BidiOrControlChar(format!(
                "disallowed Unicode Bidi character U+{cp:04X}"
            )));
        }
    }
    Ok(())
}

/// Rejects shell metacharacters, raw option prefixes, traversal, and `/proc/self/fd` tricks.
pub fn validate_cfg_arg_token(token: &str) -> Result<(), GateError> {
    validate_safe_text(token)?;
    if token.is_empty() {
        return Err(GateError::InvalidCfg("empty CFG token".into()));
    }
    if token.starts_with('-') {
        return Err(GateError::InvalidCfg(format!(
            "leading option dash forbidden: '{token}'"
        )));
    }
    if token.starts_with('/') || token.contains(':') {
        return Err(GateError::ConfinementViolation(format!(
            "absolute path or drive/URI specifier forbidden: '{token}'"
        )));
    }
    if token.contains('=') {
        return Err(GateError::InvalidCfg(format!(
            "env/assignment '=' forbidden: '{token}'"
        )));
    }
    for ch in token.chars() {
        if matches!(
            ch,
            ';' | '|'
                | '&'
                | '$'
                | '`'
                | '('
                | ')'
                | '{'
                | '}'
                | '<'
                | '>'
                | '*'
                | '?'
                | '['
                | ']'
                | '~'
                | '!'
                | '\''
                | '"'
                | '\\'
                | '#'
                | '%'
        ) {
            return Err(GateError::InvalidCfg(format!(
                "shell metacharacter '{ch}' forbidden"
            )));
        }
    }
    let lower = token.to_ascii_lowercase();
    if lower.contains("..")
        || lower.contains("/proc/self/fd")
        || lower.contains("/proc/")
        || lower.contains("/dev/fd")
        || lower.starts_with("\\\\")
    {
        return Err(GateError::ConfinementViolation(format!(
            "unsafe path segment forbidden: '{token}'"
        )));
    }
    // Reject `.git` components everywhere in CFG path arguments (GATE-01).
    for seg in token.split('/') {
        if seg.eq_ignore_ascii_case(".git") {
            return Err(GateError::ConfinementViolation(format!(
                "forbidden '.git' path component: '{token}'"
            )));
        }
    }
    Ok(())
}

fn reject_scratch_exec_target(rel: &str) -> Result<(), GateError> {
    let first = rel.split('/').next().unwrap_or("");
    if first.eq_ignore_ascii_case("scratch") {
        return Err(GateError::ConfinementViolation(format!(
            "ExecDirectSpec targeting scratch/ directory is forbidden: '{rel}'"
        )));
    }
    Ok(())
}

fn hash_lp_bytes(h: &mut Sha256, bytes: &[u8]) {
    h.update(&(bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

/// Strictly closed direct-execution variants (`[B2]`): zero raw shell or free `(bin, argv)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SafeExecSpec {
    GitStatus {
        repo_rel_dir: String,
    },
    GitDiff {
        repo_rel_dir: String,
        file_rel_path: Option<String>,
    },
    DfLocal {
        target_rel_dir: String,
    },
    UnameKernel,
}

/// Verified non-shell execution plan derived solely from `SafeExecSpec`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirectExecPlan {
    pub abs_bin: PathBuf,
    pub args: Vec<String>,
    pub env_clear: bool,
    pub unprivileged_worker: bool,
}

/// Output captured from a closed `SafeExecSpec` execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirectExecOutput {
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
}

/// Forbidden raw shell/interpreter/privileged binaries and shell keywords.
const FORBIDDEN_HEAD_TOKENS: &[&str] = &[
    "sh",
    "bash",
    "dash",
    "zsh",
    "fish",
    "ksh",
    "csh",
    "tcsh",
    "cmd",
    "cmd.exe",
    "powershell",
    "pwsh",
    "python",
    "python3",
    "perl",
    "ruby",
    "node",
    "awk",
    "gawk",
    "sed",
    "find",
    "tar",
    "env",
    "systemctl",
    "sudo",
    "su",
    "xargs",
    "curl",
    "wget",
    "nc",
    "ncat",
    "chmod",
    "chown",
    "rm",
    "dd",
    "mkfs",
    "mount",
    "umount",
    "do",
    "then",
    "fi",
    "done",
    "if",
    "for",
    "while",
    "case",
    "eval",
    "exec",
    "source",
    ".",
];

/// Deterministic CFG parser accepting ONLY the 4 closed `SafeExecSpec` productions:
/// - `git status <rel_dir>`
/// - `git diff <rel_dir> [<rel_file>]`
/// - `df <rel_dir>`
/// - `uname`
pub fn parse_safe_exec_request(raw: &str) -> Result<SafeExecSpec, GateError> {
    validate_safe_text(raw)?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(GateError::InvalidCfg("empty command request".into()));
    }

    // Reject shell syntax characters across the entire raw line before tokenization.
    for ch in trimmed.chars() {
        if matches!(
            ch,
            ';' | '|'
                | '&'
                | '$'
                | '`'
                | '('
                | ')'
                | '{'
                | '}'
                | '<'
                | '>'
                | '*'
                | '?'
                | '['
                | ']'
                | '~'
                | '!'
                | '\''
                | '"'
                | '\\'
                | '='
                | '#'
                | '%'
        ) {
            return Err(GateError::InvalidCfg(format!(
                "shell metacharacter '{ch}' rejected by CFG"
            )));
        }
    }

    let tokens: Vec<&str> = trimmed.split(' ').filter(|t| !t.is_empty()).collect();
    if tokens.is_empty() {
        return Err(GateError::InvalidCfg("no tokens".into()));
    }

    // Reject any forbidden binary/keyword or leading option anywhere in token stream.
    let head_lower = tokens[0].to_ascii_lowercase();
    let head_base = head_lower.rsplit('/').next().unwrap_or(&head_lower);
    if FORBIDDEN_HEAD_TOKENS.contains(&head_base) || tokens[0].contains('/') {
        return Err(GateError::InvalidCfg(format!(
            "binary/keyword '{}' is outside closed SafeExecSpec grammar",
            tokens[0]
        )));
    }
    for tok in &tokens {
        let low = tok.to_ascii_lowercase();
        if matches!(low.as_str(), "do" | "then" | "fi" | "done" | "eval" | "exec") {
            return Err(GateError::InvalidCfg(format!(
                "shell control keyword '{tok}' rejected by CFG"
            )));
        }
        if tok.starts_with('-') {
            return Err(GateError::InvalidCfg(format!(
                "leading option flag '{tok}' rejected by closed CFG"
            )));
        }
    }

    match tokens.as_slice() {
        ["git", "status", repo_dir] => {
            validate_cfg_arg_token(repo_dir)?;
            Ok(SafeExecSpec::GitStatus {
                repo_rel_dir: (*repo_dir).to_string(),
            })
        }
        ["git", "diff", repo_dir] => {
            validate_cfg_arg_token(repo_dir)?;
            Ok(SafeExecSpec::GitDiff {
                repo_rel_dir: (*repo_dir).to_string(),
                file_rel_path: None,
            })
        }
        ["git", "diff", repo_dir, file_path] => {
            validate_cfg_arg_token(repo_dir)?;
            validate_cfg_arg_token(file_path)?;
            Ok(SafeExecSpec::GitDiff {
                repo_rel_dir: (*repo_dir).to_string(),
                file_rel_path: Some((*file_path).to_string()),
            })
        }
        ["df", target_dir] => {
            validate_cfg_arg_token(target_dir)?;
            Ok(SafeExecSpec::DfLocal {
                target_rel_dir: (*target_dir).to_string(),
            })
        }
        ["uname"] => Ok(SafeExecSpec::UnameKernel),
        _ => Err(GateError::InvalidCfg(format!(
            "request does not match any closed SafeExecSpec grammar: '{trimmed}'"
        ))),
    }
}

impl SafeExecSpec {
    /// Builds the verified absolute-path `DirectExecPlan` with `SandboxRoot` confinement (`GATE-05`),
    /// hardened Git config disabling (`GATE-01`), explicit `"--"` separator, and `.env_clear()`.
    pub fn build_plan(&self, confined_root: &Path) -> Result<DirectExecPlan, GateError> {
        let sandbox = SandboxRoot::new(confined_root)?;
        self.build_plan_in_sandbox(&sandbox)
    }

    /// Builds a verified `DirectExecPlan` using an already-canonicalized [`SandboxRoot`].
    pub fn build_plan_in_sandbox(&self, sandbox: &SandboxRoot) -> Result<DirectExecPlan, GateError> {
        match self {
            SafeExecSpec::GitStatus { repo_rel_dir } => {
                validate_cfg_arg_token(repo_rel_dir)?;
                reject_scratch_exec_target(repo_rel_dir)?;
                let target = confine_exec_dir(sandbox, repo_rel_dir)?;
                let abs_bin = verified_git_bin()?;
                Ok(DirectExecPlan {
                    abs_bin,
                    args: vec![
                        "-c".into(),
                        "core.fsmonitor=false".into(),
                        "-c".into(),
                        "core.hooksPath=/dev/null".into(),
                        "-c".into(),
                        "diff.external=".into(),
                        "-c".into(),
                        "core.pager=cat".into(),
                        "-C".into(),
                        target.to_string_lossy().into_owned(),
                        "status".into(),
                        "--porcelain".into(),
                        "--".into(),
                    ],
                    env_clear: true,
                    unprivileged_worker: true,
                })
            }
            SafeExecSpec::GitDiff {
                repo_rel_dir,
                file_rel_path,
            } => {
                validate_cfg_arg_token(repo_rel_dir)?;
                reject_scratch_exec_target(repo_rel_dir)?;
                let target = confine_exec_dir(sandbox, repo_rel_dir)?;
                let abs_bin = verified_git_bin()?;
                let mut args = vec![
                    "-c".into(),
                    "core.fsmonitor=false".into(),
                    "-c".into(),
                    "core.hooksPath=/dev/null".into(),
                    "-c".into(),
                    "diff.external=".into(),
                    "-c".into(),
                    "core.pager=cat".into(),
                    "-C".into(),
                    target.to_string_lossy().into_owned(),
                    "diff".into(),
                    "--".into(),
                ];
                if let Some(rel) = file_rel_path {
                    validate_cfg_arg_token(rel)?;
                    let joined = if repo_rel_dir == "." {
                        rel.clone()
                    } else {
                        format!("{repo_rel_dir}/{rel}")
                    };
                    let _ = sandbox.confine_relative(&joined, false)?;
                    args.push(rel.clone());
                }
                Ok(DirectExecPlan {
                    abs_bin,
                    args,
                    env_clear: true,
                    unprivileged_worker: true,
                })
            }
            SafeExecSpec::DfLocal { target_rel_dir } => {
                validate_cfg_arg_token(target_rel_dir)?;
                reject_scratch_exec_target(target_rel_dir)?;
                let target = confine_exec_dir(sandbox, target_rel_dir)?;
                Ok(DirectExecPlan {
                    abs_bin: PathBuf::from("/usr/bin/df"),
                    args: vec![
                        "-P".into(),
                        "-k".into(),
                        "--".into(),
                        target.to_string_lossy().into_owned(),
                    ],
                    env_clear: true,
                    unprivileged_worker: true,
                })
            }
            SafeExecSpec::UnameKernel => Ok(DirectExecPlan {
                abs_bin: PathBuf::from("/usr/bin/uname"),
                args: vec!["-s".into(), "-r".into(), "-m".into()],
                env_clear: true,
                unprivileged_worker: true,
            }),
        }
    }

    /// Executes the closed `SafeExecSpec` directly via `Command::new(abs_bin).env_clear().args(...)`
    /// without ever spawning any shell interpreter, with bounded wall-clock timeout & output caps (`GATE-08`).
    pub fn execute(&self, confined_root: &Path) -> Result<DirectExecOutput, GateError> {
        let sandbox = SandboxRoot::new(confined_root)?;
        self.execute_in_sandbox(&sandbox)
    }

    /// Executes using an already-canonicalized [`SandboxRoot`].
    pub fn execute_in_sandbox(&self, sandbox: &SandboxRoot) -> Result<DirectExecOutput, GateError> {
        let plan = self.build_plan_in_sandbox(sandbox)?;
        let mut cmd = Command::new(&plan.abs_bin);
        cmd.env_clear();
        cmd.env("GIT_CONFIG_NOSYSTEM", "1");
        #[cfg(unix)]
        cmd.env("GIT_CONFIG_GLOBAL", "/dev/null");
        #[cfg(windows)]
        {
            cmd.env("GIT_CONFIG_GLOBAL", "NUL");
            // Win32 child processes need SystemRoot for Winsock/DLL search; PATH stays cleared.
            if let Ok(sr) = std::env::var("SystemRoot") {
                cmd.env("SystemRoot", sr);
            }
        }
        cmd.env("GIT_TERMINAL_PROMPT", "0");
        cmd.args(&plan.args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd
            .spawn()
            .map_err(|e| GateError::ExecError(format!("{}: {e}", plan.abs_bin.display())))?;

        let stdout_pipe = child.stdout.take();
        let stderr_pipe = child.stderr.take();

        let out_handle = thread::spawn(move || -> Vec<u8> {
            let mut buf = Vec::new();
            if let Some(p) = stdout_pipe {
                let _ = p
                    .take((SAFE_EXEC_MAX_OUTPUT_BYTES + 1) as u64)
                    .read_to_end(&mut buf);
                if buf.len() > SAFE_EXEC_MAX_OUTPUT_BYTES {
                    buf.truncate(SAFE_EXEC_MAX_OUTPUT_BYTES);
                }
            }
            buf
        });
        let err_handle = thread::spawn(move || -> Vec<u8> {
            let mut buf = Vec::new();
            if let Some(p) = stderr_pipe {
                let _ = p
                    .take((SAFE_EXEC_MAX_OUTPUT_BYTES + 1) as u64)
                    .read_to_end(&mut buf);
                if buf.len() > SAFE_EXEC_MAX_OUTPUT_BYTES {
                    buf.truncate(SAFE_EXEC_MAX_OUTPUT_BYTES);
                }
            }
            buf
        });

        let deadline = Instant::now() + SAFE_EXEC_TIMEOUT;
        let status = loop {
            match child.try_wait() {
                Ok(Some(st)) => break st,
                Ok(None) => {
                    if Instant::now() >= deadline {
                        let _ = child.kill();
                        let _ = child.wait();
                        let _ = out_handle.join();
                        let _ = err_handle.join();
                        return Err(GateError::ExecError(format!(
                            "{}: timed out after {} ms",
                            plan.abs_bin.display(),
                            SAFE_EXEC_TIMEOUT.as_millis()
                        )));
                    }
                    thread::sleep(Duration::from_millis(5));
                }
                Err(e) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = out_handle.join();
                    let _ = err_handle.join();
                    return Err(GateError::ExecError(format!(
                        "{}: wait failed: {e}",
                        plan.abs_bin.display()
                    )));
                }
            }
        };

        let stdout_bytes = out_handle.join().unwrap_or_default();
        let stderr_bytes = err_handle.join().unwrap_or_default();

        Ok(DirectExecOutput {
            exit_code: status.code().unwrap_or(-1),
            stdout: String::from_utf8_lossy(&stdout_bytes).into_owned(),
            stderr: String::from_utf8_lossy(&stderr_bytes).into_owned(),
        })
    }

    pub fn hash_into(&self, h: &mut Sha256) {
        match self {
            SafeExecSpec::GitStatus { repo_rel_dir } => {
                h.update(&[1u8]);
                hash_lp_bytes(h, repo_rel_dir.as_bytes());
            }
            SafeExecSpec::GitDiff {
                repo_rel_dir,
                file_rel_path,
            } => {
                h.update(&[2u8]);
                hash_lp_bytes(h, repo_rel_dir.as_bytes());
                match file_rel_path {
                    Some(f) => {
                        h.update(&[1u8]);
                        hash_lp_bytes(h, f.as_bytes());
                    }
                    None => h.update(&[0u8]),
                }
            }
            SafeExecSpec::DfLocal { target_rel_dir } => {
                h.update(&[3u8]);
                hash_lp_bytes(h, target_rel_dir.as_bytes());
            }
            SafeExecSpec::UnameKernel => {
                h.update(&[4u8]);
            }
        }
    }
}

fn confine_exec_dir(sandbox: &SandboxRoot, rel: &str) -> Result<PathBuf, GateError> {
    if rel == "." {
        return Ok(sandbox.root().to_path_buf());
    }
    sandbox.confine_relative(rel, false)
}

fn verified_git_bin() -> Result<PathBuf, GateError> {
    #[cfg(unix)]
    {
        for candidate in ["/usr/bin/git", "/bin/git"] {
            let p = Path::new(candidate);
            if p.is_file() {
                return Ok(p.to_path_buf());
            }
        }
        Ok(PathBuf::from("/usr/bin/git"))
    }
    #[cfg(windows)]
    {
        for candidate in [
            r"C:\Program Files\Git\cmd\git.exe",
            r"C:\Program Files\Git\mingw64\bin\git.exe",
        ] {
            let p = Path::new(candidate);
            if p.is_file() {
                return Ok(p.to_path_buf());
            }
        }
        Err(GateError::ExecError(
            "verified absolute git.exe not found in standard root-owned location".into(),
        ))
    }
}

/// Closed read-only telemetry variants (`Tier 0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TelemetryKind {
    CpuPsi,
    MemPsi,
    HugePagePool,
    RingStats,
}

/// Closed D-Bus services permitted on `L5` Legacy Bridge (`Tier 2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllowedDbusService {
    Systemd1,
    NetworkManager,
}

/// Closed D-Bus methods permitted on `L5` Legacy Bridge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllowedDbusMethod {
    GetUnitState,
    ReloadUnit,
    GetConnectivity,
}

/// Single file mutation inside a transactional `MutateFiles` packet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FileMutationOp {
    WriteFile {
        rel_path: String,
        contents: Vec<u8>,
        mode: Option<u32>,
    },
    DeleteFile {
        rel_path: String,
    },
}

/// Closed deterministic `ActionPacket` union.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ActionPacket {
    ReadTelemetry {
        kind: TelemetryKind,
    },
    ScratchWrite {
        rel_path: String,
        contents: Vec<u8>,
    },
    MutateFiles {
        ops: Vec<FileMutationOp>,
    },
    ExecDirectSpec {
        spec: SafeExecSpec,
    },
    DbusCall {
        service: AllowedDbusService,
        method: AllowedDbusMethod,
        unit: String,
    },
    AtSpiQuery {
        app_id: String,
        role_filter: String,
    },
    ExternalSend {
        endpoint: String,
        payload_sha256: [u8; 32],
    },
    GuiMotorAct {
        spec: GuiMotorSpec,
    },
}

impl ActionPacket {
    pub fn tier(&self) -> ActionTier {
        match self {
            ActionPacket::ReadTelemetry { .. }
            | ActionPacket::ExecDirectSpec { .. }
            | ActionPacket::AtSpiQuery { .. } => ActionTier::Tier0ReadTelemetry,
            ActionPacket::ScratchWrite { .. } => ActionTier::Tier1ScratchWrite,
            ActionPacket::GuiMotorAct { spec } => match spec.surface_mode {
                MotorSurfaceMode::VirtWayland => ActionTier::Tier1ScratchWrite,
                MotorSurfaceMode::SharedPrimary => ActionTier::Tier2SystemMutate,
            },
            ActionPacket::MutateFiles { .. } | ActionPacket::DbusCall { .. } => {
                ActionTier::Tier2SystemMutate
            }
            ActionPacket::ExternalSend { .. } => ActionTier::Tier3ExternalSensitive,
        }
    }

    /// Validates all text fields in the packet against control/Bidi/CFG rules.
    pub fn validate_syntax(&self) -> Result<(), GateError> {
        match self {
            ActionPacket::ReadTelemetry { .. } => Ok(()),
            ActionPacket::ScratchWrite { rel_path, .. } => validate_cfg_arg_token(rel_path),
            ActionPacket::MutateFiles { ops } => {
                if ops.is_empty() {
                    return Err(GateError::InvalidCfg("MutateFiles ops cannot be empty".into()));
                }
                for op in ops {
                    match op {
                        FileMutationOp::WriteFile { rel_path, .. }
                        | FileMutationOp::DeleteFile { rel_path } => {
                            validate_cfg_arg_token(rel_path)?;
                        }
                    }
                }
                Ok(())
            }
            ActionPacket::ExecDirectSpec { spec } => match spec {
                SafeExecSpec::GitStatus { repo_rel_dir } => {
                    validate_cfg_arg_token(repo_rel_dir)?;
                    reject_scratch_exec_target(repo_rel_dir)
                }
                SafeExecSpec::GitDiff {
                    repo_rel_dir,
                    file_rel_path,
                } => {
                    validate_cfg_arg_token(repo_rel_dir)?;
                    reject_scratch_exec_target(repo_rel_dir)?;
                    if let Some(f) = file_rel_path {
                        validate_cfg_arg_token(f)?;
                    }
                    Ok(())
                }
                SafeExecSpec::DfLocal { target_rel_dir } => {
                    validate_cfg_arg_token(target_rel_dir)?;
                    reject_scratch_exec_target(target_rel_dir)
                }
                SafeExecSpec::UnameKernel => Ok(()),
            },
            ActionPacket::DbusCall { unit, .. } => {
                validate_cfg_arg_token(unit)?;
                Ok(())
            }
            ActionPacket::AtSpiQuery {
                app_id,
                role_filter,
            } => {
                validate_safe_text(app_id)?;
                validate_safe_text(role_filter)?;
                Ok(())
            }
            ActionPacket::ExternalSend { endpoint, .. } => {
                validate_safe_text(endpoint)?;
                if endpoint.is_empty() {
                    return Err(GateError::InvalidCfg("empty ExternalSend endpoint".into()));
                }
                Ok(())
            }
            ActionPacket::GuiMotorAct { spec } => spec.validate(),
        }
    }

    /// Canonical SHA-256 over the packet structure for HMAC approval binding (length-prefixed, `GATE-21`).
    pub fn action_sha256(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"daehan-action-v2|");
        match self {
            ActionPacket::ReadTelemetry { kind } => {
                h.update(&[1u8, *kind as u8]);
            }
            ActionPacket::ScratchWrite { rel_path, contents } => {
                h.update(&[2u8]);
                hash_lp_bytes(&mut h, rel_path.as_bytes());
                hash_lp_bytes(&mut h, contents);
            }
            ActionPacket::MutateFiles { ops } => {
                h.update(&[3u8]);
                h.update(&(ops.len() as u64).to_le_bytes());
                for op in ops {
                    match op {
                        FileMutationOp::WriteFile {
                            rel_path,
                            contents,
                            mode,
                        } => {
                            h.update(&[1u8]);
                            hash_lp_bytes(&mut h, rel_path.as_bytes());
                            hash_lp_bytes(&mut h, contents);
                            match mode {
                                Some(m) => {
                                    h.update(&[1u8]);
                                    h.update(&m.to_le_bytes());
                                }
                                None => h.update(&[0u8]),
                            }
                        }
                        FileMutationOp::DeleteFile { rel_path } => {
                            h.update(&[2u8]);
                            hash_lp_bytes(&mut h, rel_path.as_bytes());
                        }
                    }
                }
            }
            ActionPacket::ExecDirectSpec { spec } => {
                h.update(&[4u8]);
                spec.hash_into(&mut h);
            }
            ActionPacket::DbusCall {
                service,
                method,
                unit,
            } => {
                h.update(&[5u8, *service as u8, *method as u8]);
                hash_lp_bytes(&mut h, unit.as_bytes());
            }
            ActionPacket::AtSpiQuery {
                app_id,
                role_filter,
            } => {
                h.update(&[6u8]);
                hash_lp_bytes(&mut h, app_id.as_bytes());
                hash_lp_bytes(&mut h, role_filter.as_bytes());
            }
            ActionPacket::ExternalSend {
                endpoint,
                payload_sha256,
            } => {
                h.update(&[7u8]);
                hash_lp_bytes(&mut h, endpoint.as_bytes());
                h.update(payload_sha256);
            }
            ActionPacket::GuiMotorAct { spec } => {
                h.update(&[8u8]);
                spec.hash_into(&mut h);
            }
        }
        h.finalize()
    }
}
