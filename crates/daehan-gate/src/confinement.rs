use std::fs::{self, Metadata};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use daehan_contract::{SpawnConfinedReadOnlyCliPayload, SpawnConfinedReadOnlyCliResult};
use daehan_core::redact_secrets;

use crate::cfg::validate_safe_text;
use crate::error::GateError;

/// Canonical sandbox root enforcing strict path confinement (`[B3]`):
/// rejects `..`, `/proc/self/fd`, symlinks/reparse points, special files, and hardlinks (`nlink > 1`).
#[derive(Debug, Clone)]
pub struct SandboxRoot {
    canonical_root: PathBuf,
}

/// Platform-neutral security metadata extracted for confinement checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileSecurityInfo {
    pub is_file: bool,
    pub is_dir: bool,
    pub is_symlink: bool,
    pub is_special: bool,
    pub nlink: u64,
    pub mode: u32,
}

impl FileSecurityInfo {
    pub fn from_metadata(meta: &Metadata) -> Self {
        let ft = meta.file_type();
        let is_file = ft.is_file();
        let is_dir = ft.is_dir();

        #[cfg(unix)]
        let (is_symlink, is_special, nlink, mode) = {
            use std::os::unix::fs::{FileTypeExt, MetadataExt};
            let special =
                ft.is_fifo() || ft.is_char_device() || ft.is_block_device() || ft.is_socket();
            (ft.is_symlink(), special, meta.nlink(), meta.mode())
        };

        #[cfg(windows)]
        let (is_symlink, is_special, nlink, mode) = {
            use std::os::windows::fs::MetadataExt;
            const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
            const FILE_ATTRIBUTE_DEVICE: u32 = 0x0040;
            let attrs = meta.file_attributes();
            let sym = ft.is_symlink() || (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0;
            let special = (attrs & FILE_ATTRIBUTE_DEVICE) != 0 || (!is_file && !is_dir && !sym);
            let synth_mode = if meta.permissions().readonly() {
                0o444
            } else if is_dir {
                0o755
            } else {
                0o644
            };
            (sym, special, 1u64, synth_mode)
        };

        #[cfg(not(any(unix, windows)))]
        let (is_symlink, is_special, nlink, mode) = (
            ft.is_symlink(),
            !is_file && !is_dir && !ft.is_symlink(),
            1u64,
            0o644u32,
        );

        Self {
            is_file,
            is_dir,
            is_symlink,
            is_special,
            nlink,
            mode,
        }
    }
}

/// Validates extracted security metadata against `[B3]` invariants (rejecting symlinks,
/// special devices/FIFOs/sockets, and hardlinked regular files `nlink > 1`).
pub fn verify_file_security_info(info: FileSecurityInfo, path_hint: &str) -> Result<(), GateError> {
    if info.is_symlink {
        return Err(GateError::ConfinementViolation(format!(
            "symlink/reparse point forbidden at '{path_hint}'"
        )));
    }
    if info.is_special {
        return Err(GateError::ConfinementViolation(format!(
            "non-regular special file (FIFO/device/socket) forbidden at '{path_hint}'"
        )));
    }
    if info.is_file && info.nlink > 1 {
        return Err(GateError::ConfinementViolation(format!(
            "hardlinked file (nlink={} > 1) forbidden at '{path_hint}'",
            info.nlink
        )));
    }
    Ok(())
}

/// Strips SUID (`0o4000`) and SGID (`0o2000`) bits (`0o6000`) before restoring or creating files.
#[inline]
pub const fn strip_suid_sgid(mode: u32) -> u32 {
    mode & !0o6000
}

impl SandboxRoot {
    /// Creates and canonicalizes a sandbox root directory.
    pub fn new(root: impl AsRef<Path>) -> Result<Self, GateError> {
        let p = root.as_ref();
        fs::create_dir_all(p)?;
        let canonical_root = fs::canonicalize(p)?;
        if !canonical_root.is_dir() {
            return Err(GateError::ConfinementViolation(
                "sandbox root is not a directory".into(),
            ));
        }
        Ok(Self { canonical_root })
    }

    pub fn root(&self) -> &Path {
        &self.canonical_root
    }

    /// Resolves a relative path strictly beneath `self.canonical_root`.
    /// Rejects `..`, `/proc/self/fd`, Windows device prefixes, symlinks at any component,
    /// special files, and hardlinked regular files (`nlink > 1`).
    pub fn confine_relative(
        &self,
        rel_path: &str,
        allow_missing_leaf: bool,
    ) -> Result<PathBuf, GateError> {
        self.confine_relative_with_nlink_check(rel_path, allow_missing_leaf, None)
    }

    /// Same as `confine_relative`, allowing callers/tests on platforms without stable `nlink`
    /// metadata to supply an observed link count (on Unix, live `st_nlink` is ALWAYS enforced).
    pub fn confine_relative_with_nlink_check(
        &self,
        rel_path: &str,
        allow_missing_leaf: bool,
        observed_nlink: Option<u64>,
    ) -> Result<PathBuf, GateError> {
        validate_safe_text(rel_path)?;
        if rel_path.is_empty() {
            return Err(GateError::ConfinementViolation("empty relative path".into()));
        }

        let lower = rel_path.to_ascii_lowercase();
        if lower.contains("/proc/self/fd")
            || lower.contains("/proc/")
            || lower.contains("/dev/fd")
            || lower.contains("\\\\")
            || rel_path.contains('\\')
            || rel_path.contains(':')
            || rel_path.starts_with('/')
        {
            return Err(GateError::ConfinementViolation(format!(
                "forbidden path syntax or proc/fd escape: '{rel_path}'"
            )));
        }

        let p = Path::new(rel_path);
        let mut cur = self.canonical_root.clone();
        let mut components_seen = 0usize;

        for comp in p.components() {
            match comp {
                Component::Normal(seg) => {
                    let seg_str = seg.to_str().ok_or_else(|| {
                        GateError::ConfinementViolation("non-UTF8 path segment".into())
                    })?;
                    if seg_str.is_empty() || seg_str == "." || seg_str == ".." {
                        return Err(GateError::ConfinementViolation(format!(
                            "illegal segment '{seg_str}'"
                        )));
                    }
                    // Reject any `.git` component (GATE-01: prevents repo-config RCE via ScratchWrite/MutateFiles + GitStatus/GitDiff).
                    if seg_str.eq_ignore_ascii_case(".git") {
                        return Err(GateError::ConfinementViolation(format!(
                            "forbidden '.git' path component in '{rel_path}'"
                        )));
                    }
                    // Reject reserved Windows device names on all platforms for determinism.
                    let upper_stem = seg_str
                        .split('.')
                        .next()
                        .unwrap_or(seg_str)
                        .to_ascii_uppercase();
                    if matches!(
                        upper_stem.as_str(),
                        "CON" | "PRN" | "AUX" | "NUL" | "COM1" | "COM2" | "LPT1" | "LPT2"
                    ) {
                        return Err(GateError::ConfinementViolation(format!(
                            "reserved device name forbidden: '{seg_str}'"
                        )));
                    }

                    cur.push(seg);
                    components_seen += 1;

                    match fs::symlink_metadata(&cur) {
                        Ok(meta) => {
                            let mut info = FileSecurityInfo::from_metadata(&meta);
                            if let Some(obs) = observed_nlink {
                                info.nlink = info.nlink.max(obs);
                            }
                            verify_file_security_info(info, rel_path)?;

                            let canon = fs::canonicalize(&cur)?;
                            if !canon.starts_with(&self.canonical_root) {
                                return Err(GateError::ConfinementViolation(format!(
                                    "canonical path escaped sandbox root: '{rel_path}'"
                                )));
                            }
                        }
                        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                            if !allow_missing_leaf {
                                return Err(GateError::ConfinementViolation(format!(
                                    "path does not exist inside sandbox: '{rel_path}'"
                                )));
                            }
                        }
                        Err(err) => return Err(GateError::Io(err)),
                    }
                }
                Component::ParentDir => {
                    return Err(GateError::ConfinementViolation(format!(
                        "parent traversal '..' forbidden: '{rel_path}'"
                    )));
                }
                Component::RootDir | Component::Prefix(_) => {
                    return Err(GateError::ConfinementViolation(format!(
                        "absolute/prefixed path forbidden: '{rel_path}'"
                    )));
                }
                Component::CurDir => {
                    // Reject redundant '.' segments in normalized relative paths.
                    return Err(GateError::ConfinementViolation(format!(
                        "unnormalized '.' segment forbidden: '{rel_path}'"
                    )));
                }
            }
        }

        if components_seen == 0 {
            return Err(GateError::ConfinementViolation(
                "relative path resolved to sandbox root itself".into(),
            ));
        }

        if !cur.starts_with(&self.canonical_root) {
            return Err(GateError::ConfinementViolation(
                "resolved path outside canonical sandbox root".into(),
            ));
        }

        Ok(cur)
    }
}

/// Protected credential/config path patterns unconditionally denied to confined `@cli` subprocesses.
pub const CLI_LANDLOCK_DENIED_SUBSTRINGS: &[&str] = &[
    ".ssh",
    ".config/daehan",
    "gate_hmac.key",
    ".aws",
    ".gnupg",
    ".env",
];

/// Maximum stdout/stderr bytes captured from a single confined `@cli` turn (`256 KiB`).
const MAX_CONFINED_CLI_CAPTURE_BYTES: usize = 256 * 1024;

/// Returns `true` if `raw_path` references or traverses a protected credential/config target
/// blocked by `daehan-gated` Landlock confinement (`~/.ssh`, `~/.config/daehan`, `gate_hmac.key`,
/// `~/.aws`, `~/.gnupg`, `.env*`, or `..`).
#[must_use]
pub fn is_path_denied_by_cli_landlock(raw_path: &str) -> bool {
    let norm = raw_path.replace('\\', "/").to_ascii_lowercase();
    if norm.contains("..") {
        return true;
    }
    if norm.contains("/.ssh")
        || norm.starts_with(".ssh/")
        || norm == ".ssh"
        || norm.contains("~/.ssh")
        || norm.contains("/.config/daehan")
        || norm.contains("~/.config/daehan")
        || norm.contains("gate_hmac.key")
        || norm.contains("/.aws")
        || norm.contains("~/.aws")
        || norm.contains("/.gnupg")
        || norm.contains("~/.gnupg")
    {
        return true;
    }
    for seg in norm.split('/') {
        let trimmed = seg.trim_matches(['"', '\'', '=']);
        if trimmed == ".ssh"
            || trimmed == ".aws"
            || trimmed == ".gnupg"
            || trimmed == "gate_hmac.key"
            || trimmed == ".env"
            || trimmed.starts_with(".env.")
            || trimmed.ends_with("/.env")
        {
            return true;
        }
        // Also catch `--flag=/path/to/.env` or `--config=.env.local`
        if let Some((_, rhs)) = trimmed.split_once('=') {
            let rhs_clean = rhs.trim_matches(['"', '\'']);
            if rhs_clean == ".env"
                || rhs_clean.starts_with(".env.")
                || rhs_clean.ends_with("/.env")
                || rhs_clean.contains("/.ssh")
                || rhs_clean.contains(".config/daehan")
                || rhs_clean.contains("gate_hmac.key")
            {
                return true;
            }
        }
    }
    false
}

/// Fail-closed validation of [`SpawnConfinedReadOnlyCliPayload`] prior to spawning (`spec.md` §4.2.2).
pub fn validate_confined_cli_payload(
    payload: &SpawnConfinedReadOnlyCliPayload,
) -> Result<(PathBuf, PathBuf, PathBuf), GateError> {
    payload
        .validate_confinement()
        .map_err(|e| GateError::ConfinementViolation(format!("CLI confinement contract failed: {e}")))?;

    if is_path_denied_by_cli_landlock(&payload.resolved_binary_path)
        || is_path_denied_by_cli_landlock(&payload.empty_temp_cwd)
        || is_path_denied_by_cli_landlock(&payload.isolated_home_dir)
    {
        return Err(GateError::ConfinementViolation(
            "confined CLI path overlaps Landlock-denied credential directory".into(),
        ));
    }
    for flag in &payload.fixed_flags_argv {
        if is_path_denied_by_cli_landlock(flag) {
            return Err(GateError::ConfinementViolation(format!(
                "confined CLI flag references Landlock-denied path: '{flag}'"
            )));
        }
    }

    let bin_path = PathBuf::from(&payload.resolved_binary_path);
    let bin_meta = fs::symlink_metadata(&bin_path).map_err(|e| {
        GateError::ConfinementViolation(format!(
            "confined CLI binary '{}' unavailable: {e}",
            bin_path.display()
        ))
    })?;
    let bin_info = FileSecurityInfo::from_metadata(&bin_meta);
    if bin_info.is_special || (!bin_info.is_file && !bin_info.is_symlink) {
        return Err(GateError::ConfinementViolation(format!(
            "confined CLI binary '{}' is not a regular executable",
            bin_path.display()
        )));
    }
    let bin_canon = fs::canonicalize(&bin_path).map_err(|e| {
        GateError::ConfinementViolation(format!(
            "failed to canonicalize CLI binary '{}': {e}",
            bin_path.display()
        ))
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Some(parent) = bin_canon.parent() {
            if let Ok(pmeta) = fs::metadata(parent) {
                if (pmeta.permissions().mode() & 0o002) != 0 {
                    return Err(GateError::ConfinementViolation(format!(
                        "refusing CLI binary in world-writable directory '{}'",
                        parent.display()
                    )));
                }
            }
        }
    }

    let cwd_path = PathBuf::from(&payload.empty_temp_cwd);
    let cwd_meta = fs::symlink_metadata(&cwd_path).map_err(|e| {
        GateError::ConfinementViolation(format!(
            "confined CLI empty_temp_cwd '{}' missing: {e}",
            cwd_path.display()
        ))
    })?;
    let cwd_info = FileSecurityInfo::from_metadata(&cwd_meta);
    verify_file_security_info(cwd_info, &payload.empty_temp_cwd)?;
    if !cwd_info.is_dir {
        return Err(GateError::ConfinementViolation(
            "confined CLI empty_temp_cwd is not a directory".into(),
        ));
    }
    let mut cwd_entries = fs::read_dir(&cwd_path).map_err(GateError::Io)?;
    if cwd_entries.next().is_some() {
        return Err(GateError::ConfinementViolation(
            "confined CLI empty_temp_cwd must be empty (0 pre-existing files)".into(),
        ));
    }

    let home_path = PathBuf::from(&payload.isolated_home_dir);
    let home_meta = fs::symlink_metadata(&home_path).map_err(|e| {
        GateError::ConfinementViolation(format!(
            "confined CLI isolated_home_dir '{}' missing: {e}",
            home_path.display()
        ))
    })?;
    let home_info = FileSecurityInfo::from_metadata(&home_meta);
    verify_file_security_info(home_info, &payload.isolated_home_dir)?;
    if !home_info.is_dir {
        return Err(GateError::ConfinementViolation(
            "confined CLI isolated_home_dir is not a directory".into(),
        ));
    }

    let cwd_canon = fs::canonicalize(&cwd_path).map_err(GateError::Io)?;
    let home_canon = fs::canonicalize(&home_path).map_err(GateError::Io)?;
    if cwd_canon == home_canon {
        return Err(GateError::ConfinementViolation(
            "confined CLI empty_temp_cwd and isolated_home_dir must be distinct".into(),
        ));
    }

    Ok((bin_canon, cwd_canon, home_canon))
}

struct ConfinedChildKillGuard(Option<Child>);

impl ConfinedChildKillGuard {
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

impl Drop for ConfinedChildKillGuard {
    fn drop(&mut self) {
        self.kill_and_reap();
    }
}

fn read_bounded_pipe<R: Read>(mut reader: R, cap: usize) -> Vec<u8> {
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

/// Execution options for [`execute_confined_readonly_cli_with_options`].
///
/// Defaults are strictly **fail-closed** (`allow_sim_without_kernel_landlock: false`):
/// production execution requires a verified Linux kernel Landlock helper binary
/// (`daehan_landlock_exec`) and rejects execution whenever kernel Landlock cannot be applied.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConfinedCliExecOptions {
    /// Explicit path to compiled C11 `daehan_landlock_exec` helper binary.
    /// When `None` on Linux, auto-discovers `daehan_landlock_exec` adjacent to `current_exe()`.
    pub landlock_helper_bin: Option<PathBuf>,
    /// Explicit test/simulation opt-in (`false` by default; MUST stay `false` in production).
    /// Even when `true`, `landlock_enforced` is NEVER reported `true` unless the Linux kernel
    /// Landlock helper genuinely restricted the child process.
    pub allow_sim_without_kernel_landlock: bool,
}

#[cfg(target_os = "linux")]
const LANDLOCK_HELPER_BIN_NAME: &str = "daehan_landlock_exec";
const LANDLOCK_SETUP_FAILED_MARKER: &str = "DAEHAN_LANDLOCK_SETUP_FAILED:";
const LANDLOCK_HELPER_EXIT_CODE: i32 = 126;

#[cfg(target_os = "linux")]
fn discover_landlock_helper_path(explicit: Option<&Path>) -> Result<PathBuf, GateError> {
    if let Some(p) = explicit {
        return Ok(p.to_path_buf());
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join(LANDLOCK_HELPER_BIN_NAME);
            if sibling.is_file() {
                return Ok(sibling);
            }
        }
    }
    Err(GateError::ConfinementViolation(format!(
        "kernel Landlock helper '{LANDLOCK_HELPER_BIN_NAME}' not found (fail-closed; compile probes/daehan_landlock_exec.c or pass --landlock-helper-bin)"
    )))
}

#[cfg(target_os = "linux")]
fn verify_landlock_helper_binary(explicit: Option<&Path>) -> Result<PathBuf, GateError> {
    use std::os::unix::fs::PermissionsExt;

    let raw_helper = discover_landlock_helper_path(explicit)?;
    let meta = fs::symlink_metadata(&raw_helper).map_err(|e| {
        GateError::ConfinementViolation(format!(
            "kernel Landlock helper '{}' unavailable: {e}",
            raw_helper.display()
        ))
    })?;
    let info = FileSecurityInfo::from_metadata(&meta);
    if info.is_special || (!info.is_file && !info.is_symlink) {
        return Err(GateError::ConfinementViolation(format!(
            "kernel Landlock helper '{}' is not a regular executable",
            raw_helper.display()
        )));
    }
    let helper_canon = fs::canonicalize(&raw_helper).map_err(|e| {
        GateError::ConfinementViolation(format!(
            "failed to canonicalize Landlock helper '{}': {e}",
            raw_helper.display()
        ))
    })?;
    if let Some(parent) = helper_canon.parent() {
        if let Ok(pmeta) = fs::metadata(parent) {
            if (pmeta.permissions().mode() & 0o002) != 0 {
                return Err(GateError::ConfinementViolation(format!(
                    "refusing Landlock helper in world-writable directory '{}'",
                    parent.display()
                )));
            }
        }
    }

    let mut probe_cmd = Command::new(&helper_canon);
    probe_cmd
        .arg("--check-abi")
        .env_clear()
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = probe_cmd.spawn().map_err(|e| {
        GateError::ConfinementViolation(format!(
            "failed to spawn Landlock helper '{}' --check-abi: {e}",
            helper_canon.display()
        ))
    })?;
    let p_out = child.stdout.take();
    let p_err = child.stderr.take();
    let out_h = thread::spawn(move || p_out.map(|r| read_bounded_pipe(r, 4096)).unwrap_or_default());
    let err_h = thread::spawn(move || p_err.map(|r| read_bounded_pipe(r, 4096)).unwrap_or_default());

    let mut guard = ConfinedChildKillGuard::new(child);
    let deadline = Instant::now() + Duration::from_secs(3);
    let status = loop {
        match guard.as_mut().map(Child::try_wait) {
            Some(Ok(Some(st))) => {
                let _ = guard.0.take();
                break st;
            }
            Some(Ok(None)) => {
                if Instant::now() >= deadline {
                    guard.kill_and_reap();
                    let _ = out_h.join();
                    let _ = err_h.join();
                    return Err(GateError::ConfinementViolation(
                        "Landlock helper --check-abi timed out".into(),
                    ));
                }
                thread::sleep(Duration::from_millis(5));
            }
            Some(Err(e)) => {
                guard.kill_and_reap();
                let _ = out_h.join();
                let _ = err_h.join();
                return Err(GateError::ConfinementViolation(format!(
                    "Landlock helper --check-abi wait failed: {e}"
                )));
            }
            None => {
                return Err(GateError::ConfinementViolation(
                    "Landlock helper process missing".into(),
                ));
            }
        }
    };
    let out_bytes = out_h.join().unwrap_or_default();
    let err_bytes = err_h.join().unwrap_or_default();
    let out_str = String::from_utf8_lossy(&out_bytes);
    let err_str = String::from_utf8_lossy(&err_bytes);
    let abi_ok = status.success()
        && out_str
            .trim()
            .strip_prefix("DAEHAN_LANDLOCK_ABI=")
            .and_then(|v| v.parse::<u32>().ok())
            .is_some_and(|abi| abi >= 1);
    if !abi_ok {
        return Err(GateError::ConfinementViolation(format!(
            "kernel Landlock helper --check-abi failed (status={:?}, stderr={})",
            status.code(),
            redact_secrets(err_str.trim())
        )));
    }
    Ok(helper_canon)
}

#[cfg(not(target_os = "linux"))]
fn verify_landlock_helper_binary(_explicit: Option<&Path>) -> Result<PathBuf, GateError> {
    Err(GateError::ConfinementViolation(
        "kernel Landlock confinement unavailable on non-Linux host (fail-closed in production; explicit sim mode required for non-Linux tests)"
            .into(),
    ))
}

#[cfg(target_os = "linux")]
fn safe_extra_ro_dir_for_bin(bin_canon: &Path) -> Option<PathBuf> {
    let parent = bin_canon.parent()?;
    let parent_str = parent.to_str()?;
    // Standard system prefixes are already granted RO+EXEC by `daehan_landlock_exec`.
    if parent_str == "/usr"
        || parent_str.starts_with("/usr/")
        || parent_str == "/bin"
        || parent_str == "/sbin"
        || parent_str == "/lib"
        || parent_str == "/lib64"
    {
        return None;
    }
    // Never grant `/` or `/home` or `/root` or host `HOME` (or any ancestor of host `HOME`).
    if parent.components().count() < 3 || parent_str == "/home" || parent_str == "/root" {
        return None;
    }
    if let Some(host_home) = std::env::var_os("HOME") {
        let host_home_p = fs::canonicalize(Path::new(&host_home))
            .unwrap_or_else(|_| PathBuf::from(&host_home));
        if parent == host_home_p || host_home_p.starts_with(parent) {
            return None;
        }
    }
    if is_path_denied_by_cli_landlock(parent_str) {
        return None;
    }
    Some(parent.to_path_buf())
}

/// Spawn a manual-`@cli` subscription binary under strict production `daehan-gated` confinement
/// (`IpcGateOp::SpawnConfinedReadOnlyCli`, `allow_sim_without_kernel_landlock: false`).
///
/// Fails closed whenever real Linux kernel Landlock cannot be applied.
pub fn execute_confined_readonly_cli(
    payload: &SpawnConfinedReadOnlyCliPayload,
) -> Result<SpawnConfinedReadOnlyCliResult, GateError> {
    execute_confined_readonly_cli_with_options(payload, &ConfinedCliExecOptions::default())
}

/// Spawn a manual-`@cli` subscription binary under `daehan-gated` confinement (`IpcGateOp::SpawnConfinedReadOnlyCli`):
/// - `#![forbid(unsafe_code)]`, `0` shell invocation.
/// - Real Linux kernel Landlock (`PR_SET_NO_NEW_PRIVS` + `landlock_create_ruleset` + `landlock_add_rule`
///   + `landlock_restrict_self` + `execv`) via verified `daehan_landlock_exec` C11 helper.
/// - Fails closed in production (`allow_sim_without_kernel_landlock == false`) whenever kernel Landlock
///   cannot be enforced; NEVER returns `landlock_enforced: true` unless kernel Landlock actually ran.
/// - Empty `0700` `cwd`, isolated `HOME`/`XDG_CONFIG_HOME`, stripped host credential env vars.
/// - Prompt delivered strictly via `stdin` (`0` prompt bytes in `argv`).
/// - Bounded wall-clock timeout with RAII `ConfinedChildKillGuard` (`0` orphan PIDs) + `redact_secrets()`.
pub fn execute_confined_readonly_cli_with_options(
    payload: &SpawnConfinedReadOnlyCliPayload,
    options: &ConfinedCliExecOptions,
) -> Result<SpawnConfinedReadOnlyCliResult, GateError> {
    let (bin_canon, cwd_canon, home_canon) = validate_confined_cli_payload(payload)?;

    let landlock_helper = match verify_landlock_helper_binary(options.landlock_helper_bin.as_deref()) {
        Ok(helper_canon) => Some(helper_canon),
        Err(ll_err) => {
            if !options.allow_sim_without_kernel_landlock {
                return Err(ll_err);
            }
            None
        }
    };

    let (mut cmd, landlock_enforced) = if let Some(ref helper_canon) = landlock_helper {
        let mut c = Command::new(helper_canon);
        c.arg("--cwd")
            .arg(&cwd_canon)
            .arg("--home")
            .arg(&home_canon);
        #[cfg(target_os = "linux")]
        if let Some(ro_dir) = safe_extra_ro_dir_for_bin(&bin_canon) {
            c.arg("--ro").arg(ro_dir);
        }
        c.arg("--")
            .arg(&bin_canon)
            .args(&payload.fixed_flags_argv);
        (c, true)
    } else {
        let mut c = Command::new(&bin_canon);
        c.args(&payload.fixed_flags_argv);
        (c, false)
    };

    cmd.current_dir(&cwd_canon)
        .env_clear()
        .env("HOME", &home_canon)
        .env("XDG_CONFIG_HOME", &home_canon)
        .env("TMPDIR", &home_canon)
        .env("LANG", "C.UTF-8")
        .env("NO_COLOR", "1")
        .env("DAEHAN_CONFINED_CLI", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    if let Some(bin_dir) = bin_canon.parent() {
        cmd.env("PATH", bin_dir);
    }
    #[cfg(windows)]
    {
        for k in ["SystemRoot", "WINDIR", "PATHEXT", "COMSPEC"] {
            if let Ok(v) = std::env::var(k) {
                cmd.env(k, v);
            }
        }
        // Keep USERPROFILE isolated too on Windows so no host profile/credentials leak.
        cmd.env("USERPROFILE", &home_canon);
        cmd.env("APPDATA", &home_canon);
        cmd.env("LOCALAPPDATA", &home_canon);
        cmd.env("TEMP", &home_canon);
        cmd.env("TMP", &home_canon);
    }

    let mut child = cmd.spawn().map_err(|e| {
        GateError::Io(std::io::Error::new(
            e.kind(),
            format!("confined CLI spawn '{}' failed: {e}", bin_canon.display()),
        ))
    })?;

    let mut child_stdin = child.stdin.take();
    let child_stdout = child.stdout.take();
    let child_stderr = child.stderr.take();

    let stdout_handle = thread::spawn(move || {
        child_stdout
            .map(|r| read_bounded_pipe(r, MAX_CONFINED_CLI_CAPTURE_BYTES))
            .unwrap_or_default()
    });
    let stderr_handle = thread::spawn(move || {
        child_stderr
            .map(|r| read_bounded_pipe(r, MAX_CONFINED_CLI_CAPTURE_BYTES))
            .unwrap_or_default()
    });

    if let Some(mut sin) = child_stdin.take() {
        let _ = sin.write_all(payload.stdin_prompt_utf8.as_bytes());
        let _ = sin.flush();
        drop(sin);
    }

    let mut guard = ConfinedChildKillGuard::new(child);
    let turn_deadline = Instant::now() + Duration::from_millis(payload.turn_timeout_ms);
    let exit_code = loop {
        let status_opt = match guard.as_mut() {
            Some(c) => c.try_wait().map_err(GateError::Io)?,
            None => None,
        };
        if let Some(status) = status_opt {
            let _ = guard.0.take();
            break status.code().unwrap_or(-1);
        }
        if Instant::now() >= turn_deadline {
            guard.kill_and_reap();
            let _ = stdout_handle.join();
            let _ = stderr_handle.join();
            return Err(GateError::ConfinementViolation(format!(
                "confined CLI turn exceeded timeout ({} ms)",
                payload.turn_timeout_ms
            )));
        }
        thread::sleep(Duration::from_millis(5));
    };

    let raw_out = stdout_handle.join().unwrap_or_default();
    let raw_err = stderr_handle.join().unwrap_or_default();
    let raw_err_lossy = String::from_utf8_lossy(&raw_err);
    if landlock_enforced
        && exit_code == LANDLOCK_HELPER_EXIT_CODE
        && raw_err_lossy.contains(LANDLOCK_SETUP_FAILED_MARKER)
    {
        return Err(GateError::ConfinementViolation(format!(
            "kernel Landlock helper failed before exec: {}",
            redact_secrets(raw_err_lossy.trim())
        )));
    }
    let redacted_stdout_utf8 = redact_secrets(&String::from_utf8_lossy(&raw_out));
    let redacted_stderr_utf8 = redact_secrets(&raw_err_lossy);

    Ok(SpawnConfinedReadOnlyCliResult {
        request_id: payload.request_id,
        exit_code,
        landlock_enforced,
        redacted_stdout_utf8,
        redacted_stderr_utf8,
    })
}

/// fsyncs a directory on Unix (`File::open(dir)?.sync_all()`), and verifies directory presence
/// on non-Unix platforms where `File::open(dir)` cannot open a directory handle in safe stdlib.
pub fn sync_dir(dir: &Path) -> Result<(), GateError> {
    #[cfg(unix)]
    {
        let f = fs::File::open(dir)?;
        f.sync_all()?;
        Ok(())
    }
    #[cfg(not(unix))]
    {
        if !dir.is_dir() {
            return Err(GateError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("parent directory missing during sync_dir: {}", dir.display()),
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_traversal_proc_fd_and_hardlinks() {
        let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .join("target")
            .join("test_tmp")
            .join(format!("daehan_confine_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let root = SandboxRoot::new(&base).expect("create sandbox");

        assert!(root.confine_relative("../escape.txt", true).is_err());
        assert!(root.confine_relative("a/../../escape.txt", true).is_err());
        assert!(root.confine_relative("/proc/self/fd/3", true).is_err());
        assert!(root.confine_relative("sub/ok.txt", true).is_ok());

        let file_path = root.root().join("regular.txt");
        fs::write(&file_path, b"hello").unwrap();
        assert!(root.confine_relative("regular.txt", false).is_ok());
        assert!(matches!(
            root.confine_relative_with_nlink_check("regular.txt", false, Some(2)),
            Err(GateError::ConfinementViolation(_))
        ));

        assert_eq!(strip_suid_sgid(0o6755), 0o0755);
        assert_eq!(strip_suid_sgid(0o4755), 0o0755);
        assert_eq!(strip_suid_sgid(0o2644), 0o0644);

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn confined_cli_fails_closed_without_kernel_landlock_and_sim_reports_false() {
        let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .join("target")
            .join("test_tmp")
            .join(format!("daehan_landlock_failclosed_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let empty_cwd = base.join("empty_cwd");
        let iso_home = base.join("iso_home");
        fs::create_dir_all(&empty_cwd).expect("mkdir cwd");
        fs::create_dir_all(&iso_home).expect("mkdir home");

        let self_bin = std::env::current_exe().expect("current_exe");
        let payload = SpawnConfinedReadOnlyCliPayload {
            request_id: 7,
            vendor_id: "claude".to_owned(),
            resolved_binary_path: self_bin.to_string_lossy().into_owned(),
            fixed_flags_argv: vec!["--help".to_owned()],
            empty_temp_cwd: empty_cwd.to_string_lossy().into_owned(),
            isolated_home_dir: iso_home.to_string_lossy().into_owned(),
            stdin_prompt_utf8: "ping".to_owned(),
            ttfb_timeout_ms: 5_000,
            turn_timeout_ms: 15_000,
        };

        // 1. Production mode (default `allow_sim_without_kernel_landlock: false`) with missing
        //    Landlock helper (or non-Linux host) MUST fail closed with ConfinementViolation!
        let prod_opts = ConfinedCliExecOptions {
            landlock_helper_bin: Some(base.join("nonexistent_daehan_landlock_exec")),
            allow_sim_without_kernel_landlock: false,
        };
        let err = execute_confined_readonly_cli_with_options(&payload, &prod_opts)
            .expect_err("production mode MUST fail closed when kernel Landlock cannot be enforced");
        assert!(
            matches!(err, GateError::ConfinementViolation(_)),
            "expected ConfinementViolation, got {err:?}"
        );

        // 2. Explicit sim mode (`allow_sim_without_kernel_landlock: true`) runs confined
        //    environment/cwd/stdin/redaction AND MUST report `landlock_enforced: false`!
        let sim_opts = ConfinedCliExecOptions {
            landlock_helper_bin: Some(base.join("nonexistent_daehan_landlock_exec")),
            allow_sim_without_kernel_landlock: true,
        };
        let sim_res = execute_confined_readonly_cli_with_options(&payload, &sim_opts)
            .expect("explicit sim mode executes without kernel Landlock");
        assert!(
            !sim_res.landlock_enforced,
            "NEVER report landlock_enforced=true when kernel Landlock did not execute"
        );

        let _ = fs::remove_dir_all(&base);
    }
}
