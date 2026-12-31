// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Dual-prefix (`dht_` | `sbt_`) SHA-256 constant-time (`u8` XOR fold) token store, 4-bit RBAC
//! scope masks (`SCOPE_INFER=0x1`, `SCOPE_READ=0x2`, `SCOPE_MCP=0x4`, `SCOPE_ADMIN=0x8`),
//! Self-DoS-resistant auth failure limiter, per-token sliding-window rate limiter (`429`),
//! live disk reload, and `/healthz` HMAC-SHA256 helper (`#![forbid(unsafe_code)]`, `0` external crates).

use std::collections::{BTreeMap, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use daehan_core::{json_escape_str, parse_json, JsonValue};
use daehan_gate::{fill_os_random, from_hex_32, hmac_sha256, sha256, sync_dir, to_hex};

#[cfg(unix)]
use super::ros2_state::current_process_euid;
use super::ros2_state::open_regular_file_nofollow;

pub const MAX_TOKENS: usize = 64;
pub const TOKEN_PREFIX_DAEHAN: &str = "dht_";
pub const TOKEN_PREFIX_SAEBYEOK: &str = "sbt_";
pub const TOKEN_WIRE_LEN: usize = 4 + 8 + 1 + 64;
pub const MAX_AUTH_HEADER_BYTES: usize = 256;

/// 4-bit RBAC scope bitmask (`INFER | READ | MCP | ADMIN`).
pub const SCOPE_INFER: u8 = 0x1;
pub const SCOPE_READ: u8 = 0x2;
pub const SCOPE_MCP: u8 = 0x4;
pub const SCOPE_ADMIN: u8 = 0x8;
pub const SCOPE_MASK_ALL: u8 = 0xF;

pub const DEFAULT_AUTH_WINDOW_SECS: u64 = 60;
pub const DEFAULT_AUTH_MAX_FAILURES: usize = 10;
pub const DEFAULT_AUTH_LOCKOUT_SECS: u64 = 60;
pub const DEFAULT_TOKEN_RATE_WINDOW_SECS: u64 = 60;
pub const DEFAULT_TOKEN_RATE_LIMIT: usize = 120;

/// Constant-time 32-byte digest comparison via `u8` XOR fold with anti-elision barrier.
#[inline(never)]
#[must_use]
pub fn ct_eq_32_xor_fold(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    std::hint::black_box(diff) == 0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScopeMask(pub u8);

impl ScopeMask {
    #[must_use]
    pub const fn new(bits: u8) -> Self {
        Self(bits & SCOPE_MASK_ALL)
    }

    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }

    #[must_use]
    pub const fn has_all(self, required: u8) -> bool {
        let req = required & SCOPE_MASK_ALL;
        (self.0 & req) == req
    }

    pub fn parse(spec: &str) -> Result<Self, String> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Err("scope mask must not be empty".to_owned());
        }
        let mut bits = 0u8;
        for part in trimmed.split(',') {
            match part.trim().to_ascii_lowercase().as_str() {
                "infer" => bits |= SCOPE_INFER | SCOPE_READ,
                "infer-only" => bits |= SCOPE_INFER,
                "read" => bits |= SCOPE_READ,
                "mcp" => bits |= SCOPE_MCP | SCOPE_READ,
                "mcp-only" => bits |= SCOPE_MCP,
                "admin" => bits |= SCOPE_ADMIN | SCOPE_READ,
                "admin-only" => bits |= SCOPE_ADMIN,
                "all" => bits |= SCOPE_MASK_ALL,
                other => return Err(format!("unknown scope '{other}'")),
            }
        }
        if bits == 0 {
            return Err("scope mask resolved to 0".to_owned());
        }
        Ok(Self::new(bits))
    }

    #[must_use]
    pub fn format_names(self) -> String {
        let mut names = Vec::with_capacity(4);
        for (bit, label) in [(SCOPE_INFER, "infer"), (SCOPE_READ, "read"), (SCOPE_MCP, "mcp"), (SCOPE_ADMIN, "admin")] {
            if self.0 & bit != 0 {
                names.push(label);
            }
        }
        if names.is_empty() { "none".to_owned() } else { names.join(",") }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenRecord {
    pub token_id: String,
    pub device_label: String,
    pub scope_mask: ScopeMask,
    pub token_sha256: [u8; 32],
    pub created_unix_s: u64,
    pub expires_unix_s: Option<u64>,
    pub revoked_unix_s: Option<u64>,
    pub rate_limit_per_window: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct TokenStoreSnapshot {
    pub schema_version: u32,
    pub auth_epoch: u64,
    pub tokens: Vec<TokenRecord>,
}

impl Default for TokenStoreSnapshot {
    fn default() -> Self {
        Self { schema_version: 1, auth_epoch: 1, tokens: Vec::new() }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthenticatedPrincipal {
    pub token_id: String,
    pub device_label: String,
    pub scope_mask: ScopeMask,
    pub issued_epoch: u64,
    pub rate_limit_per_window: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthFailure {
    MissingToken,
    MalformedToken,
    InvalidToken,
    TokenRevoked,
    TokenExpired,
    RateLimited { retry_after_s: u64 },
}

impl AuthFailure {
    #[must_use]
    pub const fn http_status(&self) -> (u16, &'static str) {
        match self {
            Self::RateLimited { .. } => (429, "Too Many Requests"),
            _ => (401, "Unauthorized"),
        }
    }

    #[must_use]
    pub const fn error_code(&self) -> &'static str {
        match self {
            Self::MissingToken => "auth_missing",
            Self::MalformedToken => "auth_malformed",
            Self::InvalidToken => "auth_invalid",
            Self::TokenRevoked => "token_revoked",
            Self::TokenExpired => "token_expired",
            Self::RateLimited { .. } => "auth_rate_limited",
        }
    }
}

struct FailureState {
    timestamps: VecDeque<u64>,
    lockout_until: u64,
}

/// Self-DoS-resistant sliding-window auth failure limiter (valid tokens bypass lockout).
pub struct AuthFailureLimiter {
    window_secs: u64,
    max_failures: usize,
    lockout_secs: u64,
    state: Mutex<FailureState>,
}

impl AuthFailureLimiter {
    #[must_use]
    pub fn new(window_secs: u64, max_failures: usize, lockout_secs: u64) -> Self {
        Self {
            window_secs: window_secs.max(1),
            max_failures: max_failures.max(1),
            lockout_secs: lockout_secs.max(1),
            state: Mutex::new(FailureState { timestamps: VecDeque::with_capacity(max_failures + 1), lockout_until: 0 }),
        }
    }

    #[must_use]
    pub fn default_config() -> Self {
        Self::new(DEFAULT_AUTH_WINDOW_SECS, DEFAULT_AUTH_MAX_FAILURES, DEFAULT_AUTH_LOCKOUT_SECS)
    }

    pub fn record_failure(&self, now_unix_s: u64) -> Option<u64> {
        let Ok(mut st) = self.state.lock() else { return Some(self.lockout_secs); };
        if now_unix_s < st.lockout_until {
            return Some((st.lockout_until - now_unix_s).max(1));
        }
        let cutoff = now_unix_s.saturating_sub(self.window_secs);
        while st.timestamps.front().is_some_and(|&ts| ts <= cutoff) {
            st.timestamps.pop_front();
        }
        st.timestamps.push_back(now_unix_s);
        if st.timestamps.len() >= self.max_failures {
            st.lockout_until = now_unix_s.saturating_add(self.lockout_secs);
            return Some(self.lockout_secs);
        }
        None
    }
}

/// Per-token sliding-window request rate limiter returning `Err(retry_after_s)` (`429`) on excess.
pub struct PerTokenRateLimiter {
    window_secs: u64,
    default_limit: usize,
    buckets: Mutex<BTreeMap<String, VecDeque<u64>>>,
}

impl PerTokenRateLimiter {
    #[must_use]
    pub fn new(window_secs: u64, default_limit: usize) -> Self {
        Self { window_secs: window_secs.max(1), default_limit: default_limit.max(1), buckets: Mutex::new(BTreeMap::new()) }
    }

    #[must_use]
    pub fn default_config() -> Self {
        Self::new(DEFAULT_TOKEN_RATE_WINDOW_SECS, DEFAULT_TOKEN_RATE_LIMIT)
    }

    pub fn check_and_record(&self, token_id: &str, limit_override: Option<usize>, now_unix_s: u64) -> Result<(), u64> {
        let limit = limit_override.unwrap_or(self.default_limit).max(1);
        let Ok(mut map) = self.buckets.lock() else { return Err(self.window_secs); };
        if map.len() > MAX_TOKENS * 2 && !map.contains_key(token_id) {
            map.retain(|_, q| q.back().is_some_and(|&ts| now_unix_s.saturating_sub(ts) < self.window_secs));
        }
        let q = map.entry(token_id.to_owned()).or_default();
        let cutoff = now_unix_s.saturating_sub(self.window_secs);
        while q.front().is_some_and(|&ts| ts <= cutoff) {
            q.pop_front();
        }
        if q.len() >= limit {
            let oldest = q.front().copied().unwrap_or(now_unix_s);
            return Err(oldest.saturating_add(self.window_secs).saturating_sub(now_unix_s).max(1));
        }
        q.push_back(now_unix_s);
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DiskFileStamp {
    dev: u64,
    ino: u64,
    len: u64,
    mtime_sec: i64,
    mtime_nsec: i64,
}

pub struct TokenStore {
    path: Option<PathBuf>,
    io_lock: Mutex<()>,
    last_disk_stamp: Mutex<Option<DiskFileStamp>>,
    snapshot: RwLock<TokenStoreSnapshot>,
}

impl TokenStore {
    #[must_use]
    pub fn in_memory(snapshot: TokenStoreSnapshot) -> Self {
        Self { path: None, io_lock: Mutex::new(()), last_disk_stamp: Mutex::new(None), snapshot: RwLock::new(snapshot) }
    }

    pub fn load_from_file(path: &Path, create_if_missing: bool) -> Result<Self, String> {
        if !path.exists() {
            if create_if_missing {
                let snap = TokenStoreSnapshot::default();
                write_file_atomic_0600(path, serialize_snapshot_json(&snap).as_bytes())?;
                let (_, stamp) = read_secure_file_with_stamp(path)?;
                return Ok(Self {
                    path: Some(path.to_path_buf()),
                    io_lock: Mutex::new(()),
                    last_disk_stamp: Mutex::new(Some(stamp)),
                    snapshot: RwLock::new(snap),
                });
            }
            return Err(format!("token store not found: {}", path.display()));
        }
        let (raw, stamp) = read_secure_file_with_stamp(path)?;
        Ok(Self {
            path: Some(path.to_path_buf()),
            io_lock: Mutex::new(()),
            last_disk_stamp: Mutex::new(Some(stamp)),
            snapshot: RwLock::new(parse_snapshot_json(&raw)?),
        })
    }

    fn refresh_from_disk_if_changed(&self) -> Result<(), String> {
        let Some(ref path) = self.path else { return Ok(()); };
        let (_, meta) = open_regular_file_nofollow(path)?;
        let stamp = verify_secure_fd_metadata(&meta, path)?;
        if self.last_disk_stamp.lock().is_ok_and(|g| *g == Some(stamp)) {
            return Ok(());
        }
        let _io = self.io_lock.lock().map_err(|_| "token store io lock poisoned".to_owned())?;
        let (raw, stamp2) = read_secure_file_with_stamp(path)?;
        let new_snap = parse_snapshot_json(&raw)?;
        if let Ok(mut snap) = self.snapshot.write() { *snap = new_snap; }
        if let Ok(mut guard) = self.last_disk_stamp.lock() { *guard = Some(stamp2); }
        Ok(())
    }

    pub fn issue_token_with_prefix(
        &self,
        prefix: &str,
        device_label: &str,
        scope_mask: ScopeMask,
        ttl_days: Option<u64>,
        rate_limit_per_window: Option<usize>,
        now_unix_s: u64,
    ) -> Result<(String, TokenRecord), String> {
        if prefix != TOKEN_PREFIX_DAEHAN && prefix != TOKEN_PREFIX_SAEBYEOK {
            return Err(format!("unsupported token prefix '{prefix}' (expected dht_ or sbt_)"));
        }
        validate_device_label(device_label)?;
        if scope_mask.bits() == 0 {
            return Err("scope_mask must have at least one permission bit set".to_owned());
        }
        let mut entropy = [0u8; 36];
        fill_os_random(&mut entropy)?;
        let token_id = to_hex(&entropy[..4]);
        let plaintext = format!("{prefix}{token_id}_{}", to_hex(&entropy[4..]));
        let digest = sha256(plaintext.as_bytes());
        entropy.fill(0);
        std::hint::black_box(&entropy);

        let record = TokenRecord {
            token_id,
            device_label: device_label.to_owned(),
            scope_mask,
            token_sha256: digest,
            created_unix_s: now_unix_s,
            expires_unix_s: ttl_days.map(|d| now_unix_s.saturating_add(d.saturating_mul(86_400))),
            revoked_unix_s: None,
            rate_limit_per_window,
        };
        let _io = self.io_lock.lock().map_err(|_| "token store io lock poisoned".to_owned())?;
        let mut working = match self.path {
            Some(ref p) if p.exists() => parse_snapshot_json(&read_secure_file_with_stamp(p)?.0)?,
            _ => self.snapshot.read().map_err(|_| "lock poisoned")?.clone(),
        };
        if working.tokens.len() >= MAX_TOKENS {
            return Err(format!("token store limit reached (MAX_TOKENS={MAX_TOKENS})"));
        }
        working.auth_epoch = working.auth_epoch.saturating_add(1);
        working.tokens.push(record.clone());
        self.persist_working(working)?;
        Ok((plaintext, record))
    }

    pub fn revoke_token(&self, token_id: &str, now_unix_s: u64) -> Result<bool, String> {
        let _io = self.io_lock.lock().map_err(|_| "token store io lock poisoned".to_owned())?;
        let mut working = self.snapshot.read().map_err(|_| "lock poisoned")?.clone();
        let mut changed = false;
        for rec in &mut working.tokens {
            if rec.token_id == token_id && rec.revoked_unix_s.is_none() {
                rec.revoked_unix_s = Some(now_unix_s);
                working.auth_epoch = working.auth_epoch.saturating_add(1);
                changed = true;
                break;
            }
        }
        if changed {
            self.persist_working(working)?;
        }
        Ok(changed)
    }

    fn persist_working(&self, working: TokenStoreSnapshot) -> Result<(), String> {
        if let Some(ref p) = self.path {
            write_file_atomic_0600(p, serialize_snapshot_json(&working).as_bytes())?;
            let (_, stamp) = read_secure_file_with_stamp(p)?;
            if let Ok(mut g) = self.last_disk_stamp.lock() { *g = Some(stamp); }
        }
        if let Ok(mut snap) = self.snapshot.write() { *snap = working; }
        Ok(())
    }

    pub fn verify_raw_token(&self, raw_token: &str, now_unix_s: u64) -> Result<AuthenticatedPrincipal, AuthFailure> {
        if self.refresh_from_disk_if_changed().is_err() {
            return Err(AuthFailure::InvalidToken);
        }
        let ok_pfx = raw_token.starts_with(TOKEN_PREFIX_DAEHAN) || raw_token.starts_with(TOKEN_PREFIX_SAEBYEOK);
        if raw_token.len() != TOKEN_WIRE_LEN || !ok_pfx {
            let _ = sha256(raw_token.as_bytes());
            return Err(AuthFailure::MalformedToken);
        }
        let candidate = sha256(raw_token.as_bytes());
        let Ok(snap) = self.snapshot.read() else { return Err(AuthFailure::InvalidToken); };
        let mut matched_idx: Option<usize> = None;
        for (idx, rec) in snap.tokens.iter().enumerate() {
            if ct_eq_32_xor_fold(&candidate, &rec.token_sha256) {
                matched_idx = Some(idx);
            }
        }
        let rec = matched_idx.map(|i| &snap.tokens[i]).ok_or(AuthFailure::InvalidToken)?;
        if rec.revoked_unix_s.is_some() { return Err(AuthFailure::TokenRevoked); }
        if rec.expires_unix_s.is_some_and(|exp| now_unix_s >= exp) { return Err(AuthFailure::TokenExpired); }
        Ok(AuthenticatedPrincipal {
            token_id: rec.token_id.clone(),
            device_label: rec.device_label.clone(),
            scope_mask: rec.scope_mask,
            issued_epoch: snap.auth_epoch,
            rate_limit_per_window: rec.rate_limit_per_window,
        })
    }

    pub fn authenticate_headers(
        &self,
        limiter: &AuthFailureLimiter,
        authorization: Option<&str>,
        x_api_key: Option<&str>,
        x_goog_api_key: Option<&str>,
        now_unix_s: u64,
    ) -> Result<AuthenticatedPrincipal, AuthFailure> {
        let res = extract_bearer_or_api_key(authorization, x_api_key, x_goog_api_key)
            .and_then(|raw| self.verify_raw_token(raw, now_unix_s));
        match res {
            Ok(p) => Ok(p),
            Err(err) => match limiter.record_failure(now_unix_s) {
                Some(retry_after_s) => Err(AuthFailure::RateLimited { retry_after_s }),
                None => Err(err),
            },
        }
    }
}

pub fn extract_bearer_or_api_key<'a>(
    authorization: Option<&'a str>,
    x_api_key: Option<&'a str>,
    x_goog_api_key: Option<&'a str>,
) -> Result<&'a str, AuthFailure> {
    if let Some(auth) = authorization {
        if auth.len() > MAX_AUTH_HEADER_BYTES { return Err(AuthFailure::MalformedToken); }
        let mut parts = auth.splitn(2, ' ');
        let (scheme, token) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""));
        if !scheme.eq_ignore_ascii_case("bearer")
            || token.is_empty()
            || token.bytes().any(|b| b.is_ascii_whitespace() || b.is_ascii_control())
        {
            return Err(AuthFailure::MalformedToken);
        }
        return Ok(token);
    }
    for key_hdr in [x_api_key, x_goog_api_key].into_iter().flatten() {
        if key_hdr.len() > MAX_AUTH_HEADER_BYTES
            || key_hdr.is_empty()
            || key_hdr.bytes().any(|b| b.is_ascii_whitespace() || b.is_ascii_control())
        {
            return Err(AuthFailure::MalformedToken);
        }
        return Ok(key_hdr);
    }
    Err(AuthFailure::MissingToken)
}

pub fn validate_device_label(label: &str) -> Result<(), String> {
    let b = label.as_bytes();
    if !(2..=32).contains(&b.len()) || !matches!(b[0], b'a'..=b'z' | b'0'..=b'9') {
        return Err("device label must be 2..=32 chars starting with [a-z0-9]".to_owned());
    }
    if b[1..].iter().any(|c| !matches!(c, b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_')) {
        return Err("device label contains invalid character".to_owned());
    }
    Ok(())
}

pub fn load_or_create_health_hmac_key(path: &Path) -> Result<[u8; 32], String> {
    if path.exists() {
        let (file, meta) = open_regular_file_nofollow(path)?;
        verify_secure_fd_metadata(&meta, path)?;
        let mut data = Vec::with_capacity((meta.len() as usize).min(256));
        file.take(4096).read_to_end(&mut data).map_err(|e| format!("read HMAC key: {e}"))?;
        if data.len() == 32 {
            let mut key = [0u8; 32];
            key.copy_from_slice(&data);
            return Ok(key);
        }
        let s = String::from_utf8(data).map_err(|_| "invalid health HMAC key file".to_owned())?;
        return from_hex_32(s.trim()).ok_or_else(|| "health HMAC key must be 64 hex or 32 bytes".to_owned());
    }
    let mut key = [0u8; 32];
    fill_os_random(&mut key)?;
    write_file_atomic_0600(path, format!("{}\n", to_hex(&key)).as_bytes())?;
    Ok(key)
}

pub fn load_bearer_token_file_strict(path: &Path) -> Result<String, String> {
    let (file, meta) = open_regular_file_nofollow(path)?;
    verify_secure_fd_metadata(&meta, path)?;
    if meta.len() > 1024 {
        return Err(format!("token file '{}' exceeds 1024-byte limit", path.display()));
    }
    let mut raw = String::new();
    file.take(1025).read_to_string(&mut raw).map_err(|e| format!("read token file: {e}"))?;
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.bytes().any(|b| b.is_ascii_whitespace() || b.is_ascii_control()) {
        return Err(format!("token file '{}' must contain one valid token line", path.display()));
    }
    Ok(trimmed.to_owned())
}

pub fn compute_healthz_hmac(key: &[u8; 32], raw_nonce: &str) -> Result<(String, String), &'static str> {
    let bytes = raw_nonce.as_bytes();
    if !(32..=64).contains(&bytes.len()) || !bytes.iter().all(u8::is_ascii_hexdigit) {
        return Err("invalid_nonce");
    }
    let nonce_lower = raw_nonce.to_ascii_lowercase();
    let mut preimage = Vec::with_capacity(20 + nonce_lower.len());
    preimage.extend_from_slice(b"saebyeok-healthz-v1:");
    preimage.extend_from_slice(nonce_lower.as_bytes());
    Ok((nonce_lower, to_hex(&hmac_sha256(key, &preimage))))
}

#[must_use]
pub fn scrub_token_secrets(input: &str) -> String {
    let mut current = input.to_owned();
    for prefix in [TOKEN_PREFIX_DAEHAN, TOKEN_PREFIX_SAEBYEOK] {
        if !current.contains(prefix) { continue; }
        let bytes = current.as_bytes();
        let mut out = String::with_capacity(current.len());
        let mut cursor = 0usize;
        while cursor < bytes.len() {
            let Some(rel) = current[cursor..].find(prefix) else {
                out.push_str(&current[cursor..]);
                break;
            };
            let pos = cursor + rel;
            out.push_str(&current[cursor..pos]);
            if pos + TOKEN_WIRE_LEN <= bytes.len() {
                let c = &bytes[pos..pos + TOKEN_WIRE_LEN];
                if c[12] == b'_' && c[4..12].iter().all(u8::is_ascii_hexdigit) && c[13..TOKEN_WIRE_LEN].iter().all(u8::is_ascii_hexdigit) {
                    out.push_str(&current[pos..pos + 13]);
                    out.push_str("[REDACTED]");
                    cursor = pos + TOKEN_WIRE_LEN;
                    continue;
                }
            }
            out.push_str(prefix);
            cursor = pos + prefix.len();
        }
        current = out;
    }
    current
}

#[must_use]
pub fn now_unix_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

static TMP_FILE_SEQ: AtomicU64 = AtomicU64::new(1);

fn verify_secure_fd_metadata(meta: &fs::Metadata, path: &Path) -> Result<DiskFileStamp, String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        if meta.permissions().mode() & 0o077 != 0 {
            return Err(format!("insecure permissions on '{}' (must be 0600)", path.display()));
        }
        if let Some(euid) = current_process_euid() {
            if meta.uid() != euid {
                return Err(format!("owner UID mismatch on '{}'", path.display()));
            }
        }
        Ok(DiskFileStamp { dev: meta.dev(), ino: meta.ino(), len: meta.len(), mtime_sec: meta.mtime(), mtime_nsec: meta.mtime_nsec() })
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        let mt = meta.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).unwrap_or_default();
        Ok(DiskFileStamp { dev: 0, ino: 0, len: meta.len(), mtime_sec: mt.as_secs() as i64, mtime_nsec: i64::from(mt.subsec_nanos()) })
    }
}

fn read_secure_file_with_stamp(path: &Path) -> Result<(String, DiskFileStamp), String> {
    let (file, meta) = open_regular_file_nofollow(path)?;
    let stamp = verify_secure_fd_metadata(&meta, path)?;
    if meta.len() > 2 * 1024 * 1024 {
        return Err(format!("security file '{}' exceeds 2 MiB ceiling", path.display()));
    }
    let mut raw = String::with_capacity((meta.len() as usize).min(65_536));
    file.take(2 * 1024 * 1024 + 1).read_to_string(&mut raw).map_err(|e| format!("read '{}': {e}", path.display()))?;
    Ok((raw, stamp))
}

fn write_file_atomic_0600(path: &Path, content: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty() && !p.exists()) {
        fs::create_dir_all(parent).map_err(|e| format!("create dir '{}': {e}", parent.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
        }
    }
    let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("store");
    let tmp_path = path.with_file_name(format!(".{fname}.tmp.{}.{}", std::process::id(), TMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed)));
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(&tmp_path).map_err(|e| format!("create temp: {e}"))?;
    if let Err(e) = file.write_all(content).and_then(|()| file.sync_all()) {
        drop(file);
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("write temp: {e}"));
    }
    drop(file);
    #[cfg(not(unix))]
    if path.exists() { let _ = fs::remove_file(path); }
    if let Err(e) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("atomic rename failed: {e}"));
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) { let _ = sync_dir(parent); }
    Ok(())
}

fn serialize_snapshot_json(snap: &TokenStoreSnapshot) -> String {
    let entries: Vec<String> = snap.tokens.iter().map(|r| {
        let opt_u = |o: Option<u64>| o.map_or_else(|| "null".to_owned(), |v| v.to_string());
        let rl = r.rate_limit_per_window.map_or_else(|| "null".to_owned(), |v| v.to_string());
        format!(
            "    {{\"token_id\":{},\"device_label\":{},\"scope_mask\":{},\"scopes\":{},\"token_sha256\":{},\"created_unix_s\":{},\"expires_unix_s\":{},\"revoked_unix_s\":{},\"rate_limit_per_window\":{rl}}}",
            json_escape_str(&r.token_id), json_escape_str(&r.device_label), r.scope_mask.bits(),
            json_escape_str(&r.scope_mask.format_names()), json_escape_str(&to_hex(&r.token_sha256)),
            r.created_unix_s, opt_u(r.expires_unix_s), opt_u(r.revoked_unix_s)
        )
    }).collect();
    format!("{{\n  \"schema_version\": {},\n  \"auth_epoch\": {},\n  \"tokens\": [\n{}\n  ]\n}}\n", snap.schema_version, snap.auth_epoch, entries.join(",\n"))
}

fn parse_snapshot_json(raw: &str) -> Result<TokenStoreSnapshot, String> {
    let root = parse_json(raw).map_err(|e| format!("invalid token store JSON: {e}"))?;
    let arr = root.get("tokens").and_then(JsonValue::as_array).ok_or("missing 'tokens' array")?;
    if arr.len() > MAX_TOKENS { return Err(format!("token store exceeds MAX_TOKENS={MAX_TOKENS}")); }
    let mut tokens = Vec::with_capacity(arr.len());
    for item in arr {
        let token_id = item.get("token_id").and_then(JsonValue::as_str).ok_or("missing token_id")?.to_owned();
        let device_label = item.get("device_label").and_then(JsonValue::as_str).ok_or("missing device_label")?.to_owned();
        let mask_bits = u8::try_from(item.get("scope_mask").or_else(|| item.get("role_mask")).and_then(JsonValue::as_u64).ok_or("missing scope_mask")?)
            .map_err(|_| "scope_mask out of u8 range")?;
        if mask_bits == 0 || (mask_bits & !SCOPE_MASK_ALL) != 0 {
            return Err(format!("invalid 4-bit scope_mask 0x{mask_bits:02x}"));
        }
        let token_sha256 = from_hex_32(item.get("token_sha256").and_then(JsonValue::as_str).ok_or("missing token_sha256")?)
            .ok_or("invalid 64-hex token_sha256")?;
        tokens.push(TokenRecord {
            token_id,
            device_label,
            scope_mask: ScopeMask::new(mask_bits),
            token_sha256,
            created_unix_s: item.get("created_unix_s").and_then(JsonValue::as_u64).unwrap_or(0),
            expires_unix_s: item.get("expires_unix_s").and_then(JsonValue::as_u64),
            revoked_unix_s: item.get("revoked_unix_s").and_then(JsonValue::as_u64),
            rate_limit_per_window: item.get("rate_limit_per_window").and_then(JsonValue::as_u64).and_then(|v| usize::try_from(v).ok()),
        });
    }
    Ok(TokenStoreSnapshot {
        schema_version: root.get("schema_version").and_then(JsonValue::as_u64).unwrap_or(1) as u32,
        auth_epoch: root.get("auth_epoch").and_then(JsonValue::as_u64).unwrap_or(1),
        tokens,
    })
}
