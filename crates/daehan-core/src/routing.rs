// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure zero-I/O external egress firewall (`OutboundLeakGuard`), generalized secret/OAuth/header
//! scrubber (`redact_secrets`), `< 5 ms` failover [`ProviderCircuitBreaker`], and hybrid
//! [`CascadeRouterPolicy`] (`docs/INVARIANTS.md` Clauses 19 & 20; `#![forbid(unsafe_code)]`, `0` OS I/O).

use daehan_contract::{
    CascadeRouteMode, EgressVerdict, ProviderKind, ProviderOrigin, TaintLevel,
};

use crate::backend_port::BackendChatMessage;

/// Domain-neutral redaction mask (`"••••"`) blocking external egress of masked sensitive inputs.
pub const REDACTED_INPUT_MASK: &str = "\u{2022}\u{2022}\u{2022}\u{2022}";
/// Replacement token substituted by [`redact_secrets`].
pub const SECRET_REDACTION_MARKER: &str = "[REDACTED]";
/// Cooldown step 0 (`30 s`) for [`ProviderCircuitBreaker`] (`spec.md` §4.2.3).
pub const CIRCUIT_COOLDOWN_STEP0_MS: u64 = 30_000;
/// Cooldown step 1 (`120 s`) for [`ProviderCircuitBreaker`] (`spec.md` §4.2.3).
pub const CIRCUIT_COOLDOWN_STEP1_MS: u64 = 120_000;
/// Cooldown step 2 (`600 s`) for [`ProviderCircuitBreaker`] (`spec.md` §4.2.3).
pub const CIRCUIT_COOLDOWN_STEP2_MS: u64 = 600_000;
/// Consecutive TTFB timeout threshold before tripping [`ProviderCircuitBreaker`] (`2`).
pub const CIRCUIT_MAX_CONSECUTIVE_TTFB_TIMEOUTS: u8 = 2;

#[inline]
fn is_token_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'/')
}

#[inline]
fn is_word_boundary_prev(bytes: &[u8], idx: usize) -> bool {
    if idx == 0 {
        return true;
    }
    let prev = bytes[idx - 1];
    !prev.is_ascii_alphanumeric() && !matches!(prev, b'_' | b'-' | b':')
}

/// Detect whether `text` starting at byte `idx` begins a secret/OAuth/API token and return its
/// byte length, or `None` if no secret token begins at `idx`.
fn match_secret_token_at(text: &str, idx: usize) -> Option<(usize, &'static str)> {
    let bytes = text.as_bytes();
    if !is_word_boundary_prev(bytes, idx) {
        return None;
    }
    let tail = &text[idx..];
    let tail_bytes = tail.as_bytes();

    // 1. Explicit high-entropy token prefixes (`spec.md` §4.2.6)
    let prefix_rules: &[(&str, usize, &'static str)] = &[
        ("github_pat_", 20, "github_pat_*"),
        ("sk-ant-", 14, "sk-ant-*"),
        ("sk-", 12, "sk-*"),
        ("ya29.", 12, "ya29.*"),
        ("ghp_", 16, "ghp_*"),
        ("AKIA", 16, "AKIA*"),
        ("AIza", 20, "AIza*"),
    ];
    for &(prefix, min_total_len, label) in prefix_rules {
        if tail.starts_with(prefix) {
            let mut end = prefix.len();
            while end < tail_bytes.len() && is_token_char(tail_bytes[end]) && tail_bytes[end] != b'/' {
                end += 1;
            }
            if end >= min_total_len {
                return Some((end, label));
            }
        }
    }

    // 2. Google OAuth2 refresh token `1//<token>` (guarded by `is_word_boundary_prev` so `http://` never matches)
    if tail.starts_with("1//") {
        let mut end = 3usize;
        while end < tail_bytes.len()
            && (tail_bytes[end].is_ascii_alphanumeric()
                || matches!(tail_bytes[end], b'_' | b'-'))
        {
            end += 1;
        }
        if end >= 11 {
            return Some((end, "1//*"));
        }
    }

    // 3. JWT (`eyJ<header>.<payload>[.<sig>]`)
    if tail.starts_with("eyJ") {
        let mut end = 3usize;
        let mut dots = 0usize;
        while end < tail_bytes.len()
            && (tail_bytes[end].is_ascii_alphanumeric()
                || matches!(tail_bytes[end], b'_' | b'-' | b'.'))
        {
            if tail_bytes[end] == b'.' {
                dots += 1;
            }
            end += 1;
        }
        if end >= 20 && dots >= 1 {
            return Some((end, "eyJ*"));
        }
    }

    None
}

/// Match sensitive HTTP auth headers or `Bearer ` credentials starting at `idx`, returning
/// `(prefix_keep_bytes, secret_span_bytes, rule_label)`.
fn match_header_or_bearer_at(text: &str, idx: usize) -> Option<(usize, usize, &'static str)> {
    let bytes = text.as_bytes();
    if !is_word_boundary_prev(bytes, idx) {
        return None;
    }
    let tail = &text[idx..];
    let tail_bytes = tail.as_bytes();

    // Header rules (`Authorization:`, `x-api-key:`, `x-goog-api-key:`)
    let header_rules: &[(&str, &'static str)] = &[
        ("authorization:", "Authorization:"),
        ("x-api-key:", "x-api-key:"),
        ("x-goog-api-key:", "x-goog-api-key:"),
    ];
    for &(hdr_low, label) in header_rules {
        if tail.len() > hdr_low.len()
            && tail
                .get(..hdr_low.len())
                .is_some_and(|p| p.eq_ignore_ascii_case(hdr_low))
        {
            let mut ws_end = hdr_low.len();
            while ws_end < tail_bytes.len() && matches!(tail_bytes[ws_end], b' ' | b'\t') {
                ws_end += 1;
            }
            let mut val_end = ws_end;
            // For `Authorization: Bearer <tok>`, preserve `"Authorization: "` and redact the scheme+value up to EOL/quote/comma
            while val_end < tail_bytes.len()
                && !matches!(
                    tail_bytes[val_end],
                    b'\r' | b'\n' | b'"' | b'\'' | b',' | b';' | b'}'
                )
            {
                val_end += 1;
            }
            if val_end > ws_end {
                let candidate_val = tail[ws_end..val_end].trim();
                if candidate_val != SECRET_REDACTION_MARKER && !candidate_val.is_empty() {
                    return Some((ws_end, val_end - ws_end, label));
                }
            }
        }
    }

    // Standalone `Bearer <token>`
    if tail.len() > 7 && tail.get(..7).is_some_and(|p| p.eq_ignore_ascii_case("bearer ")) {
        let mut ws_end = 7usize;
        while ws_end < tail_bytes.len() && tail_bytes[ws_end] == b' ' {
            ws_end += 1;
        }
        let mut tok_end = ws_end;
        while tok_end < tail_bytes.len()
            && !tail_bytes[tok_end].is_ascii_whitespace()
            && !matches!(tail_bytes[tok_end], b'"' | b'\'' | b',' | b';' | b'}')
        {
            tok_end += 1;
        }
        if tok_end >= ws_end + 6 && &tail[ws_end..tok_end] != SECRET_REDACTION_MARKER {
            return Some((ws_end, tok_end - ws_end, "Bearer "));
        }
    }

    None
}

/// Generalized zero-regex-crate secret, OAuth, PEM key, and auth-header scrubber (`U3-2`).
///
/// Redacts `ya29.*`, `1//*`, `ghp_*`, `github_pat_*`, `AKIA*`, `sk-ant-*`, `sk-*`, `AIza*`,
/// `eyJ*` JWTs, `Bearer <tok>`, `Authorization:`, `x-api-key:`, `x-goog-api-key:`, and PEM
/// `PRIVATE KEY` blocks.
#[must_use]
pub fn redact_secrets(input: &str) -> String {
    if input.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(input.len());
    let mut idx = 0usize;

    while idx < input.len() {
        let tail = &input[idx..];

        // 1. PEM private key block (`-----BEGIN ... PRIVATE KEY-----`)
        if tail.starts_with("-----BEGIN ") {
            if let Some(line_end) = tail.find("-----") {
                let _ = line_end;
                let header_probe = &tail[..tail.len().min(64)];
                if header_probe.contains("PRIVATE KEY-----") {
                    out.push_str(SECRET_REDACTION_MARKER);
                    if let Some(end_pos) = tail.find("-----END ") {
                        let after_end = &tail[end_pos + 9..];
                        if let Some(close_dashes) = after_end.find("-----") {
                            idx += end_pos + 9 + close_dashes + 5;
                            continue;
                        }
                    }
                    break;
                }
            }
        }

        // 2. Auth headers & `Bearer ` tokens
        if let Some((keep_len, redact_len, _)) = match_header_or_bearer_at(input, idx) {
            out.push_str(&input[idx..idx + keep_len]);
            out.push_str(SECRET_REDACTION_MARKER);
            idx += keep_len + redact_len;
            continue;
        }

        // 3. Prefix / OAuth / JWT tokens
        if let Some((tok_len, _)) = match_secret_token_at(input, idx) {
            out.push_str(SECRET_REDACTION_MARKER);
            idx += tok_len;
            continue;
        }

        let ch = tail.chars().next().expect("idx < input.len()");
        out.push(ch);
        idx += ch.len_utf8();
    }
    out
}

/// Detect the first secret, password, `.env`, SSH key, or `gate_hmac.key` pattern inside `text`.
#[must_use]
pub fn detect_secret_or_credential_pattern(text: &str) -> Option<&'static str> {
    if text.is_empty() {
        return None;
    }
    if text.contains(REDACTED_INPUT_MASK) {
        return Some("REDACTED_INPUT_MASK");
    }
    let lower = text.to_ascii_lowercase();
    for &(needle, label) in &[
        ("private key-----", "PRIVATE_KEY"),
        ("gate_hmac.key", "gate_hmac.key"),
        (".ssh/id_rsa", "ssh_private_key_path"),
        (".ssh/id_ed25519", "ssh_private_key_path"),
        ("openssh private key", "OPENSSH_PRIVATE_KEY"),
    ] {
        if lower.contains(needle) {
            return Some(label);
        }
    }

    // Check `.env`-style secret assignments (`*_KEY=...`, `*_SECRET=...`, `*_TOKEN=...`, `PASSWORD=...`)
    for raw_line in text.lines() {
        let trimmed = raw_line.trim();
        let line = trimmed.strip_prefix("export ").unwrap_or(trimmed);
        if let Some((lhs, rhs)) = line.split_once('=') {
            let key = lhs.trim();
            let val = rhs.trim().trim_matches(['"', '\'']);
            if !key.is_empty()
                && val.len() >= 6
                && key
                    .bytes()
                    .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
                && (key.ends_with("_API_KEY")
                    || key.ends_with("_SECRET")
                    || key.ends_with("_TOKEN")
                    || key.ends_with("_PASSWORD")
                    || key == "PASSWORD"
                    || key == "API_KEY")
            {
                return Some("dotenv_secret_assignment");
            }
        }
    }

    let mut idx = 0usize;
    while idx < text.len() {
        if let Some((_, _, label)) = match_header_or_bearer_at(text, idx) {
            return Some(label);
        }
        if let Some((_, label)) = match_secret_token_at(text, idx) {
            return Some(label);
        }
        let ch_len = text[idx..]
            .chars()
            .next()
            .map(char::len_utf8)
            .unwrap_or(1);
        idx += ch_len;
    }
    None
}

/// Specific reason `OutboundLeakGuard` blocked an off-host external egress attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OutboundBlockReason {
    /// Session taint is `UntrustedRead` or `BlockedExternal` (`!= TaintLevel::Clean`).
    SessionTainted(TaintLevel),
    /// Active workspace root contains `.daehan-airgap` sentinel file.
    WorkspaceAirgapSentinel,
    /// Turn carries active sensitive/password input context or [`REDACTED_INPUT_MASK`] (`"••••"`).
    SensitiveInputOrRedactedMask,
    /// Message text matched a secret, OAuth token, private key, `.env` assignment, or auth header.
    SecretPatternMatched(&'static str),
}

/// Zero-I/O outbound turn inspection input for [`OutboundLeakGuard`].
#[derive(Debug, Clone, Copy)]
pub struct OutboundTurnInspection<'a> {
    pub session_taint: TaintLevel,
    pub messages: &'a [BackendChatMessage],
    pub workspace_has_airgap_sentinel: bool,
    pub sensitive_input_active: bool,
}

impl<'a> OutboundTurnInspection<'a> {
    /// Construct a domain-neutral outbound inspection context (`sensitive_input_active`).
    #[must_use]
    pub const fn neutral(
        session_taint: TaintLevel,
        messages: &'a [BackendChatMessage],
        workspace_has_airgap_sentinel: bool,
        sensitive_input_active: bool,
    ) -> Self {
        Self {
            session_taint,
            messages,
            workspace_has_airgap_sentinel,
            sensitive_input_active,
        }
    }
}

/// Strict outbound egress firewall (`docs/INVARIANTS.md` Clause 20, `spec.md` §4.3).
///
/// Unconditionally blocks external egress on **ANY** `TaintLevel::UntrustedRead` or
/// `TaintLevel::BlockedExternal`, `.daehan-airgap`, sensitive/password input context,
/// or secret/OAuth/credential match (`0` `taint_sanitized` escape hatches).
pub struct OutboundLeakGuard;

impl OutboundLeakGuard {
    /// Inspect a turn and return `Ok(EgressVerdict::AllowClean)` iff external egress is safe.
    pub fn inspect_detailed(
        ctx: &OutboundTurnInspection<'_>,
    ) -> Result<EgressVerdict, OutboundBlockReason> {
        if ctx.session_taint.blocks_external_egress() {
            return Err(OutboundBlockReason::SessionTainted(ctx.session_taint));
        }
        if ctx.workspace_has_airgap_sentinel {
            return Err(OutboundBlockReason::WorkspaceAirgapSentinel);
        }
        if ctx.sensitive_input_active {
            return Err(OutboundBlockReason::SensitiveInputOrRedactedMask);
        }
        for msg in ctx.messages {
            if msg.content.contains(REDACTED_INPUT_MASK) {
                return Err(OutboundBlockReason::SensitiveInputOrRedactedMask);
            }
            if let Some(rule) = detect_secret_or_credential_pattern(&msg.content) {
                return Err(OutboundBlockReason::SecretPatternMatched(rule));
            }
            if let Some(name) = &msg.name {
                if let Some(rule) = detect_secret_or_credential_pattern(name) {
                    return Err(OutboundBlockReason::SecretPatternMatched(rule));
                }
            }
        }
        Ok(EgressVerdict::AllowClean)
    }

    /// Convenience verdict returning [`EgressVerdict::AllowClean`] or [`EgressVerdict::ClampToLocal`].
    #[must_use]
    pub fn inspect(ctx: &OutboundTurnInspection<'_>) -> EgressVerdict {
        match Self::inspect_detailed(ctx) {
            Ok(v) => v,
            Err(_) => EgressVerdict::ClampToLocal,
        }
    }
}

/// Trip cause recorded inside [`ProviderCircuitBreaker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CircuitTripReason {
    HttpRateLimited,
    HttpAuthOrForbidden,
    CliQuotaOrAuthExit,
    ConsecutiveTtfbTimeouts,
}

/// Current state of [`ProviderCircuitBreaker`] (`spec.md` §4.2.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CircuitState {
    Closed {
        consecutive_ttfb_timeouts: u8,
        backoff_step: u8,
    },
    Open {
        until_epoch_ms: u64,
        reason: CircuitTripReason,
        backoff_step: u8,
    },
}

/// Deterministic zero-I/O circuit breaker (`30 s -> 120 s -> 600 s` cooldown ladder, `< 5 ms` failover).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderCircuitBreaker {
    state: CircuitState,
}

impl Default for ProviderCircuitBreaker {
    fn default() -> Self {
        Self::new()
    }
}

impl ProviderCircuitBreaker {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: CircuitState::Closed {
                consecutive_ttfb_timeouts: 0,
                backoff_step: 0,
            },
        }
    }

    #[must_use]
    pub const fn state(&self) -> CircuitState {
        self.state
    }

    fn current_backoff_step(&self) -> u8 {
        match self.state {
            CircuitState::Closed { backoff_step, .. }
            | CircuitState::Open { backoff_step, .. } => backoff_step,
        }
    }

    fn step_cooldown_ms(step: u8) -> u64 {
        match step {
            0 => CIRCUIT_COOLDOWN_STEP0_MS,
            1 => CIRCUIT_COOLDOWN_STEP1_MS,
            _ => CIRCUIT_COOLDOWN_STEP2_MS,
        }
    }

    /// Returns `true` when external dispatch is permitted at `now_epoch_ms`.
    pub fn allows_dispatch(&mut self, now_epoch_ms: u64) -> bool {
        match self.state {
            CircuitState::Closed { .. } => true,
            CircuitState::Open {
                until_epoch_ms,
                backoff_step,
                ..
            } => {
                if now_epoch_ms >= until_epoch_ms {
                    // Half-open recovery probe while retaining ladder step until success
                    self.state = CircuitState::Closed {
                        consecutive_ttfb_timeouts: 0,
                        backoff_step: backoff_step.saturating_add(1).min(2),
                    };
                    true
                } else {
                    false
                }
            }
        }
    }

    #[must_use]
    pub const fn is_open_at(&self, now_epoch_ms: u64) -> bool {
        matches!(self.state, CircuitState::Open { until_epoch_ms, .. } if now_epoch_ms < until_epoch_ms)
    }

    /// Reset consecutive timeout streak and cooldown ladder upon successful completion.
    pub fn record_success(&mut self) {
        self.state = CircuitState::Closed {
            consecutive_ttfb_timeouts: 0,
            backoff_step: 0,
        };
    }

    fn trip(&mut self, now_epoch_ms: u64, retry_after_ms: Option<u64>, reason: CircuitTripReason) {
        let step = self.current_backoff_step().min(2);
        let base_ms = Self::step_cooldown_ms(step);
        let cooldown_ms = retry_after_ms.unwrap_or(0).max(base_ms);
        self.state = CircuitState::Open {
            until_epoch_ms: now_epoch_ms.saturating_add(cooldown_ms),
            reason,
            backoff_step: step,
        };
    }

    /// Observe an upstream HTTP status code (`429` + optional `Retry-After`, or `401`/`403`).
    pub fn record_http_status(
        &mut self,
        http_status: u16,
        retry_after_secs: Option<u64>,
        now_epoch_ms: u64,
    ) {
        match http_status {
            200..=299 => self.record_success(),
            429 => {
                let retry_ms = retry_after_secs.map(|s| s.saturating_mul(1000));
                self.trip(now_epoch_ms, retry_ms, CircuitTripReason::HttpRateLimited);
            }
            401 | 403 => {
                self.trip(
                    now_epoch_ms,
                    None,
                    CircuitTripReason::HttpAuthOrForbidden,
                );
            }
            _ => {}
        }
    }

    /// Observe a subscription CLI quota or authentication failure exit.
    pub fn record_cli_quota_or_auth_failure(&mut self, now_epoch_ms: u64) {
        self.trip(
            now_epoch_ms,
            None,
            CircuitTripReason::CliQuotaOrAuthExit,
        );
    }

    /// Observe a TTFB timeout; trips open on `2` consecutive TTFB timeouts (`spec.md` §4.2.3).
    pub fn record_ttfb_timeout(&mut self, now_epoch_ms: u64) {
        let (next_streak, step) = match self.state {
            CircuitState::Closed {
                consecutive_ttfb_timeouts,
                backoff_step,
            } => (consecutive_ttfb_timeouts.saturating_add(1), backoff_step),
            CircuitState::Open { backoff_step, .. } => {
                (CIRCUIT_MAX_CONSECUTIVE_TTFB_TIMEOUTS, backoff_step)
            }
        };
        if next_streak >= CIRCUIT_MAX_CONSECUTIVE_TTFB_TIMEOUTS {
            self.state = CircuitState::Closed {
                consecutive_ttfb_timeouts: next_streak,
                backoff_step: step,
            };
            self.trip(
                now_epoch_ms,
                None,
                CircuitTripReason::ConsecutiveTtfbTimeouts,
            );
        } else {
            self.state = CircuitState::Closed {
                consecutive_ttfb_timeouts: next_streak,
                backoff_step: step,
            };
        }
    }
}

/// Configuration for [`CascadeRouterPolicy`] (`spec.md` §4.2–4.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CascadeRouterPolicy {
    pub default_mode: CascadeRouteMode,
    pub primary_cloud_provider: Option<ProviderKind>,
    pub enabled_cli_providers: Vec<ProviderKind>,
    pub local_max_context_tokens: u32,
    pub allow_clean_stall_cloud_escalate: bool,
}

impl Default for CascadeRouterPolicy {
    fn default() -> Self {
        Self {
            default_mode: CascadeRouteMode::LocalOnly,
            primary_cloud_provider: None,
            enabled_cli_providers: Vec::new(),
            local_max_context_tokens: 4096,
            allow_clean_stall_cloud_escalate: false,
        }
    }
}

/// Per-turn routing input evaluated by [`CascadeRouterPolicy::decide_route`].
#[derive(Debug, Clone, Copy)]
pub struct CascadeTurnInput<'a> {
    pub mode_override: Option<CascadeRouteMode>,
    pub requested_model_alias: &'a str,
    pub messages: &'a [BackendChatMessage],
    pub session_taint: TaintLevel,
    pub workspace_has_airgap_sentinel: bool,
    pub sensitive_input_active: bool,
    pub prompt_tokens: u32,
    /// `true` ONLY when an interactive human explicitly approved off-host context-overflow egress.
    pub user_confirmed_context_overflow: bool,
    /// `true` when the interactive user prefixed the turn with `@cloud`.
    pub explicit_cloud_prefix: bool,
    /// `Some(ClaudeCli | CodexCli | GeminiCli)` ONLY on explicit interactive `@cli:<vendor>` user opt-in.
    pub explicit_interactive_cli_opt_in: Option<ProviderKind>,
    /// `true` for unattended daemon / background `serve-openai` calls (`@cli` and overflow confirm forbidden).
    pub is_unattended_background: bool,
    /// Current `ReActLoopGuard` `stall_streak` (`0..=8`).
    pub react_stall_streak: u8,
    /// `true` if the target cloud provider's [`ProviderCircuitBreaker`] is currently `Open`.
    pub primary_cloud_circuit_open: bool,
}

/// Deterministic routing verdict emitted by [`CascadeRouterPolicy::decide_route`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CascadeRouteDecision {
    DispatchLocalDaehand {
        clamped_from_external: bool,
        reason: &'static str,
    },
    DispatchCloudHttps {
        provider: ProviderKind,
        remote_model_id: Option<String>,
    },
    DispatchManualCli {
        provider: ProviderKind,
    },
    RequireUserOverflowConfirm {
        verdict: EgressVerdict,
        prompt_tokens: u32,
        local_max_context_tokens: u32,
    },
    RejectExplicitExternal {
        http_status: u16,
        verdict: EgressVerdict,
        reason: String,
    },
}

fn parse_explicit_cloud_alias(alias: &str) -> Option<(ProviderKind, String)> {
    let rest = alias.trim().strip_prefix("cloud/")?;
    let (vendor, model_id) = rest.split_once(':')?;
    let kind = match vendor.trim().to_ascii_lowercase().as_str() {
        "openai" => ProviderKind::OpenAiApi,
        "anthropic" => ProviderKind::AnthropicApi,
        "gemini" => ProviderKind::GeminiApi,
        "openrouter" => ProviderKind::OpenRouterApi,
        _ => return None,
    };
    if model_id.trim().is_empty() {
        return None;
    }
    Some((kind, model_id.trim().to_owned()))
}

fn parse_subscription_cli_alias(alias: &str) -> Option<ProviderKind> {
    let trimmed = alias.trim();
    let vendor = trimmed
        .strip_prefix("sub/")
        .or_else(|| trimmed.strip_prefix("@cli:"))?;
    match vendor.trim().to_ascii_lowercase().as_str() {
        "claude" | "claude-cli" => Some(ProviderKind::ClaudeCli),
        "codex" | "codex-cli" => Some(ProviderKind::CodexCli),
        "gemini" | "gemini-cli" => Some(ProviderKind::GeminiCli),
        _ => None,
    }
}

impl CascadeRouterPolicy {
    /// Evaluate all Clause 19 & 20 routing, confinement, and taint-firewall rules deterministically.
    #[must_use]
    pub fn decide_route(&self, turn: &CascadeTurnInput<'_>) -> CascadeRouteDecision {
        let leak_ctx = OutboundTurnInspection {
            session_taint: turn.session_taint,
            messages: turn.messages,
            workspace_has_airgap_sentinel: turn.workspace_has_airgap_sentinel,
            sensitive_input_active: turn.sensitive_input_active,
        };

        // 1. Hard gate on any subscription CLI request (`@cli:<vendor>` or `model: "sub/*"`):
        // Unattended requests, cascade modes, and ReActLoopGuard MUST NEVER auto-route to CLI (`HTTP 403`).
        let alias_cli = parse_subscription_cli_alias(turn.requested_model_alias);
        if alias_cli.is_some() || turn.explicit_interactive_cli_opt_in.is_some() {
            if turn.is_unattended_background {
                return CascadeRouteDecision::RejectExplicitExternal {
                    http_status: 403,
                    verdict: EgressVerdict::DenyManualCliOnly,
                    reason: "unattended background clients cannot invoke SubscriptionCliBridge"
                        .to_owned(),
                };
            }
            let Some(opt_in_cli) = turn.explicit_interactive_cli_opt_in else {
                return CascadeRouteDecision::RejectExplicitExternal {
                    http_status: 403,
                    verdict: EgressVerdict::DenyManualCliOnly,
                    reason: "sub/* model alias requires explicit interactive @cli user opt-in"
                        .to_owned(),
                };
            };
            if !opt_in_cli.is_subscription_cli()
                || (alias_cli.is_some() && alias_cli != Some(opt_in_cli))
            {
                return CascadeRouteDecision::RejectExplicitExternal {
                    http_status: 403,
                    verdict: EgressVerdict::DenyManualCliOnly,
                    reason: "invalid or mismatched @cli subscription vendor".to_owned(),
                };
            }
            if !self.enabled_cli_providers.contains(&opt_in_cli) {
                return CascadeRouteDecision::RejectExplicitExternal {
                    http_status: 403,
                    verdict: EgressVerdict::DenyManualCliOnly,
                    reason: format!(
                        "{} is disabled (enable with daehanctl provider enable {} --ack-user-tos)",
                        opt_in_cli.as_str(),
                        opt_in_cli.as_str()
                    ),
                };
            }
            if let Err(block) = OutboundLeakGuard::inspect_detailed(&leak_ctx) {
                return CascadeRouteDecision::RejectExplicitExternal {
                    http_status: 422,
                    verdict: EgressVerdict::ClampToLocal,
                    reason: format!("OutboundLeakGuard blocked @cli egress: {block:?}"),
                };
            }
            return CascadeRouteDecision::DispatchManualCli {
                provider: opt_in_cli,
            };
        }

        // 2. Explicit `cloud/<vendor>:<model_id>` alias (`HTTP 422` if OutboundLeakGuard blocks)
        if let Some((cloud_kind, remote_model)) =
            parse_explicit_cloud_alias(turn.requested_model_alias)
        {
            if let Err(block) = OutboundLeakGuard::inspect_detailed(&leak_ctx) {
                return CascadeRouteDecision::RejectExplicitExternal {
                    http_status: 422,
                    verdict: EgressVerdict::ClampToLocal,
                    reason: format!("OutboundLeakGuard blocked explicit cloud egress: {block:?}"),
                };
            }
            if turn.primary_cloud_circuit_open
                && self.primary_cloud_provider == Some(cloud_kind)
            {
                return CascadeRouteDecision::DispatchLocalDaehand {
                    clamped_from_external: true,
                    reason: "cloud circuit breaker open; failed over to local daehand",
                };
            }
            return CascadeRouteDecision::DispatchCloudHttps {
                provider: cloud_kind,
                remote_model_id: Some(remote_model),
            };
        }

        // Explicit `"daehan/local"` alias always stays local
        if turn
            .requested_model_alias
            .trim()
            .eq_ignore_ascii_case("daehan/local")
        {
            return CascadeRouteDecision::DispatchLocalDaehand {
                clamped_from_external: false,
                reason: "explicit daehan/local alias",
            };
        }

        let effective_mode = if turn
            .requested_model_alias
            .trim()
            .eq_ignore_ascii_case("daehan/auto")
            && self.default_mode == CascadeRouteMode::PerModelAlias
        {
            CascadeRouteMode::LocalFirstEscalate
        } else {
            turn.mode_override.unwrap_or(self.default_mode)
        };

        // Ensure configured cloud provider is strictly an HTTPS API-key adapter (never CLI!)
        let valid_cloud = self
            .primary_cloud_provider
            .filter(|p| p.is_cloud_https_api());

        match effective_mode {
            CascadeRouteMode::LocalOnly | CascadeRouteMode::PerModelAlias => {
                CascadeRouteDecision::DispatchLocalDaehand {
                    clamped_from_external: false,
                    reason: "local-only routing policy",
                }
            }
            CascadeRouteMode::CloudPrimaryLocalFallback => {
                let Some(cloud) = valid_cloud else {
                    return CascadeRouteDecision::DispatchLocalDaehand {
                        clamped_from_external: false,
                        reason: "no cloud HTTPS provider configured",
                    };
                };
                if turn.primary_cloud_circuit_open {
                    return CascadeRouteDecision::DispatchLocalDaehand {
                        clamped_from_external: true,
                        reason: "cloud circuit breaker open",
                    };
                }
                if OutboundLeakGuard::inspect(&leak_ctx) != EgressVerdict::AllowClean {
                    return CascadeRouteDecision::DispatchLocalDaehand {
                        clamped_from_external: true,
                        reason: "OutboundLeakGuard clamped tainted/secret turn to local daehand",
                    };
                }
                CascadeRouteDecision::DispatchCloudHttps {
                    provider: cloud,
                    remote_model_id: None,
                }
            }
            CascadeRouteMode::LocalFirstEscalate => {
                let Some(cloud) = valid_cloud else {
                    return CascadeRouteDecision::DispatchLocalDaehand {
                        clamped_from_external: false,
                        reason: "no cloud HTTPS provider configured for escalation",
                    };
                };
                if turn.primary_cloud_circuit_open {
                    return CascadeRouteDecision::DispatchLocalDaehand {
                        clamped_from_external: false,
                        reason: "cloud circuit breaker open",
                    };
                }
                let stall_trigger =
                    self.allow_clean_stall_cloud_escalate && turn.react_stall_streak >= 2;
                let overflow_trigger = turn.prompt_tokens > self.local_max_context_tokens;

                if !turn.explicit_cloud_prefix && !stall_trigger && !overflow_trigger {
                    return CascadeRouteDecision::DispatchLocalDaehand {
                        clamped_from_external: false,
                        reason: "local-first primary path",
                    };
                }

                // Every escalation trigger MUST pass OutboundLeakGuard (`TaintLevel::Clean` + `0` secrets)
                if OutboundLeakGuard::inspect(&leak_ctx) != EgressVerdict::AllowClean {
                    return CascadeRouteDecision::DispatchLocalDaehand {
                        clamped_from_external: true,
                        reason: "OutboundLeakGuard blocked escalation to cloud",
                    };
                }

                // Context-overflow trigger (without explicit `@cloud`) MUST obtain explicit interactive user confirmation
                if overflow_trigger && !turn.explicit_cloud_prefix && !stall_trigger {
                    if !turn.user_confirmed_context_overflow {
                        if turn.is_unattended_background {
                            return CascadeRouteDecision::DispatchLocalDaehand {
                                clamped_from_external: true,
                                reason: "unattended context overflow cannot silently escalate off-host",
                            };
                        }
                        return CascadeRouteDecision::RequireUserOverflowConfirm {
                            verdict: EgressVerdict::RequireUserOverflowConfirm,
                            prompt_tokens: turn.prompt_tokens,
                            local_max_context_tokens: self.local_max_context_tokens,
                        };
                    }
                }

                CascadeRouteDecision::DispatchCloudHttps {
                    provider: cloud,
                    remote_model_id: None,
                }
            }
        }
    }
}

/// Zero-escape persistence firewall (`spec.md` §4.3): unconditionally blocks Hippocampus and
/// `DHSLEEP1` writes whenever `origin == ProviderOrigin::ExternalUntrusted` or `taint != Clean`.
#[must_use]
pub const fn allows_hippocampus_or_sleep_write(
    origin: ProviderOrigin,
    session_taint: TaintLevel,
) -> bool {
    origin.allows_long_term_persistence() && session_taint.is_clean()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend_port::BackendChatRole;

    #[test]
    fn test_redact_secrets_covers_all_oauth_api_jwt_and_header_patterns() {
        let raw = concat!(
            "google=ya29.a0AfB_byC1234567890xyz refresh=1//0gABCDEF123456789 ",
            "gh=ghp_1234567890abcdefABCD pat=github_pat_11ABCDEF0123456789_xyz ",
            "aws=AKIAIOSFODNN7EXAMPLE oai=sk-proj-1234567890abcdef anth=sk-ant-api03-1234567890 ",
            "gem=AIzaSyA1234567890abcdefghijk jwt=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTYifQ.sig ",
            "url=https://api.openai.com/v1/chat\n",
            "Authorization: Bearer super_secret_token_999\n",
            "x-api-key: ant_secret_key_888\n",
            "x-goog-api-key: goog_secret_777"
        );
        let scrubbed = redact_secrets(raw);
        assert!(!scrubbed.contains("ya29."));
        assert!(!scrubbed.contains("1//0g"));
        assert!(!scrubbed.contains("ghp_"));
        assert!(!scrubbed.contains("github_pat_"));
        assert!(!scrubbed.contains("AKIAIOSFODNN7EXAMPLE"));
        assert!(!scrubbed.contains("sk-proj-"));
        assert!(!scrubbed.contains("sk-ant-"));
        assert!(!scrubbed.contains("AIzaSy"));
        assert!(!scrubbed.contains("eyJhbGci"));
        assert!(!scrubbed.contains("super_secret_token_999"));
        assert!(!scrubbed.contains("ant_secret_key_888"));
        assert!(!scrubbed.contains("goog_secret_777"));
        // Normal `https://` URLs must NOT be corrupted by the `1//*` OAuth refresh scrubber!
        assert!(scrubbed.contains("https://api.openai.com/v1/chat"));
    }

    #[test]
    fn test_outbound_leak_guard_blocks_any_untrusted_read_secrets_mask_and_airgap() {
        let clean_msgs = vec![BackendChatMessage::new(
            BackendChatRole::User,
            "Explain Rust ownership rules.",
        )];

        // Clean turn passes
        assert_eq!(
            OutboundLeakGuard::inspect(&OutboundTurnInspection {
                session_taint: TaintLevel::Clean,
                messages: &clean_msgs,
                workspace_has_airgap_sentinel: false,
                sensitive_input_active: false,
            }),
            EgressVerdict::AllowClean
        );

        // ANY UntrustedRead MUST block (`spec.md` §4.3)
        assert_eq!(
            OutboundLeakGuard::inspect_detailed(&OutboundTurnInspection {
                session_taint: TaintLevel::UntrustedRead,
                messages: &clean_msgs,
                workspace_has_airgap_sentinel: false,
                sensitive_input_active: false,
            }),
            Err(OutboundBlockReason::SessionTainted(
                TaintLevel::UntrustedRead
            ))
        );

        // `.daehan-airgap` sentinel MUST block
        assert_eq!(
            OutboundLeakGuard::inspect_detailed(&OutboundTurnInspection {
                session_taint: TaintLevel::Clean,
                messages: &clean_msgs,
                workspace_has_airgap_sentinel: true,
                sensitive_input_active: false,
            }),
            Err(OutboundBlockReason::WorkspaceAirgapSentinel)
        );

        // Domain-neutral sensitive_input_active MUST block
        assert_eq!(
            OutboundLeakGuard::inspect_detailed(&OutboundTurnInspection::neutral(
                TaintLevel::Clean,
                &clean_msgs,
                false,
                true,
            )),
            Err(OutboundBlockReason::SensitiveInputOrRedactedMask)
        );

        // Redacted input mask ("••••") MUST block
        let masked_msgs = vec![BackendChatMessage::new(
            BackendChatRole::User,
            "Password field shows ••••",
        )];
        assert_eq!(
            OutboundLeakGuard::inspect_detailed(&OutboundTurnInspection {
                session_taint: TaintLevel::Clean,
                messages: &masked_msgs,
                workspace_has_airgap_sentinel: false,
                sensitive_input_active: false,
            }),
            Err(OutboundBlockReason::SensitiveInputOrRedactedMask)
        );
    }

    #[test]
    fn test_circuit_breaker_ladder_and_cascade_router_cli_and_overflow_gates() {
        let mut cb = ProviderCircuitBreaker::new();
        assert!(cb.allows_dispatch(1_000));
        // 1st TTFB timeout stays closed; 2nd consecutive TTFB timeout trips for 30s
        cb.record_ttfb_timeout(1_000);
        assert!(!cb.is_open_at(1_001));
        cb.record_ttfb_timeout(2_000);
        assert!(cb.is_open_at(31_999));
        assert!(cb.allows_dispatch(32_000));
        // Subsequent 429 escalates to step 1 (120s)
        cb.record_http_status(429, Some(10), 32_000);
        assert!(cb.is_open_at(32_000 + 119_999));
        assert!(cb.allows_dispatch(32_000 + 120_000));
        cb.record_success();
        assert!(!cb.is_open_at(200_000));

        // CascadeRouterPolicy invariants:
        // 1. If someone misconfigures a CLI provider as `primary_cloud_provider`, ReAct stall NEVER escalates to CLI!
        let bad_cli_policy = CascadeRouterPolicy {
            default_mode: CascadeRouteMode::LocalFirstEscalate,
            primary_cloud_provider: Some(ProviderKind::ClaudeCli),
            enabled_cli_providers: vec![ProviderKind::ClaudeCli],
            local_max_context_tokens: 4096,
            allow_clean_stall_cloud_escalate: true,
        };
        let clean_msgs = vec![BackendChatMessage::new(BackendChatRole::User, "hi")];
        let base_turn = CascadeTurnInput {
            mode_override: None,
            requested_model_alias: "daehan/auto",
            messages: &clean_msgs,
            session_taint: TaintLevel::Clean,
            workspace_has_airgap_sentinel: false,
            sensitive_input_active: false,
            prompt_tokens: 100,
            user_confirmed_context_overflow: false,
            explicit_cloud_prefix: false,
            explicit_interactive_cli_opt_in: None,
            is_unattended_background: false,
            react_stall_streak: 3,
            primary_cloud_circuit_open: false,
        };
        assert!(matches!(
            bad_cli_policy.decide_route(&base_turn),
            CascadeRouteDecision::DispatchLocalDaehand { .. }
        ));

        // 2. Unattended `sub/claude` request MUST fail closed with HTTP 403 DenyManualCliOnly
        let cloud_policy = CascadeRouterPolicy {
            default_mode: CascadeRouteMode::LocalFirstEscalate,
            primary_cloud_provider: Some(ProviderKind::AnthropicApi),
            enabled_cli_providers: vec![ProviderKind::ClaudeCli],
            local_max_context_tokens: 4096,
            allow_clean_stall_cloud_escalate: true,
        };
        let mut unatt_cli = base_turn;
        unatt_cli.requested_model_alias = "sub/claude";
        assert_eq!(
            cloud_policy.decide_route(&unatt_cli),
            CascadeRouteDecision::RejectExplicitExternal {
                http_status: 403,
                verdict: EgressVerdict::DenyManualCliOnly,
                reason: "sub/* model alias requires explicit interactive @cli user opt-in"
                    .to_owned(),
            }
        );

        // 3. Context overflow without user confirmation MUST return RequireUserOverflowConfirm (0 silent egress)
        let mut overflow_turn = base_turn;
        overflow_turn.react_stall_streak = 0;
        overflow_turn.prompt_tokens = 8192;
        assert_eq!(
            cloud_policy.decide_route(&overflow_turn),
            CascadeRouteDecision::RequireUserOverflowConfirm {
                verdict: EgressVerdict::RequireUserOverflowConfirm,
                prompt_tokens: 8192,
                local_max_context_tokens: 4096,
            }
        );

        // Once user explicitly confirms overflow AND session is Clean -> escalates to HTTPS cloud
        overflow_turn.user_confirmed_context_overflow = true;
        assert_eq!(
            cloud_policy.decide_route(&overflow_turn),
            CascadeRouteDecision::DispatchCloudHttps {
                provider: ProviderKind::AnthropicApi,
                remote_model_id: None,
            }
        );

        // 4. ExternalUntrusted responses can NEVER write to Hippocampus or DHSLEEP1
        assert!(!allows_hippocampus_or_sleep_write(
            ProviderOrigin::ExternalUntrusted,
            TaintLevel::Clean
        ));
        assert!(!allows_hippocampus_or_sleep_write(
            ProviderOrigin::LocalAirGapped,
            TaintLevel::UntrustedRead
        ));
        assert!(allows_hippocampus_or_sleep_write(
            ProviderOrigin::LocalAirGapped,
            TaintLevel::Clean
        ));
    }
}
