// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Air-gapped hybrid cascade routing contracts (`CascadeRouteMode`, `ProviderKind`,
//! `ProviderOrigin`, `EgressVerdict`, and 3-point monotonic `TaintLevel` lattice)
//! (`docs/INVARIANTS.md` Clauses 19 & 20; `#![forbid(unsafe_code)]`, `0` OS I/O).

use crate::types::TaintTag;

/// Monotonic 3-point session taint lattice (`Clean -> UntrustedRead -> BlockedExternal`).
///
/// Under `v3.4` Clause 20, external egress is blocked on **ANY** non-`Clean` taint level
/// (`UntrustedRead` or `BlockedExternal`), and `0` `taint_sanitized` escape hatches exist.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum TaintLevel {
    #[default]
    Clean = 0,
    UntrustedRead = 1,
    BlockedExternal = 2,
}

impl TaintLevel {
    /// Monotonic lattice join (`max(self, other)`): taint can only escalate, never downgrade.
    #[must_use]
    pub const fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::BlockedExternal, _) | (_, Self::BlockedExternal) => Self::BlockedExternal,
            (Self::UntrustedRead, _) | (_, Self::UntrustedRead) => Self::UntrustedRead,
            (Self::Clean, Self::Clean) => Self::Clean,
        }
    }

    #[must_use]
    pub const fn is_clean(self) -> bool {
        matches!(self, Self::Clean)
    }

    /// True if `OutboundLeakGuard` MUST block off-host egress (`UntrustedRead` or `BlockedExternal`).
    #[must_use]
    pub const fn blocks_external_egress(self) -> bool {
        !self.is_clean()
    }

    #[must_use]
    pub const fn from_taint_tag(tag: TaintTag) -> Self {
        match tag {
            TaintTag::Clean => Self::Clean,
            TaintTag::Tainted => Self::UntrustedRead,
        }
    }

    #[must_use]
    pub const fn to_taint_tag(self) -> TaintTag {
        match self {
            Self::Clean => TaintTag::Clean,
            Self::UntrustedRead | Self::BlockedExternal => TaintTag::Tainted,
        }
    }
}

/// Operator-selected hybrid routing policy inside `daehanctl` (`spec.md` §4.3).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CascadeRouteMode {
    /// Default: `100%` of turns execute on air-gapped local `daehand`.
    #[default]
    LocalOnly = 0,
    /// Local `daehand` primary; escalates clean turns to API-key `CloudProviderAdapter` ONLY
    /// (never `SubscriptionCliBridge`, and requiring explicit user confirmation on context overflow).
    LocalFirstEscalate = 1,
    /// Dispatches `Clean` + `AllowClean` turns to API-key cloud first; clamps tainted/secret/failed turns to local `< 5 ms`.
    CloudPrimaryLocalFallback = 2,
    /// Per-request model alias routing (`daehan/local`, `daehan/auto`, `cloud/<vendor>:<id>`, manual `@cli`).
    PerModelAlias = 3,
}

impl CascadeRouteMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LocalOnly => "LocalOnly",
            Self::LocalFirstEscalate => "LocalFirstEscalate",
            Self::CloudPrimaryLocalFallback => "CloudPrimaryLocalFallback",
            Self::PerModelAlias => "PerModelAlias",
        }
    }

    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim() {
            "LocalOnly" | "local_only" | "local" => Some(Self::LocalOnly),
            "LocalFirstEscalate" | "local_first_escalate" => Some(Self::LocalFirstEscalate),
            "CloudPrimaryLocalFallback" | "cloud_primary_local_fallback" => {
                Some(Self::CloudPrimaryLocalFallback)
            }
            "PerModelAlias" | "per_model_alias" => Some(Self::PerModelAlias),
            _ => None,
        }
    }
}

/// Concrete inference provider endpoint class managed by `daehanctl`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ProviderKind {
    /// Air-gapped local `daehand` over `SharedIpcRing` (`0` network sockets).
    LocalDaehand = 0,
    /// Verified non-self loopback companion (`Ollama` `:11434`, `llama-server` `:8081`; never `:8080`/`:8088`).
    LocalCompanion = 1,
    /// HTTPS API-key OpenAI adapter (`CurlSubprocessTransport`).
    OpenAiApi = 2,
    /// HTTPS API-key Anthropic Messages adapter (`CurlSubprocessTransport`).
    AnthropicApi = 3,
    /// HTTPS API-key Google Gemini `streamGenerateContent` adapter (`CurlSubprocessTransport`).
    GeminiApi = 4,
    /// HTTPS API-key OpenRouter OpenAI-compatible adapter (`CurlSubprocessTransport`).
    OpenRouterApi = 5,
    /// Manual-`@cli`-only confined local Claude subscription CLI (`SubscriptionCliBridge`).
    ClaudeCli = 6,
    /// Manual-`@cli`-only confined local Codex subscription CLI (`SubscriptionCliBridge`).
    CodexCli = 7,
    /// Manual-`@cli`-only confined local Gemini subscription CLI (`SubscriptionCliBridge`).
    GeminiCli = 8,
}

impl ProviderKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LocalDaehand => "local-daehand",
            Self::LocalCompanion => "local-companion",
            Self::OpenAiApi => "openai",
            Self::AnthropicApi => "anthropic",
            Self::GeminiApi => "gemini",
            Self::OpenRouterApi => "openrouter",
            Self::ClaudeCli => "claude-cli",
            Self::CodexCli => "codex-cli",
            Self::GeminiCli => "gemini-cli",
        }
    }

    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "local-daehand" | "daehand" | "local" => Some(Self::LocalDaehand),
            "local-companion" | "companion" => Some(Self::LocalCompanion),
            "openai" | "openai-api" => Some(Self::OpenAiApi),
            "anthropic" | "anthropic-api" => Some(Self::AnthropicApi),
            "gemini" | "gemini-api" => Some(Self::GeminiApi),
            "openrouter" | "openrouter-api" => Some(Self::OpenRouterApi),
            "claude-cli" | "claude" => Some(Self::ClaudeCli),
            "codex-cli" | "codex" => Some(Self::CodexCli),
            "gemini-cli" => Some(Self::GeminiCli),
            _ => None,
        }
    }

    /// True if this provider is an API-key HTTPS `CloudProviderAdapter` eligible for clean cascade routing.
    #[must_use]
    pub const fn is_cloud_https_api(self) -> bool {
        matches!(
            self,
            Self::OpenAiApi | Self::AnthropicApi | Self::GeminiApi | Self::OpenRouterApi
        )
    }

    /// True if this provider is a manual-`@cli`-only `SubscriptionCliBridge` (`0` auto-escalation allowed).
    #[must_use]
    pub const fn is_subscription_cli(self) -> bool {
        matches!(self, Self::ClaudeCli | Self::CodexCli | Self::GeminiCli)
    }

    /// Trust & provenance tag attached to responses generated by this provider.
    #[must_use]
    pub const fn origin(self) -> ProviderOrigin {
        match self {
            Self::LocalDaehand => ProviderOrigin::LocalAirGapped,
            Self::LocalCompanion => ProviderOrigin::LocalCompanion,
            Self::OpenAiApi
            | Self::AnthropicApi
            | Self::GeminiApi
            | Self::OpenRouterApi
            | Self::ClaudeCli
            | Self::CodexCli
            | Self::GeminiCli => ProviderOrigin::ExternalUntrusted,
        }
    }
}

/// Trust boundary classification of an inference response or `<tool_call>` (`spec.md` §4.3).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProviderOrigin {
    /// Produced inside air-gapped local `daehand` (`0` network sockets).
    LocalAirGapped = 0,
    /// Produced by a verified non-self loopback companion (`Ollama` / `llama-server`).
    LocalCompanion = 1,
    /// Produced by an off-host cloud API or subscription CLI: raises session taint to `UntrustedRead`,
    /// requires physical-click single-use HMAC on `Tier 2+` tool calls, and is **unconditionally
    /// forbidden** from writing to Hippocampus or `DHSLEEP1` (`0` `taint_sanitized` escape hatch).
    ExternalUntrusted = 2,
}

impl ProviderOrigin {
    /// Minimum session [`TaintLevel`] floor induced upon ingesting a response from this origin.
    #[must_use]
    pub const fn inbound_taint_floor(self) -> TaintLevel {
        match self {
            Self::LocalAirGapped | Self::LocalCompanion => TaintLevel::Clean,
            Self::ExternalUntrusted => TaintLevel::UntrustedRead,
        }
    }

    /// Whether episodes or hidden states from this origin may EVER persist into Hippocampus or `DHSLEEP1`.
    #[must_use]
    pub const fn allows_long_term_persistence(self) -> bool {
        match self {
            Self::LocalAirGapped => true,
            Self::LocalCompanion | Self::ExternalUntrusted => false,
        }
    }
}

/// Outbound egress firewall decision returned by `OutboundLeakGuard` and `CascadeRouterPolicy`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EgressVerdict {
    /// Session is `TaintLevel::Clean`, workspace has no `.daehan-airgap`, and zero secrets/passwords matched.
    AllowClean = 0,
    /// Turn is tainted (`UntrustedRead`/`BlockedExternal`), contains secrets/`S-01`/`S-02`, or workspace is air-gapped.
    ClampToLocal = 1,
    /// Turn is clean but exceeds local context window: off-host escalation paused until explicit user confirmation.
    RequireUserOverflowConfirm = 2,
    /// Request attempted unattended or cascade routing into manual-only `SubscriptionCliBridge` (`HTTP 403`).
    DenyManualCliOnly = 3,
}

impl EgressVerdict {
    #[must_use]
    pub const fn allows_immediate_egress(self) -> bool {
        matches!(self, Self::AllowClean)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_taint_level_monotonic_and_provider_origin_rules() {
        assert!(TaintLevel::Clean.is_clean());
        assert!(!TaintLevel::Clean.blocks_external_egress());
        assert!(TaintLevel::UntrustedRead.blocks_external_egress());
        assert!(TaintLevel::BlockedExternal.blocks_external_egress());
        assert_eq!(
            TaintLevel::Clean.join(TaintLevel::UntrustedRead),
            TaintLevel::UntrustedRead
        );
        assert_eq!(
            TaintLevel::BlockedExternal.join(TaintLevel::UntrustedRead),
            TaintLevel::BlockedExternal
        );

        assert_eq!(
            ProviderKind::LocalDaehand.origin(),
            ProviderOrigin::LocalAirGapped
        );
        assert!(ProviderOrigin::LocalAirGapped.allows_long_term_persistence());
        for ext in [
            ProviderKind::OpenAiApi,
            ProviderKind::AnthropicApi,
            ProviderKind::GeminiApi,
            ProviderKind::OpenRouterApi,
            ProviderKind::ClaudeCli,
            ProviderKind::CodexCli,
            ProviderKind::GeminiCli,
        ] {
            assert_eq!(ext.origin(), ProviderOrigin::ExternalUntrusted);
            assert!(!ext.origin().allows_long_term_persistence());
            assert_eq!(
                ext.origin().inbound_taint_floor(),
                TaintLevel::UntrustedRead
            );
        }
        assert!(ProviderKind::ClaudeCli.is_subscription_cli());
        assert!(!ProviderKind::ClaudeCli.is_cloud_https_api());
        assert!(ProviderKind::OpenAiApi.is_cloud_https_api());
    }
}
