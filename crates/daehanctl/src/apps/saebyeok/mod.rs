// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! L4 `apps::saebyeok` assimilation module (`#![forbid(unsafe_code)]`, `0` external crates):
//! - Dual gateway security profiles ([`GatewayProfile::Desktop`] vs [`GatewayProfile::Saebyeok`])
//! - Always-on Pre-Body HTTP shield ([`http_shield`])
//! - `dht_`/`sbt_` SHA-256 constant-time RBAC token store & sliding-window rate limiter ([`token_store`])
//! - `models.toml` SHA-256 artifact pin verifier & resident wire aliases ([`model_pin`])
//! - Bounded `O_NOFOLLOW` ROS 2 state reader ([`ros2_state`])
//! - Native Agent Client Protocol `ACP v1` JSON-RPC 2.0 stdio bridge ([`acp_protocol`], [`acp_cmd`])

pub mod acp_cmd;
pub mod acp_protocol;
pub mod http_shield;
pub mod model_pin;
pub mod ros2_state;
pub mod token_store;

/// Security & routing profile for `daehanctl serve-openai` and `daehanctl mcp-serve`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum GatewayProfile {
    /// Default desktop loopback profile: Pre-Body shield ON (loopback allowed),
    /// zero-config loopback UX, `Solace`, and `CascadeRouter` preserved.
    #[default]
    Desktop,
    /// Hardened Saebyeok robotics/gateway profile: `0` cloud fallback, `dht_`/`sbt_` Bearer RBAC,
    /// `/v1/shutdown` -> `404`, `models.toml` SHA-256 pin verification, and serialized VLM staging.
    Saebyeok,
}

impl GatewayProfile {
    /// Parse `--profile <desktop|saebyeok>` fail-closed.
    pub fn parse_str(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "desktop" | "daehan" => Ok(Self::Desktop),
            "saebyeok" | "robotics" | "hardened" => Ok(Self::Saebyeok),
            other => Err(format!(
                "invalid --profile '{other}' (expected 'desktop' or 'saebyeok')"
            )),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Desktop => "desktop",
            Self::Saebyeok => "saebyeok",
        }
    }

    #[must_use]
    pub const fn is_saebyeok(self) -> bool {
        matches!(self, Self::Saebyeok)
    }
}

pub use acp_cmd::{cmd_acp, run_acp_stdio_with_io};
pub use acp_protocol::{
    build_initialize_result_json, convert_acp_prompt_blocks_to_openai_content,
    resolve_acp_bearer_token, AcpConfig, ACP_AGENT_NAME, ACP_AGENT_VERSION,
    ACP_CLI_VERSION_BANNER, DEFAULT_RESIDENT_MODEL_ID, MAX_ACP_LINE_BYTES,
};
pub use http_shield::{
    evaluate_pre_body_shield, is_allowed_host_header, is_allowed_origin_header,
    query_contains_forbidden_secret_param, required_scope_for_route, validate_loopback_bind_addr,
    PreBodyHead, RouteScopeRequirement, ShieldRejection,
};
pub use model_pin::{
    generate_model_pin_toml_entry, is_saebyeok_model_alias, resolve_wire_model_alias,
    sha256_file_streaming, ModelPinError, ModelPinRegistry, PinnedModel,
    SAEBYEOK_CANONICAL_MODEL_ALIAS, SAEBYEOK_LEGACY_MODEL_ALIAS,
};
pub use ros2_state::{
    candidate_ros2_state_paths, current_process_euid, open_regular_file_nofollow,
    read_ros2_state_http_response, MAX_ROS2_STATE_BYTES,
};
pub use token_store::{
    compute_healthz_hmac, ct_eq_32_xor_fold, extract_bearer_or_api_key,
    load_bearer_token_file_strict, load_or_create_health_hmac_key, now_unix_secs,
    scrub_token_secrets, validate_device_label, AuthFailure, AuthFailureLimiter,
    AuthenticatedPrincipal, PerTokenRateLimiter, ScopeMask, TokenRecord, TokenStore,
    TokenStoreSnapshot, DEFAULT_AUTH_LOCKOUT_SECS, DEFAULT_AUTH_MAX_FAILURES,
    DEFAULT_AUTH_WINDOW_SECS, MAX_TOKENS, SCOPE_ADMIN, SCOPE_INFER, SCOPE_MASK_ALL, SCOPE_MCP,
    SCOPE_READ, TOKEN_PREFIX_DAEHAN, TOKEN_PREFIX_SAEBYEOK, TOKEN_WIRE_LEN,
};
