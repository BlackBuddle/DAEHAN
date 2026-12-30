use std::collections::HashMap;

use crate::crypto::{ct_eq_32, generate_nonce_16, hmac_sha256, Sha256};
use crate::error::GateError;

/// Physical agent request socket (`0700 daehand`). Approval tokens are NEVER accepted here.
pub const AGENT_SOCK_PATH: &str = "/run/daehan-gate/agent.sock";

/// Physical human operator approval socket (`0700 operator daehanctl`).
pub const APPROVE_SOCK_PATH: &str = "/run/daehan-gate/approve.sock";

/// Logical endpoint discriminator enforcing physical channel separation (`[B1]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ChannelKind {
    AgentSock,
    ApproveSock,
}

/// Typed handle representing the unprivileged `daehand` agent request channel.
#[derive(Debug, Clone)]
pub struct AgentChannel {
    endpoint_path: String,
}

impl AgentChannel {
    pub fn default_production() -> Self {
        Self {
            endpoint_path: AGENT_SOCK_PATH.to_string(),
        }
    }

    pub fn with_path(path: impl Into<String>) -> Result<Self, GateError> {
        let p = path.into();
        if p == APPROVE_SOCK_PATH || p.ends_with("approve.sock") {
            return Err(GateError::PermissionDenied(
                "AgentChannel cannot bind approve.sock".into(),
            ));
        }
        Ok(Self { endpoint_path: p })
    }

    pub fn endpoint_path(&self) -> &str {
        &self.endpoint_path
    }

    pub const fn kind(&self) -> ChannelKind {
        ChannelKind::AgentSock
    }
}

/// Typed handle representing the operator-only `daehanctl` approval channel.
#[derive(Debug, Clone)]
pub struct ApproveChannel {
    endpoint_path: String,
    operator_hmac_key: [u8; 32],
}

impl ApproveChannel {
    pub fn new(endpoint_path: impl Into<String>, operator_hmac_key: [u8; 32]) -> Result<Self, GateError> {
        let p = endpoint_path.into();
        if p == AGENT_SOCK_PATH || p.ends_with("agent.sock") {
            return Err(GateError::PermissionDenied(
                "ApproveChannel cannot bind agent.sock".into(),
            ));
        }
        Ok(Self {
            endpoint_path: p,
            operator_hmac_key,
        })
    }

    pub fn default_production(operator_hmac_key: [u8; 32]) -> Self {
        Self {
            endpoint_path: APPROVE_SOCK_PATH.to_string(),
            operator_hmac_key,
        }
    }

    pub fn endpoint_path(&self) -> &str {
        &self.endpoint_path
    }

    pub const fn kind(&self) -> ChannelKind {
        ChannelKind::ApproveSock
    }

    /// Operator signs a single-use challenge on `approve.sock` using constant-time HMAC-SHA256.
    pub fn sign_challenge(&self, pending: &PendingApproval) -> ApprovalToken {
        let mac = compute_approval_hmac(
            &self.operator_hmac_key,
            &pending.session_id,
            &pending.challenge_nonce,
            &pending.action_sha256,
            pending.expires_mono_ms,
        );
        ApprovalToken {
            session_id: pending.session_id.clone(),
            challenge_nonce: pending.challenge_nonce,
            action_sha256: pending.action_sha256,
            expires_mono_ms: pending.expires_mono_ms,
            hmac_sha256: mac,
        }
    }
}

/// Single-use pending operator approval challenge issued by `daehan-gated`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingApproval {
    pub session_id: String,
    pub challenge_nonce: [u8; 16],
    pub action_sha256: [u8; 32],
    pub expires_mono_ms: u64,
    pub consumed: bool,
}

/// Signed operator approval token submitted exclusively over `approve.sock`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApprovalToken {
    pub session_id: String,
    pub challenge_nonce: [u8; 16],
    pub action_sha256: [u8; 32],
    pub expires_mono_ms: u64,
    pub hmac_sha256: [u8; 32],
}

/// Canonical domain-separated HMAC-SHA256 binding `(session_id, nonce, action_sha256, expires_mono_ms)`.
pub fn compute_approval_hmac(
    key: &[u8; 32],
    session_id: &str,
    challenge_nonce: &[u8; 16],
    action_sha256: &[u8; 32],
    expires_mono_ms: u64,
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"daehan-gate-approval-v1|");
    h.update(&(session_id.len() as u32).to_le_bytes());
    h.update(session_id.as_bytes());
    h.update(challenge_nonce);
    h.update(action_sha256);
    h.update(&expires_mono_ms.to_le_bytes());
    let msg_digest = h.finalize();
    hmac_sha256(key, &msg_digest)
}

/// Daemon-side single-use HMAC approval verifier enforcing channel separation (`[B1]`).
pub struct ApprovalGate {
    daemon_hmac_key: [u8; 32],
    pending: HashMap<[u8; 16], PendingApproval>,
    max_pending: usize,
}

impl ApprovalGate {
    pub fn new(daemon_hmac_key: [u8; 32]) -> Self {
        Self {
            daemon_hmac_key,
            pending: HashMap::new(),
            max_pending: 256,
        }
    }

    pub fn issue_challenge(
        &mut self,
        session_id: impl Into<String>,
        action_sha256: [u8; 32],
        now_mono_ms: u64,
        ttl_ms: u64,
    ) -> PendingApproval {
        self.prune_expired(now_mono_ms);
        if self.pending.len() >= self.max_pending {
            // Drop consumed or earliest-expiring entry to stay bounded.
            if let Some(evict_key) = self
                .pending
                .iter()
                .min_by_key(|(_, v)| (if v.consumed { 0u8 } else { 1u8 }, v.expires_mono_ms))
                .map(|(k, _)| *k)
            {
                self.pending.remove(&evict_key);
            }
        }

        let clamped_ttl_ms = ttl_ms.clamp(1, 60_000);
        let sid = session_id.into();
        let nonce = generate_nonce_16(sid.as_bytes());
        let challenge = PendingApproval {
            session_id: sid,
            challenge_nonce: nonce,
            action_sha256,
            expires_mono_ms: now_mono_ms.saturating_add(clamped_ttl_ms),
            consumed: false,
        };
        self.pending.insert(nonce, challenge.clone());
        challenge
    }

    /// Verifies and consumes a single-use approval token.
    /// Any token arriving on `agent.sock`, replayed, expired, cross-session, action-mismatched,
    /// or failing constant-time HMAC verification fails closed with `GateError::PermissionDenied` (`EPERM`).
    pub fn verify_and_consume(
        &mut self,
        channel: ChannelKind,
        token: &ApprovalToken,
        expected_session_id: &str,
        expected_action_sha256: [u8; 32],
        now_mono_ms: u64,
    ) -> Result<(), GateError> {
        if channel != ChannelKind::ApproveSock {
            return Err(GateError::PermissionDenied(
                "approval token rejected on agent.sock (physical channel separation)".into(),
            ));
        }

        let entry = self.pending.get_mut(&token.challenge_nonce).ok_or_else(|| {
            GateError::PermissionDenied("unknown or forged approval challenge nonce".into())
        })?;

        if entry.consumed {
            return Err(GateError::PermissionDenied(
                "replayed approval token (already consumed)".into(),
            ));
        }

        if now_mono_ms > entry.expires_mono_ms {
            entry.consumed = true;
            return Err(GateError::PermissionDenied("approval token expired".into()));
        }

        if entry.session_id != expected_session_id || token.session_id != expected_session_id {
            return Err(GateError::PermissionDenied(
                "cross-session approval token mismatch".into(),
            ));
        }

        if !ct_eq_32(&entry.action_sha256, &expected_action_sha256)
            || !ct_eq_32(&token.action_sha256, &expected_action_sha256)
        {
            return Err(GateError::PermissionDenied(
                "approval action_sha256 mismatch".into(),
            ));
        }

        if token.expires_mono_ms != entry.expires_mono_ms {
            return Err(GateError::PermissionDenied(
                "approval expiry tampering detected".into(),
            ));
        }

        let expected_mac = compute_approval_hmac(
            &self.daemon_hmac_key,
            &entry.session_id,
            &entry.challenge_nonce,
            &entry.action_sha256,
            entry.expires_mono_ms,
        );

        if !ct_eq_32(&expected_mac, &token.hmac_sha256) {
            return Err(GateError::PermissionDenied(
                "invalid HMAC-SHA256 approval signature".into(),
            ));
        }

        entry.consumed = true;
        Ok(())
    }

    pub fn prune_expired(&mut self, now_mono_ms: u64) {
        self.pending
            .retain(|_, v| !v.consumed && now_mono_ms <= v.expires_mono_ms);
    }

    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    /// Returns a deterministic list of all unconsumed pending approval challenges.
    pub fn list_pending(&self) -> Vec<PendingApproval> {
        let mut items: Vec<PendingApproval> = self
            .pending
            .values()
            .filter(|v| !v.consumed)
            .cloned()
            .collect();
        items.sort_by(|a, b| {
            a.expires_mono_ms
                .cmp(&b.expires_mono_ms)
                .then_with(|| a.session_id.cmp(&b.session_id))
                .then_with(|| a.challenge_nonce.cmp(&b.challenge_nonce))
        });
        items
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crypto::sha256;

    #[test]
    fn channel_separation_and_single_use_hmac() {
        let key = sha256(b"operator-secret-key-2026");
        let approve_ch = ApproveChannel::default_production(key);
        let mut gate = ApprovalGate::new(key);
        let action_hash = sha256(b"mutate:/etc/test");

        let pending = gate.issue_challenge("sess-A", action_hash, 1000, 5000);
        let token = approve_ch.sign_challenge(&pending);

        // Agent channel must reject valid token!
        assert!(matches!(
            gate.verify_and_consume(ChannelKind::AgentSock, &token, "sess-A", action_hash, 1500),
            Err(GateError::PermissionDenied(_))
        ));

        // Cross-session must reject!
        assert!(matches!(
            gate.verify_and_consume(ChannelKind::ApproveSock, &token, "sess-B", action_hash, 1500),
            Err(GateError::PermissionDenied(_))
        ));

        // Valid approve.sock succeeds once.
        assert!(gate
            .verify_and_consume(ChannelKind::ApproveSock, &token, "sess-A", action_hash, 1500)
            .is_ok());

        // Replay fails closed!
        assert!(matches!(
            gate.verify_and_consume(ChannelKind::ApproveSock, &token, "sess-A", action_hash, 1501),
            Err(GateError::PermissionDenied(_))
        ));
    }

    #[test]
    fn expired_and_forged_tokens_fail_closed() {
        let key = sha256(b"daemon-key");
        let wrong_key = sha256(b"attacker-key");
        let bad_ch = ApproveChannel::default_production(wrong_key);
        let good_ch = ApproveChannel::default_production(key);
        let mut gate = ApprovalGate::new(key);
        let action_hash = sha256(b"mutate:foo");

        let p1 = gate.issue_challenge("s1", action_hash, 100, 500);
        let forged = bad_ch.sign_challenge(&p1);
        assert!(gate
            .verify_and_consume(ChannelKind::ApproveSock, &forged, "s1", action_hash, 200)
            .is_err());

        let valid = good_ch.sign_challenge(&p1);
        assert!(gate
            .verify_and_consume(ChannelKind::ApproveSock, &valid, "s1", action_hash, 601)
            .is_err());
    }
}
