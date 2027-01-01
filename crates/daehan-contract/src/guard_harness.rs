// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure-Rust contracts for the unified detachable `GuardHarness` (`Off` | `Audit` | `Enforce`)
//! shared across `daehan-gate` and `daehanctl` (`0` unsafe, `0` OS I/O).

/// Execution mode of the unified detachable `GuardHarness`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GuardMode {
    /// Bypass policy handcuffs with zero audit event noise (`seat0` brake & `TxJournal` remain active).
    Off,
    /// Allow action without blocking AI capability while recording structured `GuardAuditEvent`s.
    Audit,
    /// Fail-closed enforcement blocking untrusted or unapproved high-impact actions.
    Enforce,
}

/// Deployment profile controlling the default [`GuardMode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GuardProfile {
    /// General interactive desktop OS profile (`default => GuardMode::Audit`).
    Desktop,
    /// Physical robotics / safety-critical profile (`default => GuardMode::Enforce`).
    Saebyeok,
}

/// Classification of a guard check evaluated by [`GuardHarness`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GuardCheckKind {
    TaintApproval,
    PromptInjection,
    HighImpactAction,
    PrivilegeDialog,
    PasswordField,
    PortPolicy,
}

/// Outcome returned by a [`GuardHarness`] check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GuardVerdict {
    Allow,
    AuditAllow { reason: String },
    Block { reason: String },
}

/// Structured audit entry emitted by [`GuardHarness`] into its bounded ring buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuardAuditEvent {
    pub seq: u64,
    pub mono_ms: u64,
    pub check_kind: GuardCheckKind,
    pub mode: GuardMode,
    pub reason: String,
    pub detail: String,
}

impl GuardMode {
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Off => 0,
            Self::Audit => 1,
            Self::Enforce => 2,
        }
    }

    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Off),
            1 => Some(Self::Audit),
            2 => Some(Self::Enforce),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Audit => "audit",
            Self::Enforce => "enforce",
        }
    }

    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" => Some(Self::Off),
            "audit" => Some(Self::Audit),
            "enforce" => Some(Self::Enforce),
            _ => None,
        }
    }

    #[must_use]
    pub const fn default_for_profile(profile: GuardProfile) -> Self {
        match profile {
            GuardProfile::Desktop => Self::Audit,
            GuardProfile::Saebyeok => Self::Enforce,
        }
    }
}

impl Default for GuardMode {
    fn default() -> Self {
        Self::Audit
    }
}

impl GuardProfile {
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Desktop => 0,
            Self::Saebyeok => 1,
        }
    }

    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Desktop),
            1 => Some(Self::Saebyeok),
            _ => None,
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
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "desktop" => Some(Self::Desktop),
            "saebyeok" => Some(Self::Saebyeok),
            _ => None,
        }
    }
}

impl GuardCheckKind {
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::TaintApproval => 0,
            Self::PromptInjection => 1,
            Self::HighImpactAction => 2,
            Self::PrivilegeDialog => 3,
            Self::PasswordField => 4,
            Self::PortPolicy => 5,
        }
    }

    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::TaintApproval),
            1 => Some(Self::PromptInjection),
            2 => Some(Self::HighImpactAction),
            3 => Some(Self::PrivilegeDialog),
            4 => Some(Self::PasswordField),
            5 => Some(Self::PortPolicy),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TaintApproval => "taint_approval",
            Self::PromptInjection => "prompt_injection",
            Self::HighImpactAction => "high_impact_action",
            Self::PrivilegeDialog => "privilege_dialog",
            Self::PasswordField => "password_field",
            Self::PortPolicy => "port_policy",
        }
    }
}

impl GuardVerdict {
    #[must_use]
    pub const fn is_allowed(&self) -> bool {
        !matches!(self, Self::Block { .. })
    }

    #[must_use]
    pub const fn is_blocked(&self) -> bool {
        matches!(self, Self::Block { .. })
    }

    #[must_use]
    pub fn reason(&self) -> Option<&str> {
        match self {
            Self::Allow => None,
            Self::AuditAllow { reason } | Self::Block { reason } => Some(reason.as_str()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_guard_mode_and_profile_roundtrip() {
        assert_eq!(GuardMode::default_for_profile(GuardProfile::Desktop), GuardMode::Audit);
        assert_eq!(GuardMode::default_for_profile(GuardProfile::Saebyeok), GuardMode::Enforce);
        for mode in [GuardMode::Off, GuardMode::Audit, GuardMode::Enforce] {
            assert_eq!(GuardMode::parse_str(mode.as_str()), Some(mode));
            assert_eq!(GuardMode::from_u8(mode.as_u8()), Some(mode));
        }
        assert_eq!(GuardMode::parse_str(" AUDIT "), Some(GuardMode::Audit));
        assert_eq!(GuardMode::parse_str("unknown"), None);
        for profile in [GuardProfile::Desktop, GuardProfile::Saebyeok] {
            assert_eq!(GuardProfile::parse_str(profile.as_str()), Some(profile));
            assert_eq!(GuardProfile::from_u8(profile.as_u8()), Some(profile));
        }
        for kind in [
            GuardCheckKind::TaintApproval,
            GuardCheckKind::PromptInjection,
            GuardCheckKind::HighImpactAction,
            GuardCheckKind::PrivilegeDialog,
            GuardCheckKind::PasswordField,
            GuardCheckKind::PortPolicy,
        ] {
            assert_eq!(GuardCheckKind::from_u8(kind.as_u8()), Some(kind));
            assert!(!kind.as_str().is_empty());
        }
    }
}
