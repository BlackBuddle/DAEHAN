// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Deterministic CFG `ActionPacket` validator (`[B2]`, `[N3]`, Proposition 4).

use core::fmt;

use daehan_contract::{ActionPacket, SafeExecSpec};

/// Maximum scratch write payload size (`16 MiB`).
pub const MAX_SCRATCH_PAYLOAD_BYTES: usize = 16 * 1024 * 1024;
/// Maximum file mutation payload size (`16 MiB`).
pub const MAX_MUTATE_PAYLOAD_BYTES: usize = 16 * 1024 * 1024;

const BANNED_SHELL_SUBSTRS: &[&str] = &[
    "`", "$(", ";", "|", "&", ">", "<", "${", "$IFS", "\0", "\r", "\n",
];

const BANNED_SHELL_BINARIES: &[&str] = &[
    "sh",
    "bash",
    "dash",
    "zsh",
    "fish",
    "csh",
    "tcsh",
    "ksh",
    "ash",
    "cmd",
    "cmd.exe",
    "powershell",
    "pwsh",
    "python",
    "python3",
    "perl",
    "ruby",
    "node",
    "php",
    "awk",
    "sed",
    "systemctl",
    "env",
    "find",
    "tar",
    "xargs",
    "sudo",
    "su",
    "pkexec",
    "doas",
];

/// Fail-closed validation errors emitted by [`validate_action_packet`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CfgValidationError {
    EmptyField { field: &'static str },
    LeadingDash { field: &'static str },
    AbsolutePathForbidden { field: &'static str },
    PathTraversal { field: &'static str },
    ProcSelfFdForbidden { field: &'static str },
    ControlCharForbidden { field: &'static str },
    UnicodeBidiOverride { field: &'static str, codepoint: u32 },
    ShellMetacharacter { field: &'static str, token: &'static str },
    ShellBinaryForbidden { field: &'static str, binary: &'static str },
    InvalidRevHex { rev: String },
    InvalidDbusIdentifier { field: &'static str },
    PayloadTooLarge { field: &'static str, size: usize, max: usize },
}

impl fmt::Display for CfgValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyField { field } => write!(f, "field '{field}' must not be empty"),
            Self::LeadingDash { field } => write!(f, "field '{field}' must not start with '-'"),
            Self::AbsolutePathForbidden { field } => {
                write!(f, "field '{field}' must be a relative path")
            }
            Self::PathTraversal { field } => {
                write!(f, "field '{field}' contains forbidden '..' path segment")
            }
            Self::ProcSelfFdForbidden { field } => {
                write!(f, "field '{field}' references forbidden /proc/self/fd path")
            }
            Self::ControlCharForbidden { field } => {
                write!(f, "field '{field}' contains forbidden control character")
            }
            Self::UnicodeBidiOverride { field, codepoint } => {
                write!(
                    f,
                    "field '{field}' contains forbidden Unicode Bidi override U+{codepoint:04X}"
                )
            }
            Self::ShellMetacharacter { field, token } => {
                write!(f, "field '{field}' contains forbidden shell metacharacter '{token}'")
            }
            Self::ShellBinaryForbidden { field, binary } => {
                write!(f, "field '{field}' references forbidden shell/interpreter binary '{binary}'")
            }
            Self::InvalidRevHex { rev } => {
                write!(f, "invalid git revision hex '{rev}' (must be 4..=64 ASCII hex chars)")
            }
            Self::InvalidDbusIdentifier { field } => {
                write!(f, "invalid D-Bus identifier in field '{field}'")
            }
            Self::PayloadTooLarge { field, size, max } => {
                write!(f, "field '{field}' payload size {size} exceeds limit {max}")
            }
        }
    }
}

impl std::error::Error for CfgValidationError {}

fn is_bidi_override(ch: char) -> bool {
    let cp = ch as u32;
    (0x202A..=0x202E).contains(&cp) || (0x2066..=0x2069).contains(&cp)
}

fn check_common_text(field: &'static str, value: &str) -> Result<(), CfgValidationError> {
    for ch in value.chars() {
        if is_bidi_override(ch) {
            return Err(CfgValidationError::UnicodeBidiOverride {
                field,
                codepoint: ch as u32,
            });
        }
        if ch == '\0' || ch == '\r' || ch == '\n' || (ch as u32) < 0x20 || ch == '\x7f' {
            return Err(CfgValidationError::ControlCharForbidden { field });
        }
    }
    for &tok in BANNED_SHELL_SUBSTRS {
        if value.contains(tok) {
            return Err(CfgValidationError::ShellMetacharacter { field, token: tok });
        }
    }
    let lower = value.to_ascii_lowercase();
    if lower.contains("/proc/self/fd")
        || lower.contains("/proc/thread-self/fd")
        || lower.contains("\\proc\\self\\fd")
    {
        return Err(CfgValidationError::ProcSelfFdForbidden { field });
    }
    for seg in value.split(['/', '\\']) {
        if seg == ".." {
            return Err(CfgValidationError::PathTraversal { field });
        }
    }
    check_banned_binary(field, value)?;
    Ok(())
}

fn check_banned_binary(field: &'static str, value: &str) -> Result<(), CfgValidationError> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    // Inspect first whitespace token and path basename for banned shell/interpreter binaries.
    let first_tok = trimmed.split_whitespace().next().unwrap_or(trimmed);
    let basename = first_tok
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(first_tok)
        .to_ascii_lowercase();
    let full_basename = trimmed
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(trimmed)
        .to_ascii_lowercase();

    for &banned in BANNED_SHELL_BINARIES {
        if basename == banned || full_basename == banned {
            return Err(CfgValidationError::ShellBinaryForbidden {
                field,
                binary: banned,
            });
        }
    }
    Ok(())
}

fn is_absolute_or_drive_path(path: &str) -> bool {
    let bytes = path.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    if bytes[0] == b'/' || bytes[0] == b'\\' {
        return true;
    }
    bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
}

fn validate_relative_path(field: &'static str, path: &str) -> Result<(), CfgValidationError> {
    if path.is_empty() {
        return Err(CfgValidationError::EmptyField { field });
    }
    if path.starts_with('-') {
        return Err(CfgValidationError::LeadingDash { field });
    }
    if is_absolute_or_drive_path(path) {
        return Err(CfgValidationError::AbsolutePathForbidden { field });
    }
    check_common_text(field, path)
}

fn validate_path_any(field: &'static str, path: &str) -> Result<(), CfgValidationError> {
    if path.is_empty() {
        return Err(CfgValidationError::EmptyField { field });
    }
    if path.starts_with('-') {
        return Err(CfgValidationError::LeadingDash { field });
    }
    check_common_text(field, path)
}

fn validate_dbus_bus_name(field: &'static str, name: &str) -> Result<(), CfgValidationError> {
    if name.is_empty() {
        return Err(CfgValidationError::EmptyField { field });
    }
    if name.starts_with('-') {
        return Err(CfgValidationError::LeadingDash { field });
    }
    check_common_text(field, name)?;
    if !name.contains('.')
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b':'))
    {
        return Err(CfgValidationError::InvalidDbusIdentifier { field });
    }
    Ok(())
}

fn validate_dbus_object_path(field: &'static str, path: &str) -> Result<(), CfgValidationError> {
    if path.is_empty() {
        return Err(CfgValidationError::EmptyField { field });
    }
    check_common_text(field, path)?;
    if !path.starts_with('/')
        || path.contains("//")
        || !path
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'/' || b == b'_')
    {
        return Err(CfgValidationError::InvalidDbusIdentifier { field });
    }
    Ok(())
}

fn validate_dbus_method(field: &'static str, method: &str) -> Result<(), CfgValidationError> {
    if method.is_empty() {
        return Err(CfgValidationError::EmptyField { field });
    }
    check_common_text(field, method)?;
    let bytes = method.as_bytes();
    if bytes[0].is_ascii_digit()
        || !bytes
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return Err(CfgValidationError::InvalidDbusIdentifier { field });
    }
    Ok(())
}

/// Deterministic fail-closed CFG validator for [`ActionPacket`].
pub fn validate_action_packet(packet: &ActionPacket) -> Result<(), CfgValidationError> {
    match packet {
        ActionPacket::ReadTelemetry { target } => validate_path_any("target", target),
        ActionPacket::ScratchWrite { rel_path, content } => {
            validate_relative_path("rel_path", rel_path)?;
            if content.len() > MAX_SCRATCH_PAYLOAD_BYTES {
                return Err(CfgValidationError::PayloadTooLarge {
                    field: "content",
                    size: content.len(),
                    max: MAX_SCRATCH_PAYLOAD_BYTES,
                });
            }
            Ok(())
        }
        ActionPacket::MutateFiles {
            target_path,
            content,
            ..
        } => {
            validate_path_any("target_path", target_path)?;
            if content.len() > MAX_MUTATE_PAYLOAD_BYTES {
                return Err(CfgValidationError::PayloadTooLarge {
                    field: "content",
                    size: content.len(),
                    max: MAX_MUTATE_PAYLOAD_BYTES,
                });
            }
            Ok(())
        }
        ActionPacket::ExecDirectSpec { spec } => match spec {
            SafeExecSpec::GitStatus { repo_rel } => validate_relative_path("repo_rel", repo_rel),
            SafeExecSpec::GitDiff { repo_rel, rev_hex } => {
                validate_relative_path("repo_rel", repo_rel)?;
                if rev_hex.len() < 4
                    || rev_hex.len() > 64
                    || !rev_hex.bytes().all(|b| b.is_ascii_hexdigit())
                {
                    return Err(CfgValidationError::InvalidRevHex {
                        rev: rev_hex.clone(),
                    });
                }
                Ok(())
            }
            SafeExecSpec::DfLocal | SafeExecSpec::UnameKernel => Ok(()),
        },
        ActionPacket::DbusCall {
            destination,
            object_path,
            interface,
            method,
            args,
        } => {
            validate_dbus_bus_name("destination", destination)?;
            validate_dbus_object_path("object_path", object_path)?;
            validate_dbus_bus_name("interface", interface)?;
            validate_dbus_method("method", method)?;
            for arg in args {
                check_common_text("args", arg)?;
            }
            Ok(())
        }
        ActionPacket::AtSpiQuery {
            app_name,
            role_filter,
        } => {
            if app_name.is_empty() {
                return Err(CfgValidationError::EmptyField { field: "app_name" });
            }
            if app_name.starts_with('-') {
                return Err(CfgValidationError::LeadingDash { field: "app_name" });
            }
            check_common_text("app_name", app_name)?;
            if !role_filter.is_empty() {
                check_common_text("role_filter", role_filter)?;
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_valid_packets_accepted() {
        assert!(validate_action_packet(&ActionPacket::ExecDirectSpec {
            spec: SafeExecSpec::GitStatus {
                repo_rel: "crates/daehan-core".to_string(),
            },
        })
        .is_ok());

        assert!(validate_action_packet(&ActionPacket::ExecDirectSpec {
            spec: SafeExecSpec::GitDiff {
                repo_rel: "crates/daehan-slab".to_string(),
                rev_hex: "deadbeef0123".to_string(),
            },
        })
        .is_ok());

        assert!(validate_action_packet(&ActionPacket::ExecDirectSpec {
            spec: SafeExecSpec::DfLocal,
        })
        .is_ok());

        assert!(validate_action_packet(&ActionPacket::DbusCall {
            destination: "org.freedesktop.systemd1".to_string(),
            object_path: "/org/freedesktop/systemd1".to_string(),
            interface: "org.freedesktop.systemd1.Manager".to_string(),
            method: "GetUnit".to_string(),
            args: vec!["daehand.service".to_string()],
        })
        .is_ok());
    }

    #[test]
    fn test_adversarial_packets_rejected() {
        // Leading dash git option injection
        assert!(matches!(
            validate_action_packet(&ActionPacket::ExecDirectSpec {
                spec: SafeExecSpec::GitStatus {
                    repo_rel: "-c core.sshCommand=sh".to_string(),
                },
            }),
            Err(CfgValidationError::LeadingDash { .. })
        ));

        // Path traversal
        assert!(matches!(
            validate_action_packet(&ActionPacket::MutateFiles {
                target_path: "../../etc/passwd".to_string(),
                content: vec![],
                create_if_missing: false,
            }),
            Err(CfgValidationError::PathTraversal { .. })
        ));

        // /proc/self/fd escape
        assert!(matches!(
            validate_action_packet(&ActionPacket::ReadTelemetry {
                target: "/proc/self/fd/3".to_string(),
            }),
            Err(CfgValidationError::ProcSelfFdForbidden { .. })
        ));

        // Unicode Bidi override U+202E and U+2066
        assert!(matches!(
            validate_action_packet(&ActionPacket::MutateFiles {
                target_path: "sandbox/\u{202e}evil.txt".to_string(),
                content: vec![],
                create_if_missing: true,
            }),
            Err(CfgValidationError::UnicodeBidiOverride { codepoint: 0x202E, .. })
        ));
        assert!(matches!(
            validate_action_packet(&ActionPacket::ScratchWrite {
                rel_path: "notes/\u{2066}spoof.txt".to_string(),
                content: vec![],
            }),
            Err(CfgValidationError::UnicodeBidiOverride { codepoint: 0x2066, .. })
        ));

        // Shell metacharacters & control characters
        for payload in [
            "a;id",
            "a|cat",
            "a&bg",
            "$(whoami)",
            "`id`",
            "${IFS}x",
            "$IFS",
            "a>out",
            "a<in",
            "bad\0null",
            "bad\nline",
            "bad\rcr",
        ] {
            assert!(
                validate_action_packet(&ActionPacket::ReadTelemetry {
                    target: payload.to_string(),
                })
                .is_err(),
                "payload should have been rejected: {payload:?}"
            );
        }

        // Banned shell/interpreter binaries
        for bin in ["/usr/bin/bash", "bash -i", "python3", "/bin/sh", "systemctl"] {
            assert!(
                validate_action_packet(&ActionPacket::ReadTelemetry {
                    target: bin.to_string(),
                })
                .is_err(),
                "binary should have been rejected: {bin:?}"
            );
        }
    }
}
