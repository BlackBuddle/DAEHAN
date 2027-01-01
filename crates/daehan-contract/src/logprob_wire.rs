// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Deterministic binary wire helpers for generic first-token logprob options and results
//! (`#![forbid(unsafe_code)]`, `0` OS/FFI, `0` application coupling).

/// Maximum number of top-k first-token logprob entries permitted on IPC wire.
pub const IPC_MAX_TOP_LOGPROBS: usize = 20;
/// Maximum number of allowed token IDs permitted in a logprob subspace constraint on IPC wire.
pub const IPC_MAX_ALLOWED_TOKEN_IDS: usize = 64;
/// Maximum UTF-8 byte length of `token_bytes` per [`IpcTokenLogprob`] entry.
pub const IPC_MAX_TOKEN_BYTES: usize = 32;

const PACKET_CRC_BYTES: usize = 4;
const MAX_MSG_BYTES_FALLBACK: usize = 4 * 1024 * 1024;

/// Pure error type avoiding cyclic dependency with `crate::ipc`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LogprobWireError {
    PayloadTooLarge { total_bytes: usize, max_bytes: usize },
    Truncated { expected: usize, actual: usize },
    InvalidFlags(u8),
    InvalidUtf8,
    NonFiniteLogprob,
}

/// Compact wire entry describing one candidate token and its log-probability at decode step 0.
#[derive(Debug, Clone, PartialEq)]
pub struct IpcTokenLogprob {
    pub token_id: u32,
    pub logprob_f32: f32,
    pub token_bytes: Vec<u8>,
}

impl IpcTokenLogprob {
    /// Validate invariants (`logprob_f32.is_finite()`, `token_bytes.len() <= 32`, valid UTF-8).
    pub fn validate(&self) -> Result<(), LogprobWireError> {
        if !self.logprob_f32.is_finite() {
            return Err(LogprobWireError::NonFiniteLogprob);
        }
        if self.token_bytes.len() > IPC_MAX_TOKEN_BYTES {
            return Err(LogprobWireError::PayloadTooLarge {
                total_bytes: self.token_bytes.len(),
                max_bytes: IPC_MAX_TOKEN_BYTES,
            });
        }
        if core::str::from_utf8(&self.token_bytes).is_err() {
            return Err(LogprobWireError::InvalidUtf8);
        }
        Ok(())
    }
}
fn check_add(a: usize, b: usize) -> Result<usize, LogprobWireError> {
    a.checked_add(b).ok_or(LogprobWireError::PayloadTooLarge {
        total_bytes: usize::MAX,
        max_bytes: MAX_MSG_BYTES_FALLBACK,
    })
}
fn check_cursor_end(cursor: usize, delta: usize, limit: usize, actual: usize) -> Result<usize, LogprobWireError> {
    let end = cursor.checked_add(delta).ok_or(LogprobWireError::Truncated {
        expected: usize::MAX,
        actual,
    })?;
    if end > limit {
        return Err(LogprobWireError::Truncated {
            expected: end.saturating_add(PACKET_CRC_BYTES),
            actual,
        });
    }
    Ok(end)
}

/// Compute exact encoded trailer byte size for `(top_logprobs, allowed_token_ids)`.
pub fn logprob_opts_trailer_bytes(
    top_logprobs: u8,
    allowed_token_ids: &[u32],
) -> Result<usize, LogprobWireError> {
    if usize::from(top_logprobs) > IPC_MAX_TOP_LOGPROBS {
        return Err(LogprobWireError::PayloadTooLarge {
            total_bytes: usize::from(top_logprobs),
            max_bytes: IPC_MAX_TOP_LOGPROBS,
        });
    }
    if allowed_token_ids.len() > IPC_MAX_ALLOWED_TOKEN_IDS {
        return Err(LogprobWireError::PayloadTooLarge {
            total_bytes: allowed_token_ids.len(),
            max_bytes: IPC_MAX_ALLOWED_TOKEN_IDS,
        });
    }
    check_add(2, allowed_token_ids.len().saturating_mul(4))
}

/// Append deterministic binary encoding of `(top_logprobs, allowed_token_ids)` into `out`.
pub fn encode_logprob_opts_trailer(
    top_logprobs: u8,
    allowed_token_ids: &[u32],
    out: &mut Vec<u8>,
) -> Result<(), LogprobWireError> {
    let _ = logprob_opts_trailer_bytes(top_logprobs, allowed_token_ids)?;
    out.push(top_logprobs);
    out.push(allowed_token_ids.len() as u8);
    for &tid in allowed_token_ids {
        out.extend_from_slice(&tid.to_le_bytes());
    }
    Ok(())
}

/// Decode and validate `(top_logprobs, allowed_token_ids)` trailer (fail-closed if empty when flagged).
pub fn decode_logprob_opts_trailer(
    src: &[u8],
    cursor: &mut usize,
    max_end: usize,
    flags: u8,
) -> Result<(u8, Vec<u32>), LogprobWireError> {
    let limit = max_end.min(src.len());
    let hdr_end = check_cursor_end(*cursor, 2, limit, src.len())?;
    let top_logprobs = src[*cursor];
    let count = usize::from(src[*cursor + 1]);
    *cursor = hdr_end;
    if usize::from(top_logprobs) > IPC_MAX_TOP_LOGPROBS {
        return Err(LogprobWireError::PayloadTooLarge {
            total_bytes: usize::from(top_logprobs),
            max_bytes: IPC_MAX_TOP_LOGPROBS,
        });
    }
    if count > IPC_MAX_ALLOWED_TOKEN_IDS {
        return Err(LogprobWireError::PayloadTooLarge {
            total_bytes: count,
            max_bytes: IPC_MAX_ALLOWED_TOKEN_IDS,
        });
    }
    if top_logprobs == 0 && count == 0 {
        return Err(LogprobWireError::InvalidFlags(flags));
    }
    let ids_end = check_cursor_end(*cursor, count.saturating_mul(4), limit, src.len())?;
    let mut allowed = Vec::with_capacity(count);
    for i in 0..count {
        let o = *cursor + i * 4;
        allowed.push(u32::from_le_bytes([src[o], src[o + 1], src[o + 2], src[o + 3]]));
    }
    *cursor = ids_end;
    Ok((top_logprobs, allowed))
}

/// Compute exact encoded trailer byte size for `first_token_logprobs`.
pub fn first_token_logprobs_trailer_bytes(
    entries: &[IpcTokenLogprob],
) -> Result<usize, LogprobWireError> {
    if entries.len() > IPC_MAX_TOP_LOGPROBS {
        return Err(LogprobWireError::PayloadTooLarge {
            total_bytes: entries.len(),
            max_bytes: IPC_MAX_TOP_LOGPROBS,
        });
    }
    let mut total = 1usize;
    for entry in entries {
        entry.validate()?;
        total = check_add(check_add(total, 9)?, entry.token_bytes.len())?;
    }
    Ok(total)
}

/// Append deterministic binary encoding of `first_token_logprobs` into `out`.
pub fn encode_first_token_logprobs_trailer(
    entries: &[IpcTokenLogprob],
    out: &mut Vec<u8>,
) -> Result<(), LogprobWireError> {
    let _ = first_token_logprobs_trailer_bytes(entries)?;
    out.push(entries.len() as u8);
    for entry in entries {
        out.extend_from_slice(&entry.token_id.to_le_bytes());
        out.extend_from_slice(&entry.logprob_f32.to_bits().to_le_bytes());
        out.push(entry.token_bytes.len() as u8);
        out.extend_from_slice(&entry.token_bytes);
    }
    Ok(())
}

/// Decode and validate `first_token_logprobs` trailer (fail-closed if empty when flagged).
pub fn decode_first_token_logprobs_trailer(
    src: &[u8],
    cursor: &mut usize,
    max_end: usize,
    flags: u8,
) -> Result<Vec<IpcTokenLogprob>, LogprobWireError> {
    let limit = max_end.min(src.len());
    let cnt_end = check_cursor_end(*cursor, 1, limit, src.len())?;
    let count = usize::from(src[*cursor]);
    *cursor = cnt_end;
    if count == 0 {
        return Err(LogprobWireError::InvalidFlags(flags));
    }
    if count > IPC_MAX_TOP_LOGPROBS {
        return Err(LogprobWireError::PayloadTooLarge {
            total_bytes: count,
            max_bytes: IPC_MAX_TOP_LOGPROBS,
        });
    }
    let mut entries = Vec::with_capacity(count);
    for _ in 0..count {
        let entry_hdr_end = check_cursor_end(*cursor, 9, limit, src.len())?;
        let o = *cursor;
        let token_id = u32::from_le_bytes([src[o], src[o + 1], src[o + 2], src[o + 3]]);
        let logprob_f32 = f32::from_bits(u32::from_le_bytes([src[o + 4], src[o + 5], src[o + 6], src[o + 7]]));
        let tok_len = usize::from(src[o + 8]);
        *cursor = entry_hdr_end;
        if !logprob_f32.is_finite() {
            return Err(LogprobWireError::NonFiniteLogprob);
        }
        if tok_len > IPC_MAX_TOKEN_BYTES {
            return Err(LogprobWireError::PayloadTooLarge {
                total_bytes: tok_len,
                max_bytes: IPC_MAX_TOKEN_BYTES,
            });
        }
        let tok_end = check_cursor_end(*cursor, tok_len, limit, src.len())?;
        let token_bytes = src[*cursor..tok_end].to_vec();
        if core::str::from_utf8(&token_bytes).is_err() {
            return Err(LogprobWireError::InvalidUtf8);
        }
        *cursor = tok_end;
        entries.push(IpcTokenLogprob { token_id, logprob_f32, token_bytes });
    }
    Ok(entries)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_bounds_enforced() {
        let mut buf = Vec::new();
        encode_logprob_opts_trailer(5, &[32, 33, 52], &mut buf).unwrap();
        assert_eq!(buf.len(), logprob_opts_trailer_bytes(5, &[32, 33, 52]).unwrap());
        let mut cur = 0;
        let (k, ids) = decode_logprob_opts_trailer(&buf, &mut cur, buf.len(), 0x40).unwrap();
        assert_eq!((k, ids, cur), (5, vec![32, 33, 52], buf.len()));

        let entries = vec![
            IpcTokenLogprob { token_id: 32, logprob_f32: -0.05, token_bytes: b"A".to_vec() },
            IpcTokenLogprob { token_id: 52, logprob_f32: -3.2, token_bytes: b"U".to_vec() },
        ];
        let mut rbuf = Vec::new();
        encode_first_token_logprobs_trailer(&entries, &mut rbuf).unwrap();
        assert_eq!(rbuf.len(), first_token_logprobs_trailer_bytes(&entries).unwrap());
        let mut rcur = 0;
        assert_eq!(decode_first_token_logprobs_trailer(&rbuf, &mut rcur, rbuf.len(), 0x08).unwrap(), entries);
        assert_eq!(rcur, rbuf.len());
        assert!(encode_logprob_opts_trailer(21, &[], &mut Vec::new()).is_err());
        assert!(encode_logprob_opts_trailer(1, &[0u32; 65], &mut Vec::new()).is_err());
        assert!(encode_first_token_logprobs_trailer(&[IpcTokenLogprob { token_id: 1, logprob_f32: f32::NAN, token_bytes: b"A".to_vec() }], &mut Vec::new()).is_err());
        assert!(encode_first_token_logprobs_trailer(&[IpcTokenLogprob { token_id: 1, logprob_f32: -1.0, token_bytes: vec![b'x'; 33] }], &mut Vec::new()).is_err());
    }
}
