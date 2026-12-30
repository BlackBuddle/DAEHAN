// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Generic first-token logprob extraction, constrained 1-token argmax, and IPC wire conversion
//! (`#![forbid(unsafe_code)]`, `0` network I/O, `0` application coupling).

use daehan_contract::{IpcTokenLogprob, IPC_MAX_TOKEN_BYTES, IPC_MAX_TOP_LOGPROBS};
use daehan_core::{extract_top_logprobs_subspace, TokenLogprobEntry, TokenizerCodec};

/// Decode a single token ID into a bounded UTF-8 string (`<= 32 B`, char-boundary safe).
#[must_use]
pub fn decode_bounded_token_utf8(tokenizer: &TokenizerCodec, token_id: u32) -> String {
    let raw = tokenizer.decode(&[token_id]).unwrap_or_default();
    if raw.len() <= IPC_MAX_TOKEN_BYTES {
        return raw;
    }
    let mut end = IPC_MAX_TOKEN_BYTES;
    while end > 0 && !raw.is_char_boundary(end) {
        end -= 1;
    }
    raw[..end].to_owned()
}

/// Build up to `top_logprobs` (or `allowed_token_ids.len().min(20)` when `top_logprobs == 0`)
/// first-token log-probability entries from raw decode step-0 logits.
#[must_use]
pub fn build_first_token_logprobs(
    logits: &[f32],
    allowed_token_ids: &[u32],
    top_logprobs: u8,
    tokenizer: &TokenizerCodec,
) -> Vec<TokenLogprobEntry> {
    if logits.is_empty() || (top_logprobs == 0 && allowed_token_ids.is_empty()) {
        return Vec::new();
    }
    let requested_k = if top_logprobs > 0 {
        usize::from(top_logprobs).min(IPC_MAX_TOP_LOGPROBS)
    } else {
        allowed_token_ids.len().min(IPC_MAX_TOP_LOGPROBS)
    };
    extract_top_logprobs_subspace(logits, allowed_token_ids, requested_k)
        .into_iter()
        .map(|(token_id, logprob)| TokenLogprobEntry {
            token_id,
            token_utf8: decode_bounded_token_utf8(tokenizer, token_id),
            logprob,
        })
        .collect()
}

/// Pick the deterministic argmax token ID restricted strictly to finite logits within
/// `allowed_token_ids` (tie-break: lowest `token_id`).
#[must_use]
pub fn pick_constrained_argmax(logits: &[f32], allowed_token_ids: &[u32]) -> Option<u32> {
    let mut best: Option<(u32, f32)> = None;
    for &tid in allowed_token_ids {
        let Some(&z) = logits.get(tid as usize) else {
            continue;
        };
        if !z.is_finite() {
            continue;
        }
        match best {
            None => best = Some((tid, z)),
            Some((btid, bz)) if z > bz || (z == bz && tid < btid) => best = Some((tid, z)),
            _ => {}
        }
    }
    best.map(|(tid, _)| tid)
}

/// Convert [`TokenLogprobEntry`] list into bounded [`IpcTokenLogprob`] wire entries.
#[must_use]
pub fn to_ipc_token_logprobs(entries: &[TokenLogprobEntry]) -> Vec<IpcTokenLogprob> {
    entries
        .iter()
        .take(IPC_MAX_TOP_LOGPROBS)
        .filter(|e| e.logprob.is_finite())
        .map(|e| {
            let mut end = e.token_utf8.len().min(IPC_MAX_TOKEN_BYTES);
            while end > 0 && !e.token_utf8.is_char_boundary(end) {
                end -= 1;
            }
            IpcTokenLogprob {
                token_id: e.token_id,
                logprob_f32: e.logprob,
                token_bytes: e.token_utf8.as_bytes()[..end].to_vec(),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constrained_argmax_and_ipc_conversion_work() {
        let logits = [9.0, 2.5, 2.5, f32::NAN, -1.0];
        assert_eq!(pick_constrained_argmax(&logits, &[2, 1, 3, 4]), Some(1));
        assert_eq!(pick_constrained_argmax(&logits, &[3, 99]), None);

        let wire = to_ipc_token_logprobs(&[
            TokenLogprobEntry {
                token_id: 32,
                token_utf8: "A".to_owned(),
                logprob: -0.1,
            },
            TokenLogprobEntry {
                token_id: 33,
                token_utf8: "B".to_owned(),
                logprob: f32::NAN,
            },
        ]);
        assert_eq!(wire.len(), 1);
        assert_eq!(wire[0].token_id, 32);
        assert_eq!(wire[0].token_bytes, b"A");
    }
}
