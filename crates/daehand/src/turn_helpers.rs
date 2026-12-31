// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Shared zero-bloat turn execution hooks (`< 50 ms` prefill/vision/decode cancellation +
//! progress-gated watchdog reporting), `O(1)` incremental UTF-8 stream decoding, multimodal
//! ChatML segment planning, and resident warm-cache-preserving reclamation policy
//! (`#![forbid(unsafe_code)]`, `0` external crates).

use daehan_core::{
    build_byte_to_unicode, build_unicode_to_byte, check_stop_sequences,
    compute_free_vram_floor_mib_pct, format_chatml_prompt_with_thinking, BackgroundReclaimPolicy,
    ReclaimDecision, ReclaimSignals, StopMatchOutcome, TokenizerCodec, CHATML_IM_END,
    CHATML_IM_START, THINK_CLOSE, THINK_OPEN,
};

/// Optional per-batch / per-step cancellation and watchdog-progress callbacks threaded through
/// text prefill, vision patch prefill, and autoregressive decode loops (`< 50 ms` abort SLA).
#[derive(Clone, Copy, Default)]
pub struct TurnExecutionHooks<'a> {
    /// Returns `true` when the active IPC slot has been cancelled (`SLOT_OFF_CANCEL_EPOCH`) or the
    /// client process has terminated.
    pub is_cancelled: Option<&'a dyn Fn() -> bool>,
    /// Bumps `wd_progress_epoch` on forward compute progress so legitimate long turns never trip
    /// `systemd` `WatchdogSec=15s` while true hangs stop pinging after the stall cap.
    pub on_progress: Option<&'a dyn Fn()>,
}

impl<'a> TurnExecutionHooks<'a> {
    #[must_use]
    pub const fn none() -> Self {
        Self {
            is_cancelled: None,
            on_progress: None,
        }
    }

    /// Record forward progress and check whether immediate abort has been requested.
    #[inline]
    #[must_use]
    pub fn poll_cancelled_and_progress(&self) -> bool {
        if let Some(p) = self.on_progress {
            p();
        }
        self.is_cancelled.is_some_and(|c| c())
    }
}

/// Safe UTF-8 substring helper clamping boundaries to valid scalar boundaries.
#[inline]
#[must_use]
pub fn safe_utf8_slice(s: &str, mut start: usize, mut end: usize) -> &str {
    end = end.min(s.len());
    start = start.min(end);
    while start < end && !s.is_char_boundary(start) {
        start += 1;
    }
    while end > start && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[start..end]
}

/// `O(1)`-per-token incremental UTF-8 streaming decoder (`0` `O(N^2)` full-sequence re-decode).
///
/// Accumulates only newly emitted token bytes into a tiny (`<= 3 B` steady-state) pending buffer,
/// drains every complete UTF-8 scalar immediately into `committed_text`, holds back incomplete
/// trailing multi-byte UTF-8 sequences (`error_len() == None`), and flushes any remaining bytes at
/// EOF to match [`TokenizerCodec::decode_with_specials`] identically.
#[derive(Debug, Clone)]
pub struct IncrementalUtf8StreamDecoder {
    unicode_to_byte: [Option<u8>; 512],
    pending_bytes: Vec<u8>,
    committed_text: String,
    skip_special: bool,
}

impl IncrementalUtf8StreamDecoder {
    #[must_use]
    pub fn new(skip_special: bool) -> Self {
        let b2u = build_byte_to_unicode();
        let u2b = build_unicode_to_byte(&b2u);
        Self {
            unicode_to_byte: u2b,
            pending_bytes: Vec::with_capacity(16),
            committed_text: String::new(),
            skip_special,
        }
    }

    #[inline]
    fn drain_valid_utf8_prefix(&mut self) {
        let mut cursor = 0usize;
        while cursor < self.pending_bytes.len() {
            match core::str::from_utf8(&self.pending_bytes[cursor..]) {
                Ok(valid) => {
                    self.committed_text.push_str(valid);
                    cursor = self.pending_bytes.len();
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        if let Ok(valid) =
                            core::str::from_utf8(&self.pending_bytes[cursor..cursor + valid_up_to])
                        {
                            self.committed_text.push_str(valid);
                        }
                        cursor += valid_up_to;
                    }
                    if let Some(invalid_len) = err.error_len() {
                        self.committed_text.push('\u{FFFD}');
                        cursor += invalid_len;
                    } else {
                        break;
                    }
                }
            }
        }
        if cursor > 0 {
            self.pending_bytes.drain(..cursor);
        }
    }

    #[inline]
    fn flush_pending_lossy(&mut self) {
        if !self.pending_bytes.is_empty() {
            self.committed_text
                .push_str(&String::from_utf8_lossy(&self.pending_bytes));
            self.pending_bytes.clear();
        }
    }

    /// Push a single emitted token ID in `O(token_len) = O(1)` time and return the current
    /// monotonically growing valid UTF-8 prefix.
    pub fn push_token(
        &mut self,
        tokenizer: &TokenizerCodec,
        token_id: u32,
    ) -> Result<&str, String> {
        let tok = tokenizer
            .id_to_token(token_id)
            .ok_or_else(|| format!("unknown token id {token_id}"))?;
        if tokenizer.is_special_id(token_id) {
            self.flush_pending_lossy();
            if !self.skip_special {
                self.committed_text.push_str(tok);
            }
            return Ok(&self.committed_text);
        }
        for ch in tok.chars() {
            let code = ch as usize;
            if code < self.unicode_to_byte.len() {
                if let Some(b) = self.unicode_to_byte[code] {
                    self.pending_bytes.push(b);
                    continue;
                }
            }
            self.flush_pending_lossy();
            self.committed_text.push(ch);
        }
        self.drain_valid_utf8_prefix();
        Ok(&self.committed_text)
    }

    /// Push `last_tok`, check `stop_seqs`, and emit any newly verified UTF-8 delta to `cb`.
    /// Returns `(hit_stop_sequence, cancelled_by_callback)`.
    pub fn step_check_and_emit(
        &mut self,
        tokenizer: &TokenizerCodec,
        gen_count: usize,
        last_tok: u32,
        total_prefill_tokens: usize,
        stop_seqs: &[String],
        emitted: &mut usize,
        cb: &mut Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool>,
        trunc_out: &mut Option<String>,
    ) -> (bool, bool) {
        let Ok(cur_text) = self.push_token(tokenizer, last_tok) else {
            return (false, false);
        };
        match check_stop_sequences(cur_text, stop_seqs) {
            StopMatchOutcome::Continue { safe_emit_len } => {
                if safe_emit_len > *emitted {
                    if let Some(f) = cb.as_mut() {
                        let delta = safe_utf8_slice(cur_text, *emitted, safe_emit_len);
                        if !delta.is_empty()
                            && !f(last_tok, delta, total_prefill_tokens, gen_count)
                        {
                            *emitted = safe_emit_len;
                            return (false, true);
                        }
                    }
                    *emitted = safe_emit_len;
                }
                (false, false)
            }
            StopMatchOutcome::Matched { prefix_len, .. } => {
                if prefix_len > *emitted {
                    if let Some(f) = cb.as_mut() {
                        let delta = safe_utf8_slice(cur_text, *emitted, prefix_len);
                        if !delta.is_empty() {
                            let _ = f(last_tok, delta, total_prefill_tokens, gen_count);
                        }
                    }
                    *emitted = prefix_len;
                }
                *trunc_out = Some(safe_utf8_slice(cur_text, 0, prefix_len).to_owned());
                (true, false)
            }
        }
    }

    #[must_use]
    pub fn text(&self) -> &str {
        &self.committed_text
    }

    #[must_use]
    pub fn pending_len(&self) -> usize {
        self.pending_bytes.len()
    }

    /// Flush any incomplete trailing UTF-8 bytes at EOF and return the final decoded text.
    #[must_use]
    pub fn finish(mut self) -> String {
        self.flush_pending_lossy();
        self.committed_text
    }
}

/// Plan ChatML prefill text token segments interleaved around `num_images` visual grids.
#[must_use]
pub fn plan_multimodal_chatml_segments(
    tokenizer: &TokenizerCodec,
    system: Option<&str>,
    user_prompt: &str,
    num_images: usize,
    enable_thinking: bool,
    vis_start_id: u32,
    vis_end_id: u32,
    _image_pad_id: u32,
    vocab_size: usize,
) -> Vec<Vec<u32>> {
    if num_images == 0 {
        let formatted = format_chatml_prompt_with_thinking(system, user_prompt, enable_thinking);
        return vec![tokenizer.encode(&formatted)];
    }

    const IMAGE_PAD_LIT: &str = "<|image_pad|>";
    const VIS_START_LIT: &str = "<|vision_start|>";
    const VIS_END_LIT: &str = "<|vision_end|>";

    let user_header = match system {
        Some(sys) => format!(
            "{CHATML_IM_START}system\n{sys}{CHATML_IM_END}\n{CHATML_IM_START}user\n"
        ),
        None => format!("{CHATML_IM_START}user\n"),
    };
    let assistant_tail = if enable_thinking {
        format!("{CHATML_IM_END}\n{CHATML_IM_START}assistant\n{THINK_OPEN}\n")
    } else {
        format!("{CHATML_IM_END}\n{CHATML_IM_START}assistant\n{THINK_OPEN}\n\n{THINK_CLOSE}\n\n")
    };

    let parts: Vec<&str> = user_prompt.split(IMAGE_PAD_LIT).collect();
    let splits = parts.len().saturating_sub(1);
    let k = splits.min(num_images);
    let extra_prepend = num_images - k;

    let mut user_chunks: Vec<String> = Vec::with_capacity(k + 1);
    for part in &parts[..k] {
        user_chunks.push((*part).to_owned());
    }
    user_chunks.push(parts[k..].concat());

    let push_vis_start = |buf: &mut Vec<u32>| {
        if (vis_start_id as usize) < vocab_size {
            buf.push(vis_start_id);
        }
    };
    let push_vis_end = |buf: &mut Vec<u32>| {
        if (vis_end_id as usize) < vocab_size {
            buf.push(vis_end_id);
        }
    };

    let mut segs: Vec<Vec<u32>> = Vec::with_capacity(num_images + 1);
    if extra_prepend == 0 {
        let mut first = tokenizer.encode(&format!("{user_header}{}", user_chunks[0]));
        if !user_chunks[0].ends_with(VIS_START_LIT) {
            push_vis_start(&mut first);
        }
        segs.push(first);

        for chunk in user_chunks.iter().take(k).skip(1) {
            let mut mid = Vec::new();
            if !chunk.starts_with(VIS_END_LIT) {
                push_vis_end(&mut mid);
            }
            mid.extend(tokenizer.encode(chunk));
            if !chunk.ends_with(VIS_START_LIT) {
                push_vis_start(&mut mid);
            }
            segs.push(mid);
        }

        let mut last = Vec::new();
        if !user_chunks[k].starts_with(VIS_END_LIT) {
            push_vis_end(&mut last);
        }
        last.extend(tokenizer.encode(&format!("{}{assistant_tail}", user_chunks[k])));
        segs.push(last);
    } else {
        let mut first = tokenizer.encode(&user_header);
        push_vis_start(&mut first);
        segs.push(first);

        for _ in 1..extra_prepend {
            let mut mid = Vec::new();
            push_vis_end(&mut mid);
            push_vis_start(&mut mid);
            segs.push(mid);
        }

        if k == 0 {
            let mut last = Vec::new();
            push_vis_end(&mut last);
            last.extend(tokenizer.encode(&format!("{}{assistant_tail}", user_chunks[0])));
            segs.push(last);
        } else {
            let mut bridge = Vec::new();
            push_vis_end(&mut bridge);
            bridge.extend(tokenizer.encode(&user_chunks[0]));
            if !user_chunks[0].ends_with(VIS_START_LIT) {
                push_vis_start(&mut bridge);
            }
            segs.push(bridge);

            for chunk in user_chunks.iter().take(k).skip(1) {
                let mut mid = Vec::new();
                if !chunk.starts_with(VIS_END_LIT) {
                    push_vis_end(&mut mid);
                }
                mid.extend(tokenizer.encode(chunk));
                if !chunk.ends_with(VIS_START_LIT) {
                    push_vis_start(&mut mid);
                }
                segs.push(mid);
            }

            let mut last = Vec::new();
            if !user_chunks[k].starts_with(VIS_END_LIT) {
                push_vis_end(&mut last);
            }
            last.extend(tokenizer.encode(&format!("{}{assistant_tail}", user_chunks[k])));
            segs.push(last);
        }
    }
    segs
}

/// Resident warm-cache-preserving background reclamation policy (`180 s` pressure-gated):
/// - Preserves 100% of warm `GpuVqExpertCache` chunks and warm `DHPLE001` PLE RAM slots across
///   `180 s+` idle pauses whenever GPU VRAM honors Clause 8 (`>= max(12%, 768 MiB)` headroom),
///   host RAM is above floor, and no external VRAM lease requires yielding.
/// - Evicts GPU VQ/MTP chunks ONLY on real GPU VRAM deficit (`vram_free_mib < floor_mib`),
///   critical Linux PSI (`psi >= 25%`), active external VRAM lease yield, or explicit operator
///   `ReclaimMemoryNow` / `UnloadModel` commands.
#[must_use]
pub fn evaluate_resident_idle_reclaim(
    policy: &BackgroundReclaimPolicy,
    sig: &ReclaimSignals,
    active_vq_chunks: usize,
    active_vram_leases: usize,
) -> ReclaimDecision {
    let raw = policy.evaluate(sig, active_vq_chunks);
    if raw.reason == "non_finite_telemetry_fail_closed" || raw.reason == "psi_critical_clamp" {
        return raw;
    }

    let vram_floor_mib = compute_free_vram_floor_mib_pct(sig.vram_total_mib, sig.headroom_pct);
    let vram_deficit =
        sig.vram_total_mib > 0.0 && sig.vram_free_mib < vram_floor_mib && active_vq_chunks > 0;
    let lease_requires_vram = active_vram_leases > 0 && vram_deficit;

    let mem_floor =
        (policy.min_mem_available_ratio * sig.mem_total_mib).max(policy.min_mem_available_floor_mib);
    let host_psi_pressure = sig.psi_mem_some_avg10 >= policy.psi_mem_some_warn_pct;
    let host_low_ram = sig.mem_available_mib < mem_floor;
    let ram_pressure = host_psi_pressure || host_low_ram;
    let is_idle = sig.idle_secs >= policy.idle_reclaim_after_secs;

    if ram_pressure && (vram_deficit || lease_requires_vram) {
        return ReclaimDecision {
            release_vram_chunks: true,
            madvise_slab_dontneed: true,
            ple_target_mib: if host_psi_pressure {
                Some((0.125 * sig.mem_available_mib.max(0.0)).min(policy.idle_ple_target_mib))
            } else {
                None
            },
            reason: "host_ram_and_vram_pressure",
        };
    }

    if vram_deficit || lease_requires_vram {
        return ReclaimDecision {
            release_vram_chunks: true,
            madvise_slab_dontneed: false,
            ple_target_mib: None,
            reason: "vram_headroom_floor_breach",
        };
    }

    if host_psi_pressure {
        return ReclaimDecision {
            release_vram_chunks: false,
            madvise_slab_dontneed: true,
            ple_target_mib: Some(
                (0.125 * sig.mem_available_mib.max(0.0)).min(policy.idle_ple_target_mib),
            ),
            reason: "host_ram_psi_or_low_memavailable",
        };
    }

    if host_low_ram {
        return ReclaimDecision {
            release_vram_chunks: false,
            madvise_slab_dontneed: true,
            ple_target_mib: None,
            reason: if is_idle {
                "idle_slab_reclaim"
            } else {
                "host_ram_psi_or_low_memavailable"
            },
        };
    }

    ReclaimDecision {
        release_vram_chunks: false,
        madvise_slab_dontneed: false,
        ple_target_mib: None,
        reason: "healthy_steady_state",
    }
}
