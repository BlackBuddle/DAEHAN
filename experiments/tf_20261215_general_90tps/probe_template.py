#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Calibrated digital-twin falsification harness for 'general_90tps' (/theory-forge apply, retry=1/1).

Models HPE-BrainOS (DAEHAN v3.1) heterogeneous GPU+CPU MoE decode on daehan-4070s
(RTX 4070 SUPER 12 GiB, 504 GB/s GDDR6X [~410 GB/s eff] + 8-core AVX-512 ~35.2 GB/s DDR4 [45.4 GB/s peak])
and universal 0..48 GiB hosts for Qwen/Qwen3.6-35B-A3B (40L [30 Gated DeltaNet + 10 Full-Attn],
256E Top-8 + 1 shared, d_model=2048, d_ff=512, ColdExpertVqFfnHeader 2,371,840 B [2.262 MiB]/expert,
DHHOT002 spine+LmHead 508 MiB + static HotExpert tier, 30L DeltaNet 63 MiB).

Enforces Fair Equal-Budget Baseline Law (B0 gets identical proportional headroom, 64 MiB global sub-arena
chunk pool, static HotExpert tier, and round-robin layer promotion budget) and Zero Oracle Leak
(causal Suffix Automaton drafts strictly from prefix [1..t]; Online Ridge updates strictly from realized
causal outcomes with fail-closed NaN/Inf guards and 2-streak zero-acceptance fast backoff).

Outputs written next to this script:
  - results.json         (validated by probe_gate.py --input results.json --min-seeds 16)
  - golden.jsonl         (per-seed benchmark equivalence records)
  - golden_vectors.jsonl (34 deterministic subsystem test vectors for Phase 2 Rust porting)
Exposes get_invariants() for check_invariants.py --module <this_file>.
"""
from __future__ import annotations

from collections import OrderedDict
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any

WORKSPACE_DIR = Path(__file__).resolve().parent
_ENV_SCRIPTS = os.environ.get("THEORY_FORGE_SCRIPTS")
SCRIPTS_DIR = (
    Path(_ENV_SCRIPTS)
    if _ENV_SCRIPTS
    else Path.home()
    / ".gemini"
    / "config"
    / "plugins"
    / "migrated-settings"
    / "skills"
    / "theory-forge"
    / "scripts"
)
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import check_invariants  # noqa: E402
import probe_gate  # noqa: E402

# --- Hardware & Model Constants (Exact ColdExpertVqFfnHeader::canonical_layout(2048, 512) from hot_format.rs) ---
NUM_LAYERS = 40
DELTANET_LAYERS = 30
FULL_ATTN_LAYERS = 10
EXPERTS_PER_LAYER = 256
TOTAL_ROUTED_EXPERTS = NUM_LAYERS * EXPERTS_PER_LAYER  # 10,240 experts
TOP_K = 8
HIDDEN_DIM = 2048
INTERMEDIATE_DIM = 512

HOT_PAYLOAD_ALIGN = 64
COLD_EXPERT_VQ_FFN_HEADER_SIZE = 64
VQ165_CODEBOOK_BYTES = 64
VQ165_BLOCK_WEIGHTS = 256
VQ165_BLOCK_BYTES = 192


def compute_canonical_vqff_expert_bytes(
    hidden_dim: int = HIDDEN_DIM,
    intermediate_dim: int = INTERMEDIATE_DIM,
) -> int:
    """Exact mirror of ColdExpertVqFfnHeader::canonical_layout in crates/daehan-contract/src/hot_format.rs."""

    def _align_up(val: int, align: int = HOT_PAYLOAD_ALIGN) -> int:
        rem = val % align
        return val if rem == 0 else val + (align - rem)

    gate_row_b = ((hidden_dim + VQ165_BLOCK_WEIGHTS - 1) // VQ165_BLOCK_WEIGHTS) * VQ165_BLOCK_BYTES
    gate_packed_len = intermediate_dim * gate_row_b
    down_row_b = ((intermediate_dim + VQ165_BLOCK_WEIGHTS - 1) // VQ165_BLOCK_WEIGHTS) * VQ165_BLOCK_BYTES
    down_packed_len = hidden_dim * down_row_b
    gate_scales_len = intermediate_dim * 4
    down_scales_len = hidden_dim * 4

    cursor = COLD_EXPERT_VQ_FFN_HEADER_SIZE
    cursor = _align_up(cursor + gate_packed_len)  # gate_packed
    cursor = _align_up(cursor + gate_packed_len)  # up_packed
    cursor = _align_up(cursor + down_packed_len)  # down_packed
    cursor += 3 * VQ165_CODEBOOK_BYTES            # gate/up/down 64 B codebooks
    cursor = _align_up(cursor + gate_scales_len)  # gate_scales
    cursor = _align_up(cursor + gate_scales_len)  # up_scales
    cursor = _align_up(cursor + down_scales_len)  # down_scales
    return cursor


VQ_EXPERT_BYTES = compute_canonical_vqff_expert_bytes(HIDDEN_DIM, INTERMEDIATE_DIM)  # 2,371,840 B (2.262 MiB)
assert VQ_EXPERT_BYTES == 2_371_840, f"Expected 2,371,840 B VQFF layout, got {VQ_EXPERT_BYTES}"
FULL_COLD_TABLE_BYTES = TOTAL_ROUTED_EXPERTS * VQ_EXPERT_BYTES  # 24,287,641,600 B (22.62 GiB)

CHUNK_MIB = 64
CHUNK_BYTES = CHUNK_MIB * 1024 * 1024  # 67,108,864 B
SLOTS_PER_CHUNK_GLOBAL = CHUNK_BYTES // VQ_EXPERT_BYTES  # 28 global (layer, expert) slots/chunk (98.96% util)
assert SLOTS_PER_CHUNK_GLOBAL == 28
MAX_SLAB_CHUNKS = math.ceil(FULL_COLD_TABLE_BYTES / CHUNK_BYTES)  # 362 chunks (23,168 MiB covers 100% of 10,240 experts)
assert MAX_SLAB_CHUNKS == 362

# Interactive dGPU step WCET ceiling (ms) & 0 GB CPU-only batch step ceiling
STEP_WCET_MS = 28.0
CPU_ONLY_STEP_WCET_MS = 84.0

# Q24.40 Signed i64 Fixed-Point Constants with Per-Term +-2^19 (+-1<<59 LSB) Associative Clamp
# Summing up to Q24_40_MAX_TERMS = 15 terms (1 shared + 8 routed + residual + DHSLEEP1 micro-expert)
# guarantees |sum| <= 15 * 2^59 < 2^63 - 1 = i64::MAX -> 0 i64 overflow & 0 LSB drift under ALL permutations!
Q24_40_FRAC_BITS = 40
Q24_40_SCALE = 1 << Q24_40_FRAC_BITS
Q24_40_MAX_I64 = (1 << 63) - 1
Q24_40_MIN_I64 = -(1 << 63)
Q24_40_TERM_MAX_FLOAT = float(1 << 19)  # 524,288.0 (exact binary32/binary64 power of 2; >100x normal SwiGLU term)
Q24_40_TERM_MAX_I64 = 1 << 59           # 576,460,752,303,423,488
Q24_40_MAX_TERMS = 15
assert Q24_40_MAX_TERMS * Q24_40_TERM_MAX_I64 < Q24_40_MAX_I64

N_SEEDS = 16
TOKENS_PER_PHASE = 120  # 3 phases * 120 = 360 target tokens per seed (5,760 tokens across 16 seeds)


def _is_finite_real(x: Any) -> bool:
    """Return True iff x is a finite int/float (rejecting bool, None, str, NaN, +Inf, -Inf)."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return False
    return math.isfinite(float(x))


# ============================================================================
# 1. Pure Core Operators (Clause 8 Elastic VRAM, Clause 9 W-TinyLFU + Q24.40,
#    Clause 10 Causal Suffix Automaton + Dual-Slot DeltaNet + Online Ridge)
# ============================================================================

def static_hot_experts_per_layer(vram_total_mib: float) -> int:
    """Pre-resident .daehan-hot (DHHOT002) HotExpert count per layer across 0..48 GiB hosts."""
    if not _is_finite_real(vram_total_mib) or float(vram_total_mib) <= 0.0:
        return 0
    if float(vram_total_mib) < 12000.0:
        return 8  # 320 static hot slots on 8 GiB dGPU
    return 16  # 640 static hot slots on >=12 GiB dGPU (18.2% ce2e945 base hit rate before GpuVqExpertCache)


def compute_free_vram_floor_mib(vram_total_mib: float) -> float:
    """Clause 8 proportional free-VRAM floor: F_floor = max(0.12 * V_total, 768 MiB) for dGPU, 0 for CPU-only."""
    if not _is_finite_real(vram_total_mib):
        return 0.0
    vt = float(vram_total_mib)
    if vt <= 0.0:
        return 0.0
    return max(0.12 * vt, 768.0)


def chunks_to_global_vq_slots(active_chunks: int, static_hot_per_layer: int = 16) -> int:
    """Map active 64 MiB sub-arena chunks (28 slots/chunk) to global dynamic VQ slot capacity."""
    if not _is_finite_real(active_chunks) or int(active_chunks) <= 0:
        return 0
    s_hot = max(0, min(EXPERTS_PER_LAYER, int(static_hot_per_layer)))
    max_cold = NUM_LAYERS * (EXPERTS_PER_LAYER - s_hot)
    return min(max_cold, int(active_chunks) * SLOTS_PER_CHUNK_GLOBAL)


def plan_elastic_chunks(
    vram_total_mib: float,
    vram_free_mib: float,
    current_chunks: int,
    max_expand_per_turn: int = 4,
) -> tuple[int, int]:
    """Pure daehan-core 64 MiB sub-arena chunk policy across 0..362 chunks.

    Returns (next_chunks, delta_chunks):
      - Fail-closed release to 0 on non-finite telemetry.
      - Immediate 1-turn shrink via cuMemFree whenever vram_free_mib < F_floor.
      - Bounded expansion when slack >= F_floor + 128 MiB.
    """
    cur_safe = int(max(0, min(MAX_SLAB_CHUNKS, int(current_chunks)))) if _is_finite_real(current_chunks) else 0
    if not (_is_finite_real(vram_total_mib) and _is_finite_real(vram_free_mib)):
        return (0, -cur_safe)
    vt = float(vram_total_mib)
    if vt <= 0.0:
        return (0, -cur_safe)

    floor_mib = compute_free_vram_floor_mib(vt)
    vf = float(vram_free_mib)
    if vf < floor_mib:
        deficit_mib = floor_mib - vf
        release = min(cur_safe, int(math.ceil(deficit_mib / float(CHUNK_MIB))))
        nxt = cur_safe - release
        return (nxt, nxt - cur_safe)

    slack_mib = vf - floor_mib
    if slack_mib >= 2.0 * CHUNK_MIB and cur_safe < MAX_SLAB_CHUNKS:
        grow_avail = int((slack_mib - CHUNK_MIB) // CHUNK_MIB)
        grow = max(0, min(max_expand_per_turn, grow_avail, MAX_SLAB_CHUNKS - cur_safe))
        nxt = cur_safe + grow
        return (nxt, grow)
    return (cur_safe, 0)


def wtinylfu_should_admit(cand_freq: int, victim_freq: int) -> bool:
    """Single canonical W-TinyLFU admission predicate (Einziger et al., ACM TOS 2017).

    Used identically across GlobalChunkedExpertCache, golden_vectors.jsonl, get_invariants(), and candidates.md.
    With 1-bit Doorkeeper warmup, 1-hit scan noise has cand_freq == 1 and is rejected against any warm slot
    (victim_freq >= 1: 1 > 1 is False), while repeat working-set candidates (cand_freq >= 2) evict aged-out
    stale-topic victims (victim_freq <= 1: 2 > 1 is True) and dead victims (victim_freq == 0: 1 > 0 is True).
    """
    return int(cand_freq) > int(victim_freq)


def f32_to_q24_40(val: float) -> tuple[int, bool]:
    """Convert single weighted expert term to signed i64 Q24.40 clamped at entry to +-2^19 (+-1<<59 LSB).

    Returns (q_term_i64, was_clamped):
      - Non-finite inputs (NaN / +-Inf) fail closed to (0, True).
      - Magnitude > 524,288.0 (2^19) clamps to +-524,288.0 (+-1<<59) and sets was_clamped=True.
    """
    if not _is_finite_real(val):
        return (0, True)
    vf = float(val)
    was_clamped = False
    if vf > Q24_40_TERM_MAX_FLOAT:
        vf = Q24_40_TERM_MAX_FLOAT
        was_clamped = True
    elif vf < -Q24_40_TERM_MAX_FLOAT:
        vf = -Q24_40_TERM_MAX_FLOAT
        was_clamped = True
    q = int(round(vf * Q24_40_SCALE))
    if q > Q24_40_TERM_MAX_I64:
        q = Q24_40_TERM_MAX_I64
        was_clamped = True
    elif q < -Q24_40_TERM_MAX_I64:
        q = -Q24_40_TERM_MAX_I64
        was_clamped = True
    return (q, was_clamped)


# Backwards-compatible alias
q24_40_from_float = f32_to_q24_40


def q24_40_cross_tier_reduce(
    gpu_contribs: list[float],
    cpu_contribs: list[float],
) -> tuple[float, int, int]:
    """Strictly associative cache-agnostic Q24.40 cross-tier reduction -> (f32_out, exact_i64, clamp_count).

    Because every term is clamped at conversion entry to |q_term| <= 2^59 and total terms <= 15
    (15 * 2^59 < 2^63 - 1 = i64::MAX), exact signed i64 addition (add.s64) NEVER overflows intermediate
    accumulators and achieves 0 LSB permutation drift even under extreme mixed-sign outliers.
    """
    total_terms = len(gpu_contribs) + len(cpu_contribs)
    if total_terms > Q24_40_MAX_TERMS:
        raise ValueError(f"Q24.40 reduction supports up to {Q24_40_MAX_TERMS} terms, got {total_terms}")
    gpu_acc = 0
    cpu_acc = 0
    clamp_count = 0
    for u in gpu_contribs:
        q, clamped = f32_to_q24_40(u)
        gpu_acc += q
        clamp_count += int(clamped)
    for u in cpu_contribs:
        q, clamped = f32_to_q24_40(u)
        cpu_acc += q
        clamp_count += int(clamped)
    merged_i64 = gpu_acc + cpu_acc
    assert Q24_40_MIN_I64 <= merged_i64 <= Q24_40_MAX_I64
    f32_val = probe_gate.quantize_float32(merged_i64 * math.ldexp(1.0, -Q24_40_FRAC_BITS))
    return (f32_val, merged_i64, clamp_count)


class CausalSuffixAutomatonDrafter:
    """Weight-free causal Suffix Automaton (SAM) drafter over prompt + committed tokens [1..t].

    Strictly causal: insert_token() is called ONLY on prompt tokens and verified/committed tokens.
    """

    def __init__(self, max_ring: int = 4096) -> None:
        self.max_ring = max_ring
        self.tokens: list[int] = []
        self.next_trans: list[dict[int, int]] = [{}]
        self.link: list[int] = [-1]
        self.length: list[int] = [0]
        self.last_endpos: list[int] = [-1]
        self.last_state: int = 0
        self.bigram_pos: dict[tuple[int, int], list[int]] = {}

    def _reset_from_tail(self, keep: list[int]) -> None:
        self.tokens = []
        self.next_trans = [{}]
        self.link = [-1]
        self.length = [0]
        self.last_endpos = [-1]
        self.last_state = 0
        self.bigram_pos = {}
        for tok in keep:
            self.insert_token(tok)

    def insert_token(self, tok: int) -> None:
        if len(self.tokens) >= self.max_ring:
            self._reset_from_tail(self.tokens[-(self.max_ring // 2) :])
        pos = len(self.tokens)
        self.tokens.append(tok)

        cur = len(self.length)
        self.next_trans.append({})
        self.length.append(self.length[self.last_state] + 1)
        self.link.append(0)
        self.last_endpos.append(pos)

        p = self.last_state
        while p != -1 and tok not in self.next_trans[p]:
            if p > 0 and pos > 0:
                self.last_endpos[p] = pos - 1
            self.next_trans[p][tok] = cur
            p = self.link[p]

        if p == -1:
            self.link[cur] = 0
        else:
            q = self.next_trans[p][tok]
            if self.length[p] + 1 == self.length[q]:
                if pos > 0:
                    self.last_endpos[p] = pos - 1
                self.link[cur] = q
            else:
                clone = len(self.length)
                self.next_trans.append(dict(self.next_trans[q]))
                self.length.append(self.length[p] + 1)
                self.link.append(self.link[q])
                self.last_endpos.append(self.last_endpos[q])
                while p != -1 and self.next_trans[p].get(tok) == q:
                    self.next_trans[p][tok] = clone
                    p = self.link[p]
                self.link[q] = clone
                self.link[cur] = clone

        self.last_state = cur
        if pos >= 2:
            bg = (self.tokens[pos - 2], self.tokens[pos - 1])
            bucket = self.bigram_pos.get(bg)
            if bucket is None:
                self.bigram_pos[bg] = [pos - 1]
            else:
                bucket.append(pos - 1)
                if len(bucket) > 6:
                    del bucket[0]

    def query_draft(self, max_draft: int = 3, max_match_window: int = 8) -> tuple[int, list[int]]:
        """Match longest causal suffix of tokens[0..n] appearing earlier in tokens[0..n-1] via SAM + bigram anchor."""
        n = len(self.tokens)
        if n < 3 or max_draft <= 0:
            return (0, [])

        tail_bg = (self.tokens[n - 2], self.tokens[n - 1])
        candidates = self.bigram_pos.get(tail_bg)
        if not candidates:
            return (0, [])

        w = min(max_match_window, n - 1)
        best_len = 0
        best_end = -1
        for end_inclusive in reversed(candidates):
            max_k = min(w, end_inclusive + 1)
            k = 2
            while k < max_k and self.tokens[end_inclusive - k] == self.tokens[n - 1 - k]:
                k += 1
            st = 0
            ok = True
            for t in self.tokens[n - k : n]:
                nxt = self.next_trans[st].get(t)
                if nxt is None:
                    ok = False
                    break
                st = nxt
            if ok and k > best_len:
                best_len = k
                best_end = end_inclusive + 1
                if best_len == w:
                    break

        if best_len < 2 or best_end < 0 or best_end >= n:
            return (0, [])

        drafts = self.tokens[best_end : min(n, best_end + max_draft)]
        return (best_len, list(drafts))


class CausalOnlineRidgeGate:
    """L2-regularized Recursive Least Squares (Online Ridge) acceptance & step-efficiency gate.

    Enforces:
      1. Fail-closed M=1 before any max/min comparison whenever any input or internal state is NaN/Inf.
      2. 2-consecutive-zero-acceptance fast backoff (consec_zero_accept >= 2 -> force M=1 until shadow match).
      3. Physical 2,371,840 B/expert step cost proxy & interactive STEP_WCET_MS guard.
    """

    def __init__(
        self,
        lambda_reg: float = 1.0,
        forgetting: float = 0.985,
        gamma_margin: float = 1.04,
        quantize_f32: bool = False,
    ) -> None:
        self.d = 5
        self.forgetting = forgetting
        self.gamma_margin = gamma_margin
        self.quantize_f32 = quantize_f32
        self._q = probe_gate.quantize_float32 if quantize_f32 else float
        self.w: list[float] = [self._q(v) for v in [0.04, 0.52, 0.32, 0.28, 0.04]]
        inv_lam = 1.0 / max(1e-6, lambda_reg)
        self.p_mat: list[list[float]] = [
            [self._q(inv_lam if i == j else 0.0) for j in range(self.d)]
            for i in range(self.d)
        ]
        self.alpha_ema: float = self._q(0.35)
        self.consec_zero_accept: int = 0

    def _state_is_finite(self) -> bool:
        if not _is_finite_real(self.alpha_ema) or not _is_finite_real(self.gamma_margin):
            return False
        if any(not _is_finite_real(w_i) for w_i in self.w):
            return False
        return all(_is_finite_real(v) for row in self.p_mat for v in row)

    def features(self, suffix_len: int, top1_margin: float, h_gpu: float) -> list[float]:
        # Strict finiteness check BEFORE any max(0.0, x) or min(...) since max(0.0, NaN) == 0.0 in Python!
        if (
            not _is_finite_real(suffix_len)
            or not _is_finite_real(top1_margin)
            or not _is_finite_real(h_gpu)
            or not self._state_is_finite()
        ):
            return []
        s_val = int(round(float(suffix_len)))
        l_norm = (0.0 if s_val <= 0 else (8.0 if s_val >= 8 else float(s_val))) / 8.0
        tm = float(top1_margin)
        m_clamped = 0.0 if tm < 0.0 else (1.0 if tm > 1.0 else tm)
        hg = float(h_gpu)
        h_clamped = 0.0 if hg < 0.0 else (1.0 if hg > 1.0 else hg)
        return [
            self._q(1.0),
            self._q(l_norm),
            self._q(self.alpha_ema),
            self._q(m_clamped),
            self._q(h_clamped),
        ]

    def predict_alpha(self, z: list[float]) -> float:
        if len(z) != self.d or any(not _is_finite_real(v) for v in z) or not self._state_is_finite():
            return 0.0
        raw = sum(self._q(w_i * z_i) for w_i, z_i in zip(self.w, z))
        if not _is_finite_real(raw):
            return 0.0
        rf = float(raw)
        return 0.0 if rf < 0.0 else (0.96 if rf > 0.96 else rf)

    @staticmethod
    def predicted_step_cost_ms(m_width: int, h_gpu: float, *, cpu_only: bool = False) -> float:
        """Analytical step latency proxy (ms) for M in {1, 2, 4} calibrated to 2,371,840 B VQFF experts,
        35.2 GB/s sustained DDR4 (0.0740 ms/cold miss), and 410-504 GB/s GDDR6X (0.0058 ms/hit).
        """
        if not _is_finite_real(m_width) or not _is_finite_real(h_gpu) or int(m_width) < 1:
            return math.inf
        mw = int(m_width)
        union_mult = 1.0 if mw == 1 else (1.42 if mw == 2 else 1.85)

        if cpu_only:
            spine_cpu = 21.60 + 1.15 * (mw - 1)
            u_cold = min(float(EXPERTS_PER_LAYER), TOP_K * union_mult)
            extra_evals = max(0.0, TOP_K * mw - u_cold)
            return spine_cpu + NUM_LAYERS * (0.018 + 0.0740 * u_cold + 0.0035 * extra_evals)

        hg = float(h_gpu)
        h = 0.0 if hg < 0.0 else (1.0 if hg > 1.0 else hg)
        n_hit_1 = TOP_K * h
        n_miss_1 = TOP_K * (1.0 - h)
        u_hit = min(float(EXPERTS_PER_LAYER), n_hit_1 * union_mult)
        u_miss = min(float(EXPERTS_PER_LAYER), n_miss_1 * union_mult)
        gpu_evals = n_hit_1 * mw
        cold_extra = max(0.0, n_miss_1 * mw - u_miss)

        spine = 5.55 + 0.52 * (mw - 1)
        t_gpu_l = (0.0080 + 0.0058 * u_hit + 0.0014 * gpu_evals) if u_hit > 1e-6 else 0.0
        miss_prob_layer = 1.0 - (h ** min(TOP_K * union_mult, 20.0))
        t_cpu_l = (0.0080 * miss_prob_layer) + 0.0740 * u_miss + 0.0035 * cold_extra
        t_dma_l = 0.055 * miss_prob_layer
        return spine + NUM_LAYERS * (max(t_gpu_l, t_cpu_l) + t_dma_l) + 0.16

    def select_m(
        self,
        suffix_len: int,
        avail_drafts: int,
        top1_margin: float,
        h_gpu: float,
        vram_pressure: Any = False,
        step_wcet_ms: float = STEP_WCET_MS,
        *,
        cpu_only: bool = False,
    ) -> tuple[int, float, list[float]]:
        # Fail-closed guard at the VERY TOP before any comparison or clamping
        if not isinstance(vram_pressure, bool):
            if not _is_finite_real(vram_pressure):
                return (1, 0.0, [])
            vp_flag = float(vram_pressure) != 0.0
        else:
            vp_flag = vram_pressure

        if (
            not _is_finite_real(suffix_len)
            or not _is_finite_real(avail_drafts)
            or not _is_finite_real(top1_margin)
            or not _is_finite_real(h_gpu)
            or not _is_finite_real(step_wcet_ms)
            or float(step_wcet_ms) <= 0.0
            or not self._state_is_finite()
        ):
            return (1, 0.0, [])

        z = self.features(suffix_len, top1_margin, h_gpu)
        if not z:
            return (1, 0.0, [])
        alpha_hat = self.predict_alpha(z)
        if not _is_finite_real(alpha_hat):
            return (1, 0.0, [])

        # Fail-closed M=1 on VRAM pressure, short suffix, zero drafts, or 2-streak zero-acceptance fast backoff
        if vp_flag or int(suffix_len) < 2 or int(avail_drafts) <= 0 or self.consec_zero_accept >= 2:
            return (1, alpha_hat, z)

        j1 = self.predicted_step_cost_ms(1, h_gpu, cpu_only=cpu_only)
        if not _is_finite_real(j1) or j1 <= 0.0:
            return (1, alpha_hat, z)

        best_m = 1
        best_j = j1 / self.gamma_margin
        wcet_cap = float(step_wcet_ms)

        for m_cand in (2, 4):
            if int(avail_drafts) < (m_cand - 1):
                continue
            dt_hat = self.predicted_step_cost_ms(m_cand, h_gpu, cpu_only=cpu_only)
            if not _is_finite_real(dt_hat):
                continue
            if dt_hat > wcet_cap and float(h_gpu) < 0.98:
                continue
            tau_hat = 1.0 + sum(alpha_hat ** j for j in range(1, m_cand))
            j_cand = dt_hat / max(1.0, tau_hat)
            if _is_finite_real(j_cand) and j_cand <= best_j:
                best_j = j_cand
                best_m = m_cand
        return (best_m, alpha_hat, z)

    def update(self, z: list[float], realized_alpha: float, *, is_shadow: bool = False) -> None:
        if len(z) != self.d or any(not _is_finite_real(v) for v in z) or not _is_finite_real(realized_alpha):
            return
        if not self._state_is_finite():
            return

        ra = float(realized_alpha)
        y = self._q(0.0 if ra < 0.0 else (1.0 if ra > 1.0 else ra))

        # 2-consecutive-zero-acceptance fast backoff & instant causal shadow recovery
        was_backed_off = self.consec_zero_accept >= 2
        if y <= 1e-6:
            self.consec_zero_accept += 1
            if self.consec_zero_accept >= 2:
                self.alpha_ema = self._q(min(float(self.alpha_ema) * 0.45, 0.12))
                if is_shadow:
                    # Already clamped in M=1 backoff; avoid driving RLS weights into negative windup
                    return
        else:
            self.consec_zero_accept = 0
            if was_backed_off:
                self.alpha_ema = self._q(max(float(self.alpha_ema), 0.38))

        pz = [
            self._q(sum(self._q(self.p_mat[i][j] * z[j]) for j in range(self.d)))
            for i in range(self.d)
        ]
        denom = self._q(self.forgetting + sum(self._q(z[i] * pz[i]) for i in range(self.d)))
        if not _is_finite_real(denom) or denom <= 1e-8:
            return
        gain = [self._q(pz[i] / denom) for i in range(self.d)]
        pred = sum(self._q(self.w[i] * z[i]) for i in range(self.d))
        err = self._q(y - pred)
        self.w = [self._q(self.w[i] + self._q(gain[i] * err)) for i in range(self.d)]

        inv_f = self._q(1.0 / self.forgetting)
        new_p: list[list[float]] = []
        for i in range(self.d):
            row: list[float] = []
            for j in range(self.d):
                val = self._q((self.p_mat[i][j] - self._q(gain[i] * pz[j])) * inv_f)
                if i == j:
                    val = self._q(min(10.0, max(1e-4, val)))
                else:
                    val = self._q(min(10.0, max(-10.0, val)))
                row.append(val)
            new_p.append(row)
        self.p_mat = new_p
        self.alpha_ema = self._q(0.85 * self.alpha_ema + 0.15 * y)


def deltanet_step_2x2(
    state: list[float],
    k_vec: tuple[float, float],
    v_vec: tuple[float, float],
    beta: float,
    gate: float,
) -> list[float]:
    """Exact rank-1 Gated DeltaNet update: S' = g * S * (I - beta * k k^T) + beta * v k^T on 2x2 block."""
    s00, s01, s10, s11 = state
    k0, k1 = k_vec
    v0, v1 = v_vec
    sk0 = s00 * k0 + s01 * k1
    sk1 = s10 * k0 + s11 * k1
    n00 = gate * (s00 - beta * sk0 * k0) + beta * v0 * k0
    n01 = gate * (s01 - beta * sk0 * k1) + beta * v0 * k1
    n10 = gate * (s10 - beta * sk1 * k0) + beta * v1 * k0
    n11 = gate * (s11 - beta * sk1 * k1) + beta * v1 * k1
    return [n00, n01, n10, n11]


def dual_slot_deltanet_verify_and_commit(
    init_state: list[float],
    steps: list[tuple[tuple[float, float], tuple[float, float], float, float]],
    accepted_tau: int,
) -> tuple[list[float], int, str]:
    """Dual-slot (Active/Staging) zero-copy Gated DeltaNet commit/rollback engine."""
    m_width = len(steps)
    assert 1 <= accepted_tau <= m_width
    slots = [list(init_state), [0.0, 0.0, 0.0, 0.0]]
    active_idx = 0
    staging_idx = 1

    k0, v0, b0, g0 = steps[0]
    slots[active_idx] = deltanet_step_2x2(slots[active_idx], k0, v0, b0, g0)

    if m_width == 1:
        return (slots[active_idx], active_idx, "m1_direct")

    cur = list(slots[active_idx])
    for kf, vf, bf, gf in steps[1:]:
        cur = deltanet_step_2x2(cur, kf, vf, bf, gf)
    slots[staging_idx] = cur

    if accepted_tau == 1:
        return (slots[active_idx], active_idx, "tau1_zero_copy_noop")
    if accepted_tau == m_width:
        active_idx ^= 1
        return (slots[active_idx], active_idx, "tauM_zero_copy_swap")

    state_acc = list(slots[active_idx])
    for kf, vf, bf, gf in steps[1:accepted_tau]:
        state_acc = deltanet_step_2x2(state_acc, kf, vf, bf, gf)
    slots[active_idx] = state_acc
    return (slots[active_idx], active_idx, "partial_factor_commit")


# ============================================================================
# 2. Global Sub-Arena Expert Cache + Static DHHOT002 Tier (LRU / LFU / W-TinyLFU)
# ============================================================================

class GlobalChunkedExpertCache:
    """Simulates static DHHOT002 HotExpert tier + global 64 MiB sub-arena chunked VQFF cache (28 slots/chunk).

    Shares cap_global = active_chunks * 28 slots globally across (layer_idx, expert_id) pairs (never collapsing
    to 0 when active_chunks == 1), pre-populates boot slots like crates/daehand/src/inference.rs#L578-L608,
    ages counters every W = max(512, 8 * cap_global) routing events via >>= 1 with a 1-bit Doorkeeper, and
    calls the single canonical wtinylfu_should_admit(cand_freq, victim_freq) predicate.
    """

    def __init__(
        self,
        policy: str,
        cap_global: int,
        static_hot_per_layer: int,
        *,
        per_layer_legacy_slots: int | None = None,
    ) -> None:
        assert policy in ("lru", "lfu_undecayed", "wtinylfu")
        self.policy = policy
        self.static_hot = max(0, min(EXPERTS_PER_LAYER, int(static_hot_per_layer)))
        self.max_cold = NUM_LAYERS * (EXPERTS_PER_LAYER - self.static_hot)
        self.per_layer_legacy_slots = per_layer_legacy_slots
        self.cap_global = max(0, min(self.max_cold, int(cap_global)))

        # Fast O(1) GPU residency bitmap (includes static hot experts 0..static_hot-1 + dynamic VQ slots)
        self.in_gpu: list[bytearray] = [bytearray(EXPERTS_PER_LAYER) for _ in range(NUM_LAYERS)]
        for l_idx in range(NUM_LAYERS):
            for eid in range(self.static_hot):
                self.in_gpu[l_idx][eid] = 1

        self.freq: list[list[int]] = [[0] * EXPERTS_PER_LAYER for _ in range(NUM_LAYERS)]
        self.doorkeeper: list[bytearray] = [bytearray(EXPERTS_PER_LAYER) for _ in range(NUM_LAYERS)]
        self.global_events: int = 0
        self.decay_shifts: int = 0

        # Policy-specific O(1) eviction structures
        self.lru_order: OrderedDict[tuple[int, int], None] = OrderedDict()
        self.freq_buckets: dict[int, dict[tuple[int, int], None]] = {}
        self.cached_eff_freq: dict[tuple[int, int], int] = {}
        self.min_bucket_freq: int = 0

        # Legacy per-layer structure (used ONLY by diagnostic Legacy_65209b9 anchor)
        self.legacy_layer_slots: list[list[int]] = [[] for _ in range(NUM_LAYERS)]

        self._prepopulate_boot_slots()

    def _eff_freq(self, layer_idx: int, eid: int) -> int:
        if self.policy == "wtinylfu":
            return self.freq[layer_idx][eid] + int(self.doorkeeper[layer_idx][eid])
        return self.freq[layer_idx][eid]

    def _bucket_insert(self, key: tuple[int, int], f_val: int) -> None:
        self.cached_eff_freq[key] = f_val
        b = self.freq_buckets.get(f_val)
        if b is None:
            self.freq_buckets[f_val] = {key: None}
        else:
            b[key] = None
        if len(self.cached_eff_freq) == 1 or f_val < self.min_bucket_freq:
            self.min_bucket_freq = f_val

    def _bucket_remove(self, key: tuple[int, int]) -> None:
        old_f = self.cached_eff_freq.pop(key)
        b = self.freq_buckets[old_f]
        del b[key]
        if not b:
            del self.freq_buckets[old_f]

    def _bucket_update_if_cached(self, key: tuple[int, int], new_f: int) -> None:
        old_f = self.cached_eff_freq.get(key)
        if old_f is None or old_f == new_f:
            return
        b = self.freq_buckets[old_f]
        del b[key]
        if not b:
            del self.freq_buckets[old_f]
        self.cached_eff_freq[key] = new_f
        nb = self.freq_buckets.get(new_f)
        if nb is None:
            self.freq_buckets[new_f] = {key: None}
        else:
            nb[key] = None
        if new_f < self.min_bucket_freq:
            self.min_bucket_freq = new_f

    def _find_min_victim(self) -> tuple[tuple[int, int], int]:
        while self.min_bucket_freq not in self.freq_buckets:
            self.min_bucket_freq += 1
        victim_key = next(iter(self.freq_buckets[self.min_bucket_freq]))
        return (victim_key, self.min_bucket_freq)

    def _rebuild_buckets_after_decay(self) -> None:
        keys = list(self.cached_eff_freq.keys())
        self.freq_buckets.clear()
        self.cached_eff_freq.clear()
        self.min_bucket_freq = 0
        for key in keys:
            f_val = self._eff_freq(key[0], key[1])
            self._bucket_insert(key, f_val)

    def _prepopulate_boot_slots(self) -> None:
        """Mirror daehand boot VQ cache population across layers 0..39 for non-hot experts."""
        if self.per_layer_legacy_slots is not None:
            per_l = max(0, min(EXPERTS_PER_LAYER - self.static_hot, self.per_layer_legacy_slots))
            for l_idx in range(NUM_LAYERS):
                for offset in range(per_l):
                    eid = self.static_hot + offset
                    self.legacy_layer_slots[l_idx].append(eid)
                    self.in_gpu[l_idx][eid] = 1
                    self.freq[l_idx][eid] = 1
            return

        if self.cap_global <= 0:
            return
        populated = 0
        for offset in range(EXPERTS_PER_LAYER - self.static_hot):
            eid = self.static_hot + offset
            for l_idx in range(NUM_LAYERS):
                if populated >= self.cap_global:
                    return
                key = (l_idx, eid)
                self.in_gpu[l_idx][eid] = 1
                if self.policy == "lru":
                    self.lru_order[key] = None
                elif self.policy == "wtinylfu":
                    self.doorkeeper[l_idx][eid] = 1
                    self._bucket_insert(key, 1)
                else:
                    self.freq[l_idx][eid] = 1
                    self._bucket_insert(key, 1)
                populated += 1

    def total_resident_experts(self) -> int:
        if self.per_layer_legacy_slots is not None:
            dyn = sum(len(s) for s in self.legacy_layer_slots)
        elif self.policy == "lru":
            dyn = len(self.lru_order)
        else:
            dyn = len(self.cached_eff_freq)
        return NUM_LAYERS * self.static_hot + dyn

    def resize_global_slots(self, new_cap_global: int) -> None:
        assert self.per_layer_legacy_slots is None
        target = max(0, min(self.max_cold, int(new_cap_global)))
        if target == self.cap_global:
            return
        if target < self.cap_global:
            if self.policy == "lru":
                while len(self.lru_order) > target:
                    (ev_l, ev_e), _ = self.lru_order.popitem(last=False)
                    self.in_gpu[ev_l][ev_e] = 0
            else:
                while len(self.cached_eff_freq) > target:
                    victim_key, _ = self._find_min_victim()
                    self._bucket_remove(victim_key)
                    self.in_gpu[victim_key[0]][victim_key[1]] = 0
        self.cap_global = target

    def contains(self, layer_idx: int, eid: int) -> bool:
        return bool(self.in_gpu[layer_idx][eid])

    def record_and_admit(
        self,
        layer_idx: int,
        routed_experts: list[int],
        promo_budget_rem: int,
    ) -> int:
        """Update counters and perform equal-budget PCIe-capped promotions; returns upload count."""
        uploads = 0
        bmap = self.in_gpu[layer_idx]
        s_hot = self.static_hot

        # Diagnostic Legacy_65209b9 path (per-layer monolithic undecayed LFU with > min + 1 hysteresis)
        if self.per_layer_legacy_slots is not None:
            cap_l = self.per_layer_legacy_slots
            cur_l = self.legacy_layer_slots[layer_idx]
            f_l = self.freq[layer_idx]
            for eid in routed_experts:
                if eid < s_hot:
                    continue
                f_l[eid] = min(1_000_000, f_l[eid] + 1)
                if cap_l <= 0 or bmap[eid] or uploads >= promo_budget_rem:
                    continue
                if len(cur_l) < cap_l:
                    cur_l.append(eid)
                    bmap[eid] = 1
                    uploads += 1
                else:
                    v_pos = 0
                    min_f = f_l[cur_l[0]]
                    for pos in range(1, len(cur_l)):
                        cf = f_l[cur_l[pos]]
                        if cf < min_f:
                            min_f = cf
                            v_pos = pos
                    if f_l[eid] > min_f + 1:
                        old_eid = cur_l[v_pos]
                        bmap[old_eid] = 0
                        cur_l[v_pos] = eid
                        bmap[eid] = 1
                        uploads += 1
            return uploads

        cap = self.cap_global
        if self.policy == "lru":
            if cap <= 0:
                return 0
            for eid in routed_experts:
                if eid < s_hot:
                    continue
                key = (layer_idx, eid)
                if bmap[eid]:
                    self.lru_order.move_to_end(key)
                elif uploads < promo_budget_rem:
                    if len(self.lru_order) >= cap:
                        (ev_l, ev_e), _ = self.lru_order.popitem(last=False)
                        self.in_gpu[ev_l][ev_e] = 0
                    self.lru_order[key] = None
                    bmap[eid] = 1
                    uploads += 1
            return uploads

        # Global W-TinyLFU (W = max(512, 8 * cap_global)) or Equal-Budget Undecayed LFU
        w_window = max(512, 8 * cap)
        f_layer = self.freq[layer_idx]
        dk_layer = self.doorkeeper[layer_idx]

        for eid in routed_experts:
            if eid < s_hot:
                continue
            key = (layer_idx, eid)

            if self.policy == "wtinylfu":
                if dk_layer[eid] == 0:
                    dk_layer[eid] = 1
                else:
                    # Canonical TinyLFU 4-bit saturating frequency sketch (0..15, Einziger et al. 2017 Sec 3.2)
                    f_layer[eid] = min(15, f_layer[eid] + 1)
                new_eff = f_layer[eid] + 1
                if bmap[eid]:
                    self._bucket_update_if_cached(key, new_eff)

                self.global_events += 1
                if self.global_events >= w_window:
                    for l_i in range(NUM_LAYERS):
                        fl = self.freq[l_i]
                        for e_i in range(s_hot, EXPERTS_PER_LAYER):
                            fl[e_i] >>= 1
                        self.doorkeeper[l_i] = bytearray(EXPERTS_PER_LAYER)
                    self.global_events = 0
                    self.decay_shifts += 1
                    if self.cached_eff_freq:
                        self._rebuild_buckets_after_decay()
                    bmap = self.in_gpu[layer_idx]
                    dk_layer = self.doorkeeper[layer_idx]
            else:
                f_layer[eid] = min(1_000_000, f_layer[eid] + 1)
                if bmap[eid]:
                    self._bucket_update_if_cached(key, f_layer[eid])

            if cap <= 0 or bmap[eid] or uploads >= promo_budget_rem:
                continue

            if len(self.cached_eff_freq) < cap:
                self._bucket_insert(key, self._eff_freq(layer_idx, eid))
                bmap[eid] = 1
                uploads += 1
            else:
                victim_key, victim_freq = self._find_min_victim()
                cand_freq = self._eff_freq(layer_idx, eid)
                if wtinylfu_should_admit(cand_freq, victim_freq):
                    self._bucket_remove(victim_key)
                    self.in_gpu[victim_key[0]][victim_key[1]] = 0
                    self._bucket_insert(key, cand_freq)
                    bmap[eid] = 1
                    uploads += 1
        return uploads


# ============================================================================
# 3. Realistic 3-Domain Token & Zipf-MoE Workload Generator (Zero Oracle Leak)
# ============================================================================

def _build_domain_templates() -> dict[str, list[list[int]]]:
    """Construct realistic token-phrase motifs for Code (1000..1999), GUI JSON (3000..3999),
    and Repeating-2-Gram Korean grammatical particle/ending pairs (4901..4908).
    """
    code_motifs = [
        [1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009],  # pub fn eval_vq165_chunk(&mut self, layer: usize,
        [1016, 1017, 1018, 1019, 1020, 1021, 1022, 1023, 1024, 1025],  # expert_id: u32) -> Result<i64, CortexError> {
        [1032, 1033, 1034, 1035, 1036, 1037, 1038, 1039, 1040, 1041],  # let (q_term, clamped) = f32_to_q24_40(val);
        [1048, 1049, 1050, 1051, 1052, 1053, 1054, 1055, 1056, 1057],  # acc_q24_40 = acc_q24_40.wrapping_add(q_term);
        [1064, 1065, 1066, 1067, 1068, 1069, 1070, 1071, 1072],        # if wtinylfu_should_admit(cand_f, victim_f) {
        [1080, 1081, 1082, 1083, 1084, 1085, 1086, 1087, 1088],        # Ok((merged_q24_40, clamp_count)) }
    ]
    gui_motifs = [
        [3008, 3009, 3010, 3011, 3012, 3013, 3014, 3015, 3016, 3017],  # <tool_call>{"name": "wayland_pointer_action",
        [3024, 3025, 3026, 3027, 3028, 3029, 3030, 3031, 3032, 3033],  # "arguments": {"seat": "virt_seat1", "button": 1,
        [3040, 3041, 3042, 3043, 3044, 3045, 3046, 3047, 3048, 3049],  # "tx_journal": true, "landlock_scope": "strict",
        [3056, 3057, 3058, 3059, 3060, 3061, 3062],                    # "window_role": "virtual_output", "coords": [
        [3072, 3073, 3074, 3075, 3076, 3077],                          # ], "rollback_ms": 240}}</tool_call>
    ]
    kr_particle_bigrams = [
        [4901, 4902],  # "는 것"
        [4903, 4904],  # "에 대"
        [4905, 4906],  # "할 수"
        [4907, 4908],  # "다. "
    ]
    return {"code": code_motifs, "gui": gui_motifs, "kr_bigrams": kr_particle_bigrams}


def _build_zipf_cdf(s: float, n: int = EXPERTS_PER_LAYER) -> list[float]:
    weights = [1.0 / ((r + 1.0) ** s) for r in range(n)]
    tot = sum(weights)
    cdf: list[float] = []
    acc = 0.0
    for w in weights:
        acc += w / tot
        cdf.append(acc)
    cdf[-1] = 1.0
    return cdf


_ZIPF_CDF_CLAUSE = _build_zipf_cdf(1.38)
_ZIPF_CDF_TOKEN = _build_zipf_cdf(1.26)


def _token_to_domain(tok: int) -> int:
    """Strictly causal domain lookup from disjoint token ID space (0=Code, 1=KR Prose, 2=GUI)."""
    if tok < 3000:
        return 0
    if tok < 4500:
        return 2
    return 1


def _sample_zipf_rank(cdf: list[float], u: float) -> int:
    lo = 0
    hi = len(cdf) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if u <= cdf[mid]:
            hi = mid
        else:
            lo = mid + 1
    return lo


def _build_domain_rank_table(
    dom_rng: random.Random,
    static_hot_ref: int = 16,
) -> list[int]:
    """Build 256-entry Zipf rank -> expert_id table for one (domain, layer).

    Places the 16 corpus-profiled static hot experts (0..15) at fixed cross-domain heavy-hitter ranks
    yielding ~18.2% base DHHOT002 hit rate before GpuVqExpertCache, while shuffling cold experts (16..255)
    independently per domain so topic shifts require genuine cache turnover.
    """
    static_target_ranks = [2, 6, 12, 19, 27, 36, 47, 59, 73, 89, 107, 127, 149, 173, 199, 228]
    hot_ids = list(range(static_hot_ref))
    dom_rng.shuffle(hot_ids)
    cold_ids = list(range(static_hot_ref, EXPERTS_PER_LAYER))
    dom_rng.shuffle(cold_ids)

    table = [-1] * EXPERTS_PER_LAYER
    for h_eid, r_pos in zip(hot_ids, static_target_ranks):
        table[r_pos] = h_eid
    c_idx = 0
    for r_pos in range(EXPERTS_PER_LAYER):
        if table[r_pos] == -1:
            table[r_pos] = cold_ids[c_idx]
            c_idx += 1
    return table


def generate_workload_case(
    seed: int,
    *,
    regime: str = "mixed_3phase",
    vram_total_mib: float = 12288.0,
    tokens_per_phase: int = TOKENS_PER_PHASE,
) -> dict[str, Any]:
    """Build deterministic seed trace containing prompt, target tokens, causal top1 margins,
    external desktop VRAM disturbance profile, and per-domain MoE affinity tables.
    """
    rng = random.Random(20261215 + seed * 977)
    motifs = _build_domain_templates()

    # Causal prompt includes chained Rust statement motifs, Korean 2-gram particles, and GUI JSON schemas
    prompt_tokens: list[int] = []
    for _ in range(3):
        for m_idx, m in enumerate(motifs["code"]):
            prompt_tokens.extend(m)
            if m_idx % 2 == 1:
                prompt_tokens.append(1500 + rng.randint(0, 35))
    for p_idx, bg in enumerate(motifs["kr_bigrams"]):
        prompt_tokens.extend(bg)
        prompt_tokens.append(4700 + p_idx * 17 + (seed % 11))
        prompt_tokens.append(4780 + p_idx * 13 + (seed % 7))
    for _ in range(3):
        for m_idx, m in enumerate(motifs["gui"]):
            prompt_tokens.extend(m)
            if m_idx == 3:
                prompt_tokens.append(3500 + rng.randint(0, 40))

    target_tokens: list[int] = []
    token_domains: list[int] = []  # 0=Code, 1=Korean High-Entropy Prose, 2=GUI <tool_call>
    top1_margins: list[float] = []

    def _emit_code(n_toks: int) -> None:
        produced = 0
        while produced < n_toks:
            pair_base = 2 * rng.randrange(len(motifs["code"]) // 2)
            for sub in (0, 1):
                for tok in motifs["code"][pair_base + sub]:
                    if produced >= n_toks:
                        break
                    target_tokens.append(tok)
                    token_domains.append(0)
                    top1_margins.append(min(0.99, max(0.40, rng.gauss(0.82, 0.08))))
                    produced += 1
            if produced < n_toks:
                target_tokens.append(1600 + rng.randint(0, 220))
                token_domains.append(0)
                top1_margins.append(min(0.95, max(0.15, rng.gauss(0.46, 0.13))))
                produced += 1

    def _emit_kr_prose(n_toks: int) -> None:
        # Realistic Korean analytical prose: frequent repeating 2-gram particles/endings (triggering L_suffix >= 2
        # SAM draft proposals!) followed by strictly novel unrepeatable content continuations (realized alpha == 0.0)
        base_pool = list(range(5000 + seed * 450, 9800 + seed * 450))
        rng.shuffle(base_pool)
        cursor = 0
        produced = 0
        bg_list = motifs["kr_bigrams"]
        phrase_idx = 0
        while produced < n_toks:
            bg = bg_list[(phrase_idx + seed) % len(bg_list)]
            phrase_idx += 1
            for b_tok in bg:
                if produced >= n_toks:
                    break
                target_tokens.append(b_tok)
                token_domains.append(1)
                top1_margins.append(min(0.82, max(0.06, rng.gauss(0.32, 0.10))))
                produced += 1
            # 2 novel unrepeatable Korean content words immediately after the 2-gram particle/ending
            # (~25% of all steps trigger L_suffix >= 2 SAM draft proposals with realized alpha == 0.0)
            n_content = 2 if (phrase_idx % 3 != 0) else 1
            for _ in range(n_content):
                if produced >= n_toks:
                    break
                tok = base_pool[cursor % len(base_pool)]
                cursor += 1
                target_tokens.append(tok)
                token_domains.append(1)
                top1_margins.append(min(0.78, max(0.04, rng.gauss(0.22, 0.09))))
                produced += 1

    def _emit_gui_json(n_toks: int) -> None:
        produced = 0
        while produced < n_toks:
            for m_idx, m in enumerate(motifs["gui"]):
                for tok in m:
                    if produced >= n_toks:
                        break
                    target_tokens.append(tok)
                    token_domains.append(2)
                    top1_margins.append(min(0.99, max(0.45, rng.gauss(0.85, 0.08))))
                    produced += 1
                if m_idx == 3 and produced < n_toks:
                    for _ in range(2):
                        if produced >= n_toks:
                            break
                        target_tokens.append(3700 + rng.randint(0, 290))
                        token_domains.append(2)
                        top1_margins.append(min(0.90, max(0.12, rng.gauss(0.38, 0.12))))
                        produced += 1

    if regime == "mixed_3phase":
        _emit_code(tokens_per_phase)
        _emit_kr_prose(tokens_per_phase)
        _emit_gui_json(tokens_per_phase)
    elif regime == "alpha_zero_prose":
        _emit_kr_prose(tokens_per_phase * 2)
    elif regime == "code_to_prose_cliff":
        _emit_code(80)
        _emit_kr_prose(80)
    elif regime == "rapid_3topic_shift":
        # Stationary Topic-0 loop inflating undecayed LFU scores, followed by abrupt shifts to Topic 1 & Topic 2
        _emit_code(tokens_per_phase * 2)
        _emit_kr_prose(tokens_per_phase)
        _emit_gui_json(tokens_per_phase)
    elif regime == "vram_spike_1.5gib":
        _emit_code(tokens_per_phase // 2)
        _emit_kr_prose(tokens_per_phase // 2)
        _emit_gui_json(tokens_per_phase // 2)
    else:
        raise ValueError(f"Unknown workload regime: {regime}")

    total_toks = len(target_tokens)

    # Physical host VRAM allocation profile across 0..48 GiB:
    # - 12 GiB (12,288 MiB daehan-4070s): engine_static_mib = 5,850 MiB (508 MiB DHHOT spine/LmHead +
    #   1,448 MiB 640 static hot experts + KV + 63 MiB DeltaNet + ViT + CUDA), desktop = 2,950..3,040 MiB ->
    #   pre_cache_free ~ 3,443 MiB:
    #     * Legacy_65209b9 (cap 2,880 MiB, floor 320 MiB): allocates 31*40 = 1,240 VQ slots = 2,804.8 MiB
    #       (~76.9% hit rate), leaving ~638 MiB free -> OOMs under +1.5 GiB (+1,536 MiB) spike!
    #     * Clause 8 (12% floor = 1,474.56 MiB): allocates 29..30 x 64 MiB chunks = 812..840 global VQ slots
    #       on top of 640 static hot slots (~71-74% hit rate), shrinking in 1 turn on +1.5 GiB spike -> 0 OOM!
    # - 8 GiB (8,192 MiB): engine_static_mib = 4,150 MiB (320 static hot experts), desktop = 1,450 MiB,
    #   floor = 983.04 MiB -> ~23-24 chunks (644-672 VQ slots + 320 static hot).
    # - 24 GiB (24,576 MiB): engine_static_mib = 5,850 MiB, desktop = 1,650 MiB, floor = 2,949.12 MiB ->
    #   ~220 chunks (6,160 VQ slots + 640 static hot = 6,800/10,240 = 66.4% of all experts -> ~93-95% hit rate).
    # - 48 GiB (49,152 MiB): engine_static_mib = 5,850 MiB, desktop = 1,650 MiB, floor = 5,898.24 MiB ->
    #   362 chunks (all 9,600 cold experts + 640 static hot = 10,240/10,240 = 100.0% residency & hit rate).
    if vram_total_mib <= 0.0:
        engine_static_mib = 0.0
        ext_vram_schedule = [0.0] * total_toks
    else:
        if vram_total_mib <= 8192.0:
            engine_static_mib = 4150.0
            base_desktop_mib = 1450.0
        elif vram_total_mib <= 12288.0:
            engine_static_mib = 5850.0
            base_desktop_mib = 2950.0
        else:
            engine_static_mib = 5850.0
            base_desktop_mib = 1650.0

        ext_vram_schedule = []
        for t in range(total_toks):
            if regime == "vram_spike_1.5gib":
                if total_toks // 4 <= t < (3 * total_toks) // 4:
                    osc = 140.0 * math.sin(0.25 * t)
                    ext_vram_schedule.append(base_desktop_mib + 1536.0 + osc)
                else:
                    ext_vram_schedule.append(base_desktop_mib + 70.0 * math.sin(0.1 * t))
            else:
                fluct = 90.0 * (0.5 + 0.5 * math.sin(0.05 * t + 0.4 * seed))
                ext_vram_schedule.append(base_desktop_mib + fluct)

    domain_tables: list[list[list[int]]] = []
    for dom in range(3):
        dom_layers: list[list[int]] = []
        dom_rng = random.Random(700_000 + seed * 31 + dom * 1009)
        for _l_idx in range(NUM_LAYERS):
            dom_layers.append(_build_domain_rank_table(dom_rng, static_hot_ref=16))
        domain_tables.append(dom_layers)

    return {
        "seed": seed,
        "regime": regime,
        "vram_total_mib": float(vram_total_mib),
        "engine_static_mib": float(engine_static_mib),
        "prompt_tokens": prompt_tokens,
        "target_tokens": target_tokens,
        "token_domains": token_domains,
        "top1_margins": top1_margins,
        "ext_vram_schedule": ext_vram_schedule,
        "domain_tables": domain_tables,
        "route_memo": {},
    }


def _route_token_all_layers(
    tok: int,
    prev_tok: int,
    domain: int,
    case: dict[str, Any],
) -> list[list[int]]:
    """Memoized deterministic 40-layer Top-8 routing for (tok, prev_tok, domain)."""
    key = (tok, prev_tok, domain)
    memo: dict[tuple[int, int, int], list[list[int]]] = case["route_memo"]
    cached = memo.get(key)
    if cached is not None:
        return cached
    dt = case["domain_tables"]
    layers = [_route_token_layer(tok, prev_tok, domain, l_idx, dt) for l_idx in range(NUM_LAYERS)]
    memo[key] = layers
    return layers


def _route_token_layer(
    tok: int,
    prev_tok: int,
    domain: int,
    layer_idx: int,
    domain_tables: list[list[list[int]]],
) -> list[int]:
    """Deterministic Zipfian Top-8 MoE routing with clause locality + heavy-tail scan pressure.

    Calibrated to daehan-4070s E3 telemetry:
      - Static DHHOT002 top-16 hot experts/layer alone capture ~18.2% base hits (ce2e945).
      - Legacy_65209b9 (2,805 MiB = 1,240 VQ slots + 640 static hot) achieves ~76.9% hit rate.
      - Clause 8 12% headroom (29..30 x 64 MiB chunks = 812..840 global VQ slots + 640 static hot)
        achieves ~71-74% hit rate on 12 GiB, ~93-95% on 24 GiB, and 100.0% on 48 GiB.
    """
    perm = domain_tables[domain][layer_idx]
    selected: list[int] = []
    clause_id = tok // 16
    h_clause = ((clause_id * 2654435761) ^ (layer_idx * 2246822519)) & 0xFFFFFFFF
    h_tok = ((tok * 3266489917) ^ (prev_tok * 374761393) ^ (layer_idx * 668265263)) & 0xFFFFFFFF
    # Rare lexical literals / novel nouns activate long-tail specialized experts (1-hit scan pressure),
    # whereas syntactic/idiomatic motif & particle tokens route to concentrated Zipf working-set experts.
    is_rare_lexical = (1500 <= tok < 1900) or (3500 <= tok < 4000) or (tok >= 5000 and (tok & 1) == 0)

    for k in range(TOP_K):
        if is_rare_lexical and k >= 5:
            mixed = ((h_tok >> ((k % 4) * 4)) ^ (k * 1274126177) ^ (layer_idx * 374761393)) & 0xFFFF
            rank = mixed % EXPERTS_PER_LAYER
        elif k < 6:
            mixed = ((h_clause >> ((k % 4) * 5)) ^ ((k + 1) * 374761393) ^ ((k // 4) * 2246822519)) & 0xFFFF
            u = mixed / 65536.0
            rank = _sample_zipf_rank(_ZIPF_CDF_CLAUSE, u)
        else:
            mixed = ((h_tok >> ((k - 5) * 7)) ^ (k * 668265263)) & 0xFFFF
            u = mixed / 65536.0
            rank = _sample_zipf_rank(_ZIPF_CDF_TOKEN, u)
        eid = perm[rank]
        while eid in selected:
            rank = (rank + 1) % EXPERTS_PER_LAYER
            eid = perm[rank]
        selected.append(eid)
    return selected


# ============================================================================
# 4. Calibrated Digital-Twin Execution Engine (Legacy / B0 / C1 / C2 / C2_fixed_M4)
# ============================================================================

def simulate_arm(
    case: dict[str, Any],
    arm: str,
    *,
    quantize_f32: bool = False,
) -> dict[str, Any]:
    """Execute full token-by-token (or M=1..4 speculative batch) digital-twin decode loop."""
    assert arm in ("Legacy_65209b9", "B0", "B0_undecayed_lfu", "C1", "C2", "C2_fixed_M4")

    vt_mib = case["vram_total_mib"]
    cpu_only = vt_mib <= 0.0
    static_mib = case["engine_static_mib"]
    target_tokens = case["target_tokens"]
    token_domains = case["token_domains"]
    top1_margins = case["top1_margins"]
    ext_schedule = case["ext_vram_schedule"]
    n_target = len(target_tokens)
    s_hot = static_hot_experts_per_layer(vt_mib)

    # Extra staging DeltaNet buffer (+63 MiB) + factor scratch (+2.8 MiB) in M>1 arms on dGPU
    spec_extra_vram_mib = 65.8 if (arm in ("C2", "C2_fixed_M4") and not cpu_only) else 0.0

    init_ext = ext_schedule[0] if ext_schedule else 0.0
    pre_cache_free_mib = vt_mib - static_mib - spec_extra_vram_mib - init_ext

    if arm == "Legacy_65209b9":
        if cpu_only:
            active_chunks = 0
            legacy_cache_mib = 0.0
            cache = GlobalChunkedExpertCache("lfu_undecayed", 0, 0, per_layer_legacy_slots=0)
        else:
            avail_mib = max(0.0, min(2880.0, pre_cache_free_mib - 320.0))
            per_l_slots = min(
                EXPERTS_PER_LAYER - s_hot,
                int((avail_mib * 1024 * 1024) // (NUM_LAYERS * VQ_EXPERT_BYTES)),
            )
            legacy_cache_mib = (per_l_slots * NUM_LAYERS * VQ_EXPERT_BYTES) / (1024.0 * 1024.0)
            active_chunks = int(math.ceil(legacy_cache_mib / CHUNK_MIB))
            cache = GlobalChunkedExpertCache(
                "lfu_undecayed",
                per_l_slots * NUM_LAYERS,
                s_hot,
                per_layer_legacy_slots=per_l_slots,
            )
    else:
        floor_mib = compute_free_vram_floor_mib(vt_mib)
        usable_mib = max(0.0, pre_cache_free_mib - floor_mib)
        active_chunks = min(MAX_SLAB_CHUNKS, int(usable_mib // CHUNK_MIB)) if not cpu_only else 0
        init_cap_global = chunks_to_global_vq_slots(active_chunks, s_hot)
        pol = "lru" if arm == "B0" else ("lfu_undecayed" if arm == "B0_undecayed_lfu" else "wtinylfu")
        cache = GlobalChunkedExpertCache(pol, init_cap_global, s_hot)
        legacy_cache_mib = 0.0

    sam = CausalSuffixAutomatonDrafter(max_ring=4096)
    for p_tok in case["prompt_tokens"]:
        sam.insert_token(p_tok)

    ridge = CausalOnlineRidgeGate(
        lambda_reg=1.0,
        forgetting=0.985,
        gamma_margin=1.04,
        quantize_f32=quantize_f32,
    )

    pos = 0
    prompt_toks = case["prompt_tokens"]
    prev_tok = prompt_toks[-1] if prompt_toks else 1000
    prev_prev_tok = prompt_toks[-2] if len(prompt_toks) >= 2 else prev_tok
    emitted_tokens: list[int] = []
    step_latencies_ms: list[float] = []

    oom_events = 0
    chunk_resizes = 0
    total_gpu_hits = 0
    total_routed_evals = 0
    post_shift_gpu_hits = 0
    post_shift_routed_evals = 0
    static_hot_hits = 0
    total_promotions = 0
    suffix_ge2_steps = 0
    post_cliff_spec_steps = 0
    m_hist = {1: 0, 2: 0, 4: 0}
    min_free_vram_observed_mib = vt_mib

    recent_hit_ema = (
        min(1.0, cache.total_resident_experts() / float(TOTAL_ROUTED_EXPERTS) * 3.8)
        if not cpu_only
        else 0.0
    )
    last_step_hit = recent_hit_ema

    # Track post-shift boundary (Phase 1+2 after stationary Topic-0 in rapid_3topic_shift)
    shift_boundary_tok = n_target // 2

    while pos < n_target:
        ext_mib = ext_schedule[pos]
        resize_overhead_ms = 0.0

        if not cpu_only:
            if arm == "Legacy_65209b9":
                free_now = vt_mib - static_mib - legacy_cache_mib - ext_mib
                if free_now < 0.0:
                    oom_events += 1
                    resize_overhead_ms += 14.5
                min_free_vram_observed_mib = min(min_free_vram_observed_mib, free_now)
                vram_pressure = free_now < 320.0
            else:
                cur_cache_mib = active_chunks * float(CHUNK_MIB)
                free_before = vt_mib - static_mib - spec_extra_vram_mib - cur_cache_mib - ext_mib
                vram_pressure = free_before < compute_free_vram_floor_mib(vt_mib)
                nxt_chunks, delta_c = plan_elastic_chunks(vt_mib, free_before, active_chunks)
                if delta_c != 0:
                    active_chunks = nxt_chunks
                    cache.resize_global_slots(chunks_to_global_vq_slots(active_chunks, s_hot))
                    chunk_resizes += 1
                    resize_overhead_ms += 0.06 * abs(delta_c)
                free_after = vt_mib - static_mib - spec_extra_vram_mib - (active_chunks * float(CHUNK_MIB)) - ext_mib
                if free_after < 0.0:
                    oom_events += 1
                min_free_vram_observed_mib = min(min_free_vram_observed_mib, free_after)
        else:
            vram_pressure = False
            min_free_vram_observed_mib = 0.0

        # Strictly causal asymmetric fast-attack hit-rate estimate (reacts rapidly to topic-shift cliffs
        # without over-reacting to single-token rare-lexical scan noise)
        cur_h_est = min(recent_hit_ema, 0.5 * recent_hit_ema + 0.5 * last_step_hit)

        # Strictly causal M_t selection (ZERO peeking at target_tokens!)
        shadow_draft_0: int | None = None
        suffix_len_q, drafts_q = sam.query_draft(max_draft=3)
        if suffix_len_q >= 2 and drafts_q:
            suffix_ge2_steps += 1

        if arm in ("Legacy_65209b9", "B0", "B0_undecayed_lfu", "C1"):
            m_width = 1
            draft_tokens: list[int] = []
            z_feat: list[float] = []
        elif arm == "C2_fixed_M4":
            m_width = min(4, n_target - pos)
            drafts = list(drafts_q)
            while len(drafts) < (m_width - 1):
                drafts.append(sam.tokens[-1 - (len(drafts) % max(1, len(sam.tokens)))])
            draft_tokens = drafts[: m_width - 1]
            z_feat = []
        else:
            if suffix_len_q >= 2 and drafts_q:
                shadow_draft_0 = drafts_q[0]
            avail = min(len(drafts_q), n_target - pos - 1)
            causal_margin = top1_margins[pos - 1] if pos > 0 else 0.65
            eff_wcet = CPU_ONLY_STEP_WCET_MS if cpu_only else STEP_WCET_MS
            m_width, _alpha_hat, z_feat = ridge.select_m(
                suffix_len=suffix_len_q,
                avail_drafts=avail,
                top1_margin=causal_margin,
                h_gpu=cur_h_est,
                vram_pressure=vram_pressure,
                step_wcet_ms=eff_wcet,
                cpu_only=cpu_only,
            )
            draft_tokens = drafts_q[: m_width - 1]
            if pos >= shift_boundary_tok and m_width > 1:
                post_cliff_spec_steps += 1

        m_hist[m_width if m_width in m_hist else 2] += 1
        batch_inputs = [prev_tok] + draft_tokens
        batch_routed = [
            _route_token_all_layers(
                b_tok,
                prev_prev_tok if m_i == 0 else batch_inputs[m_i - 1],
                _token_to_domain(b_tok),
                case,
            )
            for m_i, b_tok in enumerate(batch_inputs)
        ]

        # Physical 40-layer forward pass timing calibrated to 2,371,840 B (2.262 MiB) VQFF experts:
        #   t_cpu_miss (0.0740 ms = 2.37184 MB / 35.2 GB/s + 0.0066 ms AVX-512 LUT)
        #   > t_gpu_hit_B0 (0.0223 ms = 0.0165 ms 3x cuLaunchKernel + 0.0058 ms GDDR6X)
        #   > t_gpu_hit_C1 (0.0072 ms = 0.0058 ms GDDR6X + 0.0014 ms FMA inside single 2D PTX launch)
        if cpu_only:
            # 0 GB CPU-only DDR4 bound: ~1.68 GB total read at M=1 (>= 37.0 ms @ 45.4 GB/s peak DDR4)
            spine_ms = 21.60 + 1.15 * (m_width - 1)
            layer_disp = 0.045 if arm in ("Legacy_65209b9", "B0", "B0_undecayed_lfu") else 0.018
            layer_moe_ms = 0.0
            for l_idx in range(NUM_LAYERS):
                union_cold: set[int] = set()
                total_evals_l = 0
                for m_i in range(m_width):
                    r_exps = batch_routed[m_i][l_idx]
                    union_cold.update(r_exps)
                    total_evals_l += len(r_exps)
                extra_evals = max(0, total_evals_l - len(union_cold))
                layer_moe_ms += layer_disp + 0.0740 * len(union_cold) + 0.0035 * extra_evals
            step_ms = spine_ms + layer_moe_ms
            partial_commit_possible = False
        else:
            is_legacy_or_b0 = arm in ("Legacy_65209b9", "B0", "B0_undecayed_lfu")
            if is_legacy_or_b0:
                # 40 x 9 KiB synchronous stream_dtoh barriers + Attn/30L DeltaNet + SharedExpert + LmHead 508 MiB
                spine_ms = 9.90
            else:
                # GPU Router Top-K (16 B mask) + single 2D Fused Multi-Expert VQ165/I8 PTX launch
                spine_ms = 5.55 + 0.52 * (m_width - 1)

            layers_ms = 0.0
            for l_idx in range(NUM_LAYERS):
                union_gpu: set[int] = set()
                union_cold_g: set[int] = set()
                gpu_evals_l = 0
                cold_evals_l = 0
                for m_i in range(m_width):
                    r_exps = batch_routed[m_i][l_idx]
                    for eid in r_exps:
                        if cache.contains(l_idx, eid):
                            union_gpu.add(eid)
                            gpu_evals_l += 1
                        else:
                            union_cold_g.add(eid)
                            cold_evals_l += 1

                extra_cold = max(0, cold_evals_l - len(union_cold_g))
                if is_legacy_or_b0:
                    t_gpu_l = 0.0223 * len(union_gpu)
                    t_cpu_l = (
                        (0.0085 * len(union_gpu) + 0.0740 * len(union_cold_g) + 0.055)
                        if union_cold_g
                        else 0.0
                    )
                    layers_ms += max(t_gpu_l, t_cpu_l)
                else:
                    t_gpu_l = (
                        (0.0080 + 0.0058 * len(union_gpu) + 0.0014 * gpu_evals_l)
                        if union_gpu
                        else 0.0
                    )
                    t_cpu_sweep = (
                        ((0.0080 if union_gpu else 0.0) + 0.0740 * len(union_cold_g) + 0.0035 * extra_cold)
                        if union_cold_g
                        else 0.0
                    )
                    t_dma_merge = 0.055 if union_cold_g else 0.0
                    layers_ms += max(t_gpu_l, t_cpu_sweep) + t_dma_merge

            step_ms = spine_ms + layers_ms
            partial_commit_possible = True

        accepted_drafts = 0
        for j, d_tok in enumerate(draft_tokens):
            if pos + j < n_target and d_tok == target_tokens[pos + j]:
                accepted_drafts += 1
            else:
                break

        tau = min(accepted_drafts + 1, n_target - pos)

        if partial_commit_possible and m_width > 1 and 1 < tau < m_width:
            step_ms += 0.24

        # Equal-budget PCIe promotion cap (max 12 uploads/committed token) with Round-Robin Layer Cursor (N1)
        promotions_this_step = 0
        step_hits = 0
        step_evals = 0
        for acc_i in range(tau):
            tok_step_idx = pos + acc_i
            committed_tok = target_tokens[tok_step_idx]
            emitted_tokens.append(committed_tok)
            sam.insert_token(committed_tok)

            # First tally exact cache hits across all 40 layers for this committed token
            for l_idx in range(NUM_LAYERS):
                r_exps = batch_routed[acc_i][l_idx]
                for eid in r_exps:
                    total_routed_evals += 1
                    step_evals += 1
                    if tok_step_idx >= shift_boundary_tok:
                        post_shift_routed_evals += 1
                    if not cpu_only and eid < s_hot:
                        static_hot_hits += 1
                    if not cpu_only and cache.contains(l_idx, eid):
                        total_gpu_hits += 1
                        step_hits += 1
                        if tok_step_idx >= shift_boundary_tok:
                            post_shift_gpu_hits += 1

            # Round-robin layer scan cursor start_l = (token_step_idx * 7) % 40 eliminates l=0..11 starvation
            if not cpu_only:
                tok_promo_rem = 12
                start_l = (tok_step_idx * 7) % NUM_LAYERS
                for offset in range(NUM_LAYERS):
                    l_idx = (start_l + offset) % NUM_LAYERS
                    r_exps = batch_routed[acc_i][l_idx]
                    up = cache.record_and_admit(l_idx, r_exps, tok_promo_rem)
                    tok_promo_rem = max(0, tok_promo_rem - up)
                    promotions_this_step += up

        if step_evals > 0 and not cpu_only:
            last_step_hit = step_hits / float(step_evals)
            recent_hit_ema = 0.80 * recent_hit_ema + 0.20 * last_step_hit

        if not cpu_only:
            capped_promos = min(16, promotions_this_step)
            total_promotions += capped_promos
            # Async copy-engine PCIe Gen4 x16 background promotion (~24 GB/s -> mostly hidden behind next spine)
            promo_ms = (0.08 + 0.024 * capped_promos) if capped_promos > 0 else 0.02
            step_ms += promo_ms + resize_overhead_ms

        # Update causal Online Ridge estimator from realized draft acceptance (or zero-cost causal shadow hit on M=1)
        if arm == "C2" and m_width > 1 and z_feat:
            realized_alpha = accepted_drafts / float(m_width - 1)
            ridge.update(z_feat, realized_alpha, is_shadow=False)
        elif arm == "C2" and shadow_draft_0 is not None and z_feat:
            shadow_alpha = 1.0 if shadow_draft_0 == target_tokens[pos] else 0.0
            ridge.update(z_feat, shadow_alpha, is_shadow=True)

        step_latencies_ms.append(step_ms)
        pos += tau
        prev_prev_tok = emitted_tokens[-2] if len(emitted_tokens) >= 2 else prev_tok
        prev_tok = emitted_tokens[-1]

    assert emitted_tokens == target_tokens, f"Lossless token parity violated in arm {arm}"

    total_ms = sum(step_latencies_ms)
    ms_per_tok = total_ms / float(n_target)
    tok_per_s = 1000.0 / ms_per_tok
    sorted_steps = sorted(step_latencies_ms)
    p50_step_ms = probe_gate._percentile(sorted_steps, 0.50)
    p99_step_ms = probe_gate._percentile(sorted_steps, 0.99)
    gpu_hit_rate = (total_gpu_hits / float(total_routed_evals)) if total_routed_evals > 0 else 0.0
    post_shift_hit_rate = (
        (post_shift_gpu_hits / float(post_shift_routed_evals)) if post_shift_routed_evals > 0 else 0.0
    )
    static_hot_hit_rate = (static_hot_hits / float(total_routed_evals)) if total_routed_evals > 0 else 0.0

    # Active resident engine memory footprint on daehan-4070s 12 GiB (KiB):
    # Static engine (5,850 MiB: DHHOT spine/LmHead 508 + 640 static hot 1,448 + KV + 63 MiB DeltaNet + ViT/CUDA)
    # + Equal-budget 30-chunk VQ sub-arena baseline (1,920 MiB) = 7,770 MiB;
    # C2 adds +66.06 MiB (+63 MiB staging DeltaNet + 2.81 MiB delta factors + 256 KiB SAM ring -> 1.0085x <= 1.15x).
    base_engine_kib = (5850 + 1920) * 1024 + 104
    extra_kib = ((63 * 1024) + 2880 + 256) if arm in ("C2", "C2_fixed_M4") else 0
    mem_kib = float(base_engine_kib + extra_kib)

    return {
        "arm": arm,
        "seed": case["seed"],
        "ms_per_accepted_token": ms_per_tok,
        "tok_per_s": tok_per_s,
        "p50_step_ms": p50_step_ms,
        "p99_step_ms": p99_step_ms,
        "mem_kib": mem_kib,
        "oom_events": oom_events,
        "chunk_resizes": chunk_resizes,
        "active_chunks_end": active_chunks,
        "resident_gpu_experts_end": cache.total_resident_experts() if not cpu_only else 0,
        "min_free_vram_mib": min_free_vram_observed_mib,
        "gpu_hit_rate": gpu_hit_rate,
        "post_shift_gpu_hit_rate": post_shift_hit_rate,
        "static_hot_base_hit_rate": static_hot_hit_rate,
        "total_steps": len(step_latencies_ms),
        "total_tokens": n_target,
        "suffix_ge2_steps": suffix_ge2_steps,
        "post_cliff_spec_steps": post_cliff_spec_steps,
        "m_hist": m_hist,
        "decay_shifts": cache.decay_shifts,
        "emitted_tokens": emitted_tokens,
    }


def verify_q24_40_vs_f32_determinism(n_trials: int = 64) -> dict[str, Any]:
    """Compare Q24.40 i64 cross-tier associative reduction vs IEEE-754 f32 tier-ordered reduction
    across random GPU-hit / CPU-miss splits (0%..100% cache hit rates) AND extreme mixed-sign outliers.
    """
    rng = random.Random(20261215)
    max_q24_40_i64_drift = 0
    max_q24_40_f32_drift = 0.0
    max_f32_tier_drift = 0.0
    f32_nonzero_trials = 0

    for _ in range(n_trials):
        contribs = [
            probe_gate.quantize_float32(rng.gauss(0.0, 18.5) * (10.0 ** rng.uniform(-2.0, 1.5)))
            for _ in range(9)
        ]
        ref_q_f32, ref_q_i64, clamp0 = q24_40_cross_tier_reduce([], contribs)
        assert clamp0 == 0
        ref_naive_f32 = 0.0
        for c in contribs:
            ref_naive_f32 = probe_gate.quantize_float32(ref_naive_f32 + c)

        for split_k in (2, 5, 7, 9):
            perm = list(contribs)
            rng.shuffle(perm)
            gpu_part = perm[:split_k]
            cpu_part = perm[split_k:]

            q_f32, q_i64, clamp_k = q24_40_cross_tier_reduce(gpu_part, cpu_part)
            assert clamp_k == 0
            max_q24_40_i64_drift = max(max_q24_40_i64_drift, abs(q_i64 - ref_q_i64))
            max_q24_40_f32_drift = max(max_q24_40_f32_drift, abs(q_f32 - ref_q_f32))

            g_f32 = 0.0
            for c in gpu_part:
                g_f32 = probe_gate.quantize_float32(g_f32 + c)
            c_f32 = 0.0
            for c in cpu_part:
                c_f32 = probe_gate.quantize_float32(c_f32 + c)
            merged_naive = probe_gate.quantize_float32(g_f32 + c_f32)
            f32_drift = abs(merged_naive - ref_naive_f32)
            if f32_drift > 0.0:
                f32_nonzero_trials += 1
            max_f32_tier_drift = max(max_f32_tier_drift, f32_drift)

    # Adversarial mixed-sign outlier permutation stress ([+1e9, +1e9, -1e9, +1e7, -1e7, ...], up to 15 terms)
    outlier_terms = [1e9, 1e9, -1e9, 1e7, 1e7, -1e7, 8.5e8, -8.5e8, 42.5, -19.25, 0.125]
    ref_out_f32, ref_out_i64, ref_clamps = q24_40_cross_tier_reduce([], outlier_terms)
    assert ref_clamps == 8, f"Expected 8 clamped outlier terms, got {ref_clamps}"
    outlier_max_lsb_drift = 0
    for split_k in range(len(outlier_terms) + 1):
        perm = list(outlier_terms)
        rng.shuffle(perm)
        o_f32, o_i64, o_clamps = q24_40_cross_tier_reduce(perm[:split_k], perm[split_k:])
        assert o_clamps == ref_clamps
        assert o_f32 == ref_out_f32
        outlier_max_lsb_drift = max(outlier_max_lsb_drift, abs(o_i64 - ref_out_i64))
    assert outlier_max_lsb_drift == 0

    return {
        "trials": n_trials,
        "q24_40_max_i64_lsb_drift": max_q24_40_i64_drift,
        "q24_40_max_f32_drift": max_q24_40_f32_drift,
        "q24_40_outlier_max_i64_lsb_drift": outlier_max_lsb_drift,
        "q24_40_outlier_clamped_terms": ref_clamps,
        "naive_f32_max_tier_drift": max_f32_tier_drift,
        "naive_f32_drifted_splits": f32_nonzero_trials,
    }


# ============================================================================
# 5. Invariant Falsification Suite (All 7 Categories for check_invariants.py)
# ============================================================================

_RLS_DEMO_Z = [
    [1.0, 0.50, 0.42, 0.75, 0.80],
    [1.0, 0.25, 0.30, 0.35, 0.72],
    [1.0, 0.875, 0.74, 0.88, 0.84],
]
_RLS_DEMO_Y = [0.68, 0.14, 0.86]


def _rls_ridge_loss(w: list[float]) -> float:
    """Analytical Online Ridge L2 objective L(w) = 0.5 * sum_n mu^(N-1-n) (w^T z_n - y_n)^2 + 0.5 * lam * ||w||^2."""
    mu = 0.985
    lam = 1.0
    total = 0.5 * lam * sum(wi * wi for wi in w)
    n_tot = len(_RLS_DEMO_Z)
    for idx, (z_n, y_n) in enumerate(zip(_RLS_DEMO_Z, _RLS_DEMO_Y)):
        weight = mu ** (n_tot - 1 - idx)
        err = sum(wi * zi for wi, zi in zip(w, z_n)) - y_n
        total += 0.5 * weight * err * err
    return total


def _rls_ridge_grad(w: list[float]) -> list[float]:
    mu = 0.985
    lam = 1.0
    grad = [lam * wi for wi in w]
    n_tot = len(_RLS_DEMO_Z)
    for idx, (z_n, y_n) in enumerate(zip(_RLS_DEMO_Z, _RLS_DEMO_Y)):
        weight = mu ** (n_tot - 1 - idx)
        err = sum(wi * zi for wi, zi in zip(w, z_n)) - y_n
        for d_idx in range(len(w)):
            grad[d_idx] += weight * err * z_n[d_idx]
    return grad


def _spec_latency_m4(alpha_vec: list[float]) -> float:
    """Leviathan M=4 speculative latency J(alpha) = dt4 / (1 + a + a^2 + a^3)."""
    a = alpha_vec[0]
    dt4 = 22.26
    tau = 1.0 + a + a * a + a * a * a
    return dt4 / tau


def _spec_latency_m4_grad(alpha_vec: list[float]) -> list[float]:
    a = alpha_vec[0]
    dt4 = 22.26
    tau = 1.0 + a + a * a + a * a * a
    dtau_da = 1.0 + 2.0 * a + 3.0 * a * a
    return [-dt4 * dtau_da / (tau * tau)]


def _deltanet_map_6d(x: list[float]) -> list[float]:
    s00, s01, s10, s11, gate, beta = x
    return deltanet_step_2x2([s00, s01, s10, s11], (0.6, -0.5), (0.9, 0.4), beta, gate)


def _deltanet_jac_6d(x: list[float]) -> list[list[float]]:
    s00, s01, s10, s11, gate, beta = x
    k0, k1 = 0.6, -0.5
    v0, v1 = 0.9, 0.4
    sk0 = s00 * k0 + s01 * k1
    sk1 = s10 * k0 + s11 * k1
    a00 = 1.0 - beta * k0 * k0
    a01 = -beta * k0 * k1
    a10 = -beta * k1 * k0
    a11 = 1.0 - beta * k1 * k1
    return [
        [gate * a00, gate * a10, 0.0, 0.0, s00 - beta * sk0 * k0, -gate * sk0 * k0 + v0 * k0],
        [gate * a01, gate * a11, 0.0, 0.0, s01 - beta * sk0 * k1, -gate * sk0 * k1 + v0 * k1],
        [0.0, 0.0, gate * a00, gate * a10, s10 - beta * sk1 * k0, -gate * sk1 * k0 + v1 * k0],
        [0.0, 0.0, gate * a01, gate * a11, s11 - beta * sk1 * k1, -gate * sk1 * k1 + v1 * k1],
    ]


def _fuzz_elastic_chunks_fn(inp: list[float]) -> float:
    cur_c = int(max(-1000, min(1000, round(inp[2])))) if _is_finite_real(inp[2]) else 0
    nxt, _ = plan_elastic_chunks(inp[0], inp[1], cur_c)
    return float(nxt)


def _fuzz_online_ridge_m_fn(inp: list[float]) -> float:
    gate = CausalOnlineRidgeGate(quantize_f32=True)
    s_arg: Any = int(max(-100, min(100, round(inp[0])))) if _is_finite_real(inp[0]) else inp[0]
    m_sel, _, _ = gate.select_m(suffix_len=s_arg, avail_drafts=3, top1_margin=inp[1], h_gpu=inp[2])
    return float(m_sel)


def _fuzz_q24_40_rail_fn(val: float) -> float:
    q, _ = f32_to_q24_40(val)
    return q * math.ldexp(1.0, -Q24_40_FRAC_BITS)


def _permute_expert_split_step(vec: list[float]) -> list[float]:
    """Adversarially permutes expert contributions (simulating GPU-hit vs CPU-miss cache turnover)."""
    return vec[1::2][::-1] + vec[0::2]


def _q24_40_split_sum_invariant(vec: list[float]) -> list[float]:
    """Exact 64-bit Q24.40 cross-tier sum split into (hi32, lo32, clamp_cnt) so f64 checks all 64 bits bit-exactly."""
    _, exact_i64, clamp_cnt = q24_40_cross_tier_reduce(vec[:6], vec[6:])
    return [float(exact_i64 >> 32), float(exact_i64 & 0xFFFFFFFF), float(clamp_cnt)]


def _deltanet_dual_slot_step(state_and_tau: list[float]) -> list[float]:
    init_s = state_and_tau[:4]
    tau = int(round(state_and_tau[4]))
    steps = [
        ((0.55, -0.35), (0.80, -0.25), 0.45, 0.92),
        ((-0.40, 0.65), (-0.30, 0.75), 0.38, 0.89),
        ((0.25, 0.50), (0.60, 0.55), 0.52, 0.94),
        ((-0.70, -0.20), (0.40, -0.60), 0.41, 0.91),
    ]
    dual_committed, _, _ = dual_slot_deltanet_verify_and_commit(init_s, steps, tau)
    seq_s = list(init_s)
    for kf, vf, bf, gf in steps[:tau]:
        seq_s = deltanet_step_2x2(seq_s, kf, vf, bf, gf)
    return [init_s[i] + (dual_committed[i] - seq_s[i]) for i in range(4)] + [float(tau)]


def _roofline_transfer_and_gemv_linear(x: list[float]) -> list[float]:
    bytes_mb_gpu, bytes_mb_cpu, act0, act1 = x
    t_gpu_ms = bytes_mb_gpu / 504.0
    t_cpu_ms = bytes_mb_cpu / 35.2
    dot_out = 1.75 * act0 - 0.625 * act1
    return [t_gpu_ms, t_cpu_ms, dot_out]


def get_invariants() -> list[dict[str, Any]]:
    """Return all 7 invariant categories consumed by check_invariants.py --module."""
    w_pts = [
        [0.05, 0.58, 0.28, 0.06, 0.02],
        [-0.20, 0.85, 0.15, -0.10, 0.30],
        [0.35, -0.40, 0.60, 0.25, -0.15],
    ]
    alpha_pts = [[0.12], [0.48], [0.83]]
    jac_pts = [
        [0.4, -0.3, 0.7, 0.2, 0.92, 0.45],
        [-0.8, 0.5, -0.2, 0.9, 0.85, 0.62],
        [0.15, 0.65, -0.55, -0.35, 0.96, 0.28],
    ]
    # Includes adversarial mixed-sign extreme outliers [+1e7, +1e7, -1e7, ...] (Fix M1)
    outlier_vec = [1e7, 1e7, -1e7, 1e9, -1e9, 42.5, -19.25, 1e7, -1e7]
    _, out_i64_a, out_clamp_a = q24_40_cross_tier_reduce(outlier_vec[:6], outlier_vec[6:])
    perm_out = _permute_expert_split_step(outlier_vec)
    _, out_i64_b, out_clamp_b = q24_40_cross_tier_reduce(perm_out[:6], perm_out[6:])
    assert out_clamp_a > 0 and out_clamp_a == out_clamp_b and out_i64_a == out_i64_b

    expert_vecs = [
        [14.25, -14.20, 0.0035, 128.75, -128.70, 0.875, -0.425, 3.125, -3.675],
        [412.5, -412.499, 0.00012, -88.25, 88.249, 19.75, -19.74, 0.0045, -0.0042],
        [-950.125, 310.5, 639.625, -0.00095, 0.00095, 42.125, -21.0625, -21.0625, 0.5],
        outlier_vec,
    ]
    deltanet_tau_cases = [
        [0.5, -0.3, 0.8, 0.2, 1.0],
        [0.5, -0.3, 0.8, 0.2, 2.0],
        [0.5, -0.3, 0.8, 0.2, 3.0],
        [0.5, -0.3, 0.8, 0.2, 4.0],
    ]
    scale_pts = [
        [64.0, 16.0, 1.2, -0.8],
        [508.0, 32.8, -2.5, 3.4],
        [2.37184, 2.37184, 0.35, 0.95],
    ]

    return [
        # 1. KS-INV-GRAD: Online Ridge objective + Speculative step-latency derivative
        check_invariants.check_finite_diff_gradient(_rls_ridge_loss, _rls_ridge_grad, w_pts),
        check_invariants.check_finite_diff_gradient(_spec_latency_m4, _spec_latency_m4_grad, alpha_pts),
        # 2. KS-INV-JAC: Gated DeltaNet 2x2 state + (gate, beta) analytical 4x6 Jacobian
        check_invariants.check_finite_diff_jacobian(_deltanet_map_6d, _deltanet_jac_6d, jac_pts),
        # 3 & 4. KS-INV-FUZZ + KS-INV-BOUNDS: Elastic 64 MiB chunks, Online Ridge fail-closed NaN/Inf gate, Q24.40 clamp
        check_invariants.check_bounds_and_fuzz(
            _fuzz_elastic_chunks_fn,
            [
                [0.0, 0.0, 0.0],
                [12288.0, 100.0, 30.0],
                [12288.0, 3400.0, 10.0],
                [49152.0, 1e100, 362.0],
                [-1e100, -1e100, 99.0],
                [8192.0, 1e-300, 20.0],
                [float("nan"), 2000.0, 25.0],
                [12288.0, float("inf"), 25.0],
            ],
            lower=0.0,
            upper=float(MAX_SLAB_CHUNKS),
        ),
        check_invariants.check_bounds_and_fuzz(
            _fuzz_online_ridge_m_fn,
            [
                [0.0, 0.0, 0.0],
                [6.0, 0.88, 0.82],
                [-50.0, -1e100, 1e100],
                [8.0, 1e-300, -1e-300],
                [6.0, float("nan"), 0.80],
                [6.0, 0.85, float("nan")],
                [float("nan"), 0.85, 0.80],
                [6.0, float("inf"), float("-inf")],
            ],
            lower=1.0,
            upper=4.0,
        ),
        check_invariants.check_bounds_and_fuzz(
            _fuzz_q24_40_rail_fn,
            [
                0.0,
                1e-300,
                -1e-300,
                1234.5678,
                -9.5e6,
                9.5e6,
                1e100,
                -1e100,
                float("nan"),
                float("inf"),
                float("-inf"),
            ],
            lower=-Q24_40_TERM_MAX_FLOAT,
            upper=Q24_40_TERM_MAX_FLOAT,
        ),
        # 5. KS-INV-MONO: Speculative latency decreasing in alpha, VRAM floor nondecreasing, W-TinyLFU admission monotone
        check_invariants.check_monotonicity(
            lambda a: _spec_latency_m4([a]),
            [0.0, 0.15, 0.35, 0.55, 0.75, 0.92],
            direction="strictly_decreasing",
        ),
        check_invariants.check_monotonicity(
            compute_free_vram_floor_mib,
            [0.0, 2048.0, 4096.0, 6400.0, 8192.0, 12288.0, 24576.0, 49152.0],
            direction="nondecreasing",
        ),
        check_invariants.check_monotonicity(
            lambda cf: float(wtinylfu_should_admit(int(cf), 3)),
            [0, 1, 2, 3, 4, 8, 16],
            direction="nondecreasing",
        ),
        # 6. KS-INV-CONSERVE: Q24.40 exact permutation invariance (including +-1e7/1e9 outliers!) + Dual-Slot DeltaNet
        check_invariants.check_conservation(
            _permute_expert_split_step,
            expert_vecs,
            _q24_40_split_sum_invariant,
            tol=0.0,
        ),
        check_invariants.check_conservation(
            _deltanet_dual_slot_step,
            deltanet_tau_cases,
            lambda st: st[:4],
            tol=0.0,
        ),
        # 7. KS-INV-SCALE: SI dimensional linear scaling of byte/BW roofline & dequantized inner product
        check_invariants.check_scaling_homogeneity(
            _roofline_transfer_and_gemv_linear,
            scale_pts,
            [0.25, 2.0, 16.0, 128.0],
            degree=1.0,
            tol=1e-9,
        ),
    ]


# ============================================================================
# 6. Phase 2 Rust Equivalence Golden Vectors (34 Deterministic Vectors)
# ============================================================================

def build_golden_vectors() -> list[dict[str, Any]]:
    """Generate 34 deterministic subsystem test vectors for Phase 2 Rust porting & check_equivalence.py."""
    vectors: list[dict[str, Any]] = []

    # Subsystem A (6 vectors): Proportional VRAM floor & 64 MiB global sub-arena chunks (28 VQFF slots/chunk)
    vram_cases = [
        ("vram_00_cpu_only_0gb", 0.0, 0.0, 0),
        ("vram_01_8gb_steady", 8192.0, 1240.0, 23),
        ("vram_02_12gb_steady_expand", 12288.0, 1820.0, 26),
        ("vram_03_12gb_spike_1.5gib_shrink", 12288.0, -80.0, 30),
        ("vram_04_24gb_workstation_expand", 24576.0, 3600.0, 215),
        ("vram_05_48gb_full_362chunk_slab", 49152.0, 18000.0, 360),
    ]
    for vid, vt, vf, cur_c in vram_cases:
        floor_m = compute_free_vram_floor_mib(vt)
        nxt_c, delta_c = plan_elastic_chunks(vt, vf, cur_c)
        s_hot = static_hot_experts_per_layer(vt)
        vectors.append({
            "id": vid,
            "subsystem": "clause8_elastic_vram_chunks",
            "input": {"vram_total_mib": vt, "vram_free_mib": vf, "current_chunks": cur_c},
            "output": {
                "free_floor_mib": floor_m,
                "next_chunks": nxt_c,
                "delta_chunks": delta_c,
                "global_vq_slots": chunks_to_global_vq_slots(nxt_c, s_hot),
                "static_hot_slots": NUM_LAYERS * s_hot,
            },
        })

    # Subsystem B (6 vectors): Global W-TinyLFU >>= 1 decay & single canonical wtinylfu_should_admit predicate
    wtlfu_cases = [
        ("wtlfu_00_dead_victim_zero_admit", [0, 1, 2, 7, 64, 255], 1, 0, True),
        ("wtlfu_01_repeat_cand2_evicts_aged_victim1", [1, 8, 12, 19], 2, 1, True),
        ("wtlfu_02_reject_one_hit_scan_vs_warm1", [2, 9, 14, 22], 1, 1, True),
        ("wtlfu_03_admit_strictly_greater", [4, 9, 14, 22], 5, 4, True),
        ("wtlfu_04_reject_equal_tie", [4, 9, 14, 22], 4, 4, True),
        ("wtlfu_05_empty_global_slot_immediate_admit", [10, 12], 1, 9, False),
    ]
    for vid, counters, cand_f, min_slot_f, full_flag in wtlfu_cases:
        decayed = [c >> 1 for c in counters]
        admit = (not full_flag) or wtinylfu_should_admit(cand_f, min_slot_f)
        vectors.append({
            "id": vid,
            "subsystem": "clause9_wtinylfu_decay_admission",
            "input": {
                "counters_before_shift": counters,
                "candidate_freq": cand_f,
                "min_victim_freq": min_slot_f,
                "cache_full": full_flag,
            },
            "output": {"counters_after_shift": decayed, "admit_candidate": admit},
        })

    # Subsystem C (6 vectors): Per-term +-2^19 clamped Q24.40 signed i64 associative cross-tier accumulation
    q24_cases = [
        ("q24_00_balanced_cancellation", [12.5, -8.25, 3.125], [-7.375, 0.5]),
        ("q24_01_reordered_same_set_0_slot", [], [12.5, -8.25, 3.125, -7.375, 0.5]),
        ("q24_02_reordered_same_set_full_gpu", [0.5, -7.375, 3.125, -8.25, 12.5], []),
        ("q24_03_nine_experts_normal_swiglu", [1.375, -0.625, 4.25, -2.125, 0.875], [-1.5, 0.25, -0.375, 2.0]),
        ("q24_04_mixed_extreme_outliers_split_a", [1e7, 1e7, -1e7], [1e9, -1e9, 25.0]),
        ("q24_05_mixed_extreme_outliers_split_b", [-1e9, 25.0, 1e7, -1e7], [1e9, 1e7]),
    ]
    for vid, g_list, c_list in q24_cases:
        f32_out, i64_out, clamp_cnt = q24_40_cross_tier_reduce(g_list, c_list)
        vectors.append({
            "id": vid,
            "subsystem": "clause9_q24_40_associative_accum",
            "input": {"gpu_contribs": g_list, "cpu_contribs": c_list},
            "output": {"merged_q24_40_i64": i64_out, "merged_f32": f32_out, "clamped_terms": clamp_cnt},
        })
    # Verify outlier splits A and B are bit-exact in golden vectors
    assert vectors[-2]["output"] == vectors[-1]["output"] and vectors[-1]["output"]["clamped_terms"] == 5

    # Subsystem D (10 vectors): Causal Online Ridge M_t gate including fail-closed NaN/Inf & 2-streak backoff
    ridge_cases = [
        ("ridge_00_short_suffix_clamp_m1", 1, 3, 0.80, 0.80, False, STEP_WCET_MS, 0),
        ("ridge_01_vram_pressure_fail_closed_m1", 6, 3, 0.90, 0.78, True, STEP_WCET_MS, 0),
        ("ridge_02_high_conf_code_select_m4", 7, 3, 0.88, 0.75, False, STEP_WCET_MS, 0),
        ("ridge_03_single_draft_avail_m2", 6, 1, 0.86, 0.75, False, STEP_WCET_MS, 0),
        ("ridge_04_low_ema_prose_clamp_m1", 2, 3, 0.08, 0.73, False, STEP_WCET_MS, 0),
        ("ridge_05_nan_margin_fail_closed_m1", 6, 3, float("nan"), 0.80, False, STEP_WCET_MS, 0),
        ("ridge_06_nan_hgpu_fail_closed_m1", 6, 3, 0.88, float("nan"), False, STEP_WCET_MS, 0),
        ("ridge_07_pos_inf_margin_fail_closed_m1", 7, 3, float("inf"), 0.82, False, STEP_WCET_MS, 0),
        ("ridge_08_neg_inf_hgpu_fail_closed_m1", 7, 3, 0.85, float("-inf"), False, STEP_WCET_MS, 0),
        ("ridge_09_two_streak_zero_backoff_fail_closed_m1", 6, 3, 0.85, 0.78, False, STEP_WCET_MS, 2),
    ]
    for vid, s_len, avail, margin, h_g, v_press, wcet, zero_streak in ridge_cases:
        rg = CausalOnlineRidgeGate(quantize_f32=True)
        if "low_ema" in vid:
            rg.alpha_ema = probe_gate.quantize_float32(0.02)
            rg.w = [probe_gate.quantize_float32(v) for v in [0.0, 0.08, 0.05, 0.02, 0.0]]
        rg.consec_zero_accept = zero_streak
        m_sel, a_hat, _ = rg.select_m(s_len, avail, margin, h_g, vram_pressure=v_press, step_wcet_ms=wcet)
        vectors.append({
            "id": vid,
            "subsystem": "clause10_online_ridge_m_gate",
            "input": {
                "suffix_len": s_len,
                "avail_drafts": avail,
                "top1_margin": probe_gate._json_safe(margin),
                "h_gpu": probe_gate._json_safe(h_g),
                "vram_pressure": v_press,
                "step_wcet_ms": wcet,
                "consec_zero_accept": zero_streak,
            },
            "output": {"selected_m": m_sel, "predicted_alpha": a_hat},
        })

    # Fix B2 assertion: EVERY *fail_closed_m1* golden vector MUST output selected_m == 1
    fail_closed_vecs = [v for v in vectors if "fail_closed_m1" in v["id"]]
    assert len(fail_closed_vecs) == 6
    for fv in fail_closed_vecs:
        assert fv["output"]["selected_m"] == 1, f"Fail-closed golden vector {fv['id']} selected {fv['output']}"

    # Subsystem E (6 vectors): Dual-Slot DeltaNet zero-copy commit/rollback & state conservation
    d_steps = [
        ((0.5, -0.25), (0.75, -0.5), 0.4, 0.9),
        ((-0.5, 0.5), (-0.25, 0.75), 0.5, 0.88),
        ((0.25, 0.5), (0.5, 0.5), 0.45, 0.92),
        ((-0.75, -0.25), (0.25, -0.5), 0.35, 0.91),
    ]
    d_cases = [
        ("deltanet_00_m1_direct", d_steps[:1], 1),
        ("deltanet_01_m2_reject_noop", d_steps[:2], 1),
        ("deltanet_02_m2_accept_swap", d_steps[:2], 2),
        ("deltanet_03_m4_reject_all_noop", d_steps, 1),
        ("deltanet_04_m4_partial_tau2_commit", d_steps, 2),
        ("deltanet_05_m4_accept_all_swap", d_steps, 4),
    ]
    init_s = [0.5, -0.25, 0.75, 0.125]
    for vid, st_slice, tau in d_cases:
        committed, slot_idx, tag = dual_slot_deltanet_verify_and_commit(init_s, st_slice, tau)
        vectors.append({
            "id": vid,
            "subsystem": "clause10_dual_slot_deltanet_rollback",
            "input": {"init_state": init_s, "m_width": len(st_slice), "accepted_tau": tau},
            "output": {"committed_state": committed, "active_slot_idx": slot_idx, "action": tag},
        })

    return vectors


# ============================================================================
# 7. Full Multi-Seed Probe Execution, Adversarial Self-Checks & JSON Emission
# ============================================================================

def run_probe() -> dict[str, Any]:
    # --- Primary 16 Paired Seeds (0..15) on daehan-4070s 12 GiB Mixed 3-Phase ---
    cases = [
        generate_workload_case(seed, regime="mixed_3phase", vram_total_mib=12288.0)
        for seed in range(N_SEEDS)
    ]

    legacy_runs = [simulate_arm(c, "Legacy_65209b9") for c in cases]
    b0_runs = [simulate_arm(c, "B0") for c in cases]
    c1_runs = [simulate_arm(c, "C1") for c in cases]
    c2_runs = [simulate_arm(c, "C2", quantize_f32=False) for c in cases]
    c2_quant_runs = [simulate_arm(c, "C2", quantize_f32=True) for c in cases]
    c2_fixed_m4_runs = [simulate_arm(c, "C2_fixed_M4") for c in cases]

    # Verify 100% lossless greedy token identity across all arms and all 16 seeds
    token_divergences = 0
    for r_b0, r_c1, r_c2, r_c2q in zip(b0_runs, c1_runs, c2_runs, c2_quant_runs):
        if not (
            r_b0["emitted_tokens"] == r_c1["emitted_tokens"]
            and r_c1["emitted_tokens"] == r_c2["emitted_tokens"]
            and r_c2["emitted_tokens"] == r_c2q["emitted_tokens"]
        ):
            token_divergences += 1
    assert token_divergences == 0, f"Detected {token_divergences} lossless token parity mismatches!"

    q24_report = verify_q24_40_vs_f32_determinism(n_trials=64)
    assert q24_report["q24_40_max_i64_lsb_drift"] == 0
    assert q24_report["q24_40_outlier_max_i64_lsb_drift"] == 0
    assert q24_report["q24_40_max_f32_drift"] == 0.0

    # --- Held-Out Unseen Seeds Self-Verification (Seeds 100..107 on 12 GiB Mixed 3-Phase) ---
    heldout_cases = [
        generate_workload_case(100 + s, regime="mixed_3phase", vram_total_mib=12288.0)
        for s in range(8)
    ]
    ho_b0 = [simulate_arm(c, "B0") for c in heldout_cases]
    ho_c1 = [simulate_arm(c, "C1") for c in heldout_cases]
    ho_c2 = [simulate_arm(c, "C2", quantize_f32=True) for c in heldout_cases]
    ho_b0_mean = sum(r["ms_per_accepted_token"] for r in ho_b0) / len(ho_b0)
    ho_c1_mean = sum(r["ms_per_accepted_token"] for r in ho_c1) / len(ho_c1)
    ho_c2_mean = sum(r["ms_per_accepted_token"] for r in ho_c2) / len(ho_c2)
    assert ho_c2_mean <= 11.111111, f"Held-out 100..107 C2 missed 90 tok/s SLA: {ho_c2_mean:.3f} ms/tok"
    assert sum(r["oom_events"] for r in ho_c2) == 0
    assert all(rb["emitted_tokens"] == rc["emitted_tokens"] for rb, rc in zip(ho_b0, ho_c2))

    # --- 4 Mandatory Stress Regimes ---
    # Stress 1: Sudden external desktop Wayland/browser +1.5 GiB VRAM spike + oscillation
    spike_cases = [
        generate_workload_case(150 + s, regime="vram_spike_1.5gib", vram_total_mib=12288.0)
        for s in range(10)
    ]
    spike_legacy = [simulate_arm(c, "Legacy_65209b9") for c in spike_cases]
    spike_b0 = [simulate_arm(c, "B0") for c in spike_cases]
    spike_c1 = [simulate_arm(c, "C1") for c in spike_cases]
    spike_c2 = [simulate_arm(c, "C2", quantize_f32=True) for c in spike_cases]
    assert sum(r["oom_events"] for r in spike_legacy) > 0, "Expected Legacy_65209b9 OOM under +1.5 GiB spike"
    assert sum(r["oom_events"] for r in spike_b0) == 0
    assert sum(r["oom_events"] for r in spike_c1) == 0
    assert sum(r["oom_events"] for r in spike_c2) == 0

    # Stress 2: Rapid 3-topic working-set shifts (Code -> Korean Prose -> GUI <tool_call>)
    shift_cases = [
        generate_workload_case(200 + s, regime="rapid_3topic_shift", vram_total_mib=12288.0)
        for s in range(10)
    ]
    shift_undecayed = [simulate_arm(c, "B0_undecayed_lfu") for c in shift_cases]
    shift_b0 = [simulate_arm(c, "B0") for c in shift_cases]
    shift_c1 = [simulate_arm(c, "C1") for c in shift_cases]
    shift_c2 = [simulate_arm(c, "C2", quantize_f32=True) for c in shift_cases]

    hit_undec = sum(r["gpu_hit_rate"] for r in shift_undecayed) / len(shift_undecayed)
    hit_lru = sum(r["gpu_hit_rate"] for r in shift_b0) / len(shift_b0)
    hit_c1 = sum(r["gpu_hit_rate"] for r in shift_c1) / len(shift_c1)
    hit_c2 = sum(r["gpu_hit_rate"] for r in shift_c2) / len(shift_c2)
    post_undec = sum(r["post_shift_gpu_hit_rate"] for r in shift_undecayed) / len(shift_undecayed)
    post_lru = sum(r["post_shift_gpu_hit_rate"] for r in shift_b0) / len(shift_b0)
    post_c1 = sum(r["post_shift_gpu_hit_rate"] for r in shift_c1) / len(shift_c1)
    post_c2 = sum(r["post_shift_gpu_hit_rate"] for r in shift_c2) / len(shift_c2)

    # Fix B3 & N1 strict assertions: W-TinyLFU (C1 & C2) beats BOTH undecayed LFU and LRU overall AND post-shift!
    assert hit_c1 > hit_undec and hit_c1 > hit_lru, (
        f"W-TinyLFU C1 overall hit {hit_c1:.4f} did not beat LFU {hit_undec:.4f} & LRU {hit_lru:.4f}"
    )
    assert hit_c2 > hit_undec and hit_c2 > hit_lru, (
        f"W-TinyLFU C2 overall hit {hit_c2:.4f} did not beat LFU {hit_undec:.4f} & LRU {hit_lru:.4f}"
    )
    assert post_c1 > post_undec and post_c1 > post_lru, (
        f"W-TinyLFU C1 post-shift hit {post_c1:.4f} did not beat LFU {post_undec:.4f} & LRU {post_lru:.4f}"
    )
    assert post_c2 > post_undec and post_c2 > post_lru, (
        f"W-TinyLFU C2 post-shift hit {post_c2:.4f} did not beat LFU {post_undec:.4f} & LRU {post_lru:.4f}"
    )

    # Stress 3: Repeating-2-Gram Korean Prose (L_suffix >= 2 triggers genuine drafts with alpha == 0.0!)
    prose_cases = [
        generate_workload_case(300 + s, regime="alpha_zero_prose", vram_total_mib=12288.0)
        for s in range(10)
    ]
    prose_legacy = [simulate_arm(c, "Legacy_65209b9") for c in prose_cases]
    prose_b0 = [simulate_arm(c, "B0") for c in prose_cases]
    prose_c1 = [simulate_arm(c, "C1") for c in prose_cases]
    prose_c2 = [simulate_arm(c, "C2", quantize_f32=True) for c in prose_cases]
    prose_fixed_m4 = [simulate_arm(c, "C2_fixed_M4") for c in prose_cases]

    prose_legacy_mean = sum(r["ms_per_accepted_token"] for r in prose_legacy) / len(prose_legacy)
    prose_b0_mean = sum(r["ms_per_accepted_token"] for r in prose_b0) / len(prose_b0)
    prose_c1_mean = sum(r["ms_per_accepted_token"] for r in prose_c1) / len(prose_c1)
    prose_c2_mean = sum(r["ms_per_accepted_token"] for r in prose_c2) / len(prose_c2)
    prose_m4_mean = sum(r["ms_per_accepted_token"] for r in prose_fixed_m4) / len(prose_fixed_m4)
    prose_suffix_ge2_frac = sum(r["suffix_ge2_steps"] for r in prose_c2) / float(
        sum(r["total_steps"] for r in prose_c2)
    )
    prose_overhead_vs_c1 = (prose_c2_mean - prose_c1_mean) / prose_c1_mean

    # Fix M2 assertions: genuine repeating-2gram stress (>=25% steps have L_suffix>=2) + <=2% overhead + <=2 cliff steps
    assert prose_suffix_ge2_frac >= 0.25, f"alpha_zero_prose L_suffix>=2 rate too low: {prose_suffix_ge2_frac:.3f}"
    assert prose_overhead_vs_c1 <= 0.02, f"C2 alpha_zero_prose overhead {prose_overhead_vs_c1:.4f} > 2.0%"

    cliff_cases = [
        generate_workload_case(350 + s, regime="code_to_prose_cliff", vram_total_mib=12288.0)
        for s in range(8)
    ]
    cliff_c2 = [simulate_arm(c, "C2", quantize_f32=True) for c in cliff_cases]
    max_cliff_wasted_steps = max(r["post_cliff_spec_steps"] for r in cliff_c2)
    assert max_cliff_wasted_steps <= 2, (
        f"Code->Prose 12GB cliff took {max_cliff_wasted_steps} M>1 steps (> 2-step backoff limit)!"
    )

    # Pure 48GB (100% cache hit) cliff isolates Online Ridge + 2-streak backoff without cache WCET masking
    cliff48_cases = [
        generate_workload_case(350 + s, regime="code_to_prose_cliff", vram_total_mib=49152.0)
        for s in range(8)
    ]
    cliff48_c2 = [simulate_arm(c, "C2", quantize_f32=True) for c in cliff48_cases]
    max_cliff48_wasted_steps = max(r["post_cliff_spec_steps"] for r in cliff48_c2)
    assert 1 <= max_cliff48_wasted_steps <= 2, (
        f"Code->Prose 48GB pure-Ridge cliff took {max_cliff48_wasted_steps} M>1 steps (expected 1..2)!"
    )

    # Stress 4: Universal 0..48 GB multi-host sweep & Strict Monotonicity Verification (0 > 8 > 12 > 24 > 48 GB)
    # Full 5-tier grid evaluated on identical paired workload seeds so physical VRAM monotonicity is isolated cleanly
    monotonic_grid_mib = [0.0, 8192.0, 12288.0, 24576.0, 49152.0]
    mono_b0_by_host: list[float] = []
    mono_c1_by_host: list[float] = []
    mono_c2_by_host: list[float] = []
    per_host_breakdown: dict[str, Any] = {}

    stress_mh_b0_scores: list[float] = []
    stress_mh_c2_scores: list[float] = []

    for v_mib in monotonic_grid_mib:
        tier_cases = [
            generate_workload_case(400 + s, regime="mixed_3phase", vram_total_mib=v_mib)
            for s in range(4)
        ]
        t_b0 = [simulate_arm(c, "B0") for c in tier_cases]
        t_c1 = [simulate_arm(c, "C1") for c in tier_cases]
        t_c2 = [simulate_arm(c, "C2", quantize_f32=True) for c in tier_cases]

        m_b0 = sum(r["ms_per_accepted_token"] for r in t_b0) / len(t_b0)
        m_c1 = sum(r["ms_per_accepted_token"] for r in t_c1) / len(t_c1)
        m_c2 = sum(r["ms_per_accepted_token"] for r in t_c2) / len(t_c2)
        mono_b0_by_host.append(m_b0)
        mono_c1_by_host.append(m_c1)
        mono_c2_by_host.append(m_c2)

        if v_mib != 12288.0:
            stress_mh_b0_scores.extend(r["ms_per_accepted_token"] for r in t_b0)
            stress_mh_c2_scores.extend(r["ms_per_accepted_token"] for r in t_c2)

        label = f"{int(v_mib // 1024)}GB"
        per_host_breakdown[label] = {
            "vram_total_mib": v_mib,
            "free_floor_mib": compute_free_vram_floor_mib(v_mib),
            "active_chunks_end": t_c2[0]["active_chunks_end"],
            "resident_gpu_experts": t_c2[0]["resident_gpu_experts_end"],
            "resident_fraction_of_10240": t_c2[0]["resident_gpu_experts_end"] / float(TOTAL_ROUTED_EXPERTS),
            "B0_ms_per_tok": m_b0,
            "B0_tok_per_s": 1000.0 / m_b0,
            "C1_ms_per_tok": m_c1,
            "C1_tok_per_s": 1000.0 / m_c1,
            "C2_ms_per_tok": m_c2,
            "C2_tok_per_s": 1000.0 / m_c2,
            "C2_gpu_hit_rate": sum(r["gpu_hit_rate"] for r in t_c2) / len(t_c2),
            "C2_oom_events": sum(r["oom_events"] for r in t_c2),
        }

    # Fix B1 strict monotonicity & physical bound assertions across 0 GB > 8 GB > 12 GB > 24 GB > 48 GB
    assert mono_b0_by_host[0] > 37.0 and mono_c1_by_host[0] > 37.0, "0 GB M=1 violated 37.0 ms DDR4 peak lower bound"
    assert mono_c2_by_host[0] > 16.5, "0 GB M=4 C2 violated 16.5 ms DDR4 peak lower bound"
    assert abs(per_host_breakdown["48GB"]["C2_gpu_hit_rate"] - 1.0) < 1e-12, "48 GB must hold 100.0% of 10,240 experts"
    for arm_name, seq in (("B0", mono_b0_by_host), ("C1", mono_c1_by_host), ("C2", mono_c2_by_host)):
        for i in range(len(seq) - 1):
            assert seq[i] > seq[i + 1], (
                f"Non-monotonic VRAM scaling in {arm_name} between {monotonic_grid_mib[i]} and "
                f"{monotonic_grid_mib[i + 1]} MiB: {seq}"
            )

    stress_cases = [
        {
            "name": "desktop_vram_spike_1.5gib",
            "baseline": [r["ms_per_accepted_token"] for r in spike_b0],
            "candidate": [r["ms_per_accepted_token"] for r in spike_c2],
        },
        {
            "name": "three_topic_shift_code_kr_gui",
            "baseline": [r["ms_per_accepted_token"] for r in shift_b0],
            "candidate": [r["ms_per_accepted_token"] for r in shift_c2],
        },
        {
            "name": "alpha_zero_high_entropy_prose",
            "baseline": [r["ms_per_accepted_token"] for r in prose_b0],
            "candidate": [r["ms_per_accepted_token"] for r in prose_c2],
        },
        {
            "name": "multi_host_8gb_24gb_48gb_sweep",
            "baseline": stress_mh_b0_scores,
            "candidate": stress_mh_c2_scores,
        },
    ]

    def _summarize_arm(runs: list[dict[str, Any]]) -> dict[str, Any]:
        ms_list = [r["ms_per_accepted_token"] for r in runs]
        p99_list = [r["p99_step_ms"] for r in runs]
        mean_ms = sum(ms_list) / len(ms_list)
        p99_mean = sum(p99_list) / len(p99_list)
        p99_of_seed_p99 = probe_gate._percentile(sorted(p99_list), 0.99)
        hit_mean = sum(r["gpu_hit_rate"] for r in runs) / len(runs)
        static_hit_mean = sum(r["static_hot_base_hit_rate"] for r in runs) / len(runs)
        oom_sum = sum(r["oom_events"] for r in runs)
        m_totals = {
            "M1": sum(r["m_hist"][1] for r in runs),
            "M2": sum(r["m_hist"][2] for r in runs),
            "M4": sum(r["m_hist"][4] for r in runs),
        }
        return {
            "mean_ms_per_tok": mean_ms,
            "mean_tok_per_s": 1000.0 / mean_ms,
            "mean_p99_step_ms": p99_mean,
            "p99_of_seed_p99_step_ms": p99_of_seed_p99,
            "mean_gpu_hit_rate": hit_mean,
            "static_hot_base_hit_rate": static_hit_mean,
            "active_chunks_end": runs[0]["active_chunks_end"],
            "resident_gpu_experts_end": runs[0]["resident_gpu_experts_end"],
            "total_oom_events": oom_sum,
            "m_step_counts": m_totals,
        }

    b0_sum = _summarize_arm(b0_runs)
    c1_sum = _summarize_arm(c1_runs)
    c2_sum = _summarize_arm(c2_runs)

    general_90tps_summary = {
        "primary_metric": "ms_per_accepted_token",
        "target_sla_ms_per_tok": 11.111111,
        "target_sla_tok_per_s": 90.0,
        "physical_constants": {
            "vq_expert_bytes": VQ_EXPERT_BYTES,
            "full_10240_cold_table_bytes": FULL_COLD_TABLE_BYTES,
            "chunk_mib": CHUNK_MIB,
            "slots_per_chunk_global": SLOTS_PER_CHUNK_GLOBAL,
            "max_slab_chunks": MAX_SLAB_CHUNKS,
            "step_wcet_ms": STEP_WCET_MS,
            "q24_40_term_max_float": Q24_40_TERM_MAX_FLOAT,
            "q24_40_max_terms": Q24_40_MAX_TERMS,
        },
        "arms_16seed_12gb_mixed": {
            "Legacy_65209b9": _summarize_arm(legacy_runs),
            "B0_equal_budget_elastic_lru_m1": b0_sum,
            "C1_fused2d_wtinylfu_q24_40_m1": c1_sum,
            "C2_fused2d_wtinylfu_q24_40_online_ridge_m1_4": c2_sum,
            "C2_quantized_q24_40_f32": _summarize_arm(c2_quant_runs),
            "C2_fixed_M4_ungated_ablation": _summarize_arm(c2_fixed_m4_runs),
        },
        "tail_p99_ratios_vs_B0": {
            "C1_mean_p99_ratio": c1_sum["mean_p99_step_ms"] / b0_sum["mean_p99_step_ms"],
            "C1_gate_p99_of_p99_ratio": c1_sum["p99_of_seed_p99_step_ms"] / b0_sum["p99_of_seed_p99_step_ms"],
            "C2_mean_p99_ratio": c2_sum["mean_p99_step_ms"] / b0_sum["mean_p99_step_ms"],
            "C2_gate_p99_of_p99_ratio": c2_sum["p99_of_seed_p99_step_ms"] / b0_sum["p99_of_seed_p99_step_ms"],
        },
        "heldout_seeds_100_107_12gb_mixed": {
            "B0_ms_per_tok": ho_b0_mean,
            "B0_tok_per_s": 1000.0 / ho_b0_mean,
            "C1_ms_per_tok": ho_c1_mean,
            "C1_tok_per_s": 1000.0 / ho_c1_mean,
            "C2_ms_per_tok": ho_c2_mean,
            "C2_tok_per_s": 1000.0 / ho_c2_mean,
            "C2_rel_improvement_vs_B0": (ho_b0_mean - ho_c2_mean) / ho_b0_mean,
            "C2_oom_events": sum(r["oom_events"] for r in ho_c2),
        },
        "stress_diagnostics": {
            "desktop_vram_spike_1.5gib": {
                "Legacy_65209b9_oom_events": sum(r["oom_events"] for r in spike_legacy),
                "B0_oom_events": sum(r["oom_events"] for r in spike_b0),
                "C1_oom_events": sum(r["oom_events"] for r in spike_c1),
                "C2_oom_events": sum(r["oom_events"] for r in spike_c2),
                "C2_chunk_resizes": sum(r["chunk_resizes"] for r in spike_c2),
                "daehan_4070s_12gb_floor_mib": compute_free_vram_floor_mib(12288.0),
            },
            "three_topic_shift_code_kr_gui": {
                "EqualBudget_undecayed_lfu_hit_rate": hit_undec,
                "EqualBudget_undecayed_lfu_post_shift_hit_rate": post_undec,
                "B0_lru_hit_rate": hit_lru,
                "B0_lru_post_shift_hit_rate": post_lru,
                "C1_wtinylfu_hit_rate": hit_c1,
                "C1_wtinylfu_post_shift_hit_rate": post_c1,
                "C2_wtinylfu_hit_rate": hit_c2,
                "C2_wtinylfu_post_shift_hit_rate": post_c2,
            },
            "alpha_zero_high_entropy_prose": {
                "Legacy_65209b9_ms_per_tok": prose_legacy_mean,
                "Legacy_65209b9_tok_per_s": 1000.0 / prose_legacy_mean,
                "B0_ms_per_tok": prose_b0_mean,
                "B0_tok_per_s": 1000.0 / prose_b0_mean,
                "C1_ms_per_tok": prose_c1_mean,
                "C1_tok_per_s": 1000.0 / prose_c1_mean,
                "C2_ms_per_tok": prose_c2_mean,
                "C2_tok_per_s": 1000.0 / prose_c2_mean,
                "C2_overhead_vs_C1_rel": prose_overhead_vs_c1,
                "C2_fixed_M4_ms_per_tok": prose_m4_mean,
                "C2_fixed_M4_tok_per_s": 1000.0 / prose_m4_mean,
                "C2_fixed_M4_inversion_vs_C1_rel": (prose_m4_mean - prose_c1_mean) / prose_c1_mean,
                "repeating_2gram_suffix_ge2_step_fraction": prose_suffix_ge2_frac,
                "code_to_prose_cliff_12gb_max_spec_steps": max_cliff_wasted_steps,
                "code_to_prose_cliff_48gb_max_spec_steps": max_cliff48_wasted_steps,
                "code_to_prose_cliff_max_spec_steps": max(max_cliff_wasted_steps, max_cliff48_wasted_steps),
                "C2_m_step_counts": {
                    "M1": sum(r["m_hist"][1] for r in prose_c2),
                    "M2": sum(r["m_hist"][2] for r in prose_c2),
                    "M4": sum(r["m_hist"][4] for r in prose_c2),
                },
            },
            "multi_host_sweep": per_host_breakdown,
        },
        "determinism_and_parity": {
            "greedy_token_divergences_vs_m1": token_divergences,
            **q24_report,
        },
    }

    results_payload: dict[str, Any] = {
        "higher_is_better": False,
        "min_seeds": N_SEEDS,
        "min_improvement_rel": 0.25,
        "require_wilcoxon": True,
        "wilcoxon_alpha": 0.05,
        "baseline_scores": [r["ms_per_accepted_token"] for r in b0_runs],
        "candidate_scores": [r["ms_per_accepted_token"] for r in c2_runs],
        "baseline_latency_ms": [r["p50_step_ms"] for r in b0_runs],
        "candidate_latency_ms": [r["p50_step_ms"] for r in c2_runs],
        "max_latency_ratio": 1.10,
        "baseline_p99_ms": [r["p99_step_ms"] for r in b0_runs],
        "candidate_p99_ms": [r["p99_step_ms"] for r in c2_runs],
        "max_p99_ratio": 1.20,
        "baseline_mem_kb": b0_runs[0]["mem_kib"],
        "candidate_mem_kb": c2_runs[0]["mem_kib"],
        "max_mem_ratio": 1.15,
        "quantized_scores": [r["ms_per_accepted_token"] for r in c2_quant_runs],
        "max_quant_drop_rel": 0.02,
        "stress_cases": stress_cases,
        "stress_max_drop_rel": 0.0,
        "general_90tps_summary": general_90tps_summary,
    }

    results_path = WORKSPACE_DIR / "results.json"
    results_path.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")

    # Write golden_vectors.jsonl (34 deterministic subsystem vectors for Phase 2 Rust porting)
    vectors = build_golden_vectors()
    gv_path = WORKSPACE_DIR / "golden_vectors.jsonl"
    gv_path.write_text("\n".join(json.dumps(v) for v in vectors) + "\n", encoding="utf-8")

    # Write golden.jsonl (16 seed end-to-end equivalence records)
    golden_path = WORKSPACE_DIR / "golden.jsonl"
    golden_lines = []
    for r_c2 in c2_quant_runs:
        golden_lines.append(
            json.dumps(
                {
                    "id": f"seed_{r_c2['seed']}",
                    "input": {"seed": r_c2["seed"], "vram_total_mib": 12288.0, "tokens": r_c2["total_tokens"]},
                    "output": {
                        "ms_per_accepted_token": r_c2["ms_per_accepted_token"],
                        "tok_per_s": r_c2["tok_per_s"],
                        "oom_events": r_c2["oom_events"],
                        "first_16_tokens": r_c2["emitted_tokens"][:16],
                    },
                    "latency_ms": r_c2["p50_step_ms"],
                }
            )
        )
    golden_path.write_text("\n".join(golden_lines) + "\n", encoding="utf-8")

    gate_res = probe_gate.evaluate_gate(
        baseline_scores=results_payload["baseline_scores"],
        candidate_scores=results_payload["candidate_scores"],
        higher_is_better=results_payload["higher_is_better"],
        min_seeds=results_payload["min_seeds"],
        min_improvement_rel=results_payload["min_improvement_rel"],
        require_wilcoxon=results_payload["require_wilcoxon"],
        wilcoxon_alpha=results_payload["wilcoxon_alpha"],
        baseline_latency_ms=results_payload["baseline_latency_ms"],
        candidate_latency_ms=results_payload["candidate_latency_ms"],
        max_latency_ratio=results_payload["max_latency_ratio"],
        baseline_p99_ms=results_payload["baseline_p99_ms"],
        candidate_p99_ms=results_payload["candidate_p99_ms"],
        max_p99_ratio=results_payload["max_p99_ratio"],
        baseline_mem_kb=results_payload["baseline_mem_kb"],
        candidate_mem_kb=results_payload["candidate_mem_kb"],
        max_mem_ratio=results_payload["max_mem_ratio"],
        quantized_scores=results_payload["quantized_scores"],
        max_quant_drop_rel=results_payload["max_quant_drop_rel"],
        stress_cases=results_payload["stress_cases"],
        stress_max_drop_rel=results_payload["stress_max_drop_rel"],
    )
    inv_res = check_invariants.run_invariant_suite(get_invariants())
    return {"gate": gate_res, "invariants": inv_res, "summary": general_90tps_summary}


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    outcome = run_probe()
    print(outcome["gate"]["markdown"])
    print()
    print(outcome["invariants"]["markdown"])
    s = outcome["summary"]
    arms = s["arms_16seed_12gb_mixed"]
    print("\n### Candidate & Ablation Summary (16 Seeds, daehan-4070s 12 GiB Mixed 3-Phase, VQFF=2,371,840 B)")
    for name, st in arms.items():
        print(
            f"- {name}: {st['mean_ms_per_tok']:.3f} ms/tok ({st['mean_tok_per_s']:.2f} tok/s), "
            f"hit={st['mean_gpu_hit_rate']*100:.2f}% (static_hot={st['static_hot_base_hit_rate']*100:.2f}%), "
            f"p99_step(mean)={st['mean_p99_step_ms']:.2f} ms [p99_of_p99={st['p99_of_seed_p99_step_ms']:.2f} ms], "
            f"OOM={st['total_oom_events']}, M={st['m_step_counts']}"
        )
    ho = s["heldout_seeds_100_107_12gb_mixed"]
    print(
        f"- Held-out unseen seeds 100..107: B0={ho['B0_ms_per_tok']:.3f} ms/tok -> "
        f"C1={ho['C1_ms_per_tok']:.3f} ms/tok -> C2={ho['C2_ms_per_tok']:.3f} ms/tok "
        f"({ho['C2_tok_per_s']:.2f} tok/s, {ho['C2_rel_improvement_vs_B0']*100:+.2f}%, OOM={ho['C2_oom_events']})"
    )
    ts = s["stress_diagnostics"]["three_topic_shift_code_kr_gui"]
    print(
        f"- 3-Topic Shift Hit Rates (overall / post-shift): "
        f"UndecayedLFU={ts['EqualBudget_undecayed_lfu_hit_rate']*100:.2f}%/{ts['EqualBudget_undecayed_lfu_post_shift_hit_rate']*100:.2f}%, "
        f"B0_LRU={ts['B0_lru_hit_rate']*100:.2f}%/{ts['B0_lru_post_shift_hit_rate']*100:.2f}%, "
        f"C1_WTinyLFU={ts['C1_wtinylfu_hit_rate']*100:.2f}%/{ts['C1_wtinylfu_post_shift_hit_rate']*100:.2f}%, "
        f"C2_WTinyLFU={ts['C2_wtinylfu_hit_rate']*100:.2f}%/{ts['C2_wtinylfu_post_shift_hit_rate']*100:.2f}%"
    )
    az = s["stress_diagnostics"]["alpha_zero_high_entropy_prose"]
    print(
        f"- Repeating-2gram alpha=0 Prose: L_suffix>=2={az['repeating_2gram_suffix_ge2_step_fraction']*100:.1f}%, "
        f"C1={az['C1_ms_per_tok']:.3f} ms/tok ({az['C1_tok_per_s']:.2f} tok/s), "
        f"C2={az['C2_ms_per_tok']:.3f} ms/tok ({az['C2_tok_per_s']:.2f} tok/s, overhead={az['C2_overhead_vs_C1_rel']*100:+.2f}%), "
        f"C2_fixed_M4={az['C2_fixed_M4_ms_per_tok']:.3f} ms/tok (inversion={az['C2_fixed_M4_inversion_vs_C1_rel']*100:+.2f}%), "
        f"cliff_max_steps(12GB/48GB)={az['code_to_prose_cliff_12gb_max_spec_steps']}/{az['code_to_prose_cliff_48gb_max_spec_steps']}"
    )
    mh = s["stress_diagnostics"]["multi_host_sweep"]
    print("- 0..48 GB Monotonic Sweep (B0 / C1 / C2 ms/tok):")
    for h_lbl in ("0GB", "8GB", "12GB", "24GB", "48GB"):
        row = mh[h_lbl]
        print(
            f"  * {h_lbl} (chunks={row['active_chunks_end']}, resident={row['resident_gpu_experts']}/10240, "
            f"hit={row['C2_gpu_hit_rate']*100:.2f}%): B0={row['B0_ms_per_tok']:.3f} | "
            f"C1={row['C1_ms_per_tok']:.3f} | C2={row['C2_ms_per_tok']:.3f} ({row['C2_tok_per_s']:.2f} tok/s)"
        )
    passed = outcome["gate"]["verdict"] == "PASS" and outcome["invariants"]["verdict"] == "PASS"
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
