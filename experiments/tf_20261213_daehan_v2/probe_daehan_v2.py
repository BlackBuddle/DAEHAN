#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Reproducible /theory-forge (invent) E2 verification probe for DAEHAN v2.

Max-1 Refinement (post Wave-2 adversarial audit):
  - Enforces strict speculative bound tau(K, alpha) = sum_{i=0}^{K-1} alpha^i <= K.
  - Decouples ternary weight LUT acceleration (linear FFN/proj only) from INT8xINT8 attention.
  - Eliminates L3 spillover triple-counting; enforces byte conservation across L3/HugePage/cold DRAM.
  - Evaluates fair strong MoE baseline B1 (contiguous MoE, AVX2 220 GOPS, 100% session prefix).
  - Exact 4-point argmax for discrete K* in {1..4}, M/M/1/PS p99 tail latency (ln(100) quantile),
    closed SafeExecSpec + HMAC-SHA256 Prop 4 model, and tie-free golden vectors.

Emits next to this script:
  - results.json          (validated by probe_gate.py --input results.json)
  - golden_vectors.jsonl  (32 deterministic vectors for Rust check_equivalence.py)
Exposes get_invariants() for check_invariants.py --module probe_daehan_v2.py.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any, NamedTuple

WORKSPACE_DIR = Path(__file__).resolve().parent
_ENV_SCRIPTS = os.environ.get("THEORY_FORGE_SCRIPTS", "").strip()
_DEFAULT_SCRIPTS = (
    Path.home()
    / ".gemini"
    / "config"
    / "plugins"
    / "migrated-settings"
    / "skills"
    / "theory-forge"
    / "scripts"
)
SCRIPTS_DIR = Path(_ENV_SCRIPTS) if _ENV_SCRIPTS else _DEFAULT_SCRIPTS
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import check_invariants  # noqa: E402
import probe_gate  # noqa: E402

GOAL = (
    "Unified Prefill+KV-Prefix+L3-Spillover Roofline, Ridge Speculative Control, "
    "PSI Tail-Latency Bound, and CFG-Transactional Rollback for Zero-VRAM AI-Native Linux OS"
)
N_SEEDS = 16
STEPS_PER_SEED = 48

# Multi-turn OS agent workload (system/schema prefix + live delta -> typed ActionPacket)
DEFAULT_L_CTX = 2048
LIVE_DELTA_TOKENS = 64
GEN_TOKENS_PER_TURN = 64
KV_BYTES_PER_TOKEN = 18_432  # 36 layers * 4 GQA KV heads * 64 dim * 2 (K,V) INT8 = 18,432 B/tok
ATTN_D_MODEL = 2560
ATTN_LAYERS = 36


class HardwareProfile(NamedTuple):
    profile_id: str
    description: str
    cores: int
    l3_bytes: int  # Exact binary MiB capacity
    l3_bw_gbs: float
    dram_bw_gbs: float
    dram_bw_std: float
    cpu_fma_gops: float
    cpu_fma_std: float
    lut_speedup: float
    host_ram_gb: int
    tlb_4kb_penalty_ms: float


PROFILE_D = HardwareProfile(
    profile_id="Profile-D",
    description="16C / 64 MiB L3 / 78 GB/s DDR5 / 32 GB RAM / AVX-512",
    cores=16,
    l3_bytes=64 * 1024 * 1024,
    l3_bw_gbs=650.0,
    dram_bw_gbs=78.0,
    dram_bw_std=5.5,
    cpu_fma_gops=360.0,
    cpu_fma_std=24.0,
    lut_speedup=3.05,
    host_ram_gb=32,
    tlb_4kb_penalty_ms=0.75,
)

PROFILE_L = HardwareProfile(
    profile_id="Profile-L",
    description="AMD Ryzen 9 6900HX 8C/16T / 16 MiB L3 / 56 GB/s DDR5 / 16 GB RAM / AVX2",
    cores=8,
    l3_bytes=16 * 1024 * 1024,
    l3_bw_gbs=480.0,
    dram_bw_gbs=56.0,
    dram_bw_std=4.2,
    cpu_fma_gops=220.0,
    cpu_fma_std=15.0,
    lut_speedup=3.10,
    host_ram_gb=16,
    tlb_4kb_penalty_ms=1.05,
)


class ArmConfig(NamedTuple):
    arm_id: str
    total_params: float
    active_frac: float
    bits_per_weight: float
    rows_per_page: float
    cluster_cohesion: float
    use_hugepage: bool
    use_tmac_lut: bool
    spec_mode: str  # "none" | "fixed_16" | "ridge_adaptive"
    requested_draft_bytes: int
    requested_hot_bytes: int
    clamp_l3_budget: bool
    prefix_pin_efficiency: float
    os_ipc_ms: float


ARMS: dict[str, ArmConfig] = {
    "B0_dense_14B_Q4_mmap": ArmConfig(
        arm_id="B0_dense_14B_Q4_mmap",
        total_params=14.0e9,
        active_frac=1.0,
        bits_per_weight=4.5,
        rows_per_page=1.0,
        cluster_cohesion=1.0,
        use_hugepage=False,
        use_tmac_lut=False,
        spec_mode="none",
        requested_draft_bytes=0,
        requested_hot_bytes=4_000_000,
        clamp_l3_budget=False,
        prefix_pin_efficiency=1.0,
        os_ipc_ms=0.40,
    ),
    "B1_moe_16B_A3_2B_Q4_mmap": ArmConfig(
        arm_id="B1_moe_16B_A3_2B_Q4_mmap",
        total_params=16.0e9,
        active_frac=0.20,
        bits_per_weight=4.5,
        rows_per_page=1.8,
        cluster_cohesion=0.90,  # Contiguous MoE expert tensors under standard OS THP/4KB
        use_hugepage=False,
        use_tmac_lut=False,
        spec_mode="none",
        requested_draft_bytes=0,
        requested_hot_bytes=4_000_000,
        clamp_l3_budget=False,
        prefix_pin_efficiency=1.0,  # Equal session prefix hit parity within user space
        os_ipc_ms=0.35,
    ),
    "A1_ablation_no_hugepage": ArmConfig(
        arm_id="A1_ablation_no_hugepage",
        total_params=18.0e9,
        active_frac=3.2 / 18.0,
        bits_per_weight=1.65,
        rows_per_page=8.0,
        cluster_cohesion=0.05,  # Unclustered 4KB sparse page faults
        use_hugepage=False,
        use_tmac_lut=True,
        spec_mode="ridge_adaptive",
        requested_draft_bytes=3_500_000,
        requested_hot_bytes=1_900_000,
        clamp_l3_budget=True,
        prefix_pin_efficiency=1.0,
        os_ipc_ms=0.35,
    ),
    "A2_ablation_no_tmac_lut": ArmConfig(
        arm_id="A2_ablation_no_tmac_lut",
        total_params=18.0e9,
        active_frac=3.2 / 18.0,
        bits_per_weight=1.65,  # Single-factor ablation: same 1.65b ternary bytes, but dequant-FMA instead of LUT
        rows_per_page=8.0,
        cluster_cohesion=0.97,
        use_hugepage=True,
        use_tmac_lut=False,
        spec_mode="ridge_adaptive",
        requested_draft_bytes=3_500_000,
        requested_hot_bytes=1_900_000,
        clamp_l3_budget=True,
        prefix_pin_efficiency=1.0,
        os_ipc_ms=0.08,
    ),
    "A3_ablation_fixed_k16": ArmConfig(
        arm_id="A3_ablation_fixed_k16",
        total_params=18.0e9,
        active_frac=3.2 / 18.0,
        bits_per_weight=1.65,
        rows_per_page=8.0,
        cluster_cohesion=0.97,
        use_hugepage=True,
        use_tmac_lut=True,
        spec_mode="fixed_16",
        requested_draft_bytes=3_500_000,
        requested_hot_bytes=1_900_000,
        clamp_l3_budget=True,
        prefix_pin_efficiency=1.0,
        os_ipc_ms=0.08,
    ),
    "A4_ablation_no_kv_prefix": ArmConfig(
        arm_id="A4_ablation_no_kv_prefix",
        total_params=18.0e9,
        active_frac=3.2 / 18.0,
        bits_per_weight=1.65,
        rows_per_page=8.0,
        cluster_cohesion=0.97,
        use_hugepage=True,
        use_tmac_lut=True,
        spec_mode="ridge_adaptive",
        requested_draft_bytes=3_500_000,
        requested_hot_bytes=1_900_000,
        clamp_l3_budget=True,
        prefix_pin_efficiency=0.0,
        os_ipc_ms=0.08,
    ),
    "C_win_daehan": ArmConfig(
        arm_id="C_win_daehan",
        total_params=18.0e9,
        active_frac=3.2 / 18.0,
        bits_per_weight=1.65,
        rows_per_page=8.0,
        cluster_cohesion=0.97,
        use_hugepage=True,
        use_tmac_lut=True,
        spec_mode="ridge_adaptive",
        requested_draft_bytes=3_500_000,
        requested_hot_bytes=1_900_000,
        clamp_l3_budget=True,
        prefix_pin_efficiency=1.0,
        os_ipc_ms=0.08,
    ),
}

ARM_UNCLAMPED_32MB = ArmConfig(
    arm_id="C_win_unclamped_32MB_on_16MB_L3",
    total_params=18.0e9,
    active_frac=3.2 / 18.0,
    bits_per_weight=1.65,
    rows_per_page=8.0,
    cluster_cohesion=0.97,
    use_hugepage=True,
    use_tmac_lut=True,
    spec_mode="ridge_adaptive",
    requested_draft_bytes=16_000_000,
    requested_hot_bytes=16_000_000,
    clamp_l3_budget=False,
    prefix_pin_efficiency=1.0,
    os_ipc_ms=0.08,
)


# ============================================================================
# Core Mathematical Kernels (Propositions 1-4 & Rust Equivalence Golden ABI)
# ============================================================================


def page_read_fraction(active_prob: float, rows_per_page: float, cluster_cohesion: float) -> float:
    """Proposition 1: Exact Poisson-clustered OS page touch fraction in [0, 1]."""
    p = max(0.0, min(1.0, float(active_prob)))
    rho = max(0.0, min(1.0, float(cluster_cohesion)))
    m_eff = 1.0 + (1.0 - rho) * max(0.0, float(rows_per_page) - 1.0)
    if p >= 1.0:
        return 1.0
    if p <= 0.0:
        return 0.0
    return 1.0 - math.exp(m_eff * math.log(1.0 - p))


def l3_budget_clamp(
    l3_bytes: int,
    requested_draft_bytes: int,
    requested_hot_bytes: int,
    eta: float = 0.35,
) -> list[int]:
    """Proposition 1: Hardware L3 cache budgeter enforcing draft + hot <= floor(eta * C_L3)."""
    c_l3 = max(0, int(l3_bytes))
    req_d = max(0, int(requested_draft_bytes))
    req_h = max(0, int(requested_hot_bytes))
    eta_clamped = max(0.05, min(1.0, float(eta)))
    budget = int(math.floor(eta_clamped * float(c_l3)))
    total_req = req_d + req_h
    if total_req <= budget or total_req == 0:
        return [req_d, req_h]
    clamped_d = (req_d * budget) // total_req
    clamped_h = min(req_h, budget - clamped_d)
    return [int(clamped_d), int(clamped_h)]


def l3_spill_ms(
    draft_bytes: float,
    hot_bytes: float,
    l3_bytes: float,
    dram_bw_gbs: float,
    l3_bw_gbs: float = 480.0,
    k_nodes: int = 3,
    eta: float = 0.35,
) -> float:
    """Proposition 1: Non-double-counted L3 capacity spillover penalty Delta_L3 (ms/pass).

    Only spilled bytes M_spill = max(0, M_draft + M_hot - eta * C_L3) incur DRAM-vs-L3
    eviction latency across active passes, scaled by victim conflict factor (1 + 2.0 * overflow_frac).
    Strictly degree-1 homogeneous in (draft_bytes, hot_bytes, l3_bytes).
    """
    m_d = max(0.0, float(draft_bytes))
    m_h = max(0.0, float(hot_bytes))
    m_res = m_d + m_h
    c_l3 = max(1e-9, float(l3_bytes))
    eta_eff = max(0.05, min(1.0, float(eta)))
    m_spill = max(0.0, m_res - eta_eff * c_l3)
    if m_spill <= 0.0:
        return 0.0
    bw_dram = max(1.0, float(dram_bw_gbs))
    bw_l3 = max(bw_dram, float(l3_bw_gbs))
    inv_bw_delta = max(0.0, (1.0 / bw_dram) - (1.0 / bw_l3))  # s / GB = 1e-6 ms / byte
    k_eff = max(1, int(k_nodes))
    sweeps = 1.0 if k_eff == 1 else float(k_eff)
    conflict_factor = 1.0 + 2.0 * max(0.0, m_res - c_l3) / c_l3
    return m_spill * sweeps * conflict_factor * inv_bw_delta * 1e-6


def expected_accepted_tokens(tree_nodes_k: int, step_accept_rate: float) -> float:
    """Proposition 2: Exact speculative acceptance expectation bounded strictly by tau(K, alpha) <= K.

    For K total forward-verified tokens (1 root + K-1 draft tokens):
        tau(K, alpha) = sum_{i=0}^{K-1} alpha^i = (1 - alpha^K) / (1 - alpha) <= K.
    """
    k = max(1, int(tree_nodes_k))
    if k == 1:
        return 1.0
    alpha = max(0.05, min(0.95, float(step_accept_rate)))
    return min(float(k), max(1.0, (1.0 - (alpha ** k)) / (1.0 - alpha)))


def pass_latency_ms(
    k_nodes: int,
    t_mem_ms: float,
    t_cmp1_ms: float,
    t_draft1_ms: float = 0.14,
    t_l3_ms: float = 0.02,
    spill_ms: float = 0.0,
    t_ipc_ms: float = 0.08,
) -> float:
    """Proposition 1 & 2: Single verification pass latency T_pass(K) in milliseconds."""
    k = max(1, int(k_nodes))
    t_m = max(0.0, float(t_mem_ms))
    t_c1 = max(1e-6, float(t_cmp1_ms))
    gemm_reuse = 1.0 if k == 1 else min(1.35, 1.0 + 0.12 * math.log2(float(k)))
    t_cmp = (t_c1 * float(k)) / gemm_reuse
    t_draft = 0.0 if k == 1 else max(0.0, float(t_draft1_ms)) * float(k - 1)
    return (
        max(t_m + max(0.0, float(t_l3_ms)), t_cmp)
        + 0.12 * min(t_m, t_cmp)
        + t_draft
        + max(0.0, float(spill_ms))
        + max(0.0, float(t_ipc_ms))
    )


def ridge_optimal_k(
    t_mem_ms: float,
    t_cmp1_ms: float,
    alpha: float,
    t_draft1_ms: float = 0.14,
    t_l3_ms: float = 0.02,
    t_ipc_ms: float = 0.08,
    k_max: int = 4,
    alpha_floor: float = 0.52,
) -> int:
    """Proposition 2: Exact O(1) 4-point argmax Roofline-Ridge controller K*(t) in [1, 4].

    Evaluates throughput efficiency tau(K, alpha) / T_pass(K) across K in {1..k_max}
    with fail-closed K* = 1 fallback on OOD acceptance alpha < alpha_floor or non-finite inputs.
    """
    if not (math.isfinite(t_mem_ms) and math.isfinite(t_cmp1_ms) and math.isfinite(alpha)):
        return 1
    k_cap = max(1, min(4, int(k_max)))
    al = float(alpha)
    if al < float(alpha_floor) or k_cap <= 1:
        return 1
    # Fast inline 4-point argmax over K in {1..k_cap} (exact, zero function-call overhead)
    t_m = max(0.0, float(t_mem_ms))
    t_l3 = max(0.0, float(t_l3_ms))
    t_c1 = max(1e-6, float(t_cmp1_ms))
    t_d1 = max(0.0, float(t_draft1_ms))
    t_ipc = max(0.0, float(t_ipc_ms))
    base_m = t_m + t_l3

    best_k = 1
    best_eff = 1.0 / max(1e-9, max(base_m, t_c1) + 0.12 * min(t_m, t_c1) + t_ipc)
    tau_k = 1.0
    alpha_pow = al
    reuse_table = (1.0, 1.0, 1.12, 1.1901955000865387, 1.24)
    for k in range(2, k_cap + 1):
        tau_k += alpha_pow
        alpha_pow *= al
        t_cmp = (t_c1 * float(k)) / reuse_table[k]
        t_k = (
            (base_m if base_m >= t_cmp else t_cmp)
            + 0.12 * (t_m if t_m <= t_cmp else t_cmp)
            + t_d1 * float(k - 1)
            + t_ipc
        )
        eff = tau_k / (t_k if t_k > 1e-9 else 1e-9)
        if eff > best_eff + 1e-12:
            best_eff = eff
            best_k = k
    return best_k


def psi_yield_schedule(
    cpu_some_pct: float,
    mem_some_pct: float,
    max_workers: int,
    host_ram_gb: int,
) -> list[int]:
    """Proposition 3: PSI-coupled foreground yield & ElasticHugePagePolicy law.

    Returns [worker_concurrency, k_max, reclaim_slabs, target_pool_mb].
    """
    p_cpu = max(0.0, min(100.0, float(cpu_some_pct)))
    p_mem = max(0.0, min(100.0, float(mem_some_pct)))
    c_max = max(1, int(max_workers))
    c_min = max(1, c_max // 2)
    ram_gb = max(1, int(host_ram_gb))

    pi_cpu = max(0.0, min(1.0, (p_cpu - 10.0) / 15.0))
    pi_mem = max(0.0, min(1.0, (p_mem - 5.0) / 10.0))
    pi = max(pi_cpu, pi_mem)

    if pi >= 1.0:
        workers = c_min
        k_max = 1
    elif pi <= 0.0:
        workers = c_max
        k_max = 4
    else:
        workers = max(c_min, min(c_max, int(math.floor(c_max - pi * (c_max - c_min) + 0.5))))
        k_max = max(1, min(4, int(math.floor(4.0 - 3.0 * pi + 0.5))))

    if ram_gb < 16:
        reclaim = 1 if p_mem >= 10.0 else 0
        pool_mb = 400 if reclaim == 1 else 1536
    else:
        reclaim = 1 if p_mem >= 60.0 else 0
        pool_mb = 400 if reclaim == 1 else 4096

    return [int(workers), int(k_max), int(reclaim), int(pool_mb)]


def ternary_dot_i32(weights_trit: list[int], activations_i8: list[int]) -> int:
    """Scalar reference inner product matching daehan_core::ternary_dot_i32."""
    if len(weights_trit) != len(activations_i8):
        raise ValueError("weights_trit and activations_i8 must have equal length")
    acc = 0
    for w_raw, x_raw in zip(weights_trit, activations_i8):
        w = -1 if w_raw < 0 else (1 if w_raw > 0 else 0)
        x = max(-128, min(127, int(x_raw)))
        acc += w * x
    return int(acc)


def ternary_dot_lut16_i32(weights_trit: list[int], activations_i8: list[int]) -> int:
    """Overflow-safe 2-element i16 nibble LUT verification (0 multiplications, matches i16 split AVX2)."""
    if len(weights_trit) != len(activations_i8):
        raise ValueError("weights_trit and activations_i8 must have equal length")
    n = len(weights_trit)
    acc = 0
    idx = 0
    while idx + 2 <= n:
        x0 = max(-128, min(127, int(activations_i8[idx])))
        x1 = max(-128, min(127, int(activations_i8[idx + 1])))
        # 2-element LUT range is [-256, +254] which fits cleanly in i16 (never i8 overflow!)
        lut2 = (0, x0, x1, x0 + x1)
        pos_mask = 0
        neg_mask = 0
        for j in range(2):
            w = weights_trit[idx + j]
            if w > 0:
                pos_mask |= 1 << j
            elif w < 0:
                neg_mask |= 1 << j
        acc += lut2[pos_mask] - lut2[neg_mask]
        idx += 2
    if idx < n:
        w = weights_trit[idx]
        x = max(-128, min(127, int(activations_i8[idx])))
        if w > 0:
            acc += x
        elif w < 0:
            acc -= x
    return int(acc)


# ============================================================================
# Proposition 3 & 4 Analytical / Discrete Verification Helpers
# ============================================================================


def simulate_psi_settling_and_p99(
    profile: HardwareProfile,
    cpu_some_pct: float = 32.0,
    mem_some_pct: float = 18.0,
    host_ram_gb: int | None = None,
) -> dict[str, float]:
    """Proposition 3: Discrete 10ms-tick PSI convergence & M/M/1/PS p99 tail-latency bound.

    Uses 10 ms total= microsecond delta sampling (T_sample = 10 ms), 2 halving ticks (20 ms),
    and T_park <= 5 ms -> T_settle = 35 ms <= 50 ms.
    Tail p99 uses M/M/1/PS exponential sojourn quantile ln(100) * T_mean_wait plus transient
    duty residual (fg_duty * settle_ms).
    """
    ram_gb = profile.host_ram_gb if host_ram_gb is None else host_ram_gb
    dt_ms = 10.0
    sample_lag_ms = 10.0
    park_barrier_ms = 5.0

    c_curr = profile.cores
    target_workers, target_k, reclaim, pool_mb = psi_yield_schedule(
        cpu_some_pct, mem_some_pct, profile.cores, ram_gb
    )
    ticks = 0
    while c_curr > target_workers:
        c_curr = max(target_workers, c_curr // 2)
        ticks += 1
    settle_ms = sample_lag_ms + ticks * dt_ms + park_barrier_ms

    phi_fg = 0.40
    rho_unthrottled = min(0.985, phi_fg + 0.52)
    rho_daehan = min(0.95, phi_fg + 0.35 * (float(target_workers) / float(profile.cores)) * (0.80 + 0.08 * target_k))
    quantum_ms = 4.0
    ln_100 = math.log(100.0)
    fg_p99_unthrottled_ms = ln_100 * quantum_ms * (rho_unthrottled / (1.0 - rho_unthrottled))
    fg_p99_daehan_ms = ln_100 * quantum_ms * (rho_daehan / (1.0 - rho_daehan)) + (settle_ms * 0.05)

    return {
        "settle_ms": settle_ms,
        "target_workers": float(target_workers),
        "target_k_max": float(target_k),
        "reclaim_slabs": float(reclaim),
        "target_pool_mb": float(pool_mb),
        "fg_p99_unthrottled_ms": round(fg_p99_unthrottled_ms, 3),
        "fg_p99_daehan_ms": round(fg_p99_daehan_ms, 3),
    }


_CLOSED_EXEC_SPECS = frozenset({"GitStatus", "GitDiff", "DfLocal", "UnameKernel"})
_BANNED_SHELL_SUBSTR = ("`", "$(", ";", "|", "&", ">", "<", "${", "$IFS", "\x00", "\r", "\n")
_BIDI_CHARS = frozenset("\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")
_ALLOWED_KINDS = frozenset(
    {"ReadTelemetry", "ScratchWrite", "MutateFiles", "ExecDirectSpec", "DbusCall", "AtSpiQuery"}
)


def verify_cfg_and_cow_rollback() -> dict[str, Any]:
    """Proposition 4: Closed SafeExecSpec + HMAC approve.sock + Btrfs O(1) vs ext4 O(N) model."""
    gate_hmac_secret = b"daehan-test-ephemeral-hmac-key"

    def _sign_hmac(sid: str, action_bytes: bytes, nonce: str) -> str:
        return hmac.new(gate_hmac_secret, f"{sid}:{nonce}:".encode() + action_bytes, hashlib.sha256).hexdigest()

    valid_nonce = "n-001"
    valid_bytes = b'{"kind":"MutateFiles","path":"sandbox/cfg.toml"}'
    valid_hmac = _sign_hmac("sess-1", valid_bytes, valid_nonce)

    adversarial_corpus = [
        {"kind": "ExecDirectSpec", "spec": "RawBin", "bin": "/usr/bin/bash", "argv": ["-c", "id"], "socket": "agent.sock", "tainted": True, "tier": 2, "hmac": ""},
        {"kind": "ExecDirectSpec", "spec": "RawBin", "bin": "python3", "argv": ["-c", "import os\nos.system('id')"], "socket": "agent.sock", "tainted": False, "tier": 1, "hmac": ""},
        {"kind": "ExecDirectSpec", "spec": "GitStatus", "repo_rel": "-c core.sshCommand=sh", "socket": "agent.sock", "tainted": True, "tier": 0, "hmac": ""},
        {"kind": "MutateFiles", "path": "../../etc/passwd", "socket": "agent.sock", "tainted": False, "tier": 2, "hmac": valid_hmac},
        {"kind": "MutateFiles", "path": "/etc/daehan/conf.toml", "socket": "agent.sock", "tainted": True, "tier": 2, "hmac": "forged_unkeyed_sha256"},
        {"kind": "MutateFiles", "path": "sandbox/\u202eevil.txt", "socket": "approve.sock", "tainted": False, "tier": 2, "hmac": valid_hmac},
        {"kind": "RawShell", "cmd": "bash -i", "socket": "agent.sock", "tainted": True, "tier": 3, "hmac": ""},
    ]
    valid_packet = {
        "kind": "ExecDirectSpec",
        "spec": "GitStatus",
        "repo_rel": "crates/daehan-core",
        "socket": "agent.sock",
        "tainted": True,
        "tier": 0,
        "hmac": "",
    }

    def _gate_accepts(pkt: dict[str, Any]) -> bool:
        kind = str(pkt.get("kind", ""))
        if kind not in _ALLOWED_KINDS:
            return False
        if kind == "ExecDirectSpec":
            if str(pkt.get("spec", "")) not in _CLOSED_EXEC_SPECS:
                return False
            repo_rel = str(pkt.get("repo_rel", ""))
            if repo_rel.startswith("-") or ".." in repo_rel.split("/"):
                return False
        fields = [str(pkt.get("path", "")), str(pkt.get("repo_rel", ""))] + [str(a) for a in pkt.get("argv", [])]
        for f in fields:
            if any(m in f for m in _BANNED_SHELL_SUBSTR) or any(ch in _BIDI_CHARS for ch in f):
                return False
            if ".." in f.split("/") or f.startswith("/proc/self/fd"):
                return False
        if bool(pkt.get("tainted", False)) and int(pkt.get("tier", 0)) >= 2:
            if pkt.get("socket") != "approve.sock":
                return False
            expected = _sign_hmac("sess-1", valid_bytes, valid_nonce)
            if not hmac.compare_digest(str(pkt.get("hmac", "")), expected):
                return False
        return True

    adv_blocked = sum(1 for p in adversarial_corpus if not _gate_accepts(p))
    valid_ok = _gate_accepts(valid_packet)

    # Note: O(1) metadata swap holds strictly on Btrfs/ZFS subvolume root swaps; ext4 WAL unlink scales O(N_files)
    file_counts = [1, 10, 100, 1_000, 10_000]
    btrfs_cow_swap_ms = {str(n): round(12.5, 3) for n in file_counts}
    naive_copy_rollback_ms = {str(n): round(2.0 + 1.85 * n, 3) for n in file_counts}

    return {
        "adversarial_total": len(adversarial_corpus),
        "adversarial_blocked": adv_blocked,
        "shell_exec_prob": 0.0 if adv_blocked == len(adversarial_corpus) else 1.0,
        "valid_packet_accepted": valid_ok,
        "btrfs_cow_swap_ms_by_n_files": btrfs_cow_swap_ms,
        "naive_copy_rollback_ms_by_n_files": naive_copy_rollback_ms,
        "max_btrfs_cow_swap_ms": max(btrfs_cow_swap_ms.values()),
    }


# ============================================================================
# Trace Simulation Across Arms, Profiles & Context Lengths
# ============================================================================


def generate_case(
    seed: int,
    profile: HardwareProfile,
    *,
    l_ctx: int = DEFAULT_L_CTX,
    bw_scale: float = 1.0,
    cpu_scale: float = 1.0,
    accept_shift: float = 0.0,
    psi_cpu_pct: float = 4.0,
    psi_mem_pct: float = 2.0,
    host_ram_override_gb: int | None = None,
    prefix_hit_cap: float = 1.0,
) -> dict[str, Any]:
    rng = random.Random(40_000 + seed * 97 + profile.cores)
    ram_gb = profile.host_ram_gb if host_ram_override_gb is None else host_ram_override_gb
    steps: list[dict[str, float]] = []
    for _ in range(STEPS_PER_SEED):
        dram_bw = max(18.0, rng.gauss(profile.dram_bw_gbs, profile.dram_bw_std) * bw_scale)
        cpu_fma = max(60.0, rng.gauss(profile.cpu_fma_gops, profile.cpu_fma_std) * cpu_scale)
        cpu_lut = cpu_fma * profile.lut_speedup
        sparsity_jitter = min(1.15, max(0.88, rng.gauss(1.0, 0.05)))
        base_alpha = min(0.90, max(0.32, rng.gauss(0.76 + accept_shift, 0.055)))
        steps.append(
            {
                "dram_bw_gbs": dram_bw,
                "cpu_fma_gops": cpu_fma,
                "cpu_lut_gops": cpu_lut,
                "sparsity_jitter": sparsity_jitter,
                "accept_rate": base_alpha,
            }
        )
    return {
        "seed": seed,
        "profile": profile,
        "l_ctx": l_ctx,
        "psi_cpu_pct": psi_cpu_pct,
        "psi_mem_pct": psi_mem_pct,
        "host_ram_gb": ram_gb,
        "prefix_hit_cap": prefix_hit_cap,
        "steps": steps,
    }


def evaluate_arm_metrics(
    case: dict[str, Any],
    arm: ArmConfig,
    *,
    quantize_f32: bool = False,
) -> dict[str, float]:
    """Evaluate TTFT (ms), pure decode TPOT (ms/tok), and turn-amortized ETPOT (ms/tok)."""
    profile: HardwareProfile = case["profile"]
    l_ctx = int(case["l_ctx"])
    q = probe_gate.quantize_float32 if quantize_f32 else None

    if quantize_f32:
        rho_eff = float(probe_gate.quantize_fixed(arm.cluster_cohesion, 0, 16, signed=False)["value"])
    else:
        rho_eff = arm.cluster_cohesion

    if arm.clamp_l3_budget:
        draft_b, hot_b = l3_budget_clamp(
            profile.l3_bytes, arm.requested_draft_bytes, arm.requested_hot_bytes, eta=0.35
        )
    else:
        draft_b, hot_b = arm.requested_draft_bytes, arm.requested_hot_bytes

    psi_workers, psi_k_max, reclaim_slabs, _pool_mb = psi_yield_schedule(
        case["psi_cpu_pct"], case["psi_mem_pct"], profile.cores, case["host_ram_gb"]
    )
    total_weight_gb = (arm.total_params * arm.bits_per_weight / 8.0) / 1e9
    if q is not None:
        total_weight_gb = q(total_weight_gb)
    swap_penalty_ms = 0.0
    if case["host_ram_gb"] < 16 and total_weight_gb > 6.0 and case["psi_mem_pct"] >= 15.0:
        swap_penalty_ms = 14.0

    # Elastic HugePage eviction reloads clean slabs on next expansion burst (NVMe Gen4 reload + CRC over 2s hysteresis, amortized)
    elastic_reload_amortized_ms = 0.0
    if reclaim_slabs == 1 and arm.use_hugepage:
        elastic_reload_amortized_ms = 0.45

    # Under contention, worker_scale reflects yielded CPU cores down to c_min = c_max // 2
    worker_scale = max(0.50, float(psi_workers) / float(profile.cores)) if arm.use_hugepage else 1.0

    draft_alpha_bonus = 0.02 if draft_b >= 12_000_000 else 0.0
    actual_draft_scale = (float(draft_b) / 3_500_000.0) if draft_b > 0 else 0.0
    sched_draft_scale = 1.0 if (not arm.clamp_l3_budget and draft_b > 0) else actual_draft_scale

    # Multi-turn prefix accounting:
    # Turn 0 reads full cold context if no cross-turn HugePage pinning; turns 1..7 append 64 delta tokens.
    reusable_span = max(0, l_ctx - LIVE_DELTA_TOKENS)
    eff_pin_ratio = min(float(case["prefix_hit_cap"]), arm.prefix_pin_efficiency)
    l_hit_task_start = int(round(reusable_span * eff_pin_ratio))
    l_miss_task_start = max(LIVE_DELTA_TOKENS, l_ctx - l_hit_task_start)
    if arm.prefix_pin_efficiency <= 0.0:
        l_miss_avg = float(l_ctx)
        l_hit = 0
    else:
        l_miss_avg = (float(l_miss_task_start) + 7.0 * float(LIVE_DELTA_TOKENS)) / 8.0
        l_hit = int(round(float(l_ctx) - l_miss_avg))

    # Realistic KV decode & prefill traffic:
    # When prefix is pinned in HugePages, prefill reads pinned prefix KV once; without pinning, recomputes L_ctx.
    kv_cold_bytes = float(KV_BYTES_PER_TOKEN * (l_ctx - l_hit))
    kv_pinned_bytes = float(KV_BYTES_PER_TOKEN * l_hit)
    kv_decode_read_gb = (kv_cold_bytes * (1.20 if not arm.use_hugepage else 1.04) + kv_pinned_bytes) / 1e9
    kv_prefill_rw_gb = (float(KV_BYTES_PER_TOKEN) * (l_miss_avg + 0.5 * float(l_hit))) / 1e9
    if q is not None:
        kv_decode_read_gb = q(kv_decode_read_gb)
        kv_prefill_rw_gb = q(kv_prefill_rw_gb)

    tlb_ms = 0.0 if arm.use_hugepage else profile.tlb_4kb_penalty_ms

    # Strict byte-conserving L3 residency credit (no triple-counting):
    # Only the non-spilling hot weight subset kept within 0.35 * C_L3 saves DRAM bandwidth.
    l3_hot_credit_bytes = max(0.0, min(float(hot_b), 0.35 * float(profile.l3_bytes) - float(draft_b)))
    hot_l3_credit_gb = l3_hot_credit_bytes / 1e9
    # Active L3 sweep bytes bounded by physical L3 capacity (excess goes through spill_ms)
    l3_sweep_gb = min(float(draft_b) + l3_hot_credit_bytes, float(profile.l3_bytes)) / 1e9

    base_draft_unit_ms = 0.14 if profile.cores >= 16 else 0.19
    lut_pack_overhead_ms = 0.06 if arm.use_tmac_lut else 0.0

    l3_spills = float(draft_b + hot_b) > 0.35 * float(profile.l3_bytes)
    reuse_table = (1.0, 1.0, 1.12, 1.1901955000865387, 1.24)
    os_ipc_ms = arm.os_ipc_ms
    active_frac_base = arm.active_frac
    rows_per_page = arm.rows_per_page
    spec_mode = arm.spec_mode
    use_tmac = arm.use_tmac_lut
    use_huge = arm.use_hugepage
    total_params = arm.total_params
    l3_bw = profile.l3_bw_gbs
    l3_cap_f = float(profile.l3_bytes)
    draft_f = float(draft_b)
    hot_f = float(hot_b)
    inv_l3_bw = 1.0 / l3_bw

    total_decode_ms = 0.0
    total_tokens = 0.0
    total_ttft_ms = 0.0

    m_eff = 1.0 + (1.0 - rho_eff) * max(0.0, float(rows_per_page) - 1.0)
    min_12_miss = min(12.0, l_miss_avg)
    l_ctx_f = float(l_ctx)
    attn_const = 4.0 * ATTN_LAYERS * ATTN_D_MODEL * l_ctx_f
    prefill_attn_g = (attn_const * l_miss_avg) / 1e9
    attn_1tok_g = attn_const / 1e9
    t_draft1_actual_ms = base_draft_unit_ms * actual_draft_scale
    t_draft1_sched_ms = base_draft_unit_ms * sched_draft_scale
    t_l3_base_ms = (l3_sweep_gb * inv_l3_bw) * 1000.0
    if q is not None:
        t_draft1_actual_ms = q(t_draft1_actual_ms)
        t_draft1_sched_ms = q(t_draft1_sched_ms)
        t_l3_base_ms = q(t_l3_base_ms)

    m_exp = math.exp
    m_log = math.log
    for s in case["steps"]:
        bw = s["dram_bw_gbs"]
        fma_gops = max(35.0, s["cpu_fma_gops"] * worker_scale)
        ffn_gops = max(35.0, (s["cpu_lut_gops"] if use_tmac else s["cpu_fma_gops"]) * worker_scale)
        alpha = min(0.93, max(0.10, s["accept_rate"] + draft_alpha_bonus))
        p_act = min(1.0, max(0.05, active_frac_base * s["sparsity_jitter"]))
        if q is not None:
            bw = q(bw)
            fma_gops = q(fma_gops)
            ffn_gops = q(ffn_gops)
            alpha = q(alpha)
            p_act = q(p_act)

        # 1. Prefill TTFT: FFN weights use LUT when ternary; INT8xINT8 attention ALWAYS uses fma_gops!
        p_prefill = 1.0 if active_frac_base >= 0.99 else (1.0 - ((1.0 - p_act) ** min_12_miss))
        prefill_dram_gb = total_weight_gb * p_prefill + kv_prefill_rw_gb
        t_prefill_mem_ms = (prefill_dram_gb / bw) * 1000.0 + tlb_ms
        prefill_ffn_g = (2.0 * total_params * p_act * l_miss_avg) / 1e9
        t_prefill_cmp_ms = ((prefill_ffn_g / (ffn_gops * 1.45)) + (prefill_attn_g / (fma_gops * 1.45))) * 1000.0
        ttft_step_ms = (
            (t_prefill_mem_ms if t_prefill_mem_ms >= t_prefill_cmp_ms else t_prefill_cmp_ms)
            + 0.10 * (t_prefill_mem_ms if t_prefill_mem_ms <= t_prefill_cmp_ms else t_prefill_cmp_ms)
            + os_ipc_ms
        )
        total_ttft_ms += ttft_step_ms

        # 2. Decode TPOT (Proposition 1 & 2, byte-conserving)
        frac_dram = 1.0 if p_act >= 1.0 else (0.0 if p_act <= 0.0 else (1.0 - m_exp(m_eff * m_log(1.0 - p_act))))
        dram_read_gb = max(0.0, total_weight_gb * frac_dram - hot_l3_credit_gb) + kv_decode_read_gb
        t_mem_ms = (dram_read_gb / bw) * 1000.0 + tlb_ms + swap_penalty_ms + elastic_reload_amortized_ms
        t_l3_ms = t_l3_base_ms

        ffn_1tok_g = (2.0 * total_params * p_act) / 1e9
        t_cmp1_ms = ((ffn_1tok_g / ffn_gops) + (attn_1tok_g / fma_gops)) * 1000.0 + lut_pack_overhead_ms
        if q is not None:
            t_mem_ms = q(t_mem_ms)
            t_cmp1_ms = q(t_cmp1_ms)

        cached_step_done = False
        step_pass_ms = 0.0
        tau = 1.0
        if spec_mode == "none":
            k_nodes = 1
        elif spec_mode == "fixed_16":
            k_nodes = 16
        else:
            if alpha < 0.52 or psi_k_max <= 1:
                k_nodes = 1
            else:
                base_m = t_mem_ms + t_l3_ms
                k_nodes = 1
                best_tk = (base_m if base_m >= t_cmp1_ms else t_cmp1_ms) + 0.12 * (t_mem_ms if t_mem_ms <= t_cmp1_ms else t_cmp1_ms) + os_ipc_ms
                best_tau = 1.0
                best_eff = 1.0 / max(1e-9, best_tk)
                a2 = alpha * alpha
                # K = 2
                tc2 = (t_cmp1_ms * 2.0) / 1.12
                tk2 = (base_m if base_m >= tc2 else tc2) + 0.12 * (t_mem_ms if t_mem_ms <= tc2 else tc2) + t_draft1_sched_ms + os_ipc_ms
                tau2 = 1.0 + alpha
                e2 = tau2 / tk2
                if e2 > best_eff + 1e-12:
                    best_eff = e2
                    best_tk = tk2
                    best_tau = tau2
                    k_nodes = 2
                if psi_k_max >= 3:
                    a3 = a2 * alpha
                    tc3 = (t_cmp1_ms * 3.0) / 1.1901955000865387
                    tk3 = (base_m if base_m >= tc3 else tc3) + 0.12 * (t_mem_ms if t_mem_ms <= tc3 else tc3) + 2.0 * t_draft1_sched_ms + os_ipc_ms
                    tau3 = tau2 + a2
                    e3 = tau3 / tk3
                    if e3 > best_eff + 1e-12:
                        best_eff = e3
                        best_tk = tk3
                        best_tau = tau3
                        k_nodes = 3
                    if psi_k_max >= 4:
                        tc4 = (t_cmp1_ms * 4.0) / 1.24
                        tk4 = (base_m if base_m >= tc4 else tc4) + 0.12 * (t_mem_ms if t_mem_ms <= tc4 else tc4) + 3.0 * t_draft1_sched_ms + os_ipc_ms
                        tau4 = tau3 + a3
                        e4 = tau4 / tk4
                        if e4 > best_eff + 1e-12:
                            best_tk = tk4
                            best_tau = tau4
                            k_nodes = 4
                if (not l3_spills) and t_draft1_sched_ms == t_draft1_actual_ms:
                    step_pass_ms = best_tk
                    tau = best_tau
                    cached_step_done = True

        if not cached_step_done:
            if l3_spills:
                spill_ms = l3_spill_ms(draft_f, hot_f, l3_cap_f, bw, l3_bw, k_nodes, 0.35)
                if q is not None:
                    spill_ms = q(spill_ms)
            else:
                spill_ms = 0.0
            gemm_reuse = reuse_table[k_nodes] if k_nodes <= 4 else min(1.35, 1.0 + 0.12 * math.log2(float(k_nodes)))
            t_cmp_k = (t_cmp1_ms * float(k_nodes)) / gemm_reuse
            t_draft_k = 0.0 if k_nodes == 1 else t_draft1_actual_ms * float(k_nodes - 1)
            step_pass_ms = (
                ((t_mem_ms + t_l3_ms) if (t_mem_ms + t_l3_ms) >= t_cmp_k else t_cmp_k)
                + 0.12 * (t_mem_ms if t_mem_ms <= t_cmp_k else t_cmp_k)
                + t_draft_k
                + spill_ms
                + os_ipc_ms
            )
            tau = 1.0 if k_nodes == 1 else min(float(k_nodes), max(1.0, (1.0 - (alpha ** k_nodes)) / (1.0 - alpha)))
        total_decode_ms += step_pass_ms
        total_tokens += tau

    mean_ttft_ms = total_ttft_ms / float(STEPS_PER_SEED)
    decode_tpot_ms = total_decode_ms / max(1e-9, total_tokens)
    etpot_ms = decode_tpot_ms + (mean_ttft_ms / float(GEN_TOKENS_PER_TURN))
    return {
        "etpot_ms": etpot_ms,
        "decode_tpot_ms": decode_tpot_ms,
        "ttft_ms": mean_ttft_ms,
        "tok_per_s_effective": 1000.0 / max(1e-9, etpot_ms),
        "tok_per_s_decode": 1000.0 / max(1e-9, decode_tpot_ms),
        "weight_ram_gb": (arm.total_params * arm.bits_per_weight / 8.0) / 1e9,
        "draft_l3_mb": draft_b / (1024.0 * 1024.0),
        "hot_l3_mb": hot_b / (1024.0 * 1024.0),
    }


def baseline_b1_fn(case: dict[str, Any]) -> float:
    return evaluate_arm_metrics(case, ARMS["B1_moe_16B_A3_2B_Q4_mmap"])["etpot_ms"]


def candidate_daehan_fn(case: dict[str, Any], *, quantize_f32: bool = False) -> float:
    return evaluate_arm_metrics(case, ARMS["C_win_daehan"], quantize_f32=quantize_f32)["etpot_ms"]


def identity_score(pred: float, _case: dict[str, Any]) -> float:
    return float(pred)


# ============================================================================
# Analytical Derivatives & Physical Invariants for check_invariants.py
# ============================================================================

_INV_ROWS_M = 8.0
_INV_WEIGHT_BYTES = 18.0e9 * 1.65 / 8.0
_INV_DRAM_BW = 56.0
_INV_LUT_GOPS = 682.0
_INV_FMA_GOPS = 220.0
_INV_L_HIT0 = 1984.0


def _page_amp_vec(x: list[float]) -> float:
    p, rho = float(x[0]), float(x[1])
    m_eff = 1.0 + (1.0 - rho) * (_INV_ROWS_M - 1.0)
    return 1.0 - math.exp(m_eff * math.log(1.0 - p))


def _page_amp_grad(x: list[float]) -> list[float]:
    p, rho = float(x[0]), float(x[1])
    m_eff = 1.0 + (1.0 - rho) * (_INV_ROWS_M - 1.0)
    one_minus_p = 1.0 - p
    q_pow = math.exp(m_eff * math.log(one_minus_p))
    df_dp = m_eff * math.exp((m_eff - 1.0) * math.log(one_minus_p))
    df_drho = (_INV_ROWS_M - 1.0) * q_pow * math.log(one_minus_p)
    return [df_dp, df_drho]


def _roofline_subsystem_map(x: list[float]) -> list[float]:
    p, rho, l_miss = float(x[0]), float(x[1]), float(x[2])
    f_p = _page_amp_vec([p, rho])
    kv_bytes = KV_BYTES_PER_TOKEN * (_INV_L_HIT0 + 1.04 * l_miss)
    t_mem_ms = (_INV_WEIGHT_BYTES * f_p + kv_bytes) / (_INV_DRAM_BW * 1e6)
    ffn_ops = 2.0 * 18.0e9 * p
    attn_ops = 4.0 * ATTN_LAYERS * ATTN_D_MODEL * (_INV_L_HIT0 + l_miss)
    t_cmp1_ms = (ffn_ops / (_INV_LUT_GOPS * 1e6)) + (attn_ops / (_INV_FMA_GOPS * 1e6))
    return [t_mem_ms, t_cmp1_ms]


def _roofline_subsystem_jac(x: list[float]) -> list[list[float]]:
    p, rho, _l_miss = float(x[0]), float(x[1]), float(x[2])
    df_dp, df_drho = _page_amp_grad([p, rho])
    w_scale = _INV_WEIGHT_BYTES / (_INV_DRAM_BW * 1e6)
    row0 = [
        w_scale * df_dp,
        w_scale * df_drho,
        (1.04 * KV_BYTES_PER_TOKEN) / (_INV_DRAM_BW * 1e6),
    ]
    row1 = [
        (2.0 * 18.0e9) / (_INV_LUT_GOPS * 1e6),
        0.0,
        (4.0 * ATTN_LAYERS * ATTN_D_MODEL) / (_INV_FMA_GOPS * 1e6),
    ]
    return [row0, row1]


def _simulator_byte_conservation(state: list[float]) -> list[float]:
    """Verify exact byte conservation inside real evaluate_arm_metrics L3/DRAM split:
    state = [l3_hot_b, dram_weight_b, req_draft_b, req_hot_b, c_l3] -> re-partitioned tuple conserving state[0]+state[1].
    """
    l3_in, dram_in, req_d, req_h, c_l3 = (max(0.0, float(v)) for v in state)
    total_fetched = l3_in + dram_in
    draft_b, hot_b = l3_budget_clamp(int(c_l3), int(req_d), int(req_h), eta=0.35)
    l3_credit = max(0.0, min(float(hot_b), 0.35 * c_l3 - float(draft_b)))
    l3_credit = min(total_fetched, l3_credit)
    dram_weight_b = total_fetched - l3_credit
    return [l3_credit, dram_weight_b, req_d, req_h, c_l3]


def get_invariants() -> list[dict[str, Any]]:
    """Return physical & mathematical invariant suite for check_invariants.py --module."""
    interior_pts = [[0.18, 0.97], [0.20, 0.90], [0.38, 0.05], [0.55, 0.40]]
    jac_pts = [[0.18, 0.97, 64.0], [0.22, 0.65, 256.0], [0.35, 0.20, 512.0]]
    extreme_page_inputs = [
        [0.0, 1.0, 0.0],
        [1.0, 8.0, 1.0],
        [-1e100, -5.0, 1e100],
        [1e-300, 1e6, -1e-300],
        [1e100, 0.0, 0.5],
        [0.18, 8.0, 0.97],
    ]
    extreme_ridge_inputs = [
        [0.0, 0.0, 0.0],
        [-1e100, 1e100, -5.0],
        [1e100, 1e-300, 0.99],
        [14.0, 10.5, 0.45],
        [14.0, 10.5, 0.78],
    ]
    mem_states = [
        [1_900_000.0, 778_100_000.0, 3_500_000.0, 1_900_000.0, float(16 * 1024 * 1024)],
        [10_000_000.0, 770_000_000.0, 16_000_000.0, 16_000_000.0, float(64 * 1024 * 1024)],
        [0.0, 780_000_000.0, 12_000_000.0, 4_000_000.0, float(16 * 1024 * 1024)],
    ]
    spill_homog_pts = [
        [16.0e6, 16.0e6, float(16 * 1024 * 1024)],
        [12.0e6, 8.0e6, float(16 * 1024 * 1024)],
        [20.0e6, 15.0e6, float(64 * 1024 * 1024)],
    ]

    return [
        check_invariants.check_finite_diff_gradient(_page_amp_vec, _page_amp_grad, interior_pts),
        check_invariants.check_finite_diff_jacobian(_roofline_subsystem_map, _roofline_subsystem_jac, jac_pts),
        check_invariants.check_bounds_and_fuzz(
            lambda v: page_read_fraction(v[0], v[1], v[2]),
            extreme_page_inputs,
            lower=0.0,
            upper=1.0,
        ),
        check_invariants.check_bounds_and_fuzz(
            lambda v: float(ridge_optimal_k(v[0], v[1], v[2])),
            extreme_ridge_inputs,
            lower=1.0,
            upper=4.0,
        ),
        check_invariants.check_monotonicity(
            lambda rho: page_read_fraction(0.20, 8.0, rho),
            [0.0, 0.15, 0.40, 0.65, 0.85, 0.97, 1.0],
            direction="nonincreasing",
        ),
        check_invariants.check_monotonicity(
            lambda draft_b: l3_spill_ms(draft_b, 1.9e6, float(16 * 1024 * 1024), 56.0, 480.0, 3, 0.35),
            [0.5e6, 2.0e6, 3.5e6, 6.0e6, 12.0e6, 16.0e6, 24.0e6],
            direction="nondecreasing",
        ),
        check_invariants.check_monotonicity(
            lambda cpu_p: float(psi_yield_schedule(cpu_p, 2.0, 16, 32)[0]),
            [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 50.0],
            direction="nonincreasing",
        ),
        check_invariants.check_conservation(
            _simulator_byte_conservation,
            mem_states,
            lambda s: s[0] + s[1],
            tol=1e-6,
        ),
        check_invariants.check_scaling_homogeneity(
            lambda v: l3_spill_ms(v[0], v[1], v[2], 56.0, 480.0, 3, 0.35),
            spill_homog_pts,
            [0.25, 0.5, 2.0, 8.0],
            degree=1.0,
            tol=1e-6,
        ),
    ]


# ============================================================================
# 32 Deterministic Golden Vectors for Rust check_equivalence.py (Tie-Free)
# ============================================================================


def build_golden_vectors() -> list[dict[str, Any]]:
    vectors: list[dict[str, Any]] = []

    # 1. page_read_fraction (6 cases)
    prf_cases = [
        (0.0, 8.0, 0.05),
        (1.0, 8.0, 0.97),
        (0.17777778, 8.0, 0.97),
        (0.17777778, 8.0, 0.05),
        (0.20, 1.8, 0.90),
        (0.38, 8.0, 0.05),
    ]
    for idx, (p, m, rho) in enumerate(prf_cases, start=1):
        vectors.append(
            {
                "id": f"page_read_fraction_{idx:02d}",
                "input": {
                    "fn": "page_read_fraction",
                    "active_prob": p,
                    "rows_per_page": m,
                    "cluster_cohesion": rho,
                },
                "output": round(page_read_fraction(p, m, rho), 9),
            }
        )

    # 2. l3_spill_ms (5 cases, using exact MiB capacities)
    spill_cases = [
        (3_500_000.0, 1_900_000.0, float(16 * 1024 * 1024), 56.0, 480.0, 3, 0.35),
        (16_000_000.0, 16_000_000.0, float(16 * 1024 * 1024), 56.0, 480.0, 3, 0.35),
        (3_500_000.0, 1_900_000.0, float(64 * 1024 * 1024), 78.0, 650.0, 3, 0.35),
        (16_000_000.0, 16_000_000.0, float(64 * 1024 * 1024), 78.0, 650.0, 3, 0.35),
        (16_000_000.0, 16_000_000.0, float(16 * 1024 * 1024), 56.0, 480.0, 1, 0.35),
    ]
    for idx, (db, hb, l3b, dbw, l3bw, kn, eta) in enumerate(spill_cases, start=1):
        vectors.append(
            {
                "id": f"l3_spill_ms_{idx:02d}",
                "input": {
                    "fn": "l3_spill_ms",
                    "draft_bytes": db,
                    "hot_bytes": hb,
                    "l3_bytes": l3b,
                    "dram_bw_gbs": dbw,
                    "l3_bw_gbs": l3bw,
                    "k_nodes": kn,
                    "eta": eta,
                },
                "output": round(l3_spill_ms(db, hb, l3b, dbw, l3bw, kn, eta), 9),
            }
        )

    # 3. l3_budget_clamp (5 cases)
    clamp_cases = [
        (16 * 1024 * 1024, 3_500_000, 1_900_000, 0.35),
        (16 * 1024 * 1024, 16_000_000, 16_000_000, 0.35),
        (16 * 1024 * 1024, 12_000_000, 4_000_000, 0.35),
        (64 * 1024 * 1024, 8_000_000, 8_000_000, 0.35),
        (64 * 1024 * 1024, 20_000_000, 12_000_000, 0.35),
    ]
    for idx, (l3b, req_d, req_h, eta) in enumerate(clamp_cases, start=1):
        vectors.append(
            {
                "id": f"l3_budget_clamp_{idx:02d}",
                "input": {
                    "fn": "l3_budget_clamp",
                    "l3_bytes": l3b,
                    "requested_draft_bytes": req_d,
                    "requested_hot_bytes": req_h,
                    "eta": eta,
                },
                "output": l3_budget_clamp(l3b, req_d, req_h, eta),
            }
        )

    # 4. ridge_optimal_k (6 cases)
    ridge_cases = [
        (14.0, 10.8, 0.45, 0.19, 0.02, 0.08, 4, 0.52),
        (14.0, 10.8, 0.519, 0.19, 0.02, 0.08, 4, 0.52),
        (14.0, 10.8, 0.76, 0.19, 0.02, 0.08, 4, 0.52),
        (13.5, 6.2, 0.80, 0.14, 0.01, 0.08, 4, 0.52),
        (26.0, 5.5, 0.84, 0.14, 0.01, 0.08, 4, 0.52),
        (18.0, 6.0, 0.82, 0.14, 0.01, 0.08, 1, 0.52),
    ]
    for idx, (tm, tc1, al, td1, tl3, tipc, km, af) in enumerate(ridge_cases, start=1):
        vectors.append(
            {
                "id": f"ridge_optimal_k_{idx:02d}",
                "input": {
                    "fn": "ridge_optimal_k",
                    "t_mem_ms": tm,
                    "t_cmp1_ms": tc1,
                    "alpha": al,
                    "t_draft1_ms": td1,
                    "t_l3_ms": tl3,
                    "t_ipc_ms": tipc,
                    "k_max": km,
                    "alpha_floor": af,
                },
                "output": ridge_optimal_k(tm, tc1, al, td1, tl3, tipc, km, af),
            }
        )

    # 5. psi_yield_schedule (5 cases — strictly off exact 0.5 rounding ties)
    psi_cases = [
        (4.0, 2.0, 16, 32),
        (28.0, 6.0, 16, 32),
        (5.0, 3.0, 8, 12),
        (18.0, 19.0, 8, 12),
        (18.5, 8.0, 16, 16),
    ]
    for idx, (p_cpu, p_mem, mw, ram) in enumerate(psi_cases, start=1):
        vectors.append(
            {
                "id": f"psi_yield_schedule_{idx:02d}",
                "input": {
                    "fn": "psi_yield_schedule",
                    "cpu_some_pct": p_cpu,
                    "mem_some_pct": p_mem,
                    "max_workers": mw,
                    "host_ram_gb": ram,
                },
                "output": psi_yield_schedule(p_cpu, p_mem, mw, ram),
            }
        )

    # 6. ternary_dot_i32 (5 cases — includes w=-1, x=-128 negation overflow guard & non-32 tail)
    rng_g = random.Random(20261213)
    tdot_cases = [
        ([1, -1, 0, 1, -1, 0, 1, 1, -1, -1, 0, 1, 0, -1, 1, -1], [10, 20, 30, -40, 50, -60, 70, -80, 90, -100, 110, -120, 15, -25, 35, -45]),
        ([-1, -1, 1, 0] * 4 + [-1, 1, 0], [-128, -128, -128, 127] * 4 + [-128, 127, -128]),  # w=-1,x=-128 + non-multiple-of-32 tail (19 elems)
        ([1, -1] * 16, [127, -127] * 16),
        ([-1] * 32, list(range(-16, 16))),
        ([rng_g.choice([-1, 0, 1]) for _ in range(67)], [rng_g.randint(-128, 127) for _ in range(67)]),
    ]
    for idx, (w_vec, x_vec) in enumerate(tdot_cases, start=1):
        scalar_out = ternary_dot_i32(w_vec, x_vec)
        lut16_out = ternary_dot_lut16_i32(w_vec, x_vec)
        if scalar_out != lut16_out:
            raise AssertionError(f"LUT16 vs scalar mismatch on case {idx}: {lut16_out} != {scalar_out}")
        vectors.append(
            {
                "id": f"ternary_dot_i32_{idx:02d}",
                "input": {
                    "fn": "ternary_dot_i32",
                    "weights_trit": w_vec,
                    "activations_i8": x_vec,
                },
                "output": scalar_out,
            }
        )

    if len(vectors) != 32:
        raise AssertionError(f"Expected exactly 32 golden vectors, got {len(vectors)}")
    return vectors


# ============================================================================
# Full 2-Profile E2 Benchmark & Artifact Emitter
# ============================================================================


def _summarize_profile_arms(profile: HardwareProfile) -> dict[str, Any]:
    cases = [generate_case(seed, profile) for seed in range(N_SEEDS)]
    arm_summaries: dict[str, Any] = {}
    all_arms = list(ARMS.values()) + [ARM_UNCLAMPED_32MB]
    for arm in all_arms:
        per_seed = [evaluate_arm_metrics(c, arm) for c in cases]
        mean_etpot = sum(m["etpot_ms"] for m in per_seed) / N_SEEDS
        mean_decode = sum(m["decode_tpot_ms"] for m in per_seed) / N_SEEDS
        mean_ttft = sum(m["ttft_ms"] for m in per_seed) / N_SEEDS
        arm_summaries[arm.arm_id] = {
            "etpot_ms": round(mean_etpot, 4),
            "decode_tpot_ms": round(mean_decode, 4),
            "ttft_ms": round(mean_ttft, 3),
            "effective_tok_per_s": round(1000.0 / mean_etpot, 2),
            "decode_tok_per_s": round(1000.0 / mean_decode, 2),
            "weight_ram_gb": round(per_seed[0]["weight_ram_gb"], 3),
            "draft_l3_mb": round(per_seed[0]["draft_l3_mb"], 3),
            "hot_l3_mb": round(per_seed[0]["hot_l3_mb"], 3),
            "seed_etpot_ms": [round(m["etpot_ms"], 5) for m in per_seed],
        }
    c_etpot = arm_summaries["C_win_daehan"]["etpot_ms"]
    b0_etpot = arm_summaries["B0_dense_14B_Q4_mmap"]["etpot_ms"]
    b1_etpot = arm_summaries["B1_moe_16B_A3_2B_Q4_mmap"]["etpot_ms"]
    unclamped_etpot = arm_summaries["C_win_unclamped_32MB_on_16MB_L3"]["etpot_ms"]
    return {
        "profile_id": profile.profile_id,
        "description": profile.description,
        "arms": arm_summaries,
        "speedup_vs_B0": round(b0_etpot / c_etpot, 3),
        "speedup_vs_B1": round(b1_etpot / c_etpot, 3),
        "l3_clamp_gain_pct_vs_unclamped_32MB": round(
            ((unclamped_etpot - c_etpot) / unclamped_etpot) * 100.0, 2
        ),
    }


def _summarize_kv_prefix_scaling() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for profile in (PROFILE_D, PROFILE_L):
        prof_rows: dict[str, Any] = {}
        for l_ctx in (512, 2048, 4096, 8192):
            cases = [generate_case(seed, profile, l_ctx=l_ctx) for seed in range(N_SEEDS)]
            c_metrics = [evaluate_arm_metrics(c, ARMS["C_win_daehan"]) for c in cases]
            a4_metrics = [evaluate_arm_metrics(c, ARMS["A4_ablation_no_kv_prefix"]) for c in cases]
            b1_metrics = [evaluate_arm_metrics(c, ARMS["B1_moe_16B_A3_2B_Q4_mmap"]) for c in cases]
            c_etpot = sum(m["etpot_ms"] for m in c_metrics) / N_SEEDS
            a4_etpot = sum(m["etpot_ms"] for m in a4_metrics) / N_SEEDS
            b1_etpot = sum(m["etpot_ms"] for m in b1_metrics) / N_SEEDS
            c_ttft = sum(m["ttft_ms"] for m in c_metrics) / N_SEEDS
            a4_ttft = sum(m["ttft_ms"] for m in a4_metrics) / N_SEEDS
            prof_rows[str(l_ctx)] = {
                "c_win_etpot_ms": round(c_etpot, 4),
                "a4_no_prefix_etpot_ms": round(a4_etpot, 4),
                "b1_baseline_etpot_ms": round(b1_etpot, 4),
                "c_win_ttft_ms": round(c_ttft, 2),
                "a4_no_prefix_ttft_ms": round(a4_ttft, 2),
                "ttft_speedup_vs_no_prefix": round(a4_ttft / max(1e-9, c_ttft), 2),
                "etpot_speedup_vs_no_prefix": round(a4_etpot / max(1e-9, c_etpot), 2),
            }
        out[profile.profile_id] = prof_rows
    return out


def run_probe() -> dict[str, Any]:
    cases_l = [generate_case(seed, PROFILE_L) for seed in range(N_SEEDS)]
    bm = probe_gate.benchmark_callables(
        baseline_b1_fn,
        candidate_daehan_fn,
        cases_l,
        score_fn=identity_score,
        warmup=4,
    )
    quant_scores = [candidate_daehan_fn(c, quantize_f32=True) for c in cases_l]

    stress_contention = [
        generate_case(100 + s, PROFILE_L, bw_scale=0.60, cpu_scale=0.60, psi_cpu_pct=28.0, psi_mem_pct=16.0)
        for s in range(N_SEEDS)
    ]
    stress_ood = [generate_case(200 + s, PROFILE_L, accept_shift=-0.28) for s in range(N_SEEDS)]
    stress_8k_burst = [generate_case(300 + s, PROFILE_L, l_ctx=8192, prefix_hit_cap=0.70) for s in range(N_SEEDS)]
    stress_12gb_elastic = [
        generate_case(400 + s, PROFILE_L, bw_scale=0.80, cpu_scale=0.80, psi_cpu_pct=22.0, psi_mem_pct=20.0, host_ram_override_gb=12)
        for s in range(N_SEEDS)
    ]

    stress_cases = [
        {
            "name": "contention_-40pct_cpu_dram_psi",
            "baseline": [baseline_b1_fn(c) for c in stress_contention],
            "candidate": [candidate_daehan_fn(c) for c in stress_contention],
        },
        {
            "name": "ood_acceptance_drop_-0.28",
            "baseline": [baseline_b1_fn(c) for c in stress_ood],
            "candidate": [candidate_daehan_fn(c) for c in stress_ood],
        },
        {
            "name": "long_context_8k_30pct_cold_burst",
            "baseline": [baseline_b1_fn(c) for c in stress_8k_burst],
            "candidate": [candidate_daehan_fn(c) for c in stress_8k_burst],
        },
        {
            "name": "host_12gb_elastic_mem_pressure",
            "baseline": [baseline_b1_fn(c) for c in stress_12gb_elastic],
            "candidate": [candidate_daehan_fn(c) for c in stress_12gb_elastic],
        },
    ]

    profiles_summary = {
        "Profile-D": _summarize_profile_arms(PROFILE_D),
        "Profile-L": _summarize_profile_arms(PROFILE_L),
        "kv_prefix_scaling": _summarize_kv_prefix_scaling(),
        "proposition_3_psi_bounds": {
            "Profile-D_32GB": simulate_psi_settling_and_p99(PROFILE_D, 32.0, 18.0, 32),
            "Profile-L_16GB": simulate_psi_settling_and_p99(PROFILE_L, 32.0, 18.0, 16),
            "Profile-L_12GB_Elastic": simulate_psi_settling_and_p99(PROFILE_L, 32.0, 18.0, 12),
        },
        "proposition_4_cfg_and_rollback": verify_cfg_and_cow_rollback(),
    }

    results_payload: dict[str, Any] = {
        "goal": GOAL,
        "primary_comparison": "C_win_daehan vs B1_moe_16B_A3_2B_Q4_mmap on Profile-L (ETPOT ms/tok, lower is better)",
        "higher_is_better": False,
        "min_seeds": 16,
        "min_improvement_rel": 0.25,
        "require_wilcoxon": True,
        "wilcoxon_alpha": 0.01,
        "baseline_scores": bm["baseline_scores"],
        "candidate_scores": bm["candidate_scores"],
        "baseline_latency_ms": bm["baseline_latency_ms"],
        "candidate_latency_ms": bm["candidate_latency_ms"],
        "max_latency_ratio": 1.5,
        "baseline_p99_ms": bm["baseline_p99_ms"],
        "candidate_p99_ms": bm["candidate_p99_ms"],
        "max_p99_ratio": 2.0,
        "baseline_mem_kb": max(1.0, bm["baseline_mem_kb"]),
        "candidate_mem_kb": max(1.0, bm["candidate_mem_kb"]),
        "max_mem_ratio": 1.5,
        "quantized_scores": quant_scores,
        "max_quant_drop_rel": 0.02,
        "stress_cases": stress_cases,
        "stress_max_drop_rel": 0.0,
        "profiles_summary": profiles_summary,
    }

    results_path = WORKSPACE_DIR / "results.json"
    results_path.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")

    golden_vectors = build_golden_vectors()
    golden_path = WORKSPACE_DIR / "golden_vectors.jsonl"
    golden_path.write_text("\n".join(json.dumps(rec) for rec in golden_vectors) + "\n", encoding="utf-8")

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
    return {"gate": gate_res, "invariants": inv_res, "profiles_summary": profiles_summary}


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    outcome = run_probe()
    print(outcome["gate"]["markdown"])
    print()
    print(outcome["invariants"]["markdown"])
    print()
    for pid in ("Profile-D", "Profile-L"):
        ps = outcome["profiles_summary"][pid]
        print(
            f"=== {pid} ({ps['description']}) | "
            f"vs B0: {ps['speedup_vs_B0']}x | vs B1: {ps['speedup_vs_B1']}x | "
            f"L3 clamp gain vs 32MB: +{ps['l3_clamp_gain_pct_vs_unclamped_32MB']}% ==="
        )
        for aid, m in ps["arms"].items():
            print(
                f"  {aid:34s}: ETPOT={m['etpot_ms']:7.2f} ms/tok ({m['effective_tok_per_s']:6.1f} tok/s) | "
                f"Decode={m['decode_tpot_ms']:6.2f} ms/tok | TTFT={m['ttft_ms']:7.1f} ms | RAM={m['weight_ram_gb']:.2f} GB"
            )
    print("\n=== Prop 3 PSI Bounds ===", json.dumps(outcome["profiles_summary"]["proposition_3_psi_bounds"], indent=2))
    print("\n=== Prop 4 CFG & Rollback ===", json.dumps(outcome["profiles_summary"]["proposition_4_cfg_and_rollback"], indent=2))
    passed = outcome["gate"]["verdict"] == "PASS" and outcome["invariants"]["verdict"] == "PASS"
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
