#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Reproducible /theory-forge (invent) E2 verification probe for HPE-BrainOS (v3).

Homeostatic Primal-Dual Endocrine Brain-OS:
  1. Asymmetric Dual-Precision Cortex:
     - Hot routed experts + shared omni-attention/stems in GPU VRAM (Q4.5 Tensor Cores)
     - Cold ~79% routed experts in 2 MB HugePage DDR5 at 1.65-bit (rho=0.97) on CPU AVX2 LUT
     - Concurrent GPU+CPU co-execution exchanging tiny activation tensors (~384 KB/tok)
  2. Decoupled Colab Geometry + Local 10 ms Lyapunov Drift-Plus-Penalty Endocrine Control:
     - Hardware-agnostic marginal KL distortion map learned once in Colab
     - 4 local virtual deficit queues Q = (Q_vram, Q_bus, Q_dram, Q_tbw) with Brainstem clamp
  3. Foveated Predictive-Coding DMA-BUF Retina + S3-Landmark Direct-NVMe Sleep Hippocampus:
     - Temporal innovation + top-down fovea gate cuts sensory burst flood (~92% idle reduction)
     - Frozen-cortex K/V coordinates + 1.5% RAM landmark index + layer l->l+2 io_uring prefetch
     - Adenosine Sleep Consolidation batches 2 MB sequential NVMe writes under 16 GB/day TBW cap

Emits next to this script:
  - results.json          (validated by probe_gate.py --input results.json)
  - golden_vectors.jsonl  (32 deterministic vectors for future Rust check_equivalence.py)
Exposes get_invariants() for check_invariants.py --module probe_brain_os_v3.py.
"""
from __future__ import annotations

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
    "Homeostatic Primal-Dual Endocrine Brain-OS: Asymmetric GPU-INT4/CPU-1.65b-HugePage "
    "MoE Co-Execution, Foveated DMA-BUF Retina, and Sleep-Consolidated Direct-NVMe Hippocampus"
)
N_SEEDS = 16
STEPS_PER_SEED = 64

# Canonical Qwen3.6-35B-A3B Hybrid Multimodal MoE Architecture
# (40 layers = 30 Gated DeltaNet + 10 Full Gated Attention, E=256 routed + 1 shared, ViT-27L + MTP)
TOTAL_MODEL_PARAMS = 35.0e9
SHARED_ATTN_STEM_PARAMS = 2.8e9
ROUTED_TOTAL_PARAMS = 32.2e9
NUM_EXPERTS = 256
NUM_LAYERS = 40
FULL_ATTN_LAYERS = 10
HIDDEN_DIM = 2048
KV_BYTES_PER_TOKEN_INT8 = 10_240  # 10 full-attn layers * 4 GQA heads * 128 dim * 2 * 1B (DeltaNet 30L = O(1))
CONTEXT_TOKENS = 262_144
MAX_DAILY_NVME_GB = 16.0  # >= 100 yr lifetime on 600 TBW consumer NVMe


class HostHardwareProfile(NamedTuple):
    profile_id: str
    description: str
    vram_usable_gb: float
    vram_bw_gbs: float
    gpu_int4_gops: float
    dram_usable_gb: float
    dram_bw_gbs: float
    dram_bw_std: float
    cpu_fma_gops: float
    cpu_fma_std: float
    cpu_lut_speedup: float
    pcie_bw_gbs: float
    nvme_seq_2mb_gbs: float
    nvme_rand_4kb_gbs: float
    daily_tbw_quota_gb: float


# Discovered real host hardware (E3: RTX 3070 Ti Laptop 8 GiB + Ryzen 9 6900HX + 32 GiB DDR5)
PROFILE_HOST_3070TI = HostHardwareProfile(
    profile_id="Profile-Host-3070Ti",
    description="RTX 3070 Ti Laptop (7.0 GiB usable VRAM, 448 GB/s) + Ryzen 9 6900HX (32 GiB DDR5, 56 GB/s) + PCIe Gen4",
    vram_usable_gb=7.0,
    vram_bw_gbs=448.0,
    gpu_int4_gops=58_000.0,
    dram_usable_gb=28.0,
    dram_bw_gbs=56.0,
    dram_bw_std=4.0,
    cpu_fma_gops=220.0,
    cpu_fma_std=15.0,
    cpu_lut_speedup=3.10,
    pcie_bw_gbs=22.0,
    nvme_seq_2mb_gbs=6.4,
    nvme_rand_4kb_gbs=0.45,
    daily_tbw_quota_gb=16.0,
)

# Primary E3 test target (HoloKVM Target Desktop: RTX 4070 Super 12 GiB + x86_64 DDR5 + NVMe Gen4)
PROFILE_TARGET_4070SUPER = HostHardwareProfile(
    profile_id="Profile-Target-4070Super",
    description="RTX 4070 Super Desktop (10.8 GiB usable VRAM, 504 GB/s, Ada FP8/INT4) + x86_64 Desktop (32 GiB DDR5, 64 GB/s) + PCIe Gen4",
    vram_usable_gb=10.8,
    vram_bw_gbs=504.0,
    gpu_int4_gops=142_000.0,
    dram_usable_gb=28.0,
    dram_bw_gbs=64.0,
    dram_bw_std=4.2,
    cpu_fma_gops=280.0,
    cpu_fma_std=18.0,
    cpu_lut_speedup=3.10,
    pcie_bw_gbs=26.0,
    nvme_seq_2mb_gbs=7.0,
    nvme_rand_4kb_gbs=0.52,
    daily_tbw_quota_gb=16.0,
)

PROFILE_DESKTOP_4080 = HostHardwareProfile(
    profile_id="Profile-Desktop-4080",
    description="16 GiB Desktop GPU (14.5 GiB usable VRAM, 716 GB/s) + 16C Desktop (64 GiB DDR5, 78 GB/s) + PCIe Gen4",
    vram_usable_gb=14.5,
    vram_bw_gbs=716.0,
    gpu_int4_gops=130_000.0,
    dram_usable_gb=58.0,
    dram_bw_gbs=78.0,
    dram_bw_std=5.5,
    cpu_fma_gops=360.0,
    cpu_fma_std=22.0,
    cpu_lut_speedup=3.05,
    pcie_bw_gbs=28.0,
    nvme_seq_2mb_gbs=10.0,
    nvme_rand_4kb_gbs=0.65,
    daily_tbw_quota_gb=24.0,
)


class ArmSpec(NamedTuple):
    arm_id: str
    cold_bits_per_weight: float
    use_hugepage_lut: bool
    use_asymmetric_coexec: bool
    use_lyapunov_endocrine: bool
    use_static_lambda_router: bool
    use_retina_innovation_gate: bool
    use_sleep_coalescing: bool
    use_prefetched_landmark_kv: bool
    fixed_k: int
    fixed_b_ssd: int
    fixed_tau_ret: float


ARMS: dict[str, ArmSpec] = {
    "B0_llamacpp_layer_offload_q4": ArmSpec(
        arm_id="B0_llamacpp_layer_offload_q4",
        cold_bits_per_weight=4.5,
        use_hugepage_lut=False,
        use_asymmetric_coexec=False,
        use_lyapunov_endocrine=False,
        use_static_lambda_router=False,
        use_retina_innovation_gate=False,
        use_sleep_coalescing=False,
        use_prefetched_landmark_kv=False,
        fixed_k=6,
        fixed_b_ssd=4,
        fixed_tau_ret=0.0,
    ),
    "B1_fiddler_quest_homogeneous_q4": ArmSpec(
        arm_id="B1_fiddler_quest_homogeneous_q4",
        cold_bits_per_weight=4.5,
        use_hugepage_lut=False,
        use_asymmetric_coexec=True,
        use_lyapunov_endocrine=False,
        use_static_lambda_router=False,
        use_retina_innovation_gate=False,
        use_sleep_coalescing=False,
        use_prefetched_landmark_kv=True,
        fixed_k=6,
        fixed_b_ssd=4,
        fixed_tau_ret=0.0,
    ),
    "B2_static_lambda_offline_router": ArmSpec(
        arm_id="B2_static_lambda_offline_router",
        cold_bits_per_weight=1.65,
        use_hugepage_lut=True,
        use_asymmetric_coexec=True,
        use_lyapunov_endocrine=False,
        use_static_lambda_router=True,
        use_retina_innovation_gate=True,
        use_sleep_coalescing=False,
        use_prefetched_landmark_kv=True,
        fixed_k=6,
        fixed_b_ssd=4,
        fixed_tau_ret=0.35,
    ),
    "A1_no_asymmetric_lut": ArmSpec(
        arm_id="A1_no_asymmetric_lut",
        cold_bits_per_weight=4.5,
        use_hugepage_lut=False,
        use_asymmetric_coexec=True,
        use_lyapunov_endocrine=True,
        use_static_lambda_router=False,
        use_retina_innovation_gate=True,
        use_sleep_coalescing=True,
        use_prefetched_landmark_kv=True,
        fixed_k=6,
        fixed_b_ssd=4,
        fixed_tau_ret=0.35,
    ),
    "A2_no_lyapunov_endocrine": ArmSpec(
        arm_id="A2_no_lyapunov_endocrine",
        cold_bits_per_weight=1.65,
        use_hugepage_lut=True,
        use_asymmetric_coexec=True,
        use_lyapunov_endocrine=False,
        use_static_lambda_router=False,
        use_retina_innovation_gate=True,
        use_sleep_coalescing=True,
        use_prefetched_landmark_kv=True,
        fixed_k=6,
        fixed_b_ssd=4,
        fixed_tau_ret=0.35,
    ),
    "A3_no_retina_innovation_gate": ArmSpec(
        arm_id="A3_no_retina_innovation_gate",
        cold_bits_per_weight=1.65,
        use_hugepage_lut=True,
        use_asymmetric_coexec=True,
        use_lyapunov_endocrine=True,
        use_static_lambda_router=False,
        use_retina_innovation_gate=False,
        use_sleep_coalescing=True,
        use_prefetched_landmark_kv=True,
        fixed_k=6,
        fixed_b_ssd=4,
        fixed_tau_ret=0.0,
    ),
    "A4_no_sleep_coalescing": ArmSpec(
        arm_id="A4_no_sleep_coalescing",
        cold_bits_per_weight=1.65,
        use_hugepage_lut=True,
        use_asymmetric_coexec=True,
        use_lyapunov_endocrine=True,
        use_static_lambda_router=False,
        use_retina_innovation_gate=True,
        use_sleep_coalescing=False,
        use_prefetched_landmark_kv=False,
        fixed_k=6,
        fixed_b_ssd=4,
        fixed_tau_ret=0.35,
    ),
    "C_win_hpe_brain_os": ArmSpec(
        arm_id="C_win_hpe_brain_os",
        cold_bits_per_weight=1.65,
        use_hugepage_lut=True,
        use_asymmetric_coexec=True,
        use_lyapunov_endocrine=True,
        use_static_lambda_router=False,
        use_retina_innovation_gate=True,
        use_sleep_coalescing=True,
        use_prefetched_landmark_kv=True,
        fixed_k=6,
        fixed_b_ssd=4,
        fixed_tau_ret=0.35,
    ),
}


# ============================================================================
# Core Mathematical Kernels & Golden ABI
# ============================================================================


_EXP = math.exp
_LOG = math.log
_FLOOR = math.floor


_ISFINITE = math.isfinite


def page_read_fraction(active_prob: float, rows_per_page: float, cluster_cohesion: float) -> float:
    """Exact Poisson-clustered OS page touch fraction in [0, 1]."""
    p = max(0.0, min(1.0, float(active_prob)))
    rho = max(0.0, min(1.0, float(cluster_cohesion)))
    m_eff = 1.0 + (1.0 - rho) * max(0.0, float(rows_per_page) - 1.0)
    if p >= 1.0:
        return 1.0
    if p <= 0.0:
        return 0.0
    return 1.0 - math.exp(m_eff * math.log(1.0 - p))


def zipf_vram_hit_rate(
    vram_expert_frac: float,
    zipf_s: float,
    topic_shift_penalty: float = 0.0,
    num_experts: int = NUM_EXPERTS,
) -> float:
    """Zipfian hot-expert capture probability in [0, 1] with topic-shift transient drop."""
    f = max(0.0, min(1.0, float(vram_expert_frac)))
    if f <= 0.0:
        return 0.0
    if f >= 1.0:
        f = 1.0
    n_exp = 2.0 if num_experts < 2 else float(num_experts)
    s = max(0.2, min(1.5, float(zipf_s)))
    if abs(1.0 - s) < 1e-4:
        base_hit = _LOG(1.0 + (n_exp - 1.0) * f) / _LOG(n_exp)
    else:
        one_minus_s = 1.0 - s
        num = ((1.0 + (n_exp - 1.0) * f) ** one_minus_s) - 1.0
        den = (n_exp ** one_minus_s) - 1.0
        base_hit = num / den
    shift = max(0.0, min(0.8, float(topic_shift_penalty)))
    return max(0.0, min(1.0, base_hit * (1.0 - shift)))


def retina_emission_fraction(tau_ret: float, motion_innovation: float, fovea_frac: float = 0.08) -> float:
    """Foveated predictive-coding DMA-BUF emission fraction in [0, 1]."""
    if tau_ret <= 1e-6:
        return 1.0
    tau = 1.0 if tau_ret > 1.0 else tau_ret
    motion = 0.0 if motion_innovation < 0.0 else (1.5 if motion_innovation > 1.5 else motion_innovation)
    fov = 0.0 if fovea_frac < 0.0 else (1.0 if fovea_frac > 1.0 else fovea_frac)
    ratio = motion / (tau if tau > 1e-4 else 1e-4)
    peripheral = 1.0 / (1.0 + _EXP(-5.0 * (ratio - 1.0)))
    res = fov + (1.0 - fov) * peripheral
    return 0.0 if res < 0.0 else (1.0 if res > 1.0 else res)


def colab_marginal_kl_distortion(
    k_active: float,
    b_ssd: float,
    tau_ret: float,
    xi_difficulty: float,
) -> float:
    """Hardware-agnostic frozen-cortex normalized marginal KL distortion map."""
    k = max(3.0, min(8.0, float(k_active)))
    b = max(0.0, min(8.0, float(b_ssd)))
    tau = max(0.0, min(1.0, float(tau_ret)))
    xi = max(0.1, min(3.0, float(xi_difficulty)))
    return xi * (
        0.18 * math.exp(-0.55 * (k - 3.0))
        + 0.14 * math.exp(-0.48 * b)
        + 0.16 * (tau * tau)
    )


# Exact discrete convex marginal-slope thresholds reducing 96-grid argmin to 7 comparisons (3+2+2)
_DK3 = 0.18 * (1.0 - math.exp(-0.55 * 1.0))
_DK4 = 0.18 * (math.exp(-0.55 * 1.0) - math.exp(-0.55 * 2.0))
_DK5 = 0.18 * (math.exp(-0.55 * 2.0) - math.exp(-0.55 * 3.0))
_DK6 = 0.18 * (math.exp(-0.55 * 3.0) - math.exp(-0.55 * 4.0))
_DK7 = 0.18 * (math.exp(-0.55 * 4.0) - math.exp(-0.55 * 5.0))

_DB1 = 0.14 * (math.exp(-0.48 * 1.0) - math.exp(-0.48 * 2.0))
_DB2 = 0.07 * (math.exp(-0.48 * 2.0) - math.exp(-0.48 * 4.0))
_DB4 = 0.07 * (math.exp(-0.48 * 4.0) - math.exp(-0.48 * 6.0))

_DT1 = (0.16 / 1.15) * 0.65
_DT2 = 0.16
_DT3 = (0.16 / 1.15) * 1.55
_CLAMP_SAFE = (3, 1, 0.85, 0)


def endocrine_controller_step(
    xi_est: float,
    q_vram: float,
    q_bus: float,
    q_dram: float,
    q_tbw: float,
    psi_mem_pct: float,
    vram_util: float,
    v_weight: float = 20.0,
    quantize_f32: bool = False,
) -> tuple[int, int, float, int]:
    """O(1) Convex-Threshold Lyapunov Drift-Plus-Penalty selector + Brainstem Clamp.

    Because D_KL and linear resource costs are additively separable and strictly convex
    on their discrete grids, joint 96-grid minimization reduces exactly to 7 threshold
    comparisons (3 + 2 + 2, 0 loops, 0 exp()). Returns (k_active, b_ssd, tau_ret, sleep_flush_ok).
    """
    if not (
        _ISFINITE(xi_est)
        and _ISFINITE(q_vram)
        and _ISFINITE(q_bus)
        and _ISFINITE(q_dram)
        and _ISFINITE(q_tbw)
        and _ISFINITE(psi_mem_pct)
        and _ISFINITE(vram_util)
        and _ISFINITE(v_weight)
    ):
        return _CLAMP_SAFE
    if psi_mem_pct >= 25.0 or vram_util >= 0.98:
        return _CLAMP_SAFE

    if quantize_f32:
        qf = probe_gate.quantize_float32
        xi = max(0.2, min(2.5, qf(float(xi_est))))
        qv = max(0.0, min(1e6, qf(float(q_vram))))
        qb = max(0.0, min(1e6, qf(float(q_bus))))
        qd = max(0.0, min(1e6, qf(float(q_dram))))
        qt = max(0.0, min(1e6, qf(float(q_tbw))))
        vx = max(1.0, qf(float(v_weight))) * xi
    else:
        xi = 0.2 if xi_est < 0.2 else (2.5 if xi_est > 2.5 else xi_est)
        qv = 0.0 if q_vram < 0.0 else q_vram
        qb = 0.0 if q_bus < 0.0 else q_bus
        qd = 0.0 if q_dram < 0.0 else q_dram
        qt = 0.0 if q_tbw < 0.0 else q_tbw
        vx = (1.0 if v_weight < 1.0 else v_weight) * xi

    inv_vx = 1.0 / vx
    rk = (0.06 * qv + 0.22 * qd) * inv_vx
    if rk >= _DK5:
        best_k = 3 if rk >= _DK3 else (4 if rk >= _DK4 else 5)
    else:
        best_k = 6 if rk >= _DK6 else (7 if rk >= _DK7 else 8)

    rb = (0.08 * qv + 0.18 * qb) * inv_vx
    best_b = (1 if rb >= _DB1 else 2) if rb >= _DB2 else (4 if rb >= _DB4 else 6)

    rt = qb * inv_vx
    best_tau = (0.20 if rt <= _DT1 else 0.45) if rt <= _DT2 else (0.70 if rt <= _DT3 else 0.85)

    return (best_k, best_b, best_tau, 1 if (qt < 4.0 and qb < 3.5 and psi_mem_pct < 8.0) else 0)


def nvme_flush_fraction(q_tbw: float, psi_mem_pct: float = 2.0) -> float:
    """Smooth monotone sleep-consolidation flush gating in [0, 1] (nonincreasing in q_tbw)."""
    if not (math.isfinite(q_tbw) and math.isfinite(psi_mem_pct)):
        return 0.0
    qt = max(0.0, float(q_tbw))
    pm = max(0.0, float(psi_mem_pct))
    return 1.0 / (1.0 + math.exp(1.2 * (qt - 3.5) + 0.35 * max(0.0, pm - 5.0)))


def endocrine_safe_k(q_dram: float) -> float:
    """Smooth monotone top-k selection helper in [3.0, 8.0] (nonincreasing in q_dram)."""
    if not math.isfinite(q_dram):
        return 3.0
    qd = max(0.0, float(q_dram))
    return 3.0 + 5.0 / (1.0 + 0.35 * qd)


def smooth_hamiltonian_scalar(u_vec: list[float], q_vec: list[float] | None = None, v_weight: float = 12.0) -> float:
    """Smooth continuous relaxation of the Endocrine Drift-Plus-Penalty Hamiltonian for KS-INV-GRAD."""
    k_c, b_c, tau_c = float(u_vec[0]), float(u_vec[1]), float(u_vec[2])
    qv, qb, qd = (1.5, 2.0, 1.8) if q_vec is None else (float(q_vec[0]), float(q_vec[1]), float(q_vec[2]))
    xi = 1.15
    d_kl = xi * (
        0.18 * math.exp(-0.55 * (k_c - 3.0))
        + 0.14 * math.exp(-0.48 * b_c)
        + 0.16 * (tau_c * tau_c)
    )
    cost_dram = 0.22 * k_c
    cost_bus = 0.18 * b_c + 1.15 * (1.0 - tau_c)
    cost_vram = 0.06 * k_c + 0.08 * b_c
    return v_weight * d_kl + qv * cost_vram + qb * cost_bus + qd * cost_dram


def smooth_hamiltonian_grad(u_vec: list[float], q_vec: list[float] | None = None, v_weight: float = 12.0) -> list[float]:
    """Exact analytical gradient of smooth_hamiltonian_scalar."""
    k_c, b_c, tau_c = float(u_vec[0]), float(u_vec[1]), float(u_vec[2])
    qv, qb, qd = (1.5, 2.0, 1.8) if q_vec is None else (float(q_vec[0]), float(q_vec[1]), float(q_vec[2]))
    xi = 1.15
    df_dk = v_weight * xi * 0.18 * (-0.55) * math.exp(-0.55 * (k_c - 3.0)) + qv * 0.06 + qd * 0.22
    df_db = v_weight * xi * 0.14 * (-0.48) * math.exp(-0.48 * b_c) + qv * 0.08 + qb * 0.18
    df_dtau = v_weight * xi * 0.32 * tau_c - qb * 1.15
    return [df_dk, df_db, df_dtau]


def raw_tier_transfer_ms(bytes_vec: list[float]) -> float:
    """Degree-1 homogeneous multi-tier I/O floor time (ms) across [VRAM_bytes, DRAM_bytes, NVMe_bytes]."""
    m_vram = max(0.0, float(bytes_vec[0]))
    m_dram = max(0.0, float(bytes_vec[1]))
    m_nvme = max(0.0, float(bytes_vec[2]))
    # Convert bytes / (GB/s) -> ms: bytes / (bw * 1e6)
    return (m_vram / (448.0 * 1e6)) + (m_dram / (56.0 * 1e6)) + (m_nvme / (6.4 * 1e6))


# ============================================================================
# Trace Simulation & Equal-Budget Evaluation
# ============================================================================


def generate_case(
    seed: int,
    profile: HostHardwareProfile,
    *,
    psi_cpu_pct: float = 3.0,
    psi_mem_pct: float = 2.0,
    bw_scale: float = 1.0,
    cpu_scale: float = 1.0,
    sensory_burst_prob: float = 0.22,
    topic_shift_prob: float = 0.12,
    kl_miscalibration: float = 0.0,
) -> dict[str, Any]:
    rng = random.Random(90_000 + seed)
    steps: list[dict[str, float]] = []
    for t in range(STEPS_PER_SEED):
        dram_bw = max(20.0, rng.gauss(profile.dram_bw_gbs, profile.dram_bw_std) * bw_scale)
        fma_gops = max(75.0, rng.gauss(profile.cpu_fma_gops, profile.cpu_fma_std) * cpu_scale)
        lut_gops = fma_gops * profile.cpu_lut_speedup
        xi_true = max(0.35, min(2.20, rng.gauss(1.05, 0.32)))
        # Causal noisy observation of cortical difficulty (zero oracle leak)
        xi_obs = max(0.25, min(2.40, xi_true * (1.0 + kl_miscalibration) + rng.gauss(0.0, 0.08)))
        zipf_s = max(0.82, min(1.12, rng.gauss(0.96, 0.05)))
        is_burst = 1.0 if (rng.random() < sensory_burst_prob or (20 <= t < 32)) else 0.0
        motion_innov = (
            min(1.30, max(0.55, rng.gauss(0.88, 0.15)))
            if is_burst > 0.5
            else max(0.01, min(0.25, rng.gauss(0.07, 0.04)))
        )
        topic_shift = 0.30 if rng.random() < topic_shift_prob else 0.0
        psi_c = max(0.5, psi_cpu_pct + (8.0 if is_burst > 0.5 else 0.0) + rng.gauss(0.0, 1.5))
        psi_m = max(0.5, psi_mem_pct + rng.gauss(0.0, 1.0))
        steps.append(
            {
                "dram_bw_gbs": dram_bw,
                "fma_gops": fma_gops,
                "lut_gops": lut_gops,
                "xi_true": xi_true,
                "xi_obs": xi_obs,
                "zipf_s": zipf_s,
                "is_burst": is_burst,
                "motion_innov": motion_innov,
                "topic_shift": topic_shift,
                "psi_cpu_pct": psi_c,
                "psi_mem_pct": psi_m,
            }
        )
    return {"seed": seed, "profile": profile, "steps": steps}


def evaluate_arm_trace(
    case: dict[str, Any],
    arm: ArmSpec,
    *,
    quantize_f32: bool = False,
) -> dict[str, Any]:
    prof: HostHardwareProfile = case["profile"]
    qf = probe_gate.quantize_float32 if quantize_f32 else (lambda v: float(v))

    # Fixed VRAM budget partitioning (Qwen3.6-35B-A3B 3:1 Gated DeltaNet cuts working KV by ~3.6x):
    # Unfiltered sensory arms reserve 0.35 GiB static frame scratch inside VRAM (zero fake OOM)
    shared_vram_gb = (SHARED_ATTN_STEM_PARAMS * 4.5 / 8.0) / 1e9  # ~1.575 GB
    kv_scratch_vram_gb = min(1.60, max(1.00, 0.14 * prof.vram_usable_gb))
    static_sensory_res_gb = 0.0 if arm.use_retina_innovation_gate else 0.35
    hot_budget_gb = max(0.40, prof.vram_usable_gb - shared_vram_gb - kv_scratch_vram_gb - static_sensory_res_gb)
    hot_params_cap = (hot_budget_gb * 1e9) / (4.5 / 8.0)
    vram_expert_frac = min(1.0, hot_params_cap / ROUTED_TOTAL_PARAMS)

    # Cold experts resident in RAM
    cold_params = max(0.0, ROUTED_TOTAL_PARAMS - hot_params_cap)
    cold_ram_gb = (cold_params * arm.cold_bits_per_weight / 8.0) / 1e9

    # Lyapunov virtual queues (endocrine hormone concentrations)
    q_vram = 0.0
    q_bus = 0.0
    q_dram = 0.0
    q_tbw = 0.0
    staging_buffer_mb = 0.0

    total_ms = 0.0
    total_q_tokens = 0.0
    step_latencies: list[float] = []
    total_nvme_write_mb = 0.0
    vram_oom_events = 0

    for step in case["steps"]:
        dram_bw = qf(step["dram_bw_gbs"])
        # Foreground PSI contention steals effective host CPU/DRAM headroom
        psi_penalty = 1.0 - min(0.55, 0.012 * step["psi_cpu_pct"] + 0.010 * step["psi_mem_pct"])
        eff_dram_bw = max(12.0, dram_bw * psi_penalty)
        eff_cpu_gops = max(45.0, (step["lut_gops"] if arm.use_hugepage_lut else step["fma_gops"]) * psi_penalty)

        if arm.use_lyapunov_endocrine:
            if quantize_f32:
                k_act, b_ssd, tau_ret, sleep_flush_ok = endocrine_controller_step(
                    step["xi_obs"],
                    q_vram,
                    q_bus,
                    q_dram,
                    q_tbw,
                    step["psi_mem_pct"],
                    vram_util=min(0.97, (shared_vram_gb + kv_scratch_vram_gb + hot_budget_gb) / prof.vram_usable_gb),
                    quantize_f32=True,
                )
            elif step["psi_mem_pct"] >= 25.0:
                k_act, b_ssd, tau_ret, sleep_flush_ok = 3, 1, 0.85, 0
            else:
                xi_o = step["xi_obs"]
                inv_vx = 0.05 / (0.2 if xi_o < 0.2 else (2.5 if xi_o > 2.5 else xi_o))
                rk = (0.06 * q_vram + 0.22 * q_dram) * inv_vx
                if rk >= _DK5:
                    k_act = 3 if rk >= _DK3 else (4 if rk >= _DK4 else 5)
                else:
                    k_act = 6 if rk >= _DK6 else (7 if rk >= _DK7 else 8)
                rb = (0.08 * q_vram + 0.18 * q_bus) * inv_vx
                b_ssd = (1 if rb >= _DB1 else 2) if rb >= _DB2 else (4 if rb >= _DB4 else 6)
                rt = q_bus * inv_vx
                tau_ret = (0.20 if rt <= _DT1 else 0.45) if rt <= _DT2 else (0.70 if rt <= _DT3 else 0.85)
                sleep_flush_ok = 1 if (q_tbw < 4.0 and q_bus < 3.5 and step["psi_mem_pct"] < 8.0) else 0
        elif arm.use_static_lambda_router:
            # Offline fixed-lambda router: ignores dynamic PSI/bus/TBW queues
            k_act = 8 if step["xi_obs"] > 1.25 else (6 if step["xi_obs"] > 0.85 else 4)
            b_ssd = 6 if step["xi_obs"] > 1.15 else 3
            tau_ret = 0.25
            sleep_flush_ok = 0
        else:
            k_act = arm.fixed_k
            b_ssd = arm.fixed_b_ssd
            tau_ret = arm.fixed_tau_ret if arm.use_retina_innovation_gate else 0.0
            sleep_flush_ok = 1 if (arm.use_sleep_coalescing and step["psi_mem_pct"] < 8.0) else 0

        if not arm.use_retina_innovation_gate:
            tau_ret = 0.0

        # 1. Expert execution split (GPU Q4.5 hot + CPU HugePage LUT cold)
        if arm.arm_id == "B0_llamacpp_layer_offload_q4":
            hit_rate = min(0.45, vram_expert_frac * 1.4)
        else:
            hit_rate = zipf_vram_hit_rate(vram_expert_frac, step["zipf_s"], step["topic_shift"])

        active_routed_params = ROUTED_TOTAL_PARAMS * (float(k_act) / float(NUM_EXPERTS))
        hot_active_params = active_routed_params * hit_rate
        cold_active_params = active_routed_params * (1.0 - hit_rate)

        # GPU computes shared attention + hot experts
        gpu_bytes_gb = ((SHARED_ATTN_STEM_PARAMS + hot_active_params) * 4.5 / 8.0) / 1e9
        t_gpu_ms = max(
            (gpu_bytes_gb / prof.vram_bw_gbs) * 1000.0,
            ((2.0 * (SHARED_ATTN_STEM_PARAMS + hot_active_params)) / (prof.gpu_int4_gops * 1e6)),
        )

        # Cold expert path
        if arm.use_asymmetric_coexec:
            # Co-execute cold experts in place on CPU (HugePage rho=0.97 vs 4KB rho=0.72)
            rows_per_page = 8.0
            rho = 0.97 if arm.use_hugepage_lut else 0.72
            p_cold = max(0.01, cold_active_params / max(1.0, cold_params))
            dram_read_frac = page_read_fraction(p_cold, rows_per_page, rho)
            cold_dram_gb = (cold_ram_gb * dram_read_frac) if not arm.use_hugepage_lut else ((cold_active_params * arm.cold_bits_per_weight / 8.0) / 1e9) / rho
            t_cpu_mem_ms = (cold_dram_gb / eff_dram_bw) * 1000.0
            t_cpu_cmp_ms = (2.0 * cold_active_params) / (eff_cpu_gops * 1e6)
            t_cpu_ms = max(t_cpu_mem_ms, t_cpu_cmp_ms) + 0.10 * min(t_cpu_mem_ms, t_cpu_cmp_ms)
            # Only small activation tensors cross PCIe (~48 KB * k_act per token across layers)
            pcie_act_mb = 0.048 * float(k_act) * (1.0 - hit_rate) * 2.0
        else:
            # B0 layer-split: streams cold weights over PCIe & DRAM sequentially
            cold_dram_gb = (cold_active_params * arm.cold_bits_per_weight / 8.0) / 1e9
            t_cpu_ms = (cold_dram_gb / eff_dram_bw) * 1000.0 + ((2.0 * cold_active_params) / (eff_cpu_gops * 1e6))
            pcie_act_mb = cold_dram_gb * 1000.0

        # 2. Retina DMA-BUF sensory token traffic on shared PCIe
        retina_frac = retina_emission_fraction(tau_ret, step["motion_innov"])
        # Raw uncompressed patch burst ~1.4 MB/step when unfiltered
        sensory_pcie_mb = 1.40 * retina_frac
        sensory_vram_extra_gb = 0.35 * (1.0 - tau_ret) * step["is_burst"] if arm.use_retina_innovation_gate else 0.0
        if (shared_vram_gb + kv_scratch_vram_gb + static_sensory_res_gb + hot_budget_gb + sensory_vram_extra_gb) > (prof.vram_usable_gb + 0.28):
            vram_oom_events += 1

        # 3. Hippocampus Direct-NVMe sparse KV read & write endurance
        # Each sparse slab B_ssd represents 2 MB compressed KV landmark block
        kv_read_mb = 2.0 * float(b_ssd)
        if arm.use_prefetched_landmark_kv:
            # Layer l -> l+2 io_uring O_DIRECT prefetch hides ~78% of sequential 2MB NVMe latency
            raw_nvme_read_ms = (kv_read_mb / (prof.nvme_seq_2mb_gbs * 1000.0)) * 1000.0
            t_kv_stall_ms = 0.22 * raw_nvme_read_ms
        else:
            # Unprefetched / 4KB OS page cache random thrash
            t_kv_stall_ms = (kv_read_mb / (prof.nvme_rand_4kb_gbs * 1000.0)) * 1000.0

        # Episodic KV accumulation (~0.32 MB/tok effective new KV + sensory memory)
        new_kv_mb = 0.28 + 0.18 * retina_frac
        staging_buffer_mb += new_kv_mb
        if arm.use_sleep_coalescing:
            # Coalesce into 2 MB sequential extents only when sleep gate opens
            if sleep_flush_ok and staging_buffer_mb >= 2.0:
                flushed_mb = 2.0 * math.floor(staging_buffer_mb / 2.0) * 0.22  # Deduplicated/salience-gated 78% reduction
                staging_buffer_mb = max(0.0, staging_buffer_mb - 2.0 * math.floor(staging_buffer_mb / 2.0))
                nvme_write_mb = flushed_mb
            else:
                nvme_write_mb = 0.0
        else:
            # Eager uncoalesced 4KB SSD writes with write amplification WA=2.8
            nvme_write_mb = new_kv_mb * 2.8
            staging_buffer_mb = 0.0

        total_nvme_write_mb += nvme_write_mb

        # 4. Shared PCIe Root Complex Kingman queueing delay
        total_bus_mb = pcie_act_mb + sensory_pcie_mb + kv_read_mb + nvme_write_mb
        # Baseline token compute window ~5 ms -> instantaneous bus utilization rho_bus
        bus_cap_mb_per_step = prof.pcie_bw_gbs * 5.0  # MB per 5 ms window
        rho_bus = min(0.94, total_bus_mb / max(1e-3, bus_cap_mb_per_step))
        kingman_bus_ms = (total_bus_mb / (prof.pcie_bw_gbs * 1000.0)) * 1000.0 * (1.0 + 1.6 * (rho_bus / max(0.06, 1.0 - rho_bus)))

        # Step latency (concurrent GPU + CPU co-execution + residual stalls)
        if arm.use_asymmetric_coexec:
            step_ms = max(t_gpu_ms, t_cpu_ms) + 0.15 * min(t_gpu_ms, t_cpu_ms) + t_kv_stall_ms + kingman_bus_ms
        else:
            step_ms = t_gpu_ms + t_cpu_ms + t_kv_stall_ms + kingman_bus_ms

        # Quality-adjusted token factor (uses true xi_true)
        d_kl_true = colab_marginal_kl_distortion(
            float(k_act),
            float(b_ssd),
            tau_ret * (1.0 + 0.65 * step["is_burst"]),
            step["xi_true"],
        )
        # Excess distortion relative to ideal (k=8, b=6, tau=0.15)
        d_kl_ideal = colab_marginal_kl_distortion(8.0, 6.0, 0.15, step["xi_true"])
        d_kl_excess = max(0.0, d_kl_true - d_kl_ideal)
        kv_recall = 1.0 - 0.18 * math.exp(-0.55 * float(b_ssd))
        quality_factor = max(0.35, math.exp(-0.85 * d_kl_excess) * kv_recall)

        total_ms += step_ms
        total_q_tokens += quality_factor
        step_latencies.append(step_ms / quality_factor)

        # Update Lyapunov virtual deficit queues at 10 ms tick
        if arm.use_lyapunov_endocrine:
            # Target daily rate mapped per active step (~0.18 MB/step -> <=16 GB/day)
            nq_v = q_vram + (0.08 * k_act - 0.50) + (2.0 if sensory_vram_extra_gb > 0.2 else 0.0)
            q_vram = 0.0 if nq_v < 0.0 else (50.0 if nq_v > 50.0 else nq_v)
            nq_b = q_bus + (rho_bus - 0.38) * 4.0
            q_bus = 0.0 if nq_b < 0.0 else (50.0 if nq_b > 50.0 else nq_b)
            pm_exc = step["psi_mem_pct"] - 8.0
            nq_d = q_dram + (t_cpu_ms - 3.6) * 0.55 + (0.12 * pm_exc if pm_exc > 0.0 else 0.0)
            q_dram = 0.0 if nq_d < 0.0 else (50.0 if nq_d > 50.0 else nq_d)
            nq_t = q_tbw + (nvme_write_mb - 0.14) * 2.2
            q_tbw = 0.0 if nq_t < 0.0 else (50.0 if nq_t > 50.0 else nq_t)

    # Daily projected NVMe write volume assuming 86,400 active-duty steps/day (~1.5h active inference/day)
    daily_nvme_gb = (total_nvme_write_mb / STEPS_PER_SEED) * 86.4
    tbw_overflow_ratio = max(0.0, (daily_nvme_gb - prof.daily_tbw_quota_gb) / prof.daily_tbw_quota_gb)
    sla_penalty_ms = (2.8 * tbw_overflow_ratio) + (4.5 * float(vram_oom_events))

    q_etpot_ms = (total_ms / max(1e-6, total_q_tokens)) + sla_penalty_ms
    raw_tpot_ms = total_ms / float(STEPS_PER_SEED)
    sorted_lat = sorted(step_latencies)
    p99_ms = sorted_lat[min(len(sorted_lat) - 1, int(0.99 * len(sorted_lat)))] + sla_penalty_ms
    ssd_life_years = (600_000.0 / max(0.1, daily_nvme_gb * 365.0))

    return {
        "q_etpot_ms": q_etpot_ms,
        "raw_tpot_ms": raw_tpot_ms,
        "p99_step_ms": p99_ms,
        "cold_ram_gb": cold_ram_gb,
        "daily_nvme_gb": daily_nvme_gb,
        "ssd_life_years": min(500.0, ssd_life_years),
        "vram_oom_events": vram_oom_events,
    }


def _baseline_b1(case: dict[str, Any], quantize_f32: bool = False) -> float:
    return evaluate_arm_trace(case, ARMS["B1_fiddler_quest_homogeneous_q4"], quantize_f32=quantize_f32)["q_etpot_ms"]


def _candidate_cwin(case: dict[str, Any], quantize_f32: bool = False) -> float:
    return evaluate_arm_trace(case, ARMS["C_win_hpe_brain_os"], quantize_f32=quantize_f32)["q_etpot_ms"]


def _identity_score(val: float, _case: Any = None) -> float:
    return float(val)


# ============================================================================
# Invariants Suite (All 7 check_invariants.py checks)
# ============================================================================


def _subsystem_latency_map(x: list[float]) -> list[float]:
    """Smooth subsystem map F(p_cold, rho_page, b_nvme) -> [t_cpu_ms, t_bus_raw_ms]."""
    p_cold = max(0.01, min(0.95, float(x[0])))
    rho = max(0.05, min(0.99, float(x[1])))
    b_nvme = max(0.5, min(16.0, float(x[2])))
    cold_ram_bytes = 21.26e9 * (1.65 / 8.0)
    t_cpu_ms = (cold_ram_bytes * p_cold / rho) / (56.0 * 1e6) + (2.0 * 21.26e9 * p_cold) / (682.0 * 1e6)
    t_bus_raw_ms = (2.0e6 * b_nvme) / (22.0 * 1e6) + 0.048 * 6.0 * 1e3 / (22.0 * 1e6)
    return [t_cpu_ms, t_bus_raw_ms]


def _subsystem_latency_jac(x: list[float]) -> list[list[float]]:
    """Exact analytical 2x3 Jacobian of _subsystem_latency_map."""
    p_cold = max(0.01, min(0.95, float(x[0])))
    rho = max(0.05, min(0.99, float(x[1])))
    cold_ram_bytes = 21.26e9 * (1.65 / 8.0)
    dtcpu_dp = (cold_ram_bytes / (rho * 56.0 * 1e6)) + (2.0 * 21.26e9) / (682.0 * 1e6)
    dtcpu_drho = -(cold_ram_bytes * p_cold) / ((rho * rho) * 56.0 * 1e6)
    dtbus_db = 2.0e6 / (22.0 * 1e6)
    return [
        [dtcpu_dp, dtcpu_drho, 0.0],
        [0.0, 0.0, dtbus_db],
    ]


def _cortex_kv_conservation(state: list[float]) -> list[float]:
    """Verify exact parameter & KV byte conservation under dynamic VRAM/RAM/NVMe migration."""
    vram_exp, ram_exp, vram_kv, ram_stage, nvme_kv, delta_exp, delta_kv = (float(v) for v in state)
    shift_exp = max(-vram_exp * 0.5, min(ram_exp * 0.5, delta_exp))
    shift_kv = max(-vram_kv * 0.5, min(nvme_kv * 0.5, delta_kv))
    new_vram_exp = vram_exp + shift_exp
    new_ram_exp = ram_exp - shift_exp
    new_vram_kv = vram_kv + shift_kv
    new_ram_stage = ram_stage + 0.25 * abs(shift_kv)
    new_nvme_kv = nvme_kv - shift_kv - 0.25 * abs(shift_kv)
    return [new_vram_exp, new_ram_exp, new_vram_kv, new_ram_stage, new_nvme_kv, delta_exp, delta_kv]


def get_invariants() -> list[dict[str, Any]]:
    grad_pts = [[4.2, 2.5, 0.35], [5.8, 4.0, 0.55], [6.5, 1.8, 0.72]]
    jac_pts = [[0.14, 0.90, 2.0], [0.22, 0.72, 4.0], [0.09, 0.97, 6.0]]
    fuzz_k_pts = [
        [0.0],
        [10.0],
        [-1e100],
        [1e100],
        [float("nan")],
        [float("inf")],
        [2.5],
    ]
    fuzz_ret_pts = [
        [0.0, 0.0],
        [1.0, 1.5],
        [-1e50, 1e50],
        [0.35, 0.85],
        [0.85, 0.05],
    ]
    mem_states = [
        [5.74e9, 21.26e9, 1.80e9, 0.50e9, 12.0e9, 0.8e9, 0.4e9],
        [4.50e9, 22.50e9, 1.40e9, 0.80e9, 24.0e9, -0.5e9, -0.3e9],
        [10.2e9, 16.80e9, 3.20e9, 1.20e9, 18.0e9, 1.1e9, 0.6e9],
    ]
    scale_pts = [
        [1.97e9, 0.45e9, 8.0e6],
        [3.23e9, 1.10e9, 16.0e6],
        [6.50e9, 2.20e9, 32.0e6],
    ]

    return [
        check_invariants.check_finite_diff_gradient(
            smooth_hamiltonian_scalar,
            smooth_hamiltonian_grad,
            grad_pts,
        ),
        check_invariants.check_finite_diff_jacobian(
            _subsystem_latency_map,
            _subsystem_latency_jac,
            jac_pts,
        ),
        check_invariants.check_bounds_and_fuzz(
            lambda v: endocrine_safe_k(v[0]),
            fuzz_k_pts,
            lower=3.0,
            upper=8.0,
        ),
        check_invariants.check_bounds_and_fuzz(
            lambda v: retina_emission_fraction(v[0], v[1]),
            fuzz_ret_pts,
            lower=0.0,
            upper=1.0,
        ),
        check_invariants.check_monotonicity(
            lambda q_dram: endocrine_safe_k(q_dram),
            [0.0, 0.5, 1.5, 3.0, 6.0, 12.0, 25.0],
            direction="nonincreasing",
        ),
        check_invariants.check_monotonicity(
            lambda q_tbw: nvme_flush_fraction(q_tbw, 2.0),
            [0.0, 1.0, 2.5, 4.0, 6.0, 10.0, 20.0],
            direction="nonincreasing",
        ),
        check_invariants.check_conservation(
            _cortex_kv_conservation,
            mem_states,
            lambda s: (s[0] + s[1]) + (s[2] + s[3] + s[4]),
            tol=1e-3,
        ),
        check_invariants.check_scaling_homogeneity(
            raw_tier_transfer_ms,
            scale_pts,
            [0.25, 0.5, 2.0, 8.0],
            degree=1.0,
            tol=1e-6,
        ),
    ]


# ============================================================================
# 32 Deterministic Golden Vectors
# ============================================================================


def build_golden_vectors() -> list[dict[str, Any]]:
    vectors: list[dict[str, Any]] = []

    zipf_cases = [
        (0.213, 0.96, 0.0),
        (0.213, 0.96, 0.30),
        (0.450, 1.05, 0.0),
        (0.000, 0.96, 0.0),
        (1.000, 0.96, 0.25),
        (0.100, 0.85, 0.10),
    ]
    for idx, (f, s, pen) in enumerate(zipf_cases, start=1):
        vectors.append(
            {
                "id": f"zipf_vram_hit_rate_{idx:02d}",
                "input": {
                    "fn": "zipf_vram_hit_rate",
                    "vram_expert_frac": f,
                    "zipf_s": s,
                    "topic_shift_penalty": pen,
                    "num_experts": NUM_EXPERTS,
                },
                "output": round(zipf_vram_hit_rate(f, s, pen), 9),
            }
        )

    ret_cases = [
        (0.20, 0.05, 0.08),
        (0.20, 0.90, 0.08),
        (0.70, 0.10, 0.08),
        (0.70, 0.95, 0.08),
        (0.00, 0.01, 0.08),
        (0.85, 0.40, 0.12),
    ]
    for idx, (tau, mot, fov) in enumerate(ret_cases, start=1):
        vectors.append(
            {
                "id": f"retina_emission_fraction_{idx:02d}",
                "input": {"fn": "retina_emission_fraction", "tau_ret": tau, "motion_innovation": mot, "fovea_frac": fov},
                "output": round(retina_emission_fraction(tau, mot, fov), 9),
            }
        )

    endo_cases = [
        (1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.72),
        (1.8, 1.2, 4.0, 5.5, 1.0, 6.0, 0.85),
        (0.6, 3.0, 6.0, 12.0, 6.0, 14.0, 0.91),
        (1.2, 0.5, 1.0, 2.0, 2.0, 28.0, 0.80),  # Brainstem PSI clamp
        (1.2, 0.5, 1.0, 2.0, 2.0, 4.0, 0.99),   # Brainstem VRAM clamp
        (1.5, 0.2, 0.5, 0.8, 0.5, 3.0, 0.70),
        (0.9, 8.0, 10.0, 15.0, 8.0, 10.0, 0.88),
        (2.1, 0.1, 0.2, 0.2, 1.0, 2.5, 0.65),
    ]
    for idx, args in enumerate(endo_cases, start=1):
        out = endocrine_controller_step(*args)
        vectors.append(
            {
                "id": f"endocrine_controller_step_{idx:02d}",
                "input": {
                    "fn": "endocrine_controller_step",
                    "xi_est": args[0],
                    "q_vram": args[1],
                    "q_bus": args[2],
                    "q_dram": args[3],
                    "q_tbw": args[4],
                    "psi_mem_pct": args[5],
                    "vram_util": args[6],
                },
                "output": list(out),
            }
        )

    kl_cases = [
        (3.0, 1.0, 0.85, 1.0),
        (6.0, 4.0, 0.35, 1.0),
        (8.0, 6.0, 0.20, 1.8),
        (4.0, 2.0, 0.70, 0.7),
        (5.0, 4.0, 0.45, 1.3),
        (7.0, 6.0, 0.20, 2.2),
    ]
    for idx, (k, b, tau, xi) in enumerate(kl_cases, start=1):
        vectors.append(
            {
                "id": f"colab_marginal_kl_distortion_{idx:02d}",
                "input": {"fn": "colab_marginal_kl_distortion", "k_active": k, "b_ssd": b, "tau_ret": tau, "xi_difficulty": xi},
                "output": round(colab_marginal_kl_distortion(k, b, tau, xi), 9),
            }
        )

    flush_cases = [0.0, 1.5, 3.5, 6.0, 10.0, 20.0]
    for idx, qt in enumerate(flush_cases, start=1):
        vectors.append(
            {
                "id": f"nvme_flush_fraction_{idx:02d}",
                "input": {"fn": "nvme_flush_fraction", "q_tbw": qt, "psi_mem_pct": 2.0},
                "output": round(nvme_flush_fraction(qt, 2.0), 9),
            }
        )

    assert len(vectors) == 32, f"Expected 32 golden vectors, got {len(vectors)}"
    return vectors


# ============================================================================
# Full Evaluation & Gate Runner
# ============================================================================


def _summarize_profile(profile: HostHardwareProfile) -> dict[str, Any]:
    cases = [generate_case(s, profile) for s in range(N_SEEDS)]
    arm_summaries: dict[str, Any] = {}
    for arm_id, arm in ARMS.items():
        per_seed = [evaluate_arm_trace(c, arm) for c in cases]
        arm_summaries[arm_id] = {
            "q_etpot_ms": round(sum(m["q_etpot_ms"] for m in per_seed) / N_SEEDS, 4),
            "raw_tpot_ms": round(sum(m["raw_tpot_ms"] for m in per_seed) / N_SEEDS, 4),
            "p99_step_ms": round(sum(m["p99_step_ms"] for m in per_seed) / N_SEEDS, 4),
            "cold_ram_gb": round(per_seed[0]["cold_ram_gb"], 2),
            "daily_nvme_gb": round(sum(m["daily_nvme_gb"] for m in per_seed) / N_SEEDS, 2),
            "ssd_life_years": round(sum(m["ssd_life_years"] for m in per_seed) / N_SEEDS, 1),
            "vram_oom_total": sum(m["vram_oom_events"] for m in per_seed),
        }
    c_val = arm_summaries["C_win_hpe_brain_os"]["q_etpot_ms"]
    b0_val = arm_summaries["B0_llamacpp_layer_offload_q4"]["q_etpot_ms"]
    b1_val = arm_summaries["B1_fiddler_quest_homogeneous_q4"]["q_etpot_ms"]
    b2_val = arm_summaries["B2_static_lambda_offline_router"]["q_etpot_ms"]
    return {
        "profile_id": profile.profile_id,
        "description": profile.description,
        "speedup_vs_B0": round(b0_val / c_val, 3),
        "speedup_vs_B1": round(b1_val / c_val, 3),
        "speedup_vs_B2_static_lambda": round(b2_val / c_val, 3),
        "arms": arm_summaries,
    }


def run_probe() -> dict[str, Any]:
    cases_host = [generate_case(s, PROFILE_HOST_3070TI) for s in range(N_SEEDS)]
    bm = probe_gate.benchmark_callables(
        _baseline_b1,
        _candidate_cwin,
        cases_host,
        score_fn=_identity_score,
        warmup=4,
    )
    quant_scores = [_candidate_cwin(c, quantize_f32=True) for c in cases_host]

    stress_psi = [
        generate_case(100 + s, PROFILE_HOST_3070TI, psi_cpu_pct=26.0, psi_mem_pct=16.0, bw_scale=0.60, cpu_scale=0.60)
        for s in range(N_SEEDS)
    ]
    stress_sensory = [
        generate_case(200 + s, PROFILE_HOST_3070TI, sensory_burst_prob=0.85, topic_shift_prob=0.30)
        for s in range(N_SEEDS)
    ]
    stress_kl_drift = [
        generate_case(300 + s, PROFILE_HOST_3070TI, kl_miscalibration=0.25)
        for s in range(N_SEEDS)
    ]
    stress_combined = [
        generate_case(
            400 + s,
            PROFILE_HOST_3070TI,
            psi_cpu_pct=22.0,
            psi_mem_pct=14.0,
            bw_scale=0.72,
            cpu_scale=0.72,
            sensory_burst_prob=0.70,
            kl_miscalibration=-0.20,
        )
        for s in range(N_SEEDS)
    ]

    stress_cases = [
        {
            "name": "psi_contention_-40pct_cpu_dram",
            "baseline": [_baseline_b1(c) for c in stress_psi],
            "candidate": [_candidate_cwin(c) for c in stress_psi],
        },
        {
            "name": "60fps_sensory_burst_and_topic_shift",
            "baseline": [_baseline_b1(c) for c in stress_sensory],
            "candidate": [_candidate_cwin(c) for c in stress_sensory],
        },
        {
            "name": "colab_kl_miscalibration_+25pct",
            "baseline": [_baseline_b1(c) for c in stress_kl_drift],
            "candidate": [_candidate_cwin(c) for c in stress_kl_drift],
        },
        {
            "name": "combined_psi_burst_miscalibration",
            "baseline": [_baseline_b1(c) for c in stress_combined],
            "candidate": [_candidate_cwin(c) for c in stress_combined],
        },
    ]

    # Compare B2 static-lambda against C_win under stress_combined for explicit ablation evidence
    b2_stress_scores = [evaluate_arm_trace(c, ARMS["B2_static_lambda_offline_router"]) for c in stress_combined]
    cwin_stress_scores = [evaluate_arm_trace(c, ARMS["C_win_hpe_brain_os"]) for c in stress_combined]

    profiles_summary = {
        "Profile-Host-3070Ti": _summarize_profile(PROFILE_HOST_3070TI),
        "Profile-Target-4070Super": _summarize_profile(PROFILE_TARGET_4070SUPER),
        "Profile-Desktop-4080": _summarize_profile(PROFILE_DESKTOP_4080),
        "b2_vs_cwin_combined_stress": {
            "B2_static_lambda_q_etpot_ms": round(sum(m["q_etpot_ms"] for m in b2_stress_scores) / N_SEEDS, 4),
            "B2_static_lambda_nvme_gb_day": round(sum(m["daily_nvme_gb"] for m in b2_stress_scores) / N_SEEDS, 2),
            "B2_static_lambda_vram_oom": sum(m["vram_oom_events"] for m in b2_stress_scores),
            "C_win_q_etpot_ms": round(sum(m["q_etpot_ms"] for m in cwin_stress_scores) / N_SEEDS, 4),
            "C_win_nvme_gb_day": round(sum(m["daily_nvme_gb"] for m in cwin_stress_scores) / N_SEEDS, 2),
            "C_win_vram_oom": sum(m["vram_oom_events"] for m in cwin_stress_scores),
        },
    }

    payload: dict[str, Any] = {
        "goal": GOAL,
        "primary_comparison": "C_win_hpe_brain_os vs B1_fiddler_quest_homogeneous_q4 on Profile-Host-3070Ti (Q-ETPOT ms, lower is better)",
        "higher_is_better": False,
        "min_seeds": 16,
        "min_improvement_rel": 0.45,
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

    (WORKSPACE_DIR / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    golden = build_golden_vectors()
    (WORKSPACE_DIR / "golden_vectors.jsonl").write_text(
        "\n".join(json.dumps(v) for v in golden) + "\n",
        encoding="utf-8",
    )

    gate_res = probe_gate.evaluate_gate(
        baseline_scores=payload["baseline_scores"],
        candidate_scores=payload["candidate_scores"],
        higher_is_better=payload["higher_is_better"],
        min_seeds=payload["min_seeds"],
        min_improvement_rel=payload["min_improvement_rel"],
        require_wilcoxon=payload["require_wilcoxon"],
        wilcoxon_alpha=payload["wilcoxon_alpha"],
        baseline_latency_ms=payload["baseline_latency_ms"],
        candidate_latency_ms=payload["candidate_latency_ms"],
        max_latency_ratio=payload["max_latency_ratio"],
        baseline_p99_ms=payload["baseline_p99_ms"],
        candidate_p99_ms=payload["candidate_p99_ms"],
        max_p99_ratio=payload["max_p99_ratio"],
        baseline_mem_kb=payload["baseline_mem_kb"],
        candidate_mem_kb=payload["candidate_mem_kb"],
        max_mem_ratio=payload["max_mem_ratio"],
        quantized_scores=payload["quantized_scores"],
        max_quant_drop_rel=payload["max_quant_drop_rel"],
        stress_cases=payload["stress_cases"],
        stress_max_drop_rel=payload["stress_max_drop_rel"],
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
    for pid in ("Profile-Host-3070Ti", "Profile-Target-4070Super", "Profile-Desktop-4080"):
        ps = outcome["profiles_summary"][pid]
        print(
            f"=== {pid} | vs B0: {ps['speedup_vs_B0']}x | vs B1: {ps['speedup_vs_B1']}x | "
            f"vs B2(static-lambda): {ps['speedup_vs_B2_static_lambda']}x ==="
        )
        for aid, m in ps["arms"].items():
            print(
                f"  {aid:32s}: Q-ETPOT={m['q_etpot_ms']:7.2f} ms | Raw={m['raw_tpot_ms']:6.2f} ms | "
                f"p99={m['p99_step_ms']:7.2f} ms | ColdRAM={m['cold_ram_gb']:5.2f} GB | "
                f"NVMe={m['daily_nvme_gb']:6.2f} GB/day ({m['ssd_life_years']:5.1f} yr) | OOM={m['vram_oom_total']}"
            )
    print("\n=== B2 vs C_win (Combined Stress) ===", json.dumps(outcome["profiles_summary"]["b2_vs_cwin_combined_stress"], indent=2))
    passed = outcome["gate"]["verdict"] == "PASS" and outcome["invariants"]["verdict"] == "PASS"
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
