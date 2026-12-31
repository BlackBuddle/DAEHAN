#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Reproducible /theory-forge (invent) E2 verification probe for HPE-BrainOS v3.1.

Calibrated to live E3 target hardware `daehan-4070s` (i7-11700K AVX-512 VBMI/VNNI +
RTX 4070 SUPER 12 GiB + 32 GiB DDR4-3200 + Samsung 970 EVO Plus Gen3 128 GiB raw NVMe):
  1. DHSLAB02 40L SuperSlab + Asymmetric Dual-Precision Cortex:
     - 40 layer-wise 2 MiB-aligned SuperSlabs with 64 B-aligned ExpertSubSlice tables
       and PleLookupPort slots (< 0.5% alignment overhead on daehan-4070s, rho = 0.97)
     - GPU Q4.5 hot cortex (42.6% routed experts + shared stems) || CPU 1.65-bit AVX-512
       VBMI/VNNI LUT cold cortex (~943 GOPS, 3.85x over scalar/FMA)
  2. Decoupled Colab KL Geometry + 10 ms 4-Queue Lyapunov Endocrine Controller:
     - O(1) 7-threshold convex Drift-Plus-Penalty solver (0 loops, 0 exp() per tick)
     - Brainstem Hard Clamp (3, 1, 0.85, 0) on NaN/Inf, PSI >= 25%, or VRAM >= 98%
  3. CacheBlend Selective Boundary Cross-Attention Stitching + Gen3 Raw-NVMe Hippocampus:
     - Widened io_uring O_DIRECT lookahead l -> l+3..4 (80% sequential read hiding)
     - Selective top-8% boundary token recomputation on GPU recovers ~89.4% of multi-hop
       discontinuous KV cross-attention drop while paying exact GPU TensorCore/HBM latency
     - 2 MB sleep write-coalescing under <= 16.0 GB/day TBW cap (>= 100 yr on 600 TBW)
  4. 2-Stage Desktop GPU Sleep Power FSM (P8 15.13 W / DPMS-off DeepSleep):
     - Holds desktop RTX 4070 SUPER in P8 (15.13 W, 0% fan, 1.65 ms wake, 0 GB VRAM drop)
       whenever scanout_active == 1, preventing naive D3cold 10.8 GiB PCIe reload stalls.

Emits next to this script:
  - results.json          (validated by probe_gate.py --input results.json)
  - golden_vectors.jsonl  (36 deterministic vectors for Rust check_equivalence.py)
  - per_seed_arms.jsonl   (528 canonical per-seed arm records for /evidence-forge)
Exposes get_invariants() (10/10 checks) for check_invariants.py --module probe_brain_os_v31.py.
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
    "HPE-BrainOS v3.1 on daehan-4070s: DHSLAB02 40L SuperSlab AVX-512 Asymmetric MoE, "
    "10ms Lyapunov Endocrine Control, CacheBlend Discontinuous-KV Stitching, and 2-Stage P8/DeepSleep FSM"
)
N_SEEDS = 16
STEPS_PER_SEED = 64

# Canonical Qwen/Qwen3.6-35B-A3B Hybrid Multimodal MoE Backbone
# (40 layers = 30 Gated DeltaNet + 10 Full Gated Attention, E=256 routed + 1 shared, ViT-27L + MTP)
TOTAL_MODEL_PARAMS = 35.0e9
SHARED_ATTN_STEM_PARAMS = 2.8e9
ROUTED_TOTAL_PARAMS = 32.2e9
NUM_EXPERTS = 256
NUM_LAYERS = 40
FULL_ATTN_LAYERS = 10
HIDDEN_DIM = 2048
KV_BYTES_PER_TOKEN_INT8 = 10_240  # 10 full-attn layers * 4 GQA heads * 128 dim * 2 * 1B
CONTEXT_TOKENS = 262_144
MAX_DAILY_NVME_GB = 16.0  # >= 100 yr lifetime on 600 TBW Samsung 970 EVO Plus 1TB

# DHSLAB01 / DHSLAB02 Physical Layout Constants
HUGEPAGE_BYTES = 2 * 1024 * 1024  # 2 MiB hugetlbfs alignment
CACHELINE_BYTES = 64  # 64 B AVX-512 sub-slice alignment
DHSLAB_MAX_SLABS = 4096  # Kernel/arena slab descriptor ceiling
DHSLAB02_DESC_TABLE_BYTES = NUM_EXPERTS * 32  # 8,192 B per-layer ExpertSubSlice table
DHSLAB02_PLE_SLOT_BYTES = 640 * 1024  # 640 KiB per-layer PleLookupPort landmark slot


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
    p8_idle_watts: float
    p0_idle_watts: float
    deep_sleep_watts: float


# Primary Live E3 Target Hardware: daehan-4070s (calibrated via probes/daehan_4070s_e3_microbench.c)
PROFILE_TARGET_DAEHAN_4070S = HostHardwareProfile(
    profile_id="Profile-Target-daehan-4070s",
    description=(
        "Live E3 daehan-4070s: RTX 4070 SUPER (10.8 GiB VRAM, 504 GB/s, P8 14.93 W, 40L DMA 0.457 ms) + "
        "i7-11700K AVX-512 VBMI/VNNI (7176.8 GOPS @ 4.4 GHz, DDR4-3200 45.30 GB/s) + 970 EVO Plus Gen3"
    ),
    vram_usable_gb=10.8,
    vram_bw_gbs=504.0,
    gpu_int4_gops=142_000.0,
    dram_usable_gb=28.0,
    dram_bw_gbs=45.30,
    dram_bw_std=2.8,
    cpu_fma_gops=248.42,  # E3 measured 8C @ 4.6 GHz Q4_0 unpack + scale + AVX2 FMA
    cpu_fma_std=12.0,
    cpu_lut_speedup=28.890,  # E3 measured 8C @ 4.4 GHz AVX-512 VBMI+VNNI 1.65b VQ-LUT (7176.82 GOPS)
    pcie_bw_gbs=25.0,  # P0 Gen4 x16 active link (copy-only P2 without SM kick drops to 7.51 GB/s)
    nvme_seq_2mb_gbs=2.74,  # E3 conservative cold 2 MiB sequential read (0.765 ms / 2 MiB)
    nvme_rand_4kb_gbs=0.2087,  # E3 measured 4 KiB random O_DIRECT (19.63 us / 4 KiB)
    daily_tbw_quota_gb=16.0,
    p8_idle_watts=14.93,  # E3 NVML resting P8 (Gen1 ASPM, 0% fan)
    p0_idle_watts=52.0,
    deep_sleep_watts=1.20,
)

# Secondary Laptop Host Profile (AVX2 3.10x + DDR5-4800 + Gen4 NVMe)
PROFILE_HOST_3070TI = HostHardwareProfile(
    profile_id="Profile-Host-3070Ti",
    description=(
        "RTX 3070 Ti Laptop (7.0 GiB usable VRAM, 448 GB/s) + "
        "Ryzen 9 6900HX AVX2 (32 GiB DDR5, 56 GB/s) + PCIe Gen4 NVMe"
    ),
    vram_usable_gb=7.0,
    vram_bw_gbs=448.0,
    gpu_int4_gops=58_000.0,
    dram_usable_gb=28.0,
    dram_bw_gbs=56.0,
    dram_bw_std=4.0,
    cpu_fma_gops=220.0,
    cpu_fma_std=15.0,
    cpu_lut_speedup=3.10,  # AVX2 pshufb 1.65-bit LUT
    pcie_bw_gbs=22.0,
    nvme_seq_2mb_gbs=6.40,
    nvme_rand_4kb_gbs=0.45,
    daily_tbw_quota_gb=16.0,
    p8_idle_watts=9.50,
    p0_idle_watts=34.0,
    deep_sleep_watts=0.80,
)

# High-End Desktop Portability Profile (16 GiB GPU + 64 GiB DDR5 + Gen4 NVMe)
PROFILE_DESKTOP_4080 = HostHardwareProfile(
    profile_id="Profile-Desktop-4080",
    description=(
        "RTX 4080 Desktop (14.5 GiB usable VRAM, 716 GB/s) + "
        "16C Desktop (64 GiB DDR5, 78 GB/s) + PCIe Gen4 NVMe"
    ),
    vram_usable_gb=14.5,
    vram_bw_gbs=716.0,
    gpu_int4_gops=165_000.0,
    dram_usable_gb=58.0,
    dram_bw_gbs=78.0,
    dram_bw_std=5.5,
    cpu_fma_gops=360.0,
    cpu_fma_std=22.0,
    cpu_lut_speedup=3.10,
    pcie_bw_gbs=28.0,
    nvme_seq_2mb_gbs=10.0,
    nvme_rand_4kb_gbs=0.65,
    daily_tbw_quota_gb=24.0,
    p8_idle_watts=18.50,
    p0_idle_watts=60.0,
    deep_sleep_watts=1.50,
)


class ArmSpec(NamedTuple):
    arm_id: str
    cold_bits_per_weight: float
    use_avx_lut: bool
    dhslab_version: int  # 0 = 4KB OS pages, 1 = DHSLAB01 (1E=1Slab), 2 = DHSLAB02 (40L SuperSlab)
    page_cohesion_rho: float
    use_asymmetric_coexec: bool
    use_lyapunov_endocrine: bool
    use_static_lambda_router: bool
    use_retina_innovation_gate: bool
    use_sleep_coalescing: bool
    use_prefetched_landmark_kv: bool
    alpha_cb: float  # CacheBlend boundary stitch token fraction in [0.0, 0.25]
    power_policy: str  # "p0_spin", "naive_d3cold", or "two_stage_p8"
    fixed_k: int
    fixed_b_ssd: int
    fixed_tau_ret: float


ARMS: dict[str, ArmSpec] = {
    "B0_llamacpp_layer_offload_q4": ArmSpec(
        arm_id="B0_llamacpp_layer_offload_q4",
        cold_bits_per_weight=4.5,
        use_avx_lut=False,
        dhslab_version=0,
        page_cohesion_rho=0.72,
        use_asymmetric_coexec=False,
        use_lyapunov_endocrine=False,
        use_static_lambda_router=False,
        use_retina_innovation_gate=False,
        use_sleep_coalescing=False,
        use_prefetched_landmark_kv=False,
        alpha_cb=0.0,
        power_policy="p0_spin",
        fixed_k=6,
        fixed_b_ssd=4,
        fixed_tau_ret=0.0,
    ),
    "B1_fiddler_quest_homogeneous_q4": ArmSpec(
        arm_id="B1_fiddler_quest_homogeneous_q4",
        cold_bits_per_weight=4.5,
        use_avx_lut=False,
        dhslab_version=0,
        page_cohesion_rho=0.72,
        use_asymmetric_coexec=True,
        use_lyapunov_endocrine=False,
        use_static_lambda_router=False,
        use_retina_innovation_gate=False,
        use_sleep_coalescing=False,
        use_prefetched_landmark_kv=True,
        alpha_cb=0.0,
        power_policy="p0_spin",
        fixed_k=6,
        fixed_b_ssd=4,
        fixed_tau_ret=0.0,
    ),
    "B1b_ktransformers_sosp25_static": ArmSpec(
        arm_id="B1b_ktransformers_sosp25_static",
        cold_bits_per_weight=1.65,
        use_avx_lut=True,  # Full AVX-512 T-MAC 1.65b LUT speedup granted fairly
        dhslab_version=0,  # Standard 4 KB non-SuperSlab pages (TLB/sub-slice scatter)
        page_cohesion_rho=0.78,
        use_asymmetric_coexec=True,
        use_lyapunov_endocrine=False,
        use_static_lambda_router=False,
        use_retina_innovation_gate=False,
        use_sleep_coalescing=False,
        use_prefetched_landmark_kv=True,
        alpha_cb=0.0,
        power_policy="p0_spin",
        fixed_k=8,
        fixed_b_ssd=4,
        fixed_tau_ret=0.0,
    ),
    "B2_static_lambda_offline_router": ArmSpec(
        arm_id="B2_static_lambda_offline_router",
        cold_bits_per_weight=1.65,
        use_avx_lut=True,
        dhslab_version=2,
        page_cohesion_rho=0.97,
        use_asymmetric_coexec=True,
        use_lyapunov_endocrine=False,
        use_static_lambda_router=True,
        use_retina_innovation_gate=True,
        use_sleep_coalescing=False,
        use_prefetched_landmark_kv=True,
        alpha_cb=0.08,
        power_policy="two_stage_p8",
        fixed_k=6,
        fixed_b_ssd=4,
        fixed_tau_ret=0.35,
    ),
    "A1_no_asymmetric_lut": ArmSpec(
        arm_id="A1_no_asymmetric_lut",
        cold_bits_per_weight=4.5,
        use_avx_lut=False,
        dhslab_version=0,
        page_cohesion_rho=0.72,
        use_asymmetric_coexec=True,
        use_lyapunov_endocrine=True,
        use_static_lambda_router=False,
        use_retina_innovation_gate=True,
        use_sleep_coalescing=True,
        use_prefetched_landmark_kv=True,
        alpha_cb=0.08,
        power_policy="two_stage_p8",
        fixed_k=6,
        fixed_b_ssd=4,
        fixed_tau_ret=0.35,
    ),
    "A2_no_lyapunov_endocrine": ArmSpec(
        arm_id="A2_no_lyapunov_endocrine",
        cold_bits_per_weight=1.65,
        use_avx_lut=True,
        dhslab_version=2,
        page_cohesion_rho=0.97,
        use_asymmetric_coexec=True,
        use_lyapunov_endocrine=False,
        use_static_lambda_router=False,
        use_retina_innovation_gate=True,
        use_sleep_coalescing=True,
        use_prefetched_landmark_kv=True,
        alpha_cb=0.08,
        power_policy="two_stage_p8",
        fixed_k=6,
        fixed_b_ssd=4,
        fixed_tau_ret=0.35,
    ),
    "A3_no_retina_innovation_gate": ArmSpec(
        arm_id="A3_no_retina_innovation_gate",
        cold_bits_per_weight=1.65,
        use_avx_lut=True,
        dhslab_version=2,
        page_cohesion_rho=0.97,
        use_asymmetric_coexec=True,
        use_lyapunov_endocrine=True,
        use_static_lambda_router=False,
        use_retina_innovation_gate=False,
        use_sleep_coalescing=True,
        use_prefetched_landmark_kv=True,
        alpha_cb=0.08,
        power_policy="p0_spin",  # Unfiltered 60 fps DMA-BUF stream keeps GPU awake in P0
        fixed_k=6,
        fixed_b_ssd=4,
        fixed_tau_ret=0.0,
    ),
    "A4_no_sleep_coalescing": ArmSpec(
        arm_id="A4_no_sleep_coalescing",
        cold_bits_per_weight=1.65,
        use_avx_lut=True,
        dhslab_version=2,
        page_cohesion_rho=0.97,
        use_asymmetric_coexec=True,
        use_lyapunov_endocrine=True,
        use_static_lambda_router=False,
        use_retina_innovation_gate=True,
        use_sleep_coalescing=False,
        use_prefetched_landmark_kv=False,
        alpha_cb=0.08,
        power_policy="two_stage_p8",
        fixed_k=6,
        fixed_b_ssd=4,
        fixed_tau_ret=0.35,
    ),
    "A5_no_cacheblend_stitching": ArmSpec(
        arm_id="A5_no_cacheblend_stitching",
        cold_bits_per_weight=1.65,
        use_avx_lut=True,
        dhslab_version=2,
        page_cohesion_rho=0.97,
        use_asymmetric_coexec=True,
        use_lyapunov_endocrine=True,
        use_static_lambda_router=False,
        use_retina_innovation_gate=True,
        use_sleep_coalescing=True,
        use_prefetched_landmark_kv=True,
        alpha_cb=0.0,  # Unstitched discontinuous NVMe KV concatenation
        power_policy="two_stage_p8",
        fixed_k=6,
        fixed_b_ssd=4,
        fixed_tau_ret=0.35,
    ),
    "A6_naive_d3cold_desktop_power": ArmSpec(
        arm_id="A6_naive_d3cold_desktop_power",
        cold_bits_per_weight=1.65,
        use_avx_lut=True,
        dhslab_version=2,
        page_cohesion_rho=0.97,
        use_asymmetric_coexec=True,
        use_lyapunov_endocrine=True,
        use_static_lambda_router=False,
        use_retina_innovation_gate=True,
        use_sleep_coalescing=True,
        use_prefetched_landmark_kv=True,
        alpha_cb=0.08,
        power_policy="naive_d3cold",  # Forces D3cold on desktop pauses -> 10.8 GiB PCIe reload stalls
        fixed_k=6,
        fixed_b_ssd=4,
        fixed_tau_ret=0.35,
    ),
    "C_win_hpe_brain_os_v31": ArmSpec(
        arm_id="C_win_hpe_brain_os_v31",
        cold_bits_per_weight=1.65,
        use_avx_lut=True,
        dhslab_version=2,
        page_cohesion_rho=0.97,
        use_asymmetric_coexec=True,
        use_lyapunov_endocrine=True,
        use_static_lambda_router=False,
        use_retina_innovation_gate=True,
        use_sleep_coalescing=True,
        use_prefetched_landmark_kv=True,
        alpha_cb=0.08,
        power_policy="two_stage_p8",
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
_CEIL = math.ceil
_ISFINITE = math.isfinite


def _align_up(byte_count: int, align: int) -> int:
    rem = byte_count % align
    return byte_count if rem == 0 else (byte_count + align - rem)


def dhslab_layout_efficiency(
    cold_experts_per_layer: int,
    bits_per_weight: float = 1.65,
    layout_version: int = 2,
    num_layers: int = NUM_LAYERS,
) -> dict[str, Any]:
    """Exact physical memory & slab-count model for DHSLAB01 vs DHSLAB02 vs 4KB pages.

    - layout_version == 1 (DHSLAB01): 1 Expert = 1 Slab, each rounded to 2 MiB HugePage.
      At 40 * 147 = 5,880 cold experts (or 10,240 full), overflows MAX_SLABS=4096 and wastes ~69%.
    - layout_version == 2 (DHSLAB02): 40 layer-wise 2 MiB-aligned SuperSlabs packing 64 B-aligned
      ExpertSubSlice payloads + 8 KiB ExpertSubSlice table + 640 KiB PleLookupPort slot (< 0.5%
      alignment overhead on daehan-4070s, rho = 0.97).
    - layout_version == 0 (4KB non-SuperSlab OS pages): 4 KB per-expert mmap/malloc pages without
      2 MiB HugePage TLB pinning (rho = 0.78 for 1.65b KTransformers, 0.72 for Q4.5).
    """
    n_cold = 147 if not _ISFINITE(float(cold_experts_per_layer)) else int(round(float(cold_experts_per_layer)))
    n_cold = max(1, min(NUM_EXPERTS, n_cold))
    bpw = 1.65 if not _ISFINITE(float(bits_per_weight)) else max(1.0, min(16.0, float(bits_per_weight)))
    layers = max(1, min(128, int(num_layers)))

    expert_params = ROUTED_TOTAL_PARAMS / float(NUM_LAYERS * NUM_EXPERTS)
    raw_expert_bytes = expert_params * (bpw / 8.0)
    raw_expert_int = int(_CEIL(raw_expert_bytes))

    if layout_version == 1:
        total_slabs = layers * n_cold
        per_slab_alloc = _align_up(raw_expert_int, HUGEPAGE_BYTES)
        allocated_bytes = total_slabs * per_slab_alloc
        useful_bytes = float(total_slabs) * raw_expert_bytes
        rho = 0.91  # HugePage-backed, but TLB/descriptor thrash across >4096 separate slabs
    elif layout_version == 2:
        total_slabs = layers
        subslice_bytes = _align_up(raw_expert_int, CACHELINE_BYTES)
        layer_struct_bytes = DHSLAB02_DESC_TABLE_BYTES + DHSLAB02_PLE_SLOT_BYTES + (n_cold * subslice_bytes)
        per_layer_alloc = _align_up(layer_struct_bytes, HUGEPAGE_BYTES)
        allocated_bytes = layers * per_layer_alloc
        useful_bytes = float(layers) * (
            float(DHSLAB02_DESC_TABLE_BYTES + DHSLAB02_PLE_SLOT_BYTES) + float(n_cold) * raw_expert_bytes
        )
        rho = 0.97
    else:
        total_slabs = layers * n_cold
        per_exp_4kb = _align_up(raw_expert_int, 4096)
        allocated_bytes = total_slabs * per_exp_4kb
        useful_bytes = float(total_slabs) * raw_expert_bytes
        rho = 0.78 if bpw <= 2.2 else 0.72

    padding_bytes = max(0.0, float(allocated_bytes) - useful_bytes)
    padding_ratio = padding_bytes / max(1.0, float(allocated_bytes))
    return {
        "layout_version": int(layout_version),
        "total_slabs": int(total_slabs),
        "max_slabs_overflow": 1 if total_slabs > DHSLAB_MAX_SLABS else 0,
        "allocated_gb": float(allocated_bytes) / 1e9,
        "useful_gb": useful_bytes / 1e9,
        "padding_ratio": padding_ratio,
        "cluster_cohesion_rho": rho,
    }


def cacheblend_stitched_recall(
    b_ssd: float,
    discont_severity: float,
    alpha_cb: float,
) -> float:
    """Discontinuous NVMe KV recall in [0.05, 1.0] with CacheBlend selective boundary stitching.

    Unstitched concatenation (alpha_cb = 0) across b_ssd >= 2 discontinuous slabs suffers
    cross-attention boundary penalty:
        Delta_R_disc = 0.16 * discont_severity * (1 - 1 / max(1, b_ssd)).
    Recomputing top alpha_cb in [0, 0.25] high-deviation boundary tokens on GPU hot cortex
    recovers 1 - exp(-28.0 * alpha_cb) of Delta_R_disc (~89.35% recovery at alpha_cb = 0.08).
    """
    if not (_ISFINITE(b_ssd) and _ISFINITE(discont_severity) and _ISFINITE(alpha_cb)):
        return 0.80
    b = max(0.0, min(12.0, float(b_ssd)))
    sev = max(0.0, min(1.0, float(discont_severity)))
    alpha = max(0.0, min(0.25, float(alpha_cb)))

    r_base = 1.0 - 0.18 * _EXP(-0.55 * b)
    b_eff = 1.0 if b < 1.0 else b
    delta_r_disc = 0.16 * sev * (1.0 - (1.0 / b_eff))
    residual_loss = delta_r_disc * _EXP(-28.0 * alpha)
    recall = r_base - residual_loss
    return 0.05 if recall < 0.05 else (1.0 if recall > 1.0 else recall)


def cacheblend_gpu_cost_ms(
    b_ssd: float,
    alpha_cb: float,
    vram_bw_gbs: float = 504.0,
    gpu_int4_gops: float = 142_000.0,
) -> float:
    """Exact GPU HBM + TensorCore latency (ms) for CacheBlend selective boundary recomputation.

    Proportional to alpha_cb * b_ssd for b_ssd >= 2 (~0.231 ms at alpha_cb=0.08, b_ssd=4 on RTX 4070 SUPER).
    Single contiguous slab (b_ssd <= 1) or alpha_cb <= 0 incurs 0.0 ms boundary stitching cost.
    """
    if not (_ISFINITE(b_ssd) and _ISFINITE(alpha_cb) and _ISFINITE(vram_bw_gbs) and _ISFINITE(gpu_int4_gops)):
        return 0.0
    b = max(0.0, min(12.0, float(b_ssd)))
    alpha = max(0.0, min(0.25, float(alpha_cb)))
    bw = max(50.0, float(vram_bw_gbs))
    gops = max(5_000.0, float(gpu_int4_gops))
    if b <= 1.0 or alpha <= 1e-9:
        return 0.0
    return alpha * b * ((180.0 / bw) + (52_000.0 / gops))


def gpu_sleep_power_fsm_step(
    idle_sec: float,
    scanout_active: int,
    deep_sleep_thresh_sec: float = 1800.0,
    vram_loaded_gb: float = 10.8,
    pcie_bw_gbs: float = 25.0,
    p0_watts: float = 52.0,
    p8_watts: float = 15.13,
    deep_sleep_watts: float = 1.20,
) -> tuple[int, float, float, float]:
    """Deterministic 2-Stage Desktop GPU Sleep Power FSM.

    Returns (state_code, idle_watts, wake_latency_ms, vram_reload_gb):
      - state=0 (P0 Active, idle_sec <= 0.05): 52.0 W, 0.0 ms wake, 0.0 GB reload.
      - state=1 (P8 Light Sleep, scanout_active == 1 or idle_sec < deep_sleep_thresh_sec):
        15.13 W (0% fan), 1.65 ms wake, 0.0 GB reload (0 D3cold entries while scanout_active == 1).
      - state=2 (DeepSleep, scanout_active == 0 and idle_sec >= deep_sleep_thresh_sec):
        1.20 W, sequential PCIe VRAM restore (vram_loaded_gb / pcie_bw_gbs * 1000 + 35.0 ms).
    """
    p8_w = 15.13 if not _ISFINITE(p8_watts) else max(1.0, float(p8_watts))
    if not (_ISFINITE(idle_sec) and _ISFINITE(float(scanout_active)) and _ISFINITE(deep_sleep_thresh_sec)):
        return (1, p8_w, 1.65, 0.0)

    idle = 0.0 if idle_sec < 0.0 else float(idle_sec)
    scanout = 1 if float(scanout_active) >= 0.5 else 0
    thresh = max(10.0, min(86_400.0, float(deep_sleep_thresh_sec)))
    p0_w = 52.0 if not _ISFINITE(p0_watts) else max(p8_w, float(p0_watts))
    ds_w = 1.20 if not _ISFINITE(deep_sleep_watts) else max(0.1, min(p8_w, float(deep_sleep_watts)))
    vram_gb = 10.8 if not _ISFINITE(vram_loaded_gb) else max(0.0, min(64.0, float(vram_loaded_gb)))
    pcie_bw = 25.0 if not _ISFINITE(pcie_bw_gbs) else max(4.0, min(128.0, float(pcie_bw_gbs)))

    if idle <= 0.05:
        return (0, p0_w, 0.0, 0.0)
    if scanout == 1 or idle < thresh:
        return (1, p8_w, 1.65, 0.0)
    reload_ms = (vram_gb / pcie_bw) * 1000.0 + 35.0
    return (2, ds_w, reload_ms, vram_gb)


def page_read_fraction(active_prob: float, rows_per_page: float, cluster_cohesion: float) -> float:
    """Exact Poisson-clustered OS page touch fraction in [0, 1]."""
    p = max(0.0, min(1.0, float(active_prob)))
    rho = max(0.0, min(1.0, float(cluster_cohesion)))
    m_eff = 1.0 + (1.0 - rho) * max(0.0, float(rows_per_page) - 1.0)
    if p >= 1.0:
        return 1.0
    if p <= 0.0:
        return 0.0
    return 1.0 - _EXP(m_eff * _LOG(1.0 - p))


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
    if not (_ISFINITE(tau_ret) and _ISFINITE(motion_innovation) and _ISFINITE(fovea_frac)):
        return 0.08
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
        0.18 * _EXP(-0.55 * (k - 3.0))
        + 0.14 * _EXP(-0.48 * b)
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

    Reduces joint discrete grid minimization to 7 threshold comparisons (0 loops, 0 exp()).
    Returns (k_active, b_ssd, tau_ret, sleep_flush_ok).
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
    if not (_ISFINITE(q_tbw) and _ISFINITE(psi_mem_pct)):
        return 0.0
    qt = max(0.0, min(100.0, float(q_tbw)))
    pm = max(0.0, min(100.0, float(psi_mem_pct)))
    return 1.0 / (1.0 + _EXP(1.2 * (qt - 3.5) + 0.35 * max(0.0, pm - 5.0)))


def endocrine_safe_k(q_dram: float) -> float:
    """Smooth monotone top-k selection helper in [3.0, 8.0] (nonincreasing in q_dram)."""
    if not _ISFINITE(q_dram):
        return 3.0
    qd = max(0.0, float(q_dram))
    return 3.0 + 5.0 / (1.0 + 0.35 * qd)


def smooth_hamiltonian_scalar(u_vec: list[float], q_vec: list[float] | None = None, v_weight: float = 12.0) -> float:
    """Smooth continuous relaxation of the Endocrine Drift-Plus-Penalty Hamiltonian for KS-INV-GRAD."""
    k_c, b_c, tau_c = float(u_vec[0]), float(u_vec[1]), float(u_vec[2])
    qv, qb, qd = (1.5, 2.0, 1.8) if q_vec is None else (float(q_vec[0]), float(q_vec[1]), float(q_vec[2]))
    xi = 1.15
    d_kl = xi * (
        0.18 * _EXP(-0.55 * (k_c - 3.0))
        + 0.14 * _EXP(-0.48 * b_c)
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
    df_dk = v_weight * xi * 0.18 * (-0.55) * _EXP(-0.55 * (k_c - 3.0)) + qv * 0.06 + qd * 0.22
    df_db = v_weight * xi * 0.14 * (-0.48) * _EXP(-0.48 * b_c) + qv * 0.08 + qb * 0.18
    df_dtau = v_weight * xi * 0.32 * tau_c - qb * 1.15
    return [df_dk, df_db, df_dtau]


def raw_tier_transfer_ms(bytes_vec: list[float]) -> float:
    """Degree-1 homogeneous daehan-4070s E3 tier I/O floor time (ms) across [VRAM_B, DRAM_B, NVMe_B]."""
    m_vram = max(0.0, float(bytes_vec[0]))
    m_dram = max(0.0, float(bytes_vec[1]))
    m_nvme = max(0.0, float(bytes_vec[2]))
    return (m_vram / (504.0 * 1e6)) + (m_dram / (45.30 * 1e6)) + (m_nvme / (2.74 * 1e6))


# ============================================================================
# Trace Simulation & Equal-Budget Evaluation across 11 Arms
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
    topic_shift_prob: float = 0.14,
    kl_miscalibration: float = 0.0,
    discont_boost: float = 0.0,
    wake_event_prob: float = 0.06,
) -> dict[str, Any]:
    rng = random.Random(90_000 + seed)
    steps: list[dict[str, float]] = []
    for t in range(STEPS_PER_SEED):
        dram_bw = max(18.0, rng.gauss(profile.dram_bw_gbs, profile.dram_bw_std) * bw_scale)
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
        # Discontinuous multi-hop KV boundary severity in [0.15, 0.85]
        raw_discont = (
            0.46
            + (0.30 if topic_shift > 0.0 else 0.0)
            + (0.08 if is_burst > 0.5 else 0.0)
            + discont_boost
            + rng.gauss(0.0, 0.08)
        )
        discont_severity = max(0.15, min(0.85, raw_discont))

        # Interactive desktop pause-then-wake transitions (~6% of trace steps, monitor scanout active)
        is_wake = 1.0 if ((t in (16, 48)) or (t > 2 and is_burst < 0.5 and rng.random() < (wake_event_prob * 0.55))) else 0.0
        idle_pause_sec = rng.uniform(12.0, 240.0) if is_wake > 0.5 else 0.0
        scanout_active = 1.0  # Active desktop developer session with connected display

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
                "discont_severity": discont_severity,
                "is_wake": is_wake,
                "idle_pause_sec": idle_pause_sec,
                "scanout_active": scanout_active,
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
    qf = probe_gate.quantize_float32 if quantize_f32 else float

    # Equal usable VRAM budget partitioning across ALL 11 arms:
    # Shared attention/ViT/MTP stems (2.8B @ Q4.5) + working KV scratch + hot routed experts
    shared_vram_gb = (SHARED_ATTN_STEM_PARAMS * 4.5 / 8.0) / 1e9  # 1.575 GB
    kv_scratch_vram_gb = min(1.60, max(1.00, 0.14 * prof.vram_usable_gb))  # 1.512 GB on daehan-4070s
    hot_budget_gb = max(0.40, prof.vram_usable_gb - shared_vram_gb - kv_scratch_vram_gb)
    hot_params_cap = (hot_budget_gb * 1e9) / (4.5 / 8.0)
    vram_expert_frac = min(1.0, hot_params_cap / ROUTED_TOTAL_PARAMS)  # 0.4258 on daehan-4070s

    # Cold experts resident in host DRAM (modeled through exact DHSLAB layout efficiency)
    cold_params = max(0.0, ROUTED_TOTAL_PARAMS - hot_params_cap)
    cold_experts_per_layer = max(1, int(round(NUM_EXPERTS * (1.0 - vram_expert_frac))))
    layout_info = dhslab_layout_efficiency(
        cold_experts_per_layer,
        bits_per_weight=arm.cold_bits_per_weight,
        layout_version=arm.dhslab_version,
    )
    raw_cold_ram_gb = (cold_params * arm.cold_bits_per_weight / 8.0) / 1e9
    cold_ram_gb = raw_cold_ram_gb / max(0.1, 1.0 - layout_info["padding_ratio"])
    base_vram_util = min(0.96, (shared_vram_gb + kv_scratch_vram_gb + hot_budget_gb) / prof.vram_usable_gb)

    # 4 Lyapunov virtual deficit queues
    q_vram = 0.0
    q_bus = 0.0
    q_dram = 0.0
    q_tbw = 0.0
    staging_buffer_mb = 0.0

    total_ms = 0.0
    total_q_tokens = 0.0
    total_kv_recall = 0.0
    total_cb_gpu_ms = 0.0
    total_wake_amort_ms = 0.0
    total_idle_watts = 0.0
    step_latencies: list[float] = []
    total_nvme_write_mb = 0.0
    vram_oom_events = 0

    # Hoist immutable profile & arm attributes out of 64-step hot loop
    use_lut = arm.use_avx_lut
    use_endo = arm.use_lyapunov_endocrine
    use_static_lam = arm.use_static_lambda_router
    use_ret_gate = arm.use_retina_innovation_gate
    use_sleep_coal = arm.use_sleep_coalescing
    use_prefetch_kv = arm.use_prefetched_landmark_kv
    use_coexec = arm.use_asymmetric_coexec
    is_b0 = arm.arm_id == "B0_llamacpp_layer_offload_q4"
    arm_alpha_cb = arm.alpha_cb
    arm_rho = arm.page_cohesion_rho
    arm_bpw = arm.cold_bits_per_weight
    arm_power = arm.power_policy
    arm_fk = arm.fixed_k
    arm_fb = arm.fixed_b_ssd
    arm_ftau = arm.fixed_tau_ret
    p_vram_usable = prof.vram_usable_gb
    p_vram_bw = prof.vram_bw_gbs
    p_gpu_gops = prof.gpu_int4_gops
    p_pcie_bw = prof.pcie_bw_gbs
    p_nvme_seq = prof.nvme_seq_2mb_gbs
    p_nvme_rand = prof.nvme_rand_4kb_gbs
    p_p0_w = prof.p0_idle_watts
    p_p8_w = prof.p8_idle_watts
    p_ds_w = prof.deep_sleep_watts

    for step in case["steps"]:
        dram_bw = qf(step["dram_bw_gbs"])
        # Foreground PSI contention steals effective host CPU/DRAM headroom
        psi_m_step = step["psi_mem_pct"]
        psi_penalty = 1.0 - min(0.55, 0.012 * step["psi_cpu_pct"] + 0.010 * psi_m_step)
        eff_dram_bw = max(11.0, dram_bw * psi_penalty)
        eff_cpu_gops = max(45.0, (step["lut_gops"] if use_lut else step["fma_gops"]) * psi_penalty)

        if use_endo:
            # Causal /proc/pressure/memory feed-forward coupling into virtual pressure queues
            psi_press = 0.0 if psi_m_step <= 8.0 else (psi_m_step - 8.0)
            qv_eff = q_vram + 0.45 * psi_press
            qb_eff = q_bus + 0.35 * psi_press
            qd_eff = q_dram + 0.40 * psi_press
            if quantize_f32:
                k_act, b_ssd, tau_ret, sleep_flush_ok = endocrine_controller_step(
                    step["xi_obs"],
                    qv_eff,
                    qb_eff,
                    qd_eff,
                    q_tbw,
                    psi_m_step,
                    vram_util=base_vram_util,
                    quantize_f32=True,
                )
            elif psi_m_step >= 25.0 or base_vram_util >= 0.98:
                k_act, b_ssd, tau_ret, sleep_flush_ok = 3, 1, 0.85, 0
            else:
                xi_o = step["xi_obs"]
                inv_vx = 0.05 / (0.2 if xi_o < 0.2 else (2.5 if xi_o > 2.5 else xi_o))
                rk = (0.06 * qv_eff + 0.22 * qd_eff) * inv_vx
                if rk >= _DK5:
                    k_act = 3 if rk >= _DK3 else (4 if rk >= _DK4 else 5)
                else:
                    k_act = 6 if rk >= _DK6 else (7 if rk >= _DK7 else 8)
                rb = (0.08 * qv_eff + 0.18 * qb_eff) * inv_vx
                b_ssd = (1 if rb >= _DB1 else 2) if rb >= _DB2 else (4 if rb >= _DB4 else 6)
                rt = qb_eff * inv_vx
                tau_ret = (0.20 if rt <= _DT1 else 0.45) if rt <= _DT2 else (0.70 if rt <= _DT3 else 0.85)
                sleep_flush_ok = 1 if (q_tbw < 4.0 and qb_eff < 3.5 and psi_m_step < 8.0) else 0
        elif use_static_lam:
            k_act = 8 if step["xi_obs"] > 1.25 else (6 if step["xi_obs"] > 0.85 else 4)
            b_ssd = 6 if step["xi_obs"] > 1.15 else 3
            tau_ret = 0.25
            sleep_flush_ok = 0
        else:
            k_act = arm_fk
            b_ssd = arm_fb
            tau_ret = arm_ftau if use_ret_gate else 0.0
            sleep_flush_ok = 1 if (use_sleep_coal and psi_m_step < 8.0) else 0

        if not use_ret_gate:
            tau_ret = 0.0

        # 1. Expert execution split (GPU Q4.5 hot || CPU cold)
        if is_b0:
            hit_rate = min(0.45, vram_expert_frac * 1.05)
        else:
            hit_rate = zipf_vram_hit_rate(vram_expert_frac, step["zipf_s"], step["topic_shift"])

        active_routed_params = ROUTED_TOTAL_PARAMS * (float(k_act) / float(NUM_EXPERTS))
        hot_active_params = active_routed_params * hit_rate
        cold_active_params = active_routed_params * (1.0 - hit_rate)

        # GPU computes shared attention/stems + hot experts + CacheBlend boundary stitch
        gpu_bytes_gb = ((SHARED_ATTN_STEM_PARAMS + hot_active_params) * 4.5 / 8.0) / 1e9
        t_gpu_core_ms = max(
            (gpu_bytes_gb / p_vram_bw) * 1000.0,
            (2.0 * (SHARED_ATTN_STEM_PARAMS + hot_active_params)) / (p_gpu_gops * 1e6),
        )
        eff_alpha_cb = arm_alpha_cb if b_ssd >= 2 else 0.0
        t_cb_ms = cacheblend_gpu_cost_ms(
            float(b_ssd),
            eff_alpha_cb,
            vram_bw_gbs=p_vram_bw,
            gpu_int4_gops=p_gpu_gops,
        )
        t_gpu_ms = t_gpu_core_ms + t_cb_ms
        total_cb_gpu_ms += t_cb_ms

        # Unified cold expert DRAM + CPU kernel across all co-executing arms (no formula switching)
        # cpu_fma_gops (248.42 GOPS on daehan-4070s) already includes Q4_0 unpack + scale + FMA!
        eff_cold_gops = eff_cpu_gops
        if use_coexec:
            p_cold = max(0.005, cold_active_params / max(1.0, cold_params))
            dram_read_frac = page_read_fraction(p_cold, 16.0, arm_rho)
            cold_dram_gb = raw_cold_ram_gb * dram_read_frac
            t_cpu_mem_ms = (cold_dram_gb / eff_dram_bw) * 1000.0
            t_cpu_cmp_ms = (2.0 * cold_active_params) / (eff_cold_gops * 1e6)
            t_cpu_ms = max(t_cpu_mem_ms, t_cpu_cmp_ms) + 0.10 * min(t_cpu_mem_ms, t_cpu_cmp_ms)
            # Tiny activation vectors exchanged across PCIe + E3-measured 40-layer Pinned-DMA sync floor
            # (0.4574 ms pipelined async stream sync vs 0.5956 ms per-layer synchronous stream sync)
            pcie_act_mb = 0.048 * float(k_act) * (1.0 - hit_rate) * 2.0
            t_dma_sync_ms = 0.4574 if (arm.dhslab_version == 2) else 0.5956
        else:
            cold_dram_gb = (cold_active_params * arm_bpw / 8.0) / 1e9
            t_cpu_ms = (cold_dram_gb / eff_dram_bw) * 1000.0 + ((2.0 * cold_active_params) / (eff_cold_gops * 1e6))
            pcie_act_mb = cold_dram_gb * 1000.0
            t_dma_sync_ms = 0.5956

        # 2. Retina DMA-BUF sensory token traffic & dynamic VRAM scratch pressure
        retina_frac = retina_emission_fraction(tau_ret, step["motion_innov"])
        sensory_pcie_mb = 1.40 * retina_frac
        dynamic_vram_spike_gb = (
            (0.22 * retina_frac * step["is_burst"])
            + (0.035 * (k_act - 6 if k_act > 6 else 0))
            + (0.025 * (b_ssd - 3 if b_ssd > 3 else 0))
            + (0.012 * (psi_m_step - 10.0 if psi_m_step > 10.0 else 0.0))
        )
        if dynamic_vram_spike_gb > 0.385:
            vram_oom_events += 1

        # 3. Hippocampus Direct-NVMe sparse KV read (widened l -> l+3..4 lookahead hides 80%)
        kv_read_mb = 2.0 * float(b_ssd)
        if use_prefetch_kv:
            raw_nvme_read_ms = (kv_read_mb / (p_nvme_seq * 1000.0)) * 1000.0
            t_kv_stall_ms = 0.20 * raw_nvme_read_ms
        else:
            t_kv_stall_ms = (kv_read_mb / (p_nvme_rand * 1000.0)) * 1000.0

        # Episodic KV accumulation & sleep write-coalescing
        new_kv_mb = 0.28 + 0.18 * retina_frac
        staging_buffer_mb += new_kv_mb
        if use_sleep_coal:
            if sleep_flush_ok and staging_buffer_mb >= 2.0:
                extents = _FLOOR(staging_buffer_mb / 2.0)
                flushed_mb = 2.0 * extents * 0.22  # Salience-gated/deduplicated 2 MB sequential write
                staging_buffer_mb = max(0.0, staging_buffer_mb - 2.0 * extents)
                nvme_write_mb = flushed_mb
            else:
                nvme_write_mb = 0.0
        else:
            nvme_write_mb = new_kv_mb * 2.8  # Eager 4 KB SSD writes (WA = 2.8)
            staging_buffer_mb = 0.0

        total_nvme_write_mb += nvme_write_mb

        # 4. Shared PCIe Root Complex Kingman queueing delay
        total_bus_mb = pcie_act_mb + sensory_pcie_mb + kv_read_mb + nvme_write_mb
        bus_cap_mb_per_step = p_pcie_bw * 5.0
        rho_bus = min(0.94, total_bus_mb / max(1e-3, bus_cap_mb_per_step))
        kingman_bus_ms = (
            (total_bus_mb / (p_pcie_bw * 1000.0))
            * 1000.0
            * (1.0 + 1.6 * (rho_bus / max(0.06, 1.0 - rho_bus)))
        )

        # 5. 2-Stage Desktop GPU Sleep Power FSM & interactive pause-to-wake amortization
        if arm_power == "two_stage_p8":
            _, pause_watts, wake_lat_ms, _ = gpu_sleep_power_fsm_step(
                step["idle_pause_sec"] if step["is_wake"] > 0.5 else 30.0,
                int(step["scanout_active"]),
                vram_loaded_gb=p_vram_usable,
                pcie_bw_gbs=p_pcie_bw,
                p0_watts=p_p0_w,
                p8_watts=p_p8_w,
                deep_sleep_watts=p_ds_w,
            )
            total_idle_watts += pause_watts
            wake_amort_ms = (wake_lat_ms / 12.0) if step["is_wake"] > 0.5 else 0.0
        elif arm_power == "naive_d3cold":
            # E3 measured: copy-only cuMemcpyHtoDAsync from P8 runs in P2 Gen2 x16 (7.51 GB/s -> 1544.23 ms)
            # + 151.56 ms cold context re-init unless an SM PTX warmup kernel forces P0 Gen4 x16!
            _, pause_watts, wake_lat_ms, _ = gpu_sleep_power_fsm_step(
                3600.0,
                0,
                vram_loaded_gb=p_vram_usable,
                pcie_bw_gbs=7.51 if prof.profile_id == "Profile-Target-daehan-4070s" else p_pcie_bw,
                p0_watts=p_p0_w,
                p8_watts=p_p8_w,
                deep_sleep_watts=p_ds_w,
            )
            if prof.profile_id == "Profile-Target-daehan-4070s":
                wake_lat_ms += 116.56  # Additional cold cuInit/cuCtxCreate delta over 35ms baseline
            total_idle_watts += pause_watts
            wake_amort_ms = (wake_lat_ms / 12.0) if step["is_wake"] > 0.5 else 0.0
        else:
            _, pause_watts, _, _ = gpu_sleep_power_fsm_step(
                0.01,
                1,
                vram_loaded_gb=p_vram_usable,
                pcie_bw_gbs=p_pcie_bw,
                p0_watts=p_p0_w,
                p8_watts=p_p8_w,
                deep_sleep_watts=p_ds_w,
            )
            total_idle_watts += pause_watts
            wake_amort_ms = 0.0

        total_wake_amort_ms += wake_amort_ms

        # Step latency (concurrent GPU + CPU co-execution + E3 Pinned-DMA sync floor + residual stalls + wake)
        if use_coexec:
            step_ms = (
                max(t_gpu_ms, t_cpu_ms)
                + 0.15 * min(t_gpu_ms, t_cpu_ms)
                + t_dma_sync_ms
                + t_kv_stall_ms
                + kingman_bus_ms
                + wake_amort_ms
            )
        else:
            step_ms = t_gpu_ms + t_cpu_ms + t_dma_sync_ms + t_kv_stall_ms + kingman_bus_ms + wake_amort_ms

        # Quality-adjusted token yield (true xi_true + CacheBlend stitched discontinuous KV recall)
        d_kl_true = colab_marginal_kl_distortion(
            float(k_act),
            float(b_ssd),
            tau_ret * (1.0 + 0.65 * step["is_burst"]),
            step["xi_true"],
        )
        d_kl_ideal = colab_marginal_kl_distortion(8.0, 6.0, 0.15, step["xi_true"])
        d_kl_excess = max(0.0, d_kl_true - d_kl_ideal)
        kv_recall = cacheblend_stitched_recall(float(b_ssd), step["discont_severity"], eff_alpha_cb)
        quality_factor = max(0.30, _EXP(-0.85 * d_kl_excess) * kv_recall)

        total_ms += step_ms
        total_q_tokens += quality_factor
        total_kv_recall += kv_recall
        step_latencies.append(step_ms / quality_factor)

        # Update 4 Lyapunov virtual deficit queues at 10 ms tick
        if use_endo:
            nq_v = q_vram + (0.08 * k_act - 0.52) + (1.8 if dynamic_vram_spike_gb > 0.31 else 0.0)
            q_vram = 0.0 if nq_v < 0.0 else (50.0 if nq_v > 50.0 else nq_v)
            nq_b = q_bus + (rho_bus - 0.38) * 4.0
            q_bus = 0.0 if nq_b < 0.0 else (50.0 if nq_b > 50.0 else nq_b)
            pm_exc = psi_m_step - 8.0
            nq_d = q_dram + (t_cpu_ms - 3.2) * 0.55 + (0.12 * pm_exc if pm_exc > 0.0 else 0.0)
            q_dram = 0.0 if nq_d < 0.0 else (50.0 if nq_d > 50.0 else nq_d)
            nq_t = q_tbw + (nvme_write_mb - 0.14) * 2.2
            q_tbw = 0.0 if nq_t < 0.0 else (50.0 if nq_t > 50.0 else nq_t)

    # Account for deferred RAM staging buffer consolidated in 2 MB sequential extents during next P8 sleep epoch
    if arm.use_sleep_coalescing and staging_buffer_mb > 0.0:
        total_nvme_write_mb += staging_buffer_mb * 0.22
        staging_buffer_mb = 0.0

    # Daily projected NVMe writes assuming 86,400 active-duty steps/day (~1.5h active inference/day)
    daily_nvme_gb = (total_nvme_write_mb / float(STEPS_PER_SEED)) * 86.4
    avg_idle_watts = total_idle_watts / float(STEPS_PER_SEED)
    tbw_overflow_ratio = max(0.0, (daily_nvme_gb - prof.daily_tbw_quota_gb) / prof.daily_tbw_quota_gb)
    idle_watt_excess = max(0.0, avg_idle_watts - (prof.p8_idle_watts + 0.5))
    # Modest, physically grounded SLA penalty (C_win = 0.0 ms; does not dominate pure latency/quality)
    sla_penalty_ms = (0.38 * tbw_overflow_ratio) + (4.5 * float(vram_oom_events)) + (0.015 * idle_watt_excess)

    q_etpot_ms = (total_ms / max(1e-6, total_q_tokens)) + sla_penalty_ms
    raw_tpot_ms = total_ms / float(STEPS_PER_SEED)
    sorted_lat = sorted(step_latencies)
    p99_ms = sorted_lat[min(len(sorted_lat) - 1, int(0.99 * len(sorted_lat)))] + sla_penalty_ms
    ssd_life_years = 600_000.0 / max(0.1, daily_nvme_gb * 365.0)

    return {
        "q_etpot_ms": q_etpot_ms,
        "raw_tpot_ms": raw_tpot_ms,
        "p99_step_ms": p99_ms,
        "kv_recall_mean": total_kv_recall / float(STEPS_PER_SEED),
        "cold_ram_gb": cold_ram_gb,
        "daily_nvme_gb": daily_nvme_gb,
        "ssd_life_years": min(500.0, ssd_life_years),
        "avg_idle_watts": avg_idle_watts,
        "vram_oom_events": vram_oom_events,
        "cacheblend_gpu_ms_mean": total_cb_gpu_ms / float(STEPS_PER_SEED),
        "wake_amort_ms_mean": total_wake_amort_ms / float(STEPS_PER_SEED),
    }


def _baseline_b1(case: dict[str, Any], quantize_f32: bool = False) -> float:
    return evaluate_arm_trace(case, ARMS["B1_fiddler_quest_homogeneous_q4"], quantize_f32=quantize_f32)["q_etpot_ms"]


def _baseline_kt(case: dict[str, Any], quantize_f32: bool = False) -> float:
    return evaluate_arm_trace(case, ARMS["B1b_ktransformers_sosp25_static"], quantize_f32=quantize_f32)["q_etpot_ms"]


def _candidate_cwin(case: dict[str, Any], quantize_f32: bool = False) -> float:
    return evaluate_arm_trace(case, ARMS["C_win_hpe_brain_os_v31"], quantize_f32=quantize_f32)["q_etpot_ms"]


def _identity_score(val: float, _case: Any = None) -> float:
    return float(val)


# ============================================================================
# 10 Mathematical & Physical Invariants (check_invariants.py 10/10 PASS)
# ============================================================================

# Calibrated to E3 daehan-4070s: 18.488B cold params @ 1.65b, DDR4 45.30 GB/s, AVX-512 7176.82 GOPS, PCIe 25.0 GB/s
_DAEHAN_COLD_PARAMS = 18.488e9
_DAEHAN_COLD_RAM_BYTES = _DAEHAN_COLD_PARAMS * (1.65 / 8.0)
_DAEHAN_DRAM_BW = 45.30 * 1e6
_DAEHAN_LUT_GOPS = (248.42 * 28.890) * 1e6
_DAEHAN_PCIE_BW = 25.0 * 1e6


def _subsystem_latency_map(x: list[float]) -> list[float]:
    """Smooth daehan-4070s subsystem map F(p_cold, rho_page, b_nvme) -> [t_cpu_ms, t_bus_raw_ms]."""
    p_cold = max(0.01, min(0.95, float(x[0])))
    rho = max(0.05, min(0.99, float(x[1])))
    b_nvme = max(0.5, min(16.0, float(x[2])))
    t_cpu_ms = (_DAEHAN_COLD_RAM_BYTES * p_cold / rho) / _DAEHAN_DRAM_BW + (
        2.0 * _DAEHAN_COLD_PARAMS * p_cold
    ) / _DAEHAN_LUT_GOPS
    t_bus_raw_ms = (2.0e6 * b_nvme) / _DAEHAN_PCIE_BW + (0.048 * 6.0 * 1e3) / _DAEHAN_PCIE_BW
    return [t_cpu_ms, t_bus_raw_ms]


def _subsystem_latency_jac(x: list[float]) -> list[list[float]]:
    """Exact analytical 2x3 Jacobian of _subsystem_latency_map on daehan-4070s."""
    p_cold = max(0.01, min(0.95, float(x[0])))
    rho = max(0.05, min(0.99, float(x[1])))
    dtcpu_dp = (_DAEHAN_COLD_RAM_BYTES / (rho * _DAEHAN_DRAM_BW)) + (2.0 * _DAEHAN_COLD_PARAMS) / _DAEHAN_LUT_GOPS
    dtcpu_drho = -(_DAEHAN_COLD_RAM_BYTES * p_cold) / ((rho * rho) * _DAEHAN_DRAM_BW)
    dtbus_db = 2.0e6 / _DAEHAN_PCIE_BW
    return [
        [dtcpu_dp, dtcpu_drho, 0.0],
        [0.0, 0.0, dtbus_db],
    ]


def _cortex_kv_conservation(state: list[float]) -> list[float]:
    """Verify exact parameter & KV byte conservation under VRAM/DDR4/128GiB-NVMe migration."""
    vram_exp, ram_exp, vram_kv, ram_stage, nvme_kv, delta_exp, delta_kv = (float(v) for v in state)
    shift_exp = max(-vram_exp * 0.5, min(ram_exp * 0.5, delta_exp))
    shift_kv = max(-vram_kv * 0.5, min(nvme_kv * 0.5, delta_kv))
    new_vram_exp = vram_exp + shift_exp
    new_ram_exp = ram_exp - shift_exp
    new_vram_kv = vram_kv + shift_kv
    new_ram_stage = ram_stage + 0.25 * abs(shift_kv)
    new_nvme_kv = nvme_kv - shift_kv - 0.25 * abs(shift_kv)
    return [new_vram_exp, new_ram_exp, new_vram_kv, new_ram_stage, new_nvme_kv, delta_exp, delta_kv]


def _dhslab02_target_padding_check(inp: list[float]) -> float:
    """Verify DHSLAB02 40L SuperSlab padding ratio stays strictly < 1% across target operating profiles."""
    idx_raw = inp[0]
    configs = [(147, 1.65), (192, 1.65), (256, 1.65), (147, 4.50), (256, 4.50)]
    if not _ISFINITE(idx_raw):
        n_cold, bpw = configs[0]
    else:
        sel = int(abs(round(idx_raw))) % len(configs)
        n_cold, bpw = configs[sel]
    return float(dhslab_layout_efficiency(n_cold, bits_per_weight=bpw, layout_version=2)["padding_ratio"])


def _power_fsm_invariant_probe(inp: list[float]) -> list[float]:
    """Verify 2-Stage GPU Sleep FSM bounds AND 0 D3cold / <2 ms wake invariant when scanout_active == 1."""
    idle_val, scan_val = inp[0], inp[1]
    st_any, w_any, wk_any, rl_any = gpu_sleep_power_fsm_step(idle_val, scan_val)
    st_sc1, _, wk_sc1, rl_sc1 = gpu_sleep_power_fsm_step(idle_val, 1)
    return [float(st_any), w_any, wk_any, rl_any, float(st_sc1), wk_sc1, rl_sc1]


def get_invariants() -> list[dict[str, Any]]:
    grad_pts = [[4.2, 2.5, 0.35], [5.8, 4.0, 0.55], [6.5, 1.8, 0.72]]
    jac_pts = [[0.14, 0.90, 2.0], [0.22, 0.78, 4.0], [0.09, 0.97, 6.0]]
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
        [float("nan"), 0.5],
        [0.35, 0.85],
        [0.85, 0.05],
    ]
    fuzz_power_pts = [
        [0.0, 1],
        [0.01, 0],
        [45.0, 1],
        [7200.0, 1],  # Long idle WITH active scanout -> MUST stay P8 (state <= 1, reload == 0)!
        [7200.0, 0],  # Long idle + DPMS off -> DeepSleep (state == 2)
        [-1e100, 1],
        [1e100, 0],
        [float("nan"), 1],
        [float("inf"), 0],
    ]
    mem_states = [
        [7.713e9, 3.813e9, 1.512e9, 0.256e9, 24.0e9, 0.6e9, 0.35e9],
        [4.425e9, 5.012e9, 1.000e9, 0.512e9, 36.0e9, -0.4e9, -0.25e9],
        [11.325e9, 2.488e9, 1.600e9, 0.768e9, 48.0e9, 0.9e9, 0.50e9],
    ]
    scale_pts = [
        [1.82e9, 0.095e9, 8.0e6],
        [2.45e9, 0.228e9, 12.0e6],
        [3.64e9, 0.540e9, 16.0e6],
    ]

    return [
        # 1. KS-INV-GRAD: Endocrine Drift-Plus-Penalty Hamiltonian gradient
        check_invariants.check_finite_diff_gradient(
            smooth_hamiltonian_scalar,
            smooth_hamiltonian_grad,
            grad_pts,
        ),
        # 2. KS-INV-JAC: daehan-4070s subsystem latency Jacobian
        check_invariants.check_finite_diff_jacobian(
            _subsystem_latency_map,
            _subsystem_latency_jac,
            jac_pts,
        ),
        # 3. KS-INV-FUZZ/BOUNDS: Top-k in [3.0, 8.0] & DHSLAB02 SuperSlab padding < 1% (0.01)
        check_invariants.check_bounds_and_fuzz(
            lambda v: [endocrine_safe_k(v[0]), _dhslab02_target_padding_check(v)],
            fuzz_k_pts,
            lower=[3.0, 0.0],
            upper=[8.0, 0.01],
        ),
        # 4. KS-INV-FUZZ/BOUNDS: Foveated DMA-BUF retina emission fraction in [0.0, 1.0]
        check_invariants.check_bounds_and_fuzz(
            lambda v: retina_emission_fraction(v[0], v[1]),
            fuzz_ret_pts,
            lower=0.0,
            upper=1.0,
        ),
        # 5. KS-INV-FUZZ/BOUNDS: 2-Stage GPU Sleep FSM bounds + 0 D3cold when scanout_active == 1
        check_invariants.check_bounds_and_fuzz(
            _power_fsm_invariant_probe,
            fuzz_power_pts,
            lower=[0.0, 1.20, 0.0, 0.0, 0.0, 0.0, 0.0],
            upper=[2.0, 52.0, 467.5, 10.8, 1.0, 1.65, 0.0],
        ),
        # 6. KS-INV-MONO: Monotone contraction of active experts k(Q_dram)
        check_invariants.check_monotonicity(
            lambda q_dram: endocrine_safe_k(q_dram),
            [0.0, 0.5, 1.5, 3.0, 6.0, 12.0, 25.0],
            direction="nonincreasing",
        ),
        # 7. KS-INV-MONO: Monotone throttling of sleep NVMe flush(Q_tbw)
        check_invariants.check_monotonicity(
            lambda q_tbw: nvme_flush_fraction(q_tbw, 2.0),
            [0.0, 1.0, 2.5, 4.0, 6.0, 10.0, 20.0],
            direction="nonincreasing",
        ),
        # 8. KS-INV-MONO: Monotone CacheBlend boundary recall recovery vs alpha_cb
        check_invariants.check_monotonicity(
            lambda alpha_cb: cacheblend_stitched_recall(4.0, 0.65, alpha_cb),
            [0.0, 0.02, 0.05, 0.08, 0.12, 0.18, 0.25],
            direction="strictly_increasing",
        ),
        # 9. KS-INV-CONSERVE: Exact VRAM + DDR4 + 128GiB NVMe byte conservation
        check_invariants.check_conservation(
            _cortex_kv_conservation,
            mem_states,
            lambda s: (s[0] + s[1]) + (s[2] + s[3] + s[4]),
            tol=1e-3,
        ),
        # 10. KS-INV-SCALE: Degree-1 scaling homogeneity of daehan-4070s tier transfer floor
        check_invariants.check_scaling_homogeneity(
            raw_tier_transfer_ms,
            scale_pts,
            [0.25, 0.5, 2.0, 8.0],
            degree=1.0,
            tol=1e-6,
        ),
    ]


# ============================================================================
# 36 Deterministic Golden Vectors
# ============================================================================


def build_golden_vectors() -> list[dict[str, Any]]:
    vectors: list[dict[str, Any]] = []

    # 1..5: zipf_vram_hit_rate (5 vectors, anchored on daehan-4070s 0.426 VRAM fraction)
    zipf_cases = [
        (0.426, 0.96, 0.0),
        (0.426, 0.96, 0.30),
        (0.244, 0.96, 0.0),
        (0.000, 0.96, 0.0),
        (1.000, 1.05, 0.25),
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

    # 6..10: retina_emission_fraction (5 vectors)
    ret_cases = [
        (0.20, 0.05, 0.08),
        (0.20, 0.90, 0.08),
        (0.70, 0.10, 0.08),
        (0.70, 0.95, 0.08),
        (0.00, 0.01, 0.08),
    ]
    for idx, (tau, mot, fov) in enumerate(ret_cases, start=1):
        vectors.append(
            {
                "id": f"retina_emission_fraction_{idx:02d}",
                "input": {
                    "fn": "retina_emission_fraction",
                    "tau_ret": tau,
                    "motion_innovation": mot,
                    "fovea_frac": fov,
                },
                "output": round(retina_emission_fraction(tau, mot, fov), 9),
            }
        )

    # 11..16: endocrine_controller_step (6 vectors including Brainstem PSI & VRAM clamps)
    endo_cases = [
        (1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.72),
        (1.8, 1.2, 4.0, 5.5, 1.0, 6.0, 0.85),
        (0.6, 3.0, 6.0, 12.0, 6.0, 14.0, 0.91),
        (1.2, 0.5, 1.0, 2.0, 2.0, 28.0, 0.80),  # Brainstem PSI >= 25% clamp
        (1.2, 0.5, 1.0, 2.0, 2.0, 4.0, 0.99),  # Brainstem VRAM >= 98% clamp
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

    # 17..20: colab_marginal_kl_distortion (4 vectors)
    kl_cases = [
        (3.0, 1.0, 0.85, 1.0),
        (6.0, 4.0, 0.35, 1.0),
        (8.0, 6.0, 0.20, 1.8),
        (5.0, 4.0, 0.45, 1.3),
    ]
    for idx, (k, b, tau, xi) in enumerate(kl_cases, start=1):
        vectors.append(
            {
                "id": f"colab_marginal_kl_distortion_{idx:02d}",
                "input": {
                    "fn": "colab_marginal_kl_distortion",
                    "k_active": k,
                    "b_ssd": b,
                    "tau_ret": tau,
                    "xi_difficulty": xi,
                },
                "output": round(colab_marginal_kl_distortion(k, b, tau, xi), 9),
            }
        )

    # 21..24: nvme_flush_fraction (4 vectors)
    flush_cases = [0.0, 2.0, 4.0, 10.0]
    for idx, qt in enumerate(flush_cases, start=1):
        vectors.append(
            {
                "id": f"nvme_flush_fraction_{idx:02d}",
                "input": {"fn": "nvme_flush_fraction", "q_tbw": qt, "psi_mem_pct": 2.0},
                "output": round(nvme_flush_fraction(qt, 2.0), 9),
            }
        )

    # 25..28: dhslab_layout_efficiency (4 vectors: DHSLAB01 overflow vs DHSLAB02 40L SuperSlab)
    dhslab_cases = [
        (147, 1.65, 1),  # DHSLAB01 on daehan-4070s: 5,880 slabs > 4096 overflow
        (256, 1.65, 1),  # DHSLAB01 full 40L*256E: 10,240 slabs > 4096 overflow
        (147, 1.65, 2),  # DHSLAB02 on daehan-4070s: 40 SuperSlabs, < 0.5% padding
        (256, 1.65, 2),  # DHSLAB02 full 40L*256E: 40 SuperSlabs, < 1.0% padding
    ]
    for idx, (nc, bpw, ver) in enumerate(dhslab_cases, start=1):
        info = dhslab_layout_efficiency(nc, bits_per_weight=bpw, layout_version=ver)
        vectors.append(
            {
                "id": f"dhslab_layout_efficiency_{idx:02d}",
                "input": {
                    "fn": "dhslab_layout_efficiency",
                    "cold_experts_per_layer": nc,
                    "bits_per_weight": bpw,
                    "layout_version": ver,
                },
                "output": [
                    info["total_slabs"],
                    info["max_slabs_overflow"],
                    round(info["allocated_gb"], 6),
                    round(info["padding_ratio"], 9),
                    info["cluster_cohesion_rho"],
                ],
            }
        )

    # 29..32: CacheBlend selective stitching recall & GPU cost (4 vectors)
    cb_cases = [
        (4.0, 0.65, 0.00),  # Unstitched discontinuous KV
        (4.0, 0.65, 0.05),  # 5% boundary stitch
        (4.0, 0.65, 0.08),  # 8% default C_win boundary stitch (~89.4% recovery)
        (1.0, 0.80, 0.08),  # Single contiguous slab -> 0 discontinuity & 0.0 ms stitch cost
    ]
    for idx, (b, sev, alpha) in enumerate(cb_cases, start=1):
        vectors.append(
            {
                "id": f"cacheblend_stitching_{idx:02d}",
                "input": {
                    "fn": "cacheblend_stitching",
                    "b_ssd": b,
                    "discont_severity": sev,
                    "alpha_cb": alpha,
                    "vram_bw_gbs": 504.0,
                    "gpu_int4_gops": 142_000.0,
                },
                "output": [
                    round(cacheblend_stitched_recall(b, sev, alpha), 9),
                    round(cacheblend_gpu_cost_ms(b, alpha, 504.0, 142_000.0), 9),
                ],
            }
        )

    # 33..36: 2-Stage Desktop GPU Sleep Power FSM (4 vectors)
    power_cases = [
        (0.01, 1, 1800.0),   # Active P0 (52.0 W, 0 ms wake)
        (45.0, 1, 1800.0),   # Short interactive pause -> P8 (15.13 W, 1.65 ms wake)
        (3600.0, 1, 1800.0), # Long pause WITH active display scanout -> holds P8 (0 D3cold!)
        (3600.0, 0, 1800.0), # Long absence + DPMS off -> DeepSleep (1.20 W, 467.0 ms PCIe restore)
    ]
    for idx, (idle_s, scan_act, thresh_s) in enumerate(power_cases, start=1):
        st, watts, wake_ms, rel_gb = gpu_sleep_power_fsm_step(idle_s, scan_act, thresh_s)
        vectors.append(
            {
                "id": f"gpu_sleep_power_fsm_step_{idx:02d}",
                "input": {
                    "fn": "gpu_sleep_power_fsm_step",
                    "idle_sec": idle_s,
                    "scanout_active": scan_act,
                    "deep_sleep_thresh_sec": thresh_s,
                },
                "output": [st, round(watts, 4), round(wake_ms, 4), round(rel_gb, 4)],
            }
        )

    assert len(vectors) == 36, f"Expected 36 golden vectors, got {len(vectors)}"
    return vectors


# ============================================================================
# Full Evaluation, Per-Seed JSONL & Dual Statistical Gate Runner
# ============================================================================


def _summarize_profile_and_records(
    profile: HostHardwareProfile,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    cases = [generate_case(s, profile) for s in range(N_SEEDS)]
    arm_summaries: dict[str, Any] = {}
    records: list[dict[str, Any]] = []

    for arm_id, arm in ARMS.items():
        per_seed = [evaluate_arm_trace(c, arm) for c in cases]
        for seed_idx, m in enumerate(per_seed):
            records.append(
                {
                    "profile_id": profile.profile_id,
                    "arm_id": arm_id,
                    "seed": seed_idx,
                    "q_etpot_ms": round(m["q_etpot_ms"], 6),
                    "raw_tpot_ms": round(m["raw_tpot_ms"], 6),
                    "p99_step_ms": round(m["p99_step_ms"], 6),
                    "kv_recall_mean": round(m["kv_recall_mean"], 6),
                    "cold_ram_gb": round(m["cold_ram_gb"], 4),
                    "daily_nvme_gb": round(m["daily_nvme_gb"], 4),
                    "ssd_life_years": round(m["ssd_life_years"], 2),
                    "avg_idle_watts": round(m["avg_idle_watts"], 2),
                    "vram_oom_events": int(m["vram_oom_events"]),
                }
            )
        arm_summaries[arm_id] = {
            "q_etpot_ms": round(sum(m["q_etpot_ms"] for m in per_seed) / N_SEEDS, 4),
            "raw_tpot_ms": round(sum(m["raw_tpot_ms"] for m in per_seed) / N_SEEDS, 4),
            "p99_step_ms": round(sum(m["p99_step_ms"] for m in per_seed) / N_SEEDS, 4),
            "kv_recall_mean": round(sum(m["kv_recall_mean"] for m in per_seed) / N_SEEDS, 4),
            "cold_ram_gb": round(per_seed[0]["cold_ram_gb"], 2),
            "daily_nvme_gb": round(sum(m["daily_nvme_gb"] for m in per_seed) / N_SEEDS, 2),
            "ssd_life_years": round(sum(m["ssd_life_years"] for m in per_seed) / N_SEEDS, 1),
            "avg_idle_watts": round(sum(m["avg_idle_watts"] for m in per_seed) / N_SEEDS, 2),
            "cacheblend_gpu_ms": round(sum(m["cacheblend_gpu_ms_mean"] for m in per_seed) / N_SEEDS, 4),
            "wake_amort_ms": round(sum(m["wake_amort_ms_mean"] for m in per_seed) / N_SEEDS, 4),
            "vram_oom_total": sum(m["vram_oom_events"] for m in per_seed),
        }

    c_val = arm_summaries["C_win_hpe_brain_os_v31"]["q_etpot_ms"]
    b0_val = arm_summaries["B0_llamacpp_layer_offload_q4"]["q_etpot_ms"]
    b1_val = arm_summaries["B1_fiddler_quest_homogeneous_q4"]["q_etpot_ms"]
    kt_val = arm_summaries["B1b_ktransformers_sosp25_static"]["q_etpot_ms"]
    b2_val = arm_summaries["B2_static_lambda_offline_router"]["q_etpot_ms"]
    summary = {
        "profile_id": profile.profile_id,
        "description": profile.description,
        "speedup_vs_B0": round(b0_val / c_val, 3),
        "speedup_vs_B1": round(b1_val / c_val, 3),
        "speedup_vs_B1b_KTransformers": round(kt_val / c_val, 3),
        "speedup_vs_B2_static_lambda": round(b2_val / c_val, 3),
        "arms": arm_summaries,
    }
    return summary, records


def run_probe() -> dict[str, Any]:
    target_prof = PROFILE_TARGET_DAEHAN_4070S
    cases_target = [generate_case(s, target_prof) for s in range(N_SEEDS)]

    bm_b1 = probe_gate.benchmark_callables(
        _baseline_b1,
        _candidate_cwin,
        cases_target,
        score_fn=_identity_score,
        warmup=4,
    )
    bm_kt = probe_gate.benchmark_callables(
        _baseline_kt,
        _candidate_cwin,
        cases_target,
        score_fn=_identity_score,
        warmup=4,
    )
    quant_scores = [_candidate_cwin(c, quantize_f32=True) for c in cases_target]

    stress_psi = [
        generate_case(
            100 + s,
            target_prof,
            psi_cpu_pct=26.0,
            psi_mem_pct=16.0,
            bw_scale=0.60,
            cpu_scale=0.60,
        )
        for s in range(N_SEEDS)
    ]
    stress_sensory_disc = [
        generate_case(
            200 + s,
            target_prof,
            sensory_burst_prob=0.85,
            topic_shift_prob=0.35,
            discont_boost=0.22,
            wake_event_prob=0.14,
        )
        for s in range(N_SEEDS)
    ]
    stress_kl_drift = [
        generate_case(300 + s, target_prof, kl_miscalibration=0.25)
        for s in range(N_SEEDS)
    ]
    stress_combined = [
        generate_case(
            400 + s,
            target_prof,
            psi_cpu_pct=22.0,
            psi_mem_pct=14.0,
            bw_scale=0.65,
            cpu_scale=0.65,
            sensory_burst_prob=0.75,
            topic_shift_prob=0.32,
            discont_boost=0.20,
            wake_event_prob=0.12,
            kl_miscalibration=-0.20,
        )
        for s in range(N_SEEDS)
    ]

    stress_suites = [
        ("psi_contention_-40pct_cpu_dram", stress_psi),
        ("60fps_sensory_burst_discontinuous_kv_and_wake", stress_sensory_disc),
        ("colab_kl_miscalibration_+25pct", stress_kl_drift),
        ("combined_psi_60fps_discontinuous_kv_miscalibration", stress_combined),
    ]

    stress_cases_b1 = [
        {
            "name": sname,
            "baseline": [_baseline_b1(c) for c in scases],
            "candidate": [_candidate_cwin(c) for c in scases],
        }
        for sname, scases in stress_suites
    ]
    stress_cases_kt = [
        {
            "name": sname,
            "baseline": [_baseline_kt(c) for c in scases],
            "candidate": [_candidate_cwin(c) for c in scases],
        }
        for sname, scases in stress_suites
    ]

    kt_gate_res = probe_gate.evaluate_gate(
        baseline_scores=bm_kt["baseline_scores"],
        candidate_scores=bm_kt["candidate_scores"],
        higher_is_better=False,
        min_seeds=16,
        min_improvement_rel=0.20,
        require_wilcoxon=True,
        wilcoxon_alpha=0.01,
        baseline_latency_ms=bm_kt["baseline_latency_ms"],
        candidate_latency_ms=bm_kt["candidate_latency_ms"],
        max_latency_ratio=1.85,
        baseline_p99_ms=bm_kt["baseline_p99_ms"],
        candidate_p99_ms=bm_kt["candidate_p99_ms"],
        max_p99_ratio=2.5,
        baseline_mem_kb=max(1.0, bm_kt["baseline_mem_kb"]),
        candidate_mem_kb=max(1.0, bm_kt["candidate_mem_kb"]),
        max_mem_ratio=1.5,
        quantized_scores=quant_scores,
        max_quant_drop_rel=0.02,
        stress_cases=stress_cases_kt,
        stress_max_drop_rel=0.0,
    )

    # Multi-profile evaluation + canonical per_seed_arms.jsonl collection
    all_seed_records: list[dict[str, Any]] = []
    profiles_summary: dict[str, Any] = {}
    for prof in (PROFILE_TARGET_DAEHAN_4070S, PROFILE_HOST_3070TI, PROFILE_DESKTOP_4080):
        ps_sum, recs = _summarize_profile_and_records(prof)
        profiles_summary[prof.profile_id] = ps_sum
        all_seed_records.extend(recs)

    kt_stress_metrics = [evaluate_arm_trace(c, ARMS["B1b_ktransformers_sosp25_static"]) for c in stress_combined]
    b2_stress_metrics = [evaluate_arm_trace(c, ARMS["B2_static_lambda_offline_router"]) for c in stress_combined]
    cwin_stress_metrics = [evaluate_arm_trace(c, ARMS["C_win_hpe_brain_os_v31"]) for c in stress_combined]

    kt_comb_mean = sum(m["q_etpot_ms"] for m in kt_stress_metrics) / N_SEEDS
    b2_comb_mean = sum(m["q_etpot_ms"] for m in b2_stress_metrics) / N_SEEDS
    cwin_comb_mean = sum(m["q_etpot_ms"] for m in cwin_stress_metrics) / N_SEEDS

    profiles_summary["combined_stress_daehan_4070s"] = {
        "B1b_KTransformers_q_etpot_ms": round(kt_comb_mean, 4),
        "B1b_KTransformers_nvme_gb_day": round(sum(m["daily_nvme_gb"] for m in kt_stress_metrics) / N_SEEDS, 2),
        "B1b_KTransformers_kv_recall": round(sum(m["kv_recall_mean"] for m in kt_stress_metrics) / N_SEEDS, 4),
        "B1b_KTransformers_vram_oom": sum(m["vram_oom_events"] for m in kt_stress_metrics),
        "B2_static_lambda_q_etpot_ms": round(b2_comb_mean, 4),
        "B2_static_lambda_nvme_gb_day": round(sum(m["daily_nvme_gb"] for m in b2_stress_metrics) / N_SEEDS, 2),
        "B2_static_lambda_vram_oom": sum(m["vram_oom_events"] for m in b2_stress_metrics),
        "C_win_v31_q_etpot_ms": round(cwin_comb_mean, 4),
        "C_win_v31_nvme_gb_day": round(sum(m["daily_nvme_gb"] for m in cwin_stress_metrics) / N_SEEDS, 2),
        "C_win_v31_kv_recall": round(sum(m["kv_recall_mean"] for m in cwin_stress_metrics) / N_SEEDS, 4),
        "C_win_v31_vram_oom": sum(m["vram_oom_events"] for m in cwin_stress_metrics),
        "rel_improvement_vs_B1b_KT": round((kt_comb_mean - cwin_comb_mean) / kt_comb_mean, 4),
        "rel_improvement_vs_B2": round((b2_comb_mean - cwin_comb_mean) / b2_comb_mean, 4),
    }

    profiles_summary["dhslab_packing_comparison_daehan_4070s"] = {
        "DHSLAB01_147E": dhslab_layout_efficiency(147, 1.65, 1),
        "DHSLAB02_147E": dhslab_layout_efficiency(147, 1.65, 2),
        "DHSLAB02_256E_full": dhslab_layout_efficiency(256, 1.65, 2),
    }

    sota_kt_block = {
        "comparison": (
            "C_win_hpe_brain_os_v31 vs B1b_ktransformers_sosp25_static on "
            "Profile-Target-daehan-4070s (Q-ETPOT ms, lower is better)"
        ),
        "min_improvement_rel": 0.20,
        "wilcoxon_alpha": 0.01,
        "verdict": kt_gate_res["verdict"],
        "failed_gates": kt_gate_res["failed_gates"],
        "summary": kt_gate_res["summary"],
        "baseline_scores": bm_kt["baseline_scores"],
        "candidate_scores": bm_kt["candidate_scores"],
        "quantized_scores": quant_scores,
        "stress_cases": stress_cases_kt,
    }

    payload: dict[str, Any] = {
        "goal": GOAL,
        "primary_comparison": (
            "C_win_hpe_brain_os_v31 vs B1_fiddler_quest_homogeneous_q4 on "
            "Profile-Target-daehan-4070s (Q-ETPOT ms, lower is better)"
        ),
        "higher_is_better": False,
        "min_seeds": 16,
        "min_improvement_rel": 0.60,
        "require_wilcoxon": True,
        "wilcoxon_alpha": 0.01,
        "baseline_scores": bm_b1["baseline_scores"],
        "candidate_scores": bm_b1["candidate_scores"],
        "baseline_latency_ms": bm_b1["baseline_latency_ms"],
        "candidate_latency_ms": bm_b1["candidate_latency_ms"],
        "max_latency_ratio": 1.85,
        "baseline_p99_ms": bm_b1["baseline_p99_ms"],
        "candidate_p99_ms": bm_b1["candidate_p99_ms"],
        "max_p99_ratio": 2.5,
        "baseline_mem_kb": max(1.0, bm_b1["baseline_mem_kb"]),
        "candidate_mem_kb": max(1.0, bm_b1["candidate_mem_kb"]),
        "max_mem_ratio": 1.5,
        "quantized_scores": quant_scores,
        "max_quant_drop_rel": 0.02,
        "stress_cases": stress_cases_b1,
        "stress_max_drop_rel": 0.0,
        "sota_ktransformers_comparison": sota_kt_block,
        "profiles_summary": profiles_summary,
    }

    (WORKSPACE_DIR / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    golden = build_golden_vectors()
    (WORKSPACE_DIR / "golden_vectors.jsonl").write_text(
        "\n".join(json.dumps(v) for v in golden) + "\n",
        encoding="utf-8",
    )
    (WORKSPACE_DIR / "per_seed_arms.jsonl").write_text(
        "\n".join(json.dumps(r) for r in all_seed_records) + "\n",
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
    return {
        "gate": gate_res,
        "kt_gate": kt_gate_res,
        "invariants": inv_res,
        "profiles_summary": profiles_summary,
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    outcome = run_probe()
    print("=== Primary Gate (C_win vs B1 Homogeneous Q4.5 on daehan-4070s) ===")
    print(outcome["gate"]["markdown"])
    print("\n=== SOTA Hybrid Gate (C_win vs B1b KTransformers SOSP'25 Static on daehan-4070s) ===")
    print(outcome["kt_gate"]["markdown"])
    print()
    print(outcome["invariants"]["markdown"])
    print()

    for pid in ("Profile-Target-daehan-4070s", "Profile-Host-3070Ti", "Profile-Desktop-4080"):
        ps = outcome["profiles_summary"][pid]
        print(
            f"=== {pid} | vs B0: {ps['speedup_vs_B0']}x | vs B1: {ps['speedup_vs_B1']}x | "
            f"vs B1b_KT: {ps['speedup_vs_B1b_KTransformers']}x | vs B2: {ps['speedup_vs_B2_static_lambda']}x ==="
        )
        for aid, m in ps["arms"].items():
            print(
                f"  {aid:33s}: Q-ETPOT={m['q_etpot_ms']:7.2f} ms | Raw={m['raw_tpot_ms']:6.2f} ms | "
                f"p99={m['p99_step_ms']:7.2f} ms | Recall={m['kv_recall_mean']:6.4f} | "
                f"ColdRAM={m['cold_ram_gb']:5.2f} GB | NVMe={m['daily_nvme_gb']:6.2f} GB/d "
                f"({m['ssd_life_years']:5.1f} yr) | IdleW={m['avg_idle_watts']:5.2f} W | OOM={m['vram_oom_total']}"
            )
    print(
        "\n=== Combined Stress (daehan-4070s: C_win vs B1b_KT & B2) ===",
        json.dumps(outcome["profiles_summary"]["combined_stress_daehan_4070s"], indent=2),
    )

    assert outcome["gate"]["verdict"] == "PASS", f"Primary B1 gate failed: {outcome['gate']['failed_gates']}"
    assert outcome["kt_gate"]["verdict"] == "PASS", f"SOTA KT gate failed: {outcome['kt_gate']['failed_gates']}"
    assert outcome["invariants"]["verdict"] == "PASS" and outcome["invariants"]["passed_count"] == 10, (
        f"Invariants failed: {outcome['invariants']['failed_gates']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
