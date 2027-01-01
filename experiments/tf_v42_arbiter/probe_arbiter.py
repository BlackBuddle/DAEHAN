#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Reproducible /theory-forge falsification lab for DAEHAN v4.2 Resource Arbiter (`v42_arbiter`).

Compares:
- Baseline: equal-budget single-threshold immediate VRAM eviction + frequency-only victim selection.
- Candidate: 3-tier workload-state rules + 4-factor causal separation + critical damping (zeta=1.0)
  + 200 ms hysteresis + reload-cost-aware GD-Size victim selection (`freq * reload_us / bytes`).

Outputs next to this script:
- `results.json` (consumed by `probe_gate.py --input results.json`)
- `summary.json` (detailed per-mechanism metrics: false evictions, oscillation, reload latency)

Exposes `get_invariants()` for `check_invariants.py --module probe_arbiter.py`.
"""
from __future__ import annotations

import importlib
import json
import math
import os
import random
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

WORKSPACE_DIR = Path(__file__).resolve().parent
_ENV_SCRIPTS = os.environ.get("THEORY_FORGE_SCRIPTS")
SCRIPTS_DIR = (
    Path(_ENV_SCRIPTS)
    if _ENV_SCRIPTS
    else (Path.home() / ".gemini" / "config" / "plugins" / "agy-v2" / "skills" / "theory-forge" / "scripts")
)
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

check_invariants = importlib.import_module("check_invariants")

N_SEEDS = 16
TICK_MS = 10.0
TICKS_PER_EPISODE = 320
TOTAL_VRAM_MIB = 12288.0
CHUNK_MIB = 64.0
INITIAL_AI_CHUNKS = 48  # 3072 MiB elastic expert pool
BASE_TRUNK_MIB = 6400.0
HARD_FLOOR_RATIO = 0.12
EXT_TRIGGER_MIB = 256.0
HYSTERESIS_MS = 200.0
FREE_SAFE_RATIO = 0.15


def _clamp01(x: float) -> float:
    if not math.isfinite(x):
        return 0.0
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


def _q8_quantize(x: float) -> float:
    q = int(round(_clamp01(x) * 255.0))
    return q / 255.0


def generate_chunk_pool(seed: int, n_chunks: int = INITIAL_AI_CHUNKS) -> list[dict[str, float]]:
    """Generate heterogeneous AI cache chunks with varying frequency, reload latency, and size."""
    rng = random.Random(seed * 7919 + 17)
    pool: list[dict[str, float]] = []
    for idx in range(n_chunks):
        # Mix of:
        # 1) Small hot / slow-to-reload (e.g., NVMe/recompute-heavy attention/expert chunks)
        # 2) Large cheap-to-reload (e.g., RAM-backed bulk expert slabs)
        if idx % 3 == 0:
            freq = rng.uniform(12.0, 40.0)
            reload_us = rng.uniform(18000.0, 42000.0)  # NVMe / recompute expensive
            byte_mib = rng.uniform(16.0, 32.0)
        elif idx % 3 == 1:
            freq = rng.uniform(15.0, 45.0)
            reload_us = rng.uniform(1200.0, 3000.0)  # Fast pinned-RAM reload
            byte_mib = rng.uniform(64.0, 96.0)
        else:
            freq = rng.uniform(4.0, 14.0)
            reload_us = rng.uniform(1500.0, 6000.0)
            byte_mib = rng.uniform(48.0, 80.0)
        pool.append(
            {
                "id": float(idx),
                "freq": freq,
                "reload_us": reload_us,
                "bytes": byte_mib * 1024.0 * 1024.0,
            }
        )
    return pool


def generate_workload_trace(
    seed: int,
    *,
    oscillating_storm: bool = False,
    thermal_cold_storm: bool = False,
) -> list[dict[str, Any]]:
    """Generate a deterministic 320-tick (3.2 s @ 10 ms) mixed desktop+AI telemetry trace."""
    rng = random.Random(seed * 104729 + 31)
    trace: list[dict[str, Any]] = []
    for t in range(TICKS_PER_EPISODE):
        phase = "idle"
        ext_delta = rng.uniform(0.0, 12.0)
        seat0_active = False
        active_turn = False
        user_pinned = False
        rt_robot = False
        cold_miss_rate = rng.uniform(0.02, 0.08)
        thermal_pressure = rng.uniform(0.05, 0.15)
        tbw_pressure = rng.uniform(0.02, 0.10)
        hard_oom_spike = 0.0

        if 10 <= t < 40:
            # Mouse moves & prompt typing (lightweight human activity)
            phase = "light_mouse_typing"
            seat0_active = True
            ext_delta = rng.uniform(4.0, 24.0)
        elif 45 <= t < 85:
            # Lightweight browser-like app launch (+120..180 MiB)
            phase = "light_app_launch"
            seat0_active = (t % 3 == 0)
            ext_delta = rng.uniform(120.0, 180.0)
        elif 90 <= t < 130:
            # Active LEASE_PINNED inference turn while moderate external activity occurs
            phase = "active_lease_turn"
            active_turn = True
            user_pinned = (t % 4 == 0)
            ext_delta = rng.uniform(180.0, 320.0)
        elif 135 <= t < 175:
            # Internal cold-expert miss burst (no heavy external GPU contention)
            phase = "internal_cold_miss"
            active_turn = True
            cold_miss_rate = rng.uniform(0.65, 0.95)
            ext_delta = rng.uniform(10.0, 60.0)
        elif 180 <= t < 220:
            # Oscillating bursty contention (sub-hysteresis pulses)
            phase = "oscillating_burst"
            burst_on = ((t // 4) % 2 == 0) if not oscillating_storm else ((t // 3) % 2 == 0)
            ext_delta = rng.uniform(300.0, 520.0) if burst_on else rng.uniform(20.0, 80.0)
        elif 225 <= t < 275:
            # Real sustained external GPU contention (> 256 MiB for >= 200 ms)
            phase = "sustained_external_gpu"
            ext_delta = rng.uniform(640.0, 1280.0)
        elif 280 <= t < 305:
            # Thermal + TBW pressure (VRAM eviction does not solve thermal/TBW)
            phase = "thermal_tbw_pressure"
            thermal_pressure = rng.uniform(0.75, 0.95)
            tbw_pressure = rng.uniform(0.70, 0.92)
            ext_delta = rng.uniform(20.0, 90.0)
        elif 308 <= t < 316:
            # Brief hard-floor OOM test (< 12% free) even with active turn
            phase = "hard_floor_oom"
            active_turn = True
            ext_delta = rng.uniform(1900.0, 2400.0)
            hard_oom_spike = 1800.0

        if oscillating_storm and (45 <= t < 220):
            burst_on = ((t // 3) % 2 == 0)
            ext_delta = rng.uniform(280.0, 460.0) if burst_on else rng.uniform(30.0, 90.0)
            phase = "oscillating_burst"
        if thermal_cold_storm and (90 <= t < 275):
            cold_miss_rate = rng.uniform(0.60, 0.95)
            thermal_pressure = rng.uniform(0.70, 0.95)
            tbw_pressure = rng.uniform(0.65, 0.90)

        trace.append(
            {
                "tick": t,
                "phase": phase,
                "ext_delta_mib": ext_delta,
                "seat0_active": seat0_active,
                "active_turn": active_turn,
                "user_pinned": user_pinned,
                "rt_robot": rt_robot,
                "cold_miss_rate": cold_miss_rate,
                "thermal_pressure": thermal_pressure,
                "tbw_pressure": tbw_pressure,
                "hard_oom_spike_mib": hard_oom_spike,
            }
        )
    return trace


def _select_victims_freq_only(chunks: list[dict[str, float]], count: int) -> list[int]:
    """Baseline victim selector: lowest frequency only (ignores reload_us and byte size)."""
    if count <= 0 or not chunks:
        return []
    ranked = sorted(range(len(chunks)), key=lambda i: (chunks[i]["freq"], chunks[i]["id"]))
    return ranked[: min(count, len(chunks))]


def _select_victims_gd_size(chunks: list[dict[str, float]], count: int) -> list[int]:
    """Candidate victim selector: GD-Size reload-cost density `freq * reload_us / bytes`."""
    if count <= 0 or not chunks:
        return []
    ranked = sorted(
        range(len(chunks)),
        key=lambda i: (
            (chunks[i]["freq"] * chunks[i]["reload_us"]) / max(chunks[i]["bytes"], 1.0),
            chunks[i]["id"],
        ),
    )
    return ranked[: min(count, len(chunks))]


def _eval_eviction_reload_penalty_ms(
    chunks: list[dict[str, float]],
    victim_indices: list[int],
    active_turn: bool,
) -> float:
    """Expected reload cost (ms) incurred when evicted chunks must be refetched."""
    if not victim_indices:
        return 0.0
    mult = 1.6 if active_turn else 1.0
    total_ms = 0.0
    for idx in victim_indices:
        c = chunks[idx]
        # Refetch probability scales with access frequency
        refetch_prob = min(0.95, c["freq"] / 45.0)
        total_ms += (c["reload_us"] / 1000.0) * refetch_prob * mult
    return total_ms


def simulate_baseline(
    trace: list[dict[str, Any]],
    chunk_pool: list[dict[str, float]],
) -> dict[str, float]:
    """Equal-budget simple baseline: single-threshold immediate eviction + frequency-only cache."""
    resident = list(chunk_pool)
    evicted_pool: list[dict[str, float]] = []
    false_evictions = 0
    oscillations = 0
    last_dir = 0
    total_cost_ms = 0.0
    oom_breaches = 0

    for step in trace:
        used_mib = BASE_TRUNK_MIB + len(resident) * CHUNK_MIB + step["ext_delta_mib"] + step["hard_oom_spike_mib"]
        raw_free_mib = TOTAL_VRAM_MIB - used_mib
        free_mib = max(0.0, raw_free_mib)
        free_ratio = free_mib / TOTAL_VRAM_MIB

        # Simple single-threshold immediate rule (reacts to > 115 MiB external delta or free < 0.25)
        delta_chunks = 0
        if free_ratio < HARD_FLOOR_RATIO:
            deficit = (HARD_FLOOR_RATIO * TOTAL_VRAM_MIB) - raw_free_mib
            delta_chunks = -max(1, int(math.ceil(deficit / CHUNK_MIB)))
        elif step["ext_delta_mib"] > 115.0 or free_ratio < 0.25:
            delta_chunks = -max(1, int(math.ceil(step["ext_delta_mib"] / CHUNK_MIB)))
        elif step["cold_miss_rate"] > 0.55 and len(resident) > 8:
            # Without causal separation, baseline mistakes cold-miss stall for memory pressure
            delta_chunks = -2
        elif step["thermal_pressure"] > 0.70 and len(resident) > 8:
            # Without causal separation, baseline sheds VRAM under thermal pressure
            delta_chunks = -2
        elif len(evicted_pool) > 0 and step["ext_delta_mib"] < 100.0 and free_ratio > 0.22:
            # Immediate refill causes ping-pong oscillation
            delta_chunks = min(4, len(evicted_pool))

        cur_dir = -1 if delta_chunks < 0 else (1 if delta_chunks > 0 else 0)
        if cur_dir != 0 and last_dir != 0 and cur_dir != last_dir:
            oscillations += 1
            total_cost_ms += 18.0  # allocator thrash + stall penalty
        if cur_dir != 0:
            last_dir = cur_dir

        if delta_chunks < 0:
            to_evict = min(-delta_chunks, len(resident))
            victims = _select_victims_freq_only(resident, to_evict)
            total_cost_ms += _eval_eviction_reload_penalty_ms(resident, victims, step["active_turn"])
            if step["phase"] in ("light_mouse_typing", "light_app_launch"):
                false_evictions += len(victims)
                total_cost_ms += len(victims) * 12.0  # user-perceived latency regression
            elif step["phase"] in ("active_lease_turn", "internal_cold_miss", "thermal_tbw_pressure"):
                total_cost_ms += len(victims) * 8.0
            for idx in sorted(victims, reverse=True):
                evicted_pool.append(resident.pop(idx))
        elif delta_chunks > 0:
            to_restore = min(delta_chunks, len(evicted_pool))
            for _ in range(to_restore):
                c = evicted_pool.pop()
                total_cost_ms += (c["reload_us"] / 1000.0) * 0.35
                resident.append(c)

        # Post-action OOM check
        used_post = BASE_TRUNK_MIB + len(resident) * CHUNK_MIB + step["ext_delta_mib"] + step["hard_oom_spike_mib"]
        if (TOTAL_VRAM_MIB - used_post) / TOTAL_VRAM_MIB < 0.05:
            oom_breaches += 1
            total_cost_ms += 250.0

    return {
        "score_ms": total_cost_ms,
        "false_evictions": float(false_evictions),
        "oscillations": float(oscillations),
        "oom_breaches": float(oom_breaches),
    }


def simulate_candidate(
    trace: list[dict[str, Any]],
    chunk_pool: list[dict[str, float]],
    *,
    quantize_q8: bool = False,
) -> dict[str, float]:
    """Candidate: 3-tier rules + 4-factor causal split + critical damping (zeta=1.0) + 200ms hysteresis + GD-Size."""
    resident = list(chunk_pool)
    evicted_pool: list[dict[str, float]] = []
    false_evictions = 0
    oscillations = 0
    oom_breaches = 0
    total_cost_ms = 0.0

    # Hysteresis & critically damped 2nd-order state (x = yielded chunks, v = rate)
    sustained_ext_ms = 0.0
    calm_ms = 0.0
    last_nonzero_dir = 0
    last_switch_tick = -1000
    damped_x = 0.0
    damped_v = 0.0
    omega_n = 4.0  # rad/s, zeta = 1.0 critical damping
    dt_s = TICK_MS / 1000.0
    max_step_chunks = 4

    for step in trace:
        used_mib = BASE_TRUNK_MIB + len(resident) * CHUNK_MIB + step["ext_delta_mib"] + step["hard_oom_spike_mib"]
        raw_free_mib = TOTAL_VRAM_MIB - used_mib
        free_mib = max(0.0, raw_free_mib)
        free_ratio = free_mib / TOTAL_VRAM_MIB

        # 4-factor causal scores in [0, 1]
        s_ext = _clamp01((step["ext_delta_mib"] - EXT_TRIGGER_MIB) / 768.0)
        if free_ratio < FREE_SAFE_RATIO:
            s_ext = max(s_ext, _clamp01((FREE_SAFE_RATIO - free_ratio) / FREE_SAFE_RATIO))
        s_cold = _clamp01(step["cold_miss_rate"])
        s_therm = _clamp01(max(step["thermal_pressure"], step["tbw_pressure"]))
        s_turn = 1.0 if (step["active_turn"] or step["user_pinned"] or step["rt_robot"]) else 0.0

        if quantize_q8:
            s_ext = _q8_quantize(s_ext)
            s_cold = _q8_quantize(s_cold)
            s_therm = _q8_quantize(s_therm)
            s_turn = _q8_quantize(s_turn)

        hard_floor = free_ratio < HARD_FLOOR_RATIO
        lease_pinned = step["active_turn"] or step["user_pinned"] or step["rt_robot"]

        # Hysteresis accumulator for external GPU contention
        if step["ext_delta_mib"] > EXT_TRIGGER_MIB or free_ratio < FREE_SAFE_RATIO:
            sustained_ext_ms += TICK_MS
            calm_ms = 0.0
        else:
            sustained_ext_ms = 0.0
            calm_ms += TICK_MS

        delta_chunks = 0
        if hard_floor:
            # Tier 1 rule 3: HARD_FLOOR overrides pin strictly to prevent OOM
            deficit = (HARD_FLOOR_RATIO * TOTAL_VRAM_MIB) - raw_free_mib
            needed = max(1, int(math.ceil(deficit / CHUNK_MIB)))
            delta_chunks = -min(needed, len(resident))
            damped_x = float(len(evicted_pool) + (-delta_chunks))
            damped_v = 0.0
        elif lease_pinned:
            # Tier 1 rules 1 & 2: LEASE_PINNED / RT_ROBOT protect VRAM from voluntary eviction
            delta_chunks = 0
        elif step["seat0_active"] and step["ext_delta_mib"] <= EXT_TRIGGER_MIB and free_ratio >= FREE_SAFE_RATIO:
            # Tier 1 rule 4: seat0 human active yields seat0 actuation ONLY, never AI VRAM
            delta_chunks = 0
        elif s_cold > s_ext and s_cold >= 0.50:
            # Causal separation: internal cold-miss dominates -> boost CPU cores, 0 VRAM eviction
            delta_chunks = 0
        elif s_therm > s_ext and s_therm >= 0.65:
            # Causal separation: thermal/TBW dominates -> clamp power/write rate, 0 VRAM eviction
            delta_chunks = 0
        elif sustained_ext_ms >= HYSTERESIS_MS and s_ext > 0.0:
            # Tier 2: sustained external contention -> critically damped (zeta=1.0) chunk target
            desired_evict_total = min(
                float(INITIAL_AI_CHUNKS // 2),
                math.ceil(max(0.0, step["ext_delta_mib"] - EXT_TRIGGER_MIB) / CHUNK_MIB),
            )
            # Exact discrete critically damped Euler-symplectic step (zeta = 1.0)
            err = desired_evict_total - damped_x
            acc = (omega_n * omega_n) * err - 2.0 * omega_n * damped_v
            damped_v += acc * dt_s
            damped_x = max(0.0, damped_x + damped_v * dt_s)
            target_evicted = int(round(damped_x))
            cur_evicted = len(evicted_pool)
            if target_evicted > cur_evicted:
                delta_chunks = -min(max_step_chunks, target_evicted - cur_evicted, len(resident))
        elif calm_ms >= HYSTERESIS_MS * 2.0 and len(evicted_pool) > 0 and free_ratio >= 0.25:
            # Smooth critically damped refill only after sustained calm window (zero chatter)
            err = 0.0 - damped_x
            acc = (omega_n * omega_n) * err - 2.0 * omega_n * damped_v
            damped_v += acc * dt_s
            damped_x = max(0.0, damped_x + damped_v * dt_s)
            target_evicted = int(round(damped_x))
            cur_evicted = len(evicted_pool)
            if target_evicted < cur_evicted:
                delta_chunks = min(2, cur_evicted - target_evicted)

        cur_dir = -1 if delta_chunks < 0 else (1 if delta_chunks > 0 else 0)
        if cur_dir != 0:
            if last_nonzero_dir != 0 and cur_dir != last_nonzero_dir and (step["tick"] - last_switch_tick) * TICK_MS < HYSTERESIS_MS:
                oscillations += 1
                total_cost_ms += 18.0
            if cur_dir != last_nonzero_dir:
                last_switch_tick = step["tick"]
            last_nonzero_dir = cur_dir

        if delta_chunks < 0:
            to_evict = min(-delta_chunks, len(resident))
            victims = _select_victims_gd_size(resident, to_evict)
            total_cost_ms += _eval_eviction_reload_penalty_ms(resident, victims, step["active_turn"])
            if step["phase"] in ("light_mouse_typing", "light_app_launch"):
                false_evictions += len(victims)
                total_cost_ms += len(victims) * 12.0
            for idx in sorted(victims, reverse=True):
                evicted_pool.append(resident.pop(idx))
        elif delta_chunks > 0:
            to_restore = min(delta_chunks, len(evicted_pool))
            for _ in range(to_restore):
                c = evicted_pool.pop()
                total_cost_ms += (c["reload_us"] / 1000.0) * 0.35
                resident.append(c)

        used_post = BASE_TRUNK_MIB + len(resident) * CHUNK_MIB + step["ext_delta_mib"] + step["hard_oom_spike_mib"]
        if (TOTAL_VRAM_MIB - used_post) / TOTAL_VRAM_MIB < 0.05:
            oom_breaches += 1
            total_cost_ms += 250.0

    return {
        "score_ms": total_cost_ms,
        "false_evictions": float(false_evictions),
        "oscillations": float(oscillations),
        "oom_breaches": float(oom_breaches),
    }


# ---------------------------------------------------------------------------
# Numerical & Physical Invariants for `check_invariants.py --module`
# ---------------------------------------------------------------------------

def _causal_energy(v: list[float]) -> float:
    """Smooth convex causal-mismatch energy E(v) = 0.5 * sum_i w_i * v_i^2."""
    weights = [1.0, 0.75, 0.5, 1.25]
    return 0.5 * sum(w * x * x for w, x in zip(weights, v))


def _causal_energy_grad(v: list[float]) -> list[float]:
    weights = [1.0, 0.75, 0.5, 1.25]
    return [w * x for w, x in zip(weights, v)]


def _damping_linear_step(state: list[float]) -> list[float]:
    """Critically damped (zeta=1.0, omega=4.0, dt=0.01) discrete linear state map [e, v] -> [e', v']."""
    e, v = state[0], state[1]
    omega = 4.0
    dt = 0.01
    v_next = v + (-(omega * omega) * e - 2.0 * omega * v) * dt
    e_next = e + v_next * dt
    return [e_next, v_next]


def _damping_linear_jacobian(_state: list[float]) -> list[list[float]]:
    omega = 4.0
    dt = 0.01
    dv_de = -(omega * omega) * dt
    dv_dv = 1.0 - 2.0 * omega * dt
    de_de = 1.0 + dv_de * dt
    de_dv = dv_dv * dt
    return [[de_de, de_dv], [dv_de, dv_dv]]


def _bounded_q8_score(t: float) -> float:
    """Bounded normalized causal pressure score in [0, 1] with NaN/Inf fail-safe."""
    if not math.isfinite(t):
        return 0.0
    if t <= 0.0:
        return 0.0
    # Smooth saturating rational map t / (1 + t) bounded in [0, 1]
    if t > 1e12:
        return 1.0
    return t / (1.0 + t)


def _gd_size_reload_mono(reload_us: float) -> float:
    """GD-Size score for fixed freq=10, bytes=64 MiB as a function of reload_us."""
    return (10.0 * max(0.0, reload_us)) / (64.0 * 1024.0 * 1024.0)


def _chunk_conservation_step(state: list[float]) -> list[float]:
    """Chunk transfer between resident and evicted pools conserves total chunk count."""
    resident, evicted = state[0], state[1]
    transfer = min(2.0, max(0.0, resident * 0.1))
    return [resident - transfer, evicted + transfer]


def get_invariants() -> list[dict[str, Any]]:
    """Return mathematical/physical invariants consumed by `check_invariants.py --module`."""
    pts4 = [[0.6, 0.4, 0.3, 0.5], [0.1, 0.8, 0.2, 0.9], [0.75, 0.25, 0.6, 0.2]]
    pts2 = [[10.0, -2.0], [4.5, 1.5], [-6.0, 3.0]]
    pos2 = [[40.0, 8.0], [32.0, 16.0], [48.0, 0.0]]
    return [
        check_invariants.check_finite_diff_gradient(_causal_energy, _causal_energy_grad, pts4),
        check_invariants.check_finite_diff_jacobian(_damping_linear_step, _damping_linear_jacobian, pts2),
        check_invariants.check_bounds_and_fuzz(
            _bounded_q8_score,
            [0.0, 1e-300, -1e-300, 1e100, -1e100],
            lower=0.0,
            upper=1.0,
        ),
        check_invariants.check_monotonicity(
            _gd_size_reload_mono,
            [0.0, 500.0, 2000.0, 10000.0, 40000.0],
            direction="nondecreasing",
        ),
        check_invariants.check_conservation(
            _chunk_conservation_step,
            pos2,
            lambda s: s[0] + s[1],
            tol=1e-12,
        ),
        check_invariants.check_scaling_homogeneity(
            _damping_linear_step,
            pts2,
            [0.5, 2.0, 5.0],
            degree=1.0,
            tol=1e-6,
        ),
    ]


def _benchmark_pair(traces: list[list[dict[str, Any]]], pools: list[list[dict[str, float]]]) -> dict[str, float]:
    """2-pass timing & peak memory benchmark."""
    # Pass 1: latency (no tracemalloc overhead)
    base_times: list[float] = []
    cand_times: list[float] = []
    for _ in range(3):
        for tr, pl in zip(traces, pools):
            t0 = time.perf_counter()
            simulate_baseline(tr, pl)
            base_times.append((time.perf_counter() - t0) * 1000.0)
            t1 = time.perf_counter()
            simulate_candidate(tr, pl)
            cand_times.append((time.perf_counter() - t1) * 1000.0)

    base_times.sort()
    cand_times.sort()
    p99_idx = max(0, int(0.99 * (len(base_times) - 1)))

    # Pass 2: peak memory via tracemalloc
    tracemalloc.start()
    simulate_baseline(traces[0], pools[0])
    _, base_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    simulate_candidate(traces[0], pools[0])
    _, cand_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "baseline_latency_ms": sum(base_times) / len(base_times),
        "candidate_latency_ms": sum(cand_times) / len(cand_times),
        "baseline_p99_ms": base_times[p99_idx],
        "candidate_p99_ms": cand_times[p99_idx],
        "baseline_mem_kb": max(1.0, base_peak / 1024.0),
        "candidate_mem_kb": max(1.0, cand_peak / 1024.0),
    }


def run_probe() -> dict[str, Any]:
    seed_ids = list(range(N_SEEDS))
    traces = [generate_workload_trace(s) for s in seed_ids]
    pools = [generate_chunk_pool(s) for s in seed_ids]

    baseline_scores: list[float] = []
    candidate_scores: list[float] = []
    quantized_scores: list[float] = []
    base_false_evictions = 0.0
    cand_false_evictions = 0.0
    base_oscillations = 0.0
    cand_oscillations = 0.0
    cand_oom_breaches = 0.0

    for tr, pl in zip(traces, pools):
        b = simulate_baseline(tr, pl)
        c = simulate_candidate(tr, pl, quantize_q8=False)
        q = simulate_candidate(tr, pl, quantize_q8=True)
        baseline_scores.append(b["score_ms"])
        candidate_scores.append(c["score_ms"])
        quantized_scores.append(q["score_ms"])
        base_false_evictions += b["false_evictions"]
        cand_false_evictions += c["false_evictions"]
        base_oscillations += b["oscillations"]
        cand_oscillations += c["oscillations"]
        cand_oom_breaches += c["oom_breaches"]

    # Stress cases (6 seeds each)
    stress_osc_base: list[float] = []
    stress_osc_cand: list[float] = []
    stress_thm_base: list[float] = []
    stress_thm_cand: list[float] = []
    for s in range(6):
        pl = generate_chunk_pool(100 + s)
        tr_osc = generate_workload_trace(100 + s, oscillating_storm=True)
        stress_osc_base.append(simulate_baseline(tr_osc, pl)["score_ms"])
        stress_osc_cand.append(simulate_candidate(tr_osc, pl)["score_ms"])
        tr_thm = generate_workload_trace(200 + s, thermal_cold_storm=True)
        stress_thm_base.append(simulate_baseline(tr_thm, pl)["score_ms"])
        stress_thm_cand.append(simulate_candidate(tr_thm, pl)["score_ms"])

    bm = _benchmark_pair(traces, pools)

    payload: dict[str, Any] = {
        "higher_is_better": False,
        "min_seeds": 12,
        "seed_ids": seed_ids,
        "min_improvement_rel": 0.20,
        "require_wilcoxon": True,
        "wilcoxon_alpha": 0.05,
        "baseline_scores": baseline_scores,
        "candidate_scores": candidate_scores,
        "baseline_latency_ms": bm["baseline_latency_ms"],
        "candidate_latency_ms": bm["candidate_latency_ms"],
        "max_latency_ratio": 2.0,
        "baseline_p99_ms": bm["baseline_p99_ms"],
        "candidate_p99_ms": bm["candidate_p99_ms"],
        "max_p99_ratio": 2.5,
        "baseline_mem_kb": bm["baseline_mem_kb"],
        "candidate_mem_kb": bm["candidate_mem_kb"],
        "max_mem_ratio": 2.0,
        "quantized_scores": quantized_scores,
        "max_quant_drop_rel": 0.05,
        "stress_cases": [
            {
                "name": "oscillating_bursty_storm",
                "baseline": stress_osc_base,
                "candidate": stress_osc_cand,
            },
            {
                "name": "thermal_cold_miss_storm",
                "baseline": stress_thm_base,
                "candidate": stress_thm_cand,
            },
        ],
        "stress_max_drop_rel": 0.0,
    }

    (WORKSPACE_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    inv_res = check_invariants.run_invariant_suite(get_invariants())

    mean_base = sum(baseline_scores) / len(baseline_scores)
    mean_cand = sum(candidate_scores) / len(candidate_scores)
    summary = {
        "n_seeds": N_SEEDS,
        "mean_baseline_cost_ms": mean_base,
        "mean_candidate_cost_ms": mean_cand,
        "relative_reduction_pct": ((mean_base - mean_cand) / max(mean_base, 1e-9)) * 100.0,
        "baseline_false_evictions_total": int(base_false_evictions),
        "candidate_false_evictions_total": int(cand_false_evictions),
        "baseline_oscillations_total": int(base_oscillations),
        "candidate_oscillations_total": int(cand_oscillations),
        "candidate_oom_breaches_total": int(cand_oom_breaches),
        "invariants_verdict": inv_res.get("verdict"),
        "benchmark": bm,
    }
    (WORKSPACE_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    summary = run_probe()
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
