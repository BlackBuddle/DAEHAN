#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Reproducible /theory-forge probe harness for 'brain_os_v3' (invent).

Goal: Homeostatic Primal-Dual Endocrine Brain-OS: Asymmetric GPU-INT4/CPU-1.65b-HugePage MoE Co-Execution, Foveated DMA-BUF Retina, and Sleep-Consolidated Direct-NVMe Hippocampus on 8GB-VRAM+32GB-DDR5 Host

Replace baseline_fn / candidate_fn / invariant checks below with the real bottleneck probe.
Outputs written next to this script:
  - results.json   (validated by probe_gate.py --input results.json)
  - golden.jsonl   (validated by check_equivalence.py --golden golden.jsonl --target ...)
Exposes get_invariants() for check_invariants.py --module <this_file>.
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any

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

GOAL = 'Homeostatic Primal-Dual Endocrine Brain-OS: Asymmetric GPU-INT4/CPU-1.65b-HugePage MoE Co-Execution, Foveated DMA-BUF Retina, and Sleep-Consolidated Direct-NVMe Hippocampus on 8GB-VRAM+32GB-DDR5 Host'
N_SEEDS = 12
SIGNAL_LEN = 128


def _generate_case(seed: int, noise_std: float = 0.65, drift: float = 0.0) -> dict[str, Any]:
    rng = random.Random(10_000 + seed)
    truth = [math.sin(0.06 * t + 0.3 * seed) * (1.0 + drift) for t in range(SIGNAL_LEN)]
    obs = [v + rng.gauss(0.0, noise_std) for v in truth]
    return {"seed": seed, "truth": truth, "obs": obs, "noise_var": noise_std * noise_std}


def baseline_fn(case: dict[str, Any]) -> list[float]:
    """Strong simple baseline: 3-tap causal moving average."""
    obs = case["obs"]
    out: list[float] = []
    acc = 0.0
    for i, val in enumerate(obs):
        acc += val
        if i >= 3:
            acc -= obs[i - 3]
            out.append(acc / 3.0)
        else:
            out.append(acc / (i + 1))
    return out


def candidate_fn(case: dict[str, Any], *, quantize_f32: bool = False) -> list[float]:
    """Candidate formulation: Kalata steady-state 2-state (position+velocity) alpha-beta Kalman filter."""
    obs = case["obs"]
    sigma_a = 0.008
    sigma_z = math.sqrt(max(1e-6, case.get("noise_var", 0.4225)))
    # Tracking index lambda = sigma_a * dt^2 / sigma_z (dt = 1) -> exact steady-state Kalata gains:
    lam = sigma_a / sigma_z
    r_k = (4.0 + lam - math.sqrt(8.0 * lam + lam * lam)) / 4.0
    alpha = 1.0 - r_k * r_k
    beta = 2.0 * (2.0 - alpha) - 4.0 * math.sqrt(max(1e-12, 1.0 - alpha))

    pos = 0.5 * (obs[0] + obs[1]) if len(obs) > 1 else obs[0]
    vel = 0.0
    out: list[float] = []
    if quantize_f32:
        q32 = probe_gate.quantize_float32
        for val in obs:
            pred_pos = pos + vel
            resid = val - pred_pos
            pos = q32(pred_pos + alpha * resid)
            vel = q32(vel + beta * resid)
            out.append(pos)
    else:
        for val in obs:
            pred_pos = pos + vel
            resid = val - pred_pos
            pos = pred_pos + alpha * resid
            vel = vel + beta * resid
            out.append(pos)
    return out


def rmse_score(pred: list[float], case: dict[str, Any]) -> float:
    truth = case["truth"]
    mse = sum((p - t) ** 2 for p, t in zip(pred, truth)) / len(truth)
    return math.sqrt(mse)


# --- Analytical kernel & invariants for check_invariants.py ---

def _energy_objective(x: list[float]) -> float:
    return 0.5 * (x[0] * x[0] + 2.0 * x[1] * x[1]) + 0.25 * math.sin(x[0] * x[1])


def _energy_grad(x: list[float]) -> list[float]:
    c = 0.25 * math.cos(x[0] * x[1])
    return [x[0] + c * x[1], 2.0 * x[1] + c * x[0]]


def _state_map(x: list[float]) -> list[float]:
    return [0.8 * x[0] + 0.2 * x[1], -0.1 * x[0] + 0.9 * x[1]]


def _state_jac(_x: list[float]) -> list[list[float]]:
    return [[0.8, 0.2], [-0.1, 0.9]]


def _safe_saturation(x: float) -> float:
    clamped = max(-50.0, min(50.0, float(x)))
    return math.tanh(clamped)


def _orthogonal_step(v: list[float]) -> list[float]:
    c, s = math.cos(0.4), math.sin(0.4)
    return [c * v[0] - s * v[1], s * v[0] + c * v[1]]


def get_invariants() -> list[dict[str, Any]]:
    """Return invariant checks consumed by check_invariants.py --module."""
    pts = [[0.5, -0.4], [-1.1, 0.8], [0.2, 1.3]]
    return [
        check_invariants.check_finite_diff_gradient(_energy_objective, _energy_grad, pts),
        check_invariants.check_finite_diff_jacobian(_state_map, _state_jac, pts),
        check_invariants.check_bounds_and_fuzz(
            _safe_saturation,
            [0.0, 1e-300, -1e-300, 1e100, -1e100],
            lower=-1.0,
            upper=1.0,
        ),
        check_invariants.check_monotonicity(_safe_saturation, [-5.0, -1.0, 0.0, 1.0, 5.0], direction="nondecreasing"),
        check_invariants.check_conservation(_orthogonal_step, pts, lambda v: v[0] ** 2 + v[1] ** 2, tol=1e-9),
        check_invariants.check_scaling_homogeneity(_state_map, pts, [0.5, 2.0, 5.0], degree=1.0, tol=1e-6),
    ]


def run_probe() -> dict[str, Any]:
    cases = [_generate_case(seed) for seed in range(N_SEEDS)]
    bm = probe_gate.benchmark_callables(
        baseline_fn,
        candidate_fn,
        cases,
        score_fn=rmse_score,
        warmup=2,
    )
    quant_scores = [rmse_score(candidate_fn(c, quantize_f32=True), c) for c in cases]

    stress_high_noise = [_generate_case(100 + s, noise_std=1.10) for s in range(6)]
    stress_drift = [_generate_case(200 + s, noise_std=0.75, drift=0.20) for s in range(6)]
    stress_cases = [
        {
            "name": "high_noise_1.7x",
            "baseline": [rmse_score(baseline_fn(c), c) for c in stress_high_noise],
            "candidate": [rmse_score(candidate_fn(c), c) for c in stress_high_noise],
        },
        {
            "name": "gain_drift_+20%",
            "baseline": [rmse_score(baseline_fn(c), c) for c in stress_drift],
            "candidate": [rmse_score(candidate_fn(c), c) for c in stress_drift],
        },
    ]

    results_payload: dict[str, Any] = {
        "higher_is_better": False,
        "min_seeds": 10,
        "min_improvement_rel": 0.05,
        "require_wilcoxon": True,
        "wilcoxon_alpha": 0.05,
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
        "max_quant_drop_rel": 0.05,
        "stress_cases": stress_cases,
        "stress_max_drop_rel": 0.0,
    }

    results_path = WORKSPACE_DIR / "results.json"
    results_path.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")

    golden_path = WORKSPACE_DIR / "golden.jsonl"
    golden_lines: list[str] = []
    for idx, case in enumerate(cases):
        rec = {
            "id": f"seed_{case['seed']}",
            "input": {"obs": case["obs"], "noise_var": case["noise_var"]},
            "output": candidate_fn(case),
            "latency_ms": bm["candidate"]["latencies_ms"][idx],
        }
        golden_lines.append(json.dumps(rec))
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
    return {"gate": gate_res, "invariants": inv_res}


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    outcome = run_probe()
    print(outcome["gate"]["markdown"])
    print()
    print(outcome["invariants"]["markdown"])
    passed = outcome["gate"]["verdict"] == "PASS" and outcome["invariants"]["verdict"] == "PASS"
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
