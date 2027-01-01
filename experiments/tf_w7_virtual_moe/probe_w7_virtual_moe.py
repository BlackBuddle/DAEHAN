#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Reproducible /theory-forge falsification lab for Wave 7 Virtual-MoE (`w7_virtual_moe`).

Goal: Dense FFN cosine-clustered Virtual-MoE permutation equivalence (`top_k = K` 0-ULP
lossless invariant) and sparse cone-routing falsification (`top_k = K/2, 3K/4`) vs random
slicing baseline across N >= 10 paired seeds.

Outputs written next to this script:
- `results.json` (primary sparse KLD gate payload for `probe_gate.py --input results.json`)
- `results_topk_half.json` (`M = K/2 = 2` sparse KLD gate payload)
- `results_topk_3q.json` (`M = 3K/4 = 3` sparse KLD gate payload)
- `summary.json` (complete lossless `0-ULP` + `K/2` + `3K/4` MSE/KLD/latency telemetry)
- `golden.jsonl`

Exposes `get_invariants()` for `check_invariants.py --module probe_w7_virtual_moe.py`.
"""
from __future__ import annotations

import json
import importlib
import math
import os
import random
import struct
import sys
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
probe_gate = importlib.import_module("probe_gate")

N_SEEDS = 12
HIDDEN_DIM = 32
INTER_DIM = 64
NUM_EXPERTS = 4
SLICE_INTER = INTER_DIM // NUM_EXPERTS
VOCAB_DIM = 24
NUM_TOKENS = 12
ETHOS_KLD_CEILING = 0.10


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _norm(v: list[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def _normalize(v: list[float]) -> list[float]:
    n = _norm(v)
    if n > 1e-12 and math.isfinite(n):
        inv = 1.0 / n
        return [x * inv for x in v]
    return [0.0] * len(v)


def _silu(x: float) -> float:
    if x >= 0.0:
        return x / (1.0 + math.exp(-min(x, 60.0)))
    ex = math.exp(max(x, -60.0))
    return x * ex / (1.0 + ex)


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def compute_cosine_cluster_permutation(
    w_gate: list[list[float]], k: int, max_iters: int = 8
) -> tuple[list[int], list[list[float]]]:
    """Deterministic balanced cosine-similarity clustering matching `virtual_moe.rs`."""
    i_dim = len(w_gate)
    h_dim = len(w_gate[0])
    cap = i_dim // k
    unit_rows = [_normalize(r) for r in w_gate]
    row_norms = [_norm(r) for r in w_gate]

    chosen = [False] * i_dim
    seed0 = max(range(i_dim), key=lambda r: (row_norms[r], -r))
    chosen[seed0] = True
    centroids = [list(unit_rows[seed0])]
    if row_norms[seed0] <= 1e-12:
        centroids[0] = [1.0] + [0.0] * (h_dim - 1)

    max_sim = [-math.inf] * i_dim
    for c_idx in range(1, k):
        prev = centroids[c_idx - 1]
        for r in range(i_dim):
            s = _dot(unit_rows[r], prev)
            if s > max_sim[r]:
                max_sim[r] = s
        nxt = min((r for r in range(i_dim) if not chosen[r]), key=lambda r: (max_sim[r], r))
        chosen[nxt] = True
        c_vec = list(unit_rows[nxt])
        if row_norms[nxt] <= 1e-12:
            c_vec = [0.0] * h_dim
            c_vec[c_idx % h_dim] = 1.0
        centroids.append(c_vec)

    assignments = [-1] * i_dim
    for _ in range(max_iters):
        sims = [[_dot(unit_rows[r], centroids[c]) for c in range(k)] for r in range(i_dim)]
        order = []
        for r in range(i_dim):
            srt = sorted(sims[r], reverse=True)
            margin = (srt[0] - srt[1]) if k > 1 else 0.0
            order.append((-margin, -srt[0], r))
        order.sort()

        counts = [0] * k
        changed = False
        for _, _, r in order:
            best_c = max((c for c in range(k) if counts[c] < cap), key=lambda c: (sims[r][c], -c))
            counts[best_c] += 1
            if assignments[r] != best_c:
                assignments[r] = best_c
                changed = True

        for c in range(k):
            acc = [0.0] * h_dim
            for r in range(i_dim):
                if assignments[r] == c:
                    u = unit_rows[r]
                    for j in range(h_dim):
                        acc[j] += u[j]
            n = _norm(acc)
            if n > 1e-12:
                centroids[c] = [v / n for v in acc]

        if not changed:
            break

    clusters = [sorted(r for r in range(i_dim) if assignments[r] == c) for c in range(k)]
    perm = [r for grp in clusters for r in grp]
    return perm, centroids


def build_random_slice_partition(
    w_gate: list[list[float]], k: int, seed: int
) -> tuple[list[int], list[list[float]]]:
    """Baseline: equal-size random partition of [0..I) into K slices + slice centroids."""
    rng = random.Random(50_000 + seed)
    i_dim = len(w_gate)
    h_dim = len(w_gate[0])
    cap = i_dim // k
    perm = list(range(i_dim))
    rng.shuffle(perm)
    unit_rows = [_normalize(r) for r in w_gate]
    centroids = []
    for c in range(k):
        acc = [0.0] * h_dim
        for r in perm[c * cap : (c + 1) * cap]:
            for j in range(h_dim):
                acc[j] += unit_rows[r][j]
        centroids.append(_normalize(acc))
    return perm, centroids


def generate_dense_ffn_case(
    seed: int, *, isotropic: bool = False, act_shift: float = 0.0
) -> dict[str, Any]:
    """Generate a Dense SwiGLU FFN test case with realistic directional specialization
    (or isotropic worst-case stress weights when `isotropic=True`)."""
    rng = random.Random(10_000 + seed)
    h_dim = HIDDEN_DIM
    i_dim = INTER_DIM
    k = NUM_EXPERTS
    cap = SLICE_INTER

    # Construct K latent directional cones in R^H.
    cones = [_normalize([rng.gauss(0.0, 1.0) for _ in range(h_dim)]) for _ in range(k)]

    # Build W_gate, W_up [I, H] and W_down [H, I], then shuffle rows so import-time clustering
    # must discover the cones purely from W_gate without index leakage.
    w_gate: list[list[float]] = []
    w_up: list[list[float]] = []
    for idx in range(i_dim):
        cone = cones[idx // cap]
        if isotropic:
            g_row = [rng.gauss(0.0, 0.25) for _ in range(h_dim)]
        else:
            # Structured cone + isotropic noise (realistic trained LLM neuron clustering).
            g_row = [0.72 * cone[j] + rng.gauss(0.0, 0.18) for j in range(h_dim)]
        u_row = [rng.gauss(0.0, 0.22) for _ in range(h_dim)]
        w_gate.append(g_row)
        w_up.append(u_row)

    # Shuffle neuron order so original Dense layout has NO pre-clustered locality.
    row_shuf = list(range(i_dim))
    rng.shuffle(row_shuf)
    w_gate = [w_gate[r] for r in row_shuf]
    w_up = [w_up[r] for r in row_shuf]
    w_down = [[rng.gauss(0.0, 0.20) for _ in range(i_dim)] for _ in range(h_dim)]

    # Logit projection head [V, H] for KLD evaluation.
    lm_head = [[rng.gauss(0.0, 0.45) for _ in range(h_dim)] for _ in range(VOCAB_DIM)]

    # Probe token activations: mixture of cone-aligned inputs + background noise.
    xs: list[list[float]] = []
    for t in range(NUM_TOKENS):
        c_idx = t % k
        cone = cones[c_idx]
        if isotropic:
            x = [rng.gauss(act_shift, 0.7) for _ in range(h_dim)]
        else:
            x = [1.2 * cone[j] + rng.gauss(act_shift, 0.25) for j in range(h_dim)]
        xs.append(x)

    # Exact Dense FFN outputs and softmax distributions for all tokens.
    dense_outs = [eval_dense_ffn(x, w_gate, w_up, w_down) for x in xs]
    dense_probs = [_softmax([_dot(lm_head[v], y) for v in range(VOCAB_DIM)]) for y in dense_outs]

    # Precompute import-time partitions (baseline random vs candidate cosine-clustered).
    rand_perm, rand_cent = build_random_slice_partition(w_gate, k, seed)
    cos_perm, cos_cent = compute_cosine_cluster_permutation(w_gate, k)

    return {
        "seed": seed,
        "w_gate": w_gate,
        "w_up": w_up,
        "w_down": w_down,
        "lm_head": lm_head,
        "xs": xs,
        "dense_outs": dense_outs,
        "dense_probs": dense_probs,
        "rand_slices": _slice_ffn(w_gate, w_up, w_down, rand_perm, k),
        "rand_cent": rand_cent,
        "cos_slices": _slice_ffn(w_gate, w_up, w_down, cos_perm, k),
        "cos_cent": cos_cent,
    }


def _slice_ffn(
    w_gate: list[list[float]],
    w_up: list[list[float]],
    w_down: list[list[float]],
    perm: list[int],
    k: int,
) -> list[tuple[list[list[float]], list[list[float]], list[list[float]]]]:
    cap = len(w_gate) // k
    h_dim = len(w_down)
    slices = []
    for c in range(k):
        rows = perm[c * cap : (c + 1) * cap]
        g_s = [w_gate[r] for r in rows]
        u_s = [w_up[r] for r in rows]
        d_s = [[w_down[h][r] for r in rows] for h in range(h_dim)]
        slices.append((g_s, u_s, d_s))
    return slices


def eval_dense_ffn(
    x: list[float],
    w_gate: list[list[float]],
    w_up: list[list[float]],
    w_down: list[list[float]],
) -> list[float]:
    act = [_silu(_dot(g, x)) * _dot(u, x) for g, u in zip(w_gate, w_up)]
    return [_dot(d_row, act) for d_row in w_down]


def eval_virtual_moe(
    x: list[float],
    slices: list[tuple[list[list[float]], list[list[float]], list[list[float]]]],
    centroids: list[list[float]],
    top_k: int,
    *,
    quantize_f32: bool = False,
) -> list[float]:
    k = len(slices)
    h_dim = len(x)
    if top_k >= k:
        selected = list(range(k))
    else:
        xn = _norm(x)
        inv_x = (1.0 / xn) if xn > 1e-12 else 0.0
        scores = []
        for c in range(k):
            cent = centroids[c]
            if quantize_f32:
                s = sum(_f32(xi) * _f32(ci) for xi, ci in zip(x, cent)) * inv_x
            else:
                s = _dot(x, cent) * inv_x
            scores.append((s, -c, c))
        scores.sort(reverse=True)
        selected = [c for _, _, c in scores[:top_k]]

    out = [0.0] * h_dim
    for eid in selected:
        g_s, u_s, d_s = slices[eid]
        if quantize_f32:
            act = [
                _f32(_silu(sum(_f32(g_j) * _f32(x_j) for g_j, x_j in zip(g, x))))
                * _f32(sum(_f32(u_j) * _f32(x_j) for u_j, x_j in zip(u, x)))
                for g, u in zip(g_s, u_s)
            ]
            for h in range(h_dim):
                out[h] += sum(_f32(d_j) * a_j for d_j, a_j in zip(d_s[h], act))
        else:
            act = [_silu(_dot(g, x)) * _dot(u, x) for g, u in zip(g_s, u_s)]
            for h in range(h_dim):
                out[h] += _dot(d_s[h], act)
    return out


def _softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


def _kld(p: list[float], q: list[float]) -> float:
    eps = 1e-12
    acc = 0.0
    for pi, qi in zip(p, q):
        if pi > eps:
            acc += pi * math.log(pi / max(qi, eps))
    return max(0.0, acc)


def _eval_batch(case: dict[str, Any], use_cosine: bool, top_k: int, *, quantize_f32: bool = False) -> list[list[float]]:
    slices = case["cos_slices"] if use_cosine else case["rand_slices"]
    cent = case["cos_cent"] if use_cosine else case["rand_cent"]
    return [eval_virtual_moe(x, slices, cent, top_k, quantize_f32=quantize_f32) for x in case["xs"]]


def kld_score(preds: list[list[float]], case: dict[str, Any]) -> float:
    lm_head = case["lm_head"]
    dense_probs = case["dense_probs"]
    total = 0.0
    for y, p_ref in zip(preds, dense_probs):
        q_prob = _softmax([_dot(lm_head[v], y) for v in range(VOCAB_DIM)])
        total += _kld(p_ref, q_prob)
    return total / len(preds)


def mse_score(preds: list[list[float]], case: dict[str, Any]) -> float:
    dense_outs = case["dense_outs"]
    total = 0.0
    for y, y_ref in zip(preds, dense_outs):
        total += sum((a - b) ** 2 for a, b in zip(y, y_ref)) / len(y_ref)
    return total / len(preds)


def _evaluate_sparse_regime(
    cases: list[dict[str, Any]],
    stress_iso: list[dict[str, Any]],
    stress_shift: list[dict[str, Any]],
    top_k: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    bm = probe_gate.benchmark_callables(
        lambda c: _eval_batch(c, False, top_k),
        lambda c: _eval_batch(c, True, top_k),
        cases,
        score_fn=kld_score,
        warmup=1,
    )
    base_mse = [mse_score(_eval_batch(c, False, top_k), c) for c in cases]
    cand_mse = [mse_score(_eval_batch(c, True, top_k), c) for c in cases]
    quant_kld = [kld_score(_eval_batch(c, True, top_k, quantize_f32=True), c) for c in cases]

    stress_cases = [
        {
            "name": "isotropic_unstructured_weights",
            "baseline": [kld_score(_eval_batch(c, False, top_k), c) for c in stress_iso],
            "candidate": [kld_score(_eval_batch(c, True, top_k), c) for c in stress_iso],
        },
        {
            "name": "activation_shift_+0.25",
            "baseline": [kld_score(_eval_batch(c, False, top_k), c) for c in stress_shift],
            "candidate": [kld_score(_eval_batch(c, True, top_k), c) for c in stress_shift],
        },
    ]

    payload: dict[str, Any] = {
        "higher_is_better": False,
        "min_seeds": 10,
        "seed_ids": [c["seed"] for c in cases],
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
        "quantized_scores": quant_kld,
        "max_quant_drop_rel": 0.05,
        "stress_cases": stress_cases,
        "stress_max_drop_rel": 0.0,
    }
    gate_res = probe_gate.evaluate_gate(require_seed_ids=True, **payload)
    mean_cand_kld = sum(bm["candidate_scores"]) / len(bm["candidate_scores"])
    mean_base_kld = sum(bm["baseline_scores"]) / len(bm["baseline_scores"])
    mean_cand_mse = sum(cand_mse) / len(cand_mse)
    mean_base_mse = sum(base_mse) / len(base_mse)
    iso_cand_kld = sum(stress_cases[0]["candidate"]) / len(stress_cases[0]["candidate"])

    meta = {
        "top_k": top_k,
        "num_experts": NUM_EXPERTS,
        "mean_baseline_kld": mean_base_kld,
        "mean_candidate_kld": mean_cand_kld,
        "mean_baseline_mse": mean_base_mse,
        "mean_candidate_mse": mean_cand_mse,
        "isotropic_stress_kld": iso_cand_kld,
        "ethos_kld_gate_pass": (mean_cand_kld < ETHOS_KLD_CEILING) and (iso_cand_kld < ETHOS_KLD_CEILING),
        "probe_gate_verdict": gate_res["verdict"],
        "probe_gate_failed_ks": [
            r["kill_switch"] for r in gate_res.get("results", []) if not r.get("passed", True)
        ],
        "wilcoxon_p": gate_res.get("stats", {}).get("wilcoxon_p"),
        "baseline_latency_ms": bm["baseline_latency_ms"],
        "candidate_latency_ms": bm["candidate_latency_ms"],
    }
    return payload, meta


# ---------------------------------------------------------------------------
# Numerical & Structural Invariants for `check_invariants.py --module`
# ---------------------------------------------------------------------------

_INV_CASE = generate_dense_ffn_case(0)
_INV_CENT = _INV_CASE["cos_cent"]
_INV_C0 = _INV_CENT[0]


def _cosine_obj(x: list[float]) -> float:
    n = _norm(x)
    return _dot(x, _INV_C0[: len(x)]) / max(n, 1e-12)


def _cosine_grad(x: list[float]) -> list[float]:
    c = _INV_C0[: len(x)]
    n = _norm(x)
    d = _dot(x, c)
    inv_n = 1.0 / n
    inv_n3 = inv_n / (n * n)
    return [c[i] * inv_n - x[i] * d * inv_n3 for i in range(len(x))]


def _router_linear(x: list[float]) -> list[float]:
    return [_dot(c[: len(x)], x) for c in _INV_CENT]


def _router_jacobian(_x: list[float]) -> list[list[float]]:
    return [list(c[:4]) for c in _INV_CENT]


def _bounded_cosine_scalar(t: float) -> float:
    """Cosine similarity between [t, 1.0] and [1.0, 0.0], bounded in [-1, 1] for all finite t."""
    if not math.isfinite(t):
        return 0.0
    mag = math.hypot(t, 1.0)
    if mag == 0.0 or not math.isfinite(mag):
        return math.copysign(1.0, t) if t != 0.0 else 0.0
    return max(-1.0, min(1.0, t / mag))


def _lossless_vmoe_step(v: list[float]) -> list[float]:
    """Compare lossless top_k=K Virtual-MoE output against exact Dense FFN output."""
    x = v + [0.1] * (HIDDEN_DIM - len(v))
    y_vmoe = eval_virtual_moe(x, _INV_CASE["cos_slices"], _INV_CASE["cos_cent"], NUM_EXPERTS)
    y_dense = eval_dense_ffn(x, _INV_CASE["w_gate"], _INV_CASE["w_up"], _INV_CASE["w_down"])
    # Residual vector must have ~0 norm; encode exact conservation by comparing output L2 energy.
    diff_sq = sum((a - b) ** 2 for a, b in zip(y_vmoe, y_dense))
    return [v[0], v[1] + diff_sq]


def get_invariants() -> list[dict[str, Any]]:
    """Return mathematical/structural invariants consumed by `check_invariants.py --module`."""
    pts4 = [[0.6, -0.4, 0.3, 0.5], [-0.9, 0.7, -0.2, 0.4], [0.25, 0.85, -0.5, 0.15]]
    pts2 = [[0.5, -0.4], [-1.1, 0.8], [0.2, 1.3]]
    return [
        check_invariants.check_finite_diff_gradient(_cosine_obj, _cosine_grad, pts4),
        check_invariants.check_finite_diff_jacobian(_router_linear, _router_jacobian, pts4),
        check_invariants.check_bounds_and_fuzz(
            _bounded_cosine_scalar,
            [0.0, 1e-300, -1e-300, 1e100, -1e100],
            lower=-1.0,
            upper=1.0,
        ),
        check_invariants.check_monotonicity(
            _bounded_cosine_scalar,
            [-5.0, -1.0, 0.0, 1.0, 5.0],
            direction="nondecreasing",
        ),
        check_invariants.check_conservation(
            _lossless_vmoe_step,
            pts2,
            lambda v: v[0] ** 2 + v[1] ** 2,
            tol=1e-11,
        ),
        check_invariants.check_scaling_homogeneity(
            _router_linear,
            pts4,
            [0.5, 2.0, 5.0],
            degree=1.0,
            tol=1e-6,
        ),
    ]


def run_probe() -> dict[str, Any]:
    cases = [generate_dense_ffn_case(seed) for seed in range(N_SEEDS)]
    stress_iso = [generate_dense_ffn_case(100 + s, isotropic=True) for s in range(6)]
    stress_shift = [generate_dense_ffn_case(200 + s, act_shift=0.25) for s in range(6)]

    # 1. Verify lossless top_k == K mathematical identity across all N_SEEDS.
    max_f64_abs_err = 0.0
    max_f32_ulp_diff = 0
    for c in cases:
        for x, y_ref in zip(c["xs"], c["dense_outs"]):
            y_vmoe = eval_virtual_moe(x, c["cos_slices"], c["cos_cent"], NUM_EXPERTS)
            for a, b in zip(y_ref, y_vmoe):
                max_f64_abs_err = max(max_f64_abs_err, abs(a - b))
                ulp = abs(_f32_bits(a) - _f32_bits(b))
                max_f32_ulp_diff = max(max_f32_ulp_diff, ulp)

    # 2. Evaluate sparse top_k = K/2 (2) and top_k = 3K/4 (3) honestly.
    payload_half, meta_half = _evaluate_sparse_regime(cases, stress_iso, stress_shift, NUM_EXPERTS // 2)
    payload_3q, meta_3q = _evaluate_sparse_regime(cases, stress_iso, stress_shift, (3 * NUM_EXPERTS) // 4)

    (WORKSPACE_DIR / "results_topk_half.json").write_text(
        json.dumps(payload_half, indent=2), encoding="utf-8"
    )
    (WORKSPACE_DIR / "results_topk_3q.json").write_text(
        json.dumps(payload_3q, indent=2), encoding="utf-8"
    )
    # Primary results.json represents the default sparse target (top_k = K/2) for probe_gate.py CLI.
    (WORKSPACE_DIR / "results.json").write_text(
        json.dumps(payload_half, indent=2), encoding="utf-8"
    )

    golden_lines = []
    for c in cases:
        y_lossless = eval_virtual_moe(c["xs"][0], c["cos_slices"], c["cos_cent"], NUM_EXPERTS)
        golden_lines.append(
            json.dumps(
                {
                    "id": f"seed_{c['seed']}",
                    "top_k": NUM_EXPERTS,
                    "output_f32": [_f32(v) for v in y_lossless],
                    "kld_topk_half": payload_half["candidate_scores"][c["seed"]],
                    "kld_topk_3q": payload_3q["candidate_scores"][c["seed"]],
                }
            )
        )
    (WORKSPACE_DIR / "golden.jsonl").write_text("\n".join(golden_lines) + "\n", encoding="utf-8")

    inv_res = check_invariants.run_invariant_suite(get_invariants())
    summary = {
        "n_seeds": N_SEEDS,
        "hidden_dim": HIDDEN_DIM,
        "intermediate_dim": INTER_DIM,
        "num_experts": NUM_EXPERTS,
        "lossless_topk_k": {
            "top_k": NUM_EXPERTS,
            "max_f64_abs_err": max_f64_abs_err,
            "max_f32_ulp_diff": max_f32_ulp_diff,
            "zero_ulp_pass": max_f32_ulp_diff == 0,
        },
        "sparse_topk_half": meta_half,
        "sparse_topk_3q": meta_3q,
        "invariants_verdict": inv_res["verdict"],
    }
    (WORKSPACE_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    summary = run_probe()
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
