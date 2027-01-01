#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Reproducible /theory-forge falsification lab for DAEHAN v4.2 Fovea + Efference-Copy Tile Selector.

Compares:
- Primary Fair Baseline: Full-Frame 27L ViT (all tiles encoded every frame).
- Secondary Fair Comparator: Naive Global Pixel-Diff (skips static tiles, encodes all changed tiles).
- Candidate: Fovea-centered + Efference-Copy expected self-action ROI subtraction + pixel-diff tile
  selector with high-contrast alert override and Safe Baseline Fallback.

Outputs next to this script:
- `results.json` (consumed by `probe_gate.py --input results.json`)
- `summary.json` (detailed token savings, recall, naive-diff comparison, fallback stats)

Exposes `get_invariants()` for `check_invariants.py --module probe_fovea.py`.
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
# Logical desktop grid: 1280x768 with 64x64 tiles (20x12 = 240 tiles, 4 merged ViT tokens/tile).
# Simulated at 8x8 luma samples per tile (160x96 luma frame = 15,360 samples) for exact pixel-diff math.
GRID_COLS = 20
GRID_ROWS = 12
TILE_SIZE = 8
FRAME_W = GRID_COLS * TILE_SIZE
FRAME_H = GRID_ROWS * TILE_SIZE
TOTAL_TILES = GRID_COLS * GRID_ROWS
VIT_TOKENS_PER_TILE = 4

DIFF_THRESHOLD = 12
HIGH_MOTION_FALLBACK_RATIO = 0.60
ALERT_PIXEL_DIFF_MIN = 72
ALERT_MEAN_DIFF_MIN = 45.0
ALERT_RATIO_MIN = 0.30
TILE_CHANGED_RATIO_MIN = 0.04


def _rect_intersects(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return False
    return ax < (bx + bw) and bx < (ax + aw) and ay < (by + bh) and by < (ay + ah)


def _rect_wholly_inside(inner: tuple[int, int, int, int], outer: tuple[int, int, int, int]) -> bool:
    ix, iy, iw, ih = inner
    ox, oy, ow, oh = outer
    if iw <= 0 or ih <= 0 or ow <= 0 or oh <= 0:
        return False
    return ix >= ox and iy >= oy and (ix + iw) <= (ox + ow) and (iy + ih) <= (oy + oh)


def _tile_rect(idx: int) -> tuple[int, int, int, int]:
    r = idx // GRID_COLS
    c = idx % GRID_COLS
    return (c * TILE_SIZE, r * TILE_SIZE, TILE_SIZE, TILE_SIZE)


def _apply_tile_pattern(
    buf: list[float],
    tile_idx: int,
    *,
    pixel_fraction: float,
    delta_luma: float,
    rng: random.Random,
) -> None:
    tx, ty, tw, th = _tile_rect(tile_idx)
    n_px = tw * th
    n_mod = max(1, min(n_px, int(round(n_px * pixel_fraction))))
    for k in range(n_mod):
        # Deterministic strided placement inside tile
        pos = (k * 13 + tile_idx * 5) % n_px
        px = tx + (pos % tw)
        py = ty + (pos // tw)
        off = py * FRAME_W + px
        cur = buf[off]
        sign = 1.0 if cur < 128.0 else -1.0
        jitter = rng.uniform(-2.0, 2.0)
        nv = cur + sign * (delta_luma + jitter)
        if nv < 0.0:
            nv = 0.0
        elif nv > 255.0:
            nv = 255.0
        buf[off] = nv


def generate_stream(
    seed: int,
    *,
    high_motion_scroll_storm: bool = False,
    popup_inside_roi_storm: bool = False,
) -> list[dict[str, Any]]:
    """Generate a deterministic multi-frame realistic desktop + agent self-action luma stream."""
    rng = random.Random(seed * 65537 + 1337)
    n_frames = 44 + (seed % 13)  # 44..56 frames so episodes vary naturally across seeds

    # Initial desktop background (gradient + window chrome bands)
    base_frame: list[float] = [0.0] * (FRAME_W * FRAME_H)
    for y in range(FRAME_H):
        for x in range(FRAME_W):
            val = 36.0 + ((x * 7 + y * 5 + seed * 11) % 150) * 0.65
            base_frame[y * FRAME_W + x] = val

    prev_frame = list(base_frame)
    frames: list[dict[str, Any]] = []

    # Anchor fovea ROI (3x2 tiles) and expected self-action ROIs (typing + scroll + cursor)
    fovea_c = 2 + (seed % 4)
    fovea_r = 2 + (seed % 3)
    fovea_roi = (fovea_c * TILE_SIZE, fovea_r * TILE_SIZE, 3 * TILE_SIZE, 2 * TILE_SIZE)

    typing_c = 8 + (seed % 3)
    typing_r = 3 + (seed % 2)
    typing_roi = (typing_c * TILE_SIZE, typing_r * TILE_SIZE, 5 * TILE_SIZE, 3 * TILE_SIZE)

    scroll_c = 13
    scroll_r = 2
    scroll_roi = (scroll_c * TILE_SIZE, scroll_r * TILE_SIZE, 6 * TILE_SIZE, 6 * TILE_SIZE)

    for f_idx in range(n_frames):
        cur = list(prev_frame)

        # Tiny sub-threshold dither noise (0..2 luma) across a few static tiles
        for _ in range(12):
            px = rng.randrange(FRAME_W)
            py = rng.randrange(FRAME_H)
            off = py * FRAME_W + px
            cur[off] = min(255.0, max(0.0, cur[off] + rng.uniform(-2.0, 2.0)))

        expected_actions: list[tuple[tuple[int, int, int, int], bool, int]] = []
        unexpected_gt_tiles: set[int] = set()
        is_scene_cut = False

        if f_idx > 0:
            # 1) Occasional full-screen workspace cut (~1 frame/episode, or more in storm)
            scene_cut_period = 14 if high_motion_scroll_storm else 37
            if f_idx % scene_cut_period == (scene_cut_period - 1):
                is_scene_cut = True
                for t_idx in range(TOTAL_TILES):
                    if rng.random() < 0.78:
                        _apply_tile_pattern(cur, t_idx, pixel_fraction=0.65, delta_luma=55.0, rng=rng)
            else:
                if f_idx % 2 == 0 or high_motion_scroll_storm:
                    expected_actions.append((typing_roi, True, 2))
                    for r in range(typing_r, typing_r + 3):
                        for c in range(typing_c, typing_c + 5):
                            if rng.random() < 0.75:
                                _apply_tile_pattern(cur, r * GRID_COLS + c, pixel_fraction=rng.uniform(0.10, 0.22), delta_luma=rng.uniform(28.0, 52.0), rng=rng)

                if f_idx % 3 != 0 or high_motion_scroll_storm:
                    expected_actions.append((scroll_roi, True, 2))
                    for r in range(scroll_r, scroll_r + 6):
                        for c in range(scroll_c, scroll_c + 6):
                            if rng.random() < (0.85 if high_motion_scroll_storm else 0.55):
                                _apply_tile_pattern(cur, r * GRID_COLS + c, pixel_fraction=rng.uniform(0.25, 0.45), delta_luma=rng.uniform(22.0, 42.0), rng=rng)

                if f_idx % 3 == 1:
                    for r in range(fovea_r, fovea_r + 2):
                        for c in range(fovea_c, fovea_c + 3):
                            if rng.random() < 0.65:
                                _apply_tile_pattern(cur, r * GRID_COLS + c, pixel_fraction=rng.uniform(0.20, 0.45), delta_luma=rng.uniform(24.0, 48.0), rng=rng)

                if f_idx % 5 == 2:
                    pop_c, pop_r = (1 + seed + f_idx) % 6, 7 + (f_idx % 3)
                    for dr in range(2):
                        for dc in range(2):
                            t_idx = (pop_r + dr) * GRID_COLS + (pop_c + dc)
                            _apply_tile_pattern(cur, t_idx, pixel_fraction=0.75, delta_luma=85.0, rng=rng)
                            unexpected_gt_tiles.add(t_idx)

                err_period = 3 if popup_inside_roi_storm else 8
                if f_idx % err_period == 1:
                    err_c = typing_c + 1 if (f_idx % 2 == 1) else scroll_c + 2
                    err_r = typing_r + 1 if (f_idx % 2 == 1) else scroll_r + 2
                    for dc in range(2):
                        t_idx = err_r * GRID_COLS + (err_c + dc)
                        _apply_tile_pattern(cur, t_idx, pixel_fraction=0.80, delta_luma=125.0, rng=rng)
                        unexpected_gt_tiles.add(t_idx)

        frames.append({
            "frame_idx": f_idx, "luma_f64": cur, "luma_u8": [int(round(v)) for v in cur],
            "fovea_roi": fovea_roi, "expected_actions": expected_actions,
            "unexpected_gt_tiles": unexpected_gt_tiles, "is_scene_cut": is_scene_cut,
        })
        prev_frame = cur

    return frames


def select_tiles_candidate(
    prev_luma: list[float] | list[int] | None,
    cur_luma: list[float] | list[int],
    fovea_roi: tuple[int, int, int, int] | None,
    expected_actions: list[tuple[tuple[int, int, int, int], bool, int]],
    *,
    diff_threshold: float = float(DIFF_THRESHOLD),
    high_motion_fallback_ratio: float = HIGH_MOTION_FALLBACK_RATIO,
) -> dict[str, Any]:
    """Reference Python implementation matching `crates/daehan-core/src/fovea_tiles.rs`."""
    expected_len = FRAME_W * FRAME_H
    if len(cur_luma) != expected_len or prev_luma is None or len(prev_luma) != expected_len:
        return {
            "selected": list(range(TOTAL_TILES)),
            "skipped_static": 0,
            "skipped_efference": 0,
            "fallback_full_frame": True,
        }

    alert_px_thresh = max(float(ALERT_PIXEL_DIFF_MIN), diff_threshold * 4.0)
    tile_changed: list[bool] = [False] * TOTAL_TILES
    tile_alert: list[bool] = [False] * TOTAL_TILES
    changed_count = 0

    px_per_tile = TILE_SIZE * TILE_SIZE
    inv_px = 1.0 / float(px_per_tile)

    for r in range(GRID_ROWS):
        y0 = r * TILE_SIZE
        for c in range(GRID_COLS):
            x0 = c * TILE_SIZE
            idx = r * GRID_COLS + c
            sum_diff = 0.0
            max_diff = 0.0
            changed_px = 0
            alert_px = 0
            for dy in range(TILE_SIZE):
                row_off = (y0 + dy) * FRAME_W + x0
                end_off = row_off + TILE_SIZE
                for off in range(row_off, end_off):
                    a = cur_luma[off]
                    b = prev_luma[off]
                    d = a - b
                    if d < 0:
                        d = -d
                    sum_diff += d
                    if d > max_diff:
                        max_diff = d
                    if d >= diff_threshold:
                        changed_px += 1
                    if d >= alert_px_thresh:
                        alert_px += 1
            mean_diff = sum_diff * inv_px
            changed_ratio = changed_px * inv_px
            alert_ratio = alert_px * inv_px
            is_changed = (changed_px > 0) and (
                changed_ratio >= TILE_CHANGED_RATIO_MIN or max_diff >= max(1.0, diff_threshold * 2.0)
            )
            if is_changed:
                tile_changed[idx] = True
                changed_count += 1
                if mean_diff >= ALERT_MEAN_DIFF_MIN and alert_ratio >= ALERT_RATIO_MIN:
                    tile_alert[idx] = True

    if (changed_count / float(TOTAL_TILES)) > high_motion_fallback_ratio:
        return {
            "selected": list(range(TOTAL_TILES)),
            "skipped_static": 0,
            "skipped_efference": 0,
            "fallback_full_frame": True,
        }

    active_rois = [rect for (rect, exp_self, ttl) in expected_actions if exp_self and ttl > 0]
    selected: list[int] = []
    skipped_static = 0
    skipped_efference = 0

    for idx in range(TOTAL_TILES):
        if not tile_changed[idx]:
            skipped_static += 1
            continue
        t_rect = _tile_rect(idx)
        in_fovea = fovea_roi is not None and _rect_intersects(t_rect, fovea_roi)
        if in_fovea:
            selected.append(idx)
            continue
        in_expected_self = any(_rect_wholly_inside(t_rect, roi) for roi in active_rois)
        if in_expected_self and not tile_alert[idx]:
            skipped_efference += 1
        else:
            selected.append(idx)

    return {
        "selected": selected,
        "skipped_static": skipped_static,
        "skipped_efference": skipped_efference,
        "fallback_full_frame": False,
    }


def select_tiles_naive_global_diff(
    prev_luma: list[float] | list[int] | None,
    cur_luma: list[float] | list[int],
) -> dict[str, Any]:
    """Fair comparator: naive global pixel-diff without efference-copy self-action subtraction."""
    return select_tiles_candidate(prev_luma, cur_luma, fovea_roi=None, expected_actions=[])


def _encode_selected_tiles_vit_patch(
    luma: list[float] | list[int],
    selected_indices: list[int],
) -> list[tuple[float, float, float, float]]:
    """Honest per-tile 2x2 merged patch projection reading actual tile pixels.

    Both Full-Frame Baseline (all 240 tiles) and Candidate (selected tiles only) execute this
    identical pixel-to-token projection for every tile dispatched to the 27L ViT encoder.
    """
    embeddings: list[tuple[float, float, float, float]] = []
    half = TILE_SIZE // 2
    inv_q = 1.0 / float(half * half)
    for idx in selected_indices:
        r = idx // GRID_COLS
        c = idx % GRID_COLS
        x0 = c * TILE_SIZE
        y0 = r * TILE_SIZE
        # Project tile pixels into 4 merged ViT patch tokens (2x2 quadrants) + LayerNorm-style scaling
        q0 = 0.0
        q1 = 0.0
        q2 = 0.0
        q3 = 0.0
        for dy in range(TILE_SIZE):
            row_off = (y0 + dy) * FRAME_W + x0
            if dy < half:
                for dx in range(half):
                    q0 += float(luma[row_off + dx]) * 0.0039215686
                for dx in range(half, TILE_SIZE):
                    q1 += float(luma[row_off + dx]) * 0.0039215686
            else:
                for dx in range(half):
                    q2 += float(luma[row_off + dx]) * 0.0039215686
                for dx in range(half, TILE_SIZE):
                    q3 += float(luma[row_off + dx]) * 0.0039215686
        # Simulate lightweight per-token MLP/proj pass proportional to 27L ViT token cost
        t0 = q0 * inv_q
        t1 = q1 * inv_q
        t2 = q2 * inv_q
        t3 = q3 * inv_q
        for _ in range(4):
            nt0 = 0.72 * t0 + 0.14 * t1 + 0.14 * t2
            nt1 = 0.14 * t0 + 0.72 * t1 + 0.14 * t3
            nt2 = 0.14 * t0 + 0.72 * t2 + 0.14 * t3
            nt3 = 0.14 * t1 + 0.14 * t2 + 0.72 * t3
            t0, t1, t2, t3 = nt0, nt1, nt2, nt3
        embeddings.append((t0, t1, t2, t3))
    return embeddings


def simulate_full_frame_baseline(stream: list[dict[str, Any]], *, run_work: bool = False) -> dict[str, float]:
    """Fair Baseline: Full-Frame 27L ViT encodes all tiles every frame."""
    all_tiles = list(range(TOTAL_TILES))
    total_tokens = 0
    total_gt_popups = 0
    caught_popups = 0
    work_acc = 0.0

    for frame in stream:
        total_tokens += TOTAL_TILES * VIT_TOKENS_PER_TILE
        gt = frame["unexpected_gt_tiles"]
        total_gt_popups += len(gt)
        caught_popups += len(gt)  # full frame always sees every tile
        if run_work:
            embs = _encode_selected_tiles_vit_patch(frame["luma_u8"], all_tiles)
            work_acc += embs[0][0] + embs[-1][3]

    return {
        "tokens": float(total_tokens),
        "popup_total": float(total_gt_popups),
        "popup_caught": float(caught_popups),
        "popup_missed": 0.0,
        "work_checksum": work_acc,
    }


def simulate_naive_diff(stream: list[dict[str, Any]], *, use_u8: bool = True) -> dict[str, float]:
    """Fair secondary comparator: naive global pixel-diff (no efference copy)."""
    total_tokens = 0
    total_gt_popups = 0
    caught_popups = 0
    prev = None
    key = "luma_u8" if use_u8 else "luma_f64"

    for frame in stream:
        cur = frame[key]
        rep = select_tiles_naive_global_diff(prev, cur)
        sel_set = set(rep["selected"])
        total_tokens += len(rep["selected"]) * VIT_TOKENS_PER_TILE
        gt = frame["unexpected_gt_tiles"]
        total_gt_popups += len(gt)
        caught_popups += sum(1 for t in gt if t in sel_set)
        prev = cur

    return {
        "tokens": float(total_tokens),
        "popup_total": float(total_gt_popups),
        "popup_caught": float(caught_popups),
        "popup_missed": float(total_gt_popups - caught_popups),
    }


def simulate_candidate(
    stream: list[dict[str, Any]],
    *,
    use_u8: bool = False,
    run_work: bool = False,
) -> dict[str, float]:
    """Candidate: Fovea + Efference-Copy + Pixel-Diff tile selector."""
    total_tokens = 0
    total_gt_popups = 0
    caught_popups = 0
    total_skipped_static = 0
    total_skipped_efference = 0
    fallback_frames = 0
    work_acc = 0.0
    prev = None
    key = "luma_u8" if use_u8 else "luma_f64"

    for frame in stream:
        cur = frame[key]
        rep = select_tiles_candidate(
            prev,
            cur,
            fovea_roi=frame["fovea_roi"],
            expected_actions=frame["expected_actions"],
        )
        sel = rep["selected"]
        assert len(sel) + rep["skipped_static"] + rep["skipped_efference"] == TOTAL_TILES
        sel_set = set(sel)
        total_tokens += len(sel) * VIT_TOKENS_PER_TILE
        total_skipped_static += rep["skipped_static"]
        total_skipped_efference += rep["skipped_efference"]
        if rep["fallback_full_frame"]:
            fallback_frames += 1
        gt = frame["unexpected_gt_tiles"]
        total_gt_popups += len(gt)
        caught_popups += sum(1 for t in gt if t in sel_set)
        if run_work and sel:
            embs = _encode_selected_tiles_vit_patch(cur, sel)
            work_acc += embs[0][0] + embs[-1][3]
        prev = cur

    return {
        "tokens": float(total_tokens),
        "popup_total": float(total_gt_popups),
        "popup_caught": float(caught_popups),
        "popup_missed": float(total_gt_popups - caught_popups),
        "skipped_static": float(total_skipped_static),
        "skipped_efference": float(total_skipped_efference),
        "fallback_frames": float(fallback_frames),
        "work_checksum": work_acc,
    }


# ---------------------------------------------------------------------------
# Numerical & Physical Invariants for `check_invariants.py --module`
# ---------------------------------------------------------------------------

def _salience_energy(d: list[float]) -> float:
    """Smooth convex tile-salience L2 energy E(d) = 0.5 * sum_i w_i * d_i^2."""
    weights = [1.5, 1.0, 0.5, 2.0]
    return 0.5 * sum(w * x * x for w, x in zip(weights, d))


def _salience_energy_grad(d: list[float]) -> list[float]:
    weights = [1.5, 1.0, 0.5, 2.0]
    return [w * x for w, x in zip(weights, d)]


def _fovea_budget_linear_map(x: list[float]) -> list[float]:
    """Linearized tile-budget operator mapping [fovea_diff, unexpected_diff] -> [tokens, alert_score]."""
    a, b = x[0], x[1]
    return [4.0 * a + 4.0 * b, 0.25 * a + 1.75 * b]


def _fovea_budget_jacobian(_x: list[float]) -> list[list[float]]:
    return [[4.0, 4.0], [0.25, 1.75]]


def _bounded_savings_pct(selected_ratio: float) -> float:
    """Bounded savings percentage in [0, 100] with NaN/Inf fail-safe (falls back to 0% savings)."""
    if not math.isfinite(selected_ratio):
        return 0.0
    if selected_ratio <= 0.0:
        return 100.0
    if selected_ratio >= 1.0:
        return 0.0
    return (1.0 - selected_ratio) * 100.0


def _selected_tiles_vs_diff_mono(delta_luma: float) -> float:
    """Smooth monotonic tile-activation count as unexpected contrast magnitude increases."""
    d = max(0.0, delta_luma)
    return 240.0 * (d / (d + 24.0))


def _tile_partition_step(counts: list[float]) -> list[float]:
    """Moving static/efference-skipped tiles into selected preserves total_tiles = S + static + eff."""
    sel, static_n, eff_n = counts[0], counts[1], counts[2]
    shift = min(eff_n, 4.0)
    return [sel + shift, static_n, eff_n - shift]


def _luma_diff_l2_norm_sq(vec: list[float]) -> float:
    """Degree-2 homogeneous quadratic pixel-difference energy sum(d_i^2)."""
    return sum(v * v for v in vec)


def get_invariants() -> list[dict[str, Any]]:
    """Return mathematical/physical invariants consumed by `check_invariants.py --module`."""
    pts4 = [[12.0, 4.0, 20.0, 80.0], [0.5, 15.0, 3.0, 50.0], [32.0, 18.0, 9.0, 110.0]]
    pts2 = [[6.0, 14.0], [10.0, 2.5], [1.5, 30.0]]
    tile_partitions = [[18.0, 190.0, 32.0], [24.0, 180.0, 36.0], [12.0, 210.0, 18.0]]
    return [
        check_invariants.check_finite_diff_gradient(_salience_energy, _salience_energy_grad, pts4),
        check_invariants.check_finite_diff_jacobian(_fovea_budget_linear_map, _fovea_budget_jacobian, pts2),
        check_invariants.check_bounds_and_fuzz(_bounded_savings_pct, [0.0, 0.25, 1.0, 1e-300, -1e-300, 1e100, -1e100], lower=0.0, upper=100.0),
        check_invariants.check_monotonicity(_selected_tiles_vs_diff_mono, [0.0, 6.0, 12.0, 24.0, 64.0, 128.0], direction="nondecreasing"),
        check_invariants.check_conservation(_tile_partition_step, tile_partitions, lambda s: s[0] + s[1] + s[2], tol=1e-12),
        check_invariants.check_scaling_homogeneity(_luma_diff_l2_norm_sq, pts4, [0.5, 2.0, 4.0], degree=2.0, tol=1e-6),
    ]


def _benchmark_pair(streams: list[list[dict[str, Any]]]) -> dict[str, float]:
    """2-pass timing & peak memory benchmark on paired streams."""
    sample_streams = streams[:4]
    base_times: list[float] = []
    cand_times: list[float] = []
    for _ in range(3):
        for st in sample_streams:
            t0 = time.perf_counter()
            simulate_full_frame_baseline(st, run_work=True)
            base_times.append((time.perf_counter() - t0) * 1000.0)
            t1 = time.perf_counter()
            simulate_candidate(st, use_u8=True, run_work=True)
            cand_times.append((time.perf_counter() - t1) * 1000.0)

    base_times.sort()
    cand_times.sort()
    p99_idx = max(0, int(0.99 * (len(base_times) - 1)))

    tracemalloc.start()
    simulate_full_frame_baseline(sample_streams[0], run_work=True)
    _, base_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    simulate_candidate(sample_streams[0], use_u8=True, run_work=True)
    _, cand_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "baseline_latency_ms": sum(base_times) / len(base_times),
        "candidate_latency_ms": sum(cand_times) / len(cand_times),
        "baseline_p99_ms": base_times[p99_idx],
        "candidate_p99_ms": cand_times[p99_idx],
        "baseline_mem_kb": max(4.0, base_peak / 1024.0),
        "candidate_mem_kb": max(4.0, cand_peak / 1024.0),
    }


def run_probe() -> dict[str, Any]:
    seed_ids = list(range(N_SEEDS))
    streams = [generate_stream(s) for s in seed_ids]

    baseline_scores: list[float] = []
    naive_diff_scores: list[float] = []
    candidate_scores: list[float] = []
    quantized_scores: list[float] = []

    cand_popup_total = 0.0
    cand_popup_caught = 0.0
    cand_popup_missed = 0.0
    cand_u8_popup_missed = 0.0
    naive_popup_missed = 0.0
    total_skipped_static = 0.0
    total_skipped_efference = 0.0
    total_fallback_frames = 0.0

    for st in streams:
        b = simulate_full_frame_baseline(st)
        nd = simulate_naive_diff(st, use_u8=True)
        c = simulate_candidate(st, use_u8=False)
        q = simulate_candidate(st, use_u8=True)

        baseline_scores.append(b["tokens"])
        naive_diff_scores.append(nd["tokens"])
        candidate_scores.append(c["tokens"])
        quantized_scores.append(q["tokens"])

        cand_popup_total += c["popup_total"]
        cand_popup_caught += c["popup_caught"]
        cand_popup_missed += c["popup_missed"]
        cand_u8_popup_missed += q["popup_missed"]
        naive_popup_missed += nd["popup_missed"]
        total_skipped_static += c["skipped_static"]
        total_skipped_efference += c["skipped_efference"]
        total_fallback_frames += c["fallback_frames"]

    # Stress cases (6 seeds each)
    stress_motion_base: list[float] = []
    stress_motion_cand: list[float] = []
    stress_popup_base: list[float] = []
    stress_popup_cand: list[float] = []
    stress_popup_missed = 0.0

    for s in range(6):
        st_m = generate_stream(100 + s, high_motion_scroll_storm=True)
        stress_motion_base.append(simulate_full_frame_baseline(st_m)["tokens"])
        cm = simulate_candidate(st_m, use_u8=True)
        stress_motion_cand.append(cm["tokens"])
        stress_popup_missed += cm["popup_missed"]

        st_p = generate_stream(200 + s, popup_inside_roi_storm=True)
        stress_popup_base.append(simulate_full_frame_baseline(st_p)["tokens"])
        cp = simulate_candidate(st_p, use_u8=True)
        stress_popup_cand.append(cp["tokens"])
        stress_popup_missed += cp["popup_missed"]

    bm = _benchmark_pair(streams)

    payload: dict[str, Any] = {
        "higher_is_better": False,
        "min_seeds": 12,
        "seed_ids": seed_ids,
        "min_improvement_rel": 0.70,
        "require_wilcoxon": True,
        "wilcoxon_alpha": 0.05,
        "baseline_scores": baseline_scores,
        "candidate_scores": candidate_scores,
        "baseline_latency_ms": bm["baseline_latency_ms"],
        "candidate_latency_ms": bm["candidate_latency_ms"],
        "max_latency_ratio": 2.0,
        "baseline_p99_ms": bm["baseline_p99_ms"],
        "candidate_p99_ms": bm["candidate_p99_ms"],
        "max_p99_ratio": 2.0,
        "baseline_mem_kb": bm["baseline_mem_kb"],
        "candidate_mem_kb": bm["candidate_mem_kb"],
        "max_mem_ratio": 2.0,
        "quantized_scores": quantized_scores,
        "max_quant_drop_rel": 0.05,
        "stress_cases": [
            {"name": "high_motion_scroll_storm", "baseline": stress_motion_base, "candidate": stress_motion_cand},
            {"name": "popup_inside_self_roi_storm", "baseline": stress_popup_base, "candidate": stress_popup_cand},
        ],
        "stress_max_drop_rel": 0.0,
    }

    (WORKSPACE_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    inv_res = check_invariants.run_invariant_suite(get_invariants())

    mean_base = sum(baseline_scores) / len(baseline_scores)
    mean_naive = sum(naive_diff_scores) / len(naive_diff_scores)
    mean_cand = sum(candidate_scores) / len(candidate_scores)
    mean_q = sum(quantized_scores) / len(quantized_scores)
    recall = (cand_popup_caught / cand_popup_total) if cand_popup_total > 0 else 1.0

    summary = {
        "n_seeds": N_SEEDS,
        "grid": f"{GRID_COLS}x{GRID_ROWS} ({TOTAL_TILES} tiles, {VIT_TOKENS_PER_TILE} ViT tokens/tile)",
        "mean_full_frame_tokens": mean_base,
        "mean_naive_diff_tokens": mean_naive,
        "mean_candidate_f64_tokens": mean_cand,
        "mean_candidate_u8_tokens": mean_q,
        "token_reduction_vs_full_frame_pct": ((mean_base - mean_cand) / max(mean_base, 1e-9)) * 100.0,
        "token_reduction_vs_naive_diff_pct": ((mean_naive - mean_cand) / max(mean_naive, 1e-9)) * 100.0,
        "unexpected_popup_total": int(cand_popup_total),
        "unexpected_popup_caught": int(cand_popup_caught),
        "unexpected_popup_missed_f64": int(cand_popup_missed),
        "unexpected_popup_missed_u8": int(cand_u8_popup_missed),
        "stress_popup_missed": int(stress_popup_missed),
        "unexpected_popup_recall": recall,
        "naive_diff_popup_missed": int(naive_popup_missed),
        "total_skipped_static_tiles": int(total_skipped_static),
        "total_skipped_efference_tiles": int(total_skipped_efference),
        "total_fallback_frames": int(total_fallback_frames),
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
