<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 | Copyright (c) 2026 BlackBuddle -->
# Locked Experiment Spec — `/theory-forge` (apply)

- **Date**: `2027-01-02` | **Slug**: `v42_fovea_diff` | **Mode**: `apply`
- **Workspace Dir**: `experiments/tf_v42_fovea_diff`
- **Goal**: Falsify Fovea-Centered + Efference-Copy Self-Action ROI Subtraction + Pixel-Diff Tile Selection against Full-Frame 27L ViT encoding (and benchmark against a fair Naive Global Pixel-Diff comparator) across `N = 16` paired realistic desktop + agent self-action streams.

## 1. Canonical Form ($x, u, y, w, \mathcal{C}, J$)

| Symbol | Role | Domain / Dimensions | Units / Data Type | Notes |
|---|---|---|---|---|
| $x$ | Luma frame pair + gaze/action context | $(I_{t-1}, I_t \in \{0..255\}^{H \times W}, R_{\text{fovea}}, \{R_{\text{act},k}\})$ | `u8` luma, pixel rects | `20 x 12 = 240` tiles (`64x64` desktop tiles, `4` merged ViT tokens/tile) |
| $u$ | Selected tile index set + fallback flag | $(S_t \subseteq \{0..T-1\}, f_{\text{fallback}} \in \{0,1\})$ | tile indices, bool | Dispatched to 27L ViT encoder |
| $y$ | Episode ViT patch token cost | $\mathbb{R}_{\ge 0}$ | ViT tokens (`lower is better`) | Measured over `45..60` frame desktop sessions |
| $w$ | Desktop & agent disturbances | Static wallpaper/chrome + LSB dither noise, fovea UI edits, expected self-action ROIs (typing, cursor, scroll), unexpected external popups, high-contrast error dialogs inside self-action ROIs, full-screen transitions | Paired stochastic streams | `N = 16` paired seeds + 2 stress regimes |
| $\mathcal{C}$ | Hard invariants | `100%` (`0` missed) unexpected popup/error recall (outside & inside self-action ROIs); tile partition conservation $|S_t| + N_{\text{static}} + N_{\text{efference}} = T$; Safe Baseline Fallback on first frame / malformed dims / high global motion (`> 0.60`); finite outputs on `NaN`/`Inf` | Hard bounds | Verified by `probe_gate.py` & `check_invariants.py` |
| $J(x, u, w)$ | Primary cost functional | Total ViT merged patch tokens encoded per episode | tokens (`lower is better`) | Paired Wilcoxon signed-rank `p < 0.05` (`higher_is_better=False`) |

## 2. Fundamental Limit Gap Table (`KS-U1` Guard)

| Metric | Fair Baseline (Full-Frame 27L ViT) | Fair Comparator (Naive Global Diff) | Fundamental Limit (Oracle Active Non-Self Tiles) | Target Gap |
|---|---|---|---|---|
| ViT patch tokens / episode | `100%` (`960` tokens/frame) | Skips static only; re-encodes self-typing/scroll | Only fovea + unexpected changed tiles | `>= 70%` token reduction vs Full-Frame |
| Unexpected popup/error recall | `100%` | `100%` | `100%` (`0` missed) | `0%` recall loss (strict `100%`) |
| Safe fallback on high global motion | Always full-frame | Encodes most tiles | Full-frame fallback above motion ratio | `0` silent truncation under scene cuts |

## 3. Three Falsifiable Predictions

1. **P1 (`>= 70%` Token Reduction vs Full-Frame ViT)**: Across `N = 16` paired seeds, the Fovea + Efference-Copy + Pixel-Diff selector reduces total encoded ViT patch tokens by `>= 70%` compared to Full-Frame 27L ViT (`Wilcoxon p_one_sided < 0.05`, Student-t and Bootstrap 95% CIs strictly positive).
2. **P2 (`100%` Unexpected Popup/Error Recall)**: Across all `N = 16` seeds and both stress regimes (`high_motion_scroll_storm` and `popup_inside_self_roi_storm`), `0` unexpected popup or high-contrast error dialog tiles are missed (`recall = 1.0000`), including errors appearing inside expected self-action ROIs.
3. **P3 (Efference-Copy Advantage over Naive Global Diff + Quantization & Invariant Fidelity)**: Candidate strictly reduces ViT token cost compared to Naive Global Pixel-Diff during self-action episodes, maintains `< 5%` `u8` quantization drop vs `f64` luma (`KS-QUANT`), stays well within latency/memory budgets (`<= 2.0x`), and passes `6/6` mathematical/physical invariants (`check_invariants.py`).
