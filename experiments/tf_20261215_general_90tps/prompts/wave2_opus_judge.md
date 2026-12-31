<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
<!-- Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN) -->
# Wave 2 Brief — `theory-judge` (Cross-Family `Opus 5.5 High` Read-Only Adversarial Audit)

## Launch & Wave 2 Doorbell Commands (`/dispatch` `separate-chat`)
```powershell
# Cap <=1 concurrent claude-opus-5-5-high task; launch ONLY after Wave 1 completes.
python "D:\Plugins\agy-tools\spawn_task.py" launch --summary "TF Wave2 Opus 적대적 심판 (general_90tps)" --model claude-opus-5-5-high --prompt-file "D:\Project_Dir\AOS\experiments\tf_20261215_general_90tps\prompts\wave2_opus_judge.md" --spec "D:\Project_Dir\AOS\experiments\tf_20261215_general_90tps\locked_spec.md" --report-path "D:\Project_Dir\AOS\experiments\tf_20261215_general_90tps\reports\wave2_opus_judge.md" --task-id "tf-w2-judge-general_90tps" --retryable
python "D:\Plugins\agy-tools\spawn_task.py" watch <judge_conv_id> --mode any --auto-archive --timeout 1800
```

## Scope & Strict Read-Only Cross-Family Boundary
- **Mode**: `apply` | **Goal**: Universal 0-48GB proportional-headroom 64MiB-chunked W-TinyLFU cache, Q24.40 cache-agnostic determinism, 2D fused MoE PTX, and online-Ridge adaptive M=1..4 lossless verification breaking 90+ tok/s
- **Strictly `read-only`**: NEVER modify code, tests, or probe outputs. Write ONLY the final report to `D:\Project_Dir\AOS\experiments\tf_20261215_general_90tps\reports\wave2_opus_judge.md`.
- **Target Evidence Files (bounded read scope)**:
  1. `D:\Project_Dir\AOS\experiments\tf_20261215_general_90tps\locked_spec.md`
  2. `D:\Project_Dir\AOS\experiments\tf_20261215_general_90tps\probe_template.py`
  3. `D:\Project_Dir\AOS\experiments\tf_20261215_general_90tps\results.json`
  4. `D:\Project_Dir\AOS\experiments\tf_20261215_general_90tps\golden.jsonl` (inspect header/sample lines only)
  5. `D:\Project_Dir\AOS\experiments\tf_20261215_general_90tps\reports\wave1_inventor.md` and `D:\Project_Dir\AOS\experiments\tf_20261215_general_90tps\reports\wave1_prior_art.md`
  6. Referenced gate harnesses in `<SKILL_DIR>/scripts` (only if needed)
  7. Project context in `D:\Project_Dir\AOS` (via targeted `rg` slices only)

## Audit Context & Severity Rules
- Use `rg`/`fd` first, keep `read_file` `<=15` targeted slices (never dump whole directories), finish within ~15–20 turns and `<150K` context.
- Hunt ruthlessly for:
  1. **Disguised variable substitutions ($v = f(u)$)** reducing the "novel" formulation to linear OLS/CS/classic transforms (`KS-U5`).
  2. **Strawman baselines** (crippled DOF, missing normalization, untuned baseline hyperparameters, `KS-U2`).
  3. **Hidden explosions**: dynamic-range overflow, tail `p99` spikes, hidden $O(N^2)$ loops, fixed-point saturation, or RAM growth (`KS-U3`).
  4. **Unmodeled real-world non-idealities**: noise placement before vs after nonlinear stages, sensor/transport delay, parameter drift, adversarial inputs (`KS-U4`).
  5. **Complexity-Adjusted ROI**: flag "Theory-Slop" where marginal gain does not justify maintenance debt (`KS-U1`).
- Cite exact files/line ranges/numbers (`E1`), classify strictly as **`Blocker / Major / Nit`**, omit generic praise, and if no real `Blocker`/`Major` exists exit in 3 lines with `PASS (0 Blocker)`.

## Deliverable Format (Write to `D:\Project_Dir\AOS\experiments\tf_20261215_general_90tps\reports\wave2_opus_judge.md`)
- Line 1: `STATUS: DONE` (or `FAILED`)
- Line 2: `EVIDENCE: E1 — <audited files & key numeric checks>`
- Final Verdict (`PASS (0 Blocker)` or `REJECT (<N> Blocker)`), severity ledger (`Blocker / Major / Nit`), and 2-line Korean `A/B` recommendation for Stage 4 `decision_card.md`.
