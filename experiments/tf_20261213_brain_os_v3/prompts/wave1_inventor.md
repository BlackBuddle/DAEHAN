<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# Wave 1 Brief — `tf-inventor` (Theory Formulation & Quantitative `E2` Probe)

## Launch Command (`/dispatch` `separate-chat`)
```powershell
python "D:\Plugins\agy-tools\spawn_task.py" launch --summary "TF Wave1 이론 설계·프로브 (brain_os_v3)" --model gemini-4-carbon-high --prompt-file "D:\Project_Dir\AOS\experiments\tf_20261213_brain_os_v3\prompts\wave1_inventor.md" --spec "D:\Project_Dir\AOS\experiments\tf_20261213_brain_os_v3\locked_spec.md" --report-path "D:\Project_Dir\AOS\experiments\tf_20261213_brain_os_v3\reports\wave1_inventor.md" --task-id "tf-w1-inv-brain_os_v3"
```

## Scope & Strict Ownership
- **Mode**: `invent` | **Goal**: Homeostatic Primal-Dual Endocrine Brain-OS: Asymmetric GPU-INT4/CPU-1.65b-HugePage MoE Co-Execution, Foveated DMA-BUF Retina, and Sleep-Consolidated Direct-NVMe Hippocampus on 8GB-VRAM+32GB-DDR5 Host
- **Project Dir (read-only)**: `D:\Project_Dir\AOS`
- **Locked Spec (read first)**: `D:\Project_Dir\AOS\experiments\tf_20261213_brain_os_v3\locked_spec.md`
- **Owned Writable Files ONLY**:
  - `D:\Project_Dir\AOS\experiments\tf_20261213_brain_os_v3\probe_template.py`
  - `D:\Project_Dir\AOS\experiments\tf_20261213_brain_os_v3\results.json`
  - `D:\Project_Dir\AOS\experiments\tf_20261213_brain_os_v3\golden.jsonl`
  - `D:\Project_Dir\AOS\experiments\tf_20261213_brain_os_v3\reports\wave1_inventor.md`
- **DO NOT** edit any production source files in `D:\Project_Dir\AOS` (hold production edits and hardware/Rule-2 actions under `STATUS: NEEDS_USER`).

## Context & Execution Budget
- Use `rg`/`fd` first; keep `read_file` to `<=15` targeted slices (never dump whole directories).
- Finish within ~15–20 turns and `<150K` context.
- Every candidate MUST compete against the strong equal-budget simple baseline in `D:\Project_Dir\AOS\experiments\tf_20261213_brain_os_v3\locked_spec.md`.
- If the simple baseline already meets requirements within margin, return `DROP` honestly (`KS-U1`).

## Required `E2` Verification Commands
```powershell
python "D:\Project_Dir\AOS\experiments\tf_20261213_brain_os_v3\probe_template.py"
python "$HOME\.gemini\config\plugins\migrated-settings\skills\theory-forge\scripts\probe_gate.py" --input "D:\Project_Dir\AOS\experiments\tf_20261213_brain_os_v3\results.json"
python "$HOME\.gemini\config\plugins\migrated-settings\skills\theory-forge\scripts\check_invariants.py" --module "D:\Project_Dir\AOS\experiments\tf_20261213_brain_os_v3\probe_template.py"
```

## Deliverable Format (Write to `D:\Project_Dir\AOS\experiments\tf_20261213_brain_os_v3\reports\wave1_inventor.md`)
- Line 1: `STATUS: DONE` (or `FAILED` / `NEEDS_USER`)
- Line 2: `EVIDENCE: E2 — <exact probe_gate + check_invariants verdicts>`
- Concise Korean summary: surviving candidate(s), exact `probe_gate.py` & `check_invariants.py` numbers, rejected candidates (`KS-*`), and any open risks classified as `Blocker / Major / Nit`.
