<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
<!-- Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN) -->
# Wave 1 Brief — `tf-inventor` (Theory Formulation & Quantitative `E2` Probe)

## Launch Command (`/dispatch` `separate-chat`)
```powershell
python "D:\Plugins\agy-tools\spawn_task.py" launch --summary "TF Wave1 이론 설계·프로브 (qwen4_universal_os)" --model gemini-4-neon-high --prompt-file "D:\Project_Dir\AOS\experiments\tf_20261215_qwen4_universal_os\prompts\wave1_inventor.md" --spec "D:\Project_Dir\AOS\experiments\tf_20261215_qwen4_universal_os\locked_spec.md" --report-path "D:\Project_Dir\AOS\experiments\tf_20261215_qwen4_universal_os\reports\wave1_inventor.md" --task-id "tf-w1-inv-qwen4_universal_os"
```

## Scope & Strict Ownership
- **Mode**: `apply` | **Goal**: Universal AI-Native OS (DHPLE001 O_DIRECT + HC4/QSA + Lossless SAM+MTP 90+ tok/s)
- **Project Dir (read-only)**: `D:\Project_Dir\AOS`
- **Locked Spec (read first)**: `D:\Project_Dir\AOS\experiments\tf_20261215_qwen4_universal_os\locked_spec.md`
- **Owned Writable Files ONLY**:
  - `D:\Project_Dir\AOS\experiments\tf_20261215_qwen4_universal_os\probe_template.py`
  - `D:\Project_Dir\AOS\experiments\tf_20261215_qwen4_universal_os\results.json`
  - `D:\Project_Dir\AOS\experiments\tf_20261215_qwen4_universal_os\golden.jsonl`
  - `D:\Project_Dir\AOS\experiments\tf_20261215_qwen4_universal_os\golden_vectors_numeric.jsonl`
  - `D:\Project_Dir\AOS\experiments\tf_20261215_qwen4_universal_os\reports\wave1_inventor.md`
- **DO NOT** edit any production source files in `D:\Project_Dir\AOS` (hold production edits and hardware/Rule-2 actions under `STATUS: NEEDS_USER`).

## Required `E2` Verification Commands
```powershell
python "D:\Project_Dir\AOS\experiments\tf_20261215_qwen4_universal_os\probe_template.py"
python "<SKILL_DIR>/scripts/probe_gate.py" --input "D:\Project_Dir\AOS\experiments\tf_20261215_qwen4_universal_os\results.json" --min-seeds 16
python "<SKILL_DIR>/scripts/check_invariants.py" --module "D:\Project_Dir\AOS\experiments\tf_20261215_qwen4_universal_os\probe_template.py"
```
