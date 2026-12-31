<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
<!-- Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN) -->
# Wave 1 Brief — `prior-art-killer` (Prior Art, DOI/arXiv & Patent Audit)

## Launch & Wave 1 Doorbell Commands (`/dispatch` `separate-chat`)
```powershell
python "D:\Plugins\agy-tools\spawn_task.py" launch --summary "TF Wave1 선행연구·특허 감사 (qwen4_universal_os)" --model gemini-4-neon-high --prompt-file "D:\Project_Dir\AOS\experiments\tf_20261215_qwen4_universal_os\prompts\wave1_prior_art.md" --spec "D:\Project_Dir\AOS\experiments\tf_20261215_qwen4_universal_os\locked_spec.md" --report-path "D:\Project_Dir\AOS\experiments\tf_20261215_qwen4_universal_os\reports\wave1_prior_art.md" --task-id "tf-w1-art-qwen4_universal_os" --retryable
```

## Scope & Strict Read-Only Rule
- **Mode**: `apply` | **Goal**: Universal AI-Native OS (DHPLE001 O_DIRECT + HC4/QSA + Lossless SAM+MTP 90+ tok/s)
- **Project Dir (read-only)**: `D:\Project_Dir\AOS`
- **Locked Spec**: `D:\Project_Dir\AOS\experiments\tf_20261215_qwen4_universal_os\locked_spec.md`
- **Writable File ONLY**: `D:\Project_Dir\AOS\experiments\tf_20261215_qwen4_universal_os\reports\wave1_prior_art.md`
