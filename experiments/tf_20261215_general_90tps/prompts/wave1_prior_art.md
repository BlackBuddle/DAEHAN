<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
<!-- Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN) -->
# Wave 1 Brief — `prior-art-killer` (Prior Art, DOI/arXiv & Patent Audit)

## Launch & Wave 1 Doorbell Commands (`/dispatch` `separate-chat`)
```powershell
python "D:\Plugins\agy-tools\spawn_task.py" launch --summary "TF Wave1 선행연구·특허 감사 (general_90tps)" --model gemini-4-neon-high --prompt-file "D:\Project_Dir\AOS\experiments\tf_20261215_general_90tps\prompts\wave1_prior_art.md" --spec "D:\Project_Dir\AOS\experiments\tf_20261215_general_90tps\locked_spec.md" --report-path "D:\Project_Dir\AOS\experiments\tf_20261215_general_90tps\reports\wave1_prior_art.md" --task-id "tf-w1-art-general_90tps" --retryable
# After launching both Wave 1 tasks, arm zero-token doorbell:
python "D:\Plugins\agy-tools\spawn_task.py" watch <inv_conv_id> <art_conv_id> --mode all --auto-archive --timeout 1800
```

## Scope & Strict Read-Only Rule
- **Mode**: `apply` | **Goal**: Universal 0-48GB proportional-headroom 64MiB-chunked W-TinyLFU cache, Q24.40 cache-agnostic determinism, 2D fused MoE PTX, and online-Ridge adaptive M=1..4 lossless verification breaking 90+ tok/s
- **Project Dir (read-only)**: `D:\Project_Dir\AOS`
- **Locked Spec**: `D:\Project_Dir\AOS\experiments\tf_20261215_general_90tps\locked_spec.md`
- **Writable File ONLY**: `D:\Project_Dir\AOS\experiments\tf_20261215_general_90tps\reports\wave1_prior_art.md` (no edits to code or probes).

## Audit Budget & Verification Rules
- Use `rg`/`fd` first, keep `read_file` `<=15` targeted slices (never dump whole directories), finish within ~15–20 turns and `<150K` context.
- Use live `search_web` to verify academic papers (`DOI` / `arXiv`), RFC/IEEE/ISO standards, open-source libraries, and patent claims. **Never fabricate or cite unverified DOIs/URLs.**
- Mode-specific ruling:
  - In **`invent`** mode: exact equivalence or disguised variable substitution $v = f(u)$ matching published prior art is a **`Blocker`** (`KS-U5`).
  - In **`apply`** mode: identify battle-tested textbook/paper algorithms and known pitfalls/failure modes so we reuse proven theory instead of reinventing a fragile variant.
- Cite real files/URLs (`E1`), classify findings as **`Blocker / Major / Nit`**, omit generic praise, and if no real `Blocker`/`Major` exists exit in 3 lines with `PASS (0 Blocker)`.

## Deliverable Format (Write to `D:\Project_Dir\AOS\experiments\tf_20261215_general_90tps\reports\wave1_prior_art.md`)
- Line 1: `STATUS: DONE` (or `FAILED`)
- Line 2: `EVIDENCE: E1 — <live search_web queries & verified URLs/DOIs>`
- Severity-classified (`Blocker / Major / Nit`) prior-art findings in concise Korean.
