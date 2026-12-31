<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# Wave 1B Brief — `tf-v31-pa` (Delta Prior-Art & Physical Assumption Audit for v3.1 Reinforcements)

## Scope & Strict Read-Only Rule
- **Role**: `tf-v31-pa` (`gemini-4-neon-high`, `read-only` auditor)
- **Project Dir (STRICTLY READ-ONLY)**: `D:\Project_Dir\AOS`
- **Read First (Keep `read_file` `<= 8` slices, context `< 80K`, DO NOT re-run broad 18-paper survey)**:
  1. `D:\Project_Dir\AOS\docs\BRAIN-OS-Literature-Review.md`
  2. `D:\Project_Dir\AOS\docs\BRAIN-OS-Design-Summary.md`
  3. `D:\Project_Dir\AOS\experiments\tf_20261214_brain_os_v31\locked_spec.md`
  4. `D:\Project_Dir\AOS\docs\ETHOS.md`
- **Writable File ONLY**: `D:\Project_Dir\AOS\tmp\reports\tf-v31-pa.md` (modify `0` files inside `D:\Project_Dir\AOS\docs\`, `crates\`, or `experiments\`).

## Focused Delta Audit Mission (`search_web` Grounded, Zero Redundant Survey)
Because `docs/BRAIN-OS-Literature-Review.md` already surveyed the 18 SOTA papers across 2024–2026, focus `search_web` strictly on falsifying or verifying the **4 Delta Claims & Citations** below (`KS-U5`):
1. **Citation & Metadata Integrity Audit**: Verify via `search_web` whether every `arXiv` ID and venue cited in `docs/BRAIN-OS-Literature-Review.md` (`AIOS 2403.16971`, `Fiddler 2402.07033`, `PowerInfer-2 2406.06282`, `HOBBIT 2411.01433`, `T-MAC 2407.00088`, `CacheBlend 2405.16444`, `Mooncake 2407.00079`, `ShadowKV 2410.21465`, `Sleep-time Compute 2504.13171`, `Cartridges 2506.06266`, `IsolateGPT 2403.04960`, plus the 2025–2026 entries `SchedCP`, `gpu_ext`, `KTransformers / KT-FT`, `Tutti`, `Do Language Models Need Sleep?`, `StreamingVLM`) corresponds to a real published/preprint paper with accurate authors/year/claims, flagging any mismatched `arXiv` ID or overstated claim as `Major`/`Blocker`.
2. **`CacheBlend` Selective Recomputation Assumption**: Check `CacheBlend` (EuroSys '25, `arXiv:2405.16444`) empirical recompute fraction (`~5–15%` tokens) and verify whether applying selective boundary cross-attention stitching **only to the `10` full-attention layers** of a `3:1 Gated DeltaNet` hybrid (`Qwen3.6-35B-A3B`) introduces any hidden recurrent-state (`30L DeltaNet`) phase mismatch that must be documented in Threats-to-Validity (`D-06`).
3. **Frozen `K·V` Hippocampus + Nascent Micro-Expert Sleep Distillation Novelty (`KS-U5`)**: Search specifically for `"frozen KV" "micro-expert" sleep distillation` or `"persistent KV cache" MoE adapter distillation` (including `Cartridges`, `LoRA` with frozen KV / `KV-LoRA`) to check if any paper already freezes attention `W_K, W_V` while routing sleep-distilled episodes exclusively into spare MoE routed-expert slots, and note any upper-layer `K·V` drift risk (`Layer l` micro-expert output shifting `Layer l+1..40` hidden states -> `Layer l+1` `K·V` shift!). **Crucial physics check**: In a 40-layer Transformer/DeltaNet, even if $W_K^{(l)}, W_V^{(l)}$ are frozen, changing an FFN/MoE expert at layer $l < l'$ alters residual stream $h^{(l')}$ at downstream attention layers $l' > l$! Audit how restricting nascent micro-experts to **top layers (after the final full-attention layer, or with a residual KL anchor)** prevents invalidating stored NVMe KV slabs!
4. **Linux `RTX 4070 SUPER` `P8` vs `D3cold` Runtime PM (`nvidia.ko` DynamicPowerManagement)**: Verify NVIDIA Linux driver documentation on desktop PCIe `D3cold` (`NVreg_DynamicPowerManagement=0x02`/`0x03`, active KMS display scanout blocker, VRAM self-refresh threshold) confirming our 2-Stage `P8 (15.1W) / DPMS-off DeepSleep` FSM matches real Linux `nvidia.ko` physics.

## Deliverable Format (`D:\Project_Dir\AOS\tmp\reports\tf-v31-pa.md`)
Write concise Korean audit starting with:
- Line 1: `STATUS: DONE` (or `FAILED`)
- Line 2: `EVIDENCE: E1 — <verified search_web queries & primary URLs/arXiv IDs>`
Classify every finding strictly as **`Blocker / Major / Nit`** (no generic praise). For any real mathematical/architectural subtlety (especially Check #1 citation accuracy or Check #3 downstream-layer `K·V` drift), provide the exact 1–2 line structural invariant fix.
