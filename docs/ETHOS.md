# DAEHAN Wave 7 Architectural Ethos Contract (Option A)

Status: LOCKED (`main` @ `a9675f5`, 2027-01-01)
Scope: Single GPU Hot Spine (`Dense = 0-Routed MoE`), Zero-Loss Virtual-MoE Slicing, Live IPC GBNF, and 5 Real `E3` Defect Fixes.

## 4-Column Contract

| Principle / Cut | Code & Structure Invariant (1 Line) | Explicit Non-Goal (What We Sacrifice) | Verification Oracle (`T0` / `E2` / `E3`) |
|---|---|---|---|
| **Cut 1: Single GPU Hot Spine (`Dense = 0-Routed MoE`)** | `HotGpuModelRuntime` natively executes both `experts_per_layer > 0` (MoE) and `experts_per_layer == 0` (`DenseSwiGlu`/`DenseGeGlu`, optional `q_gate_proj`) with `0` per-layer CPU `matvec_f32` and `0` PCIe ping-pong on GPU-fit Dense models. | Do not maintain a separate parallel Dense GPU runtime; keep `CompactComposableBackend` only as fallback/non-GPU path. | `cargo test --workspace --release` ; `w7a_dense_gpu_e2` ; live `daehan-4070s`: `SmolLM2-360M >= 120 tok/s`, `Qwen3-0.6B >= 80 tok/s`, `Qwen4-35B-A3B >= 55 tok/s`. |
| **Cut 2: Zero-Loss Virtual-MoE + Falsified Sparsity** | Dense FFN `(W_gate, W_up, W_down)` supports deterministic cosine-clustered row/col permutation `P` partitioned into `K` `DHSLAB02` virtual experts and `[K, H]` centroid `MoeRouterGate`; default `top_k == K` is lossless (`0-ULP` float identity / expected Q4 parity), while sparse `top_k < K` is opt-in and gated by `probe_gate.py` (`N >= 10` seeds, Wilcoxon `p < 0.05`, KLD `< 0.10`). | Never enable unverified lossy pruning or sparse `top_k < K` routing by default. | `w7b_virtual_moe_gguf_e2` ; `experiments/tf_w7_virtual_moe/probe_w7_virtual_moe.py` ; `check_invariants.py`. |
| **Cut 3: Fail-Closed Header, Atomic Import & Live GBNF** | `daehand` uses `engine.arch_spec()` (never panics on headerless `UniversalGraphRuntime`), `gguf_import --mode native` supports `Q5_0`/`Q5_1`/`Q4_1`/`Q5_K`/`Q4_0`/`Q6_K`/`Q8_0` via `.tmp` + atomic rename (`0` orphan partial files), `check-header` recognizes `Q8_0`, and GBNF grammars flow live over `IpcLargePromptPayload` into `daehand` with unordered JSON object key support. | No partial output files left on failed import; no post-hoc-only GBNF rejection over `--ipc-ring`. | `w7c_gbnf_ipc_e2` ; `daehanctl models check-header` ; live `C6` `response_format: json_schema` `HTTP 200`. |
| **Cut 4: Uncompromised Hardware, Safety & MoE Invariants** | `0` external Rust crates, `5/7 #![forbid(unsafe_code)]`, `daehand` `0 std::net`, new production modules `<= 750 LOC`, `0 B` PTX register spill and `<= 128` regs, `delta_majflt == 0`, Free VRAM `>= 12%`, zero regression on resident `Qwen4-35B-A3B` (`model.daehan-sleep` untouched). | Do not weaken PTX register caps, VRAM headroom, or `Qwen4` MoE hot-loop instructions for Dense compatibility. | `python scripts/check_architecture.py` ; `daehanctl self-verify` ; `review_probe.py --base a9675f5`. |

## Tie-Breakers
- If any Dense GPU optimization alters `experts_per_layer > 0` PTX register count or drops `Qwen4-35B-A3B` decode speed below `54.8 tok/s` (`> 2%`), revert the hot-loop change and isolate Dense behind a zero-cost branch.
- On `gguf_import` failure, remove `.tmp` artifacts immediately and return an explicit error before touching destination paths.
- On `IPC_MAX_GBNF_GRAMMAR_BYTES` overflow or invalid UTF-8, fail closed without decoding partial payloads.
