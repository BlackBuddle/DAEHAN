<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# OpenSpec: `checkpoint-and-inference`

- **Version**: `2.1.0` (2026-12-14, `HPE-BrainOS v3.1` Phase 3B Companion Vision `DHVIS001` `27L ViT` + `2x2` `PatchMerger`, Interleaved `M-RoPE [11, 11, 10]`, `DHHOT002` + `DHSLAB02` 100% Backward Compatibility)
- **Source Files**: `crates/daehan-contract/**`, `crates/daehan-core/**`, `crates/daehan-slab/**`, `crates/daehan-cortex-gpu/**`, `crates/daehand/**`, `crates/daehanctl/**`

## 1. `.daehan-hot` (`DHHOT002`) GPU-Resident Schema, Host-Tail `BF16` Embedding & Cold `VQFF` Layout (`daehan-contract`)
- **Single-Path Binary Hot Weight Image (`DHHOT002`, `abi_version = 2`)**:
  - **`64 B` `HotWeightsHeader` (LE, `#[repr(C)]`, `0` implicit padding, `header_crc32c` over bytes `0..60`)**:
    - Carries `magic = b"DHHOT002"`, `abi_version = 2`, `vocab_size`, `num_layers`, `deltanet_stride` (`>= 1`; layer `l` is `GatedDeltaNet` iff `l % stride != stride - 1`, else `Gqa`), `hidden_dim` (`>= 4`, `% 4 == 0`), `intermediate_dim` (`>= 4`, `% 4 == 0`), `num_heads` (GQA query heads), `num_kv_heads` (`num_heads % num_kv_heads == 0`), `head_dim` (GQA head dim, `% 4 == 0`, decoupled from `hidden_dim / num_heads`), `rotary_dim` (`2..=head_dim`, even, partial RoPE width), `delta_num_k_heads`, `delta_num_v_heads` (`% delta_num_k_heads == 0`), `delta_head_dim` (`% 4 == 0`), `conv_kernel_dim` (`1..=16`), `experts_per_layer`, `active_top_k` (`1..=experts_per_layer`), `rope_theta_bits` (finite positive IEEE-754 `f32` bits), `rms_eps_micro` (`> 0`), and `tensor_count`.
  - **`64 B` `HotTensorDescriptor` (LE)**:
    - Identifies `layer_idx` (`0xFFFF` for global tensors), `HotTensorRole` (`TokenEmbed`, `FinalNorm`, `LmHead`, `LayerAttnNorm`, `LayerPostAttnNorm`, `GqaQProj`, `GqaQGateProj`, `GqaKProj`, `GqaVProj`, `GqaOProj`, `GqaQNorm`, `GqaKNorm`, `DeltaInProjQkv`, `DeltaConv1d`, `DeltaInProjZ`, `DeltaInProjB`, `DeltaInProjA`, `DeltaALog`, `DeltaDtBias`, `DeltaGatedNorm`, `DeltaOutProj`, `MoeRouterGate`, `SharedExpertGate`, `SharedExpertUp`, `SharedExpertDown`, `SharedExpertScalarGate`, `HotExpertGate`, `HotExpertUp`, `HotExpertDown`), `HotTensorDtype` (`F32 = 1`, `I8RowScale = 2`, `BF16 = 3`), `expert_id`, `rows`, `cols`, `64 B`-aligned `data_offset`/`scale_offset`, exact byte lengths (`rows * cols * 4` for `F32`; `rows * cols` + `rows * 4` for `I8RowScale`; `rows * cols * 2` for `BF16`), and `payload_crc32c`.
  - **Host-Tail `TokenEmbed` VRAM Isolation**:
    - `TokenEmbed` (`BF16`, `F32`, or `I8RowScale`) is looked up on the host CPU and placed after all GPU-resident descriptors (`gpu_upload_end_offset = max_end(role != TokenEmbed)`). `HotGpuModelRuntime` uploads only `[0..gpu_upload_end_offset)` to GPU VRAM `weights_buf` and streams from disk in bounded `<= 16 MiB` chunks without loading multi-GB `.daehan-hot` files into temporary `Vec<u8>` buffers.
  - **Fail-Closed Validation**: `validate_hot_weights_metadata` and `validate_hot_weights_image` verify header magic, ABI `2`, CRC32C, decoupled GQA/DeltaNet/Partial-RoPE/Conv1D topology invariants, checked bounds, `64 B` alignment, pairwise non-overlap, exact dtype byte lengths, and payload `CRC32C` before GPU execution.
- **Cold Expert `VQFF` Payload inside `DHSLAB02` `ExpertSubSlice`**:
  - **`64 B` `ColdExpertVqFfnHeader` (LE, `magic = b"VQFF"`, `header_crc32c` over bytes `0..52`)**: Unchanged `64 B`-aligned `256`-weight block layout directly matching `Qwen/Qwen3.6-35B-A3B` (`H = 2048 = 8 * 256`, `I = 512 = 2 * 256`).
- **Companion Vision Weight Image `model.daehan-vis` (`DHVIS001`, `abi_version = 1`)**:
  - **100% Phase 3A Checkpoint Backward Compatibility**: Preserves `DHHOT002` (`model.daehan-hot`) and `DHSLAB02` (`model.daehan-slab`) verbatim without reconverting text/MoE weights; stores native `Qwen/Qwen3.6-35B-A3B` `Qwen3_5MoeVisionModel` (`model.visual.*`, `depth = 27`, `hidden_size = 1152`, `num_heads = 16`, `head_dim = 72`, `intermediate_size = 4304`, `out_hidden_size = 2048`, `num_position_embeddings = 2304` `48x48`, `patch_size = 16`, `temporal_patch_size = 2`, `spatial_merge_size = 2`, `vision_start_token_id = 248053`, `vision_end_token_id = 248054`, `image_token_id = 248056`) in a clean single-path companion file `model.daehan-vis`.
  - **`64 B` `VisionWeightsHeader` (`magic = b"DHVIS001"`, `header_crc32c` over `0..60`) & `64 B` `VisionTensorDescriptor`**: Quantizes linear projection matrices (`patch_embed.proj`, `27 x (qkv, proj, mlp.linear_fc1/fc2)`, `merger.linear_fc1/fc2`) to `I8RowScale` (`~430 MiB` VRAM, fitting comfortably inside free VRAM headroom on `daehan-4070s`) while storing norms, biases, and `pos_embed` as `F32` (`~11 MiB`), with `64 B`-aligned non-overlapping offsets and per-tensor `CRC32C` fail-closed validation (`validate_vision_weights_metadata`, `validate_vision_weights_image`).

## 2. Pure-Rust `TokenizerCodec` & ChatML Wire Contract (`daehan-core`, `daehan-contract`)
- **Zero-Dependency `O(N)` JSON & Byte-Level BPE (`daehan-core::json_mini`, `daehan-core::tokenizer`)**:
  - Parses multi-megabyte HuggingFace `tokenizer.json` (`248,000+` vocab and merges) in `O(N)` linear time (`0` quadratic UTF-8 re-scanning).
  - Implements Qwen3.6 pre-tokenization (ASCII contractions `'s|'t|'re|'ve|'m|'ll|'d`, optional non-letter/non-digit prefix + letter/mark runs, single-digit `\p{N}` splitting, optional-space punctuation runs, and `\s*[\r\n]+` / `\s+(?!\S)` whitespace splitting), longest-first `added_tokens` matching, iterative lowest-rank BPE merging with byte-level fallback, and `decode` / `decode_with_specials`.
  - **ChatML, Thinking & Tool-Call Formatting**: `format_chatml_prompt` and `format_chatml_prompt_with_thinking` support `<|im_start|>...<|im_end|>` and Qwen3.6 `<think>\n\n</think>\n\n` (fast non-thinking default) or `<think>\n` (opt-in reasoning); `extract_tool_calls` and `validate_tool_calls_in_text` enforce fail-closed `SafeExecSpec` + `TaintTag` validation on both `<tool_call>...</tool_call>` and `<|tool_call|>...</tool_call>`.

## 3. Streaming `.safetensors` Audit & 3D Expert Subslice Converter (`daehan-core`, `daehan-slab`)
- **Streaming Conversion Memory Ceiling (`<= 2 GiB` Peak Host RAM)**:
  - Parses both flat and nested `text_config` HuggingFace `config.json` files (`Qwen3_5MoeForConditionalGeneration` / `qwen3_5_moe_text`), resolves `model.language_model.*` or `model.*` tensor prefixes while ignoring `model.visual.*` and `mtp.*` tensors during Phase 3A text backbone conversion.
  - Streams 3D fused expert tensors (`mlp.experts.gate_up_proj [E, 2*I, H]` and `mlp.experts.down_proj [E, H, I]`) per-expert via checked byte-offset seeks and streams global `embed_tokens` / `lm_head` row chunks so peak conversion RAM stays `< 512 MiB` (`<= 2 GiB`).
  - Folds zero-centered `Qwen3_5MoeRMSNorm` weights (`w_eff = 1.0 + w`) at conversion time into `F32` norm descriptors while preserving raw `linear_attn.norm.weight` for `RMSNormGated`.

## 4. Exact `Qwen/Qwen3.6-35B-A3B` Heterogeneous `3:1 Gated DeltaNet + 1:3 GQA + SwiGLU MoE`, `27L ViT` & Interleaved `M-RoPE [11, 11, 10]`
- **Native `Qwen3_5MoeVisionModel` (`27L ViT` + `2x2` `PatchMerger`)**:
  - Pure-Rust Netpbm PPM (`P6`/`P3`) and raw RGB24 preprocessing (`(pixel_u8 / 127.5) - 1.0`, still-frame temporal duplication across `temporal_patch_size = 2`, `2x2` spatial-merge patch ordering), `patch_embed.proj` + bilinear `pos_embed` (`align_corners = true`, `48x48` grid), axial 2D Vision RoPE (`head_dim = 72`, `spatial_dim = 36`, `rope_theta = 10000.0`, NeoX `rotate_half`), `27` bidirectional ViT blocks (`LayerNorm(1e-6)` + `daehan_vit_mha_step_f32` + `gelu_pytorch_tanh`), and `PatchMerger` (`use_postshuffle_norm = false`, exact `GELU`, `4608 -> 2048`).
  - GPU `VisionGpuModelRuntime` (`daehan_layernorm_f32` + `daehan_dp4a_gemv_f32` + `daehan_rope_inplace_f32` + `daehan_vit_mha_step_f32`) achieves `cosine_sim >= 0.995` against pure `FP32` `forward_vision_oracle_f32` and `max_abs_err <= 1e-4` between `CudaDriver` and `SimHotCortex`.
- **Full-Attention (`GQA`) Block with Interleaved `M-RoPE [11, 11, 10]`**:
  - Projects `Q` and `QGate` (`[num_heads * head_dim, H]`), `K`, `V` (`[num_kv_heads * head_dim, H]`), applies per-head `q_norm` and `k_norm` (`dim = head_dim`), applies partial interleaved `M-RoPE [11, 11, 10]` over `0..rotary_dim` (`32` pairs: `11 T + 11 H + 10 W`, bit-identical to 1D RoPE when `pos_thw = [pos, pos, pos]`; visual tokens receive `[start_pos, start_pos + mh, start_pos + mw]` between `<|vision_start|>` and `<|vision_end|>` and text resumes at `start_pos + max(1, H_m, W_m)`), executes causal GQA (`scale = head_dim^-0.5`), gates via `attn_out * sigmoid(QGate)`, and projects `o_proj` (`[H, num_heads * head_dim]`).
- **Linear-Attention (`Qwen3_5MoeGatedDeltaNet`) Block**:
  - Projects `in_proj_qkv` (`[2 * K_dim + V_dim, H]`), executes stateful depthwise causal `conv1d` (`kernel = conv_kernel_dim`) + `SiLU`, splits `(Q, K, V)`, computes `beta = sigmoid(in_proj_b(x))` and `g = -exp(A_log) * softplus(in_proj_a(x) + dt_bias)`, executes `2:1` Grouped-Value recurrent Gated Delta Rule (`q` L2-normalized then scaled by `delta_head_dim^-0.5`, `k` L2-normalized, `decay = exp(g)`), applies per-V-head `RMSNormGated` with `in_proj_z(x)`, and projects `out_proj` (`[H, V_dim]`).
- **Sparse MoE + Sigmoid-Gated Shared Expert Block**:
  - Full-expert softmax -> `top_k` selection (smaller-`expert_id` tie-break) -> renormalization, plus `sigmoid(dot(shared_expert_gate, post_norm)) * shared_expert(post_norm)`.
- **Numerical Parity Guarantees**:
  - Quantized heterogeneous execution (`I8RowScale` hot weights + `1.65-bit` `VQFF` cold experts) MUST achieve `cosine_sim >= 0.990` against pure `FP32` `forward_reference_token_f32`.
  - `CudaDriver` PTX 7.0 execution and `SimHotCortex` MUST match within `max_abs_err <= 1e-4` and `cosine_sim >= 0.999` across multi-step recurrence.

## 5. `E2` & `E3` Verification Commands
- `python scripts/t0_boundary_check.py`
- `cargo test --workspace --release`
- `daehanctl convert-checkpoint --safetensors-dir <HF_DIR> --out-dir <OUT_DIR> --hot-ratio 0.1875`
- `daehanctl convert-vision --safetensors-dir <HF_DIR> --out-dir <OUT_DIR>`
- `daehanctl infer --model-dir <OUT_DIR> --prompt "<PROMPT>" [--image <PPM_PATH>] --max-tokens <N>`
- `daehanctl chat --model-dir <OUT_DIR> --prompt "<PROMPT>" [--image <PPM_PATH>] --max-tokens <N>`
