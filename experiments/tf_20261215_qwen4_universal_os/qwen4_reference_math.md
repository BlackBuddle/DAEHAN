<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
<!-- Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN) -->
# Exact Verified Reference Equations & Tensor Layout — `Qwen/Qwen4-35B-A3B` (`Qwen4MoeForConditionalGeneration`)

- **Verification Level**: **`E3` Checkpoint Header + Buffer Byte Verification** & **`E1` Upstream Reference Code Verification** (`0` unverified assumptions)
- **Primary Upstream Sources**:
  1. Hugging Face `Qwen/Qwen4-35B-A3B` `config.json`: `https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json`
  2. Hugging Face `Qwen/Qwen4-35B-A3B` `model.safetensors.index.json` (`total_size = 113,646,523,896 B`, `33` shards `model-00001-of-00033.safetensors`..`model-00033-of-00033.safetensors`): `https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/model.safetensors.index.json`
  3. Hugging Face `transformers` `modeling_qwen4_moe.py`, `configuration_qwen4_moe.py`, and `conversion_mapping.py`:
     - `https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py`
     - `https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/qwen4_moe/configuration_qwen4_moe.py`
     - `https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/conversion_mapping.py`
  4. vLLM `Qwen4ExpMTP` & Triton pre-FC norm implementation (`mtp.*` keys are skipped by HF via `_keys_to_ignore_on_load_unexpected = [r"^mtp\."]` and executed natively by vLLM `Qwen4ExpMTP`):
     - `https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/models/qwen4_exp/nvidia/mtp.py`
     - `https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/models/qwen4_exp/nvidia/model.py`
     - `https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/models/qwen4_exp/common/hyperconnection.py`
     - `https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/models/qwen4_exp/nvidia/hyperconnection.py`
     - `https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/kernels/triton/fused_pre_fc_norms.py`

---

## 0. Global `config.json` Constants & Normalization Invariant (`Qwen4-35B-A3B`)

| Field (`text_config`) | Verified Value | Architectural Meaning |
|---|---|---|
| `architectures` / `model_type` | `["Qwen4MoeForConditionalGeneration"]` / `"qwen4_moe"` (`"qwen4_moe_text"`) | Multimodal (`27L` `1152`-dim ViT -> `2048`) + `40L` hybrid language backbone + `1L` native MTP head |
| `vocab_size` / `eos_token_id` / `bos_token_id` | `248320` / `248044` / `248044` (`tie_word_embeddings: false`) | Untied `embed_tokens [248320, 2048]` and `lm_head [248320, 2048]` |
| `hidden_size` ($H$) / `num_hidden_layers` ($L$) | `2048` / `40` | `30` `"linear_attention"` (`GatedDeltaNet`) + `10` `"full_attention"` (mapped to `"indexed_attention"` QSA at $l \in \{3,7,11,15,19,23,27,31,35,39\}$) |
| `hc_count` ($C$) / `hc_lowrank` ($R$) | `4` / `256` | Multi-stream residual width $C \cdot H = 8192$, bottleneck rank $R = 256$ |
| `ple_layer_ids` / `ple_embed_dim` / `ple_conv_kernel_size` | `[2]` (1-indexed -> `layers.1.ple`, `ple_layer_index = 0`) / `2048` / `4` | Injected at 0-indexed layer `1` (`linear_attention`) prior to `attn_hyper_connection` |
| `ngram_size` / `heads_per_ngram` / `ngram_vocab_size_base` | `3` / `8` / `10000000` (`divisible_by=512`, `split_ngram_parts=128`, `seed=1234`) | `16` hashed n-gram heads (`8` bigram + `8` trigram), `128` dims/head -> `2048`, `160,003,584` rows (`20.48B` PLE params) |
| `num_attention_heads` / `num_key_value_heads` / `head_dim` | `16` / `2` / `256` (`partial_rotary_factor=0.25`, `mrope_section=[11,11,10]`, `rope_theta=1e7`) | Primary full-attention GQA (`rotary_dim = 64`, `q_proj` outputs `2 × 4096 = 8192` with sigmoid output gate) |
| `indexer_n_heads` / `indexer_kv_heads` / `indexer_head_dim` | `4` / `1` / `128` (`indexer_compress_ratio=4`, `indexer_budget=2048`) | QSA block indexer (`512` complete `4`-token blocks + up to `3` tail tokens) |
| `linear_num_key_heads` / `linear_num_value_heads` / `linear_*_head_dim` | `16` / `32` / `128` (`linear_conv_kernel_dim=4`, `output_gate_type="sigmoid"`) | `GatedDeltaNet` (`Qwen4MoeTextRMSNormGated` uses **`sigmoid(z)`**, unlike `Qwen3.6` `silu(z)`) |
| `num_experts` / `num_experts_per_tok` / `moe_intermediate_size` | `256` / `8` / `512` (`shared_expert_intermediate_size=512`, `rms_norm_eps=1e-6`) | Identical expert dimensions to `Qwen3.6-35B-A3B` (`ColdExpertVqFfnHeader` `2,371,840 B`/expert compatible) |
| `mtp_num_hidden_layers` / `mtp.layer_types` | `1` / `["full_attention"]` (-> `"indexed_attention"`) | Native `1L` `HC4 + QSA + 256E MoE` draft head (`mtp_use_dedicated_embeddings=false`) |

### Critical Zero-Centered (`1 + weight`) `Qwen4MoeTextRMSNorm` Law
In `modeling_qwen4_moe.py#L75-L99` (and `vllm` `GroupedGemmaRMSNorm` / `_gemma_rms_norm`), **every** `Qwen4MoeTextRMSNorm` (`hc_norm`, `ple.norm_{key,query,conv}`, `indexer.{q,k}_layernorm`, `self_attn.{q,k}_norm`, `mtp.pre_fc_norm_{embedding,hidden}`) computes `fp32` RMS (grouped over `group_size` when specified) and scales by **`(1.0 + weight.float())`** before casting back to input dtype:
$$\text{GemmaRMSNorm}_{G}(\mathbf{x};\, \mathbf{w}, \epsilon) = \text{cast}_{\text{dtype}}\!\left(\frac{\mathbf{x}_{g}}{\sqrt{\frac{1}{G}\sum_{i=0}^{G-1} x_{g,i}^2 + \epsilon}} \odot \left(\mathbf{1} + \mathbf{w}_{g}\right)\right)$$
Only `Qwen4MoeTextRMSNormGated` (`modeling_qwen4_moe.py#L103-L119`, inside `GatedDeltaNet.norm`) uses unshifted `self.weight` (`1`-initialized) multiplied by `sigmoid(gate)`.

---

## 1. `HyperConnection` (`Qwen4MoeTextGatedResidual`, `hc_count = 4`, `hc_lowrank = 256`)

Grounded in `modeling_qwen4_moe.py#L1491-L1573, #L1585-L1676` and live safetensors headers (`model-00011`, `model-00031..00033`):

### 1.1 Exact Verified Checkpoint Tensors (`BF16`)
- Per decoder layer $l \in \{0..39\}$ (`model.language_model.layers.{l}.{attn_hyper_connection, mlp_hyper_connection}`) and `mtp.layers.0.{attn_hyper_connection, mlp_hyper_connection}` (`use_combine = True`):
  - `hc_norm.weight`: `BF16 [8192]` (`Qwen4MoeTextRMSNorm(8192, group_size=2048, eps=1e-6)`)
  - `input_mix_weight_down.weight`: `BF16 [256, 8192]` (`nn.Linear(8192, 256, bias=False)`)
  - `input_mix_weight_up.weight`: `BF16 [8192, 256]` (`nn.Linear(256, 8192, bias=False)`)
  - `block_inject_weight.weight`: `BF16 [4, 8192]` (`nn.Linear(8192, 4, bias=False)`)
- Final trunk mixer (`model.language_model.hyper_connection_mixer`) and MTP final mixer (`mtp.hyper_connection_mixer`) (`use_combine = False`, no `block_inject_weight`):
  - `hc_norm.weight`: `BF16 [8192]` (`group_size=2048`)
  - `input_mix_weight_down.weight`: `BF16 [256, 8192]`
  - `input_mix_weight_up.weight`: `BF16 [8192, 256]`

### 1.2 Exact Multi-Stream Forward Equations
1. **Stream Initialization (`modeling_qwen4_moe.py#L1660-L1662`)**:
   Given token embeddings $\mathbf{E} \in \mathbb{R}^{B \times S \times 2048}$, replicate $C = 4$ times along the last axis (`C` outer, `H=2048` inner):
   $$\mathbf{H}^{(0)} = \text{repeat}(\mathbf{E},\, [1, 1, 4]) \in \mathbb{R}^{B \times S \times 8192}$$
2. **Per-Branch Grouped Normalization (`hc_norm`, `group_size = 2048`)**:
   Reshape $\mathbf{H} \in \mathbb{R}^{B \times S \times 8192} \to [\dots, 4, 2048]$. Normalize each stream $c \in \{0,1,2,3\}$ independently over its `2048` features with `(1 + w_c)`, then flatten back to $\tilde{\mathbf{H}} \in \mathbb{R}^{B \times S \times 8192}$:
   $$\tilde{\mathbf{H}}_c = \frac{\mathbf{H}_c}{\sqrt{\frac{1}{2048}\|\mathbf{H}_c\|_2^2 + 10^{-6}}} \odot (\mathbf{1} + \mathbf{w}_{\text{hc\_norm}, c}), \quad c \in \{0,1,2,3\}$$
3. **Low-Rank Gated Stream Read (`mix`, `modeling_qwen4_moe.py#L1510-L1515`)**:
   Note the mandatory **`/ hc_count` (`/ 4`) scaling before `SiLU`** and the **`mean(dim=-2)` (`/ 4`)** across streams:
   $$\mathbf{u} = \text{SiLU}\!\left(\frac{\tilde{\mathbf{H}} \mathbf{W}_{\text{down}}^\top}{4}\right) \in \mathbb{R}^{B \times S \times 256}$$
   $$\mathbf{G} = \text{unflatten}\!\left(\sigma\!\left(\mathbf{u} \mathbf{W}_{\text{up}}^\top\right),\, [4, 2048]\right) \in \mathbb{R}^{B \times S \times 4 \times 2048}$$
   $$\mathbf{x}_{\text{mixed}} = \frac{1}{4}\sum_{c=0}^{3} \left(\mathbf{G}_c \odot \tilde{\mathbf{H}}_c\right) \in \mathbb{R}^{B \times S \times 2048}$$
4. **Sublayer Execution & Gated Residual Injection (`combine`, `modeling_qwen4_moe.py#L1518-L1519, #L1564-L1572`)**:
   Note BOTH the **`/ 4` scaling inside `sigmoid`** AND the **`2 *` outer multiplier**, plus addition onto the **unnormalized** `hyper_input` $\mathbf{H}$:
   $$\boldsymbol{\alpha} = 2\,\sigma\!\left(\frac{\tilde{\mathbf{H}} \mathbf{W}_{\text{inject}}^\top}{4}\right) \in \mathbb{R}^{B \times S \times 4}$$
   $$\mathbf{y}_{\text{sub}} = \text{Sublayer}(\mathbf{x}_{\text{mixed}}) \in \mathbb{R}^{B \times S \times 2048}$$
   $$\mathbf{H}^{\text{next}}_c = \mathbf{H}_c + \alpha_c \cdot \mathbf{y}_{\text{sub}}, \quad c \in \{0,1,2,3\}, \quad \mathbf{H}^{\text{next}} = \text{flatten}(\mathbf{H}^{\text{next}}) \in \mathbb{R}^{B \times S \times 8192}$$
5. **Final `hyper_connection_mixer` (`use_combine = False`, `modeling_qwen4_moe.py#L1675`)**:
   After layer `39`, retain $\mathbf{H}^{(40)} \in \mathbb{R}^{B \times S \times 8192}$ for optional `1L MTP` Scheme-A input, and collapse $\mathbf{h}_{\text{out}} = \text{hyper\_connection\_mixer}(\mathbf{H}^{(40)}) \in \mathbb{R}^{B \times S \times 2048}$ via steps 2–3 for `lm_head`.

---

## 2. `PLE` (`Per-Layer Embedding`, `model.language_model.layers.1.ple`)

Grounded in `modeling_qwen4_moe.py#L746-L989, #L1531-L1550`, `conversion_mapping.py#L2639-L2646`, and byte-exact verification against `model-00001..00011` & `model-00032..00033.safetensors`:

### 2.1 Placement & Exact Verified Checkpoint Tensors
- `ple_layer_ids = [2]` is **1-indexed** (`layer_idx + 1 in config.ple_layer_ids`), placing PLE exclusively on **0-indexed `layers.1`** (`linear_attention`, `ple_layer_index = 0`) **prior** to `attn_hyper_connection`:
  $$\mathbf{H}^{(1,\text{post-ple})} = \mathbf{H}^{(1,\text{in})} + \text{PLE}\!\left(\mathbf{H}^{(1,\text{in})},\, \text{ple\_input\_ids},\, \text{cache}\right) \in \mathbb{R}^{B \times S \times 8192}$$
- **Verified Tensors (`model.language_model.layers.1.ple.*`)**:
  - `ple_embedding.ngram_embedding.shard_{0..127}.weight`: `128` shards × `BF16 [1,250,028, 128]`. Concatenated in shard index order `0..127` along `dim=0` (`Concatenate(dim=0, num_shards_attribute="split_ngram_parts")`) into `BF16 [160,003,584, 128]` (`20,480,458,752` params = `40,960,917,504 B` = `38.148 GiB` in `BF16`; `~10.88 GB` in `DHPLE001` `Q4` with per-row `FP16`/`BF16` scales).
  - `ple_embedding.layer_multipliers`: `I64 [3]` = **`[23703573157769, 20109073645365, 8052911324071]`** (byte-verified against `model-00033-of-00033.safetensors`).
  - `ple_embedding.ngram_heads_vocab_sizes`: `I64 [16]` = **`[10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]`** (first `16` primes $\ge 10^7$).
  - `ple_embedding.ngram_heads_offsets`: `I64 [16]` = **`[0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747]`** (`total_vocab_size = 160,003,086`, padded to `512` divisor -> `160,003,584`, leaving `498` unused tail rows).
  - `key_proj.weight`: `BF16 [8192, 2048]` (`nn.Linear(2048, 8192, bias=False)`)
  - `value_proj.weight`: `BF16 [2048, 2048]` (`nn.Linear(2048, 2048, bias=False)`)
  - `norm_query.weight`: `BF16 [8192]` (`Qwen4MoeTextRMSNorm(8192, group_size=2048, eps=1e-6)`)
  - `norm_key.weight`: `BF16 [8192]` (`Qwen4MoeTextRMSNorm(8192, group_size=2048, eps=1e-6)`)
  - `norm_conv.weight`: `BF16 [8192]` (`Qwen4MoeTextRMSNorm(8192, group_size=2048, eps=1e-6)`)
  - `conv1d.weight`: `BF16 [8192, 1, 4]` (causal dilated depthwise `Conv1d`, `groups=8192`, `kernel_size=4`, `dilation=ngram_size=3`, `short_conv_state_len = (4-1)*3 = 9`, `bias=False`).

### 2.2 Deterministic SplitMix64 N-Gram Hashing & EOS Segment Reset
1. **Multiplier Generation (`_build_layer_multipliers`, `modeling_qwen4_moe.py#L746-L770`)**:
   With `max_long = 2^63 - 1`, `multiplier_max = max_long // 248320 = 37,142,976,952,540`, `half_bound = 18,571,488,476,270`, `base_seed = 1234 + 10007 * 0 = 1234`, and `_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15`:
   - **Exact `SplitMix64(state)` step (adds `_SPLITMIX_GAMMA` BEFORE bit-mixing!)**:
     ```text
     state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
     z = state
     z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
     z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
     z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
     ```
   - Calling `SplitMix64` on `seed_p = (base_seed + _SPLITMIX_GAMMA * (p + 1)) & 0xFFFFFFFFFFFFFFFF` advances `state` by one additional `_SPLITMIX_GAMMA` before mixing (equivalently applying the bare Stafford-13 finalizer to `(base_seed + _SPLITMIX_GAMMA * (p + 2)) mod 2^64`):
     $$M_p = 2 \cdot \left(\text{SplitMix64}\!\left((1234 + \gamma \cdot (p + 1)) \bmod 2^{64}\right) \bmod \text{half\_bound}\right) + 1, \quad p \in \{0, 1, 2\}$$
     producing byte-exact `[23703573157769, 20109073645365, 8052911324071]` verified against `model-00033-of-00033.safetensors`.
   - Because $0 \le w_t < 248320$ and $M_p \le \lfloor (2^{63}-1)/248320 \rfloor$, every product $w_{t-p} \cdot M_p \in [0, 2^{63}-1]$ is strictly non-negative and **never overflows signed `i64`**, so bitwise XOR stays non-negative and `torch.remainder` matches standard `i64`/`u64` `%`.
2. **EOS-Aware Context Shift (`_shift_right_ignore_eos`, `modeling_qwen4_moe.py#L826-L882`)**:
   Prepend `context_len = 2` cached previous token IDs (initialized to `eos_token_id = 248044`). For `shift` $s \in \{0, 1, 2\}$, if a prior `eos_token_id` (or packed `seq_idx` boundary) occurred fewer than $s$ tokens ago (`position_in_segment < s`), replace the shifted token $w_{t-s}^{\text{seg}}$ with `eos_token_id = 248044`.
3. **16-Head Row Lookup (`8` Bigram + `8` Trigram, `modeling_qwen4_moe.py#L883-L904`)**:
   $$m_2(t) = \left(w_t^{\text{seg}} \cdot M_0\right) \oplus \left(w_{t-1}^{\text{seg}} \cdot M_1\right), \qquad m_3(t) = m_2(t) \oplus \left(w_{t-2}^{\text{seg}} \cdot M_2\right)$$
   $$r_h(t) = \begin{cases} \text{offset}_h + \left(m_2(t) \bmod P_h\right), & h \in \{0..7\} \\ \text{offset}_h + \left(m_3(t) \bmod P_h\right), & h \in \{8..15\} \end{cases}$$
   In sharded checkpoint coordinates: `shard_id = r_h(t) // 1_250_028`, `local_row = r_h(t) % 1_250_028`. Gathering and concatenating all `16` rows (`16 × 128 = 2048`) yields $\mathbf{e}_{\text{ple}}(t) \in \mathbb{R}^{2048}$.

### 2.3 Stream-Gated Signed-Sqrt Value Injection & Dilated Depthwise SiLU Conv (`modeling_qwen4_moe.py#L974-L988`)
1. **Grouped Key/Query Normalization & Shared Value Projection**:
   $$\tilde{\mathbf{K}} = \text{unflatten}\!\left(\text{norm\_key}\!\left(\mathbf{e}_{\text{ple}} \mathbf{W}_K^\top\right),\, [4, 2048]\right), \qquad \mathbf{v} = \mathbf{e}_{\text{ple}} \mathbf{W}_V^\top \in \mathbb{R}^{B \times S \times 2048}$$
   $$\tilde{\mathbf{Q}} = \text{unflatten}\!\left(\text{norm\_query}(\mathbf{H}),\, [4, 2048]\right)$$
2. **Signed Square-Root Dot-Product Gate (`clamp_min(1e-6)` before `sqrt`)**:
   $$g_c = \frac{1}{\sqrt{2048}} \sum_{d=0}^{2047} \tilde{K}_{c,d} \tilde{Q}_{c,d}, \qquad \hat{g}_c = \text{sign}(g_c)\sqrt{\max(|g_c|,\, 10^{-6})}, \quad c \in \{0,1,2,3\}$$
   $$\mathbf{V}^{\text{gated}}_c = \sigma(\hat{g}_c) \cdot \mathbf{v} \in \mathbb{R}^{B \times S \times 2048}, \qquad \mathbf{V}^{\text{flat}} = \text{flatten}(\mathbf{V}^{\text{gated}}) \in \mathbb{R}^{B \times S \times 8192}$$
3. **Dilated Causal Depthwise Convolution (`kernel_size = 4`, `dilation = 3`, `state_len = 9`, `SiLU`)**:
   With $\tilde{\mathbf{V}}(t) = \text{norm\_conv}(\mathbf{V}^{\text{flat}}(t)) \in \mathbb{R}^{8192}$ (masked to `0` on padding positions if `conv_mask` is set):
   $$\text{ShortConv}(\tilde{\mathbf{V}})(t) = \text{SiLU}\!\left(\sum_{k=0}^{3} \mathbf{w}_{\text{conv}}[:, 0, 3 - k] \odot \tilde{\mathbf{V}}(t - 3k)\right), \qquad \mathbf{y}_{\text{ple}}(t) = \mathbf{V}^{\text{flat}}(t) + \text{ShortConv}(\tilde{\mathbf{V}})(t)$$

---

## 3. `QSA` (`Qwen Sparse Attention`, `Qwen4MoeTextQSAIndexer` + `Qwen4MoeTextAttention`)

Grounded in `modeling_qwen4_moe.py#L1102-L1489`, `configuration_qwen4_moe.py#L198-L249`, and `model-00032..00033.safetensors` headers (`10` trunk layers $l \in \{3,7,11,15,19,23,27,31,35,39\}$ + `mtp.layers.0`):

### 3.1 Exact Verified Checkpoint Tensors (`BF16`)
- **Primary Gated-GQA (`self_attn`, `16` Q heads, `2` KV heads, `head_dim = 256`, `scaling = 256^-0.5 = 1/16`)**:
  - `q_proj.weight`: `BF16 [8192, 2048]` (`16 × 256 × 2 = 8192`; reshaped to `[B, S, 16, 512]` and split via `torch.chunk(..., 2, dim=-1)` into `query_states [B, S, 16, 256]` and per-element output `gate [B, S, 4096]`)
  - `k_proj.weight`: `BF16 [512, 2048]` (`2 × 256`), `v_proj.weight`: `BF16 [512, 2048]` (`2 × 256`)
  - `q_norm.weight`: `BF16 [256]`, `k_norm.weight`: `BF16 [256]` (`Qwen4MoeTextRMSNorm(256, eps=1e-6)` `(1 + weight)`)
  - `o_proj.weight`: `BF16 [2048, 4096]` (applied to `(attn_output * sigmoid(gate))`)
- **QSA Block Indexer (`self_attn.indexer`, `4` Q heads, `1` KV head, `head_dim = 128`, `compress = 4`, `budget = 2048`)**:
  - `indexer.index_qk_proj.weight`: `BF16 [640, 2048]` (`(4 + 1) × 128 = 640`, split `[512, 128]`)
  - `indexer.q_layernorm.weight`: `BF16 [128]` (`Qwen4MoeTextRMSNorm(128, eps=1e-6)` `(1 + weight)`)
  - `indexer.k_layernorm.weight`: `BF16 [128]` (`Qwen4MoeTextRMSNorm(128, eps=1e-6)` `(1 + weight)`)

### 3.2 Exact QSA Indexer & Sparse GQA Forward Equations
1. **Partial Interleaved M-RoPE (`rotary_dim = int(256 * 0.25) = 64`, `mrope_section = [11, 11, 10]`)**:
   Only the leading `64` dimensions of each head (`256`-dim GQA Q/K AND `128`-dim Indexer Q/K) are rotated; trailing `192` (GQA) or `64` (Indexer) dimensions pass through unchanged (`q_nope`, `k_nope`).
2. **Indexer Query & Block-Compressed Key Representation (`modeling_qwen4_moe.py#L1325-L1354`)**:
   - Split $\mathbf{x}_{\text{mixed}} \mathbf{W}_{\text{idx\_qk}}^\top \to (\mathbf{Q}^{\text{raw}} \in \mathbb{R}^{B \times S_q \times 4 \times 128},\, \mathbf{k}^{\text{raw}} \in \mathbb{R}^{B \times S_q \times 128})$.
   - Query path: $\mathbf{Q}^{\text{idx}} = \text{PartialMRoPE}_{64}(\text{q\_layernorm}(\mathbf{Q}^{\text{raw}}), \cos_t, \sin_t)$.
   - Key compression path (`group_size = 4`): partition valid tokens $[0..L-1]$ into $N_{\text{blk}} = \lfloor L / 4 \rfloor$ complete 4-token blocks plus an incomplete `tail` of $L \bmod 4 \in \{0,1,2,3\}$ tokens. For complete block $b \in [0, N_{\text{blk}}-1]$ covering token positions $\{4b, 4b+1, 4b+2, 4b+3\}$:
     $$\bar{\mathbf{k}}_b = \frac{1}{4}\sum_{j=0}^{3} \text{fp32}(\mathbf{k}^{\text{raw}}_{4b+j}), \qquad \hat{\mathbf{k}}_b = \text{PartialMRoPE}_{64}\!\left(\text{k\_layernorm}(\bar{\mathbf{k}}_b),\, \cos_{4b},\, \sin_{4b}\right) \in \mathbb{R}^{128}$$
     (Note: RoPE uses the **block-start** position $4b$, `cos_groups[:, :, 0]` / `sin_groups[:, :, 0]`.)
3. **ReLU-Summed Block Scoring & Top-`512` Selection (`modeling_qwen4_moe.py#L1181-L1244, #L1356-L1359`)**:
   $$S(q, b) = \frac{1}{\sqrt{128}} \sum_{h=0}^{3} \max\!\left(0,\, \langle \text{fp32}(\mathbf{Q}^{\text{idx}}_{q,h}),\, \text{fp32}(\hat{\mathbf{k}}_b) \rangle\right)$$
   - Mask future/incomplete blocks ($b \ge \lfloor L_q / 4 \rfloor$) to $-\infty$, select Top-$K_{\text{blk}} = \min(\lfloor 2048 / 4 \rfloor, \lfloor L_q / 4 \rfloor) = \min(512, \lfloor L_q / 4 \rfloor)$ blocks, expand each selected block $b$ into its `4` physical KV indices $\{4b, 4b+1, 4b+2, 4b+3\}$ (padded to `2048` with `-1`), and append the unfinished tail $\{4\lfloor L_q/4 \rfloor \dots L_q - 1\}$ (`include_tail = True`, up to `3` extra tokens -> max `2051` active KV positions).
   - **Exactness Theorem ($L \le 2048$)**: Whenever $L_q \le 2051$, $\lfloor L_q / 4 \rfloor \le 512$, so **100% of complete blocks plus the tail** are selected; QSA reduces identically to exact dense causal GQA for $L \le 2048$ while bounding KV memory traffic to $\le 2051$ tokens up to `1,048,576` (`1M`) context.
4. **Gated-GQA Output**:
   $$\mathbf{O}_{\text{attn}} = \left(\text{Concat}_{h=0}^{15}\!\left(\text{Softmax}_{\mathcal{I}_q}\!\left(\frac{\mathbf{q}_h \mathbf{K}_{\text{kv}(h)}^\top}{16}\right)\mathbf{V}_{\text{kv}(h)}\right) \odot \sigma(\mathbf{g}_{\text{attn}})\right)\mathbf{W}_O^\top \in \mathbb{R}^{B \times S_q \times 2048}$$

---

## 4. `1L MTP` (`Multi-Token Prediction`, `mtp.*` — `Qwen4ExpMTP` Scheme-A)

Grounded in `vllm/models/qwen4_exp/nvidia/mtp.py#L184-L536`, `vllm/models/qwen4_exp/nvidia/hyperconnection.py#L297-L321`, `vllm/kernels/triton/fused_pre_fc_norms.py#L78-L163`, and all `31` verified `mtp.*` tensors in `model-00031..00033.safetensors`:

### 4.1 Exact Verified Checkpoint Tensors (`31` Tensors, `BF16`)
- **Dual Pre-FC Norms & Shared-Branch Linear Fusion (`residual_linear_shared`)**:
  - `mtp.pre_fc_norm_embedding.weight`: `BF16 [2048]` (`GemmaRMSNorm(2048, eps=1e-6)`, `(1 + weight)`, `group_size = None`)
  - `mtp.pre_fc_norm_hidden.weight`: `BF16 [8192]` (`GemmaRMSNorm(8192, eps=1e-6)`, `(1 + weight)`, **ungrouped global `8192` RMS** across all `4 × 2048` elements!)
  - `mtp.fc_embedding.weight`: `BF16 [2048, 2048]` (`nn.Linear(2048, 2048, bias=False)`)
  - `mtp.fc_hidden.weight`: `BF16 [2048, 2048]` (`nn.Linear(2048, 2048, bias=False)`, applied per `2048`-dim HC stream!)
- **Single Draft Decoder Layer (`mtp.layers.0.*`, `"indexed_attention"`, `PLE = None`)**:
  - `mtp.layers.0.{attn,mlp}_hyper_connection.{hc_norm [8192], input_mix_weight_down [256, 8192], input_mix_weight_up [8192, 256], block_inject_weight [4, 8192]}`
  - `mtp.layers.0.self_attn.{q_proj [8192, 2048], k_proj [512, 2048], v_proj [512, 2048], o_proj [2048, 4096], q_norm [256], k_norm [256]}` + `indexer.{index_qk_proj [640, 2048], q_layernorm [128], k_layernorm [128]}`
  - `mtp.layers.0.mlp.{gate.weight [256, 2048], experts.gate_up_proj [256, 1024, 2048], experts.down_proj [256, 2048, 512], shared_expert.{gate,up}_proj.weight [512, 2048], shared_expert.down_proj.weight [2048, 512], shared_expert_gate.weight [1, 2048]}`
- **MTP Final Mixer (`mtp.hyper_connection_mixer.*`, `use_combine = False`)**:
  - `hc_norm.weight [8192]`, `input_mix_weight_down.weight [256, 8192]`, `input_mix_weight_up.weight [8192, 256]`
- **Shared Target Weights (`mtp_use_dedicated_embeddings = false`) & `daehan-4070s` Physical Roofline**:
  - Reuses trunk `model.language_model.embed_tokens.weight [248320, 2048]` and `lm_head.weight [248320, 2048]`.
  - **Full `mtp.layers.0` Physical Weight Footprint (`256E` `VQFF`)**: `256` experts × `2,371,840 B` (`ColdExpertVqFfnHeader`) = **`607,191,040 B` (`579.06 MiB` exact `VQFF`; `~504 MiB` at `19.68 GiB / 40L` `DHSLAB02` average layer density)** — placed as `240` cold RAM experts (`542.87 MiB` in `DHSLAB02` host RAM) + `16` static GPU hot experts (`36.19 MiB`) + `1` elastic GPU chunk, alongside `~92 MiB` MTP dense spine (`fc_emb`/`fc_hid`/`3×HC4`/`QSA`/KV) and `63 MiB` Dual-Slot `DeltaNet` staging (`192 MiB` VRAM + `542.87 MiB` host RAM = `734.87 MiB` total).
  - **`I8RowScale lm_head` GDDR6X Bottleneck & Lossless Top-`16,384` Shortlist Drafting**:
    - Full `248,320`-vocab `I8RowScale lm_head` (`248,320 × (2048 + 4) B = 509.55 MB`) alone requires **`1.243 ms`** at `410 GB/s` effective GDDR6X bandwidth (**`1.81 ms`** measured `dp4a` + argmax on `daehan-4070s`), placing naive full-vocab `1L MTP` drafting (`C1_full_lmhead_mtp`) at **`~2.55 ms/draft`** (`0.74 ms` `mtp.layers.0` body + `1.81 ms` full `lm_head`).
    - **`C2_shortlist_16k_draft_mtp` (Lossless Hot-Vocab Shortlist Drafting)**: Permute rows `0..16,384` of the already-resident `I8RowScale lm_head` to hold the top-`16,384` corpus/session-hot tokens (`0` duplicated weight matrices; `993 KiB` `u32` ID map). Draft logits evaluate ONLY the leading `16,384` rows (**`33.62 MB`** -> `0.082 ms` GDDR6X min / **`0.12 ms`** measured -> total `1L MTP` draft **`0.86 ms/draft`**), while **target verification ALWAYS evaluates the FULL `248,320`-vocab `lm_head`**, guaranteeing **`100%` lossless greedy token parity** even for rare tokens outside the `16K` shortlist!

### 4.2 Exact Forward Equations (`residual_linear_shared` + Scheme-A Dual-Stream Output)
Let $x_{t+1}$ be the newly committed/drafted token at position $t+1$ with embedding $\mathbf{e}_{t+1} = \text{Embed}(x_{t+1}) \in \mathbb{R}^{2048}$, and let $\mathbf{H}_t^{\text{multi}} \in \mathbb{R}^{8192}$ be the **pre-final-mixer** 4-stream hidden state from position $t$ (emitted by trunk `layers[39]` on draft step $k=0$, or by the prior MTP step on $k > 0$):
1. **Split-Width Pre-FC GemmaRMSNorms (`fused_pre_fc_norms.py#L110-L111`)**:
   $$\tilde{\mathbf{e}} = \frac{\mathbf{e}_{t+1}}{\sqrt{\frac{1}{2048}\|\mathbf{e}_{t+1}\|_2^2 + 10^{-6}}} \odot (\mathbf{1} + \mathbf{w}_{\text{pre\_emb}}) \in \mathbb{R}^{2048}$$
   $$\tilde{\mathbf{H}} = \frac{\mathbf{H}_t^{\text{multi}}}{\sqrt{\frac{1}{8192}\|\mathbf{H}_t^{\text{multi}}\|_2^2 + 10^{-6}}} \odot (\mathbf{1} + \mathbf{w}_{\text{pre\_hid}}) \in \mathbb{R}^{8192}$$
2. **Shared-Branch `fc_hidden` + Unit-Weight `fc_embedding` Residual Broadcast (`mtp.py#L367-L402`, `nvidia/hyperconnection.py#L307-L309`)**:
   Project $\mathbf{z}_{\text{emb}} = \tilde{\mathbf{e}} \mathbf{W}_{\text{fc\_emb}}^\top \in \mathbb{R}^{2048}$, view $\tilde{\mathbf{H}}$ as $[\tilde{\mathbf{H}}_0, \dots, \tilde{\mathbf{H}}_3] \in \mathbb{R}^{4 \times 2048}$, project each branch through shared $\mathbf{W}_{\text{fc\_hid}}$, and add $\mathbf{z}_{\text{emb}}$ to every branch with unit weight (`prev_injection = None`):
   $$\mathbf{H}^{\text{mtp,in}}_c = \tilde{\mathbf{H}}_c \mathbf{W}_{\text{fc\_hid}}^\top + \mathbf{z}_{\text{emb}}, \quad c \in \{0,1,2,3\}, \qquad \mathbf{H}^{\text{mtp,in}} = \text{flatten}(\mathbf{H}^{\text{mtp,in}}) \in \mathbb{R}^{8192}$$
3. **`mtp.layers.0` Execution & Dual-Stream Output (`mtp.py#L394-L424`)**:
   - Pass $\mathbf{H}^{\text{mtp,in}}$ through `mtp.layers.0` (`attn_hyper_connection` -> `QSA self_attn` -> `mlp_hyper_connection` -> `SparseMoeBlock`), yielding **pre-mixer multi-stream** $\mathbf{H}_{t+1}^{\text{mtp,multi}} \in \mathbb{R}^{8192}$ (passed forward if chaining a second MTP step).
   - Collapse via `mtp.hyper_connection_mixer` (`use_combine = False`) to single-stream $\mathbf{h}_{t+1}^{\text{mtp}} \in \mathbb{R}^{2048}$ and project draft logits $\boldsymbol{\ell}_{t+2}^{\text{draft}} = \mathbf{h}_{t+1}^{\text{mtp}} \mathbf{W}_{\text{lm\_head}}^\top \in \mathbb{R}^{248320}$ (zero recurrent `DeltaNet` state in `mtp.layers.0`, making rejected MTP drafts `O(1)` KV-cursor rollback!).
