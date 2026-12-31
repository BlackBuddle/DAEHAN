// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Segment-bounded memory & state geometry planner (`X04`) operating over declarative
//! [`daehan_contract::NeuralGraphSpec`]:
//! - Only `FullGqa`, `SparseIndexedGqa`, and `MlaAbsorbedLatent` scale linearly with `context_len`.
//! - `SlidingGqa` clamps strictly to `min(context_len, window)`.
//! - `GatedDeltaNet`, `KdaLinearAttn`, `Mamba2Ssm`, and `ShortGatedConv` live strictly in `fixed_state_bytes`.
//! - `workspace_bytes` prices `min(context_len, prefill_segment_rows)` (never full `256K` scratch).
//! (`0` unsafe, `0` OS I/O, `0` external crates).

use daehan_contract::{
    ChannelMixerKind, NeuralGraphSpec, ResidualBusKind, SequenceMixerKind,
};

const F32_BYTES: u64 = 4;

/// Computed memory footprint breakdown for a [`NeuralGraphSpec`] at a target context length
/// and bounded prefill micro-segment width (`X04`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlannerGeometry {
    /// Context-dependent KV/latent cache bytes (full/sparse/MLA scale linearly; sliding clamps at window).
    pub context_state_bytes: u64,
    /// O(1)-in-context recurrent/SSM/conv state bytes (`DeltaNet`, `KDA`, `Mamba2`, `ShortConv`).
    pub fixed_state_bytes: u64,
    /// Prefill/decode scratch buffer bytes strictly bounded by `min(context_len, prefill_segment_rows)`.
    pub workspace_bytes: u64,
    /// Halved KV cache byte budget (half-width quantization or 50% compaction target).
    pub halved_kv_bytes: u64,
    /// Total routed experts summed across all layers (`0` for dense backbones).
    pub configured_experts: u32,
    /// `true` iff every layer is dense (`configured_experts == 0`).
    pub is_dense: bool,
}

impl PlannerGeometry {
    /// Compute exact checked state & segment-bounded workspace geometry for `spec`.
    pub fn compute(
        spec: &NeuralGraphSpec,
        context_len: usize,
        prefill_segment_rows: usize,
        kv_bytes_per_elem: usize,
    ) -> Result<Self, String> {
        spec.validate()?;
        if context_len == 0 {
            return Err("PlannerGeometry: context_len must be >= 1".to_owned());
        }
        if prefill_segment_rows == 0 {
            return Err("PlannerGeometry: prefill_segment_rows must be >= 1".to_owned());
        }
        if !matches!(kv_bytes_per_elem, 1 | 2 | 4) {
            return Err(format!(
                "PlannerGeometry: kv_bytes_per_elem must be 1, 2, or 4 (got {kv_bytes_per_elem})"
            ));
        }

        let ctx = context_len as u64;
        let seg_rows = context_len.min(prefill_segment_rows) as u64;
        let kv_b = kv_bytes_per_elem as u64;
        let hidden = u64::from(spec.hidden_size);

        let stream_mult: u64 = match spec.residual_bus {
            ResidualBusKind::Single | ResidualBusKind::LoopPass { .. } => 1,
            ResidualBusKind::HyperConnections { streams, .. } => u64::from(streams),
        };

        let mut context_state_bytes: u64 = 0;
        let mut fixed_state_bytes: u64 = 0;
        let mut configured_experts: u32 = 0;
        let mut has_routed_moe = false;
        let mut max_seq_proj_dim: u64 = hidden;
        let mut max_intermediate: u64 = 0;

        for layer in &spec.layers {
            match layer.sequence_mixer {
                SequenceMixerKind::FullGqa {
                    n_heads,
                    n_kv_heads,
                    head_dim,
                } => {
                    let kv_layer = checked_mul_chain(&[
                        2,
                        ctx,
                        u64::from(n_kv_heads),
                        u64::from(head_dim),
                        kv_b,
                    ])?;
                    context_state_bytes = checked_add(context_state_bytes, kv_layer)?;
                    let proj = checked_mul(
                        u64::from(n_heads)
                            .checked_add(u64::from(n_kv_heads).saturating_mul(2))
                            .ok_or_else(|| "PlannerGeometry: head count overflow".to_owned())?,
                        u64::from(head_dim),
                    )?;
                    max_seq_proj_dim = max_seq_proj_dim.max(proj);
                }
                SequenceMixerKind::SlidingGqa {
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    window,
                    ..
                } => {
                    let eff_ctx = ctx.min(u64::from(window));
                    let kv_layer = checked_mul_chain(&[
                        2,
                        eff_ctx,
                        u64::from(n_kv_heads),
                        u64::from(head_dim),
                        kv_b,
                    ])?;
                    context_state_bytes = checked_add(context_state_bytes, kv_layer)?;
                    let proj = checked_mul(
                        u64::from(n_heads)
                            .checked_add(u64::from(n_kv_heads).saturating_mul(2))
                            .ok_or_else(|| "PlannerGeometry: head count overflow".to_owned())?,
                        u64::from(head_dim),
                    )?;
                    max_seq_proj_dim = max_seq_proj_dim.max(proj);
                }
                SequenceMixerKind::SparseIndexedGqa {
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    ratio,
                    idx_heads,
                    idx_head_dim,
                    ..
                } => {
                    let main_kv = checked_mul_chain(&[
                        2,
                        ctx,
                        u64::from(n_kv_heads),
                        u64::from(head_dim),
                        kv_b,
                    ])?;
                    let idx_slots = ctx.div_ceil(u64::from(ratio));
                    let idx_kv = checked_mul_chain(&[
                        idx_slots,
                        u64::from(idx_heads),
                        u64::from(idx_head_dim),
                        kv_b,
                    ])?;
                    context_state_bytes =
                        checked_add(context_state_bytes, checked_add(main_kv, idx_kv)?)?;
                    let proj = checked_mul(
                        u64::from(n_heads)
                            .checked_add(u64::from(n_kv_heads).saturating_mul(2))
                            .ok_or_else(|| "PlannerGeometry: head count overflow".to_owned())?,
                        u64::from(head_dim),
                    )?;
                    max_seq_proj_dim = max_seq_proj_dim.max(proj);
                }
                SequenceMixerKind::MlaAbsorbedLatent {
                    n_heads,
                    kv_lora,
                    qk_nope,
                    qk_rope,
                    v_head,
                    ..
                } => {
                    let latent_width = checked_add(u64::from(kv_lora), u64::from(qk_rope))?;
                    let mla_kv = checked_mul_chain(&[ctx, latent_width, kv_b])?;
                    context_state_bytes = checked_add(context_state_bytes, mla_kv)?;
                    let q_dim = checked_mul(
                        u64::from(n_heads),
                        checked_add(u64::from(qk_nope), u64::from(qk_rope))?,
                    )?;
                    let o_dim = checked_mul(u64::from(n_heads), u64::from(v_head))?;
                    max_seq_proj_dim = max_seq_proj_dim.max(checked_add(q_dim, o_dim)?);
                }
                SequenceMixerKind::GatedDeltaNet {
                    n_k_heads,
                    n_v_heads,
                    k_dim,
                    v_dim,
                    conv_k,
                } => {
                    let state_bytes = checked_mul_chain(&[
                        u64::from(n_v_heads),
                        u64::from(k_dim),
                        u64::from(v_dim),
                        F32_BYTES,
                    ])?;
                    let qkv_dim = checked_add(
                        checked_mul_chain(&[2, u64::from(n_k_heads), u64::from(k_dim)])?,
                        checked_mul(u64::from(n_v_heads), u64::from(v_dim))?,
                    )?;
                    let conv_bytes = checked_mul_chain(&[qkv_dim, u64::from(conv_k), F32_BYTES])?;
                    fixed_state_bytes =
                        checked_add(fixed_state_bytes, checked_add(state_bytes, conv_bytes)?)?;
                    max_seq_proj_dim = max_seq_proj_dim.max(qkv_dim);
                }
                SequenceMixerKind::KdaLinearAttn {
                    n_heads,
                    head_dim,
                    conv_k,
                } => {
                    let state_bytes = checked_mul_chain(&[
                        u64::from(n_heads),
                        u64::from(head_dim),
                        u64::from(head_dim),
                        F32_BYTES,
                    ])?;
                    let qkv_dim =
                        checked_mul_chain(&[3, u64::from(n_heads), u64::from(head_dim)])?;
                    let conv_bytes = checked_mul_chain(&[qkv_dim, u64::from(conv_k), F32_BYTES])?;
                    fixed_state_bytes =
                        checked_add(fixed_state_bytes, checked_add(state_bytes, conv_bytes)?)?;
                    max_seq_proj_dim = max_seq_proj_dim.max(qkv_dim);
                }
                SequenceMixerKind::Mamba2Ssm {
                    d_inner,
                    d_state,
                    n_heads,
                    conv_k,
                } => {
                    let ssm_bytes =
                        checked_mul_chain(&[u64::from(d_inner), u64::from(d_state), F32_BYTES])?;
                    let conv_width = checked_add(
                        u64::from(d_inner),
                        checked_mul_chain(&[2, u64::from(n_heads), u64::from(d_state)])?,
                    )?;
                    let conv_bytes =
                        checked_mul_chain(&[conv_width, u64::from(conv_k), F32_BYTES])?;
                    fixed_state_bytes =
                        checked_add(fixed_state_bytes, checked_add(ssm_bytes, conv_bytes)?)?;
                    max_seq_proj_dim = max_seq_proj_dim.max(conv_width);
                }
                SequenceMixerKind::ShortGatedConv {
                    hidden: conv_h,
                    taps,
                } => {
                    let tap_bytes =
                        checked_mul_chain(&[u64::from(conv_h), u64::from(taps), F32_BYTES])?;
                    fixed_state_bytes = checked_add(fixed_state_bytes, tap_bytes)?;
                    max_seq_proj_dim = max_seq_proj_dim.max(checked_mul(2, u64::from(conv_h))?);
                }
            }

            match layer.channel_mixer {
                ChannelMixerKind::DenseAsSharedExpert { intermediate } => {
                    max_intermediate = max_intermediate.max(u64::from(intermediate));
                }
                ChannelMixerKind::RoutedMoE {
                    n_experts,
                    intermediate,
                    shared_experts,
                    shared_intermediate,
                    ..
                } => {
                    has_routed_moe = true;
                    configured_experts = configured_experts
                        .checked_add(u32::from(n_experts))
                        .ok_or_else(|| "PlannerGeometry: configured_experts overflow".to_owned())?;
                    max_intermediate = max_intermediate.max(u64::from(intermediate));
                    if shared_experts > 0 {
                        max_intermediate = max_intermediate.max(u64::from(shared_intermediate));
                    }
                }
            }
        }

        // Segment-bounded workspace: 3x residual stream buffers + max sequence proj + 2x FFN gate/up.
        let residual_scratch = checked_mul_chain(&[3, seg_rows, stream_mult, hidden, F32_BYTES])?;
        let seq_scratch = checked_mul_chain(&[seg_rows, max_seq_proj_dim, F32_BYTES])?;
        let ffn_scratch = checked_mul_chain(&[2, seg_rows, max_intermediate, F32_BYTES])?;
        let workspace_bytes = checked_add(checked_add(residual_scratch, seq_scratch)?, ffn_scratch)?;
        let halved_kv_bytes = context_state_bytes / 2;

        Ok(Self {
            context_state_bytes,
            fixed_state_bytes,
            workspace_bytes,
            halved_kv_bytes,
            configured_experts,
            is_dense: !has_routed_moe,
        })
    }

    /// Resolve a HuggingFace `config.json` via [`crate::family_registry::FamilyRegistry`] and
    /// immediately compute its bounded [`PlannerGeometry`].
    pub fn compute_from_hf_config_json(
        json_str: &str,
        context_len: usize,
        prefill_segment_rows: usize,
        kv_bytes_per_elem: usize,
    ) -> Result<(NeuralGraphSpec, Self), String> {
        let spec = crate::family_registry::FamilyRegistry::resolve_from_hf_config_json(json_str)?;
        let geom = Self::compute(&spec, context_len, prefill_segment_rows, kv_bytes_per_elem)?;
        Ok((spec, geom))
    }

    /// Checked sum of `context_state_bytes + fixed_state_bytes + workspace_bytes`.
    #[must_use]
    pub const fn total_runtime_bytes(&self) -> Option<u64> {
        match self.context_state_bytes.checked_add(self.fixed_state_bytes) {
            Some(s) => s.checked_add(self.workspace_bytes),
            None => None,
        }
    }
}

#[inline]
fn checked_add(a: u64, b: u64) -> Result<u64, String> {
    a.checked_add(b)
        .ok_or_else(|| "PlannerGeometry: u64 addition overflow".to_owned())
}

#[inline]
fn checked_mul(a: u64, b: u64) -> Result<u64, String> {
    a.checked_mul(b)
        .ok_or_else(|| "PlannerGeometry: u64 multiplication overflow".to_owned())
}

fn checked_mul_chain(factors: &[u64]) -> Result<u64, String> {
    let mut acc = 1u64;
    for &f in factors {
        acc = checked_mul(acc, f)?;
    }
    Ok(acc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use daehan_contract::{ChatDialect, LayerDescriptor, ModelArchSpec};

    fn single_layer_spec(mixer: SequenceMixerKind, dense_inter: u32) -> NeuralGraphSpec {
        NeuralGraphSpec {
            family_id: "test".to_owned(),
            model_type: "test".to_owned(),
            hidden_size: 2048,
            vocab_size: 32_000,
            max_position_embeddings: 262_144,
            residual_bus: ResidualBusKind::Single,
            layers: vec![LayerDescriptor {
                layer_idx: 0,
                sequence_mixer: mixer,
                channel_mixer: ChannelMixerKind::DenseAsSharedExpert {
                    intermediate: dense_inter,
                },
                softcap: None,
                norm_eps: 1e-6,
                has_ple_or_engram: false,
            }],
            has_mtp: false,
            has_vision: false,
            chat_dialect: ChatDialect::Raw,
        }
    }

    #[test]
    fn test_sliding_window_clamps_and_workspace_is_segment_bounded() {
        let sliding = single_layer_spec(
            SequenceMixerKind::SlidingGqa {
                n_heads: 16,
                n_kv_heads: 4,
                head_dim: 128,
                window: 4096,
                sink_tokens: 4,
            },
            8192,
        );
        let at_2k = PlannerGeometry::compute(&sliding, 2048, 128, 2).expect("2k");
        let at_4k = PlannerGeometry::compute(&sliding, 4096, 128, 2).expect("4k");
        let at_256k = PlannerGeometry::compute(&sliding, 262_144, 128, 2).expect("256k");

        assert!(at_2k.is_dense);
        assert_eq!(at_2k.configured_experts, 0);
        assert_eq!(at_2k.fixed_state_bytes, 0);
        assert_eq!(at_4k.context_state_bytes, at_2k.context_state_bytes * 2);
        // Past sliding window (4096), KV stays strictly clamped!
        assert_eq!(at_256k.context_state_bytes, at_4k.context_state_bytes);
        assert_eq!(at_256k.halved_kv_bytes, at_256k.context_state_bytes / 2);
        // Workspace MUST stay bounded to 128 rows even at 256K context!
        assert_eq!(at_256k.workspace_bytes, at_2k.workspace_bytes);
        assert!(at_256k.workspace_bytes < 32 * 1024 * 1024);
    }

    #[test]
    fn test_fixed_state_mixers_do_not_grow_with_context() {
        let mixers = [
            SequenceMixerKind::GatedDeltaNet {
                n_k_heads: 16,
                n_v_heads: 32,
                k_dim: 128,
                v_dim: 128,
                conv_k: 4,
            },
            SequenceMixerKind::KdaLinearAttn {
                n_heads: 16,
                head_dim: 128,
                conv_k: 4,
            },
            SequenceMixerKind::Mamba2Ssm {
                d_inner: 4096,
                d_state: 128,
                n_heads: 32,
                conv_k: 4,
            },
            SequenceMixerKind::ShortGatedConv {
                hidden: 2048,
                taps: 3,
            },
        ];
        for mixer in mixers {
            let spec = single_layer_spec(mixer, 4096);
            let g1 = PlannerGeometry::compute(&spec, 128, 128, 2).expect("128");
            let g2 = PlannerGeometry::compute(&spec, 262_144, 128, 2).expect("256K");
            assert_eq!(g1.context_state_bytes, 0);
            assert_eq!(g2.context_state_bytes, 0);
            assert!(g1.fixed_state_bytes > 0);
            assert_eq!(g1.fixed_state_bytes, g2.fixed_state_bytes);
            assert_eq!(g1.workspace_bytes, g2.workspace_bytes);
        }
    }

    #[test]
    fn test_qwen36_hybrid_and_mla_and_fail_closed_inputs() {
        let q36 = NeuralGraphSpec::from_model_arch_spec(&ModelArchSpec::qwen36_35b_a3b());
        let g4k = PlannerGeometry::compute(&q36, 4096, 128, 2).expect("q36 4k");
        let g8k = PlannerGeometry::compute(&q36, 8192, 128, 2).expect("q36 8k");
        assert!(!g4k.is_dense);
        assert_eq!(g4k.configured_experts, 40 * 256);
        assert_eq!(g8k.context_state_bytes, g4k.context_state_bytes * 2);
        assert_eq!(g8k.fixed_state_bytes, g4k.fixed_state_bytes);
        assert_eq!(g8k.workspace_bytes, g4k.workspace_bytes);

        let mla = single_layer_spec(
            SequenceMixerKind::MlaAbsorbedLatent {
                n_heads: 128,
                q_lora: 1536,
                kv_lora: 512,
                qk_nope: 128,
                qk_rope: 64,
                v_head: 128,
            },
            2048,
        );
        let m1 = PlannerGeometry::compute(&mla, 1024, 128, 2).expect("mla 1k");
        // Latent KV per token = (512 + 64) * 2 B = 1152 B
        assert_eq!(m1.context_state_bytes, 1024 * (512 + 64) * 2);
        assert_eq!(m1.halved_kv_bytes, m1.context_state_bytes / 2);

        // Zero context / zero segment / invalid kv_bytes fail closed
        assert!(PlannerGeometry::compute(&q36, 0, 128, 2).is_err());
        assert!(PlannerGeometry::compute(&q36, 1024, 0, 2).is_err());
        assert!(PlannerGeometry::compute(&q36, 1024, 128, 3).is_err());
    }
}
