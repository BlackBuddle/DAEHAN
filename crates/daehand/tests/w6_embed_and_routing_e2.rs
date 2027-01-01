#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! W6 Batched `embed_hidden_state` Parity, Prefix Reset, & `M16`/`M17` Routing Verification.

use std::fs;
use std::path::{Path, PathBuf};

use daehan_slab::{convert_safetensors_to_daehan, emit_deterministic_4l_fixture};
use daehand::HeterogeneousInferenceEngine;

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .join("target")
            .join("test_tmp")
            .join(format!("w6_embed_routing_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn w6_batched_embed_hidden_state_matches_sequential_m1_and_persists_dh_usage() {
    let tmp = TempDirGuard::new("parity");
    let fix_dir = tmp.path().join("fix_4l");
    let model_dir = tmp.path().join("model_4l");
    fs::create_dir_all(&model_dir).expect("mkdir model_dir");
    let _ = emit_deterministic_4l_fixture(&fix_dir).expect("emit 4L fixture");
    let _ = convert_safetensors_to_daehan(&fix_dir, &model_dir, 0.5).expect("convert 4L");

    let mut engine = HeterogeneousInferenceEngine::load(&model_dir, true, 256)
        .expect("load synthetic 4L engine");

    // Multi-token text exercising batched M <= MAX_BATCH_M (and > 1 batch for longer text)
    let short_text = "pick red cube";
    let long_text = "pick up the blue mug from the wooden table carefully and place it on the shelf near the window";

    for text in [short_text, long_text] {
        // 1. Batched embed_hidden_state (first call) + consecutive call (clean state -> skips leading reset!)
        let batched_1 = engine
            .embed_hidden_state(text)
            .expect("batched embed_hidden_state #1");
        assert_eq!(engine.seq_pos(), 0, "embed_hidden_state must reset seq_pos to 0");
        assert!(!batched_1.is_empty(), "hidden state must be non-empty");

        let batched_2 = engine
            .embed_hidden_state(text)
            .expect("batched embed_hidden_state #2");
        assert_eq!(engine.seq_pos(), 0);

        // 2. Exact sequential M=1 reference via forward_token_logits + download_last_hidden
        engine.reset_turn_state().expect("reset before seq ref");
        let tokens = engine.tokenizer().encode(text.trim());
        assert!(!tokens.is_empty(), "encoded tokens must be non-empty");
        for &tok in &tokens {
            let _ = engine.forward_token_logits(tok).expect("seq forward token");
        }
        let mut seq_hidden = vec![0.0f32; batched_1.len()];
        engine
            .download_last_hidden(&mut seq_hidden)
            .expect("download seq last hidden");

        // 3. Call embed_hidden_state again directly after dirty seq state (prefix reset path)
        let batched_3 = engine
            .embed_hidden_state(text)
            .expect("batched embed_hidden_state #3 after dirty state");
        assert_eq!(engine.seq_pos(), 0);

        assert_eq!(batched_1.len(), seq_hidden.len());
        let max_diff_seq = batched_1
            .iter()
            .zip(seq_hidden.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_seq < 1e-4,
            "batched embed_hidden_state drift vs M=1 sequential ({} tokens): max_diff={max_diff_seq}",
            tokens.len()
        );
        let max_diff_repeat = batched_1
            .iter()
            .zip(batched_2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_repeat == 0.0,
            "consecutive embed_hidden_state calls must be bit-identical, got max_diff={max_diff_repeat}"
        );
        let max_diff_dirty = batched_1
            .iter()
            .zip(batched_3.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_dirty == 0.0,
            "embed_hidden_state after dirty state must be bit-identical, got max_diff={max_diff_dirty}"
        );
    }

    // 4. Multi-turn decode exercises M16 RoutePredictor + M17 UsageStats persistence (.dh_usage)
    let rep = engine
        .run_prompt_turn(None, "hello robot", 8, 0.0, false)
        .expect("run_prompt_turn");
    assert!(rep.generated_tokens > 0);
    assert!(
        engine.save_usage_stats().expect("save_usage_stats"),
        "UsageStats should persist for MoE model"
    );
    let usage_path = model_dir.join(".dh_usage");
    assert!(
        usage_path.is_file(),
        "UsageStats .dh_usage must exist after save_usage_stats()"
    );

    // Reload engine from same model_dir to confirm persisted .dh_usage loads cleanly
    let mut reloaded = HeterogeneousInferenceEngine::load(&model_dir, true, 256)
        .expect("reload engine with persisted .dh_usage");
    let h_after = reloaded
        .embed_hidden_state(short_text)
        .expect("embed after reload");
    assert!(!h_after.is_empty());
}
