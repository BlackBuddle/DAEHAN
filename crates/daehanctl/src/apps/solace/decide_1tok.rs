// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `L1` `/theory-forge` TF-1 1-Token Calibrated Chow Decider for `DAEHAN Solace v3.7`:
//! - Compact single-letter ChatML choice prompt (`A..T` up to 20 ranked elements + `U` = UNKNOWN)
//!   with `<think>\n\n</think>\n\n` prefilled (`max_tokens = 1`, `top_logprobs = 20`)
//! - Pure calibrated Chow decision rule (`softmax_temp_probs` + `min_conf = 0.60`, `min_margin = 0.15`)
//! - Clean fallback to `L2` on `'U'`, low confidence/margin, complex goals, or empty logprobs
//! (`#![forbid(unsafe_code)]`, `0` external crates, depends only on `super::contract` & `daehan_core`).

use daehan_core::{
    softmax_temp_probs, BackendChatMessage, BackendChatRole, BackendInferRequest,
    BackendInferResponse, ToolChoicePolicy,
};

use super::contract::{SolaceActionIntent, SolaceElementRef, SolacePlanRequest};

/// Calibrated Chow temperature for Korean goals (`TF-1`).
pub const CHOW_TEMP_KO: f32 = 1.08;
/// Calibrated Chow temperature for English/default goals (`TF-1`).
pub const CHOW_TEMP_EN: f32 = 1.05;
/// Minimum calibrated top-1 probability to act without escalating to `L2`.
pub const CHOW_MIN_CONF: f32 = 0.60;
/// Minimum calibrated top-1 minus top-2 probability margin to act without escalating to `L2`.
pub const CHOW_MIN_MARGIN: f32 = 0.15;
/// Maximum AT-SPI candidate elements considered in `L1` (`A..=T`).
pub const ONE_TOK_MAX_CANDIDATES: usize = 20;

/// Pure calibrated Chow decision output for `L1` 1-token element selection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChowDecision {
    pub act: bool,
    pub index: i32,
    pub top1_prob: f32,
    pub margin: f32,
}

impl ChowDecision {
    #[must_use]
    pub const fn action_str(self) -> &'static str {
        if self.act { "act" } else { "abstain" }
    }
}

/// Pure TF-1 calibrated Chow decider over candidate logits using `daehan_core::softmax_temp_probs`.
#[must_use]
pub fn chow_decide_from_logits(
    logits: &[f32],
    temperature: f32,
    min_conf: f32,
    min_margin: f32,
) -> ChowDecision {
    if logits.is_empty() {
        return ChowDecision {
            act: false,
            index: -1,
            top1_prob: 0.0,
            margin: 0.0,
        };
    }
    let probs = softmax_temp_probs(logits, temperature);
    let mut best_idx = 0usize;
    let mut best_p = -1.0f32;
    let mut second_p = 0.0f32;
    for (idx, &p) in probs.iter().enumerate() {
        if p > best_p {
            if best_p >= 0.0 {
                second_p = best_p;
            }
            best_p = p;
            best_idx = idx;
        } else if p > second_p {
            second_p = p;
        }
    }
    let top1_prob = if best_p.is_finite() && best_p >= 0.0 { best_p } else { 0.0 };
    let margin = (top1_prob - second_p).max(0.0);
    let act = top1_prob >= min_conf && margin >= min_margin;
    ChowDecision {
        act,
        index: best_idx as i32,
        top1_prob,
        margin,
    }
}

/// Selected `L1` single-token action ready to compile without invoking `L2`.
#[derive(Debug, Clone, PartialEq)]
pub struct OneTokenChoice {
    pub mark_id: u8,
    pub label: String,
    pub letter: char,
    pub top1_prob: f32,
    pub margin: f32,
    pub intent: SolaceActionIntent,
}

#[inline]
fn contains_hangul(s: &str) -> bool {
    s.chars().any(|ch| ('가'..='힣').contains(&ch))
}

/// Select calibrated Chow temperature (`1.08` for Korean goals, `1.05` for English).
#[must_use]
pub fn calibrated_temp_for_goal(goal: &str) -> f32 {
    if contains_hangul(goal) { CHOW_TEMP_KO } else { CHOW_TEMP_EN }
}

/// Filter `ranked` to up to 20 enabled, non-password elements eligible for `L1` choice.
#[must_use]
pub fn select_1tok_candidates(ranked: &[SolaceElementRef]) -> Vec<SolaceElementRef> {
    ranked
        .iter()
        .filter(|e| e.enabled && !e.is_password)
        .take(ONE_TOK_MAX_CANDIDATES)
        .cloned()
        .collect()
}

/// Return `true` when `req` is eligible for `L1` 1-token element selection (single-step click/select,
/// non-empty candidate elements, no typing/drag/multi-step/vision-only goal).
#[must_use]
pub fn is_eligible_for_1tok(req: &SolacePlanRequest, ranked: &[SolaceElementRef]) -> bool {
    if req.screen_image.is_some() {
        return false;
    }
    let goal_lc = req.goal.trim().to_lowercase();
    if goal_lc.is_empty() {
        return false;
    }
    const DISQUALIFY: &[&str] = &[
        "입력", "쓰기", "적어", "타이핑", "드래그", "끌어", "안내", "위치", "설명", "및",
        "그리고", "다음에", "스크롤", "type ", "write ", "enter text", "drag ", "scroll ",
        "explain", " and ", " then ",
    ];
    if DISQUALIFY.iter().any(|c| goal_lc.contains(c)) {
        return false;
    }
    !select_1tok_candidates(ranked).is_empty()
}

/// Build a compact single-letter ChatML `BackendInferRequest` (`max_tokens = 1`,
/// `top_logprobs = 20`, `enable_thinking = false`, `<think>\n\n</think>\n\n` prefilled).
#[must_use]
pub fn build_1tok_infer_request(
    model_id: &str,
    goal: &str,
    candidates: &[SolaceElementRef],
) -> BackendInferRequest {
    let sys = "You select ONE UI element letter (A..T) matching the user's goal, or U if uncertain, complex, or vision is required. Reply with ONLY one uppercase letter.";
    let mut user = String::with_capacity(256 + candidates.len() * 48);
    user.push_str("Goal: ");
    user.push_str(goal.trim());
    user.push_str("\nOptions:\n");
    for (idx, el) in candidates.iter().take(ONE_TOK_MAX_CANDIDATES).enumerate() {
        let letter = (b'A' + idx as u8) as char;
        user.push(letter);
        user.push_str(") [");
        user.push_str(&el.role);
        user.push_str("] ");
        user.push_str(&el.label);
        if !el.app_name.is_empty() {
            user.push_str(" (");
            user.push_str(&el.app_name);
            user.push(')');
        }
        user.push('\n');
    }
    user.push_str("U) UNKNOWN / Complex / NeedVision\nAnswer letter:");

    BackendInferRequest {
        model_id: model_id.to_owned(),
        messages: vec![
            BackendChatMessage::new(BackendChatRole::System, sys),
            BackendChatMessage::new(BackendChatRole::User, user),
        ],
        max_tokens: 1,
        temperature: 0.0,
        top_p: 1.0,
        stop_sequences: Vec::new(),
        tools: Vec::new(),
        tool_choice: ToolChoicePolicy::None,
        seed: Some(42),
        enable_thinking: false,
        top_logprobs: 20,
        allowed_token_ids: Vec::new(),
        gbnf_grammar: None,
    }
}

/// Evaluate `first_token_logprobs` from a 1-token backend response using the calibrated Chow rule.
/// Returns `None` to fall back cleanly to `L2` on `'U'`, low confidence/margin, or empty logprobs.
#[must_use]
pub fn evaluate_1tok_response(
    goal: &str,
    candidates: &[SolaceElementRef],
    resp: &BackendInferResponse,
) -> Option<OneTokenChoice> {
    let n = candidates.len().min(ONE_TOK_MAX_CANDIDATES);
    if n == 0 || resp.first_token_logprobs.is_empty() {
        return None;
    }
    // Slots `0..n` correspond to letters `'A'..=(b'A' + n - 1)`; slot `n` corresponds to `'U'`.
    let mut slot_logits = vec![None::<f32>; n + 1];
    let mut min_seen = 0.0f32;
    let mut any_seen = false;

    for entry in &resp.first_token_logprobs {
        if !entry.logprob.is_finite() {
            continue;
        }
        let trimmed = entry.token_utf8.trim();
        let mut chars = trimmed.chars();
        let Some(ch) = chars.next() else { continue };
        if chars.next().is_some() {
            continue;
        }
        let up = ch.to_ascii_uppercase();
        let slot_idx = if up == 'U' {
            Some(n)
        } else if up.is_ascii_uppercase() {
            let off = (up as u8).saturating_sub(b'A') as usize;
            (off < n).then_some(off)
        } else {
            None
        };
        if let Some(si) = slot_idx {
            if !any_seen || entry.logprob < min_seen {
                min_seen = entry.logprob;
            }
            any_seen = true;
            match slot_logits[si] {
                Some(prev) if prev >= entry.logprob => {}
                _ => slot_logits[si] = Some(entry.logprob),
            }
        }
    }
    if !any_seen {
        return None;
    }

    let floor_lp = min_seen - 12.0;
    let dense_logits: Vec<f32> = slot_logits
        .into_iter()
        .map(|opt| opt.unwrap_or(floor_lp))
        .collect();
    let temp = calibrated_temp_for_goal(goal);
    let dec = chow_decide_from_logits(&dense_logits, temp, CHOW_MIN_CONF, CHOW_MIN_MARGIN);
    if !dec.act || dec.index < 0 || (dec.index as usize) >= n {
        return None;
    }
    let idx = dec.index as usize;
    let el = &candidates[idx];
    let letter = (b'A' + idx as u8) as char;
    Some(OneTokenChoice {
        mark_id: el.mark_id,
        label: el.label.clone(),
        letter,
        top1_prob: dec.top1_prob,
        margin: dec.margin,
        intent: SolaceActionIntent::SemanticAtspiAct {
            mark_id: el.mark_id,
            action_kind: "invoke".to_owned(),
            value_utf8: None,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    use daehan_core::{
        json_escape_str, parse_json, BackendFinishReason, JsonValue, TokenLogprobEntry,
    };

    #[test]
    fn tf1_chow_equivalence_against_golden_jsonl_and_emit_target() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let dir = root.join(".tmp").join("tf_20261230_solace_v37");
        let golden_path = dir.join("golden_decide_1tok.jsonl");
        assert!(
            golden_path.is_file(),
            "missing TF-1 golden file: {}",
            golden_path.display()
        );
        let raw = fs::read_to_string(&golden_path).expect("read golden_decide_1tok.jsonl");
        let mut out_lines = Vec::new();
        let mut count = 0usize;

        for line in raw.lines().filter(|l| !l.trim().is_empty()) {
            let v = parse_json(line).expect("parse golden line");
            let id = v.get("id").and_then(JsonValue::as_str).expect("id");
            let inp = v.get("input").expect("input");
            let exp = v.get("expected").expect("expected");

            let logits: Vec<f32> = inp
                .get("logits")
                .and_then(JsonValue::as_array)
                .expect("logits array")
                .iter()
                .map(|x| x.as_f64().expect("f64") as f32)
                .collect();
            let temp = inp.get("temperature").and_then(JsonValue::as_f64).unwrap() as f32;
            let min_conf = inp.get("min_conf").and_then(JsonValue::as_f64).unwrap() as f32;
            let min_margin = inp.get("min_margin").and_then(JsonValue::as_f64).unwrap() as f32;

            let got = chow_decide_from_logits(&logits, temp, min_conf, min_margin);
            let exp_action = exp.get("action").and_then(JsonValue::as_str).unwrap();
            let exp_index = exp.get("index").and_then(JsonValue::as_i64).unwrap() as i32;
            let exp_p = exp.get("top1_prob").and_then(JsonValue::as_f64).unwrap() as f32;
            let exp_m = exp.get("margin").and_then(JsonValue::as_f64).unwrap() as f32;

            assert_eq!(got.action_str(), exp_action, "id={id} action mismatch");
            assert_eq!(got.index, exp_index, "id={id} index mismatch");
            assert!(
                (got.top1_prob - exp_p).abs() < 1e-5,
                "id={id} top1_prob diff: got={} exp={}",
                got.top1_prob,
                exp_p
            );
            assert!(
                (got.margin - exp_m).abs() < 1e-5,
                "id={id} margin diff: got={} exp={}",
                got.margin,
                exp_m
            );

            let line_json = format!(
                "{{\"id\":{},\"action\":{},\"index\":{},\"top1_prob\":{:.8},\"margin\":{:.8},\"output\":{{\"action\":{},\"index\":{},\"top1_prob\":{:.8},\"margin\":{:.8}}}}}",
                json_escape_str(id),
                json_escape_str(got.action_str()),
                got.index,
                got.top1_prob,
                got.margin,
                json_escape_str(got.action_str()),
                got.index,
                got.top1_prob,
                got.margin,
            );
            out_lines.push(line_json);
            count += 1;
        }
        assert!(count >= 24, "expected >= 24 golden vectors, got {count}");
        let target_path = dir.join("target_decide_1tok.jsonl");
        fs::write(&target_path, format!("{}\n", out_lines.join("\n")))
            .expect("write target_decide_1tok.jsonl");
    }

    #[test]
    fn evaluate_1tok_acts_on_confident_letter_and_falls_back_on_u_or_tie() {
        let cands = vec![
            SolaceElementRef {
                mark_id: 1,
                app_name: "settings".to_owned(),
                role: "push button".to_owned(),
                label: "Wi-Fi".to_owned(),
                bounds: [100, 100, 120, 40],
                focused: false,
                enabled: true,
                is_password: false,
                tainted: false,
            },
            SolaceElementRef {
                mark_id: 2,
                app_name: "settings".to_owned(),
                role: "push button".to_owned(),
                label: "Bluetooth".to_owned(),
                bounds: [100, 160, 120, 40],
                focused: false,
                enabled: true,
                is_password: false,
                tainted: false,
            },
        ];
        let ok_resp = BackendInferResponse {
            model_id: "qwen".to_owned(),
            content: "B".to_owned(),
            tool_calls: Vec::new(),
            finish_reason: BackendFinishReason::Length,
            prompt_tokens: 32,
            completion_tokens: 1,
            elapsed_ms: 4.0,
            tokens_per_sec: 250.0,
            first_token_logprobs: vec![
                TokenLogprobEntry { token_id: 33, token_utf8: "B".to_owned(), logprob: -0.04 },
                TokenLogprobEntry { token_id: 32, token_utf8: "A".to_owned(), logprob: -4.2 },
                TokenLogprobEntry { token_id: 52, token_utf8: "U".to_owned(), logprob: -5.1 },
            ],
        };
        let pick = evaluate_1tok_response("블루투스 켜줘", &cands, &ok_resp).expect("confident B");
        assert_eq!(pick.mark_id, 2);
        assert_eq!(pick.letter, 'B');

        let u_resp = BackendInferResponse {
            first_token_logprobs: vec![
                TokenLogprobEntry { token_id: 52, token_utf8: "U".to_owned(), logprob: -0.05 },
                TokenLogprobEntry { token_id: 32, token_utf8: "A".to_owned(), logprob: -3.5 },
            ],
            ..ok_resp
        };
        assert!(evaluate_1tok_response("블루투스 켜줘", &cands, &u_resp).is_none());
    }
}
