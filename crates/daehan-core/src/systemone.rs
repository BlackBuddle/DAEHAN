// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `X08` — Jev-compatible `POST /v1/systemone` pure decision engine (`noul`, `choice`, `score`),
//! normalized Shannon entropy `[0.0, 1.0]` with `needs_human_escalation = entropy > 0.8`,
//! `"sum"` (default) vs `"mean"` logprob normalization, single-option `0`-call fast-path, and
//! strict `422` validation diagnostics (`#![forbid(unsafe_code)]`, `0` OS I/O, `0` external crates).

use core::fmt;

use crate::json_mini::{json_escape_str, parse_json_strict_unique, JsonValue};

/// Maximum discrete choices or score levels accepted per SystemOne question (`1..=255`).
pub const SYSTEMONE_MAX_OPTIONS: usize = 255;

/// Default normalized Shannon entropy threshold triggering `needs_human_escalation`.
pub const SYSTEMONE_ESCALATION_ENTROPY_THRESHOLD: f64 = 0.8;

/// Logprob aggregation mode across multi-token option labels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum LogprobNormalization {
    /// Sum of token log-probabilities (default: avoids multi-token length bias).
    #[default]
    Sum,
    /// Mean token log-probability (`sum / token_count.max(1)`).
    Mean,
}

impl LogprobNormalization {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sum => "sum",
            Self::Mean => "mean",
        }
    }

    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "sum" => Some(Self::Sum),
            "mean" | "avg" => Some(Self::Mean),
            _ => None,
        }
    }
}

/// Question variant supported by `POST /v1/systemone`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SystemOneKind {
    /// Binary yes/no classification returning calibrated `P(yes)`.
    Noul { yes_label: String, no_label: String },
    /// Discrete classification over `1..=255` unique non-empty labels.
    Choice { options: Vec<String> },
    /// Ordinal rating over `1..=255` levels with optional custom legend labels.
    Score {
        levels: usize,
        min_value: i64,
        legend: Vec<String>,
    },
}

impl SystemOneKind {
    #[must_use]
    pub const fn mode_str(&self) -> &'static str {
        match self {
            Self::Noul { .. } => "noul",
            Self::Choice { .. } => "choice",
            Self::Score { .. } => "score",
        }
    }

    #[must_use]
    pub fn option_labels(&self) -> Vec<String> {
        match self {
            Self::Noul {
                yes_label,
                no_label,
            } => vec![yes_label.clone(), no_label.clone()],
            Self::Choice { options } => options.clone(),
            Self::Score { legend, .. } => legend.clone(),
        }
    }

    #[must_use]
    pub fn option_count(&self) -> usize {
        match self {
            Self::Noul { .. } => 2,
            Self::Choice { options } => options.len(),
            Self::Score { levels, .. } => *levels,
        }
    }
}

/// Validated `POST /v1/systemone` request.
#[derive(Debug, Clone, PartialEq)]
pub struct SystemOneRequest {
    pub model: Option<String>,
    pub prompt: String,
    pub context: Option<String>,
    pub kind: SystemOneKind,
    pub normalization: LogprobNormalization,
    pub temperature: f64,
    pub escalation_threshold: f64,
}

/// Single option probability entry in a [`SystemOneResponse`].
#[derive(Debug, Clone, PartialEq)]
pub struct SystemOneOptionProb {
    pub label: String,
    pub probability: f64,
    pub logprob: f64,
}

/// Structured response produced by [`evaluate_systemone_with_scorer`].
#[derive(Debug, Clone, PartialEq)]
pub struct SystemOneResponse {
    pub mode: &'static str,
    pub model: String,
    pub normalization: LogprobNormalization,
    pub answer: String,
    pub p_yes: Option<f64>,
    pub noul_yes: Option<bool>,
    pub expected_value: Option<f64>,
    pub legend: Vec<String>,
    pub probabilities: Vec<SystemOneOptionProb>,
    pub confidence: f64,
    pub entropy: f64,
    pub needs_human_escalation: bool,
    pub fast_path: bool,
    pub model_calls: u32,
}

/// Structured `422 Unprocessable Entity` validation diagnostic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SystemOneValidationError {
    pub field: &'static str,
    pub code: &'static str,
    pub message: String,
}

impl SystemOneValidationError {
    #[must_use]
    pub fn new(field: &'static str, code: &'static str, message: impl Into<String>) -> Self {
        Self {
            field,
            code,
            message: message.into(),
        }
    }

    #[must_use]
    pub fn to_json_422(&self) -> String {
        format!(
            "{{\"error\":{{\"status\":422,\"code\":{},\"field\":{},\"message\":{}}}}}",
            json_escape_str(self.code),
            json_escape_str(self.field),
            json_escape_str(&self.message),
        )
    }
}

impl fmt::Display for SystemOneValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[422:{}:{}] {}", self.field, self.code, self.message)
    }
}

impl std::error::Error for SystemOneValidationError {}

#[inline]
fn err422(field: &'static str, code: &'static str, msg: impl Into<String>) -> SystemOneValidationError {
    SystemOneValidationError::new(field, code, msg)
}

/// Aggregate a sequence of token log-probabilities under `"sum"` or `"mean"` normalization.
/// Rejects empty slices or non-finite values fail-closed (`f64::NEG_INFINITY`).
#[must_use]
pub fn aggregate_option_logprobs(token_logprobs: &[f64], mode: LogprobNormalization) -> f64 {
    if token_logprobs.is_empty() {
        return f64::NEG_INFINITY;
    }
    let mut sum = 0.0f64;
    for &lp in token_logprobs {
        if !lp.is_finite() {
            return f64::NEG_INFINITY;
        }
        sum += lp;
    }
    match mode {
        LogprobNormalization::Sum => sum,
        LogprobNormalization::Mean => sum / (token_logprobs.len() as f64),
    }
}

/// Compute calibrated probabilities from raw option log-probabilities via temperature-scaled
/// log-sum-exp normalization (`sum(p) == 1.0`).
#[must_use]
pub fn softmax_logprobs_f64(raw_logprobs: &[f64], temperature: f64) -> Vec<f64> {
    let n = raw_logprobs.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![1.0];
    }
    let temp = if temperature.is_finite() && temperature > 1e-6 {
        temperature
    } else {
        1.0
    };
    let mut max_v = f64::NEG_INFINITY;
    for &lp in raw_logprobs {
        if lp.is_finite() {
            let s = lp / temp;
            if s > max_v {
                max_v = s;
            }
        }
    }
    if !max_v.is_finite() {
        return vec![1.0 / (n as f64); n];
    }
    let mut weights = Vec::with_capacity(n);
    let mut total = 0.0f64;
    for &lp in raw_logprobs {
        let w = if lp.is_finite() {
            (lp / temp - max_v).exp()
        } else {
            0.0
        };
        weights.push(w);
        total += w;
    }
    if !total.is_finite() || total <= 0.0 {
        return vec![1.0 / (n as f64); n];
    }
    weights.into_iter().map(|w| w / total).collect()
}

/// Compute normalized Shannon entropy `H(p) / ln(n)` clamped to `[0.0, 1.0]` (`0.0` for `n <= 1`).
#[must_use]
pub fn normalized_shannon_entropy(probs: &[f64]) -> f64 {
    let n = probs.len();
    if n <= 1 {
        return 0.0;
    }
    let denom = (n as f64).ln();
    if !denom.is_finite() || denom <= 0.0 {
        return 0.0;
    }
    let mut h = 0.0f64;
    for &p in probs {
        if p.is_finite() && p > 0.0 {
            h -= p * p.ln();
        }
    }
    if !h.is_finite() {
        return 1.0;
    }
    (h / denom).clamp(0.0, 1.0)
}

/// Compute normalized peak-margin confidence `(n * peak - 1) / (n - 1)` clamped to `[0.0, 1.0]`.
#[must_use]
pub fn peak_confidence(probs: &[f64]) -> f64 {
    let n = probs.len();
    if n <= 1 {
        return 1.0;
    }
    let peak = probs
        .iter()
        .copied()
        .filter(|p| p.is_finite())
        .fold(0.0f64, f64::max);
    let nf = n as f64;
    ((nf * peak - 1.0) / (nf - 1.0)).clamp(0.0, 1.0)
}

fn parse_non_empty_label(
    obj: &std::collections::BTreeMap<String, JsonValue>,
    key: &'static str,
    default_val: &str,
) -> Result<String, SystemOneValidationError> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Ok(default_val.to_owned()),
        Some(JsonValue::String(s)) if !s.trim().is_empty() => Ok(s.trim().to_owned()),
        Some(_) => Err(err422(key, "invalid_label", format!("'{key}' must be a non-empty string"))),
    }
}

fn parse_string_list(
    arr: &[JsonValue],
    field: &'static str,
    require_unique: bool,
) -> Result<Vec<String>, SystemOneValidationError> {
    if arr.is_empty() || arr.len() > SYSTEMONE_MAX_OPTIONS {
        return Err(err422(
            field,
            "invalid_option_count",
            format!("'{field}' length {} must be within 1..={SYSTEMONE_MAX_OPTIONS}", arr.len()),
        ));
    }
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let s = item
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| err422(field, "invalid_option_label", format!("{field}[{idx}] must be a non-empty string")))?;
        if require_unique && out.iter().any(|prev: &String| prev == s) {
            return Err(err422(field, "duplicate_option", format!("duplicate {field} entry '{s}'")));
        }
        out.push(s.to_owned());
    }
    Ok(out)
}

/// Parse and strictly validate a `POST /v1/systemone` JSON payload (returning `422` diagnostics
/// on malformed structure, unknown mode, invalid option counts, or duplicate labels).
pub fn parse_systemone_request_json(body: &str) -> Result<SystemOneRequest, SystemOneValidationError> {
    let root = parse_json_strict_unique(body)
        .map_err(|e| err422("body", "invalid_json", format!("malformed JSON: {e}")))?;
    let obj = root
        .as_object()
        .ok_or_else(|| err422("body", "expected_object", "request body must be a JSON object"))?;

    let mode_raw = obj
        .get("mode")
        .or_else(|| obj.get("type"))
        .or_else(|| obj.get("kind"))
        .and_then(JsonValue::as_str)
        .ok_or_else(|| err422("mode", "missing_mode", "missing required 'mode' ('noul', 'choice', or 'score')"))?;

    let prompt = obj
        .get("prompt")
        .or_else(|| obj.get("question"))
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| err422("prompt", "missing_prompt", "missing non-empty 'prompt' (or 'question') string"))?
        .to_owned();

    let context = match obj.get("context") {
        None | Some(JsonValue::Null) => None,
        Some(JsonValue::String(s)) => Some(s.clone()),
        Some(_) => return Err(err422("context", "invalid_type", "'context' must be a string")),
    };
    let model = match obj.get("model") {
        None | Some(JsonValue::Null) => None,
        Some(JsonValue::String(s)) if !s.trim().is_empty() => Some(s.trim().to_owned()),
        Some(_) => return Err(err422("model", "invalid_type", "'model' must be a non-empty string")),
    };
    let normalization = match obj.get("normalization").or_else(|| obj.get("logprob_norm")) {
        None | Some(JsonValue::Null) => LogprobNormalization::Sum,
        Some(JsonValue::String(s)) => LogprobNormalization::parse_str(s).ok_or_else(|| {
            err422("normalization", "invalid_normalization", format!("unsupported normalization '{s}' (expected 'sum' or 'mean')"))
        })?,
        Some(_) => return Err(err422("normalization", "invalid_type", "'normalization' must be 'sum' or 'mean'")),
    };
    let temperature = match obj.get("temperature") {
        None | Some(JsonValue::Null) => 1.0,
        Some(v) => {
            let t = v
                .as_f64()
                .ok_or_else(|| err422("temperature", "invalid_type", "'temperature' must be a number"))?;
            if !t.is_finite() || t <= 0.0 || t > 10.0 {
                return Err(err422("temperature", "out_of_range", "'temperature' must be finite in (0.0, 10.0]"));
            }
            t
        }
    };
    let escalation_threshold = match obj.get("escalation_threshold") {
        None | Some(JsonValue::Null) => SYSTEMONE_ESCALATION_ENTROPY_THRESHOLD,
        Some(v) => {
            let thr = v
                .as_f64()
                .ok_or_else(|| err422("escalation_threshold", "invalid_type", "'escalation_threshold' must be a number"))?;
            if !thr.is_finite() || thr <= 0.0 || thr > 1.0 {
                return Err(err422("escalation_threshold", "out_of_range", "'escalation_threshold' must be finite in (0.0, 1.0]"));
            }
            thr
        }
    };

    let kind = match mode_raw.trim().to_ascii_lowercase().as_str() {
        "noul" | "boolean" | "yesno" => {
            let yes_label = parse_non_empty_label(obj, "yes_label", "yes")?;
            let no_label = parse_non_empty_label(obj, "no_label", "no")?;
            if yes_label.eq_ignore_ascii_case(&no_label) {
                return Err(err422("yes_label", "duplicate_labels", "'yes_label' and 'no_label' must be distinct"));
            }
            SystemOneKind::Noul { yes_label, no_label }
        }
        "choice" => {
            let arr = obj
                .get("options")
                .or_else(|| obj.get("choices"))
                .and_then(JsonValue::as_array)
                .ok_or_else(|| err422("options", "missing_options", "mode 'choice' requires 'options' array of 1..=255 strings"))?;
            SystemOneKind::Choice {
                options: parse_string_list(arr, "options", true)?,
            }
        }
        "score" => {
            let legend_opt = match obj.get("legend") {
                None | Some(JsonValue::Null) => None,
                Some(JsonValue::Array(arr)) => Some(parse_string_list(arr, "legend", false)?),
                Some(_) => return Err(err422("legend", "invalid_type", "'legend' must be an array of non-empty strings")),
            };
            let levels_opt = match obj.get("levels") {
                None | Some(JsonValue::Null) => None,
                Some(v) => {
                    let n = v
                        .as_u64()
                        .ok_or_else(|| err422("levels", "invalid_type", "'levels' must be an integer in 1..=255"))?;
                    if n == 0 || n > SYSTEMONE_MAX_OPTIONS as u64 {
                        return Err(err422("levels", "invalid_levels", format!("'levels' {n} outside 1..={SYSTEMONE_MAX_OPTIONS}")));
                    }
                    Some(n as usize)
                }
            };
            let levels = match (levels_opt, &legend_opt) {
                (Some(n), Some(leg)) if n != leg.len() => {
                    return Err(err422("legend", "legend_length_mismatch", format!("'legend' len ({}) != 'levels' ({n})", leg.len())));
                }
                (Some(n), _) => n,
                (None, Some(leg)) => leg.len(),
                (None, None) => return Err(err422("levels", "missing_levels", "mode 'score' requires 'levels' (1..=255) or 'legend'")),
            };
            let min_value = match obj.get("min_score").or_else(|| obj.get("min_value")) {
                None | Some(JsonValue::Null) => 1i64,
                Some(v) => v
                    .as_i64()
                    .ok_or_else(|| err422("min_score", "invalid_type", "'min_score' must be an integer"))?,
            };
            let legend = legend_opt
                .unwrap_or_else(|| (0..levels).map(|i| (min_value + i as i64).to_string()).collect());
            SystemOneKind::Score {
                levels,
                min_value,
                legend,
            }
        }
        other => {
            return Err(err422("mode", "unsupported_mode", format!("unsupported mode '{other}' (expected 'noul', 'choice', or 'score')")));
        }
    };

    Ok(SystemOneRequest {
        model,
        prompt,
        context,
        kind,
        normalization,
        temperature,
        escalation_threshold,
    })
}

/// Evaluate a validated [`SystemOneRequest`] using a caller-supplied option logprob scorer.
///
/// - **Single-option fast-path**: when `options.len() == 1`, `scorer` is NEVER invoked
///   (`model_calls == 0`, `fast_path == true`, `confidence == 1.0`, `entropy == 0.0`).
pub fn evaluate_systemone_with_scorer<E, F>(
    req: &SystemOneRequest,
    resolved_model: &str,
    mut scorer: F,
) -> Result<SystemOneResponse, E>
where
    F: FnMut(&[String]) -> Result<Vec<Vec<f64>>, E>,
{
    let n = req.kind.option_count();
    let labels = req.kind.option_labels();

    if n == 1 {
        let label = labels[0].clone();
        let expected_value = match &req.kind {
            SystemOneKind::Score { min_value, .. } => Some(*min_value as f64),
            _ => None,
        };
        let legend = match &req.kind {
            SystemOneKind::Score { legend, .. } => legend.clone(),
            _ => Vec::new(),
        };
        return Ok(SystemOneResponse {
            mode: req.kind.mode_str(),
            model: resolved_model.to_owned(),
            normalization: req.normalization,
            answer: label.clone(),
            p_yes: None,
            noul_yes: None,
            expected_value,
            legend,
            probabilities: vec![SystemOneOptionProb {
                label,
                probability: 1.0,
                logprob: 0.0,
            }],
            confidence: 1.0,
            entropy: 0.0,
            needs_human_escalation: false,
            fast_path: true,
            model_calls: 0,
        });
    }

    let raw_token_lps = scorer(&labels)?;
    let agg_lps: Vec<f64> = (0..n)
        .map(|idx| {
            raw_token_lps
                .get(idx)
                .map(|toks| aggregate_option_logprobs(toks, req.normalization))
                .unwrap_or(f64::NEG_INFINITY)
        })
        .collect();

    let probs = softmax_logprobs_f64(&agg_lps, req.temperature);
    let entropy = normalized_shannon_entropy(&probs);
    let confidence = peak_confidence(&probs);
    let needs_human_escalation = entropy > req.escalation_threshold;

    let mut best_idx = 0usize;
    let mut best_prob = -1.0f64;
    for (idx, &p) in probs.iter().enumerate() {
        if p > best_prob {
            best_prob = p;
            best_idx = idx;
        }
    }

    let option_probs: Vec<SystemOneOptionProb> = labels
        .iter()
        .enumerate()
        .map(|(i, label)| SystemOneOptionProb {
            label: label.clone(),
            probability: probs[i],
            logprob: if probs[i] > 0.0 { probs[i].ln() } else { f64::NEG_INFINITY },
        })
        .collect();

    let (p_yes, noul_yes, expected_value, legend) = match &req.kind {
        SystemOneKind::Noul { .. } => {
            let py = probs.first().copied().unwrap_or(0.0);
            (Some(py), Some(py >= 0.5), None, Vec::new())
        }
        SystemOneKind::Choice { .. } => (None, None, None, Vec::new()),
        SystemOneKind::Score {
            min_value, legend, ..
        } => {
            let ev: f64 = probs
                .iter()
                .enumerate()
                .map(|(i, &p)| ((*min_value + i as i64) as f64) * p)
                .sum();
            (None, None, Some(ev), legend.clone())
        }
    };

    Ok(SystemOneResponse {
        mode: req.kind.mode_str(),
        model: resolved_model.to_owned(),
        normalization: req.normalization,
        answer: labels[best_idx].clone(),
        p_yes,
        noul_yes,
        expected_value,
        legend,
        probabilities: option_probs,
        confidence,
        entropy,
        needs_human_escalation,
        fast_path: false,
        model_calls: 1,
    })
}

/// Serialize [`SystemOneResponse`] into deterministic JSON.
#[must_use]
pub fn format_systemone_response_json(resp: &SystemOneResponse) -> String {
    let probs_entries: Vec<String> = resp
        .probabilities
        .iter()
        .map(|p| {
            let lp_str = if p.logprob.is_finite() {
                format!("{:.8}", p.logprob)
            } else {
                "null".to_owned()
            };
            format!(
                "{{\"label\":{},\"probability\":{:.8},\"logprob\":{lp_str}}}",
                json_escape_str(&p.label),
                p.probability
            )
        })
        .collect();

    let mut extra = String::new();
    if let Some(py) = resp.p_yes {
        extra.push_str(&format!(",\"p_yes\":{py:.8}"));
    }
    if let Some(yes) = resp.noul_yes {
        extra.push_str(&format!(",\"yes\":{yes}"));
    }
    if let Some(ev) = resp.expected_value {
        extra.push_str(&format!(",\"expected_value\":{ev:.8}"));
    }
    if !resp.legend.is_empty() {
        let leg_items: Vec<String> = resp.legend.iter().map(|s| json_escape_str(s)).collect();
        extra.push_str(&format!(",\"legend\":[{}]", leg_items.join(",")));
    }

    format!(
        "{{\"object\":\"systemone.decision\",\"mode\":{},\"model\":{},\"normalization\":{},\"answer\":{}{extra},\"probabilities\":[{}],\"confidence\":{:.8},\"entropy\":{:.8},\"needs_human_escalation\":{},\"fast_path\":{},\"model_calls\":{}}}",
        json_escape_str(resp.mode),
        json_escape_str(&resp.model),
        json_escape_str(resp.normalization.as_str()),
        json_escape_str(&resp.answer),
        probs_entries.join(","),
        resp.confidence,
        resp.entropy,
        resp.needs_human_escalation,
        resp.fast_path,
        resp.model_calls,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_noul_choice_score_and_entropy_escalation() {
        let req_noul =
            parse_systemone_request_json(r#"{"mode":"noul","prompt":"Is the path clear?"}"#)
                .expect("parse noul");
        let resp_noul = evaluate_systemone_with_scorer(&req_noul, "test-model", |_| {
            Ok::<_, String>(vec![vec![-0.05], vec![-3.0]])
        })
        .unwrap();
        assert_eq!(resp_noul.mode, "noul");
        assert!(resp_noul.p_yes.unwrap() > 0.94);
        assert_eq!(resp_noul.noul_yes, Some(true));
        assert!(resp_noul.entropy < 0.35);
        assert!(!resp_noul.needs_human_escalation);
        assert_eq!(resp_noul.model_calls, 1);

        let req_choice = parse_systemone_request_json(
            r#"{"mode":"choice","prompt":"Pick lane","options":["left","center","right","stop"]}"#,
        )
        .expect("parse choice");
        let resp_uncertain = evaluate_systemone_with_scorer(&req_choice, "test-model", |_| {
            Ok::<_, String>(vec![vec![-1.3], vec![-1.35], vec![-1.4], vec![-1.45]])
        })
        .unwrap();
        assert!(resp_uncertain.entropy > 0.95);
        assert!(resp_uncertain.needs_human_escalation);
        let peak = resp_uncertain
            .probabilities
            .iter()
            .map(|p| p.probability)
            .fold(0.0f64, f64::max);
        assert!((resp_uncertain.confidence - (4.0 * peak - 1.0) / 3.0).abs() < 1e-9);

        let req_score = parse_systemone_request_json(
            r#"{"mode":"score","prompt":"Rate safety","levels":5,"legend":["very_low","low","mid","high","very_high"]}"#,
        )
        .expect("parse score");
        let resp_score = evaluate_systemone_with_scorer(&req_score, "test-model", |_| {
            Ok::<_, String>(vec![vec![-10.0], vec![-10.0], vec![-1.0], vec![-0.2], vec![-1.0]])
        })
        .unwrap();
        let ev = resp_score.expected_value.unwrap();
        assert!(ev > 3.5 && ev < 4.5, "expected value={ev}");
        assert_eq!(resp_score.legend.len(), 5);
        let json = format_systemone_response_json(&resp_score);
        assert!(json.contains("\"expected_value\"") && json.contains("\"legend\""));
    }

    #[test]
    fn test_sum_vs_mean_logprob_normalization_and_single_option_fast_path() {
        let req_sum = parse_systemone_request_json(
            r#"{"mode":"choice","prompt":"Choose","options":["short","long_multi_token"]}"#,
        )
        .unwrap();
        assert_eq!(req_sum.normalization, LogprobNormalization::Sum);
        let r_sum = evaluate_systemone_with_scorer(&req_sum, "m", |_| {
            Ok::<_, String>(vec![vec![-1.0], vec![-0.6, -0.6, -0.6]])
        })
        .unwrap();
        assert_eq!(r_sum.answer, "short");

        let req_mean = parse_systemone_request_json(
            r#"{"mode":"choice","prompt":"Choose","options":["short","long_multi_token"],"normalization":"mean"}"#,
        )
        .unwrap();
        let r_mean = evaluate_systemone_with_scorer(&req_mean, "m", |_| {
            Ok::<_, String>(vec![vec![-1.0], vec![-0.6, -0.6, -0.6]])
        })
        .unwrap();
        assert_eq!(r_mean.answer, "long_multi_token");

        let req_single = parse_systemone_request_json(
            r#"{"mode":"choice","prompt":"Only choice","options":["only"]}"#,
        )
        .unwrap();
        let mut called = 0u32;
        let r_fast = evaluate_systemone_with_scorer(&req_single, "m", |_| {
            called += 1;
            Ok::<_, String>(vec![vec![-0.1]])
        })
        .unwrap();
        assert_eq!(called, 0);
        assert!(r_fast.fast_path && r_fast.model_calls == 0);
        assert_eq!(r_fast.confidence, 1.0);
        assert_eq!(r_fast.entropy, 0.0);
        assert!(!r_fast.needs_human_escalation);
    }

    #[test]
    fn test_validation_422_diagnostics_fail_closed() {
        for body in [
            "not json",
            r#"[]"#,
            r#"{"prompt":"hi"}"#,
            r#"{"mode":"noul","prompt":"   "}"#,
            r#"{"mode":"unknown","prompt":"hi"}"#,
            r#"{"mode":"choice","prompt":"hi","options":[]}"#,
            r#"{"mode":"choice","prompt":"hi","options":["a","a"]}"#,
            r#"{"mode":"score","prompt":"hi","levels":0}"#,
            r#"{"mode":"score","prompt":"hi","levels":256}"#,
            r#"{"mode":"score","prompt":"hi","levels":3,"legend":["1","2"]}"#,
            r#"{"mode":"noul","prompt":"hi","normalization":"median"}"#,
            r#"{"mode":"noul","prompt":"hi","temperature":0}"#,
        ] {
            let err = parse_systemone_request_json(body)
                .expect_err(&format!("expected 422 for: {body}"));
            assert!(err.to_json_422().contains("\"status\":422"));
        }
    }
}
