// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Solace closed tool-call parser and dual strictly-typed lowering (`BoundedGuiOp` +
//! `SolaceDesktopExecOp`) (`#![forbid(unsafe_code)]`, `0` external crates).

use daehan_contract::BoundedGuiOp;
use daehan_core::{
    has_unclosed_tool_call, parse_json, parse_structured_tool_calls, BackendToolCall, JsonValue,
};

use super::contract::{
    MonitorRect, SolaceActionIntent, SolaceDesktopExecOp, SolaceElementRef, SOLACE_COORD_MAX_PX,
    SOLACE_MAX_BOUNDED_OPS, SOLACE_MAX_KEY_HOLD_MS, SOLACE_MAX_KEY_MODIFIERS,
    SOLACE_MAX_PATH_STROKE_POINTS, SOLACE_MAX_PLAN_STEPS, SOLACE_MAX_SCROLL_DELTA,
    SOLACE_MAX_TYPE_TEXT_CHARS,
};
use super::prompt_plan::{
    sanitize_atspi_text, SolaceLoweringError, SolaceValidationError, ALLOWED_MODIFIER_KEYCODES,
};
use super::vlm_bridge::parse_click_visual_point_args;

pub(crate) fn find_element_by_mark(
    elements: &[SolaceElementRef],
    mark_id: u8,
) -> Option<&SolaceElementRef> {
    elements.iter().find(|e| e.mark_id == mark_id)
}

fn element_center(el: &SolaceElementRef) -> (i32, i32) {
    (
        el.bounds[0].saturating_add(el.bounds[2] / 2),
        el.bounds[1].saturating_add(el.bounds[3] / 2),
    )
}

fn json_i32(obj: &JsonValue, key: &str) -> Option<i32> {
    obj.get(key)
        .and_then(JsonValue::as_i64)
        .and_then(|v| i32::try_from(v).ok())
}

fn json_u8(obj: &JsonValue, key: &str) -> Option<u8> {
    obj.get(key)
        .and_then(JsonValue::as_u64)
        .and_then(|v| u8::try_from(v).ok())
}

fn json_u16(obj: &JsonValue, key: &str) -> Option<u16> {
    obj.get(key)
        .and_then(JsonValue::as_u64)
        .and_then(|v| u16::try_from(v).ok())
}

fn json_i16(obj: &JsonValue, key: &str) -> Option<i16> {
    obj.get(key)
        .and_then(JsonValue::as_i64)
        .and_then(|v| i16::try_from(v).ok())
}

fn json_bounds_4(obj: &JsonValue, key: &str) -> Option<[i32; 4]> {
    let arr = obj.get(key)?.as_array()?;
    if arr.len() != 4 {
        return None;
    }
    Some([
        i32::try_from(arr[0].as_i64()?).ok()?,
        i32::try_from(arr[1].as_i64()?).ok()?,
        i32::try_from(arr[2].as_i64()?).ok()?,
        i32::try_from(arr[3].as_i64()?).ok()?,
    ])
}

fn extract_bare_solace_tool_calls(raw_text: &str) -> (String, Vec<BackendToolCall>) {
    let bytes = raw_text.as_bytes();
    let mut visible = String::with_capacity(raw_text.len());
    let mut calls = Vec::new();
    let (mut i, mut last_copied) = (0usize, 0usize);

    while i < bytes.len() {
        if bytes[i] != b'{' {
            i += 1;
            continue;
        }
        let (mut depth, mut in_str, mut escaped, mut end_idx) = (0usize, false, false, None);
        let mut j = i;
        while j < bytes.len() {
            let b = bytes[j];
            if in_str {
                if escaped {
                    escaped = false;
                } else if b == b'\\' {
                    escaped = true;
                } else if b == b'"' {
                    in_str = false;
                }
            } else {
                match b {
                    b'"' => in_str = true,
                    b'{' => depth += 1,
                    b'}' => {
                        depth = depth.saturating_sub(1);
                        if depth == 0 {
                            end_idx = Some(j + 1);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            j += 1;
        }
        let Some(end) = end_idx else { break };
        let candidate = &raw_text[i..end];
        let mut matched: Option<BackendToolCall> = None;
        if let Ok(JsonValue::Object(map)) = parse_json(candidate) {
            let target_obj = map
                .get("function")
                .and_then(JsonValue::as_object)
                .unwrap_or(&map);
            if let Some(name) = target_obj.get("name").and_then(JsonValue::as_str) {
                let trimmed_name = name.trim();
                if trimmed_name.starts_with("solace_") || trimmed_name == "click_visual_point" {
                    let arguments_json = match target_obj.get("arguments") {
                        Some(JsonValue::String(s)) => {
                            if s.trim().is_empty() { "{}".to_owned() } else { s.clone() }
                        }
                        Some(val) => val.to_json_string(),
                        None => "{}".to_owned(),
                    };
                    matched = Some(BackendToolCall {
                        id: format!("call_{}", calls.len() + 1),
                        name: trimmed_name.to_owned(),
                        arguments_json,
                    });
                }
            }
        }
        if let Some(tc) = matched {
            visible.push_str(&raw_text[last_copied..i]);
            calls.push(tc);
            let mut next_pos = end;
            let tail = raw_text[next_pos..].trim_start();
            for marker in ["</invoke>", "</tool_call>", "<|/tool_call|>"] {
                if tail.starts_with(marker) {
                    let ws_len = raw_text[next_pos..].len() - tail.len();
                    next_pos += ws_len + marker.len();
                    break;
                }
            }
            last_copied = next_pos;
            i = next_pos;
        } else {
            i = end;
        }
    }
    visible.push_str(&raw_text[last_copied..]);
    let cleaned = visible
        .replace("<invoke>", "")
        .replace("</invoke>", "")
        .trim()
        .to_owned();
    (cleaned, calls)
}

pub fn parse_solace_tool_calls(
    tool_calls: &[BackendToolCall],
    raw_assistant_text: &str,
    ranked_elements: &[SolaceElementRef],
) -> Result<(String, Vec<SolaceActionIntent>), SolaceValidationError> {
    parse_solace_tool_calls_with_monitor(tool_calls, raw_assistant_text, ranked_elements, None)
}

pub fn parse_solace_tool_calls_with_monitor(
    tool_calls: &[BackendToolCall],
    raw_assistant_text: &str,
    ranked_elements: &[SolaceElementRef],
    target_monitor: Option<&MonitorRect>,
) -> Result<(String, Vec<SolaceActionIntent>), SolaceValidationError> {
    if has_unclosed_tool_call(raw_assistant_text) {
        return Err(SolaceValidationError::UnclosedToolCall);
    }
    let (visible, extracted) = if !tool_calls.is_empty() {
        let (clean_vis, _) = parse_structured_tool_calls(raw_assistant_text);
        (clean_vis.trim().to_owned(), tool_calls.to_vec())
    } else {
        let (clean_vis, calls) = parse_structured_tool_calls(raw_assistant_text);
        if calls.is_empty() {
            let (bare_vis, bare_calls) = extract_bare_solace_tool_calls(&clean_vis);
            if !bare_calls.is_empty() {
                (bare_vis, bare_calls)
            } else {
                (clean_vis.trim().to_owned(), calls)
            }
        } else {
            (clean_vis.trim().to_owned(), calls)
        }
    };
    if extracted.len() > SOLACE_MAX_PLAN_STEPS {
        return Err(SolaceValidationError::TooManyPlanSteps {
            count: extracted.len(),
            max: SOLACE_MAX_PLAN_STEPS,
        });
    }

    let mut intents = Vec::with_capacity(extracted.len());
    for tc in &extracted {
        let args = if tc.arguments_json.trim().is_empty() {
            JsonValue::Object(std::collections::BTreeMap::new())
        } else {
            parse_json(&tc.arguments_json).map_err(|e| {
                SolaceValidationError::InvalidToolArguments(format!("{}: {e}", tc.name))
            })?
        };
        if args.as_object().is_none() {
            return Err(SolaceValidationError::InvalidToolArguments(format!(
                "{}: arguments must be a JSON object",
                tc.name
            )));
        }

        let intent = match tc.name.as_str() {
            "solace_annotate" => {
                let mark_id = json_u8(&args, "mark_id");
                let bounds = json_bounds_4(&args, "bounds")
                    .or_else(|| {
                        mark_id
                            .and_then(|id| find_element_by_mark(ranked_elements, id))
                            .map(|e| e.bounds)
                    })
                    .unwrap_or([0, 0, 80, 40]);
                let raw_caption = args
                    .get("caption")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("안내 대상");
                let (caption, _) = sanitize_atspi_text(raw_caption, 128);
                SolaceActionIntent::Annotate {
                    mark_id,
                    bounds,
                    caption: if caption.is_empty() { "안내 대상".to_owned() } else { caption },
                }
            }
            "solace_clear_overlay" => SolaceActionIntent::ClearOverlay,
            "solace_move" => {
                let x_px = json_i32(&args, "x_px").or_else(|| json_i32(&args, "x")).ok_or_else(
                    || SolaceValidationError::InvalidToolArguments("solace_move requires x_px".to_owned()),
                )?;
                let y_px = json_i32(&args, "y_px").or_else(|| json_i32(&args, "y")).ok_or_else(
                    || SolaceValidationError::InvalidToolArguments("solace_move requires y_px".to_owned()),
                )?;
                SolaceActionIntent::PointerMove { x_px, y_px }
            }
            "solace_click" => {
                let mark_id = json_u8(&args, "mark_id");
                let (default_x, default_y) = mark_id
                    .and_then(|id| find_element_by_mark(ranked_elements, id))
                    .map(element_center)
                    .map_or((None, None), |(cx, cy)| (Some(cx), Some(cy)));
                let x_px = json_i32(&args, "x_px")
                    .or_else(|| json_i32(&args, "x"))
                    .or(default_x)
                    .ok_or_else(|| {
                        SolaceValidationError::InvalidToolArguments(
                            "solace_click requires x_px or valid mark_id".to_owned(),
                        )
                    })?;
                let y_px = json_i32(&args, "y_px")
                    .or_else(|| json_i32(&args, "y"))
                    .or(default_y)
                    .ok_or_else(|| {
                        SolaceValidationError::InvalidToolArguments(
                            "solace_click requires y_px or valid mark_id".to_owned(),
                        )
                    })?;
                SolaceActionIntent::Click {
                    mark_id,
                    x_px,
                    y_px,
                    button: json_u8(&args, "button").unwrap_or(1),
                    tap_count: json_u8(&args, "tap_count").unwrap_or(1),
                }
            }
            "solace_drag" => {
                let start_x_px = json_i32(&args, "start_x_px")
                    .or_else(|| json_i32(&args, "start_x"))
                    .ok_or_else(|| {
                        SolaceValidationError::InvalidToolArguments("solace_drag requires start_x_px".to_owned())
                    })?;
                let start_y_px = json_i32(&args, "start_y_px")
                    .or_else(|| json_i32(&args, "start_y"))
                    .ok_or_else(|| {
                        SolaceValidationError::InvalidToolArguments("solace_drag requires start_y_px".to_owned())
                    })?;
                let end_x_px = json_i32(&args, "end_x_px")
                    .or_else(|| json_i32(&args, "end_x"))
                    .ok_or_else(|| {
                        SolaceValidationError::InvalidToolArguments("solace_drag requires end_x_px".to_owned())
                    })?;
                let end_y_px = json_i32(&args, "end_y_px")
                    .or_else(|| json_i32(&args, "end_y"))
                    .ok_or_else(|| {
                        SolaceValidationError::InvalidToolArguments("solace_drag requires end_y_px".to_owned())
                    })?;
                SolaceActionIntent::Drag {
                    start_x_px,
                    start_y_px,
                    end_x_px,
                    end_y_px,
                    button: json_u8(&args, "button").unwrap_or(1),
                }
            }
            "solace_key" => {
                let keycode = json_u16(&args, "keycode").ok_or_else(|| {
                    SolaceValidationError::InvalidToolArguments("solace_key requires keycode".to_owned())
                })?;
                let mut modifiers = Vec::new();
                if let Some(arr) = args.get("modifiers").and_then(JsonValue::as_array) {
                    for item in arr {
                        let m = item
                            .as_u64()
                            .and_then(|v| u16::try_from(v).ok())
                            .ok_or_else(|| {
                                SolaceValidationError::InvalidToolArguments(
                                    "solace_key modifier must be u16".to_owned(),
                                )
                            })?;
                        modifiers.push(m);
                    }
                }
                if modifiers.is_empty() {
                    SolaceActionIntent::KeyTap { keycode }
                } else {
                    SolaceActionIntent::KeyCombo { modifiers, keycode }
                }
            }
            "solace_type" => {
                let mark_id = json_u8(&args, "mark_id");
                let text_utf8 = args
                    .get("text_utf8")
                    .or_else(|| args.get("text"))
                    .and_then(JsonValue::as_str)
                    .ok_or_else(|| {
                        SolaceValidationError::InvalidToolArguments("solace_type requires text_utf8".to_owned())
                    })?
                    .to_owned();
                let explicit_pw = matches!(args.get("password_field"), Some(JsonValue::Bool(true)));
                let target_is_pw = mark_id
                    .and_then(|id| find_element_by_mark(ranked_elements, id))
                    .is_some_and(|e| e.is_password);
                SolaceActionIntent::TypeText {
                    mark_id,
                    text_utf8,
                    password_field: explicit_pw || target_is_pw,
                }
            }
            "solace_scroll" => {
                let x_px = json_i32(&args, "x_px").or_else(|| json_i32(&args, "x")).ok_or_else(
                    || SolaceValidationError::InvalidToolArguments("solace_scroll requires x_px".to_owned()),
                )?;
                let y_px = json_i32(&args, "y_px").or_else(|| json_i32(&args, "y")).ok_or_else(
                    || SolaceValidationError::InvalidToolArguments("solace_scroll requires y_px".to_owned()),
                )?;
                SolaceActionIntent::Scroll {
                    x_px,
                    y_px,
                    delta_x: json_i16(&args, "delta_x").unwrap_or(0),
                    delta_y: json_i16(&args, "delta_y").unwrap_or(0),
                }
            }
            "solace_rollback" => {
                let reason = args
                    .get("reason")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("model_requested_rollback")
                    .to_owned();
                SolaceActionIntent::Rollback { reason }
            }
            "solace_atspi_act" => SolaceActionIntent::SemanticAtspiAct {
                mark_id: json_u8(&args, "mark_id").ok_or_else(|| {
                    SolaceValidationError::InvalidToolArguments("solace_atspi_act requires mark_id".to_owned())
                })?,
                action_kind: args.get("action_kind").and_then(JsonValue::as_str).unwrap_or("invoke").to_owned(),
                value_utf8: args.get("value_utf8").and_then(JsonValue::as_str).map(str::to_owned),
            },
            "solace_path_stroke" => {
                let arr = args.get("points_px").and_then(JsonValue::as_array).ok_or_else(|| {
                    SolaceValidationError::InvalidToolArguments("solace_path_stroke requires points_px".to_owned())
                })?;
                let mut points_px = Vec::with_capacity(arr.len());
                for pt in arr {
                    let p = pt.as_array().filter(|p| p.len() == 2).ok_or_else(|| {
                        SolaceValidationError::InvalidToolArguments("path_stroke point must be [x,y]".to_owned())
                    })?;
                    points_px.push([
                        i32::try_from(p[0].as_i64().unwrap_or(-1)).unwrap_or(-1),
                        i32::try_from(p[1].as_i64().unwrap_or(-1)).unwrap_or(-1),
                    ]);
                }
                SolaceActionIntent::PathStroke {
                    points_px,
                    button: json_u8(&args, "button").unwrap_or(1),
                    duration_ms: json_u16(&args, "duration_ms").unwrap_or(200),
                }
            }
            "solace_key_hold" => SolaceActionIntent::KeyHold {
                keycode: json_u16(&args, "keycode").ok_or_else(|| {
                    SolaceValidationError::InvalidToolArguments("solace_key_hold requires keycode".to_owned())
                })?,
                duration_ms: json_u16(&args, "duration_ms").unwrap_or(250),
            },
            "solace_window_manage" => SolaceActionIntent::WindowManage {
                op: args.get("op").and_then(JsonValue::as_str).unwrap_or("").to_owned(),
                rect_px: json_bounds_4(&args, "rect_px"),
            },
            "solace_password_handoff" => SolaceActionIntent::PasswordHandoff {
                mark_id: json_u8(&args, "mark_id"),
                prompt_ko: args.get("prompt_ko").and_then(JsonValue::as_str)
                    .unwrap_or("비밀번호 입력란은 직접 입력해 주세요.").to_owned(),
            },
            "click_visual_point" => parse_click_visual_point_args(&args, target_monitor)?,
            other => return Err(SolaceValidationError::UnknownTool(other.to_owned())),
        };
        intents.push(intent);
    }
    Ok((visible, intents))
}

#[must_use]
pub const fn is_valid_solace_keycode(keycode: u16) -> bool {
    keycode >= 1 && keycode <= 248 && keycode != 99 && keycode != 116 && keycode != 142
}

#[must_use]
pub fn is_valid_modifier_keycode(kc: u16) -> bool {
    ALLOWED_MODIFIER_KEYCODES.contains(&kc)
}

pub(crate) fn validate_key_combo(modifiers: &[u16], keycode: u16) -> Result<(), SolaceLoweringError> {
    if !is_valid_solace_keycode(keycode) {
        return Err(SolaceLoweringError::ForbiddenKeycode(keycode));
    }
    if modifiers.is_empty() || modifiers.len() > SOLACE_MAX_KEY_MODIFIERS {
        return Err(SolaceLoweringError::ForbiddenKeyCombo(format!(
            "modifiers len {} outside 1..={SOLACE_MAX_KEY_MODIFIERS}",
            modifiers.len()
        )));
    }
    for &m in modifiers {
        if !is_valid_modifier_keycode(m) {
            return Err(SolaceLoweringError::ForbiddenKeyCombo(format!(
                "unapproved modifier keycode {m}"
            )));
        }
    }
    let has_ctrl = modifiers.contains(&29) || modifiers.contains(&97);
    let has_alt = modifiers.contains(&56) || modifiers.contains(&100);
    let is_fn_key = (59..=68).contains(&keycode) || keycode == 87 || keycode == 88;
    if has_ctrl && has_alt && (is_fn_key || keycode == 111 || keycode == 14) {
        return Err(SolaceLoweringError::ForbiddenKeyCombo(format!(
            "forbidden VT/system Ctrl+Alt combo with keycode {keycode}"
        )));
    }
    Ok(())
}

fn check_coord_u16(x_px: i32, y_px: i32) -> Result<(u16, u16), SolaceLoweringError> {
    if x_px < 0 || x_px > SOLACE_COORD_MAX_PX || y_px < 0 || y_px > SOLACE_COORD_MAX_PX {
        return Err(SolaceLoweringError::CoordinateOutOfRange { x_px, y_px });
    }
    Ok((x_px as u16, y_px as u16))
}

pub fn lower_to_bounded_gui_ops(
    intents: &[SolaceActionIntent],
) -> Result<Vec<BoundedGuiOp>, SolaceLoweringError> {
    let mut out = Vec::new();
    for intent in intents {
        match intent {
            SolaceActionIntent::PointerMove { x_px, y_px } => {
                let (x, y) = check_coord_u16(*x_px, *y_px)?;
                let op = BoundedGuiOp::PointerMove { x_px: x, y_px: y };
                debug_assert!(op.is_valid());
                out.push(op);
            }
            SolaceActionIntent::Click { x_px, y_px, button, tap_count, .. } => {
                if !(*button >= 1 && *button <= 3) {
                    return Err(SolaceLoweringError::InvalidButton(*button));
                }
                if !(*tap_count >= 1 && *tap_count <= 3) {
                    return Err(SolaceLoweringError::InvalidTapCount(*tap_count));
                }
                let (x, y) = check_coord_u16(*x_px, *y_px)?;
                for _ in 0..*tap_count {
                    let op = BoundedGuiOp::ButtonClick { button: *button, x_px: x, y_px: y };
                    debug_assert!(op.is_valid());
                    out.push(op);
                }
            }
            SolaceActionIntent::ClickVisualPoint { x_px, y_px, button, tap_count, .. } => {
                if !(*button >= 1 && *button <= 3) {
                    return Err(SolaceLoweringError::InvalidButton(*button));
                }
                if !(*tap_count >= 1 && *tap_count <= 2) {
                    return Err(SolaceLoweringError::InvalidTapCount(*tap_count));
                }
                let (x, y) = check_coord_u16(*x_px, *y_px)?;
                for _ in 0..*tap_count {
                    let op = BoundedGuiOp::ButtonClick { button: *button, x_px: x, y_px: y };
                    debug_assert!(op.is_valid());
                    out.push(op);
                }
            }
            SolaceActionIntent::KeyTap { keycode } => {
                if !is_valid_solace_keycode(*keycode) {
                    return Err(SolaceLoweringError::ForbiddenKeycode(*keycode));
                }
                let op = BoundedGuiOp::KeyTap { keycode: *keycode };
                debug_assert!(op.is_valid());
                out.push(op);
            }
            SolaceActionIntent::ReleaseAll => out.push(BoundedGuiOp::ReleaseAll),
            SolaceActionIntent::Annotate { .. }
            | SolaceActionIntent::ClearOverlay
            | SolaceActionIntent::Drag { .. }
            | SolaceActionIntent::KeyCombo { .. }
            | SolaceActionIntent::TypeText { .. }
            | SolaceActionIntent::Scroll { .. }
            | SolaceActionIntent::Rollback { .. }
            | SolaceActionIntent::SemanticAtspiAct { .. }
            | SolaceActionIntent::PathStroke { .. }
            | SolaceActionIntent::KeyHold { .. }
            | SolaceActionIntent::WindowManage { .. }
            | SolaceActionIntent::PasswordHandoff { .. } => {}
        }
        if out.len() > SOLACE_MAX_BOUNDED_OPS {
            return Err(SolaceLoweringError::OpCeilingExceeded {
                count: out.len(),
                max: SOLACE_MAX_BOUNDED_OPS,
            });
        }
    }
    Ok(out)
}

pub fn lower_to_desktop_client_ops(
    intents: &[SolaceActionIntent],
) -> Result<Vec<SolaceDesktopExecOp>, SolaceLoweringError> {
    let mut out = Vec::new();
    for intent in intents {
        match intent {
            SolaceActionIntent::PointerMove { x_px, y_px } => {
                let (x, y) = check_coord_u16(*x_px, *y_px)?;
                out.push(SolaceDesktopExecOp::Spinal(BoundedGuiOp::PointerMove { x_px: x, y_px: y }));
            }
            SolaceActionIntent::Click { x_px, y_px, button, tap_count, .. } => {
                if !(*button >= 1 && *button <= 3) {
                    return Err(SolaceLoweringError::InvalidButton(*button));
                }
                if !(*tap_count >= 1 && *tap_count <= 3) {
                    return Err(SolaceLoweringError::InvalidTapCount(*tap_count));
                }
                let (x, y) = check_coord_u16(*x_px, *y_px)?;
                for _ in 0..*tap_count {
                    out.push(SolaceDesktopExecOp::Spinal(BoundedGuiOp::ButtonClick {
                        button: *button,
                        x_px: x,
                        y_px: y,
                    }));
                }
            }
            SolaceActionIntent::ClickVisualPoint { x_px, y_px, button, tap_count, .. } => {
                if !(*button >= 1 && *button <= 3) {
                    return Err(SolaceLoweringError::InvalidButton(*button));
                }
                if !(*tap_count >= 1 && *tap_count <= 2) {
                    return Err(SolaceLoweringError::InvalidTapCount(*tap_count));
                }
                let (x, y) = check_coord_u16(*x_px, *y_px)?;
                for _ in 0..*tap_count {
                    out.push(SolaceDesktopExecOp::Spinal(BoundedGuiOp::ButtonClick {
                        button: *button,
                        x_px: x,
                        y_px: y,
                    }));
                }
            }
            SolaceActionIntent::Drag {
                start_x_px,
                start_y_px,
                end_x_px,
                end_y_px,
                button,
            } => {
                if !(*button >= 1 && *button <= 3) {
                    return Err(SolaceLoweringError::InvalidButton(*button));
                }
                let (sx, sy) = check_coord_u16(*start_x_px, *start_y_px)?;
                let (ex, ey) = check_coord_u16(*end_x_px, *end_y_px)?;
                out.push(SolaceDesktopExecOp::Drag {
                    start_x_px: sx,
                    start_y_px: sy,
                    end_x_px: ex,
                    end_y_px: ey,
                    button: *button,
                });
            }
            SolaceActionIntent::KeyTap { keycode } => {
                if !is_valid_solace_keycode(*keycode) {
                    return Err(SolaceLoweringError::ForbiddenKeycode(*keycode));
                }
                out.push(SolaceDesktopExecOp::Spinal(BoundedGuiOp::KeyTap { keycode: *keycode }));
            }
            SolaceActionIntent::KeyCombo { modifiers, keycode } => {
                validate_key_combo(modifiers, *keycode)?;
                out.push(SolaceDesktopExecOp::KeyCombo {
                    modifiers: modifiers.clone(),
                    keycode: *keycode,
                });
            }
            SolaceActionIntent::TypeText { mark_id, text_utf8, password_field } => {
                let chars = text_utf8.chars().count();
                if chars > SOLACE_MAX_TYPE_TEXT_CHARS {
                    return Err(SolaceLoweringError::TextTooLong {
                        chars,
                        max: SOLACE_MAX_TYPE_TEXT_CHARS,
                    });
                }
                out.push(SolaceDesktopExecOp::TypeText {
                    mark_id: *mark_id,
                    text_utf8: text_utf8.clone(),
                    password_field: *password_field,
                });
            }
            SolaceActionIntent::Scroll { x_px, y_px, delta_x, delta_y } => {
                let (x, y) = check_coord_u16(*x_px, *y_px)?;
                if delta_x.abs() > SOLACE_MAX_SCROLL_DELTA || delta_y.abs() > SOLACE_MAX_SCROLL_DELTA {
                    return Err(SolaceLoweringError::ScrollDeltaOutOfRange {
                        delta_x: *delta_x,
                        delta_y: *delta_y,
                    });
                }
                out.push(SolaceDesktopExecOp::Scroll {
                    x_px: x,
                    y_px: y,
                    delta_x: *delta_x as i8,
                    delta_y: *delta_y as i8,
                });
            }
            SolaceActionIntent::ReleaseAll => {
                out.push(SolaceDesktopExecOp::Spinal(BoundedGuiOp::ReleaseAll));
            }
            SolaceActionIntent::SemanticAtspiAct { mark_id, action_kind, value_utf8 } => {
                if let Some(v) = value_utf8 {
                    let chars = v.chars().count();
                    if chars > SOLACE_MAX_TYPE_TEXT_CHARS {
                        return Err(SolaceLoweringError::TextTooLong {
                            chars,
                            max: SOLACE_MAX_TYPE_TEXT_CHARS,
                        });
                    }
                }
                out.push(SolaceDesktopExecOp::SemanticAtspiAct {
                    mark_id: *mark_id,
                    action_kind: action_kind.clone(),
                    value_utf8: value_utf8.clone(),
                });
            }
            SolaceActionIntent::PathStroke { points_px, button, duration_ms } => {
                if !(*button >= 1 && *button <= 3) {
                    return Err(SolaceLoweringError::InvalidButton(*button));
                }
                if points_px.len() < 2 || points_px.len() > SOLACE_MAX_PATH_STROKE_POINTS {
                    return Err(SolaceLoweringError::OpCeilingExceeded {
                        count: points_px.len(),
                        max: SOLACE_MAX_PATH_STROKE_POINTS,
                    });
                }
                if *duration_ms > SOLACE_MAX_KEY_HOLD_MS {
                    return Err(SolaceLoweringError::ForbiddenKeyCombo(format!(
                        "PathStroke duration_ms {duration_ms} exceeds {SOLACE_MAX_KEY_HOLD_MS} ms"
                    )));
                }
                let mut pts = Vec::with_capacity(points_px.len());
                for &[x, y] in points_px {
                    let (ux, uy) = check_coord_u16(x, y)?;
                    pts.push([ux, uy]);
                }
                out.push(SolaceDesktopExecOp::PathStroke {
                    points_px: pts,
                    button: *button,
                    duration_ms: *duration_ms,
                });
            }
            SolaceActionIntent::KeyHold { keycode, duration_ms } => {
                if !is_valid_solace_keycode(*keycode) {
                    return Err(SolaceLoweringError::ForbiddenKeycode(*keycode));
                }
                if *duration_ms == 0 || *duration_ms > SOLACE_MAX_KEY_HOLD_MS {
                    return Err(SolaceLoweringError::ForbiddenKeyCombo(format!(
                        "KeyHold duration_ms {duration_ms} outside 1..={SOLACE_MAX_KEY_HOLD_MS}"
                    )));
                }
                out.push(SolaceDesktopExecOp::KeyHold {
                    keycode: *keycode,
                    duration_ms: *duration_ms,
                });
            }
            SolaceActionIntent::WindowManage { op, rect_px } => {
                if !matches!(
                    op.as_str(),
                    "tile_left" | "tile_right" | "maximize" | "minimize" | "restore" | "move_resize"
                ) {
                    return Err(SolaceLoweringError::ForbiddenKeyCombo(format!(
                        "invalid WindowManage op '{op}'"
                    )));
                }
                out.push(SolaceDesktopExecOp::WindowManage {
                    op: op.clone(),
                    rect_px: *rect_px,
                });
            }
            SolaceActionIntent::PasswordHandoff { mark_id, prompt_ko } => {
                out.push(SolaceDesktopExecOp::PasswordHandoff {
                    mark_id: *mark_id,
                    prompt_ko: prompt_ko.clone(),
                });
            }
            SolaceActionIntent::Annotate { .. }
            | SolaceActionIntent::ClearOverlay
            | SolaceActionIntent::Rollback { .. } => {}
        }
        if out.len() > SOLACE_MAX_BOUNDED_OPS {
            return Err(SolaceLoweringError::OpCeilingExceeded {
                count: out.len(),
                max: SOLACE_MAX_BOUNDED_OPS,
            });
        }
    }
    Ok(out)
}
