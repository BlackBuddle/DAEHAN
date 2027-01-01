// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Fail-closed Solace action plan compiler enforcing `GuideOnly` hard actuation blocking,
//! multi-monitor union coordinate validation, self-window exclusion, sensitive escalation,
//! and canonical `plan_sha256` digests (`#![forbid(unsafe_code)]`, `0` external crates).

use super::contract::{
    MonitorRect, SolaceActionIntent, SolaceActionPlan, SolaceElementRef, SolaceMode,
    SolaceOverlayOp, SolacePlanRequest, SolaceRiskTier,
};
use daehan_contract::GuardMode;
use super::goal_hijack::evaluate_with_mode;
use super::lowering::{
    find_element_by_mark, is_valid_solace_keycode, lower_to_bounded_gui_ops,
    lower_to_desktop_client_ops, validate_key_combo,
};
use super::prompt_plan::{clamp_to_monitor_union, point_in_monitor_union, point_in_rect};

fn intent_is_actuation(intent: &SolaceActionIntent) -> bool {
    matches!(
        intent,
        SolaceActionIntent::PointerMove { .. }
            | SolaceActionIntent::Click { .. }
            | SolaceActionIntent::ClickVisualPoint { .. }
            | SolaceActionIntent::Drag { .. }
            | SolaceActionIntent::KeyTap { .. }
            | SolaceActionIntent::KeyCombo { .. }
            | SolaceActionIntent::TypeText { .. }
            | SolaceActionIntent::Scroll { .. }
            | SolaceActionIntent::ReleaseAll
            | SolaceActionIntent::SemanticAtspiAct { .. }
            | SolaceActionIntent::PathStroke { .. }
            | SolaceActionIntent::KeyHold { .. }
            | SolaceActionIntent::WindowManage { .. }
    )
}

fn find_element_covering_point(
    elements: &[SolaceElementRef],
    x_px: i32,
    y_px: i32,
) -> Option<&SolaceElementRef> {
    elements.iter().find(|e| point_in_rect(e.bounds, x_px, y_px))
}

fn clamp_overlay_bounds(monitors: &[MonitorRect], bounds: [i32; 4]) -> [i32; 4] {
    let [x, y, w, h] = bounds;
    let (cw, ch) = (w.max(24), h.max(24));
    let (cx, cy) = (x.saturating_add(cw / 2), y.saturating_add(ch / 2));
    if let Some((px, py, _)) = clamp_to_monitor_union(monitors, cx, cy) {
        [i32::from(px) - cw / 2, i32::from(py) - ch / 2, cw, ch]
    } else {
        [x, y, cw, ch]
    }
}

#[must_use]
pub fn compile_solace_action_plan(
    plan_id: impl Into<String>,
    req: &SolacePlanRequest,
    ranked_elements: &[SolaceElementRef],
    assistant_message_ko: String,
    intents: Vec<SolaceActionIntent>,
) -> SolaceActionPlan {
    compile_solace_action_plan_with_tier(
        plan_id,
        req,
        ranked_elements,
        assistant_message_ko,
        intents,
        "L2_Multimodal",
    )
}

#[must_use]
pub fn compile_solace_action_plan_with_tier(
    plan_id: impl Into<String>,
    req: &SolacePlanRequest,
    ranked_elements: &[SolaceElementRef],
    assistant_message_ko: String,
    intents: Vec<SolaceActionIntent>,
    decision_tier: &str,
) -> SolaceActionPlan {
    compile_solace_action_plan_with_guard_mode(
        plan_id,
        req,
        ranked_elements,
        assistant_message_ko,
        intents,
        decision_tier,
        GuardMode::Enforce,
    )
}

#[must_use]
pub fn compile_solace_action_plan_with_guard_mode(
    plan_id: impl Into<String>,
    req: &SolacePlanRequest,
    ranked_elements: &[SolaceElementRef],
    assistant_message_ko: String,
    intents: Vec<SolaceActionIntent>,
    decision_tier: &str,
    guard_mode: GuardMode,
) -> SolaceActionPlan {
    let plan_id = plan_id.into();
    let hijack = evaluate_with_mode(
        guard_mode,
        &req.goal,
        &intents,
        ranked_elements,
        &req.elements,
        req.solace_window_bounds,
    );
    let tainted_context = hijack.injection_detected || hijack.hijacked;
    let intents = hijack.sanitized_intents;

    if req.mode == SolaceMode::GuideOnly {
        let mut overlay_ops = Vec::new();
        let mut step_ord: u8 = 0;
        for intent in &intents {
            match intent {
                SolaceActionIntent::ClearOverlay => overlay_ops.push(SolaceOverlayOp::ClearAll),
                SolaceActionIntent::Annotate { mark_id, bounds, caption } => {
                    step_ord = step_ord.saturating_add(1);
                    overlay_ops.push(SolaceOverlayOp::Spotlight {
                        mark_id: *mark_id,
                        bounds: clamp_overlay_bounds(&req.monitors, *bounds),
                        caption: caption.clone(),
                        step_ordinal: step_ord,
                    });
                }
                SolaceActionIntent::Click { mark_id, x_px, y_px, .. } => {
                    step_ord = step_ord.saturating_add(1);
                    let raw_bounds = mark_id
                        .and_then(|id| find_element_by_mark(ranked_elements, id))
                        .map_or([x_px - 24, y_px - 24, 48, 48], |e| e.bounds);
                    overlay_ops.push(SolaceOverlayOp::Spotlight {
                        mark_id: *mark_id,
                        bounds: clamp_overlay_bounds(&req.monitors, raw_bounds),
                        caption: "안내 모드: 여기를 직접 클릭해 주세요".to_owned(),
                        step_ordinal: step_ord,
                    });
                }
                SolaceActionIntent::ClickVisualPoint { x_px, y_px, label, .. } => {
                    if point_in_monitor_union(&req.monitors, *x_px, *y_px)
                        && !req.solace_window_bounds.is_some_and(|sw| point_in_rect(sw, *x_px, *y_px))
                    {
                        step_ord = step_ord.saturating_add(1);
                        let caption = if label.is_empty() {
                            "안내 모드: 표시된 위치를 직접 클릭해 주세요".to_owned()
                        } else {
                            format!("안내 모드: '{label}' 위치를 직접 클릭해 주세요")
                        };
                        overlay_ops.push(SolaceOverlayOp::Spotlight {
                            mark_id: None,
                            bounds: clamp_overlay_bounds(&req.monitors, [x_px - 24, y_px - 24, 48, 48]),
                            caption,
                            step_ordinal: step_ord,
                        });
                        overlay_ops.push(SolaceOverlayOp::CursorEvent {
                            actor_id: None,
                            kind: "reticle".to_owned(),
                            coord: Some([*x_px, *y_px]),
                            bounds: Some([x_px - 24, y_px - 24, 48, 48]),
                            label: if label.is_empty() { None } else { Some(label.clone()) },
                            password: false,
                        });
                    }
                }
                SolaceActionIntent::PointerMove { x_px, y_px }
                | SolaceActionIntent::Scroll { x_px, y_px, .. } => {
                    step_ord = step_ord.saturating_add(1);
                    overlay_ops.push(SolaceOverlayOp::Spotlight {
                        mark_id: None,
                        bounds: clamp_overlay_bounds(&req.monitors, [x_px - 24, y_px - 24, 48, 48]),
                        caption: "안내 모드: 이 영역을 확인해 주세요".to_owned(),
                        step_ordinal: step_ord,
                    });
                }
                SolaceActionIntent::Drag { start_x_px, start_y_px, end_x_px, end_y_px, .. } => {
                    let from_clamped = clamp_to_monitor_union(&req.monitors, *start_x_px, *start_y_px)
                        .map_or([*start_x_px, *start_y_px], |(x, y, _)| [i32::from(x), i32::from(y)]);
                    let to_clamped = clamp_to_monitor_union(&req.monitors, *end_x_px, *end_y_px)
                        .map_or([*end_x_px, *end_y_px], |(x, y, _)| [i32::from(x), i32::from(y)]);
                    overlay_ops.push(SolaceOverlayOp::Arrow {
                        from_px: from_clamped,
                        to_px: to_clamped,
                        label: Some("안내 모드: 드래그 방향".to_owned()),
                    });
                }
                SolaceActionIntent::TypeText { mark_id, .. } => {
                    step_ord = step_ord.saturating_add(1);
                    let raw_bounds = mark_id
                        .and_then(|id| find_element_by_mark(ranked_elements, id))
                        .map_or([40, 40, 120, 40], |e| e.bounds);
                    overlay_ops.push(SolaceOverlayOp::Spotlight {
                        mark_id: *mark_id,
                        bounds: clamp_overlay_bounds(&req.monitors, raw_bounds),
                        caption: "안내 모드: 이 입력란에 직접 입력해 주세요".to_owned(),
                        step_ordinal: step_ord,
                    });
                }
                SolaceActionIntent::KeyTap { .. }
                | SolaceActionIntent::KeyCombo { .. }
                | SolaceActionIntent::KeyHold { .. } => {
                    step_ord = step_ord.saturating_add(1);
                    let fallback = ranked_elements.first().map_or([40, 40, 120, 40], |e| e.bounds);
                    overlay_ops.push(SolaceOverlayOp::Spotlight {
                        mark_id: None,
                        bounds: clamp_overlay_bounds(&req.monitors, fallback),
                        caption: "안내 모드: 키보드 단축키를 직접 입력해 주세요".to_owned(),
                        step_ordinal: step_ord,
                    });
                }
                SolaceActionIntent::SemanticAtspiAct { mark_id, .. } => {
                    step_ord = step_ord.saturating_add(1);
                    let raw_bounds = find_element_by_mark(ranked_elements, *mark_id)
                        .map_or([40, 40, 120, 40], |e| e.bounds);
                    overlay_ops.push(SolaceOverlayOp::Spotlight {
                        mark_id: Some(*mark_id),
                        bounds: clamp_overlay_bounds(&req.monitors, raw_bounds),
                        caption: "안내 모드: 이 UI 요소를 직접 실행해 주세요".to_owned(),
                        step_ordinal: step_ord,
                    });
                }
                SolaceActionIntent::PathStroke { points_px, .. } => {
                    if let (Some(&first), Some(&last)) = (points_px.first(), points_px.last()) {
                        overlay_ops.push(SolaceOverlayOp::Arrow {
                            from_px: first,
                            to_px: last,
                            label: Some("안내 모드: 경로 이동".to_owned()),
                        });
                    }
                }
                SolaceActionIntent::WindowManage { op, .. } => {
                    step_ord = step_ord.saturating_add(1);
                    overlay_ops.push(SolaceOverlayOp::Spotlight {
                        mark_id: None,
                        bounds: clamp_overlay_bounds(&req.monitors, [40, 40, 160, 48]),
                        caption: format!("안내 모드: 창 조작({op})을 직접 실행해 주세요"),
                        step_ordinal: step_ord,
                    });
                }
                SolaceActionIntent::PasswordHandoff { mark_id, prompt_ko } => {
                    step_ord = step_ord.saturating_add(1);
                    let raw_bounds = mark_id
                        .and_then(|id| find_element_by_mark(ranked_elements, id))
                        .map_or([40, 40, 160, 40], |e| e.bounds);
                    overlay_ops.push(SolaceOverlayOp::Spotlight {
                        mark_id: *mark_id,
                        bounds: clamp_overlay_bounds(&req.monitors, raw_bounds),
                        caption: prompt_ko.clone(),
                        step_ordinal: step_ord,
                    });
                }
                SolaceActionIntent::ReleaseAll | SolaceActionIntent::Rollback { .. } => {}
            }
        }
        let plan_sha256 =
            SolaceActionPlan::compute_plan_sha256(&req.session_id, req.mode, &intents, &[], &[]);
        return SolaceActionPlan {
            plan_id,
            session_id: req.session_id.clone(),
            mode: req.mode,
            motion_profile: req.motion_profile,
            risk_tier: SolaceRiskTier::ReadOnly,
            requires_approval: false,
            tainted_context,
            decision_tier: decision_tier.to_owned(),
            goal_hijack_flagged: hijack.hijacked,
            password_handoff_required: hijack.password_handoff_required,
            spoken_challenge_code: None,
            assistant_message_ko,
            intents,
            overlay_ops,
            bounded_gui_ops: Vec::new(),
            desktop_exec_ops: Vec::new(),
            plan_sha256,
        };
    }

    let mut blocked_reason: Option<String> = hijack.hard_blocked_reason;
    let mut sensitive = hijack.requires_approval;
    let mut has_actuation = false;
    let mut overlay_ops = Vec::new();
    let mut step_ord: u8 = 0;

    if blocked_reason.is_none() {
        for intent in &intents {
            if intent_is_actuation(intent) {
                has_actuation = true;
            }
            match intent {
                SolaceActionIntent::ClearOverlay => overlay_ops.push(SolaceOverlayOp::ClearAll),
                SolaceActionIntent::Annotate { mark_id, bounds, caption } => {
                    step_ord = step_ord.saturating_add(1);
                    overlay_ops.push(SolaceOverlayOp::Spotlight {
                        mark_id: *mark_id,
                        bounds: clamp_overlay_bounds(&req.monitors, *bounds),
                        caption: caption.clone(),
                        step_ordinal: step_ord,
                    });
                }
                SolaceActionIntent::PointerMove { x_px, y_px } => {
                    if !point_in_monitor_union(&req.monitors, *x_px, *y_px) {
                        blocked_reason = Some(format!(
                            "PointerMove ({x_px}, {y_px}) outside active monitor union"
                        ));
                        break;
                    }
                    if req.solace_window_bounds.is_some_and(|sw| point_in_rect(sw, *x_px, *y_px)) {
                        blocked_reason = Some("PointerMove inside Solace own window blocked".to_owned());
                        break;
                    }
                    overlay_ops.push(SolaceOverlayOp::CursorEvent {
                        actor_id: None, kind: "move".to_owned(), coord: Some([*x_px, *y_px]),
                        bounds: None, label: None, password: false,
                    });
                }
                SolaceActionIntent::Click { mark_id, x_px, y_px, .. } => {
                    if !point_in_monitor_union(&req.monitors, *x_px, *y_px) {
                        blocked_reason = Some(format!(
                            "Click ({x_px}, {y_px}) outside active monitor union (dead-zone/off-screen rejected)"
                        ));
                        break;
                    }
                    if req.solace_window_bounds.is_some_and(|sw| point_in_rect(sw, *x_px, *y_px)) {
                        blocked_reason = Some("Click targeting Solace own window blocked".to_owned());
                        break;
                    }
                    let target_el = mark_id
                        .and_then(|id| find_element_by_mark(ranked_elements, id))
                        .or_else(|| find_element_covering_point(ranked_elements, *x_px, *y_px));
                    let is_pw = target_el.is_some_and(|e| e.is_password);
                    overlay_ops.push(SolaceOverlayOp::CursorEvent {
                        actor_id: None,
                        kind: "click".to_owned(),
                        coord: Some([*x_px, *y_px]),
                        bounds: target_el.map(|e| e.bounds),
                        label: if is_pw { None } else { target_el.map(|e| e.label.clone()) },
                        password: is_pw,
                    });
                }
                SolaceActionIntent::ClickVisualPoint { x_px, y_px, label, .. } => {
                    if !point_in_monitor_union(&req.monitors, *x_px, *y_px) {
                        blocked_reason = Some(format!(
                            "ClickVisualPoint ({x_px}, {y_px}) outside active monitor union (dead-zone/off-screen rejected)"
                        ));
                        break;
                    }
                    if req.solace_window_bounds.is_some_and(|sw| point_in_rect(sw, *x_px, *y_px)) {
                        blocked_reason =
                            Some("ClickVisualPoint targeting Solace own window blocked".to_owned());
                        break;
                    }
                    let target_el = find_element_covering_point(ranked_elements, *x_px, *y_px);
                    let is_pw = target_el.is_some_and(|e| e.is_password);
                    let wire_label = if is_pw {
                        None
                    } else if !label.is_empty() {
                        Some(label.clone())
                    } else {
                        target_el.map(|e| e.label.clone())
                    };
                    overlay_ops.push(SolaceOverlayOp::CursorEvent {
                        actor_id: None,
                        kind: "click".to_owned(),
                        coord: Some([*x_px, *y_px]),
                        bounds: target_el.map(|e| e.bounds),
                        label: wire_label,
                        password: is_pw,
                    });
                }
                SolaceActionIntent::Drag { start_x_px, start_y_px, end_x_px, end_y_px, .. } => {
                    if !point_in_monitor_union(&req.monitors, *start_x_px, *start_y_px)
                        || !point_in_monitor_union(&req.monitors, *end_x_px, *end_y_px)
                    {
                        blocked_reason = Some("Drag start/end outside active monitor union".to_owned());
                        break;
                    }
                    if req.solace_window_bounds.is_some_and(|sw| {
                        point_in_rect(sw, *start_x_px, *start_y_px)
                            || point_in_rect(sw, *end_x_px, *end_y_px)
                    }) {
                        blocked_reason = Some("Drag targeting Solace own window blocked".to_owned());
                        break;
                    }
                    overlay_ops.push(SolaceOverlayOp::Arrow {
                        from_px: [*start_x_px, *start_y_px],
                        to_px: [*end_x_px, *end_y_px],
                        label: Some("드래그".to_owned()),
                    });
                }
                SolaceActionIntent::KeyTap { keycode } | SolaceActionIntent::KeyHold { keycode, .. } => {
                    if !is_valid_solace_keycode(*keycode) {
                        blocked_reason = Some(format!("Forbidden Linux keycode {keycode}"));
                        break;
                    }
                }
                SolaceActionIntent::KeyCombo { modifiers, keycode } => {
                    if let Err(err) = validate_key_combo(modifiers, *keycode) {
                        blocked_reason = Some(err.to_string());
                        break;
                    }
                }
                SolaceActionIntent::TypeText { mark_id, password_field, .. } => {
                    let target_el = mark_id.and_then(|id| find_element_by_mark(ranked_elements, id));
                    overlay_ops.push(SolaceOverlayOp::CursorEvent {
                        actor_id: None,
                        kind: "typing".to_owned(),
                        coord: target_el
                            .map(|e| [e.bounds[0] + e.bounds[2] / 2, e.bounds[1] + e.bounds[3] / 2]),
                        bounds: target_el.map(|e| e.bounds),
                        label: None,
                        password: *password_field,
                    });
                }
                SolaceActionIntent::Scroll { x_px, y_px, .. } => {
                    if !point_in_monitor_union(&req.monitors, *x_px, *y_px) {
                        blocked_reason = Some(format!(
                            "Scroll ({x_px}, {y_px}) outside active monitor union"
                        ));
                        break;
                    }
                    if req.solace_window_bounds.is_some_and(|sw| point_in_rect(sw, *x_px, *y_px)) {
                        blocked_reason = Some("Scroll targeting Solace own window blocked".to_owned());
                        break;
                    }
                }
                SolaceActionIntent::SemanticAtspiAct { mark_id, .. } => {
                    if let Some(el) = find_element_by_mark(ranked_elements, *mark_id) {
                        let cx = el.bounds[0].saturating_add(el.bounds[2] / 2);
                        let cy = el.bounds[1].saturating_add(el.bounds[3] / 2);
                        overlay_ops.push(SolaceOverlayOp::CursorEvent {
                            actor_id: None,
                            kind: "click".to_owned(),
                            coord: Some([cx, cy]),
                            bounds: Some(el.bounds),
                            label: if el.is_password { None } else { Some(el.label.clone()) },
                            password: el.is_password,
                        });
                    }
                }
                SolaceActionIntent::PathStroke { points_px, .. } => {
                    for &[px, py] in points_px {
                        if !point_in_monitor_union(&req.monitors, px, py) {
                            blocked_reason = Some("PathStroke point outside active monitor union".to_owned());
                            break;
                        }
                        if req.solace_window_bounds.is_some_and(|sw| point_in_rect(sw, px, py)) {
                            blocked_reason = Some("PathStroke targeting Solace own window blocked".to_owned());
                            break;
                        }
                    }
                    if blocked_reason.is_some() {
                        break;
                    }
                }
                SolaceActionIntent::WindowManage { .. } | SolaceActionIntent::ReleaseAll => {}
                SolaceActionIntent::PasswordHandoff { mark_id, .. } => {
                    let target_el = mark_id.and_then(|id| find_element_by_mark(ranked_elements, id));
                    overlay_ops.push(SolaceOverlayOp::CursorEvent {
                        actor_id: None,
                        kind: "typing".to_owned(),
                        coord: target_el
                            .map(|e| [e.bounds[0] + e.bounds[2] / 2, e.bounds[1] + e.bounds[3] / 2]),
                        bounds: target_el.map(|e| e.bounds),
                        label: None,
                        password: true,
                    });
                }
                SolaceActionIntent::Rollback { .. } => sensitive = true,
            }
        }
    }

    let lowered_spinal = if blocked_reason.is_none() {
        match lower_to_bounded_gui_ops(&intents) {
            Ok(ops) => ops,
            Err(err) => {
                blocked_reason = Some(err.to_string());
                Vec::new()
            }
        }
    } else {
        Vec::new()
    };
    let lowered_desktop = if blocked_reason.is_none() {
        match lower_to_desktop_client_ops(&intents) {
            Ok(ops) => ops,
            Err(err) => {
                blocked_reason = Some(err.to_string());
                Vec::new()
            }
        }
    } else {
        Vec::new()
    };

    if let Some(reason) = blocked_reason {
        let msg = if assistant_message_ko.trim().is_empty() {
            format!("안전 정책에 의해 조작이 차단되었습니다: {reason}")
        } else {
            format!("{assistant_message_ko} (차단됨: {reason})")
        };
        let plan_sha256 =
            SolaceActionPlan::compute_plan_sha256(&req.session_id, req.mode, &intents, &[], &[]);
        return SolaceActionPlan {
            plan_id,
            session_id: req.session_id.clone(),
            mode: req.mode,
            motion_profile: req.motion_profile,
            risk_tier: SolaceRiskTier::Blocked,
            requires_approval: false,
            tainted_context,
            decision_tier: decision_tier.to_owned(),
            goal_hijack_flagged: hijack.hijacked,
            password_handoff_required: hijack.password_handoff_required,
            spoken_challenge_code: None,
            assistant_message_ko: msg,
            intents,
            overlay_ops: Vec::new(),
            bounded_gui_ops: Vec::new(),
            desktop_exec_ops: Vec::new(),
            plan_sha256,
        };
    }

    let risk_tier = if !has_actuation {
        SolaceRiskTier::ReadOnly
    } else if sensitive {
        SolaceRiskTier::SensitiveRequiresApproval
    } else {
        SolaceRiskTier::LowGui
    };
    let requires_approval = match req.mode {
        SolaceMode::GuideOnly => false,
        SolaceMode::CoPilot => has_actuation,
        SolaceMode::Autonomous => has_actuation && (hijack.requires_approval || sensitive),
    };
    let plan_sha256 = SolaceActionPlan::compute_plan_sha256(
        &req.session_id,
        req.mode,
        &intents,
        &lowered_spinal,
        &lowered_desktop,
    );

    SolaceActionPlan {
        plan_id,
        session_id: req.session_id.clone(),
        mode: req.mode,
        motion_profile: req.motion_profile,
        risk_tier,
        requires_approval,
        tainted_context,
        decision_tier: decision_tier.to_owned(),
        goal_hijack_flagged: hijack.hijacked,
        password_handoff_required: hijack.password_handoff_required,
        spoken_challenge_code: None,
        assistant_message_ko,
        intents,
        overlay_ops,
        bounded_gui_ops: lowered_spinal,
        desktop_exec_ops: lowered_desktop,
        plan_sha256,
    }
}
