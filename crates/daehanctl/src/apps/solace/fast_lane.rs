// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `L0` Zero-LLM Fast Lane (`0` LLM tokens) for `DAEHAN Solace v3.7`:
//! - Instant KO/EN scroll commands + 30s followup (`조금 더`, `더 내려`, `scroll more`, `again`)
//! - Instant KO/EN keyboard shortcuts & window tiling (`WindowManage`)
//! - True OS cursor-speech deixis (`여기 눌러`, `이거 열어`, `click here`, `right click here`)
//! - Strict unique `ExactLabel` AT-SPI matcher (rejects ties fail-closed)
//! (`#![forbid(unsafe_code)]`, `0` external crates, depends only on `super::contract`).

use super::contract::{
    MonitorRect, SolaceActionIntent, SolaceElementRef, SolacePlanRequest, SOLACE_COORD_MAX_PX,
};

/// TTL for scroll followup phrases (`조금 더`, `scroll more`, `again`).
pub const FAST_LANE_FOLLOWUP_TTL_MS: u64 = 30_000;

/// Per-bridge short-term memory enabling 30s instant scroll followups.
#[derive(Debug, Clone, Default)]
pub struct FastLaneMemory {
    pub last_scroll_delta: Option<(i16, i16)>,
    pub last_scroll_at_ms: u64,
}

/// Result produced by `L0` fast-lane matching (`0` LLM tokens consumed).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FastLaneMatch {
    pub assistant_message_ko: String,
    pub intents: Vec<SolaceActionIntent>,
    pub scroll_delta: Option<(i16, i16)>,
    pub matched_rule: &'static str,
}

#[inline]
const fn rect_contains(rect: [i32; 4], x: i32, y: i32) -> bool {
    let [rx, ry, rw, rh] = rect;
    if rw <= 0 || rh <= 0 {
        return false;
    }
    let (x0, y0) = (rx as i64, ry as i64);
    let (px, py) = (x as i64, y as i64);
    px >= x0 && px < x0 + (rw as i64) && py >= y0 && py < y0 + (rh as i64)
}

fn clamp_point_to_monitors(monitors: &[MonitorRect], x: i32, y: i32) -> Option<[i32; 2]> {
    if monitors.is_empty() {
        return None;
    }
    let mut best: Option<(i128, i32, i32)> = None;
    for m in monitors {
        if m.width == 0 || m.height == 0 {
            continue;
        }
        let (cx, cy) = m.clamp_px(x, y);
        if !(0..=SOLACE_COORD_MAX_PX).contains(&cx) || !(0..=SOLACE_COORD_MAX_PX).contains(&cy) {
            continue;
        }
        let dx = i128::from(cx) - i128::from(x);
        let dy = i128::from(cy) - i128::from(y);
        let d2 = dx * dx + dy * dy;
        if best.is_none_or(|(bd2, _, _)| d2 < bd2) {
            best = Some((d2, cx, cy));
        }
    }
    best.map(|(_, cx, cy)| [cx, cy])
}

fn default_scroll_anchor(req: &SolacePlanRequest) -> Option<[i32; 2]> {
    if let Some([cx, cy]) = req.cursor_pos_px {
        if !req.solace_window_bounds.is_some_and(|sw| rect_contains(sw, cx, cy)) {
            if let Some(pt) = clamp_point_to_monitors(&req.monitors, cx, cy) {
                if !req.solace_window_bounds.is_some_and(|sw| rect_contains(sw, pt[0], pt[1])) {
                    return Some(pt);
                }
            }
        }
    }
    let mon = req
        .monitors
        .iter()
        .find(|m| m.is_primary && m.width > 0 && m.height > 0)
        .or_else(|| req.monitors.iter().find(|m| m.width > 0 && m.height > 0))?;
    let candidates = [
        [mon.x + (mon.width as i32) / 2, mon.y + (mon.height as i32) / 2],
        [mon.x + (mon.width as i32) / 4, mon.y + (mon.height as i32) / 2],
        [mon.x + (mon.width as i32) * 3 / 4, mon.y + (mon.height as i32) / 2],
    ];
    for pt in candidates {
        if !req.solace_window_bounds.is_some_and(|sw| rect_contains(sw, pt[0], pt[1])) {
            return Some(pt);
        }
    }
    None
}

/// Normalize string to lowercase with collapsed ASCII/Unicode whitespace (`spelling` form).
#[must_use]
pub fn normalize_spelling(raw: &str) -> String {
    raw.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// Strip trailing punctuation (`.?!`) and common KO/EN UI role suffixes (`variants` form).
#[must_use]
pub fn normalize_label_variant(raw: &str) -> String {
    let mut s = normalize_spelling(raw);
    while s.ends_with(['.', '?', '!', ',', '~']) {
        s.pop();
        s = s.trim_end().to_owned();
    }
    const ROLE_SUFFIXES: &[&str] = &[
        "버튼", "탭", "메뉴", "링크", "입력창", "체크박스",
        "button", "tab", "menu", "link", "field", "checkbox",
    ];
    let mut changed = true;
    while changed {
        changed = false;
        for &suf in ROLE_SUFFIXES {
            if let Some(stem) = s.strip_suffix(suf) {
                let trimmed = stem.trim();
                if !trimmed.is_empty() {
                    s = trimmed.to_owned();
                    changed = true;
                    break;
                }
            }
        }
    }
    s
}

fn strip_polite_ko_tail(s: &str) -> String {
    let mut out = normalize_spelling(s);
    while out.ends_with(['.', '?', '!', ',', '~']) {
        out.pop();
        out = out.trim_end().to_owned();
    }
    for tail in ["해 주세요", "해주세요", "해 줘", "해줘", "해", "please"] {
        if let Some(stem) = out.strip_suffix(tail) {
            let t = stem.trim();
            if !t.is_empty() {
                out = t.to_owned();
                break;
            }
        }
    }
    out
}

fn strip_click_goal_affixes(goal: &str) -> String {
    let mut s = normalize_spelling(goal);
    while s.ends_with(['.', '?', '!', ',', '~']) {
        s.pop();
        s = s.trim_end().to_owned();
    }
    for pref in ["click on ", "click ", "press ", "open ", "select ", "tap "] {
        if let Some(rest) = s.strip_prefix(pref) {
            s = rest.trim().to_owned();
            break;
        }
    }
    if let Some(rest) = s.strip_prefix("the ") {
        s = rest.trim().to_owned();
    }
    for suf in [
        "눌러 주세요", "눌러주세요", "눌러 줘", "눌러줘", "눌러",
        "클릭해 주세요", "클릭해주세요", "클릭해 줘", "클릭해줘", "클릭해", "클릭",
        "열어 주세요", "열어주세요", "열어 줘", "열어줘", "열어",
        "선택해 주세요", "선택해주세요", "선택해 줘", "선택해줘", "선택해", "선택",
    ] {
        if let Some(stem) = s.strip_suffix(suf) {
            let t = stem.trim();
            if !t.is_empty() {
                s = t.to_owned();
                break;
            }
        }
    }
    normalize_label_variant(&s)
}

fn contains_complex_or_non_click_cue(goal_lc: &str) -> bool {
    const BLOCKED_CUES: &[&str] = &[
        "입력", "쓰기", "적어", "타이핑", "드래그", "끌어", "안내", "위치", "설명", "및",
        "그리고", "다음에", "type ", "write ", "enter text", "drag ", "explain", " and ", " then ",
    ];
    BLOCKED_CUES.iter().any(|c| goal_lc.contains(c))
}

fn try_match_scroll(
    cmd: &str,
    req: &SolacePlanRequest,
    memory: &FastLaneMemory,
    now_ms: u64,
) -> Option<FastLaneMatch> {
    let within_ttl = memory.last_scroll_delta.is_some()
        && now_ms.saturating_sub(memory.last_scroll_at_ms) <= FAST_LANE_FOLLOWUP_TTL_MS;

    let (dx, dy, msg, rule) = if within_ttl {
        match cmd {
            "조금 더" | "계속" | "a little more" | "scroll more" | "again" | "more" => {
                let (lx, ly) = memory.last_scroll_delta?;
                (lx, ly, "이전 방향으로 조금 더 스크롤합니다.", "scroll_followup")
            }
            "더 내려" | "조금 더 내려" | "scroll down more" => {
                (0, -4, "아래로 조금 더 스크롤합니다.", "scroll_followup_down")
            }
            "더 올려" | "조금 더 올려" | "scroll up more" => {
                (0, 4, "위로 조금 더 스크롤합니다.", "scroll_followup_up")
            }
            _ => match_direct_scroll(cmd)?,
        }
    } else {
        match_direct_scroll(cmd)?
    };

    let [x_px, y_px] = default_scroll_anchor(req)?;
    Some(FastLaneMatch {
        assistant_message_ko: msg.to_owned(),
        intents: vec![SolaceActionIntent::Scroll {
            x_px,
            y_px,
            delta_x: dx,
            delta_y: dy,
        }],
        scroll_delta: Some((dx, dy)),
        matched_rule: rule,
    })
}

fn match_direct_scroll(cmd: &str) -> Option<(i16, i16, &'static str, &'static str)> {
    match cmd {
        "위로 스크롤" | "스크롤 위로" | "위로 올려" | "scroll up" | "page up" => {
            Some((0, 5, "화면을 위로 스크롤합니다.", "scroll_up"))
        }
        "아래로 스크롤" | "스크롤 아래로" | "아래로 내려" | "scroll down" | "page down" => {
            Some((0, -5, "화면을 아래로 스크롤합니다.", "scroll_down"))
        }
        "왼쪽으로 스크롤" | "왼쪽 스크롤" | "scroll left" => {
            Some((-5, 0, "화면을 왼쪽으로 스크롤합니다.", "scroll_left"))
        }
        "오른쪽으로 스크롤" | "오른쪽 스크롤" | "scroll right" => {
            Some((5, 0, "화면을 오른쪽으로 스크롤합니다.", "scroll_right"))
        }
        _ => None,
    }
}

fn try_match_shortcut_or_window(cmd: &str) -> Option<FastLaneMatch> {
    // Linux evdev keycodes: Ctrl=29, Shift=42, Alt=56, C=46, V=47, Z=44, S=31, T=20, W=17, Tab=15, Left=105, Right=106
    let combo = |m: &[u16], k: u16| SolaceActionIntent::KeyCombo { modifiers: m.to_vec(), keycode: k };
    let win = |op: &str| SolaceActionIntent::WindowManage { op: op.to_owned(), rect_px: None };
    let (intent, msg, rule) = match cmd {
        "복사" | "copy" => (combo(&[29], 46), "선택 항목을 복사합니다 (Ctrl+C).", "shortcut_copy"),
        "붙여넣기" | "붙여넣어" | "paste" => (combo(&[29], 47), "클립보드 내용을 붙여넣습니다 (Ctrl+V).", "shortcut_paste"),
        "실행 취소" | "되돌리기" | "undo" => (combo(&[29], 44), "방금 작업을 실행 취소합니다 (Ctrl+Z).", "shortcut_undo"),
        "다시 실행" | "redo" => (combo(&[29, 42], 44), "작업을 다시 실행합니다 (Ctrl+Shift+Z).", "shortcut_redo"),
        "저장" | "save" => (combo(&[29], 31), "현재 문서를 저장합니다 (Ctrl+S).", "shortcut_save"),
        "새 탭" | "new tab" => (combo(&[29], 20), "새 탭을 엽니다 (Ctrl+T).", "shortcut_new_tab"),
        "탭 닫기" | "close tab" => (combo(&[29], 17), "현재 탭을 닫습니다 (Ctrl+W).", "shortcut_close_tab"),
        "다음 탭" | "next tab" => (combo(&[29], 15), "다음 탭으로 이동합니다 (Ctrl+Tab).", "shortcut_next_tab"),
        "이전 탭" | "prev tab" | "previous tab" => (combo(&[29, 42], 15), "이전 탭으로 이동합니다 (Ctrl+Shift+Tab).", "shortcut_prev_tab"),
        "뒤로" | "뒤로 가기" | "back" => (combo(&[56], 105), "이전 페이지로 이동합니다 (Alt+Left).", "shortcut_back"),
        "앞으로" | "앞으로 가기" | "forward" => (combo(&[56], 106), "다음 페이지로 이동합니다 (Alt+Right).", "shortcut_forward"),
        "창 왼쪽 정렬" | "왼쪽 정렬" | "tile left" => (win("tile_left"), "현재 창을 왼쪽으로 정렬합니다.", "window_tile_left"),
        "창 오른쪽 정렬" | "오른쪽 정렬" | "tile right" => (win("tile_right"), "현재 창을 오른쪽으로 정렬합니다.", "window_tile_right"),
        "최대화" | "창 최대화" | "maximize" => (win("maximize"), "현재 창을 최대화합니다.", "window_maximize"),
        "최소화" | "창 최소화" | "minimize" => (win("minimize"), "현재 창을 최소화합니다.", "window_minimize"),
        _ => return None,
    };
    Some(FastLaneMatch {
        assistant_message_ko: msg.to_owned(),
        intents: vec![intent],
        scroll_delta: None,
        matched_rule: rule,
    })
}

fn try_match_cursor_deixis(
    goal_lc: &str,
    req: &SolacePlanRequest,
    ranked_elements: &[SolaceElementRef],
) -> Option<FastLaneMatch> {
    let (button, tap_count, msg, rule) = if [
        "여기 우클릭", "이거 우클릭", "우클릭해", "right click here", "right click this",
        "right-click here", "right-click this",
    ]
    .iter()
    .any(|p| goal_lc.contains(p))
    {
        (3u8, 1u8, "현재 커서 위치를 우클릭합니다.", "deixis_right_click")
    } else if [
        "여기 더블클릭", "이거 더블클릭", "더블클릭해", "double click here", "double click this",
        "double-click here", "double-click this",
    ]
    .iter()
    .any(|p| goal_lc.contains(p))
    {
        (1u8, 2u8, "현재 커서 위치를 더블클릭합니다.", "deixis_double_click")
    } else if [
        "여기 눌러", "여기 클릭", "여기를 눌러", "이거 눌러", "이거 열어", "이거 클릭",
        "click here", "click this", "open this", "press here",
    ]
    .iter()
    .any(|p| goal_lc.contains(p))
    {
        (1u8, 1u8, "현재 커서 위치의 대상을 클릭합니다.", "deixis_click")
    } else {
        return None;
    };

    let [raw_x, raw_y] = req.cursor_pos_px?;
    if req.solace_window_bounds.is_some_and(|sw| rect_contains(sw, raw_x, raw_y)) {
        return None;
    }
    let [px, py] = clamp_point_to_monitors(&req.monitors, raw_x, raw_y)?;
    if req.solace_window_bounds.is_some_and(|sw| rect_contains(sw, px, py)) {
        return None;
    }

    // Prefer smallest tightly covering enabled non-password AT-SPI element for single left click
    let tight_el = ranked_elements
        .iter()
        .filter(|el| {
            el.enabled
                && !el.is_password
                && rect_contains(el.bounds, px, py)
                && el.bounds[2] <= 640
                && el.bounds[3] <= 240
        })
        .min_by_key(|el| i64::from(el.bounds[2]) * i64::from(el.bounds[3]));

    let intent = if button == 1 && tap_count == 1 {
        if let Some(el) = tight_el {
            SolaceActionIntent::SemanticAtspiAct {
                mark_id: el.mark_id,
                action_kind: "invoke".to_owned(),
                value_utf8: None,
            }
        } else {
            SolaceActionIntent::Click {
                mark_id: None,
                x_px: px,
                y_px: py,
                button,
                tap_count,
            }
        }
    } else {
        SolaceActionIntent::Click {
            mark_id: tight_el.map(|e| e.mark_id),
            x_px: px,
            y_px: py,
            button,
            tap_count,
        }
    };

    Some(FastLaneMatch {
        assistant_message_ko: msg.to_owned(),
        intents: vec![intent],
        scroll_delta: None,
        matched_rule: rule,
    })
}

fn try_match_exact_label(
    goal: &str,
    ranked_elements: &[SolaceElementRef],
) -> Option<FastLaneMatch> {
    let goal_lc = normalize_spelling(goal);
    if goal_lc.is_empty() || contains_complex_or_non_click_cue(&goal_lc) {
        return None;
    }
    let goal_var = strip_click_goal_affixes(goal);
    if goal_var.is_empty() {
        return None;
    }
    let matches: Vec<&SolaceElementRef> = ranked_elements
        .iter()
        .filter(|el| {
            el.enabled
                && !el.is_password
                && !el.label.trim().is_empty()
                && normalize_label_variant(&el.label) == goal_var
        })
        .collect();
    if matches.len() != 1 {
        return None;
    }
    let el = matches[0];
    Some(FastLaneMatch {
        assistant_message_ko: format!("'{}' 요소를 실행합니다.", el.label),
        intents: vec![SolaceActionIntent::SemanticAtspiAct {
            mark_id: el.mark_id,
            action_kind: "invoke".to_owned(),
            value_utf8: None,
        }],
        scroll_delta: None,
        matched_rule: "exact_label_unique",
    })
}

/// Attempt `L0` Zero-LLM matching across instant scroll/followup, shortcuts, tiling, cursor
/// deixis, and unique `ExactLabel` AT-SPI matching.
#[must_use]
pub fn try_match_fast_lane(
    req: &SolacePlanRequest,
    ranked_elements: &[SolaceElementRef],
    memory: &FastLaneMemory,
    now_ms: u64,
) -> Option<FastLaneMatch> {
    let trimmed = req.goal.trim();
    if trimmed.is_empty() {
        return None;
    }
    let cmd = strip_polite_ko_tail(trimmed);
    let goal_lc = normalize_spelling(trimmed);

    if let Some(m) = try_match_scroll(&cmd, req, memory, now_ms) {
        return Some(m);
    }
    if let Some(m) = try_match_shortcut_or_window(&cmd) {
        return Some(m);
    }
    if let Some(m) = try_match_cursor_deixis(&goal_lc, req, ranked_elements) {
        return Some(m);
    }
    try_match_exact_label(trimmed, ranked_elements)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::apps::solace::contract::{SolaceMode, SolaceMotionProfile};

    fn sample_req(goal: &str) -> SolacePlanRequest {
        SolacePlanRequest {
            session_id: "s1".to_owned(), goal: goal.to_owned(), mode: SolaceMode::Autonomous,
            motion_profile: SolaceMotionProfile::Fast,
            monitors: vec![MonitorRect { name: "DP-1".to_owned(), x: 0, y: 0, width: 1920, height: 1080, is_primary: true }],
            elements: Vec::new(), solace_window_bounds: Some([1500, 20, 400, 400]),
            screen_image: None, screen_monitor: None, cursor_pos_px: Some([300, 220]),
            screen_luma_hash: None, previous_goal: None,
        }
    }

    #[test]
    fn fast_lane_covers_scroll_followup_deixis_and_unique_exact_label_tie_rejection() {
        let mut mem = FastLaneMemory::default();
        let m1 = try_match_fast_lane(&sample_req("아래로 스크롤"), &[], &mem, 1000).unwrap();
        assert_eq!(m1.scroll_delta, Some((0, -5)));
        mem.last_scroll_delta = m1.scroll_delta;
        mem.last_scroll_at_ms = 1000;
        assert_eq!(try_match_fast_lane(&sample_req("조금 더"), &[], &mem, 15_000).unwrap().scroll_delta, Some((0, -5)));
        assert!(try_match_fast_lane(&sample_req("조금 더"), &[], &mem, 35_000).is_none());

        let el1 = SolaceElementRef {
            mark_id: 1, app_name: "firefox".to_owned(), role: "push button".to_owned(),
            label: "확인 버튼".to_owned(), bounds: [260, 200, 80, 40],
            focused: false, enabled: true, is_password: false, tainted: false,
        };
        let d = try_match_fast_lane(&sample_req("여기 눌러"), &[el1.clone()], &mem, 1000).unwrap();
        assert!(matches!(d.intents[0], SolaceActionIntent::SemanticAtspiAct { mark_id: 1, .. }));
        assert_eq!(try_match_fast_lane(&sample_req("확인 버튼 클릭!"), &[el1.clone()], &mem, 1000).unwrap().matched_rule, "exact_label_unique");
        let mut el2 = el1.clone();
        el2.mark_id = 2;
        el2.label = "확인".to_owned();
        assert!(try_match_fast_lane(&sample_req("확인 클릭"), &[el1, el2], &mem, 1000).is_none());
    }
}
