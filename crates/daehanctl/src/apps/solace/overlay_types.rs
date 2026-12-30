// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Leaf Solace overlay value types, constants, `OverlayEvent` (`S-01`/`S-02` ingress redaction),
//! window clipping, and badge sanitizers (`0` unsafe, `0` external crates).

use daehan_core::JsonValue;

use super::contract::{
    validate_solace_actor_id, SOLACE_DEFAULT_ACTOR_ID, SOLACE_MAX_ACTOR_ID_LEN,
    SOLACE_REDACTED_MASK,
};

pub const REDACTED_MASK: &str = SOLACE_REDACTED_MASK;
pub const MIN_OVERLAY_SLOTS: usize = 1;
pub const DEFAULT_OVERLAY_SLOTS: usize = 4;
pub const HARD_MAX_SLOTS: usize = 16;
pub const DEFAULT_ACTOR_ID: &str = SOLACE_DEFAULT_ACTOR_ID;
pub const MAX_ACTOR_ID_LEN: usize = SOLACE_MAX_ACTOR_ID_LEN;
pub const MAX_QUEUED_EVENTS: usize = 64;
pub const DEFAULT_SPRING_OMEGA: f32 = 30.0;
pub const MOTION_BLUR_SPEED_THRESHOLD: f32 = 420.0;
pub const MOTION_BLUR_SAMPLES: usize = 5;
pub const MOTION_BLUR_SHUTTER_SEC: f32 = 0.022;
pub const MOTION_BLUR_MAX_TRAIL_PX: f32 = 46.0;
pub const CLICK_SQUASH_MIN: f32 = 0.84;
pub const CLICK_SQUASH_MS: f32 = 140.0;
pub const RIPPLE_DURATION_MS: f32 = 340.0;
pub const RIPPLE_INNER_DELAY_MS: f32 = 32.0;
pub const TYPING_DOT_STEP_MS: u32 = 260;
pub const THINKING_DOT_STEP_MS: u32 = 450;
pub const THINKING_BREATH_PERIOD_MS: f32 = 1800.0;
pub const THINKING_BREATH_ALPHA_MIN: f32 = 0.55;
pub const THINKING_BREATH_ALPHA_MAX: f32 = 1.0;
pub const DEFAULT_THINKING_LABEL: &str = "생각 중";
pub const IDLE_HOLD_MS: f32 = 1400.0;
pub const THINKING_HOLD_MS: f32 = 12_000.0;
pub const IDLE_FADE_MS: f32 = 300.0;
pub const MAX_BADGE_CHARS: usize = 28;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlayKind {
    Move,
    Click,
    Typing,
    Key,
    Read,
    Thinking,
    Hide,
}

impl OverlayKind {
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "move" => Some(Self::Move),
            "click" => Some(Self::Click),
            "typing" => Some(Self::Typing),
            "key" => Some(Self::Key),
            "read" => Some(Self::Read),
            "thinking" => Some(Self::Thinking),
            "hide" => Some(Self::Hide),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Move => "move",
            Self::Click => "click",
            Self::Typing => "typing",
            Self::Key => "key",
            Self::Read => "read",
            Self::Thinking => "thinking",
            Self::Hide => "hide",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverlayEvent {
    pub kind: OverlayKind,
    pub actor_id: Option<String>,
    pub max_slots: Option<usize>,
    pub target_hwnd: Option<u64>,
    pub bounds: Option<[i32; 4]>,
    pub coord: Option<[i32; 2]>,
    pub label: Option<String>,
    pub password: bool,
    pub enabled: Option<bool>,
}

#[must_use]
pub fn clamp_max_slots(raw: i64) -> usize {
    raw.clamp(MIN_OVERLAY_SLOTS as i64, HARD_MAX_SLOTS as i64) as usize
}

pub fn parse_max_slots(v: &JsonValue) -> Result<Option<usize>, &'static str> {
    match v.get("max_slots") {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Int(i)) => Ok(Some(clamp_max_slots(*i))),
        Some(JsonValue::Float(f)) if f.is_finite() => Ok(Some(clamp_max_slots(f.round() as i64))),
        Some(_) => Err("invalid max_slots"),
    }
}

pub fn parse_overlay_actor_id(v: &JsonValue) -> Result<Option<String>, &'static str> {
    match v.get("actor_id") {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::String(s)) => validate_solace_actor_id(Some(s)).map(Some),
        Some(_) => Err("invalid actor_id type"),
    }
}

impl OverlayEvent {
    #[must_use]
    pub fn hide() -> Self {
        Self {
            kind: OverlayKind::Hide,
            actor_id: None,
            max_slots: None,
            target_hwnd: None,
            bounds: None,
            coord: None,
            label: None,
            password: false,
            enabled: None,
        }
    }

    #[must_use]
    pub fn hide_actor(actor_id: impl Into<String>) -> Self {
        Self { actor_id: Some(actor_id.into()), ..Self::hide() }
    }

    #[must_use]
    pub fn toggle_enabled(enabled: bool) -> Self {
        Self { enabled: Some(enabled), ..Self::hide() }
    }

    pub fn from_cursor_event(
        actor_id: Option<&str>,
        kind_str: &str,
        coord: Option<[i32; 2]>,
        bounds: Option<[i32; 4]>,
        raw_label: Option<&str>,
        password: bool,
    ) -> Result<Self, &'static str> {
        let kind = OverlayKind::parse(kind_str).ok_or("unknown overlay_event kind")?;
        let validated_actor = match actor_id {
            None => None,
            Some(a) => Some(validate_solace_actor_id(Some(a))?),
        };
        let label = if password || kind == OverlayKind::Typing {
            None
        } else {
            sanitize_badge(raw_label)
        };
        Ok(Self {
            kind,
            actor_id: validated_actor,
            max_slots: None,
            target_hwnd: None,
            bounds,
            coord,
            label,
            password,
            enabled: None,
        })
    }

    #[must_use]
    pub fn effective_actor_id(&self) -> &str {
        self.actor_id.as_deref().unwrap_or(DEFAULT_ACTOR_ID)
    }

    pub fn from_json(v: &JsonValue) -> Result<Self, &'static str> {
        let enabled = match v.get("enabled") {
            Some(JsonValue::Bool(b)) => Some(*b),
            _ => None,
        };
        let max_slots = parse_max_slots(v)?;
        let actor_id = parse_overlay_actor_id(v)?;
        let kind = match v.get("kind").and_then(JsonValue::as_str) {
            Some(k) => OverlayKind::parse(k).ok_or("unknown overlay_event kind")?,
            None if enabled.is_some() || max_slots.is_some() => OverlayKind::Hide,
            None => return Err("overlay_event requires kind"),
        };
        let target_hwnd = match v.get("target_hwnd") {
            Some(JsonValue::Int(i)) if *i > 0 => Some(*i as u64),
            Some(JsonValue::Float(f)) if f.is_finite() && *f > 0.0 => Some(*f as u64),
            _ => None,
        };
        let bounds = parse_i32_array::<4>(v.get("bounds"));
        let coord = parse_i32_array::<2>(v.get("coord"));
        let password = matches!(v.get("password"), Some(JsonValue::Bool(true)));
        let label = if password || kind == OverlayKind::Typing {
            None
        } else {
            sanitize_badge(v.get("label").and_then(JsonValue::as_str))
        };
        Ok(Self {
            kind,
            actor_id,
            max_slots,
            target_hwnd,
            bounds,
            coord,
            label,
            password,
            enabled,
        })
    }
}

fn parse_i32_array<const N: usize>(v: Option<&JsonValue>) -> Option<[i32; N]> {
    let arr = v?.as_array()?;
    if arr.len() != N {
        return None;
    }
    let mut out = [0i32; N];
    for (slot, item) in out.iter_mut().zip(arr.iter()) {
        *slot = match item {
            JsonValue::Int(i) => (*i).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
            JsonValue::Float(f) if f.is_finite() => {
                f.round().clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32
            }
            _ => return None,
        };
    }
    Some(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LifecyclePhase {
    Inactive,
    Active,
    Fading,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GhostSample {
    pub dx: f32,
    pub dy: f32,
    pub alpha: f32,
    pub scale: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RingVisual {
    pub radius: f32,
    pub alpha: f32,
    pub stroke_width: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DualRippleSample {
    pub x: f32,
    pub y: f32,
    pub outer: RingVisual,
    pub inner: Option<RingVisual>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PillMode {
    Typing,
    Key,
    Read,
    Thinking,
}

#[must_use]
pub fn thinking_breath_alpha_at(anim_ms: f32) -> f32 {
    let phase = (anim_ms.max(0.0) / THINKING_BREATH_PERIOD_MS) * core::f32::consts::TAU;
    let wave = 0.5 * (1.0 + phase.cos());
    (THINKING_BREATH_ALPHA_MIN + (THINKING_BREATH_ALPHA_MAX - THINKING_BREATH_ALPHA_MIN) * wave)
        .clamp(THINKING_BREATH_ALPHA_MIN, THINKING_BREATH_ALPHA_MAX)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PillVisual {
    pub mode: PillMode,
    pub text: String,
    pub locked: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClippedPlacement {
    pub screen_origin: [i32; 2],
    pub local_clip: [i32; 4],
}

#[must_use]
pub fn clip_sprite_to_window(
    cursor_px: [i32; 2],
    sprite_size: [i32; 2],
    hotspot: [i32; 2],
    window_bounds: Option<[i32; 4]>,
) -> Option<ClippedPlacement> {
    let [sw, sh] = sprite_size;
    if sw <= 0 || sh <= 0 {
        return None;
    }
    let ox = cursor_px[0] - hotspot[0];
    let oy = cursor_px[1] - hotspot[1];
    match window_bounds {
        None => Some(ClippedPlacement { screen_origin: [ox, oy], local_clip: [0, 0, sw, sh] }),
        Some([wx, wy, ww, wh]) => {
            if ww <= 0
                || wh <= 0
                || cursor_px[0] < wx
                || cursor_px[0] >= wx + ww
                || cursor_px[1] < wy
                || cursor_px[1] >= wy + wh
            {
                return None;
            }
            let ix0 = ox.max(wx);
            let iy0 = oy.max(wy);
            let iw = (ox + sw).min(wx + ww) - ix0;
            let ih = (oy + sh).min(wy + wh) - iy0;
            if iw <= 0 || ih <= 0 {
                return None;
            }
            Some(ClippedPlacement {
                screen_origin: [ox, oy],
                local_clip: [ix0 - ox, iy0 - oy, iw, ih],
            })
        }
    }
}

#[must_use]
pub fn format_slot_pill_text(ordinal: u8, pill: &PillVisual) -> String {
    if pill.locked {
        return REDACTED_MASK.to_owned();
    }
    let ord = ordinal.clamp(1, HARD_MAX_SLOTS as u8);
    format!("#{ord} {}", pill.text)
}

#[must_use]
pub fn sanitize_badge(raw: Option<&str>) -> Option<String> {
    let s = raw?.trim();
    if s.is_empty() {
        return None;
    }
    let cleaned: String = s.chars().filter(|c| !c.is_control()).take(MAX_BADGE_CHARS).collect();
    let trimmed = cleaned.trim();
    if trimmed.is_empty() { None } else { Some(trimmed.to_owned()) }
}

pub(crate) fn sanitize_thinking_base(raw: Option<&str>) -> String {
    let Some(clean) = sanitize_badge(raw) else {
        return DEFAULT_THINKING_LABEL.to_owned();
    };
    let stripped = clean.trim_end_matches('.').trim();
    if stripped.is_empty() {
        return DEFAULT_THINKING_LABEL.to_owned();
    }
    let max_base = MAX_BADGE_CHARS.saturating_sub(3);
    let capped: String = stripped.chars().take(max_base).collect();
    let final_base = capped.trim_end();
    if final_base.is_empty() {
        DEFAULT_THINKING_LABEL.to_owned()
    } else {
        final_base.to_owned()
    }
}
