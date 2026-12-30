// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Single-actor Solace `SpringCursor` and `OverlayCore` animation state machine
//! (`0` unsafe, `0` external crates).

pub use super::overlay_types::{
    clamp_max_slots, clip_sprite_to_window, format_slot_pill_text, parse_max_slots,
    parse_overlay_actor_id, sanitize_badge, thinking_breath_alpha_at, ClippedPlacement,
    DualRippleSample, GhostSample, LifecyclePhase, OverlayEvent, OverlayKind, PillMode, PillVisual,
    RingVisual, CLICK_SQUASH_MIN, CLICK_SQUASH_MS, DEFAULT_ACTOR_ID, DEFAULT_OVERLAY_SLOTS,
    DEFAULT_SPRING_OMEGA, DEFAULT_THINKING_LABEL, HARD_MAX_SLOTS, IDLE_FADE_MS, IDLE_HOLD_MS,
    MAX_ACTOR_ID_LEN, MAX_BADGE_CHARS, MAX_QUEUED_EVENTS, MIN_OVERLAY_SLOTS,
    MOTION_BLUR_MAX_TRAIL_PX, MOTION_BLUR_SAMPLES, MOTION_BLUR_SHUTTER_SEC,
    MOTION_BLUR_SPEED_THRESHOLD, REDACTED_MASK, RIPPLE_DURATION_MS, RIPPLE_INNER_DELAY_MS,
    THINKING_BREATH_ALPHA_MAX, THINKING_BREATH_ALPHA_MIN, THINKING_BREATH_PERIOD_MS,
    THINKING_DOT_STEP_MS, THINKING_HOLD_MS, TYPING_DOT_STEP_MS,
};
use super::overlay_types::sanitize_thinking_base;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpringCursor {
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub target_x: f32,
    pub target_y: f32,
    pub omega: f32,
    pub initialized: bool,
}

impl Default for SpringCursor {
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            vx: 0.0,
            vy: 0.0,
            target_x: 0.0,
            target_y: 0.0,
            omega: DEFAULT_SPRING_OMEGA,
            initialized: false,
        }
    }
}

impl SpringCursor {
    pub fn set_target(&mut self, tx: f32, ty: f32) {
        self.target_x = tx;
        self.target_y = ty;
        if !self.initialized {
            self.x = tx;
            self.y = ty;
            self.vx = 0.0;
            self.vy = 0.0;
            self.initialized = true;
        }
    }

    pub fn step(&mut self, dt_sec: f32) {
        if !self.initialized {
            return;
        }
        let dt = dt_sec.clamp(0.0, 0.1);
        if dt <= 0.0 {
            return;
        }
        let w = self.omega;
        let exp_term = (-w * dt).exp();
        let dx = self.x - self.target_x;
        let c2x = self.vx + w * dx;
        self.x = self.target_x + (dx + c2x * dt) * exp_term;
        self.vx = (c2x - w * (dx + c2x * dt)) * exp_term;

        let dy = self.y - self.target_y;
        let c2y = self.vy + w * dy;
        self.y = self.target_y + (dy + c2y * dt) * exp_term;
        self.vy = (c2y - w * (dy + c2y * dt)) * exp_term;

        if self.distance_to_target() < 0.25 && self.speed() < 8.0 {
            self.x = self.target_x;
            self.y = self.target_y;
            self.vx = 0.0;
            self.vy = 0.0;
        }
    }

    #[must_use]
    pub fn speed(&self) -> f32 {
        self.vx.hypot(self.vy)
    }

    #[must_use]
    pub fn distance_to_target(&self) -> f32 {
        (self.x - self.target_x).hypot(self.y - self.target_y)
    }

    #[must_use]
    pub fn motion_blur_samples(&self, count: usize) -> Vec<GhostSample> {
        let speed = self.speed();
        if speed <= MOTION_BLUR_SPEED_THRESHOLD {
            return Vec::new();
        }
        let n = count.clamp(4, 6);
        let trail_len = ((speed - MOTION_BLUR_SPEED_THRESHOLD) * MOTION_BLUR_SHUTTER_SEC)
            .clamp(2.5, MOTION_BLUR_MAX_TRAIL_PX);
        let intensity = ((speed - MOTION_BLUR_SPEED_THRESHOLD) / 1400.0).clamp(0.12, 1.0);
        let (ux, uy) = (-self.vx / speed, -self.vy / speed);
        let mut out = Vec::with_capacity(n);
        for i in 1..=n {
            let frac = (i as f32) / (n as f32);
            let dist = trail_len * frac;
            let falloff = 1.0 - 0.15 * ((i - 1) as f32);
            out.push(GhostSample {
                dx: ux * dist,
                dy: uy * dist,
                alpha: (0.36 * intensity * falloff).clamp(0.02, 0.40),
                scale: 1.0 - 0.04 * frac,
            });
        }
        out
    }
}

#[derive(Debug, Clone)]
struct RippleInstance {
    x: f32,
    y: f32,
    elapsed_ms: f32,
}

#[derive(Debug, Clone)]
struct PillState {
    mode: PillMode,
    base_label: String,
    locked: bool,
    anim_ms: f32,
    ttl_ms: f32,
}

#[derive(Debug, Clone)]
pub struct OverlayCore {
    pub enabled: bool,
    pub phase: LifecyclePhase,
    pub target_hwnd: Option<u64>,
    pub target_bounds: Option<[i32; 4]>,
    pub cursor: SpringCursor,
    squash_elapsed_ms: Option<f32>,
    ripples: Vec<RippleInstance>,
    pill: Option<PillState>,
    hold_ms: f32,
    idle_ms: f32,
    master_alpha: f32,
}

impl Default for OverlayCore {
    fn default() -> Self {
        Self::new()
    }
}

impl OverlayCore {
    #[must_use]
    pub fn new() -> Self {
        Self {
            enabled: true,
            phase: LifecyclePhase::Inactive,
            target_hwnd: None,
            target_bounds: None,
            cursor: SpringCursor::default(),
            squash_elapsed_ms: None,
            ripples: Vec::new(),
            pill: None,
            hold_ms: IDLE_HOLD_MS,
            idle_ms: 0.0,
            master_alpha: 0.0,
        }
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.force_hide();
        }
    }

    pub fn apply(&mut self, ev: OverlayEvent) {
        if let Some(en) = ev.enabled {
            self.enabled = en;
            if !en {
                self.force_hide();
                return;
            }
        }
        if !self.enabled || ev.kind == OverlayKind::Hide {
            self.force_hide();
            return;
        }
        if let Some(hwnd) = ev.target_hwnd {
            if self.target_hwnd != Some(hwnd) {
                self.target_hwnd = Some(hwnd);
                self.target_bounds = None;
            }
        } else if let Some(bounds) = ev.bounds {
            if self.target_bounds.is_none() {
                self.target_bounds = Some(bounds);
            }
        }
        let point = ev.coord.or_else(|| {
            ev.bounds
                .and_then(|[x, y, w, h]| (w > 0 && h > 0).then_some([x + w / 2, y + h / 2]))
        });
        if let Some([px, py]) = point {
            self.cursor.set_target(px as f32, py as f32);
        } else if !self.cursor.initialized {
            return;
        }
        self.idle_ms = 0.0;
        self.hold_ms = if ev.kind == OverlayKind::Thinking { THINKING_HOLD_MS } else { IDLE_HOLD_MS };
        self.phase = LifecyclePhase::Active;
        self.master_alpha = 1.0;

        match ev.kind {
            OverlayKind::Move => {
                if ev.password {
                    self.pill = Some(PillState {
                        mode: PillMode::Read,
                        base_label: REDACTED_MASK.to_owned(),
                        locked: true,
                        anim_ms: 0.0,
                        ttl_ms: 1000.0,
                    });
                } else if self.pill.as_ref().is_some_and(|p| p.mode == PillMode::Thinking) {
                    self.pill = None;
                }
            }
            OverlayKind::Click => {
                self.squash_elapsed_ms = Some(0.0);
                let (rx, ry) = point
                    .map(|[x, y]| (x as f32, y as f32))
                    .unwrap_or((self.cursor.target_x, self.cursor.target_y));
                if self.ripples.len() >= 4 {
                    self.ripples.remove(0);
                }
                self.ripples.push(RippleInstance { x: rx, y: ry, elapsed_ms: 0.0 });
                if ev.password {
                    self.pill = Some(PillState {
                        mode: PillMode::Key,
                        base_label: REDACTED_MASK.to_owned(),
                        locked: true,
                        anim_ms: 0.0,
                        ttl_ms: 1450.0,
                    });
                } else if let Some(lbl) = sanitize_badge(ev.label.as_deref()) {
                    self.pill = Some(PillState {
                        mode: PillMode::Key,
                        base_label: lbl,
                        locked: false,
                        anim_ms: 0.0,
                        ttl_ms: 1350.0,
                    });
                } else if self.pill.as_ref().is_some_and(|p| p.mode == PillMode::Thinking) {
                    self.pill = None;
                }
            }
            OverlayKind::Typing => {
                let (base_label, locked) = if ev.password {
                    (REDACTED_MASK.to_owned(), true)
                } else {
                    ("typing".to_owned(), false)
                };
                self.pill = Some(PillState {
                    mode: PillMode::Typing,
                    base_label,
                    locked,
                    anim_ms: self
                        .pill
                        .as_ref()
                        .filter(|p| p.mode == PillMode::Typing && p.locked == locked)
                        .map_or(0.0, |p| p.anim_ms),
                    ttl_ms: 1500.0,
                });
            }
            OverlayKind::Key => {
                let (base_label, locked) = if ev.password {
                    (REDACTED_MASK.to_owned(), true)
                } else {
                    (sanitize_badge(ev.label.as_deref()).unwrap_or_else(|| "키 입력".to_owned()), false)
                };
                self.pill = Some(PillState {
                    mode: PillMode::Key,
                    base_label,
                    locked,
                    anim_ms: 0.0,
                    ttl_ms: 1500.0,
                });
            }
            OverlayKind::Read => {
                let (base_label, locked) = if ev.password {
                    (REDACTED_MASK.to_owned(), true)
                } else {
                    (sanitize_badge(ev.label.as_deref()).unwrap_or_else(|| "화면 확인".to_owned()), false)
                };
                self.pill = Some(PillState {
                    mode: PillMode::Read,
                    base_label,
                    locked,
                    anim_ms: 0.0,
                    ttl_ms: 1200.0,
                });
            }
            OverlayKind::Thinking => {
                self.squash_elapsed_ms = None;
                self.ripples.clear();
                let (base_label, locked) = if ev.password {
                    (REDACTED_MASK.to_owned(), true)
                } else {
                    (sanitize_thinking_base(ev.label.as_deref()), false)
                };
                let anim_ms = self
                    .pill
                    .as_ref()
                    .filter(|p| p.mode == PillMode::Thinking && p.locked == locked)
                    .map_or(0.0, |p| p.anim_ms);
                self.pill = Some(PillState {
                    mode: PillMode::Thinking,
                    base_label,
                    locked,
                    anim_ms,
                    ttl_ms: THINKING_HOLD_MS + IDLE_FADE_MS,
                });
            }
            OverlayKind::Hide => {}
        }
    }

    pub fn force_hide(&mut self) {
        self.phase = LifecyclePhase::Inactive;
        self.master_alpha = 0.0;
        self.ripples.clear();
        self.pill = None;
        self.squash_elapsed_ms = None;
        self.hold_ms = IDLE_HOLD_MS;
        self.idle_ms = IDLE_HOLD_MS + IDLE_FADE_MS;
    }

    pub fn step(&mut self, dt_ms: f32) {
        if self.phase == LifecyclePhase::Inactive || !self.enabled {
            return;
        }
        let dt = dt_ms.max(0.0);
        self.cursor.step(dt / 1000.0);
        if let Some(sq) = &mut self.squash_elapsed_ms {
            *sq += dt;
            if *sq >= CLICK_SQUASH_MS {
                self.squash_elapsed_ms = None;
            }
        }
        for r in &mut self.ripples {
            r.elapsed_ms += dt;
        }
        self.ripples.retain(|r| r.elapsed_ms < RIPPLE_DURATION_MS);
        if let Some(p) = &mut self.pill {
            p.anim_ms += dt;
            p.ttl_ms -= dt;
            if p.ttl_ms <= 0.0 {
                self.pill = None;
            }
        }
        self.idle_ms += dt;
        if self.idle_ms < self.hold_ms {
            self.phase = LifecyclePhase::Active;
            self.master_alpha = 1.0;
        } else if self.idle_ms < self.hold_ms + IDLE_FADE_MS {
            self.phase = LifecyclePhase::Fading;
            self.master_alpha = (1.0 - (self.idle_ms - self.hold_ms) / IDLE_FADE_MS).clamp(0.0, 1.0);
        } else {
            self.force_hide();
        }
    }

    #[must_use]
    pub const fn needs_tick(&self) -> bool {
        self.enabled && !matches!(self.phase, LifecyclePhase::Inactive)
    }

    #[must_use]
    pub const fn master_alpha(&self) -> f32 {
        self.master_alpha
    }

    #[must_use]
    pub fn is_thinking(&self) -> bool {
        self.pill.as_ref().is_some_and(|p| p.mode == PillMode::Thinking)
    }

    #[must_use]
    pub fn thinking_breath_alpha(&self) -> f32 {
        match &self.pill {
            Some(p) if p.mode == PillMode::Thinking && !p.locked => thinking_breath_alpha_at(p.anim_ms),
            _ => 1.0,
        }
    }

    #[must_use]
    pub fn cursor_scale(&self) -> f32 {
        match self.squash_elapsed_ms {
            None => 1.0,
            Some(t) => {
                let u = (t / CLICK_SQUASH_MS).clamp(0.0, 1.0);
                let ease = 1.0 - (1.0 - u) * (1.0 - u);
                CLICK_SQUASH_MIN + (1.0 - CLICK_SQUASH_MIN) * ease
            }
        }
    }

    #[must_use]
    pub fn motion_blur(&self) -> Vec<GhostSample> {
        self.cursor.motion_blur_samples(MOTION_BLUR_SAMPLES)
    }

    #[must_use]
    pub fn active_ripples(&self) -> Vec<DualRippleSample> {
        self.ripples
            .iter()
            .map(|r| {
                let u = (r.elapsed_ms / RIPPLE_DURATION_MS).clamp(0.0, 1.0);
                let ease_out = 1.0 - (1.0 - u).powi(3);
                let outer = RingVisual {
                    radius: 6.0 + 22.0 * ease_out,
                    alpha: (0.85 * (1.0 - u).powf(1.4)).clamp(0.0, 1.0),
                    stroke_width: 2.0,
                };
                let inner = if r.elapsed_ms >= RIPPLE_INNER_DELAY_MS {
                    let u_in = ((r.elapsed_ms - RIPPLE_INNER_DELAY_MS)
                        / (RIPPLE_DURATION_MS - RIPPLE_INNER_DELAY_MS))
                        .clamp(0.0, 1.0);
                    Some(RingVisual {
                        radius: 3.5 + 14.5 * (1.0 - (1.0 - u_in).powi(3)),
                        alpha: (0.65 * (1.0 - u_in).powf(1.4)).clamp(0.0, 1.0),
                        stroke_width: 1.5,
                    })
                } else {
                    None
                };
                DualRippleSample { x: r.x, y: r.y, outer, inner }
            })
            .collect()
    }

    #[must_use]
    pub fn active_pill(&self) -> Option<PillVisual> {
        let p = self.pill.as_ref()?;
        if p.locked {
            return Some(PillVisual {
                mode: p.mode,
                text: REDACTED_MASK.to_owned(),
                locked: true,
            });
        }
        let text = match p.mode {
            PillMode::Typing => {
                let suffix = match ((p.anim_ms as u32 / TYPING_DOT_STEP_MS) % 3) + 1 {
                    1 => ".",
                    2 => "..",
                    _ => "...",
                };
                format!("{}{suffix}", p.base_label)
            }
            PillMode::Thinking => {
                let suffix = match ((p.anim_ms as u32 / THINKING_DOT_STEP_MS) % 3) + 1 {
                    1 => ".",
                    2 => "..",
                    _ => "...",
                };
                format!("{}{suffix}", p.base_label)
            }
            PillMode::Key | PillMode::Read => p.base_label.clone(),
        };
        Some(PillVisual { mode: p.mode, text, locked: false })
    }

    #[must_use]
    pub fn active_pill_for_slot(&self, ordinal: u8) -> Option<PillVisual> {
        let mut pill = self.active_pill()?;
        pill.text = format_slot_pill_text(ordinal, &pill);
        Some(pill)
    }

    #[must_use]
    pub fn placement(
        &self,
        sprite_size: [i32; 2],
        hotspot: [i32; 2],
        target_window_bounds: Option<[i32; 4]>,
    ) -> Option<ClippedPlacement> {
        if !self.needs_tick() || !self.cursor.initialized {
            return None;
        }
        clip_sprite_to_window(
            [self.cursor.x.round() as i32, self.cursor.y.round() as i32],
            sprite_size,
            hotspot,
            target_window_bounds.or(self.target_bounds),
        )
    }
}
