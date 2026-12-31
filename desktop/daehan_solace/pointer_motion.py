# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Backward-compatible L4-Core barrel re-exporting `motion_core` and `overlay_math`."""
from __future__ import annotations

from .motion_core import (
    DEFAULT_BETWEEN_ACTION_THRESHOLD_PX, DEFAULT_CO_USE_FAST_WINDOW_MS,
    DEFAULT_MID_ACTION_THRESHOLD_PX, DEFAULT_RAPID_SEQUENCE_WINDOW_MS,
    DEFAULT_SPRING_OMEGA, DEFAULT_YIELD_COOLDOWN_MS, GhostSample, HumanPointerGuard,
    MOTION_BLUR_MAX_TRAIL_PX, MOTION_BLUR_SAMPLES, MOTION_BLUR_SHUTTER_SEC,
    MOTION_BLUR_SPEED_THRESHOLD, MotionProfileTimings, PROFILE_TIMINGS, PacerStatus,
    PointerMotionPacer, SKIP_GLIDE_DISTANCE, SpringCursor, YieldDecision,
    clamp01, cubic_ease_out, interpolate_duration, interpolate_steps, smoothstep,
)
from .overlay_math import (
    CLICK_SQUASH_MIN, CLICK_SQUASH_MS, DEFAULT_ACTOR_ID, DEFAULT_OVERLAY_SLOTS,
    DEFAULT_THINKING_LABEL, DualRippleSample, HARD_MAX_SLOTS, IDLE_FADE_MS, IDLE_HOLD_MS,
    LifecyclePhase, MAX_BADGE_CHARS, MAX_QUEUED_EVENTS, MIN_OVERLAY_SLOTS, OverlayCore,
    OverlayEvent, OverlayKind, OverlaySlotPool, PillMode, PillVisual, PureSlot,
    REDACTED_MASK, RIPPLE_DURATION_MS, RIPPLE_INNER_DELAY_MS,
    THINKING_BREATH_ALPHA_MAX, THINKING_BREATH_ALPHA_MIN, THINKING_BREATH_PERIOD_MS,
    THINKING_DOT_STEP_MS, THINKING_HOLD_MS, TYPING_DOT_STEP_MS, clamp_max_slots,
    clip_sprite_to_window, enqueue_overlay_event, format_slot_pill_text,
    layout_callout_avoiding_collisions, sanitize_badge, sanitize_thinking_base,
    should_park_window, thinking_breath_alpha_at,
)

__all__ = [
    "CLICK_SQUASH_MIN", "CLICK_SQUASH_MS", "DEFAULT_ACTOR_ID", "DEFAULT_BETWEEN_ACTION_THRESHOLD_PX",
    "DEFAULT_CO_USE_FAST_WINDOW_MS", "DEFAULT_MID_ACTION_THRESHOLD_PX", "DEFAULT_OVERLAY_SLOTS",
    "DEFAULT_RAPID_SEQUENCE_WINDOW_MS", "DEFAULT_SPRING_OMEGA", "DEFAULT_THINKING_LABEL",
    "DEFAULT_YIELD_COOLDOWN_MS", "DualRippleSample", "GhostSample", "HARD_MAX_SLOTS",
    "HumanPointerGuard", "IDLE_FADE_MS", "IDLE_HOLD_MS", "LifecyclePhase", "MAX_BADGE_CHARS",
    "MAX_QUEUED_EVENTS", "MIN_OVERLAY_SLOTS", "MOTION_BLUR_MAX_TRAIL_PX", "MOTION_BLUR_SAMPLES",
    "MOTION_BLUR_SHUTTER_SEC", "MOTION_BLUR_SPEED_THRESHOLD", "MotionProfileTimings",
    "OverlayCore", "OverlayEvent", "OverlayKind", "OverlaySlotPool", "PROFILE_TIMINGS",
    "PacerStatus", "PillMode", "PillVisual", "PointerMotionPacer", "PureSlot", "REDACTED_MASK",
    "RIPPLE_DURATION_MS", "RIPPLE_INNER_DELAY_MS", "SKIP_GLIDE_DISTANCE", "SpringCursor",
    "THINKING_BREATH_ALPHA_MAX", "THINKING_BREATH_ALPHA_MIN", "THINKING_BREATH_PERIOD_MS",
    "THINKING_DOT_STEP_MS", "THINKING_HOLD_MS", "TYPING_DOT_STEP_MS", "YieldDecision",
    "clamp01", "clamp_max_slots", "clip_sprite_to_window", "cubic_ease_out",
    "enqueue_overlay_event", "format_slot_pill_text", "interpolate_duration",
    "interpolate_steps", "layout_callout_avoiding_collisions", "sanitize_badge",
    "sanitize_thinking_base", "should_park_window", "smoothstep", "thinking_breath_alpha_at",
]
