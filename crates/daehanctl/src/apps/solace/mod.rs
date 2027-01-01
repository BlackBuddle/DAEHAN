// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! L4 `DAEHAN Solace` (`撫民`) application layer strictly isolated inside `daehanctl`
//! (`#![forbid(unsafe_code)]`, `0` external crates).

pub mod bridge_state;
pub mod contract;
pub mod decide_1tok;
pub mod fast_lane;
pub mod goal_hijack;
pub mod http_prewarm;
pub mod http_routes;
pub mod lowering;
pub mod overlay_core;
pub mod overlay_slots;
pub mod overlay_types;
pub mod plan_compile;
pub mod pointer_guard;
pub mod pointer_motion;
pub mod prompt_plan;
pub mod session_fsm;
pub mod vlm_bridge;

pub use bridge_state::SolaceBridgeState;
pub use contract::{
    parse_hex_16, parse_hex_32, validate_solace_actor_id, MonitorRect, SolaceActionIntent,
    SolaceActionPlan, SolaceApproveRequest, SolaceApproveResponse, SolaceCancelResponse,
    SolaceDesktopExecOp, SolaceElementRef, SolaceMode, SolaceMotionProfile, SolaceOverlayOp,
    SolacePlanRequest, SolacePlanResponse, SolaceRiskTier, SolaceRollbackResponse,
    SolaceSessionState, SolaceStatusResponse, SOLACE_APPROVAL_TTL_MS, SOLACE_COORD_MAX_PX,
    SOLACE_DEFAULT_ACTOR_ID, SOLACE_MAX_ACTOR_ID_LEN, SOLACE_MAX_BOUNDED_OPS, SOLACE_MAX_ELEMENTS,
    SOLACE_MAX_GOAL_BYTES, SOLACE_MAX_KEY_MODIFIERS, SOLACE_MAX_LABEL_CHARS,
    SOLACE_MAX_MONITORS, SOLACE_MAX_PLAN_STEPS, SOLACE_MAX_SCROLL_DELTA,
    SOLACE_MAX_TYPE_TEXT_CHARS, SOLACE_REDACTED_MASK, SOLACE_VERSION,
};
pub use http_routes::handle_solace_route;
pub use lowering::{
    is_valid_modifier_keycode, is_valid_solace_keycode, lower_to_bounded_gui_ops,
    lower_to_desktop_client_ops, parse_solace_tool_calls, parse_solace_tool_calls_with_monitor,
};
pub use vlm_bridge::{
    has_sensitive_or_password_element, is_password_element, query_live_vram_free_pct,
    read_linux_psi_10ms_pct, resolve_screen_monitor, SolaceRuntimeContext,
};
pub use plan_compile::{compile_solace_action_plan, compile_solace_action_plan_with_tier};
pub use decide_1tok::{
    build_1tok_infer_request, chow_decide_from_logits, evaluate_1tok_response,
    is_eligible_for_1tok, ChowDecision, OneTokenChoice,
};
pub use fast_lane::{
    normalize_label_variant, normalize_spelling, try_match_fast_lane, FastLaneMatch,
    FastLaneMemory,
};
pub use goal_hijack::{
    detect_prompt_injection_signals, evaluate_goal_hijack, evaluate_with_mode,
    generate_spoken_challenge_code, is_valid_spoken_challenge_code, parse_spoken_approval_code,
    GoalHijackVerdict,
};
pub use pointer_motion::{
    clamp01, clamp_max_slots, clip_sprite_to_window, cubic_ease_out, enqueue_overlay_event,
    format_slot_pill_text, interpolate_duration, interpolate_steps, parse_max_slots,
    parse_overlay_actor_id, sanitize_badge, select_slot_index, smoothstep,
    thinking_breath_alpha_at, ClippedPlacement, DualRippleSample, GhostSample, HumanPointerGuard,
    LifecyclePhase, MotionProfileTimings, OverlayCore, OverlayEvent, OverlayKind, OverlaySlotPool,
    PacerStatus, PillMode, PillVisual, PointerMotionPacer, PureSlot, RingVisual, SlotChoice,
    SlotMeta, SpringCursor, YieldDecision,
};
pub use prompt_plan::{
    build_solace_infer_request, build_solace_system_prompt, build_solace_tool_defs,
    build_solace_user_message, clamp_to_monitor_union, is_terminal_or_auth_app,
    is_untrusted_content_app, point_in_monitor_union, point_in_rect, rank_set_of_mark_elements,
    sanitize_atspi_text, validate_actor_id, SolaceApprovalError, SolaceLoweringError,
    SolaceValidationError, ALLOWED_MODIFIER_KEYCODES,
};
pub use session_fsm::{SolaceFsmPlanOutcome, SolaceSessionFsm};
