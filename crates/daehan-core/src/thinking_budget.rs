#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure zero-I/O Q2 Quality Upgrades (`0` unsafe, `0` external crates, `0 B` steady-state alloc):
//! 1. [`ThinkingBudgetScheduler`]: entropy-guided `<think>` budget scheduler that adapts
//!    reasoning length to predictive entropy, extends budget on high-entropy reasoning steps
//!    up to `max_think_tokens`, and signals `</think>` convergence on sustained low entropy.
//! 2. [`UncertaintyTopKController`]: uncertainty-triggered MoE `Top-K` routing escalation
//!    (`K=8 -> K=10` strictly on high-entropy / low-confidence tokens within a per-step latency
//!    guard and turn token budget, with hysteresis and atomic fail-closed fallback to `K=8` on
//!    `NaN`/Inf telemetry or latency/budget overrun).

/// Default base MoE routed expert count (`K = 8`).
pub const DEFAULT_BASE_TOP_K: usize = 8;
/// Default uncertainty-escalated MoE routed expert count (`K = 10`).
pub const DEFAULT_ESCALATED_TOP_K: usize = 10;
/// Default normalized entropy threshold (`[0, 1]`) to enter `K = 10` routing escalation.
pub const DEFAULT_TOPK_ENTER_ENTROPY: f32 = 0.68;
/// Default normalized entropy threshold (`[0, 1]`) to exit `K = 10` back to `K = 8` (hysteresis).
pub const DEFAULT_TOPK_EXIT_ENTROPY: f32 = 0.48;
/// Default top-1 probability threshold below which `K = 10` escalation triggers.
pub const DEFAULT_TOPK_ENTER_TOP1_BELOW: f32 = 0.18;
/// Default router dispersion threshold above which `K = 10` escalation triggers.
pub const DEFAULT_TOPK_ENTER_DISPERSION_ABOVE: f32 = 0.85;
/// Default step latency guard (`ms`) beyond which `K = 10` atomically falls back to `K = 8`.
pub const DEFAULT_TOPK_LATENCY_GUARD_MS: f64 = 28.0;
/// Default maximum escalated (`K = 10`) decode tokens allowed per turn.
pub const DEFAULT_TOPK_MAX_ESCALATED_PER_TURN: usize = 64;
/// Default cooldown tokens forced to `K = 8` after a latency guard overrun.
pub const DEFAULT_TOPK_OVERRUN_COOLDOWN_TOKENS: u32 = 4;

/// Configuration for [`ThinkingBudgetScheduler`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThinkingBudgetConfig {
    /// Minimum `<think>` tokens before sustained low entropy may trigger soft close.
    pub min_think_tokens: usize,
    /// Hard upper bound on `<think>` tokens per turn.
    pub max_think_tokens: usize,
    /// Initial adaptive `<think>` token budget (clamped to `[min_think_tokens, max_think_tokens]`).
    pub initial_budget_tokens: usize,
    /// Increment added when high-entropy reasoning justifies extending the budget.
    pub extend_step_tokens: usize,
    /// Normalized entropy below which a token counts toward reasoning-convergence soft close.
    pub soft_close_entropy_threshold: f32,
    /// Consecutive low-entropy tokens required (after `min_think_tokens`) to trigger soft close.
    pub low_entropy_streak_to_close: u32,
    /// Normalized entropy above which the scheduler may extend the adaptive budget.
    pub high_entropy_extend_threshold: f32,
    /// EMA smoothing factor (`(0, 1]`) for tracking `<think>` entropy.
    pub entropy_ema_alpha: f32,
}

impl Default for ThinkingBudgetConfig {
    fn default() -> Self {
        Self {
            min_think_tokens: 32,
            max_think_tokens: 2048,
            initial_budget_tokens: 256,
            extend_step_tokens: 128,
            soft_close_entropy_threshold: 0.18,
            low_entropy_streak_to_close: 8,
            high_entropy_extend_threshold: 0.55,
            entropy_ema_alpha: 0.25,
        }
    }
}

impl ThinkingBudgetConfig {
    /// Sanitize all bounds and thresholds fail-closed.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let max_t = self.max_think_tokens.max(1);
        let min_t = self.min_think_tokens.min(max_t);
        let init_t = self.initial_budget_tokens.clamp(min_t, max_t);
        let ext_step = self.extend_step_tokens.max(1);
        let soft_close = if self.soft_close_entropy_threshold.is_finite() {
            self.soft_close_entropy_threshold.clamp(0.0, 1.0)
        } else {
            0.18
        };
        let high_ext = if self.high_entropy_extend_threshold.is_finite() {
            self.high_entropy_extend_threshold
                .clamp(soft_close, 1.0)
        } else {
            0.55f32.max(soft_close)
        };
        let alpha = if self.entropy_ema_alpha.is_finite() && self.entropy_ema_alpha > 0.0 {
            self.entropy_ema_alpha.clamp(0.01, 1.0)
        } else {
            0.25
        };
        Self {
            min_think_tokens: min_t,
            max_think_tokens: max_t,
            initial_budget_tokens: init_t,
            extend_step_tokens: ext_step,
            soft_close_entropy_threshold: soft_close,
            low_entropy_streak_to_close: self.low_entropy_streak_to_close.max(1),
            high_entropy_extend_threshold: high_ext,
            entropy_ema_alpha: alpha,
        }
    }
}

/// Action emitted by [`ThinkingBudgetScheduler::observe_token`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkingBudgetAction {
    /// Continue decoding normally.
    Continue,
    /// High predictive entropy extended the adaptive `<think>` budget within `max_think_tokens`.
    ExtendBudget { new_budget: usize },
    /// Reasoning converged (sustained low entropy) or hit budget ceiling: emit/force `</think>`.
    InjectThinkClose { reason: ThinkCloseReason },
}

/// Reason why [`ThinkingBudgetAction::InjectThinkClose`] was signaled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkCloseReason {
    /// Hard `max_think_tokens` cap reached.
    HardCapReached,
    /// Adaptive budget exhausted without high-entropy justification to extend.
    BudgetExhausted,
    /// Sustained low predictive entropy after `min_think_tokens` (reasoning converged).
    EntropyConverged,
    /// Non-finite telemetry observed at or past adaptive budget (fail-closed close).
    NonFiniteBudgetFallback,
}

/// Entropy-guided `<think>` budget scheduler (`0 B` heap allocation).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThinkingBudgetScheduler {
    cfg: ThinkingBudgetConfig,
    inside_think: bool,
    think_tokens_used: usize,
    current_budget: usize,
    entropy_ema: f32,
    ema_initialized: bool,
    low_entropy_streak: u32,
    total_extensions: u32,
    forced_close_triggered: bool,
}

impl Default for ThinkingBudgetScheduler {
    fn default() -> Self {
        Self::new(ThinkingBudgetConfig::default())
    }
}

impl ThinkingBudgetScheduler {
    /// Construct a new scheduler with fail-closed sanitized configuration.
    #[must_use]
    pub fn new(cfg: ThinkingBudgetConfig) -> Self {
        let cfg = cfg.sanitized();
        Self {
            cfg,
            inside_think: false,
            think_tokens_used: 0,
            current_budget: cfg.initial_budget_tokens,
            entropy_ema: 0.0,
            ema_initialized: false,
            low_entropy_streak: 0,
            total_extensions: 0,
            forced_close_triggered: false,
        }
    }

    /// Reset per-turn state while keeping sanitized config (`0 B` alloc).
    pub fn reset(&mut self, start_inside_think: bool) {
        self.inside_think = start_inside_think;
        self.think_tokens_used = 0;
        self.current_budget = self.cfg.initial_budget_tokens;
        self.entropy_ema = 0.0;
        self.ema_initialized = false;
        self.low_entropy_streak = 0;
        self.total_extensions = 0;
        self.forced_close_triggered = false;
    }

    #[inline]
    #[must_use]
    pub const fn is_inside_think(&self) -> bool {
        self.inside_think
    }

    #[inline]
    #[must_use]
    pub const fn think_tokens_used(&self) -> usize {
        self.think_tokens_used
    }

    #[inline]
    #[must_use]
    pub const fn current_budget(&self) -> usize {
        self.current_budget
    }

    #[inline]
    #[must_use]
    pub const fn entropy_ema(&self) -> f32 {
        self.entropy_ema
    }

    #[inline]
    #[must_use]
    pub const fn total_extensions(&self) -> u32 {
        self.total_extensions
    }

    #[inline]
    #[must_use]
    pub const fn forced_close_triggered(&self) -> bool {
        self.forced_close_triggered
    }

    /// Notify scheduler that a `<think>` opening tag was emitted.
    #[inline]
    pub fn enter_think(&mut self) {
        self.inside_think = true;
        self.low_entropy_streak = 0;
    }

    /// Notify scheduler that a `</think>` closing tag was emitted.
    #[inline]
    pub fn exit_think(&mut self) {
        self.inside_think = false;
        self.low_entropy_streak = 0;
    }

    /// Observe one decoded token's normalized entropy (`[0.0, 1.0]`) and return the `<think>`
    /// budget control action.
    #[must_use]
    pub fn observe_token(&mut self, norm_entropy: f32) -> ThinkingBudgetAction {
        if !self.inside_think {
            return ThinkingBudgetAction::Continue;
        }
        self.think_tokens_used = self.think_tokens_used.saturating_add(1);

        // Hard cap always wins unconditionally, even on non-finite telemetry.
        if self.think_tokens_used >= self.cfg.max_think_tokens {
            self.forced_close_triggered = true;
            return ThinkingBudgetAction::InjectThinkClose {
                reason: ThinkCloseReason::HardCapReached,
            };
        }

        // Non-finite entropy never poisons EMA; fail-closed if adaptive budget is reached.
        if !norm_entropy.is_finite() {
            self.low_entropy_streak = 0;
            if self.think_tokens_used >= self.current_budget {
                self.forced_close_triggered = true;
                return ThinkingBudgetAction::InjectThinkClose {
                    reason: ThinkCloseReason::NonFiniteBudgetFallback,
                };
            }
            return ThinkingBudgetAction::Continue;
        }

        let ent = norm_entropy.clamp(0.0, 1.0);
        if !self.ema_initialized {
            self.entropy_ema = ent;
            self.ema_initialized = true;
        } else {
            let a = self.cfg.entropy_ema_alpha;
            self.entropy_ema = (1.0 - a) * self.entropy_ema + a * ent;
        }

        if ent <= self.cfg.soft_close_entropy_threshold {
            self.low_entropy_streak = self.low_entropy_streak.saturating_add(1);
        } else {
            self.low_entropy_streak = 0;
        }

        if self.think_tokens_used >= self.cfg.min_think_tokens
            && self.low_entropy_streak >= self.cfg.low_entropy_streak_to_close
            && self.entropy_ema <= self.cfg.soft_close_entropy_threshold * 1.25
        {
            self.forced_close_triggered = true;
            return ThinkingBudgetAction::InjectThinkClose {
                reason: ThinkCloseReason::EntropyConverged,
            };
        }

        if self.think_tokens_used >= self.current_budget {
            let should_extend = self.current_budget < self.cfg.max_think_tokens
                && (ent >= self.cfg.high_entropy_extend_threshold
                    || self.entropy_ema >= self.cfg.high_entropy_extend_threshold);
            if should_extend {
                let new_budget = self
                    .current_budget
                    .saturating_add(self.cfg.extend_step_tokens)
                    .min(self.cfg.max_think_tokens);
                if new_budget > self.current_budget {
                    self.current_budget = new_budget;
                    self.total_extensions = self.total_extensions.saturating_add(1);
                    return ThinkingBudgetAction::ExtendBudget { new_budget };
                }
            }
            self.forced_close_triggered = true;
            return ThinkingBudgetAction::InjectThinkClose {
                reason: ThinkCloseReason::BudgetExhausted,
            };
        }

        ThinkingBudgetAction::Continue
    }
}

/// Configuration for [`UncertaintyTopKController`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UncertaintyTopKConfig {
    /// Base routed expert count (`K = 8`).
    pub base_top_k: usize,
    /// Escalated routed expert count on uncertain tokens (`K = 10`).
    pub escalated_top_k: usize,
    /// Normalized entropy threshold to enter escalation.
    pub enter_entropy_threshold: f32,
    /// Normalized entropy threshold below which escalation exits (hysteresis band).
    pub exit_entropy_threshold: f32,
    /// Top-1 probability below which escalation triggers.
    pub enter_top1_prob_below: f32,
    /// Routing dispersion above which escalation triggers.
    pub enter_dispersion_above: f32,
    /// Per-step latency guard (`ms`); exceeding it forces atomic fallback to `base_top_k`.
    pub step_latency_guard_ms: f64,
    /// Maximum escalated tokens permitted within a single turn.
    pub max_escalated_tokens_per_turn: usize,
    /// Cooldown tokens forced to `base_top_k` after a latency guard overrun.
    pub cooldown_tokens_after_overrun: u32,
}

impl Default for UncertaintyTopKConfig {
    fn default() -> Self {
        Self {
            base_top_k: DEFAULT_BASE_TOP_K,
            escalated_top_k: DEFAULT_ESCALATED_TOP_K,
            enter_entropy_threshold: DEFAULT_TOPK_ENTER_ENTROPY,
            exit_entropy_threshold: DEFAULT_TOPK_EXIT_ENTROPY,
            enter_top1_prob_below: DEFAULT_TOPK_ENTER_TOP1_BELOW,
            enter_dispersion_above: DEFAULT_TOPK_ENTER_DISPERSION_ABOVE,
            step_latency_guard_ms: DEFAULT_TOPK_LATENCY_GUARD_MS,
            max_escalated_tokens_per_turn: DEFAULT_TOPK_MAX_ESCALATED_PER_TURN,
            cooldown_tokens_after_overrun: DEFAULT_TOPK_OVERRUN_COOLDOWN_TOKENS,
        }
    }
}

impl UncertaintyTopKConfig {
    /// Sanitize thresholds fail-closed (`base_top_k >= 1`, `escalated_top_k >= base_top_k`,
    /// `exit_entropy <= enter_entropy`).
    #[must_use]
    pub fn sanitized(self) -> Self {
        let base = self.base_top_k.max(1);
        let esc = self.escalated_top_k.max(base);
        let enter_e = if self.enter_entropy_threshold.is_finite() {
            self.enter_entropy_threshold.clamp(0.0, 1.0)
        } else {
            DEFAULT_TOPK_ENTER_ENTROPY
        };
        let exit_e = if self.exit_entropy_threshold.is_finite() {
            self.exit_entropy_threshold.clamp(0.0, enter_e)
        } else {
            DEFAULT_TOPK_EXIT_ENTROPY.min(enter_e)
        };
        let top1_b = if self.enter_top1_prob_below.is_finite() {
            self.enter_top1_prob_below.clamp(0.0, 1.0)
        } else {
            DEFAULT_TOPK_ENTER_TOP1_BELOW
        };
        let disp_a = if self.enter_dispersion_above.is_finite() {
            self.enter_dispersion_above.clamp(0.0, 1.0)
        } else {
            DEFAULT_TOPK_ENTER_DISPERSION_ABOVE
        };
        let guard_ms = if self.step_latency_guard_ms.is_finite() && self.step_latency_guard_ms > 0.0 {
            self.step_latency_guard_ms
        } else {
            DEFAULT_TOPK_LATENCY_GUARD_MS
        };
        Self {
            base_top_k: base,
            escalated_top_k: esc,
            enter_entropy_threshold: enter_e,
            exit_entropy_threshold: exit_e,
            enter_top1_prob_below: top1_b,
            enter_dispersion_above: disp_a,
            step_latency_guard_ms: guard_ms,
            max_escalated_tokens_per_turn: self.max_escalated_tokens_per_turn,
            cooldown_tokens_after_overrun: self.cooldown_tokens_after_overrun,
        }
    }
}

/// Reason why [`UncertaintyTopKController`] selected or fell back to `base_top_k`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TopKFallbackReason {
    /// Escalated to `K = escalated_top_k`.
    None,
    /// Non-finite (`NaN`/`±Inf`) telemetry or negative latency forced atomic safe fallback.
    NonFiniteTelemetry,
    /// Step latency exceeded `step_latency_guard_ms`, forcing atomic fallback + cooldown.
    LatencyGuardOverrun,
    /// Per-turn escalation budget exhausted.
    TurnBudgetExhausted,
    /// Post-overrun hysteresis cooldown active.
    CooldownActive,
    /// Token uncertainty below hysteresis threshold.
    BelowHysteresisThreshold,
}

/// Routing `Top-K` decision returned by [`UncertaintyTopKController::observe_step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TopKEscalationDecision {
    pub active_top_k: usize,
    pub escalated: bool,
    pub fallback_reason: TopKFallbackReason,
}

impl TopKEscalationDecision {
    /// Returns `Some(active_top_k)` when escalated, or `None` when using model default `base_top_k`.
    #[inline]
    #[must_use]
    pub const fn override_top_k(self) -> Option<usize> {
        if self.escalated {
            Some(self.active_top_k)
        } else {
            None
        }
    }
}

/// Uncertainty-triggered MoE `Top-K` escalation controller (`K=8 -> K=10`) with hysteresis,
/// latency guard, per-turn escalation budget, and atomic safe fallback to `K=8`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UncertaintyTopKController {
    cfg: UncertaintyTopKConfig,
    is_escalated: bool,
    escalated_tokens_used: usize,
    cooldown_remaining: u32,
    latency_fallbacks: u64,
    nonfinite_fallbacks: u64,
}

impl Default for UncertaintyTopKController {
    fn default() -> Self {
        Self::new(UncertaintyTopKConfig::default())
    }
}

impl UncertaintyTopKController {
    /// Construct a new controller with sanitized configuration.
    #[must_use]
    pub fn new(cfg: UncertaintyTopKConfig) -> Self {
        Self {
            cfg: cfg.sanitized(),
            is_escalated: false,
            escalated_tokens_used: 0,
            cooldown_remaining: 0,
            latency_fallbacks: 0,
            nonfinite_fallbacks: 0,
        }
    }

    /// Construct a controller bound to a model's `base_top_k` (`escalated = base_top_k + 2`,
    /// e.g. `K=8 -> K=10`).
    #[must_use]
    pub fn for_base_top_k(base_top_k: usize) -> Self {
        let base = base_top_k.max(1);
        Self::new(UncertaintyTopKConfig {
            base_top_k: base,
            escalated_top_k: base.saturating_add(2),
            ..UncertaintyTopKConfig::default()
        })
    }

    /// Reset per-turn escalation counters and hysteresis state (`0 B` alloc).
    pub fn reset(&mut self) {
        self.is_escalated = false;
        self.escalated_tokens_used = 0;
        self.cooldown_remaining = 0;
        self.latency_fallbacks = 0;
        self.nonfinite_fallbacks = 0;
    }

    #[inline]
    #[must_use]
    pub const fn is_escalated(&self) -> bool {
        self.is_escalated
    }

    #[inline]
    #[must_use]
    pub const fn escalated_tokens_used(&self) -> usize {
        self.escalated_tokens_used
    }

    #[inline]
    #[must_use]
    pub const fn latency_fallbacks(&self) -> u64 {
        self.latency_fallbacks
    }

    #[inline]
    #[must_use]
    pub const fn nonfinite_fallbacks(&self) -> u64 {
        self.nonfinite_fallbacks
    }

    #[inline]
    #[must_use]
    pub const fn config(&self) -> UncertaintyTopKConfig {
        self.cfg
    }

    /// Evaluate the next token's routing `Top-K` with hysteresis and atomic fail-closed guards.
    #[must_use]
    pub fn observe_step(
        &mut self,
        norm_entropy: f32,
        top1_prob: f32,
        routing_dispersion: f32,
        last_step_ms: f64,
        max_experts: usize,
    ) -> TopKEscalationDecision {
        let cap = max_experts.max(1);
        let base_k = self.cfg.base_top_k.min(cap);
        let esc_k = self.cfg.escalated_top_k.min(cap);

        // 1. Atomic safe fallback on any non-finite telemetry or negative step latency.
        if !norm_entropy.is_finite()
            || !top1_prob.is_finite()
            || !routing_dispersion.is_finite()
            || !last_step_ms.is_finite()
            || last_step_ms < 0.0
        {
            self.is_escalated = false;
            self.nonfinite_fallbacks = self.nonfinite_fallbacks.saturating_add(1);
            return TopKEscalationDecision {
                active_top_k: base_k,
                escalated: false,
                fallback_reason: TopKFallbackReason::NonFiniteTelemetry,
            };
        }

        // 2. Atomic safe fallback + cooldown on latency guard overrun.
        if last_step_ms > self.cfg.step_latency_guard_ms {
            self.is_escalated = false;
            self.cooldown_remaining = self.cfg.cooldown_tokens_after_overrun;
            self.latency_fallbacks = self.latency_fallbacks.saturating_add(1);
            return TopKEscalationDecision {
                active_top_k: base_k,
                escalated: false,
                fallback_reason: TopKFallbackReason::LatencyGuardOverrun,
            };
        }

        // 3. Cooldown gate after latency overrun.
        if self.cooldown_remaining > 0 {
            self.cooldown_remaining -= 1;
            self.is_escalated = false;
            return TopKEscalationDecision {
                active_top_k: base_k,
                escalated: false,
                fallback_reason: TopKFallbackReason::CooldownActive,
            };
        }

        // 4. Per-turn escalation budget ceiling.
        if self.escalated_tokens_used >= self.cfg.max_escalated_tokens_per_turn || esc_k <= base_k {
            self.is_escalated = false;
            return TopKEscalationDecision {
                active_top_k: base_k,
                escalated: false,
                fallback_reason: TopKFallbackReason::TurnBudgetExhausted,
            };
        }

        // 5. Hysteresis enter/exit decision.
        let high_unc_enter = norm_entropy >= self.cfg.enter_entropy_threshold
            || top1_prob < self.cfg.enter_top1_prob_below
            || routing_dispersion > self.cfg.enter_dispersion_above;
        let stay_escalated = self.is_escalated
            && (norm_entropy >= self.cfg.exit_entropy_threshold
                || top1_prob < self.cfg.enter_top1_prob_below
                || routing_dispersion > self.cfg.enter_dispersion_above);

        if high_unc_enter || stay_escalated {
            self.is_escalated = true;
            self.escalated_tokens_used = self.escalated_tokens_used.saturating_add(1);
            TopKEscalationDecision {
                active_top_k: esc_k,
                escalated: true,
                fallback_reason: TopKFallbackReason::None,
            }
        } else {
            self.is_escalated = false;
            TopKEscalationDecision {
                active_top_k: base_k,
                escalated: false,
                fallback_reason: TopKFallbackReason::BelowHysteresisThreshold,
            }
        }
    }
}

