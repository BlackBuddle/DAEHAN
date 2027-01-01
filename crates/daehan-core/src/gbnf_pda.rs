// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Bounded byte-level `GBNF-PDA` (`Colibri grammar.h` semantics) for `0-FLOP` deterministic
//! forced-span speculative drafting (`M25`, `#![forbid(unsafe_code)]`, `0` OS/FS/net).
//!
//! Guarantees fail-closed bounded execution (`GR_MAX_RULES`, `GR_MAX_STACKS`, `GR_MAX_DEPTH`,
//! `GR_MAX_WORK`): exponential alternation or left recursion immediately trips `alive = false`
//! without hanging or mutating target greedy/sampled output.

pub use crate::gbnf_parser::{ByteSet, GbnfError, GbnfGrammar, GR_MAX_RULES};

use crate::gbnf_parser::Elem;

/// Maximum simultaneous active PDA stacks after deduplication.
pub const GR_MAX_STACKS: usize = 64;
/// Maximum call-frame nesting depth per PDA stack (tail-call optimized for `*`/`+` loops).
pub const GR_MAX_DEPTH: usize = 64;
/// Maximum epsilon-closure work units per advance step before fail-closed shutoff.
pub const GR_MAX_WORK: usize = 65_536;
/// Default rolling acceptance floor below which adaptive grammar drafting shuts off cleanly.
pub const GBNF_ADAPTIVE_MIN_ACCEPTANCE: f64 = 0.50;
/// Default minimum proposed draft tokens before adaptive acceptance shutoff can trip.
pub const GBNF_ADAPTIVE_MIN_WINDOW: usize = 8;
/// Default sliding window size (tokens) for adaptive grammar acceptance tracking.
pub const GBNF_ADAPTIVE_WINDOW_CAP: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Frame {
    rule: u16,
    alt: u16,
    elem: u16,
}

/// Bounded set-of-stacks byte-level PDA state (`GR_MAX_STACKS`, `GR_MAX_DEPTH`, `GR_MAX_WORK`).
#[derive(Debug, Clone)]
pub struct GbnfPdaState {
    grammar: GbnfGrammar,
    stacks: Vec<Vec<Frame>>,
    can_terminate: bool,
    alive: bool,
    last_work: usize,
}

impl GbnfGrammar {
    /// Create an armed initial PDA state starting at `root`.
    #[must_use]
    pub fn start_pda(&self) -> GbnfPdaState {
        GbnfPdaState::new(self)
    }
}

impl GbnfPdaState {
    #[must_use]
    pub fn new(grammar: &GbnfGrammar) -> Self {
        let mut st = Self {
            grammar: grammar.clone(),
            stacks: Vec::new(),
            can_terminate: false,
            alive: true,
            last_work: 0,
        };
        let root_id = st.grammar.root_id();
        if st.grammar.rule_count() == 0 || (root_id as usize) >= st.grammar.rule_count() {
            st.alive = false;
            return st;
        }
        let alts_len = st.grammar.rules[root_id as usize].alts.len();
        let mut seeds = Vec::with_capacity(alts_len);
        for alt in 0..alts_len {
            seeds.push(vec![Frame {
                rule: root_id,
                alt: alt as u16,
                elem: 0,
            }]);
        }
        st.expand_stacks(seeds);
        st
    }

    #[inline]
    #[must_use]
    pub const fn is_alive(&self) -> bool {
        self.alive
    }

    #[inline]
    #[must_use]
    pub const fn can_terminate(&self) -> bool {
        self.alive && self.can_terminate
    }

    #[inline]
    #[must_use]
    pub fn active_stack_count(&self) -> usize {
        self.stacks.len()
    }

    #[inline]
    #[must_use]
    pub const fn last_work_units(&self) -> usize {
        self.last_work
    }

    /// Return the union of all legal next bytes across active PDA stacks (empty if `!alive`).
    #[must_use]
    pub fn allowed_bytes(&self) -> ByteSet {
        if !self.alive {
            return ByteSet::empty();
        }
        let mut mask = ByteSet::empty();
        for stack in &self.stacks {
            if let Some(top) = stack.last() {
                let elems = &self.grammar.rules[top.rule as usize].alts[top.alt as usize];
                if let Some(Elem::Byte(bs)) = elems.get(top.elem as usize) {
                    mask.union_with(bs);
                }
            }
        }
        mask
    }

    /// Advance the PDA by one committed byte. Sets `alive = false` fail-closed on mismatch or budget overflow.
    pub fn feed_byte(&mut self, b: u8) -> bool {
        if !self.alive {
            return false;
        }
        let mut seeds = Vec::new();
        for stack in &self.stacks {
            let Some(&top) = stack.last() else { continue };
            let elems = &self.grammar.rules[top.rule as usize].alts[top.alt as usize];
            if let Some(Elem::Byte(bs)) = elems.get(top.elem as usize) {
                if bs.contains(b) {
                    let mut next = stack.clone();
                    next.pop();
                    if (top.elem as usize) + 1 < elems.len() {
                        next.push(Frame {
                            rule: top.rule,
                            alt: top.alt,
                            elem: top.elem + 1,
                        });
                    }
                    seeds.push(next);
                }
            }
        }
        if seeds.is_empty() {
            self.alive = false;
            self.can_terminate = false;
            self.stacks.clear();
            return false;
        }
        self.expand_stacks(seeds);
        self.alive
    }

    /// Feed a slice of committed bytes sequentially; returns `true` iff PDA remains alive.
    pub fn feed_bytes(&mut self, bytes: &[u8]) -> bool {
        for &b in bytes {
            if !self.feed_byte(b) {
                return false;
            }
        }
        self.alive
    }

    /// Compute the deterministic `0-FLOP` forced byte prefix strictly while there is **exactly 1**
    /// legal next byte and the parse is non-terminable (`!can_terminate`).
    #[must_use]
    pub fn forced_span(&self, max_bytes: usize) -> Vec<u8> {
        if !self.alive || max_bytes == 0 {
            return Vec::new();
        }
        let mut sim = self.clone();
        let mut span = Vec::with_capacity(max_bytes.min(64));
        while span.len() < max_bytes {
            if !sim.alive || sim.can_terminate {
                break;
            }
            let mask = sim.allowed_bytes();
            let Some(b) = mask.single_byte() else {
                break;
            };
            span.push(b);
            if !sim.feed_byte(b) {
                break;
            }
        }
        span
    }

    fn expand_stacks(&mut self, mut worklist: Vec<Vec<Frame>>) {
        let mut ready: Vec<Vec<Frame>> = Vec::new();
        let mut can_term = false;
        let mut work = 0usize;

        while let Some(mut stack) = worklist.pop() {
            work += 1;
            if work > GR_MAX_WORK {
                self.shutoff(work);
                return;
            }
            while let Some(&top) = stack.last() {
                let elems = &self.grammar.rules[top.rule as usize].alts[top.alt as usize];
                if (top.elem as usize) >= elems.len() {
                    stack.pop();
                } else {
                    break;
                }
            }
            let Some(&top) = stack.last() else {
                can_term = true;
                continue;
            };
            let elems = &self.grammar.rules[top.rule as usize].alts[top.alt as usize];
            match elems[top.elem as usize] {
                Elem::Byte(_) => {
                    if !ready.contains(&stack) {
                        if ready.len() >= GR_MAX_STACKS {
                            self.shutoff(work);
                            return;
                        }
                        ready.push(stack);
                    }
                }
                Elem::RuleRef(target_rule) => {
                    stack.pop();
                    // Tail-call optimization: only push return continuation when non-tail.
                    if (top.elem as usize) + 1 < elems.len() {
                        stack.push(Frame {
                            rule: top.rule,
                            alt: top.alt,
                            elem: top.elem + 1,
                        });
                    }
                    if stack.len() >= GR_MAX_DEPTH {
                        self.shutoff(work);
                        return;
                    }
                    let alts_len = self.grammar.rules[target_rule as usize].alts.len();
                    for alt in (0..alts_len).rev() {
                        let mut child = stack.clone();
                        child.push(Frame {
                            rule: target_rule,
                            alt: alt as u16,
                            elem: 0,
                        });
                        worklist.push(child);
                        if worklist.len() > GR_MAX_WORK {
                            self.shutoff(work);
                            return;
                        }
                    }
                }
            }
        }

        self.last_work = work;
        self.can_terminate = can_term;
        self.stacks = ready;
        self.alive = can_term || !self.stacks.is_empty();
    }

    fn shutoff(&mut self, work: usize) {
        self.alive = false;
        self.can_terminate = false;
        self.stacks.clear();
        self.last_work = work;
    }
}

/// Arming policy for [`GbnfDraftController`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GbnfArmMode {
    /// Arm immediately at byte `0` of generation.
    Immediate,
    /// Remain dormant until a committed byte matches the grammar's initial legal set (e.g. `{`
    /// after a `<think>...</think>` block).
    LazyOnLegalStart,
}

/// Lossless `0-FLOP` GBNF forced-span draft controller with lazy arming, desync-tolerant reset,
/// and adaptive `< 50%` acceptance shutoff (`M25`).
#[derive(Debug, Clone)]
pub struct GbnfDraftController {
    grammar: GbnfGrammar,
    start_bytes: ByteSet,
    arm_mode: GbnfArmMode,
    pda: Option<GbnfPdaState>,
    desync_resets: u32,
    max_desync_resets: u32,
    adaptive_shutoff: bool,
    window_history: Vec<bool>,
    window_cap: usize,
    min_window_samples: usize,
    min_acceptance_ratio: f64,
}

impl GbnfDraftController {
    #[must_use]
    pub fn new(grammar: GbnfGrammar, arm_mode: GbnfArmMode) -> Self {
        let initial = grammar.start_pda();
        let start_bytes = initial.allowed_bytes();
        let pda = match arm_mode {
            GbnfArmMode::Immediate => Some(initial),
            GbnfArmMode::LazyOnLegalStart => None,
        };
        Self {
            grammar,
            start_bytes,
            arm_mode,
            pda,
            desync_resets: 0,
            max_desync_resets: 4,
            adaptive_shutoff: false,
            window_history: Vec::with_capacity(GBNF_ADAPTIVE_WINDOW_CAP),
            window_cap: GBNF_ADAPTIVE_WINDOW_CAP,
            min_window_samples: GBNF_ADAPTIVE_MIN_WINDOW,
            min_acceptance_ratio: GBNF_ADAPTIVE_MIN_ACCEPTANCE,
        }
    }

    #[must_use]
    pub fn with_adaptive_window(
        mut self,
        window_cap: usize,
        min_window_samples: usize,
        min_acceptance_ratio: f64,
    ) -> Self {
        self.window_cap = window_cap.max(1);
        self.min_window_samples = min_window_samples.max(1).min(self.window_cap);
        self.min_acceptance_ratio = if min_acceptance_ratio.is_finite() {
            min_acceptance_ratio.clamp(0.0, 1.0)
        } else {
            GBNF_ADAPTIVE_MIN_ACCEPTANCE
        };
        self
    }

    #[inline]
    #[must_use]
    pub const fn is_shutoff(&self) -> bool {
        self.adaptive_shutoff
    }

    #[inline]
    #[must_use]
    pub const fn is_armed(&self) -> bool {
        self.pda.is_some()
    }

    #[inline]
    #[must_use]
    pub const fn desync_resets(&self) -> u32 {
        self.desync_resets
    }

    #[must_use]
    pub fn rolling_acceptance_ratio(&self) -> f64 {
        if self.window_history.is_empty() {
            return 1.0;
        }
        let acc = self.window_history.iter().filter(|&&ok| ok).count();
        (acc as f64) / (self.window_history.len() as f64)
    }

    /// Observe bytes committed by the target model (never mutates target output; handles lazy arming
    /// and desync-tolerant resets cleanly).
    pub fn observe_committed_bytes(&mut self, bytes: &[u8]) {
        if self.adaptive_shutoff {
            return;
        }
        for &b in bytes {
            if self.pda.is_none() {
                if self.arm_mode == GbnfArmMode::LazyOnLegalStart && self.start_bytes.contains(b) {
                    let mut fresh = self.grammar.start_pda();
                    if fresh.feed_byte(b) {
                        self.pda = Some(fresh);
                    }
                }
                continue;
            }
            let alive = self.pda.as_mut().is_some_and(|p| p.feed_byte(b));
            if !alive {
                self.desync_resets = self.desync_resets.saturating_add(1);
                if self.desync_resets > self.max_desync_resets {
                    self.pda = None;
                    self.adaptive_shutoff = true;
                    return;
                }
                self.pda = match self.arm_mode {
                    GbnfArmMode::Immediate => Some(self.grammar.start_pda()),
                    GbnfArmMode::LazyOnLegalStart => {
                        if self.start_bytes.contains(b) {
                            let mut fresh = self.grammar.start_pda();
                            if fresh.feed_byte(b) {
                                Some(fresh)
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                };
            }
        }
    }

    /// Record verification outcome for proposed grammar draft tokens; cleanly disables future
    /// grammar drafts if rolling acceptance drops below `min_acceptance_ratio` (`< 0.50`).
    pub fn record_draft_verification(&mut self, proposed_tokens: usize, accepted_tokens: usize) {
        if proposed_tokens == 0 || self.adaptive_shutoff {
            return;
        }
        let clamped_acc = accepted_tokens.min(proposed_tokens);
        for i in 0..proposed_tokens {
            if self.window_history.len() >= self.window_cap {
                self.window_history.remove(0);
            }
            self.window_history.push(i < clamped_acc);
        }
        if self.window_history.len() >= self.min_window_samples
            && self.rolling_acceptance_ratio() < self.min_acceptance_ratio
        {
            self.adaptive_shutoff = true;
            self.pda = None;
        }
    }

    /// Query the deterministic `0-FLOP` forced byte span at the current PDA position.
    #[must_use]
    pub fn forced_byte_span(&self, max_bytes: usize) -> Vec<u8> {
        if self.adaptive_shutoff {
            return Vec::new();
        }
        self.pda
            .as_ref()
            .map_or_else(Vec::new, |p| p.forced_span(max_bytes))
    }

    /// Convert the current forced byte span into complete draft token IDs using a longest-prefix
    /// byte-to-token matcher `match_prefix(remaining_bytes) -> Option<(token_id, consumed_len)>`.
    #[must_use]
    pub fn propose_draft_tokens<F>(
        &self,
        max_tokens: usize,
        max_bytes: usize,
        mut match_prefix: F,
    ) -> Vec<u32>
    where
        F: FnMut(&[u8]) -> Option<(u32, usize)>,
    {
        if max_tokens == 0 || self.adaptive_shutoff {
            return Vec::new();
        }
        let span = self.forced_byte_span(max_bytes);
        if span.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(max_tokens.min(16));
        let mut offset = 0usize;
        while offset < span.len() && out.len() < max_tokens {
            let Some((tok_id, consumed)) = match_prefix(&span[offset..]) else {
                break;
            };
            if consumed == 0 || offset + consumed > span.len() {
                break;
            }
            out.push(tok_id);
            offset += consumed;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_forced_span_and_escapes_zero_flop() {
        let g = GbnfGrammar::parse(
            r#"
            # Simple structured JSON line
            root ::= "{\"key\":\"" [a-z]+ "\",\"val\":" [0-9]+ "}\n"
            "#,
        )
        .expect("parse grammar");
        let mut pda = g.start_pda();
        assert!(pda.is_alive());
        assert!(!pda.can_terminate());
        assert_eq!(pda.forced_span(64), b"{\"key\":\"");

        assert!(pda.feed_bytes(b"{\"key\":\"abc"));
        assert!(pda.forced_span(16).is_empty());
        assert!(pda.feed_byte(b'"'));
        assert_eq!(pda.forced_span(64), b",\"val\":");

        assert!(pda.feed_bytes(b",\"val\":42"));
        assert!(pda.feed_byte(b'}'));
        assert_eq!(pda.forced_span(8), b"\n");
        assert!(pda.feed_byte(b'\n'));
        assert!(pda.can_terminate());
        assert!(pda.forced_span(8).is_empty());
    }

    #[test]
    fn test_exponential_alternation_and_left_recursion_fail_closed_without_hang() {
        let left_rec = GbnfGrammar::parse(r#"root ::= root "a" | "a""#).expect("parse");
        let pda_lr = left_rec.start_pda();
        assert!(!pda_lr.is_alive(), "left recursion must fail-closed");

        let exp_src = format!(
            "root ::= {} \"z\"",
            (0..20)
                .map(|_| "(\"a\" | \"a\" \"\")")
                .collect::<Vec<_>>()
                .join(" ")
        );
        let exp = GbnfGrammar::parse(&exp_src).expect("parse exp");
        let pda_exp = exp.start_pda();
        assert!(pda_exp.last_work_units() <= GR_MAX_WORK + 1);
        assert!(!pda_exp.is_alive() || pda_exp.active_stack_count() <= GR_MAX_STACKS);
    }

    #[test]
    fn test_tail_call_optimized_long_repetition_does_not_overflow_depth() {
        let g = GbnfGrammar::parse(r#"root ::= "\"" [^"\\\x00-\x1f]* "\"""#).expect("parse");
        let mut pda = g.start_pda();
        assert!(pda.feed_byte(b'"'));
        let long_payload = vec![b'x'; 512];
        assert!(pda.feed_bytes(&long_payload));
        assert!(pda.feed_byte(b'"'));
        assert!(pda.can_terminate());
    }

    #[test]
    fn test_lazy_arming_desync_reset_and_adaptive_shutoff_lossless() {
        let g = GbnfGrammar::parse(r#"root ::= "{\"ok\":true}""#).expect("parse");
        let mut ctl = GbnfDraftController::new(g, GbnfArmMode::LazyOnLegalStart)
            .with_adaptive_window(16, 8, 0.50);

        ctl.observe_committed_bytes(b"<think>planning</think>\n");
        assert!(!ctl.is_armed());
        assert!(ctl.forced_byte_span(16).is_empty());

        ctl.observe_committed_bytes(b"{");
        assert!(ctl.is_armed());
        assert_eq!(ctl.forced_byte_span(32), b"\"ok\":true}");

        ctl.observe_committed_bytes(b"!");
        assert_eq!(ctl.desync_resets(), 1);
        assert!(!ctl.is_shutoff());

        ctl.observe_committed_bytes(b"{");
        assert!(ctl.is_armed());

        ctl.record_draft_verification(4, 2);
        assert!(!ctl.is_shutoff());
        ctl.record_draft_verification(4, 1);
        assert!(ctl.is_shutoff());
        assert!(ctl.forced_byte_span(32).is_empty());
    }
}
