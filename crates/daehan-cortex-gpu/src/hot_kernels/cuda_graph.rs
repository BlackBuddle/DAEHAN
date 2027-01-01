// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Device-indirection `CUgraph` decode chain (`M18`) and lowest-priority `128-token`
//! micro-chunk prefill scheduler (`M19`) (pure acyclic leaf module: `100%` safe Rust, `0` `unsafe`).
//!
//! - [`DeviceIndirectionGraph`] owns device-resident `d_gpu_expert_ids` and `d_gpu_expert_count`
//!   buffers, captures/replays `100%`-GPU-resident decode graphs, and falls back deterministically
//!   to normal stream dispatch whenever a CPU cold expert split or dynamic shape change occurs
//!   (`0` deadlock risk: host cold-pool callbacks are NEVER captured inside a CUDA Graph).
//! - [`MicroChunkPrefillScheduler`] slices `L > 128` prefills into `PREFILL_MICRO_CHUNK_TOKENS`
//!   (`128`) micro-chunks on the lowest-priority CUDA stream with explicit preemption yield
//!   checks between every chunk.

/// Canonical prefill micro-chunk length (`128` tokens, `~3-5 ms` per chunk on `AD104`, `M19`).
pub const PREFILL_MICRO_CHUNK_TOKENS: usize = 128;
/// Maximum routed experts per layer supported in the device-indirection table.
pub const MAX_GRAPH_INDIRECTION_EXPERTS: usize = 16;
/// Upper safety bound on configurable micro-chunk size.
pub const MAX_PREFILL_MICRO_CHUNK_TOKENS: usize = 1024;

/// Opaque device buffer backing trait for [`DeviceIndirectionGraph`] (implemented for
/// `HotCortexPort` in `hot_kernels/runtime.rs` so `cuda_graph.rs` stays an acyclic leaf module).
pub trait GraphIndirectionBacking {
    type Error;
    fn alloc_graph_indirection_buf(&mut self, byte_len: usize) -> Result<u32, Self::Error>;
    fn free_graph_indirection_buf(&mut self, raw_buf_id: u32) -> Result<(), Self::Error>;
    fn upload_graph_indirection_sync(
        &mut self,
        raw_buf_id: u32,
        offset: usize,
        src: &[u8],
    ) -> Result<(), Self::Error>;
    fn upload_graph_indirection_async(
        &mut self,
        raw_buf_id: u32,
        offset: usize,
        src: &[u8],
        ring_slot: usize,
    ) -> Result<(), Self::Error>;
    fn graph_invalid_config_err() -> Self::Error;
    fn graph_layer_oob_err(layer_idx: usize, num_layers: usize) -> Self::Error;
}

/// Opaque captured graph handle ID stored by [`DeviceIndirectionGraph`] (maps 1:1 to `CudaGraphHandle`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GraphExecToken(pub u64);

/// State machine for [`DeviceIndirectionGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphCaptureState {
    Idle,
    Capturing,
    Ready,
    BypassedFallback,
}

/// Explicit fail-closed reason why a decode step bypassed `CUgraph` replay and used normal stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphFallbackReason {
    ColdExpertSplit,
    DynamicShapeChanged,
    GraphApiUnavailable,
    CaptureFailed,
    BuffersNotAllocated,
    UserBypass,
}

/// Structural signature that must remain invariant across `CUgraph` replays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceIndirectionSignature {
    pub num_layers: usize,
    pub hidden_dim: usize,
    pub top_k: usize,
    pub batch_m: usize,
    pub residency_epoch: u64,
}

/// Action chosen by [`DeviceIndirectionGraph::prepare_step`] for the current decode step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphStepDecision {
    /// Replay the already-instantiated `CUgraphExec` (`100%` GPU-resident, zero shape drift).
    ReplayGraph(Option<GraphExecToken>),
    /// Begin a new stream capture for the `100%` GPU-resident decode chain.
    CaptureGraph,
    /// Execute via normal non-blocking stream dispatch (guaranteed `0` deadlock on cold split).
    NormalStreamFallback(GraphFallbackReason),
}

/// Device-indirection `CUgraph` manager for `100%` GPU-resident decode chains (`M18`).
#[derive(Debug)]
pub struct DeviceIndirectionGraph {
    d_gpu_expert_ids: Option<u32>,
    d_gpu_expert_count: Option<u32>,
    allocated_layers: usize,
    allocated_top_k: usize,
    ring_cursor: usize,
    signature: Option<DeviceIndirectionSignature>,
    state: GraphCaptureState,
    graph_token: Option<GraphExecToken>,
    replay_count: u64,
    capture_count: u64,
    fallback_count: u64,
    last_fallback_reason: Option<GraphFallbackReason>,
}

impl Default for DeviceIndirectionGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl DeviceIndirectionGraph {
    /// Create an empty, unallocated [`DeviceIndirectionGraph`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            d_gpu_expert_ids: None,
            d_gpu_expert_count: None,
            allocated_layers: 0,
            allocated_top_k: 0,
            ring_cursor: 0,
            signature: None,
            state: GraphCaptureState::Idle,
            graph_token: None,
            replay_count: 0,
            capture_count: 0,
            fallback_count: 0,
            last_fallback_reason: None,
        }
    }

    /// Allocate device-resident `d_gpu_expert_ids` (`num_layers * top_k * 4 B`) and
    /// `d_gpu_expert_count` (`num_layers * 4 B`) buffers on `backing`.
    pub fn allocate_indirection_buffers<B: GraphIndirectionBacking + ?Sized>(
        &mut self,
        backing: &mut B,
        num_layers: usize,
        top_k: usize,
    ) -> Result<(), B::Error> {
        if num_layers == 0 || top_k == 0 || top_k > MAX_GRAPH_INDIRECTION_EXPERTS {
            return Err(B::graph_invalid_config_err());
        }
        if self.d_gpu_expert_ids.is_some()
            && self.allocated_layers == num_layers
            && self.allocated_top_k == top_k
        {
            return Ok(());
        }
        self.release(backing)?;

        let ids_bytes = num_layers
            .checked_mul(top_k)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(B::graph_invalid_config_err)?;
        let count_bytes = num_layers
            .checked_mul(4)
            .ok_or_else(B::graph_invalid_config_err)?;

        let ids_buf = backing.alloc_graph_indirection_buf(ids_bytes)?;
        let count_buf = match backing.alloc_graph_indirection_buf(count_bytes) {
            Ok(buf) => buf,
            Err(e) => {
                let _ = backing.free_graph_indirection_buf(ids_buf);
                return Err(e);
            }
        };
        let zero_ids = vec![0u8; ids_bytes];
        let zero_counts = vec![0u8; count_bytes];
        backing.upload_graph_indirection_sync(ids_buf, 0, &zero_ids)?;
        backing.upload_graph_indirection_sync(count_buf, 0, &zero_counts)?;

        self.d_gpu_expert_ids = Some(ids_buf);
        self.d_gpu_expert_count = Some(count_buf);
        self.allocated_layers = num_layers;
        self.allocated_top_k = top_k;
        self.state = GraphCaptureState::Idle;
        self.signature = None;
        self.graph_token = None;
        Ok(())
    }

    /// Raw device buffer ID holding per-layer resident GPU expert IDs (`u32[num_layers][top_k]`).
    #[inline]
    #[must_use]
    pub const fn d_gpu_expert_ids_raw(&self) -> Option<u32> {
        self.d_gpu_expert_ids
    }

    /// Raw device buffer ID holding per-layer resident GPU expert counts (`u32[num_layers]`).
    #[inline]
    #[must_use]
    pub const fn d_gpu_expert_count_raw(&self) -> Option<u32> {
        self.d_gpu_expert_count
    }

    #[inline]
    #[must_use]
    pub const fn state(&self) -> GraphCaptureState {
        self.state
    }

    #[inline]
    #[must_use]
    pub const fn replay_count(&self) -> u64 {
        self.replay_count
    }

    #[inline]
    #[must_use]
    pub const fn capture_count(&self) -> u64 {
        self.capture_count
    }

    #[inline]
    #[must_use]
    pub const fn fallback_count(&self) -> u64 {
        self.fallback_count
    }

    #[inline]
    #[must_use]
    pub const fn last_fallback_reason(&self) -> Option<GraphFallbackReason> {
        self.last_fallback_reason
    }

    #[inline]
    #[must_use]
    pub const fn graph_token(&self) -> Option<GraphExecToken> {
        self.graph_token
    }

    /// Asynchronously stage `layer_idx`'s resident GPU expert IDs and count into the device
    /// indirection buffers (`0` stream syncs).
    ///
    /// Returns `Ok(true)` if the layer is `100%` GPU-resident (graph-eligible), or `Ok(false)` if
    /// `has_cold_miss` is true — immediately switching to `BypassedFallback(ColdExpertSplit)` so
    /// CPU cold evaluation never deadlocks inside a captured CUDA graph.
    pub fn update_device_indirection<B: GraphIndirectionBacking + ?Sized>(
        &mut self,
        backing: &mut B,
        layer_idx: usize,
        resident_expert_ids: &[u32],
        has_cold_miss: bool,
    ) -> Result<bool, B::Error> {
        let (Some(ids_buf), Some(count_buf)) = (self.d_gpu_expert_ids, self.d_gpu_expert_count)
        else {
            return Err(B::graph_invalid_config_err());
        };
        if layer_idx >= self.allocated_layers {
            return Err(B::graph_layer_oob_err(layer_idx, self.allocated_layers));
        }
        if resident_expert_ids.len() > self.allocated_top_k {
            return Err(B::graph_invalid_config_err());
        }

        let mut packed_ids = [0u8; MAX_GRAPH_INDIRECTION_EXPERTS * 4];
        let row_bytes = self.allocated_top_k * 4;
        for (idx, &eid) in resident_expert_ids.iter().enumerate() {
            packed_ids[idx * 4..idx * 4 + 4].copy_from_slice(&eid.to_le_bytes());
        }
        let ids_off = layer_idx * row_bytes;
        let slot_a = self.ring_cursor;
        self.ring_cursor = self.ring_cursor.wrapping_add(1);
        backing.upload_graph_indirection_async(ids_buf, ids_off, &packed_ids[..row_bytes], slot_a)?;

        let count_bytes = (resident_expert_ids.len() as u32).to_le_bytes();
        let slot_b = self.ring_cursor;
        self.ring_cursor = self.ring_cursor.wrapping_add(1);
        backing.upload_graph_indirection_async(count_buf, layer_idx * 4, &count_bytes, slot_b)?;

        if has_cold_miss {
            self.record_fallback(GraphFallbackReason::ColdExpertSplit);
            return Ok(false);
        }
        Ok(true)
    }

    /// Decide whether the current decode step replays the captured graph, captures a fresh graph,
    /// or cleanly falls back to normal stream dispatch.
    pub fn prepare_step(
        &mut self,
        sig: DeviceIndirectionSignature,
        all_gpu_resident: bool,
        graph_supported: bool,
    ) -> GraphStepDecision {
        if self.d_gpu_expert_ids.is_none() || self.d_gpu_expert_count.is_none() {
            return self.record_fallback(GraphFallbackReason::BuffersNotAllocated);
        }
        if !all_gpu_resident {
            return self.record_fallback(GraphFallbackReason::ColdExpertSplit);
        }
        if !graph_supported {
            return self.record_fallback(GraphFallbackReason::GraphApiUnavailable);
        }

        if let Some(prev_sig) = self.signature {
            if prev_sig != sig {
                self.signature = Some(sig);
                self.graph_token = None;
                self.state = GraphCaptureState::BypassedFallback;
                self.fallback_count = self.fallback_count.saturating_add(1);
                self.last_fallback_reason = Some(GraphFallbackReason::DynamicShapeChanged);
                return GraphStepDecision::NormalStreamFallback(
                    GraphFallbackReason::DynamicShapeChanged,
                );
            }
            if self.state == GraphCaptureState::Ready {
                self.replay_count = self.replay_count.saturating_add(1);
                return GraphStepDecision::ReplayGraph(self.graph_token);
            }
        }

        self.signature = Some(sig);
        self.state = GraphCaptureState::Capturing;
        GraphStepDecision::CaptureGraph
    }

    /// Finalize a capture attempt: commits `Some(token)` on success, or falls back cleanly on `None`.
    pub fn finish_capture(&mut self, token: Option<GraphExecToken>) {
        match token {
            Some(tok) => {
                self.graph_token = Some(tok);
                self.state = GraphCaptureState::Ready;
                self.capture_count = self.capture_count.saturating_add(1);
                self.last_fallback_reason = None;
            }
            None => {
                self.graph_token = None;
                let _ = self.record_fallback(GraphFallbackReason::CaptureFailed);
            }
        }
    }

    /// Explicitly invalidate any captured graph (e.g., after elastic VRAM chunk resize or reset).
    pub fn invalidate(&mut self) -> Option<GraphExecToken> {
        self.state = GraphCaptureState::Idle;
        self.signature = None;
        self.graph_token.take()
    }

    /// Release device-indirection buffers cleanly on `backing`.
    pub fn release<B: GraphIndirectionBacking + ?Sized>(
        &mut self,
        backing: &mut B,
    ) -> Result<(), B::Error> {
        if let Some(ids) = self.d_gpu_expert_ids.take() {
            backing.free_graph_indirection_buf(ids)?;
        }
        if let Some(cnt) = self.d_gpu_expert_count.take() {
            backing.free_graph_indirection_buf(cnt)?;
        }
        self.allocated_layers = 0;
        self.allocated_top_k = 0;
        self.state = GraphCaptureState::Idle;
        self.signature = None;
        self.graph_token = None;
        Ok(())
    }

    fn record_fallback(&mut self, reason: GraphFallbackReason) -> GraphStepDecision {
        self.state = GraphCaptureState::BypassedFallback;
        self.fallback_count = self.fallback_count.saturating_add(1);
        self.last_fallback_reason = Some(reason);
        GraphStepDecision::NormalStreamFallback(reason)
    }
}

/// One prefill micro-chunk descriptor emitted by [`MicroChunkPrefillScheduler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillChunkSlice {
    pub chunk_index: usize,
    pub token_start: usize,
    pub token_end: usize,
    pub token_count: usize,
    pub use_low_priority_stream: bool,
}

/// Preemption yield decision evaluated between `128-token` micro-chunks (`M19`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreemptionAction {
    /// Continue immediately with the next micro-chunk.
    Continue,
    /// Yield GPU SM time to higher-priority desktop/vision/RT work and pause cleanly at boundary.
    YieldAndPause,
    /// Abort remaining prefill chunks cleanly.
    Abort,
}

/// Telemetry returned by [`MicroChunkPrefillScheduler::execute_with_preemption`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MicroChunkPrefillReport {
    pub total_tokens: usize,
    pub processed_tokens: usize,
    pub completed_chunks: usize,
    pub total_chunks: usize,
    pub yielded_early: bool,
    pub preemption_checks: usize,
    pub used_low_priority_stream: bool,
}

/// Lowest-priority stream `128-token` micro-chunk prefill scheduler (`M19`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MicroChunkPrefillScheduler {
    chunk_tokens: usize,
    low_priority_stream: bool,
}

impl Default for MicroChunkPrefillScheduler {
    fn default() -> Self {
        Self {
            chunk_tokens: PREFILL_MICRO_CHUNK_TOKENS,
            low_priority_stream: true,
        }
    }
}

impl MicroChunkPrefillScheduler {
    /// Create a validated micro-chunk scheduler (`1 <= chunk_tokens <= 1024`).
    pub fn new(chunk_tokens: usize, low_priority_stream: bool) -> Result<Self, &'static str> {
        if chunk_tokens == 0 || chunk_tokens > MAX_PREFILL_MICRO_CHUNK_TOKENS {
            return Err("invalid prefill micro-chunk token count");
        }
        Ok(Self {
            chunk_tokens,
            low_priority_stream,
        })
    }

    #[inline]
    #[must_use]
    pub const fn chunk_tokens(&self) -> usize {
        self.chunk_tokens
    }

    #[inline]
    #[must_use]
    pub const fn uses_low_priority_stream(&self) -> bool {
        self.low_priority_stream
    }

    /// Partition `total_tokens` into micro-chunks of at most `self.chunk_tokens` (`128` default).
    #[must_use]
    pub fn plan_chunks(&self, total_tokens: usize) -> Vec<PrefillChunkSlice> {
        if total_tokens == 0 {
            return Vec::new();
        }
        let n_chunks = total_tokens.div_ceil(self.chunk_tokens);
        let mut out = Vec::with_capacity(n_chunks);
        let mut start = 0usize;
        let mut idx = 0usize;
        while start < total_tokens {
            let end = (start + self.chunk_tokens).min(total_tokens);
            out.push(PrefillChunkSlice {
                chunk_index: idx,
                token_start: start,
                token_end: end,
                token_count: end - start,
                use_low_priority_stream: self.low_priority_stream,
            });
            start = end;
            idx += 1;
        }
        out
    }

    /// Execute `total_tokens` across `<= chunk_tokens` slices, evaluating `should_preempt` between
    /// every chunk so high-priority desktop/vision/RT tasks can preempt background prefills cleanly.
    pub fn execute_with_preemption<F, P, E>(
        &self,
        total_tokens: usize,
        mut should_preempt: P,
        mut run_chunk: F,
    ) -> Result<MicroChunkPrefillReport, E>
    where
        P: FnMut(usize, usize) -> PreemptionAction,
        F: FnMut(PrefillChunkSlice) -> Result<(), E>,
    {
        let chunks = self.plan_chunks(total_tokens);
        let total_chunks = chunks.len();
        let mut processed_tokens = 0usize;
        let mut completed_chunks = 0usize;
        let mut preemption_checks = 0usize;
        let mut yielded_early = false;

        for (i, slice) in chunks.into_iter().enumerate() {
            run_chunk(slice)?;
            processed_tokens = slice.token_end;
            completed_chunks += 1;

            if i + 1 < total_chunks {
                preemption_checks += 1;
                match should_preempt(slice.chunk_index, processed_tokens) {
                    PreemptionAction::Continue => {}
                    PreemptionAction::YieldAndPause | PreemptionAction::Abort => {
                        yielded_early = true;
                        break;
                    }
                }
            }
        }

        Ok(MicroChunkPrefillReport {
            total_tokens,
            processed_tokens,
            completed_chunks,
            total_chunks,
            yielded_early,
            preemption_checks,
            used_low_priority_stream: self.low_priority_stream,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[derive(Default)]
    struct MemBacking {
        next_id: u32,
        bufs: HashMap<u32, Vec<u8>>,
    }

    impl GraphIndirectionBacking for MemBacking {
        type Error = &'static str;
        fn alloc_graph_indirection_buf(&mut self, byte_len: usize) -> Result<u32, Self::Error> {
            self.next_id += 1;
            self.bufs.insert(self.next_id, vec![0u8; byte_len]);
            Ok(self.next_id)
        }
        fn free_graph_indirection_buf(&mut self, raw_buf_id: u32) -> Result<(), Self::Error> {
            self.bufs.remove(&raw_buf_id).map(|_| ()).ok_or("missing")
        }
        fn upload_graph_indirection_sync(
            &mut self,
            raw_buf_id: u32,
            offset: usize,
            src: &[u8],
        ) -> Result<(), Self::Error> {
            let dst = self.bufs.get_mut(&raw_buf_id).ok_or("missing")?;
            dst[offset..offset + src.len()].copy_from_slice(src);
            Ok(())
        }
        fn upload_graph_indirection_async(
            &mut self,
            raw_buf_id: u32,
            offset: usize,
            src: &[u8],
            _ring_slot: usize,
        ) -> Result<(), Self::Error> {
            self.upload_graph_indirection_sync(raw_buf_id, offset, src)
        }
        fn graph_invalid_config_err() -> Self::Error {
            "invalid config"
        }
        fn graph_layer_oob_err(_layer_idx: usize, _num_layers: usize) -> Self::Error {
            "layer oob"
        }
    }

    #[test]
    fn test_device_indirection_graph_capture_replay_and_cold_split_fallback() {
        let mut backing = MemBacking::default();
        let mut graph = DeviceIndirectionGraph::new();
        let sig = DeviceIndirectionSignature {
            num_layers: 4,
            hidden_dim: 2048,
            top_k: 8,
            batch_m: 1,
            residency_epoch: 1,
        };
        assert_eq!(
            graph.prepare_step(sig, true, true),
            GraphStepDecision::NormalStreamFallback(GraphFallbackReason::BuffersNotAllocated)
        );

        graph
            .allocate_indirection_buffers(&mut backing, 4, 8)
            .expect("alloc indirection");
        assert!(graph.d_gpu_expert_ids_raw().is_some());
        assert!(graph.d_gpu_expert_count_raw().is_some());

        let ok = graph
            .update_device_indirection(&mut backing, 0, &[3, 7, 19, 42, 55, 88, 91, 102], false)
            .expect("stage ids");
        assert!(ok);
        assert_eq!(
            graph.prepare_step(sig, true, true),
            GraphStepDecision::CaptureGraph
        );
        graph.finish_capture(Some(GraphExecToken(1)));
        assert_eq!(graph.state(), GraphCaptureState::Ready);
        assert_eq!(graph.capture_count(), 1);

        assert_eq!(
            graph.prepare_step(sig, true, true),
            GraphStepDecision::ReplayGraph(Some(GraphExecToken(1)))
        );
        assert_eq!(graph.replay_count(), 1);

        let ids_raw = &backing.bufs[&graph.d_gpu_expert_ids_raw().unwrap()];
        assert_eq!(u32::from_le_bytes(ids_raw[0..4].try_into().unwrap()), 3);
        assert_eq!(u32::from_le_bytes(ids_raw[28..32].try_into().unwrap()), 102);
        let cnt_raw = &backing.bufs[&graph.d_gpu_expert_count_raw().unwrap()];
        assert_eq!(u32::from_le_bytes(cnt_raw[0..4].try_into().unwrap()), 8);

        // Cold split MUST bypass graph cleanly with zero deadlock risk
        let ok_cold = graph
            .update_device_indirection(&mut backing, 1, &[3, 7], true)
            .expect("stage cold split");
        assert!(!ok_cold);
        assert_eq!(
            graph.prepare_step(sig, false, true),
            GraphStepDecision::NormalStreamFallback(GraphFallbackReason::ColdExpertSplit)
        );
        assert_eq!(
            graph.last_fallback_reason(),
            Some(GraphFallbackReason::ColdExpertSplit)
        );

        // Dynamic shape change (batch_m 1 -> 4) MUST invalidate & fall back cleanly
        let sig_m4 = DeviceIndirectionSignature { batch_m: 4, ..sig };
        assert_eq!(
            graph.prepare_step(sig_m4, true, true),
            GraphStepDecision::NormalStreamFallback(GraphFallbackReason::DynamicShapeChanged)
        );
        assert_eq!(
            graph.prepare_step(sig_m4, true, true),
            GraphStepDecision::CaptureGraph
        );
        // Capture failure cleanly transitions to BypassedFallback(CaptureFailed)
        graph.finish_capture(None);
        assert_eq!(
            graph.last_fallback_reason(),
            Some(GraphFallbackReason::CaptureFailed)
        );

        graph.release(&mut backing).expect("release");
        assert!(backing.bufs.is_empty());
    }

    #[test]
    fn test_micro_chunk_prefill_scheduler_128_and_preemption_yield() {
        let sched = MicroChunkPrefillScheduler::default();
        assert_eq!(sched.chunk_tokens(), PREFILL_MICRO_CHUNK_TOKENS);
        assert!(sched.uses_low_priority_stream());

        let chunks = sched.plan_chunks(400);
        assert_eq!(chunks.len(), 4);
        assert_eq!((chunks[0].token_start, chunks[0].token_end), (0, 128));
        assert_eq!((chunks[3].token_start, chunks[3].token_end), (384, 400));

        let mut seen = Vec::new();
        let rep: MicroChunkPrefillReport = sched
            .execute_with_preemption(
                400,
                |chunk_idx, _done| {
                    if chunk_idx == 1 {
                        PreemptionAction::YieldAndPause
                    } else {
                        PreemptionAction::Continue
                    }
                },
                |slice| -> Result<(), ()> {
                    seen.push((slice.token_start, slice.token_end));
                    Ok(())
                },
            )
            .expect("sched");
        assert!(rep.yielded_early);
        assert_eq!(rep.completed_chunks, 2);
        assert_eq!(rep.processed_tokens, 256);
        assert_eq!(rep.preemption_checks, 2);
        assert_eq!(seen, vec![(0, 128), (128, 256)]);

        let full: MicroChunkPrefillReport = sched
            .execute_with_preemption(
                300,
                |_, _| PreemptionAction::Continue,
                |_| -> Result<(), ()> { Ok(()) },
            )
            .expect("full");
        assert!(!full.yielded_early);
        assert_eq!(full.completed_chunks, 3);
        assert_eq!(full.processed_tokens, 300);
    }
}
