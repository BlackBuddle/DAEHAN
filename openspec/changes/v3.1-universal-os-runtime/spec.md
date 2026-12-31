<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# OpenSpec Change: `v3.1-universal-os-runtime` (Locked Wave 0 Contract)

- **Status**: Locked (`2026-12-15`, `docs/ETHOS.md` Clauses 13–14)
- **Target Workspace**: `7-Crate` HPE-BrainOS (`DAEHAN v3.1`, `0` external crates, `5/7` `#![forbid(unsafe_code)]`, dual `unsafe` quarantine in 5 whitelisted files)
- **Execution Waves**:
  - **Wave 1A** (`daehan-contract`, `daehan-core`, `daehan-slab`) — runs in parallel with Wave 1B
  - **Wave 1B** (`daehan-cortex-gpu`) — runs in parallel with Wave 1A
  - **Wave 2** (`daehand`, `daehanctl`, scripts/docs) — integrates Wave 1A + Wave 1B on `main`

---

## 0. Non-Negotiable T0 Invariants Across All Waves

1. **Zero External Dependencies**: Every `crates/*/Cargo.toml` uses pure Rust `core`/`std` + downward workspace crates (`daehan-contract` -> `daehan-core` -> `{daehan-slab, daehan-cortex-gpu, daehan-gate}` -> `daehand` -> `daehanctl`).
2. **Pure Core (`0` OS/FFI)**: `crates/daehan-contract/src/**/*.rs` and `crates/daehan-core/src/**/*.rs` contain `0` occurrences of `std::fs`, `std::net`, `std::process`, `std::os::`, or `extern "C"`.
3. **Dual Unsafe Quarantine**: `unsafe` and `allow(unsafe_code)` are permitted ONLY in:
   - `crates/daehan-slab/src/aligned_arena.rs`
   - `crates/daehan-slab/src/simd_avx2.rs`
   - `crates/daehan-slab/src/simd_avx512.rs`
   - `crates/daehan-slab/tests/zero_alloc_hotloop.rs`
   - `crates/daehan-cortex-gpu/src/cuda_driver_ffi.rs`
4. **Zero Shell & Hygiene**: `0` shell invocations (`sh`/`bash`/`cmd`/`powershell`), `0` retired format tokens in non-comment Rust code, and `0` forbidden leak/license tokens (`python scripts/t0_boundary_check.py` MUST exit `0`).

---

## 1. Framed Large IPC & Streaming Wire Contract (`crates/daehan-contract/src/ipc.rs`)

### 1.1 Wire Constants & Backward Compatibility
All existing single-slot (`<= 4096 B`) packet formats (`IpcPromptPacket` `DHPR`, `IpcResponsePacket` `DHRS`, `IpcControlPacket` `DHCT`) and `IpcSlotHeader` remain **100% unchanged** so single-packet callers continue to work without modification. Each physical `SharedIpcRing` slot remains `4096 B` (`IPC_PACKET_MAX_BYTES`), and payloads up to `4 MiB` (`IPC_MAX_MESSAGE_BYTES`) are segmented into `<= 4096 B` CRC32C-verified frames.

```rust
/// Existing single-slot wire ceiling (preserved unchanged).
pub const IPC_PACKET_MAX_BYTES: usize = 4096;
/// Maximum assembled multi-frame IPC payload size (`4 MiB = 4,194,304 B`).
pub const IPC_MAX_MESSAGE_BYTES: usize = 4 * 1024 * 1024;
/// 4-byte wire magic for multi-frame segmented messages (`IpcFramePacket`).
pub const IPC_FRAME_MAGIC: [u8; 4] = *b"DHFR";
/// 4-byte wire magic for per-token streaming delta packets (`IpcStreamDeltaPacket`).
pub const IPC_STREAM_CHUNK_MAGIC: [u8; 4] = *b"DHST";
/// Fixed wire byte size of `IpcFrameHeader` (`28 B`, `DHFR` only).
pub const IPC_FRAME_HEADER_BYTES: usize = 28;
/// Maximum payload bytes carried in a single `IpcFramePacket` (`4096 - 28 = 4068 B`).
pub const IPC_FRAME_MAX_PAYLOAD_BYTES: usize = IPC_PACKET_MAX_BYTES - IPC_FRAME_HEADER_BYTES;
/// Maximum frame count per assembled `4 MiB` message (`ceil(4,194,304 / 4068) = 1032`).
pub const IPC_MAX_FRAMES_PER_MESSAGE: u16 = 1032;

/// Fixed wire header size of standalone `IpcStreamDeltaPacket` (`36 B`, `DHST` only).
pub const IPC_STREAM_DELTA_HEADER_BYTES: usize = 36;
/// Maximum UTF-8 `text_delta` bytes in one `IpcStreamDeltaPacket` (`4096 - 36 - 4 = 4056 B`).
pub const IPC_STREAM_DELTA_MAX_BYTES: usize =
    IPC_PACKET_MAX_BYTES - IPC_STREAM_DELTA_HEADER_BYTES - 4;
/// Stream delta bitflags (`flags: u8` in `IpcStreamDeltaPacket` wire header `[5]`).
pub const IPC_STREAM_FLAG_IS_FINAL: u8         = 1 << 0;
pub const IPC_STREAM_FLAG_HAS_TOKEN_ID: u8     = 1 << 1;
pub const IPC_STREAM_VALID_FLAGS_MASK: u8      = 0x03;

// Frame bitflags (`flags: u16` in `IpcFrameHeader`, `DHFR` only)
pub const IPC_FRAME_FLAG_TAINTED: u16          = 1 << 0;
pub const IPC_FRAME_FLAG_STREAM_DELTA: u16     = 1 << 1;
pub const IPC_FRAME_FLAG_STREAM_FINAL: u16     = 1 << 2;
pub const IPC_FRAME_FLAG_HAS_TOOL_CALL: u16    = 1 << 3;
pub const IPC_FRAME_FLAG_USE_SENSORY_RING: u16 = 1 << 4;
pub const IPC_FRAME_FLAG_CANCELLED: u16        = 1 << 5;
pub const IPC_FRAME_VALID_FLAGS_MASK: u16      = 0x003F;
```

### 1.2 `IpcFrameKind`, `IpcFrameHeader` & `28 B` `DHFR`-Exclusive Little-Endian Wire Layout

`IpcFrameHeader` and `IpcFramePacket` own `IPC_FRAME_MAGIC` (`*b"DHFR"`) **exclusively** for multi-frame segmented messages (`0` magic overlap with standalone single-slot `DHST` `IpcStreamDeltaPacket`; passing `*b"DHST"` to `IpcFramePacket::decode_from` fails closed with `Err(IpcPacketError::InvalidMagic)`).

```rust
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IpcFrameKind {
    Prompt = 1,
    Response = 2,
    Control = 3,
    /// Reserved strictly for oversized (`> 4056 B`) `DHFR`-segmented stream deltas if ever needed.
    StreamDelta = 4,
}

impl IpcFrameKind {
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self>;
    #[must_use]
    pub const fn as_u8(self) -> u8;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IpcFrameHeader {
    pub magic: [u8; 4],        // [0..4]   MUST equal IPC_FRAME_MAGIC (*b"DHFR"); any other magic -> InvalidMagic
    pub version: u8,           // [4]      IPC_PACKET_VERSION (1)
    pub kind: IpcFrameKind,    // [5]      IpcFrameKind::as_u8() (1..=4; unknown -> InvalidFlags)
    pub flags: u16,            // [6..8]   LE bitflags (bits outside IPC_FRAME_VALID_FLAGS_MASK -> InvalidFrameFlags)
    pub msg_id: u64,           // [8..16]  LE message / request correlation ID
    pub frame_idx: u16,        // [16..18] LE 0-based frame index (`0..total_frames`, else InvalidFrameSequence)
    pub total_frames: u16,     // [18..20] LE `1..=IPC_MAX_FRAMES_PER_MESSAGE` (`0` or `> 1032` -> InvalidFrameSequence)
    pub payload_len: u16,      // [20..22] LE `0..=IPC_FRAME_MAX_PAYLOAD_BYTES` (`4068`)
    pub reserved: u16,         // [22..24] LE must be `0` (non-zero -> InvalidFrameFlags)
    pub payload_crc32c: u32,   // [24..28] LE crc32c_update(crc32c(&hdr_bytes[0..24]), &payload[..payload_len])
}
```

### 1.3 Frame Codec, Bounded Reassembler, Streaming Delta & Large Message Envelopes

```rust
/// Inspect the 4-byte wire magic of a raw ring slot payload (`DHPR`, `DHRS`, `DHCT`, `DHFR`, `DHST`).
pub fn peek_ipc_magic(src: &[u8]) -> Result<[u8; 4], IpcPacketError>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IpcFramePacket {
    pub header: IpcFrameHeader,
    pub payload: Vec<u8>,
}

impl IpcFramePacket {
    pub fn encode_into(&self, dst: &mut [u8]) -> Result<usize, IpcPacketError>;
    pub fn decode_from(src: &[u8]) -> Result<Self, IpcPacketError>;
}

/// Segment an arbitrary message body (`<= IPC_MAX_MESSAGE_BYTES`) into `1..=1032` `DHFR` frames.
pub fn encode_message_frames(
    msg_id: u64,
    kind: IpcFrameKind,
    flags: u16,
    full_payload: &[u8],
) -> Result<Vec<IpcFramePacket>, IpcPacketError>;

/// Bounded, fail-closed `DHFR` multi-frame reassembler (`<= 4 MiB`, rejects out-of-range, duplicate,
/// mismatched `msg_id`/`kind`/`total_frames`, or trailing bytes exceeding `IPC_MAX_MESSAGE_BYTES`).
#[derive(Debug, Clone)]
pub struct IpcFrameAssembler { /* private bounded buffers */ }

impl IpcFrameAssembler {
    #[must_use]
    pub fn new(expected_msg_id: u64, expected_kind: IpcFrameKind) -> Self;
    /// Returns `Ok(true)` once all `0..total_frames` unique frames have been ingested.
    pub fn push_frame(&mut self, frame: &IpcFramePacket) -> Result<bool, IpcPacketError>;
    #[must_use]
    pub fn is_complete(&self) -> bool;
    /// Consume the completed assembler and return `(flags, assembled_bytes)`.
    pub fn finish(self) -> Result<(u16, Vec<u8>), IpcPacketError>;
}

/// High-capacity (`<= 4 MiB`, `u32` field lengths + trailing CRC32C) assembled prompt envelope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IpcLargePromptPayload {
    pub request_id: u64,
    pub max_new_tokens: u32,
    pub temperature_milli: u16,
    pub top_p_milli: u16,
    pub tainted: bool,
    pub stream: bool,
    pub enable_thinking: bool,
    pub seed: Option<u64>,
    pub model_id: String,
    pub prompt_utf8: String,
    pub stop_sequences: Vec<String>,
    pub tools_json: String,
}

impl IpcLargePromptPayload {
    pub fn encode_bytes(&self) -> Result<Vec<u8>, IpcPacketError>;
    pub fn decode_bytes(src: &[u8]) -> Result<Self, IpcPacketError>;
}

/// High-capacity (`<= 4 MiB`, `u32` field lengths + trailing CRC32C) assembled response envelope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IpcLargeResponsePayload {
    pub request_id: u64,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub finish_reason_code: u8,
    pub reflection_turns: u8,
    pub tainted: bool,
    pub text_utf8: String,
    pub tool_calls_json: String,
}

impl IpcLargeResponsePayload {
    pub fn encode_bytes(&self) -> Result<Vec<u8>, IpcPacketError>;
    pub fn decode_bytes(src: &[u8]) -> Result<Self, IpcPacketError>;
}

/// Standalone single-slot (`<= 4096 B`) per-token streaming delta packet owning
/// `IPC_STREAM_CHUNK_MAGIC` (`*b"DHST"`) exclusively (never wrapped inside `IpcFrameHeader`).
///
/// Exact Little-Endian wire layout (`36 B` fixed header + `delta_len` UTF-8 bytes + `4 B` CRC32C):
/// - `[0..4]`:   `IPC_STREAM_CHUNK_MAGIC` (`*b"DHST"`; any other magic -> `InvalidMagic`)
/// - `[4]`:      `IPC_PACKET_VERSION` (`1`; mismatch -> `UnsupportedVersion`)
/// - `[5]`:      `flags: u8` (`IPC_STREAM_FLAG_IS_FINAL = 0x01`, `IPC_STREAM_FLAG_HAS_TOKEN_ID = 0x02`;
///               bits outside `IPC_STREAM_VALID_FLAGS_MASK` fail closed with `InvalidFlags`)
/// - `[6]`:      `finish_reason_code: u8` (`0` while streaming, or `1..=4` on final chunk)
/// - `[7]`:      `reserved0: u8` (must be `0`, non-zero -> `InvalidFlags`)
/// - `[8..16]`:  `request_id: u64` (LE)
/// - `[16..20]`: `chunk_seq: u32` (LE)
/// - `[20..24]`: `token_id_raw: u32` (LE; `token_id.unwrap_or(0)`; non-zero when `HAS_TOKEN_ID == 0` -> `InvalidFlags`)
/// - `[24..28]`: `prompt_tokens: u32` (LE)
/// - `[28..32]`: `completion_tokens: u32` (LE)
/// - `[32..34]`: `delta_len: u16` (LE, `0..=IPC_STREAM_DELTA_MAX_BYTES` (`4056`))
/// - `[34..36]`: `reserved1: u16` (LE, must be `0`, non-zero -> `InvalidFlags(0xFF)`)
/// - `[36 .. 36 + delta_len]`: `text_delta` UTF-8 bytes (validated via `str::from_utf8` -> `InvalidUtf8`)
/// - `[36 + delta_len .. 40 + delta_len]`: `crc32c(&packet[0 .. 36 + delta_len])` (`u32` LE;
///   `src.len() < 40 + delta_len` -> `Truncated`, `src.len() > 40 + delta_len` -> `TrailingBytes`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IpcStreamDeltaPacket {
    pub request_id: u64,
    pub chunk_seq: u32,
    pub token_id: Option<u32>,
    pub is_final: bool,
    pub finish_reason_code: u8,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub text_delta: String,
}

impl IpcStreamDeltaPacket {
    pub fn encode_into(&self, dst: &mut [u8]) -> Result<usize, IpcPacketError>;
    pub fn decode_from(src: &[u8]) -> Result<Self, IpcPacketError>;
}
```

### 1.4 Extended `IpcControlOp` & `IpcPacketError` Variants

```rust
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IpcControlOp {
    Ping = 1,
    SensoryOff = 2,
    DaemonStop = 3,
    MultimodalInfer = 4,
    SleepDistill = 5,
    MotorReflexStatus = 6,
    /// Atomically hot-swap resident model directory (`prompt_utf8 = model_dir`) without daemon restart.
    HotSwapModel = 7,
    /// Release active GPU VRAM buffers, `0` VQ chunks, and host slab/PLE mappings while keeping IPC alive.
    UnloadModel = 8,
    /// Immediately execute background VRAM/slab/PLE reclamation (`cuMemFree` + `MADV_DONTNEED` + PLE shrink).
    ReclaimMemoryNow = 9,
    /// Cancel in-flight streaming generation matching `request_id` on client disconnect.
    StreamCancel = 10,
}
```
- `IpcControlOp::from_u8` MUST decode `1..=10` and return `None` otherwise.
- `IpcPacketError` preserves all 9 existing variants and adds:
  - `InvalidFrameFlags(u16)`
  - `InvalidFrameSequence { frame_idx: u16, total_frames: u16 }`
  - `DuplicateFrame { frame_idx: u16 }`
  - `FrameMismatch { reason: &'static str }`
  - `IncompleteFrameSet { received: u16, expected: u16 }`
- Re-export all new IPC constants and types from `crates/daehan-contract/src/lib.rs`.

---

## 2. Backend Port Streaming, Tools & Lifecycle (`crates/daehan-core/src/backend_port.rs`)

### 2.1 Streaming Chunk & Structured Tool Types

```rust
/// Incremental token delta emitted during [`InferenceBackendPort::infer_stream`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamTokenChunk {
    pub token_id: Option<u32>,
    pub text_delta: String,
    pub is_final: bool,
    pub finish_reason: Option<String>,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
}

/// Tool schema definition passed in [`BackendInferRequest::tools`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendToolDef {
    pub name: String,
    pub description: String,
    /// JSON Schema object string (`{"type":"object",...}`) or empty string `{}` default.
    pub parameters_json: String,
}

/// Structured tool invocation parsed into [`BackendInferResponse::tool_calls`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendToolCall {
    pub id: String,
    pub name: String,
    pub arguments_json: String,
}
```

### 2.2 `BackendInferRequest`, `BackendInferResponse` & `BackendFinishReason`

```rust
#[derive(Debug, Clone, PartialEq)]
pub struct BackendInferRequest {
    pub model_id: String,
    pub messages: Vec<BackendChatMessage>,
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub stop_sequences: Vec<String>,
    pub tools: Vec<BackendToolDef>,
    pub seed: Option<u64>,
    pub enable_thinking: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BackendInferResponse {
    pub model_id: String,
    pub content: String,
    pub tool_calls: Vec<BackendToolCall>,
    pub finish_reason: BackendFinishReason,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub elapsed_ms: f64,
    pub tokens_per_sec: f64,
}
```
- Add `BackendFinishReason::as_str(self) -> &'static str` mapping `Stop -> "stop"`, `Length -> "length"`, `ToolCalls -> "tool_calls"`, `Cancelled -> "cancelled"`.
- `BackendInferRequest::validate(&self)` preserves all existing checks and additionally rejects:
  - any `BackendToolDef` with `name.trim().is_empty()`
  - any non-empty (`!parameters_json.trim().is_empty()`) `parameters_json` that either fails `crate::json_mini::parse_json` OR does not parse to a top-level `JsonValue::Object(_)` (rejecting JSON primitives/arrays/null with `BackendError::InvalidRequest`)
  - `stop_sequences.len() > 16` or empty-string stop entries (`s.is_empty()`).

### 2.3 Object-Safe `InferenceBackendPort` Extensions (With Safe Default Implementations)

```rust
pub trait InferenceBackendPort: Send + Sync {
    fn backend_kind(&self) -> BackendKind;
    fn list_models(&self) -> Result<Vec<ModelDescriptor>, BackendError>;
    fn capabilities(&self) -> BackendCapabilities;
    fn infer(&self, req: &BackendInferRequest) -> Result<BackendInferResponse, BackendError>;
    fn health_check(&self) -> Result<(), BackendError>;

    /// Execute true per-token streaming inference, invoking `on_chunk` as each token decodes.
    /// Returning `false` from `on_chunk` cancels generation immediately (`BackendFinishReason::Cancelled`).
    /// Safe default delegates to `self.infer(req)` and emits one final `StreamTokenChunk` so existing
    /// mock implementations continue compiling without changes.
    fn infer_stream(
        &self,
        req: &BackendInferRequest,
        on_chunk: &mut dyn FnMut(&StreamTokenChunk) -> bool,
    ) -> Result<BackendInferResponse, BackendError> {
        let mut resp = self.infer(req)?;
        let chunk = StreamTokenChunk {
            token_id: None,
            text_delta: resp.content.clone(),
            is_final: true,
            finish_reason: Some(resp.finish_reason.as_str().to_owned()),
            prompt_tokens: resp.prompt_tokens,
            completion_tokens: resp.completion_tokens,
        };
        if !on_chunk(&chunk) {
            resp.finish_reason = BackendFinishReason::Cancelled;
        }
        Ok(resp)
    }

    /// Live hot-swap the active model directory without restarting `daehand`.
    fn hot_swap_model(&self, model_dir: &str) -> Result<ModelDescriptor, BackendError> {
        let _ = model_dir;
        Err(BackendError::BackendUnavailable(
            "hot_swap_model is not supported by this backend".to_owned(),
        ))
    }

    /// Unload the active model and release GPU VRAM + host mmap/PLE resources to zero.
    fn unload_model(&self) -> Result<(), BackendError> {
        Err(BackendError::BackendUnavailable(
            "unload_model is not supported by this backend".to_owned(),
        ))
    }
}
```
- Re-export `StreamTokenChunk`, `BackendToolDef`, and `BackendToolCall` from `crates/daehan-core/src/lib.rs`.

---

## 3. Pure Background Reclamation, Dynamic Elasticity & Sampling/Tool Helpers (`crates/daehan-core/`)

### 3.1 Background Reclamation Policy (`crates/daehan-core/src/general_90tps.rs`)

```rust
pub const MIN_VRAM_HEADROOM_PCT: f64 = 12.0;
pub const MAX_VRAM_HEADROOM_PCT: f64 = 90.0;
pub const MIN_VRAM_FLOOR_MIB: f64 = 768.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BackgroundReclaimPolicy {
    /// Idle seconds without inference requests before releasing VQ chunks & cold slab pages (default `30.0`).
    pub idle_reclaim_after_secs: f64,
    /// Linux `/proc/pressure/memory` `some avg10` warning threshold (`%`, default `5.0`).
    pub psi_mem_some_warn_pct: f64,
    /// Minimum desired `MemAvailable / MemTotal` ratio (default `0.25`).
    pub min_mem_available_ratio: f64,
    /// Minimum `MemAvailable` floor in MiB (default `4096.0`).
    pub min_mem_available_floor_mib: f64,
    /// Target `DHPLE001` RAM cache budget in MiB during idle reclamation (default `64.0`).
    pub idle_ple_target_mib: f64,
}

impl Default for BackgroundReclaimPolicy { /* canonical defaults above */ }

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReclaimSignals {
    pub psi_mem_some_avg10: f64,
    pub mem_available_mib: f64,
    pub mem_total_mib: f64,
    pub vram_free_mib: f64,
    pub vram_total_mib: f64,
    pub idle_secs: f64,
    pub headroom_pct: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReclaimDecision {
    pub release_vram_chunks: bool,
    pub madvise_slab_dontneed: bool,
    pub ple_target_mib: Option<f64>,
    pub reason: &'static str,
}

impl BackgroundReclaimPolicy {
    #[must_use]
    pub fn evaluate(&self, sig: &ReclaimSignals, active_vq_chunks: usize) -> ReclaimDecision;
}
```
**Evaluation precedence (fail-closed, `0` `exp()`, `0 B` heap alloc)**:
1. Non-finite or invalid telemetry / policy thresholds — if ANY `ReclaimSignals` field (`psi_mem_some_avg10`, `mem_available_mib`, `mem_total_mib`, `vram_free_mib`, `vram_total_mib`, `idle_secs`, **`headroom_pct`**) or ANY `self` (`BackgroundReclaimPolicy`) threshold field (`idle_reclaim_after_secs`, `psi_mem_some_warn_pct`, `min_mem_available_ratio`, `min_mem_available_floor_mib`, `idle_ple_target_mib`) is non-finite (`!x.is_finite()`), OR `sig.mem_total_mib <= 0.0`, OR `sig.vram_total_mib < 0.0`, OR any `self` threshold field is `< 0.0` -> `(true, true, Some(0.0), "non_finite_telemetry_fail_closed")`.
2. Critical PSI (`psi_mem_some_avg10 >= 25.0`) -> `(true, true, Some(0.0), "psi_critical_clamp")`.
3. Combined or individual pressure / idle conditions:
   - `vram_deficit`: `vram_total_mib > 0.0 && vram_free_mib < compute_free_vram_floor_mib_pct(vram_total_mib, sig.headroom_pct) && active_vq_chunks > 0`
   - `ram_pressure`: `psi_mem_some_avg10 >= self.psi_mem_some_warn_pct || mem_available_mib < (self.min_mem_available_ratio * mem_total_mib).max(self.min_mem_available_floor_mib)`
   - `is_idle`: `sig.idle_secs >= self.idle_reclaim_after_secs`
   - Sets `release_vram_chunks = vram_deficit || (is_idle && active_vq_chunks > 0)`, `madvise_slab_dontneed = ram_pressure || is_idle`, and `ple_target_mib = if ram_pressure { Some((0.125 * mem_available_mib.max(0.0)).min(self.idle_ple_target_mib)) } else if is_idle { Some(self.idle_ple_target_mib) } else { None }`, with deterministic `reason` (`"host_ram_and_vram_pressure"`, `"host_ram_pressure"`, `"vram_headroom_deficit"`, `"idle_background_reclaim"`, or `"healthy_steady_state"`).

### 3.2 Dynamic `ModelArchSpec` Elasticity Functions (`crates/daehan-core/src/general_90tps.rs`)

```rust
/// Proportional free-VRAM floor with runtime `--vram-headroom-pct` override (`clamped >= 12.0%`).
/// - Returns `0.0` for CPU-only (`vram_total_mib <= 0.0`) or non-finite `vram_total_mib`.
/// - Explicitly guards non-finite or `< 12.0` `headroom_pct` BEFORE clamping (never calling
///   `f64::NAN.clamp(12.0, 90.0).max(768.0)` which would fail-open to `768.0 MiB` on `12..48 GiB` GPUs!):
///   `effective_pct = if !headroom_pct.is_finite() || headroom_pct < MIN_VRAM_HEADROOM_PCT { MIN_VRAM_HEADROOM_PCT } else if headroom_pct > MAX_VRAM_HEADROOM_PCT { MAX_VRAM_HEADROOM_PCT } else { headroom_pct }`,
///   returning `((effective_pct / 100.0) * vram_total_mib).max(MIN_VRAM_FLOOR_MIB)`.
#[must_use]
pub fn compute_free_vram_floor_mib_pct(vram_total_mib: f64, headroom_pct: f64) -> f64;

/// Dynamic global VQ/expert slot capacity across `active_chunks` (`64 MiB` each) derived directly
/// from `ModelArchSpec` topology (`num_layers`, `experts_per_layer`, `bytes_per_expert`), with
/// `0` hardcoded `40L`/`256E`/`28`-slot/`MAX_SLAB_CHUNKS (362)` constants.
/// - Fail-closed zero-division guard: returns `0` whenever `active_chunks == 0 || num_layers == 0
///   || experts_per_layer == 0 || bytes_per_expert == 0`.
/// - `aligned_bytes = align_up_64(bytes_per_expert)`; `slots_per_chunk = CHUNK_BYTES / aligned_bytes`
///   (returns `0` if `slots_per_chunk == 0`), bounded strictly by the model's cold expert count
///   `num_layers.saturating_mul(experts_per_layer - static_hot_per_layer.min(experts_per_layer))`.
#[must_use]
pub fn chunks_to_global_vq_slots_dynamic(
    active_chunks: usize,
    num_layers: usize,
    experts_per_layer: usize,
    static_hot_per_layer: usize,
    bytes_per_expert: usize,
) -> usize;

/// Dynamic static-hot expert count per layer derived from live post-headroom free VRAM and
/// `ModelArchSpec` dimensions (`0` hardcoded `< 12_000 -> 8` / `16` tiers).
/// - Fail-closed zero-division & telemetry guard: returns `0` whenever `!vram_total_mib.is_finite()
///   || !vram_free_mib.is_finite() || vram_total_mib <= 0.0 || vram_free_mib <= 0.0
///   || bytes_per_expert == 0 || num_layers == 0 || experts_per_layer == 0`.
/// - Reserves at least `compute_free_vram_floor_mib_pct(vram_total_mib, headroom_pct)` plus `50%`
///   of remaining slack for KV/scratch/elastic chunks, dividing the static budget across
///   `num_layers.checked_mul(bytes_per_expert)` and clamping to `0..=experts_per_layer`.
#[must_use]
pub fn static_hot_experts_dynamic(
    vram_total_mib: f64,
    vram_free_mib: f64,
    headroom_pct: f64,
    bytes_per_expert: usize,
    num_layers: usize,
    experts_per_layer: usize,
) -> usize;

/// Dynamic `64 MiB` sub-arena chunk planner parameterized by `headroom_pct` and dynamic cold-table ceiling.
/// - Fail-closed guard: releases to `(0, -(current_chunks as isize))` on non-finite / `<= 0.0`
///   `vram_total_mib`, non-finite `vram_free_mib`, or `num_layers == 0 || experts_per_layer == 0
///   || bytes_per_expert == 0` (or `slots_per_chunk == 0`).
/// - Uses `compute_free_vram_floor_mib_pct(vram_total_mib, headroom_pct)` and bounds maximum chunks
///   strictly by `max_cold_experts.div_ceil(slots_per_chunk)` + live VRAM capacity, explicitly
///   REMOVING the legacy `MAX_SLAB_CHUNKS (362)` hard ceiling so larger MoE topologies scale cleanly.
#[must_use]
pub fn plan_elastic_chunks_dynamic(
    vram_total_mib: f64,
    vram_free_mib: f64,
    headroom_pct: f64,
    current_chunks: usize,
    max_expand_per_turn: usize,
    num_layers: usize,
    experts_per_layer: usize,
    static_hot_per_layer: usize,
    bytes_per_expert: usize,
) -> (usize, isize);
```

> **Backward-Compatibility Lock**: Existing `compute_free_vram_floor_mib`, `chunks_to_global_vq_slots`, `static_hot_experts_per_layer`, `plan_elastic_chunks`, and `plan_elastic_chunks_capped` MUST retain their exact signatures and numeric outputs so `eval_general_90tps_golden` (`34/34`) and `eval_qwen4_universal_golden` (`36/36`) stay `100%` PASS.

### 3.3 Pure `top_p`, `stop_sequences` & Structured `<tool_call>` Helpers (`crates/daehan-core/`)

1. **Nucleus (`top_p`) + Temperature Sampling (`crates/daehan-core/src/forward_oracle.rs`)**:
   ```rust
   /// Seeded deterministic nucleus (`top_p`) + `temperature` sampler using pure `splitmix64_step`.
   /// When `temperature <= 1e-5` or non-finite, delegates to `sample_token_f32(logits, 0.0)` (greedy argmax).
   #[must_use]
   pub fn sample_token_top_p_f32(
       logits: &[f32],
       temperature: f32,
       top_p: f32,
       rng_state: &mut u64,
   ) -> u32;
   ```
2. **Streaming-Safe `stop_sequences` Holdback & Match (`crates/daehan-core/src/tokenizer.rs`)**:
   ```rust
   #[derive(Debug, Clone, PartialEq, Eq)]
   pub enum StopMatchOutcome {
       /// No full stop sequence matched yet; bytes `[0..safe_emit_len]` are guaranteed free of any
       /// partial stop-sequence prefix AND `accumulated_text.is_char_boundary(safe_emit_len)` ALWAYS
       /// holds (stepping back to the preceding UTF-8 codepoint boundary whenever a multi-byte char
       /// shares leading bytes with a stop sequence) so `&accumulated_text[..safe_emit_len]` never panics.
       Continue { safe_emit_len: usize },
       /// Earliest stop sequence matched at valid UTF-8 char boundary `prefix_len`
       /// (`accumulated_text.is_char_boundary(prefix_len)`; `&accumulated_text[..prefix_len]` is final).
       Matched { prefix_len: usize, matched_stop: String },
   }

   #[must_use]
   pub fn check_stop_sequences(
       accumulated_text: &str,
       stop_sequences: &[String],
   ) -> StopMatchOutcome;
   ```
3. **Canonical `json_mini` Serialization & Structured `<tool_call>` Parser (`crates/daehan-core/src/json_mini.rs`, `tokenizer.rs`)**:
   ```rust
   impl JsonValue {
       /// Deterministic canonical JSON serializer (`BTreeMap` key order, escaped strings via
       /// `json_escape_str`, non-finite `f64` clamped fail-closed to `null`).
       #[must_use]
       pub fn to_json_string(&self) -> String;
       pub fn write_json_into(&self, out: &mut String);
   }

   /// Extract structured [`BackendToolCall`] records from `<tool_call>...</tool_call>` and
   /// `<|tool_call|>...</|tool_call|>` blocks, returning `(cleaned_visible_content, tool_calls)`.
   /// Parses JSON `{"name":"...","arguments":{...}}` (or `{"function":{...}}`) via `json_mini`,
   /// serializing object `arguments` via `JsonValue::to_json_string()`, and wraps plain DAEHAN
   /// safe-exec directives as `name = "daehan_exec"`, `arguments_json = {"cmd":"..."}`.
   #[must_use]
   pub fn parse_structured_tool_calls(assistant_text: &str) -> (String, Vec<BackendToolCall>);
   ```
- Re-export all new functions and types from `crates/daehan-core/src/lib.rs`.

---

## 4. File-Backed `DHSLAB02`, `PLE` Shrink & Userspace Thread Control (`crates/daehan-slab/`)

### 4.1 Whitelisted `unsafe` Kernel & Userspace Thread Wrappers (`crates/daehan-slab/src/aligned_arena.rs`)

All Linux `mmap` / `munmap` / `madvise` / `posix_fadvise` / `sched_getaffinity` / `sched_setaffinity` / `setpriority` and Windows `CreateFileMappingW` / `MapViewOfFile` / `UnmapViewOfFile` / `CloseHandle` `unsafe` blocks MUST reside strictly inside `crates/daehan-slab/src/aligned_arena.rs`.

1. **`ArenaError` additions**:
   - Add `FileMapFailed { path: String, reason: String }` and `MadviseFailed { errno: i32 }` (preserving all existing variants).
2. **Single-Path Kernel-Reclaimable `ReadOnlyFileMmap`**:
   - **Preserved Struct Fields**:
     - Across all targets, `ReadOnlyFileMmap` stores `len: usize` and `hugepage_advised: bool` directly so `len(&self)` and `is_empty(&self)` are `pub const fn` (keeping `LoadedSuperSlabGeneration::arena_len(&self)` `pub const fn` with `0` `E0015`).
     - On Linux (`#[cfg(target_os = "linux")]`), `ReadOnlyFileMmap` preserves `_file: std::fs::File` (keeping the file descriptor open for `AsRawFd` + `posix_fadvise`), `ptr: NonNull<u8>`, `len: usize` (exact file byte length), `mapped_len: usize` (exact page-aligned mapped VMA byte span `align_up(len, page_sz)`), and `hugepage_advised: bool`.
   - **Linux (`#[cfg(target_os = "linux")]`)**:
     - Map read-only files via `PROT_READ` + `MAP_SHARED` (`LINUX_MAP_SHARED = 0x01`, `0` anonymous full-file RAM copy, `AnonPages == 0`).
     - When `len >= HUGEPAGE_ALIGN` (`2 MiB`), compute `mapped_len = align_up(len, page_sz)` and `over_len = mapped_len + HUGEPAGE_ALIGN`, reserve an unbacked `PROT_NONE` `MAP_PRIVATE | MAP_ANONYMOUS` VMA `base = mmap(null, over_len, ...)`, and map the file into the `2 MiB`-aligned sub-address `aligned_addr` via `MAP_SHARED | MAP_FIXED` **before** trimming:
       - If `MAP_FIXED` fails, immediately call `munmap(base, over_len)` to release the entire untouched reservation (`0` leaked VMA fragments) and fall back cleanly to kernel-chosen `mmap(null, len, PROT_READ, MAP_SHARED, fd, 0)`.
       - If `MAP_FIXED` succeeds, `munmap(base, prefix)` (when `prefix > 0`) and `munmap(aligned_addr + mapped_len, suffix)` (when `suffix > 0`), leaving the exact `[aligned_addr .. aligned_addr + mapped_len]` VMA where `vaddr % 2 MiB == 0` aligns with file offset `0` (satisfying file-THP PMDs and `AVX-512` `64 B` alignment simultaneously).
     - Issue best-effort `madvise(ptr, mapped_len, LINUX_MADV_HUGEPAGE)` on open (recording `hugepage_advised: bool`; `EINVAL` on filesystems without file-THP is non-fatal).
     - In `Drop` on Linux, call `munmap(self.ptr.as_ptr().cast::<core::ffi::c_void>(), self.mapped_len)` using exact `self.mapped_len`.
   - **Windows / Non-Linux (`#[cfg(not(target_os = "linux"))]`)**:
     - Use read-only OS file mapping (`CreateFileMappingW(..., PAGE_READONLY, ...)` + `MapViewOfFile(..., FILE_MAP_READ, ...)` on Windows, whose `64 KiB` view alignment guarantees `ptr % 64 == 0` for `AVX-512`/`AVX2` without copying multi-GiB files into `Vec<u8>`, falling back to `AlignedArena::new_cacheline_aligned` only if needed).
   - **Safe Public API on `ReadOnlyFileMmap`** (re-exported from `crates/daehan-slab/src/lib.rs`):
     ```rust
     impl ReadOnlyFileMmap {
         /// Existing string-error constructor preserved for `ColdI8ExpertMmapStore::open`.
         pub fn open(path: &std::path::Path) -> Result<Self, String>;
         /// Typed constructor used by `LoadedSuperSlabGeneration::from_file`.
         pub fn open_arena(path: &std::path::Path) -> Result<Self, ArenaError>;
         #[must_use]
         pub const fn len(&self) -> usize;
         #[must_use]
         pub const fn is_empty(&self) -> bool;
         #[must_use]
         pub const fn hugepage_advised(&self) -> bool;
         #[must_use]
         pub fn as_ptr_addr(&self) -> usize;
         #[must_use]
         pub fn is_aligned_to(&self, align: usize) -> bool;
         #[must_use]
         pub fn as_slice(&self) -> &[u8];
         /// Release BOTH process page-table mappings AND Linux global page-cache pages for this file:
         /// on Linux, issues (1) `madvise(ptr, mapped_len, LINUX_MADV_DONTNEED)` first to tear down
         /// process PTEs/PMDs (`RssFile -> 0`, `!folio_mapped`) followed immediately by
         /// (2) `posix_fadvise(_file.as_raw_fd(), 0, len as i64, LINUX_POSIX_FADV_DONTNEED)` (`4`)
         /// so clean unmapped pages are evicted from kernel page cache (`MemAvailable >= 24 GiB` on
         /// `daehan-4070s`). Safe no-op (`Ok(())`) on Windows / non-Linux.
         pub fn reclaim_cold_pages(&self) -> Result<(), ArenaError>;
     }
     ```
3. **Userspace Worker Thread Affinity & Nice (`0` root / `0` kernel eBPF `sched_ext`)**:
   ```rust
   #[derive(Debug, Clone, Copy, PartialEq, Eq)]
   pub struct WorkerThreadControlReport {
       pub pinned_cpu: Option<usize>,
       pub nice_applied: bool,
   }

   /// Pin cold-pool worker `worker_idx` (`0..total_workers`) deterministically onto an allowed
   /// logical CPU from `sched_getaffinity(0, ...)` and apply unprivileged positive nice (`+5`) via
   /// `setpriority` on Linux so background AVX-512 cold sweeps never starve `< 10 ms` `daehan-gated`
   /// preemption or `daehand` IPC threads. Safe no-op on non-Linux (`0 B` heap allocation).
   pub fn apply_worker_thread_affinity_and_nice(
       worker_idx: usize,
       total_workers: usize,
   ) -> WorkerThreadControlReport;
   ```
   - Since `ColdExpertWorkerPool::new` delegates to `ColdExpertWorkerPool::with_i8_hot_store`, pass `(worker_idx, spawn_count)` into `worker_loop` in `crates/daehan-slab/src/cold_pool.rs` and invoke `apply_worker_thread_affinity_and_nice(worker_idx, spawn_count)` once at the very top of `worker_loop` **before** incrementing `wake.ready_workers` (`0 B` heap alloc, completing synchronously before `with_i8_hot_store` returns so `zero_alloc_hotloop` records `post_init_alloc_bytes == 0`).
   - Re-export `ReadOnlyFileMmap`, `WorkerThreadControlReport`, and `apply_worker_thread_affinity_and_nice` from `crates/daehan-slab/src/lib.rs`.

### 4.2 Zero-Copy File-Backed `LoadedSuperSlabGeneration` (`crates/daehan-slab/src/slab_store.rs`)

- Replace `arena: AlignedArena` in `LoadedSuperSlabGeneration` with a dual-mode safe backing enum:
  ```rust
  enum SlabBacking {
      FileMmap(ReadOnlyFileMmap),
      OwnedArena(AlignedArena),
  }
  ```
- Extend `SlabStoreError` with `Io(String)`.
- Required public methods on `LoadedSuperSlabGeneration` and `EpochSlabStore`:
  ```rust
  impl LoadedSuperSlabGeneration {
      /// Map `path` directly via `ReadOnlyFileMmap::open_arena(path)` (`0` anonymous full-file RAM copy),
      /// run full `deserialize_dhslab02` validation (header + descriptors + sub-slice/footer CRC32Cs),
      /// and immediately invoke `mmap.reclaim_cold_pages()` (`madvise(MADV_DONTNEED)` +
      /// `posix_fadvise(POSIX_FADV_DONTNEED)`) so validation page-faults release both `RssFile` and
      /// Linux page cache (`19.7 GiB` returned to `MemAvailable`) prior to active expert routing.
      pub fn from_file(path: &std::path::Path) -> Result<Self, SlabStoreError>;

      /// Preserved intact for in-memory unit tests.
      pub fn from_bytes(bytes: &[u8]) -> Result<Self, SlabStoreError>;
      /// Preserved intact for pre-built `AlignedArena` callers.
      pub fn from_aligned_arena(arena: AlignedArena) -> Result<Self, SlabStoreError>;

      #[must_use]
      pub const fn is_file_backed(&self) -> bool;

      /// Reclaim resident cold pages (`MADV_DONTNEED` on `FileMmap`; safe `Ok(())` no-op on `OwnedArena`).
      pub fn reclaim_cold_pages(&self) -> Result<(), SlabStoreError>;
  }

  impl EpochSlabStore {
      /// Atomically hot-swap to a file-backed `DHSLAB02` image (`0` anonymous full-file copy).
      pub fn hot_swap_file(&self, replacement_path: &std::path::Path) -> Result<u64, SlabStoreError>;
      /// Reclaim cold file pages on the active generation if present.
      pub fn reclaim_active_cold_pages(&self) -> Result<bool, SlabStoreError>;
      /// Drop active and standby generations once `active_readers == 0` (used by `UnloadModel`).
      pub fn unload_all(&self) -> Result<(), SlabStoreError>;
  }
  ```

### 4.3 `DHPLE001` Bidirectional RAM Cache Resize, Shrink & Clear (`crates/daehan-slab/src/ple_store.rs`)

Because `BoundedWTinyLfuPleCache::set_active_max_slots` (`0 B` hot-loop alloc) clamps `active_sets` to `<= self.allocated_sets`, physically shrinking `allocated_sets` during background idle/pressure reclamation without a wake re-expansion API would permanently trap `Qwen4` `20.5B PLE` at `0`/`64 MiB` on wake and break `90+ tok/s` (`docs/ETHOS.md` Clause 13). `PleDirectStore` preserves `max_cache_slots_override: Option<usize>` and exposes an explicit **outside-hot-loop** bidirectional resize contract:

```rust
impl PleDirectStore {
    /// Bidirectionally resize the `W-TinyLFU` RAM cache (`allocated_sets` + `active_sets` + backing
    /// `meta`/`payloads` `Vec`s) to `budget_mib` MiB **outside the token hot loop**:
    /// - Non-finite or `<= 0.0` `budget_mib` clamps to `0` sets (`0` slots); finite budgets are capped
    ///   at `MAX_PLE_CACHE_MIB` (`2048.0 MiB`), `header.total_rows`, and `max_cache_slots_override`.
    /// - **Shrink (`target_sets < allocated_sets`)**: calls `clear_cache()`, updates
    ///   `allocated_sets = active_sets = target_sets`, truncates `meta` and `payloads`, and invokes
    ///   `shrink_to_fit()` so host RSS returns physically to the OS during idle/PSI reclamation.
    /// - **Wake Re-Expansion (`target_sets > allocated_sets`)**: checked-multiplies slot/byte sizes
    ///   (`Err(PleStoreError::InvalidArgument)` on overflow), calls `clear_cache()` to prevent stale
    ///   set-mask collisions, grows `meta` (`resize`) and `payloads` (`resize`), and restores
    ///   `allocated_sets = active_sets = target_sets` before `ColdTurnSpinGuard` enters the zero-alloc
    ///   decode hot loop so `Qwen4` recovers full `<= min(2 GiB, 25% free RAM)` cache hit rates and `90+ tok/s`.
    /// Returns `Ok(self.active_cache_slots())`.
    pub fn resize_to_budget_mib(&mut self, budget_mib: f64) -> Result<usize, PleStoreError>;

    /// Monotonic downward shrink convenience wrapper (`target_sets <= allocated_sets`): clamps
    /// requested capacity never to exceed current `allocated_sets` and delegates to
    /// [`Self::resize_to_budget_mib`], returning `self.active_cache_slots()`.
    pub fn shrink_to_budget_mib(&mut self, budget_mib: f64) -> usize;

    /// Invalidate all cached PLE slots and zero frequency sketches / Doorkeeper bits in place (`0 B` alloc).
    pub fn clear_cache(&mut self);
}
```
- **Wake Lifecycle Invariant (`daehand`)**: After any background idle/PSI reclamation that shrinks `ple_store`, `daehand` MUST compute `dec = PleRamCachePolicy::compute_budget(...)` at turn entry (outside the zero-alloc token hot loop) and call `ple_store.resize_to_budget_mib(dec.budget_mib)?` whenever `dec` permits more sets than currently allocated.

---

## 5. GPU Modularization & Prefix KV/`DeltaNet` Snapshot API (`crates/daehan-cortex-gpu/`)

### 5.1 Modular `hot_kernels/` Directory Layout (`0` `unsafe` Outside `cuda_driver_ffi.rs`)

Retire the monolithic `crates/daehan-cortex-gpu/src/hot_kernels.rs` (`18,971` lines / `~700 KB`) and split cleanly into:
- `crates/daehan-cortex-gpu/src/hot_kernels/mod.rs`: public types (`GpuAttentionOp`, `GpuResidualOp`, `GpuFfnOp`, `GpuLayerBlockConfig`, `MtpPrefixCompanion`, `PrefixStateSnapshot`), `Q24.40` conversion helpers, constants, and **100% of existing `pub use` re-exports** matching `crates/daehan-cortex-gpu/src/lib.rs` lines `58..93` verbatim (`0` downstream import breakage).
- `crates/daehan-cortex-gpu/src/hot_kernels/ptx_src.rs`: all built-in PTX module IDs, entry symbol constants, PTX assembly sources, `BUILTIN_HOT_PTX_MODULES`, `build_gated_deltanet_step_sigmoid_ptx`, and `load_builtin_hot_kernels`.
- `crates/daehan-cortex-gpu/src/hot_kernels/vq_cache.rs`: `GpuVqExpertSlot`, `GpuVqExpertCache`, `64 MiB` sub-arena chunk management (`cuMemFree` via `HotCortexPort::free_device_buffer`), mixed `VQ165` + `I8RowScale` pools, and `W-TinyLFU` victim selection.
- `crates/daehan-cortex-gpu/src/hot_kernels/runtime.rs`: tensor layout validation, `ScratchOffsets`, `HotGpuModelRuntime` forward/speculative decode pipeline, and `PrefixStateSnapshot` snapshot/restore/truncate methods.
- `crates/daehan-cortex-gpu/src/hot_kernels/tests.rs`: all existing unit tests + `PrefixStateSnapshot` bit-exact `0.0` drift parity tests.

### 5.2 `MtpPrefixCompanion`, `PrefixStateSnapshot` & `HotGpuModelRuntime` Snapshot / Restore / Truncate API

```rust
/// Companion `1L MTP` prefix state attached to a trunk [`PrefixStateSnapshot`] via
/// [`PrefixStateSnapshot::with_mtp_companion`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MtpPrefixCompanion {
    /// Synchronized `1L MTP` causal position (`0` when `trunk.seq_len == 1`; `trunk.seq_len - 1`
    /// for Scheme-A `1L MTP` prefill where `mtp_gpu` trails trunk by 1 lookahead token).
    pub mtp_seq_pos: usize,
    /// Snapshot of `mtp_gpu` covering `[0..mtp_seq_pos]` (`None` when `mtp_seq_pos == 0`;
    /// `Some(snap)` with `snap.seq_len == mtp_seq_pos` when `mtp_seq_pos >= 1`).
    pub mtp_snapshot: Option<Box<PrefixStateSnapshot>>,
}

/// CRC32C-sealed host snapshot of all causal GPU recurrent & KV state at token position `seq_len`
/// (`docs/ETHOS.md` Clause 14; bit-exact `0.0` float drift parity vs full-sequence prefill).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixStateSnapshot {
    /// Fingerprint of `HotWeightsHeader` (`crc32c(&header.to_le_bytes())`) preventing cross-model restore.
    pub model_fingerprint_crc32c: u32,
    /// Exact committed prefix token IDs `[0..seq_len]` (MUST be non-empty, `1 <= seq_len <= max_seq_len`).
    pub token_ids: Vec<u32>,
    /// Committed causal token count (`seq_len == token_ids.len()`, `1..=max_seq_len`).
    pub seq_len: usize,
    /// Per-GQA/QSA-layer `(layer_idx, k_prefix_bytes, v_prefix_bytes)` covering `[0..seq_len]`.
    pub gqa_kv_layers: Vec<(u16, Vec<u8>, Vec<u8>)>,
    /// Per-DeltaNet-layer `(layer_idx, conv1d_state_bytes, recurrent_state_bytes)` read from active slot.
    pub deltanet_layers: Vec<(u16, Vec<u8>, Vec<u8>)>,
    /// Optional `Qwen4` `PLE` dilated Conv1D state (`9 * hc_flat * 4` aligned bytes; empty when `has_ple == false`).
    pub ple_conv_state: Vec<u8>,
    /// Optional `Qwen4` `QSA` compressed K-block indexer cache (`[0..seq_len / compress_ratio]`).
    pub qsa_k_blocks: Vec<u8>,
    /// Final-layer hidden/post-norm or `Qwen4` `HC4` 4-stream `hc_streams` `f32` LE bytes at `seq_len - 1`
    /// (`len` in `{0, hidden_dim * 4, hc_count * hidden_dim * 4}`, supporting `4 * H = 8192` floats = `32 KiB`).
    pub last_hidden_bytes: Vec<u8>,
    /// Synchronized `1L MTP` sequence position (`0` when unattached or `seq_len == 1`) and optional companion.
    pub mtp_seq_pos: usize,
    pub mtp_companion: Option<MtpPrefixCompanion>,
    /// Fail-closed CRC32C chained over `model_fingerprint_crc32c`, `seq_len`, `token_ids`, all state byte
    /// buffers (`gqa_kv_layers`, `deltanet_layers`, `ple_conv_state`, `qsa_k_blocks`, `last_hidden_bytes`),
    /// `mtp_seq_pos`, and `mtp_companion` (`mtp.mtp_seq_pos` + inner `mtp_snapshot.snapshot_crc32c`).
    pub snapshot_crc32c: u32,
}

impl PrefixStateSnapshot {
    /// Deterministically compute the chained CRC32C seal over all trunk fields and `mtp_companion`.
    #[must_use]
    pub fn compute_crc32c(&self) -> u32;

    /// Verify `self.snapshot_crc32c == self.compute_crc32c()` AND recursively verify any attached
    /// `mtp_companion` (`mtp_seq_pos == 0` when `mtp_snapshot.is_none()`, else `snap.seq_len == mtp_seq_pos`
    /// and `snap.verify_crc32c()`).
    #[must_use]
    pub fn verify_crc32c(&self) -> bool;

    /// Attach `mtp` companion state (`self.mtp_seq_pos = mtp.mtp_seq_pos`, `self.mtp_companion = Some(mtp)`),
    /// recompute `self.snapshot_crc32c = self.compute_crc32c()`, and return the resealed snapshot.
    #[must_use]
    pub fn with_mtp_companion(mut self, mtp: MtpPrefixCompanion) -> Self;
}

impl HotGpuModelRuntime {
    /// Download trunk `scratch.hc_streams[src_m]` (`hc_count * hidden_dim` floats, e.g. `4 * 2048 = 8192`
    /// floats on `Qwen4` `HC4`) to host `out_f32` after calling `self.ensure_live()?`, enabling lossless
    /// `last_hidden_f32` capture for `copy_hc_streams_row_to_mtp` across multi-turn prefix restores.
    pub fn download_hc_streams_row_f32(
        &self,
        cortex: &mut dyn HotCortexPort,
        src_m: usize,
        out_f32: &mut [f32],
    ) -> Result<(), CortexError>;

    /// Call `self.ensure_live()?`, reject `token_ids.is_empty() || token_ids.len() > self.max_seq_len`
    /// and any `last_hidden_f32.len()` outside `{0, hidden_dim, self.hc_count * hidden_dim}`
    /// (`Err(CortexError::InvalidKernelLaunchConfig)`), then download `[0..token_ids.len()]` `GQA` KV
    /// slices, active-slot (`state_buf` or `deltanet_slot_b_buf` per `self.active_deltanet_slot`)
    /// `30L DeltaNet` `Conv1D` + recurrent state, and `PLE` conv1d state into a CRC32C-sealed [`PrefixStateSnapshot`].
    pub fn snapshot_prefix_state(
        &self,
        cortex: &mut dyn HotCortexPort,
        token_ids: &[u32],
        qsa_k_blocks: &[u8],
        last_hidden_f32: &[f32],
    ) -> Result<PrefixStateSnapshot, CortexError>;

    /// Call `self.ensure_live()?`, validate `snapshot.verify_crc32c()`, `!snapshot.token_ids.is_empty()`,
    /// `snapshot.seq_len == snapshot.token_ids.len()`, `snapshot.seq_len <= self.max_seq_len`,
    /// `snapshot.model_fingerprint_crc32c`, and `snapshot.last_hidden_bytes.len()` in
    /// `{0, hidden_dim * 4, self.hc_count * hidden_dim * 4}` before mutating VRAM; then upload all
    /// `GQA` KV `[0..seq_len]`, `DeltaNet` `Conv1D` + recurrent state into Slot `0` (`self.state_buf`),
    /// reset `self.active_deltanet_slot = 0`, restore `PLE` conv1d state, restore `last_hidden_bytes`
    /// into `scratch.hc_streams[0]` (when `is_hc4 && len == hc_count * hidden_dim * 4`) or `scratch.hidden`
    /// (when `len == hidden_dim * 4`), and zero `q24_40_accum`.
    pub fn restore_prefix_state(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        snapshot: &PrefixStateSnapshot,
    ) -> Result<(), CortexError>;

    /// Call `self.ensure_live()?`, enforce `new_pos <= prev_len && prev_len <= self.max_seq_len`
    /// (`Err(CortexError::InvalidKernelLaunchConfig)` otherwise), and rewind/zero `GQA` KV tail
    /// `[new_pos..prev_len]` in VRAM on pure `GQA`/`QSA` models
    /// (`self.num_deltanet_layers == 0 && self.ple_layer_idx.is_none()`).
    /// Fails closed (`Err(CortexError::InvalidKernelLaunchConfig)`) on hybrid `DeltaNet`/`PLE` models,
    /// which MUST restore a [`PrefixStateSnapshot`] because recurrent `DeltaNet` state is mutated in-place.
    pub fn truncate_to_pos(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        new_pos: usize,
        prev_len: usize,
    ) -> Result<(), CortexError>;
}
```
- Re-export `PrefixStateSnapshot` and `MtpPrefixCompanion` from `crates/daehan-cortex-gpu/src/lib.rs`.
- **Bit-Exact Parity Invariant**: Given multi-turn prompt tokens `P = [A, B]` (`|A| >= 1`, `|B| >= 1`), snapshotting after `A`, mutating state with an unrelated turn `X`, calling `restore_prefix_state(&snap_A)`, and prefilling only suffix `B` MUST produce **`0.0` `f32` logit/hidden diff** (`0` ULP) and identical greedy/speculative tokens compared to fresh `reset_state()` + full prefill of `[A, B]`.

---

## 6. Disjoint File Ownership Table & `T0` / `E2` / `E3` Verification Matrix

### 6.1 Disjoint Wave File Ownership

| Wave | Exclusive Owned Paths | Forbidden Paths (Zero-Conflict Lock) | Key Deliverables |
|---|---|---|---|
| **Wave 0** (`os-w0-ethos-contract`) | `docs/ETHOS.md`, `openspec/changes/v3.1-universal-os-runtime/spec.md` | `crates/**`, `scripts/**`, `probes/**` | Clauses 13–14 (`<= 80` lines) + locked Rust/wire interface spec. |
| **Wave 1A** (`os-w1a-contract-core-slab`, parallel) | `crates/daehan-contract/**`, `crates/daehan-core/**`, `crates/daehan-slab/**` *(+ mechanical `tools: Vec::new()`, `tool_calls: Vec::new()`, and `IpcControlOp` stub match arms at existing struct-literal/match sites in `daehand`/`daehanctl` ONLY as needed to keep `cargo test --workspace` compiling)* | **`crates/daehan-cortex-gpu/**`**, `docs/ETHOS.md`, `openspec/**`, `scripts/**` | `DHFR` (`<= 4 MiB`) + standalone `DHST` (`<= 4096 B`) IPC + new `IpcControlOp`s; `InferenceBackendPort` streaming/tools/hot-swap; fail-closed `BackgroundReclaimPolicy` + `NaN`-proof dynamic elasticity + `json_mini` serializer + UTF-8-safe `stop` + `top_p` + `BackendToolCall`; `MAP_SHARED` `ReadOnlyFileMmap` `DHSLAB02` (`madvise` + `posix_fadvise`) + bidirectional PLE `resize_to_budget_mib` + `worker_loop` affinity/nice. |
| **Wave 1B** (`os-w1b-cortex-gpu-modular-prefix`, parallel) | **`crates/daehan-cortex-gpu/**`** (retire `src/hot_kernels.rs` -> `src/hot_kernels/{mod,ptx_src,vq_cache,runtime,tests}.rs`, `src/lib.rs`) | **ALL files outside `crates/daehan-cortex-gpu/**`** | Modular `hot_kernels/` (`0` `unsafe` outside `cuda_driver_ffi.rs`, `100%` pub re-export parity) + `PrefixStateSnapshot` (`with_mtp_companion` CRC32C reseal, `{0, H, hc_count*H}` `HC4` stream support) & `HotGpuModelRuntime::{download_hc_streams_row_f32, snapshot_prefix_state, restore_prefix_state, truncate_to_pos}` (`0.0` drift). |
| **Wave 2** (`os-w2-daemon-openai-unified-runtime`, post-1A+1B merge) | `crates/daehand/**`, `crates/daehanctl/**`, `docs/ARCHITECTURE.md`, `openspec/specs/**`, `scripts/**` | Breaking locked Wave 1A/1B trait/wire signatures or `docs/ETHOS.md` (`> 80` lines) | Resident `daehand` background `PSI`/VRAM/idle reclamation (`0` requests idle test + wake `PleDirectStore::resize_to_budget_mib` re-expansion), `--vram-headroom-pct >= 12`, default `max_seq_len >= 4096`, `DHFR`/`DHST` ring transport, multi-turn `PrefixStateSnapshot` (+ `MtpPrefixCompanion`) cache, live `HotSwapModel`/`UnloadModel`, unified real-hidden sentinel/sleep/power loop (`0` `dummy_hidden`), bounded multi-threaded non-blocking `daehanctl serve-openai` with true per-token SSE & disconnect `StreamCancel`, plus adding automated `docs/ETHOS.md <= 80` line enforcement to `scripts/t0_boundary_check.py`. |

### 6.2 `T0` / `E2` / `E3` Verification Matrix

| Gate | Command / Probe | Pass Oracle |
|---|---|---|
| **`T0` Boundary & Hygiene** | `python scripts/t0_boundary_check.py` | Exit `0`: 7-crate 4-layer DAG, `0` external crates, `5/7` `#![forbid(unsafe_code)]` + 5-file unsafe quarantine, `0` leaks, `docs/ETHOS.md <= 80` lines (verified directly in Waves 0/1A/1B; automated check added to `scripts/t0_boundary_check.py` in Wave 2). |
| **`E2` Golden Backward-Compat** | `cargo run --release -p daehan-core --example eval_general_90tps_golden` ; `cargo run --release -p daehan-core --example eval_qwen4_universal_golden` | `34/34` PASS (`general_90tps`) and `36/36` PASS (`qwen4_universal`), `0` drift. |
| **`E2` Workspace Suite** | `cargo test --workspace --release` ; `python probes/probe_ram_cpu_roofline.py` | `100%` tests PASS across all 7 crates (`zero_alloc_hotloop` `post_init_alloc_bytes == 0`, `> 12 KiB` & `4 MiB` `DHFR` round-trip, `PrefixStateSnapshot` `0.0` drift parity, `from_file` `0` anonymous copy, true SSE TTFT `< completion`, concurrent `/v1/models` during active decode). |
| **`E3` Live `daehan-4070s` Target** | Resident `daehand` + `daehanctl` on `daehan-4070s` (`RTX 4070 SUPER 12 GiB`, `31 GiB` RAM `0 B` swap) | Idle/pressure background reclaim drops VQ cache to `0` chunks with `MemAvailable >= 24 GiB` & free VRAM `>= 8.5 GiB`; `> 12 KiB` IPC & true SSE streaming pass; live `Qwen3.6 <-> Qwen4` hot-swap succeeds with `0` OOM; `Qwen3.6` & `Qwen4` sustain `90+ tok/s`. |
