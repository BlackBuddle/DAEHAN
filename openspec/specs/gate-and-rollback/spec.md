<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# OpenSpec: `gate-and-rollback`

- **Version**: `2.2.0` (2026-12-14, `HPE-BrainOS v3.1` Phase 5 `daehan-gated --serve` Dual-Socket CRC32C `GateRpc` Resident Server, Pure-Safe `sd_notify`, and C11 `--daemon-helper` Stdin/Stdout Actuator/Evdev Pipe Protocol)
- **Source Files**: `crates/daehan-gate/**`, `probes/linux_kernel_gate_probe.c`, `probes/linux_motor_wayland_probe.c`, `scripts/run_wsl2_e2.sh`

## 1. Privilege Separation, `daehan-gated` Daemon Binary, Socket Split & Closed CFG Boundary
- **`daehan-gated` (`crates/daehan-gate/src/bin/daehan-gated.rs`, `#![forbid(unsafe_code)]`)**: Runs as an isolated Ring-3 spinal-reflex process separate from `daehand` (supporting `--sandbox-root`, `--state-root`, `--agent-sock`, `--approve-sock`, `--serve`, `--helper-bin`, `--runtime-dir`, `--wayland-display`, `--hmac-key-hex`, `--hmac-key-file`, `--max-requests`, `--sim`, `--status`, `--self-test`, and `--once`). Linux kernel syscall/`ioctl` wrappers (`Landlock`, `openat2`, `/dev/input/event*` `evdev`, headless `AF_UNIX` Wayland socket) live strictly in `probes/linux_kernel_gate_probe.c` and `probes/linux_motor_wayland_probe.c` so `daehan-gate` remains `100%` safe Rust (`0` `unsafe`, `0` external crates, `0` shell calls).
- **Physical Channel Separation**: Agent requests arrive on `/run/daehan-gate/agent.sock` (`0600` inside `0700` dir), while human approval tokens and challenge inspection are accepted ONLY on `/run/daehan-gate/approve.sock` (`0600` inside `0700` dir).
- **Closed `SafeExecSpec`, Seat-Scoped `GuiMotorSpec` & Bidi/Control Guard**: Reject any raw shell string or free `(bin, argv)`. Direct execution is restricted to closed `SafeExecSpec` variants; GUI motor actuation is restricted to closed `BoundedGuiOp` primitives (`PointerMove`, `ButtonClick`, `KeyTap`, `ReleaseAll`) bound explicitly to `MotorSurfaceMode`. Reject `\0`, `\r`, `\n`, and Unicode Bidi overrides (`U+202A..U+202E`, `U+2066..U+2069`).

## 2. Resident Dual-Socket `GateRpc` (`DHG1`), Pure-Safe `sd_notify` & C11 `--daemon-helper` Pipe
- **CRC32C-Framed `GateRpc` Wire Protocol (`crates/daehan-gate/src/ipc_server.rs`)**:
  - Frame layout: `[b"DHG1" (4 B), payload_len_le (u32, 1..=65,536 B), payload_bytes, crc32c_le (u32)]`, where `crc32c_le` covers `[magic, payload_len_le, payload_bytes]`.
  - Transport: On Unix, binds two physically separate non-blocking `UnixListener` sockets (`0700` parent directory, `0600` socket file permissions, safe stale `S_ISSOCK` cleanup on startup, RAII unlink on `Drop`) with `5 s` per-connection read/write timeouts so hung clients never stall `daehan-gated`. On non-Unix (Windows), binds two `127.0.0.1` loopback `TcpListener` sockets and publishes their `host:port` descriptors at the socket paths (cleaned up on `Drop`).
  - Strict channel policy: ANY `SubmitAction` carrying `approval: Some(_)`, ANY `ListPendingChallenges`, or ANY `ApproveAndSubmit` arriving on `AgentSock` MUST fail closed with `PermissionDenied` (`EPERM`).
  - Supported `GateRpcRequest` operations: `PingStatus`, `SubmitAction`, `EvaluateAndRollback`, `IssueChallenge`, `ListPendingChallenges` (`ApproveSock` only), `ApproveAndSubmit` (`ApproveSock` only), `InjectPhysicalEvdev`, and `DaemonStop`.
- **Pure-Safe `sd_notify` (`sd_notify_state`)**:
  - Reads `$NOTIFY_SOCKET` on Unix without `unsafe` (supporting both `@` Linux abstract sockets via `SocketAddr::from_abstract_name` and filesystem datagram sockets via `UnixDatagram::unbound().send_to(...)`).
  - Emits `READY=1` strictly after both `agent.sock` and `approve.sock` listeners are bound, `WATCHDOG=1` every `5 s` inside the `10 ms` poll tick loop, and `STOPPING=1` on graceful shutdown. Returns `Ok(false)` when `$NOTIFY_SOCKET` is unset or on non-Unix hosts.
- **C11 `--daemon-helper` Stdin/Stdout Pipe Protocol (`probes/linux_motor_wayland_probe.c` + `ActuatorHelperBridge`)**:
  - Spawned directly via `Command::new(helper_bin)` (`0` shell calls, RAII `Drop` sends `QUIT\n` + waits/kills so `0` orphan PIDs remain) with `--daemon-helper --runtime-dir <DIR> --display <NAME>`.
  - Creates/binds an isolated `0600` `AF_UNIX` headless virtual Wayland display socket `<DIR>/<NAME>` (`ID_SEAT=seat_daehan`, `seat0_uinput_opens=0`), opens readable `/dev/input/event*` (`O_RDONLY | O_NONBLOCK | O_CLOEXEC`, `EVIOCGID` skipping `0x0006/0xDAE4:0x0001`, tolerating `0` readable nodes when unprivileged), and multiplexes `evdev` fds + `STDIN_FILENO` + virtual Wayland fd in `epoll_create1(EPOLL_CLOEXEC)`.
  - Startup banner: `READY display=<PATH> seat=seat_daehan evdev_fds=<N> seat0_uinput_opens=0\n`.
  - Line commands:
    - `PING` -> `PONG evdev_fds=<N> preempt_events=<M> wayland_clients=<C> stuck_keys=0`
    - `ACTUATE VirtWayland <OP>` -> `OK surface=VirtWayland latency_us=<US> stuck_keys=0`
    - `ACTUATE SharedPrimary <OP>` -> checks non-blocking `epoll_wait(..., 0)` / physical preemption latch; replies `PREEMPTED latency_us=<US> stuck_keys=0` (`< 10 ms`) or `OK surface=SharedPrimary latency_us=<US> stuck_keys=0`
    - `RELEASE_ALL` -> clears virtual key bitmap, replies `RELEASED latency_us=<US> stuck_keys=0`
    - `QUIT` -> unlinks `<DIR>/<NAME>`, closes all fds, exits `0`.

## 3. Monotonic Taint Lattice, `VirtWayland` vs `seat0` Seat Isolation & `< 10 ms` `evdev` Yield
- `GateSessionState` enforces a monotonic lattice (`Clean -> Tainted` only). Reading external files, web/document streams, or GUI trees (`AtSpiQuery` / `DMA-BUF`) unconditionally sets `TaintTag::Tainted`, requiring single-use `approve.sock` `HMAC-SHA256` verification for `Tier 2`/`Tier 3` mutations.
- **Linux `Seat` Isolation (`0%` Background Cursor Hijack)**:
  1. **`MotorSurfaceMode::VirtWayland` (default background workspace)**: Executes inside an isolated headless Wayland display (`WAYLAND_DISPLAY=daehan-virt-0`, non-`seat0` / `ID_SEAT=seat_daehan`). Never opens untagged `seat0` `/dev/uinput`, guaranteeing `0` physical human cursor/focus interference.
  2. **`MotorSurfaceMode::SharedPrimary` (explicit `seat0` sharing)**: Ignores virtual self-events (`BUS_VIRTUAL = 0x06` or vendor:product `0xDAE4:0x0001`), monitors physical `seat0` `evdev` activity outside the LLM inference loop, and upon any physical human input preempts actuation in **`< 10 ms`** (target `< 2 ms`), emits all-keys/buttons-up (`EV_KEY = 0` + `SYN_REPORT` -> `0` stuck keys), and latches a human sovereignty holdoff window (`default 1,500 ms`).

## 4. Two-Phase WAL (`TxJournal`), `< 0.24 s` Atomic Process+WAL Rollback & `DHSLEEP1` Tagging
- **2-Phase WAL**: `.prep` + `sync_all()` -> pre-image snapshot (including `AbsentCreated` tombstones) + `sync_all()` -> atomic `.open` rename -> target mutation + `.committed` rename (`max_snapshots = 32`, `max_pinned_snapshots <= 8`, `statvfs >= 10%` free byte/inode guard).
- **Metacognitive Spinal Reflex (`< 0.24 s` = `240 ms`)**: Evaluate post-action verdict via `daehan_core::evaluate_metacognitive_rollback` (`exit_code != 0`, `visual_prediction_err > tau_vis_err`, or high-entropy ungrounded visual divergence). On fault, `daehan-gated` MUST immediately terminate any ephemeral virtual-session child process tree and roll back the `TxJournal` transaction to pre-image state in **`< 0.24 s`** (verifying `100%` pre-image SHA-256 parity and `0` orphan tombstones, never prompt-patching forward) and emit a CRC32C-signed `FailureEpisodeRecord` tagged exclusively for `Layer 39` (`Post-Attn(40) MoE(40)`) `DHSLEEP1` distillation.

## 5. `E2` / `E3` Verification Commands
- `python scripts/t0_boundary_check.py`
- `cargo test -p daehan-gate --release`
- `gcc -std=c11 -O2 -Wall -Wextra -Werror -o /tmp/daehan_motor_wayland_probe probes/linux_motor_wayland_probe.c && /tmp/daehan_motor_wayland_probe --self-test`
- `bash scripts/run_wsl2_e2.sh` (verifies Landlock/openat2/PSI/WAL probe, motor/wayland `--self-test`, and `--daemon-helper` `READY -> PING -> ACTUATE VirtWayland -> RELEASE_ALL -> QUIT` lifecycle)
