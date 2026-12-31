<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# OpenSpec: `ipc-and-longrun-os`

- **Version**: `2.5.0` (2026-12-14, `HPE-BrainOS v3.1` Phase 5 Live `daehand` <-> `daehan-gated` Dual-Socket Closed-Loop Wiring, `sd_notify` Lifecycle, `daehanctl gate-approve` CLI & `scripts/deploy_daehan_4070s.sh`)
- **Source Files**: `crates/daehand/**`, `crates/daehanctl/**`, `crates/daehan-slab/**`, `probes/linux_sensory_stem_probe.c`, `probes/linux_motor_wayland_probe.c`, `scripts/deploy_daehan_4070s.sh`, `scripts/*.sh`

## 1. Lock-Free Cacheline-Aligned Epoch Ring (`daehan-ipc`) & Phase 5 Live Gate Telemetry
- **Quarantined `SharedMemoryArena` (`crates/daehan-slab/src/aligned_arena.rs` ONLY)**: Encapsulates `mmap(MAP_SHARED)` / `MapViewOfFile` behind safe atomic accessors so `daehand` and `daehanctl` enforce `#![forbid(unsafe_code)]`. Rings bind inside `/run/daehan/` (`0750`, never `/dev/shm`).
- **Resident `daehand` Lifecycle, `sd_notify` & `IpcControlOp` Extensions**:
  - Emits pure-safe `daehan_gate::sd_notify_state`: `"EXTEND_TIMEOUT_USEC=240000000"` before `HeterogeneousInferenceEngine::load` (paired with `TimeoutStartSec=300s` in `SystemdServiceContract::render_unit_file` so `systemd --user` never kills 28 GB checkpoint loading), `"READY=1"` immediately after `SharedIpcRing` (+ optional `SharedSensoryRing`) binds, `"WATCHDOG=1"` every `5 s` inside the `10 ms` tick loop, and `"STOPPING=1"` before returning from `run_resident_daemon`.
  - Loads immutable `model.daehan-hot`, `model.daehan-slab`, and optional `model.daehan-vis` ONCE at startup, plus optional companion `model.daehan-sleep` (`DHSLEEP1` `Gen A/B` double-buffered `Layer 39` micro-expert bank) into pre-allocated RAM (`0 B` hot-loop heap alloc).
  - Services `IpcPromptPacket` (`DHPR`) and `IpcControlPacket` (`DHCT`: `Ping = 1`, `SensoryOff = 2`, `DaemonStop = 3`, `MultimodalInfer = 4`, `SleepDistill = 5`, `MotorReflexStatus = 6`) over `SharedIpcRing` (`DHRING01`), reporting live `gate_connected` and `gate_agent_sock` status in `Ping` and `MotorReflexStatus` JSON telemetry.

## 2. `10 ms` `PSI` + Endocrine Runtime, `systemd` Dual-Daemon & Live `--gate-sock` Closed Loop
- **`systemd` Dual-Daemon Contract (`scripts/deploy_daehan_4070s.sh`)**:
  - `daehan-gated.service` (`Type=notify`, `WatchdogSec=15s`, `OOMScoreAdjust=-200`, `RuntimeDirectory=daehan-gate` `0700`) runs `daehan-gated --serve` over physically separated `%t/daehan-gate/{agent.sock,approve.sock}` with a `0600` 256-bit HMAC key (`~/.config/daehan/gate_hmac.key`) and the compiled C11 `daehan_motor_wayland_probe` `--daemon-helper`.
  - `daehand.service` (`Type=notify`, `TimeoutStartSec=300s`, `WatchdogSec=15s`, `OOMScoreAdjust=300`, `RuntimeDirectory=daehan` `0750`, `After=daehan-gated.service`, `Wants=daehan-gated.service`) runs `daehand --model-dir ~/models/daehan-runtime --ipc-ring %t/daehan/ipc.ring --sensory-ring %t/daehan/sensory.ring --gate-sock %t/daehan-gate/agent.sock` using read-only symlinks to immutable base checkpoints.
- **Live `--gate-sock <PATH>` `<tool_call>` -> `daehan-gated` -> `< 0.24 s` Rollback -> Automatic `10 ms` Idle `DHSLEEP1` Consolidation**:
  1. When `daehand` is configured with `--gate-sock <PATH>`, validated `<tool_call>` (`parse_safe_exec_request` -> `ActionPacket::ExecDirectSpec`) and bounded prompt action directives (`MutateFiles`, `GuiMotorAct`) are dispatched over `agent.sock` via `GateSocketClient::connect_agent` (`DHG1` CRC32C framing, `5 s` timeout).
  2. Tainted turns (`pkt.tainted == true`) propagate monotonic taint to `daehan-gated` so Tier 2/3 actions fail closed with `PermissionDenied` (`EPERM`); `daehand` automatically calls `issue_challenge` on `agent.sock` and includes `APPROVAL_REQUIRED nonce=<32HEX> session=<ID>` in response metadata.
  3. On execution fault (`exit_code != 0` or transactional fault), `daehand` invokes `GateSocketClient::evaluate_and_rollback` with the turn's real final-layer `engine.last_final_post_norm()` (`Layer 39` on `40L`) and an MGS-orthogonal `correction_dir` (orthogonalized against clean `anchor_hiddens`), receives the `< 240 ms` pre-image SHA-256 verified rollback receipt + CRC32C-verified `FailureEpisodeRecord`, and enqueues it in RAM (`0` eager `4 KB` SSD writes; faulting turns are never recorded as clean anchors).
  4. On the next idle `10 ms` endocrine tick (`idle_sec >= 0.05 && action.sleep_flush_ok == 1 && sleep_coord.queued_episodes() > 0`), `daehand` automatically distills & commits the `2 MiB`-aligned `DHSLEEP1` `Gen A/B` bank (`kv_drift == 0.0`, `anchor_interference == 0.0`) and hot-swaps active `Layer 39`.

## 3. Direct-NVMe Hippocampus, Volatile Sensory Privacy & `daehanctl` Operator Suite
- **Dynamic Raw Partition Discovery (`PARTLABEL=daehan-hippocampus`, `udev 0660 root:daehan`)**: Rejects whole-disk, mounted/swap, unaligned, or regular-file `Btrfs compress=zstd:1` fallback paths; supports multi-extent (`N × 2 MiB`) `O_DIRECT | O_DSYNC` commits gated by `DailyTbwBudgetGuard` (`<= 16.0 GB/day`).
- **Volatile Sensory Ring (`DHSENS01`) & Live `daehanctl` Operator Commands**:
  - Keeps `DRM/DMA-BUF` / headless Wayland frame capture in volatile `tmpfs` (`daehanctl sensory-off` atomic zeroize).
  - `daehanctl gate-approve --approve-sock <PATH> [--hmac-key-hex <64HEX> | --hmac-key-file <PATH>] [--list | --nonce <32HEX> --session <ID> [--action-cmd "<SAFE_CMD>"]] [--json-out <FILE>]`: connects exclusively via `GateSocketClient::connect_approve` (`ApproveSock`), lists pending challenges or signs and submits single-use HMAC-SHA256 `ApprovalToken`s via `ApproveChannel::sign_challenge` + `approve_and_submit` (replay and `agent.sock` smuggling fail closed with `EPERM`).
  - `daehanctl gate-status --gate-sock <PATH>` queries live `daehan-gated --serve` telemetry (`helper_active`, `wayland_display`, `evdev_watched_fds`, `seat0_uinput_opens`, `rollbacks`); `daehanctl motor-act --gate-sock <PATH> [--inject-evdev]` dispatches live `GuiMotorAct` (`VirtWayland` / `SharedPrimary`) and prints the live `MotorExecReceipt` JSON.

## 4. `E2` / `E3` Verification Commands
- `python scripts/t0_boundary_check.py` ; `bash -n scripts/deploy_daehan_4070s.sh`
- `cargo test --workspace --release`
- `daehanctl gate-status --gate-sock <AGENT_SOCK>` ; `daehanctl gate-approve --approve-sock <APPROVE_SOCK> --list` ; `daehanctl motor-act --gate-sock <AGENT_SOCK> --surface virt-wayland --op pointer-move --x 320 --y 240`
- `gcc -std=c11 -O2 -Wall -Wextra -Werror -o /tmp/daehan_motor_wayland_probe probes/linux_motor_wayland_probe.c && /tmp/daehan_motor_wayland_probe --self-test`
