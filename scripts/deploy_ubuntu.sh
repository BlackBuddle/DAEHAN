#!/usr/bin/env bash
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
#
# Idempotent cross-PC Ubuntu 24.04+ deployment script for HPE-BrainOS (DAEHAN v3.4):
#   1. Builds --release Rust binaries (daehand, daehan-gated, daehanctl) and C11 Wayland/evdev helper
#   2. Delegates host profiling, 0600 HMAC key, 0700 cli_sandbox/state dirs, model registry,
#      and parameterized systemd --user units (with RestrictAddressFamilies=AF_UNIX on daehand)
#      strictly to `daehanctl init --auto --apply` (0 hardcoded user paths, 0 sudo)
#   3. Reloads, enables/starts user services, and verifies live gate-status & daemon-ping

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

XDG_DATA_HOME="${XDG_DATA_HOME:-${HOME}/.local/share}"
XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export XDG_DATA_HOME XDG_RUNTIME_DIR

SOURCE_MODEL_DIR="${SOURCE_MODEL_DIR:-${XDG_DATA_HOME}/daehan/models}"
BRIDGE_BIND_ADDR="${BRIDGE_BIND_ADDR:-127.0.0.1:8088}"
DAEHAN_MAX_SEQ_LEN="${DAEHAN_MAX_SEQ_LEN:-32768}"
export DAEHAN_MAX_SEQ_LEN

RELEASE_DIR="${REPO_ROOT}/target/release"
DAEHANCTL_BIN="${RELEASE_DIR}/daehanctl"
HELPER_BIN="${RELEASE_DIR}/daehan_motor_wayland_probe"
LANDLOCK_HELPER_BIN="${RELEASE_DIR}/daehan_landlock_exec"

echo "[1/4] Building release Rust binaries (daehand, daehan-gated, daehanctl) and C11 kernel helpers..."
cargo build --manifest-path "${REPO_ROOT}/Cargo.toml" --release \
    --bin daehand --bin daehan-gated --bin daehanctl

gcc -std=c11 -O2 -Wall -Wextra -Werror \
    -o "${HELPER_BIN}" \
    "${REPO_ROOT}/probes/linux_motor_wayland_probe.c"
chmod 0755 "${HELPER_BIN}"

gcc -std=c11 -O2 -Wall -Wextra -Werror \
    -o "${LANDLOCK_HELPER_BIN}" \
    "${REPO_ROOT}/probes/daehan_landlock_exec.c"
chmod 0755 "${LANDLOCK_HELPER_BIN}"

echo "[2/4] Delegating host initialization and systemd --user provisioning to daehanctl init --auto --apply..."
INIT_ARGS=(
    init
    --auto
    --apply
    --bin-dir "${RELEASE_DIR}"
    --bind "${BRIDGE_BIND_ADDR}"
)
if [ -d "${SOURCE_MODEL_DIR}" ] || [ -f "${SOURCE_MODEL_DIR}" ]; then
    INIT_ARGS+=(--model "${SOURCE_MODEL_DIR}")
fi
"${DAEHANCTL_BIN}" "${INIT_ARGS[@]}"

echo "[3/4] Reloading systemd --user and starting daehan-gated, daehand, and daehanctl-bridge..."
systemctl --user daemon-reload
systemctl --user enable --now daehan-gated.service daehand.service daehanctl-bridge.service

GATE_SOCK="${XDG_RUNTIME_DIR}/daehan-gate/agent.sock"
IPC_RING="${XDG_RUNTIME_DIR}/daehan/ipc.ring"

echo "[4/4] Verifying live daemon readiness..."
for _ in $(seq 1 60); do
    if [ -S "${GATE_SOCK}" ]; then
        break
    fi
    sleep 1
done

for _ in $(seq 1 240); do
    if "${DAEHANCTL_BIN}" daemon-ping --ipc-ring "${IPC_RING}" >/dev/null 2>&1; then
        break
    fi
    sleep 1
done

echo "--- Live daehan-gated status ---"
"${DAEHANCTL_BIN}" gate-status --gate-sock "${GATE_SOCK}"

echo "--- Live daehand daemon-ping ---"
"${DAEHANCTL_BIN}" daemon-ping --ipc-ring "${IPC_RING}"

if [ -f "${REPO_ROOT}/scripts/install_daehan_solace.sh" ] && { [ -d "${HOME}/Desktop" ] || [ -d "${HOME}/.local/share/applications" ]; }; then
    echo "--- Installing optional DAEHAN Solace desktop companion launcher ---"
    bash "${REPO_ROOT}/scripts/install_daehan_solace.sh"
fi

echo "DEPLOY OK: daehan-gated.service, daehand.service (AF_UNIX air-gap), and daehanctl-bridge.service are live."
