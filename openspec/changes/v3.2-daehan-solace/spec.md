<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
<!-- Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN) -->
# OpenSpec Change: `v3.2-daehan-solace` — `DAEHAN Solace` (`撫民`) Local AI Desktop Companion

- **Status**: Locked (`2026-12-15`, `docs/ETHOS.md` Clause 15)
- **Target Workspace**: `7-Crate` HPE-BrainOS (`DAEHAN v3.2`, `0` external Rust crates, `5/7` `#![forbid(unsafe_code)]`, dual `unsafe` quarantine in 5 whitelisted files) + `desktop/daehan_solace/` OS Desktop Companion (`0` `pip`, `0` `apt` mutations)
- **Visual SSOT**: `DESIGN.md` (`DAEHAN-Najeon` — Obsidian Lacquer & Jade Najeon, WCAG AA/AAA `B-01`, `D-01`, `D-02`, `M-04`, `M-05`)
- **Ported Motion & Yield Baseline**: Duktio `PointerMotionPacer`, `HumanPointerGuard`, and `SpringCursor` / `OverlayCore` (`S-01` / `S-02`)
- **Execution Waves**:
  - **Wave 0 (This Spec)**: Lock `docs/ETHOS.md` Clause 15 + `openspec/changes/v3.2-daehan-solace/spec.md`
  - **Wave 1 (Rust Core & Bridge)**: `crates/daehan-contract/src/solace.rs`, `crates/daehan-core/src/pointer_motion.rs`, `crates/daehan-core/src/solace.rs`, `crates/daehanctl/src/solace_bridge.rs` + `openai_server.rs` route wiring
  - **Wave 2 (Desktop OS Companion, Installer & QA)**: `desktop/assets/daehan-solace.svg`, `desktop/daehan-solace.desktop`, `desktop/daehan_solace/*.py`, `scripts/install_daehan_solace.sh`, `tests/test_solace_*.py`, and `daehan-4070s` `E3` verification

---

## 0. Non-Negotiable `T0` & Coexistence Invariants

1. **Zero Extra Rust Daemons & Unchanged `7-Crate` DAG**: Dependencies flow strictly downward (`daehan-contract` -> `daehan-core` -> `{daehan-slab, daehan-cortex-gpu, daehan-gate}` -> `daehand` -> `daehanctl`). `/v1/solace/*` is served directly by `daehanctl serve-openai` on `127.0.0.1` (`0` new Cargo crates, `0` external Cargo dependencies).
2. **Pure Core (`0` OS/FFI)**: `crates/daehan-contract/src/**/*.rs` and `crates/daehan-core/src/**/*.rs` contain `0` occurrences of `std::fs`, `std::net`, `std::process`, `std::os::`, or `extern "C"`. Clocks and sleepers are injected as plain integer timestamps (`now_ms: u64`) or pure traits.
3. **Dual Unsafe Quarantine & Zero Shell**: `5/7` crates enforce `#![forbid(unsafe_code)]`; `unsafe` remains quarantined strictly to the 5 existing `daehan-slab` / `daehan-cortex-gpu` files; `0` shell invocations (`sh`, `bash`, `cmd`, `powershell`) anywhere in Rust or Python subprocess spawning.
4. **Strict Theme Coexistence**: `DESIGN.md`, `branding/`, `theme/`, `openspec/changes/najeon-os-ui/`, `scripts/build_wallpaper_assets.py`, and `scripts/verify_theme_e2.py` are read-only external theme boundaries owned by the Najeon OS Theme track and MUST NOT be modified by Solace waves.
5. **License & Hygiene Gate**: Every authored source/spec file carries `SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0`, `docs/ETHOS.md` stays `<= 80` lines, and `python scripts/t0_boundary_check.py` exits `0`.

---

## 1. Identity & OS Desktop Launcher Integration

### 1.1 Naming & Application Identity
- **Product Name**: `DAEHAN Solace` (Korean emblem/subtitle: `撫民` / 무민 — *"to tend, comfort, and soothe the people"*; rendered in English/ASCII identifiers as `DAEHAN Solace` to eliminate collision with the *Moomin* trademark while preserving `대한 무민(撫民)`).
- **FreeDesktop Application ID**: `org.blackbuddle.daehan.solace` (`StartupWMClass=org.blackbuddle.daehan.solace`).
- **User Binary Entrypoint**: `~/.local/bin/daehan-solace` (`0755` executable wrapper invoking `exec python3 -m daehan_solace.main "$@"` with `PYTHONPATH` pointed to `<repo_root>/desktop` and `PYTHONUNBUFFERED=1`; `0` `GTK_THEME` exports).

### 1.2 Desktop Entry Schema (`desktop/daehan-solace.desktop`)
```ini
[Desktop Entry]
Version=1.0
Type=Application
Name=DAEHAN Solace
Name[ko]=DAEHAN Solace (대한 무민 · 撫民)
GenericName=Local AI Desktop Companion
GenericName[ko]=로컬 AI 데스크톱 동반자
Comment=HPE-BrainOS Local AI Screen Guide & Safe Co-Pilot (撫民)
Comment[ko]=화면을 읽고 안전하게 안내·보조하는 로컬 AI 동반자 (撫民)
Icon=daehan-solace
Exec=__HOME__/.local/bin/daehan-solace
Terminal=false
Categories=Utility;Accessibility;System;
StartupNotify=true
StartupWMClass=org.blackbuddle.daehan.solace
Keywords=DAEHAN;Solace;AI;Companion;무민;대한;
```

### 1.3 User-Space Idempotent Installer (`scripts/install_daehan_solace.sh`)
- **Zero Privilege Escalation**: Operates strictly under `$HOME` (`0` `sudo`, `0` `apt`, `0` `pip`).
- **CLI Modes**:
  - `scripts/install_daehan_solace.sh` (default idempotent install):
    1. Writes/updates `~/.local/bin/daehan-solace` (`chmod 0755`).
    2. Installs `desktop/assets/daehan-solace.svg` to `~/.local/share/icons/hicolor/scalable/apps/daehan-solace.svg` (`chmod 0644`), and if `~/.local/share/icons/Daehan-Najeon/scalable/apps/` exists, also copies `daehan-solace.svg` into `~/.local/share/icons/Daehan-Najeon/scalable/apps/daehan-solace.svg`.
    3. Substitutes `__HOME__` with `$HOME` to install `~/.local/share/applications/daehan-solace.desktop` (`chmod 0644`) and `~/Desktop/DAEHAN-Solace.desktop` (`chmod 0755` when `~/Desktop` exists or is created).
    4. Marks the GNOME 46 DING desktop icon trusted via `gio set "$HOME/Desktop/DAEHAN-Solace.desktop" metadata::trusted true` (using the user D-Bus session `/run/user/$(id -u)/bus` when invoked over SSH) and refreshes the desktop database via `update-desktop-database "$HOME/.local/share/applications"`.
  - `scripts/install_daehan_solace.sh --check`: Read-only verifier asserting executable `~/.local/bin/daehan-solace`, valid SVG `< 12 KB` in `hicolor` (and `Daehan-Najeon` if theme dir is present), valid `.desktop` files in `~/.local/share/applications/` and `~/Desktop/` (`0755`), and `gio info` `metadata::trusted == true` when GVFS session bus is active; exits `0` on full pass, `1` with actionable diagnostic on drift.
  - `scripts/install_daehan_solace.sh --uninstall`: Cleanly removes `~/.local/bin/daehan-solace`, both `.desktop` launchers, and installed `daehan-solace.svg` copies, then runs `update-desktop-database`.

---

## 2. Verified Target Host Calibration (`daehan-4070s`) & GTK4/GTK3 Process Isolation

### 2.1 Display Server & Asymmetric Dual-Monitor Topology (`daehan-4070s`)
- **Session**: Ubuntu 24.04.5 LTS, GNOME Shell 46.0 on **Xorg** (`XDG_SESSION_TYPE=x11`, `DISPLAY=:1`, `XAUTHORITY=/run/user/1000/gdm/Xauthority`).
- **Dual Asymmetric Monitors** (total X11 virtual root bounding box `3000x1920`, L-shaped active pixel union):
  - `DP-4` (left, portrait): `1080x1920+0+0` (`x in [0, 1080)`, `y in [0, 1920)`, `is_primary = false`)
  - `HDMI-0` (right, primary landscape): `1920x1080+1080+0` (`x in [1080, 3000)`, `y in [0, 1080)`, `is_primary = true`)
- **Dead-Zone & Strict Coordinate Split Invariant**: Coordinates `(x in [1080, 3000), y in [1080, 1920))` fall inside the `3000x1920` X11 bounding box but outside physical scanout! Both `daehan-core::solace` and `desktop/daehan_solace/` enforce a strict two-path coordinate rule against the **exact union of active `MonitorRect`s** (dynamically discovered at runtime, with `[DP-4, HDMI-0]` as the canonical calibration fixture):
  1. **Actuation Target Coordinates (`Click`, `Drag` start/end, `PointerMove`, `Scroll` target)**: MUST strictly satisfy `point_in_monitor_union(monitors, x, y)` (`0 <= x <= 16_384`, `0 <= y <= 16_384`, and inside at least one active `MonitorRect`). Any negative, `> 16_384`, off-screen, or asymmetric dead-zone `(1080..3000, 1080..1920)` coordinate is **NEVER clamped** and fails closed with `SolaceRiskTier::Blocked`.
  2. **Non-Actuating Visual Clamping (`clamp_to_monitor_union`)**: Restricted **STRICTLY** to non-actuating overlay annotations (`Circle`/`Spotlight`, `Arrow`, `Label`, `SomTag` `[1..N]` badges) and intermediate cross-monitor `PointerMotionPacer` glide waypoints between already-validated endpoints, while still rejecting raw inputs `< 0` or `> 16_384`.

### 2.2 Pre-Installed Host Stack (`0` `pip` / `0` `apt` Additions)
All desktop client components use only pre-verified Ubuntu 24.04.5 system packages on `daehan-4070s`:
- Python 3.12 stdlib + `python3-gi` (`PyGObject`), `GTK 4.14` (`Gtk 4.0`), `GTK 3.24` (`Gtk 3.0`), `pycairo` (`cairo`), `dbus` / `Gio.DBusProxy`, `Atspi 2.0`
- `ctypes` dynamic bindings to `libX11.so.6` and `libXtst.so.6` (plus optional `libeis.so.1` / `daehan-gated` `ActuatorHelperBridge` hook)
- `PipeWire` userland tools (`pw-record`, `pw-play`), `gio`, `update-desktop-database`

### 2.3 Mandatory GTK4 Main App + GTK3/Cairo Overlay Subprocess Isolation
PyGObject prohibits importing `Gtk 4.0` and `Gtk 3.0` within one process, and GTK4 omits X11 window-level click-through (`input_shape_combine_region`) and `set_keep_above` hints. Therefore:
1. **GTK4 Main Window (`desktop/daehan_solace/app.py`)**: Imports `gi.require_version("Gtk", "4.0")` exclusively and owns operator controls, telemetry, mode switching, and human-click-only `CoPilot` approval.
2. **GTK3/Cairo Click-Through Overlay Worker (`desktop/daehan_solace/overlay_worker.py`)**: Runs in a dedicated child process (`[sys.executable, "-m", "daehan_solace.overlay_worker"]`, `stdin=PIPE`, `stdout=PIPE`, `0` shell), importing `gi.require_version("Gtk", "3.0")` + `cairo` exclusively:
   - Configures RGBA visual (`screen.get_rgba_visual()`), `set_app_paintable(True)`, `set_decorated(False)`, `set_keep_above(True)`, `set_skip_taskbar_hint(True)`, `set_skip_pager_hint(True)`, `set_accept_focus(False)`, `stick()`, and applies `input_shape_combine_region(cairo.Region())` on `realize` and `size-allocate` so **100% of pointer/keyboard input passes straight through** to underlying X11 windows across `DP-4` and `HDMI-0`.
   - Runs a `60 Hz` (`16 ms`) `GLib.timeout_add` tick **only** while `OverlaySlotPool` or Set-of-Mark annotations are active (`0%` idle CPU when `Inactive`).
3. **Zero-Orphan Subprocess Lifecycle**: `overlay.py` wraps the worker handle in `try/finally` + `atexit` + signal handlers (`stdin.close()` -> `SIGTERM` -> `500 ms` wait -> `SIGKILL`), while `overlay_worker.py` self-terminates immediately on `{"op":"shutdown"}`, stdin `EOF`, or parent exit (`os.getppid() == 1`).

---

## 3. Visual & UX Contract (Strict SSOT: `DESIGN.md` DAEHAN-Najeon + Duktio 3-Tier Plain-Korean UX)

### 3.1 Exact `DESIGN.md` Color, Contrast & Typography Tokens

| Token | Value | Solace Surface & Contrast Rule (`DESIGN.md` `D-01` / `B-01` / `M-05`) |
|---|---|---|
| `bg-0` | `#0B0E11` | Obsidian Lacquer root window background & dark ink token |
| `bg-1` | `#13181E` | GTK4 cards/log pane; GTK3 overlay status pill fill at `92%` alpha (`rgba(19, 24, 30, 0.92)`) |
| `bg-2` | `#1B232C` | Headerbar, hover buttons, Tier 3 expander header, neutral `거절` button surface |
| `icon-squircle` | `#141A21` + `1px` `#2A3B45` | `daehan-solace.svg` baseplate fill + pearl-jade hairline rim (`DESIGN.md` §3.3 `M-04`) |
| `fg-1` | `#E6F2EE` | Pearl White primary text on `bg-0`/`bg-1`/`bg-2` (`> 13.5:1` WCAG AAA) |
| `fg-2` | `#9AB0AC` | Celadon Muted secondary labels, timestamps, captions (`>= 7.1:1` WCAG AAA) |
| `border-hairline` | `#26323D` | `1px` structural card/tier dividers & default overlay pill border |
| `border-interactive` | `#4A5D6E` | `1px` unfocused inputs/buttons (`M-05` affordance); `:focus-visible` uses `2px solid #3EC9B0` |
| `accent-jade` | `#3EC9B0` | Active mode toggle, `실행` / `승인 실행` primary CTA, AI cursor & outer click ripple, `[1..N]` badge fill |
| `accent-fg` | `#0B0E11` | **Mandatory dark ink on `#3EC9B0`, `#C9B27C`, `#E0B866`, and `#E26D67` fills (`9.39:1` AA+; NEVER white text `B-01`)** |
| `accent-gold` | `#C9B27C` | `撫民` subtitle trim, inner click ripple, spotlight callout frame (`#0B0E11` ink when filled) |
| `status-ok` | `#3EC9B0` | Connected bridge / healthy VRAM headroom dot & pill (`#0B0E11` ink when filled) |
| `status-warn` | `#E0B866` | `Preempted` / `AwaitingApproval` banner (`#0B0E11` ink when filled) & password lock pill (`••••`) |
| `status-err` | `#E26D67` | `즉시 중단 (Esc×2)` E-Stop fill (`#0B0E11` ink) & error text on `bg-1` (**NEVER `#B8403A` for UI text `B-01`**) |
| `status-stale` | `#7E919B` | `Disconnected` / idle / unconfigured CPU voice indicator |
| `font-stack` | `"Noto Sans CJK KR", "Ubuntu Sans", "Cantarell", sans-serif` + `"JetBrains Mono", "Ubuntu Mono", monospace` | Scoped `font-feature-settings: "tnum" 1` **ONLY** on numeric telemetry/countdown/mark-ID labels (`M-05`) |

- **Strict Anti-Slop Bans (`D-02`, `M-05`)**: ZERO purple/magenta gradients, ZERO neon haze/glows on operational chrome, ZERO emoji characters in UI labels/buttons/logs, ZERO card-in-card nesting clutter, and ZERO `GTK_THEME` environment exports.

### 3.2 Vector Application Icon (`desktop/assets/daehan-solace.svg`)
- `viewBox="0 0 64 64"`, file size `< 12 KB`, pure geometric SVG (`0` `<image>` base64 blobs, `0` `<filter>` blur).
- Outer squircle: `<rect x="4" y="4" width="56" height="56" rx="14" fill="#141A21" stroke="#2A3B45" stroke-width="1"/>`.
- Safe glyph box (`16–18%` padding -> `x,y in [11, 53]`): symmetric faceted najeon `撫民` protective wing-and-compass emblem inlaid in Celadon Jade (`#3EC9B0`, `#2A9D8F`), Mother-of-Pearl (`#E6F2EE`, `#A8D8CE`), and Pale Najeon Gold (`#C9B27C`, `stroke-width >= 1.25`).

### 3.3 3-Tier Plain-Korean GTK4 Window Layout (`desktop/daehan_solace/app.py`)
Compact tool-grade window (default `480x640`, minimum `420x520`, overflow-safe resizing):
1. **Headerbar (`bg-2` `#1B232C`, `1px` `#26323D` bottom hairline)**:
   - Left: `daehan-solace.svg` (`24x24`) + `DAEHAN Solace` (`fg-1` bold) + `撫民` gold-bordered badge.
   - Right: Live model & VRAM telemetry pill (`tnum`-scoped numeric label, e.g., `Qwen4-35B · 93.8 tok/s · VRAM 15.2% 여유`).
2. **Tier 1 — Primary Operator Controls (Always Visible)**:
   - **Mode Bar** (3 segmented buttons; active fill `#3EC9B0` with `#0B0E11` bold ink):
     - `보기만 (안내)` (`GuideOnly`, startup default — hard-blocks all OS actuation)
     - `승인 후 조작` (`CoPilot` — digest-bound human click approval per plan)
     - `자율 조작 (즉시 선점)` (`Autonomous` — low-risk GUI steps with `< 10 ms` human preemption; sensitive actions still require approval)
   - **Motion Speed Bar**: `자연스럽게` (`Natural`, default) | `빠르게` (`Fast`) | `즉시` (`Instant`).
   - **Emergency & Utility Strip**:
     - `즉시 중단 (Esc×2)` (`#E26D67` fill, `#0B0E11` bold ink — triggers `/v1/solace/cancel` + local `ReleaseAll` + overlay clear)
     - `되돌리기 (25 ms)` (triggers `/v1/solace/rollback`)
     - `번호 표시 [1..N]` (toggles AT-SPI2 Set-of-Mark `[1]..[N]` screen overlay)
     - `음성` (push-to-talk CPU-only PipeWire voice toggle)
   - **Command Input Row**: Plain-Korean entry (`placeholder="무엇을 도와드릴까요? (예: 화면 해상도 설정 위치 안내해 줘)"`, `#4A5D6E` border, `2px` `#3EC9B0` focus ring) + `실행` button (`#3EC9B0` fill, `#0B0E11` ink).
   - **Active Status & Approval Card (`5` UI States + `4` Safety States)**:
     - **5 UI States (`D-02`)**: `Default` (준비 완료 안내), `Loading` (`화면 요소 분석 및 계획 수립 중...`), `Empty` (감지된 조작 가능 요소 없음 안내), `Error` (`#E26D67` 실패 사유 및 복구 안내), `Overflow` (`Gtk.ScrolledWindow` + `Pango.EllipsizeMode` clean wrapping without horizontal clip).
     - **4 Safety States**: `Disconnected` (`브리지 연결 안 됨 · 로컬 화면 점검만 가능`, `#7E919B`), `Preempted` (`사람 입력 감지로 즉시 양보됨`, `#E0B866`), `AwaitingApproval` (`승인 대기 · 계획 무결성 해시 고정`, `#E0B866`), `E-Stop` (`비상 중단됨 · 모든 버튼/키 해제 완료`, `#E26D67`).
     - **Human-Click-Only Approval Sub-Bar** (shown strictly in `AwaitingApproval`): displays Korean action summary, target `[#]` app/element, risk tier badge, `action_digest_hex` (`plan_sha256`) 8-hex prefix (`tnum`), **`승인 실행`** (`#3EC9B0` fill, `#0B0E11` ink) and **`거절`** (`#1B232C` fill, `#E6F2EE` ink, `#4A5D6E` border). Rejects synthetic/self-injected clicks (Solace's own window geometry is unconditionally excluded from AI targeting). **Operator HMAC Signing Boundary**: `daehan-solace` reads the local `0600` operator key (`~/.config/daehan/gate_hmac.key` or `--hmac-key-file`) **ONLY** inside the physical human click callback of **`승인 실행`** to compute `provided_hmac_hex` for `POST /v1/solace/approve` (clicking **`거절`** sends `POST /v1/solace/cancel` with `reason: "operator_reject"` without reading the key), guaranteeing the LLM or bridge can NEVER self-sign or forge `provided_hmac_hex`.
3. **Tier 2 — Compact Activity Log & Human-Yield Indicator**:
   - Live Human-Yield strip: `사람 입력 감지 시 2.5초 양보 · 15초 동시작업 즉시전환` (displays live `tnum` remaining cooldown / co-use `INSTANT` window when triggered).
   - Bounded (`<= 50` rows) 1-line Korean activity & latency log (`tnum` timestamps).
4. **Tier 3 — Collapsed `Gtk.Expander` (`고급 설정 ▾`)**:
   - Localhost Bridge URL (`http://127.0.0.1:8088` default, loopback-only check), local `0600` operator HMAC key status (`~/.config/daehan/gate_hmac.key` permission check only; secret never rendered), Model hot-swap selector (`/v1/models` + `/v1/models/load`) & optional external hybrid backend toggle, Holdoff cooldown (`2500 ms` default, `500..10000 ms`), and PipeWire CPU-only ASR/TTS status (`GPU VRAM 점유 0 MiB`).

---

## 4. Rust Layer 1–3 Contract (`daehan-contract`, `daehan-core`, `daehanctl`)

### 4.1 Layer 1 Wire & Domain Schema (`crates/daehan-contract/src/solace.rs`)
Re-exported from `crates/daehan-contract/src/lib.rs` (`#![forbid(unsafe_code)]`, `0` OS I/O):

```rust
use crate::sleep_format::BoundedGuiOp;

pub const SOLACE_MAX_MONITORS: usize = 8;
pub const SOLACE_MAX_ELEMENTS: usize = 64;
pub const SOLACE_MAX_PLAN_STEPS: usize = 16;
pub const SOLACE_MAX_BOUNDED_OPS: usize = 64;
pub const SOLACE_MAX_GOAL_BYTES: usize = 4096;
pub const SOLACE_MAX_LABEL_CHARS: usize = 64;
pub const SOLACE_MAX_TYPE_TEXT_CHARS: usize = 512;
pub const SOLACE_MAX_KEY_MODIFIERS: usize = 4;
pub const SOLACE_MAX_SCROLL_DELTA: i16 = 12;
pub const SOLACE_MAX_ACTOR_ID_LEN: usize = 24;
pub const SOLACE_COORD_MAX_PX: i32 = 16_384;
pub const SOLACE_APPROVAL_TTL_MS: u64 = 60_000;
pub const SOLACE_REDACTED_MASK: &str = "••••";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MonitorRect {
    pub name: String,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub is_primary: bool,
}

impl MonitorRect {
    #[must_use]
    pub fn daehan_4070s_dual() -> [Self; 2]; // DP-4 (1080x1920+0+0) + HDMI-0 (1920x1080+1080+0 primary)
    #[must_use]
    pub const fn contains_px(&self, px: i32, py: i32) -> bool;
    #[must_use]
    pub fn clamp_px(&self, px: i32, py: i32) -> (i32, i32);
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SolaceMode {
    GuideOnly = 0,
    CoPilot = 1,
    Autonomous = 2,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SolaceMotionProfile {
    Natural = 0,
    Fast = 1,
    Instant = 2,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SolaceRiskTier {
    ReadOnly = 0,
    LowGui = 1,
    SensitiveRequiresApproval = 2,
    Blocked = 3,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SolaceSessionState {
    Idle = 0,
    Planning = 1,
    Guiding = 2,
    AwaitingApproval = 3,
    Executing = 4,
    Preempted = 5,
    EStop = 6,
    Error = 7,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SolaceElementRef {
    pub mark_id: u8,          // 1..=64
    pub app_name: String,
    pub role: String,
    pub label: String,        // Sanitized; "••••" when is_password == true
    pub bounds: [i32; 4],     // [x, y, width, height] in virtual X11 root px
    pub focused: bool,
    pub enabled: bool,
    pub is_password: bool,
    pub tainted: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SolaceOverlayOp {
    ClearAll,
    ShowMarks { marks: Vec<SolaceElementRef> }, // SomTag [1..N] non-actuating badges
    Spotlight {                                 // Circle + Label non-actuating callout
        mark_id: Option<u8>,
        bounds: [i32; 4],
        caption: String,
        step_ordinal: u8,
    },
    Arrow {                                     // Arrow + optional Label non-actuating guide
        from_px: [i32; 2],
        to_px: [i32; 2],
        label: Option<String>,
    },
    CursorEvent {
        actor_id: Option<String>, // Validated 1..=24 ASCII [A-Za-z0-9_-], default "primary"
        kind: String,             // "move" | "click" | "typing" | "key" | "read" | "thinking" | "hide"
        coord: Option<[i32; 2]>,
        bounds: Option<[i32; 4]>,
        label: Option<String>,
        password: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SolaceActionIntent {
    Annotate { mark_id: Option<u8>, bounds: [i32; 4], caption: String },
    ClearOverlay,
    PointerMove { x_px: i32, y_px: i32 },
    Click { mark_id: Option<u8>, x_px: i32, y_px: i32, button: u8, tap_count: u8 }, // button: 1..=3, tap_count: 1..=3
    Drag { start_x_px: i32, start_y_px: i32, end_x_px: i32, end_y_px: i32, button: u8 }, // button: 1..=3
    KeyTap { keycode: u16 }, // 1..=248 excluding 99 (SYSRQ), 116 (POWER), 142 (SLEEP)
    KeyCombo { modifiers: Vec<u16>, keycode: u16 }, // 1..=4 validated Linux modifier keycodes + valid keycode
    TypeText { mark_id: Option<u8>, text_utf8: String, password_field: bool }, // <= 512 UTF-8 chars, S-01/S-02 masked
    Scroll { x: i32, y: i32, delta_x: i16, delta_y: i16 }, // |delta_x| <= 12, |delta_y| <= 12
    ReleaseAll,
    Rollback { reason: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SolaceDesktopExecOp {
    Spinal(BoundedGuiOp), // PointerMove, ButtonClick { button: 1..=3 }, KeyTap, ReleaseAll
    Drag { start_x_px: u16, start_y_px: u16, end_x_px: u16, end_y_px: u16, button: u8 },
    KeyCombo { modifiers: Vec<u16>, keycode: u16 },
    TypeText { mark_id: Option<u8>, text_utf8: String, password_field: bool },
    Scroll { x_px: u16, y_px: u16, delta_x: i8, delta_y: i8 }, // XTest buttons 4/5/6/7, |delta| <= 12
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SolaceActionPlan {
    pub plan_id: String,
    pub session_id: String,
    pub mode: SolaceMode,
    pub motion_profile: SolaceMotionProfile,
    pub risk_tier: SolaceRiskTier,
    pub requires_approval: bool,
    pub tainted_context: bool,
    pub assistant_message_ko: String,
    pub intents: Vec<SolaceActionIntent>,
    pub overlay_ops: Vec<SolaceOverlayOp>,
    pub bounded_gui_ops: Vec<BoundedGuiOp>,         // daehan-gated spinal subset (<= 64); [] in GuideOnly & while AwaitingApproval
    pub desktop_exec_ops: Vec<SolaceDesktopExecOp>, // Desktop X11/XTest sequence (<= 64); [] in GuideOnly & while AwaitingApproval
    pub plan_sha256: [u8; 32],                      // Canonical SHA-256 (action_digest) over session_id + mode + intents + bounded_gui_ops + desktop_exec_ops
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SolacePlanRequest {
    pub session_id: String,
    pub goal: String,
    pub mode: SolaceMode,
    pub motion_profile: SolaceMotionProfile,
    pub monitors: Vec<MonitorRect>,
    pub elements: Vec<SolaceElementRef>,
    pub solace_window_bounds: Option<[i32; 4]>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SolacePlanResponse {
    pub state: SolaceSessionState,
    pub plan: SolaceActionPlan,
    pub approval_nonce_hex: Option<String>,    // 16-byte challenge_nonce hex (32 chars) when state == AwaitingApproval
    pub approval_session_id: Option<String>,   // Bound PendingApproval.session_id when state == AwaitingApproval
    pub action_digest_hex: Option<String>,     // Canonical SolaceActionPlan SHA-256 hex (64 chars) when state == AwaitingApproval
    pub approval_expires_unix_ms: Option<u64>, // Unix-epoch ms expiry (PendingApproval.expires_mono_ms) when state == AwaitingApproval
    pub model_id: String,
    pub elapsed_ms: f64,
    pub tokens_per_sec: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SolaceApproveRequest {
    pub session_id: String,
    pub nonce_hex: String,         // 16-byte challenge_nonce (32 hex chars)
    pub action_digest_hex: String, // 32-byte canonical SolaceActionPlan SHA-256 (64 hex chars)
    pub provided_hmac_hex: String, // 32-byte operator HMAC-SHA256 (64 hex chars, computed locally on human click)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SolaceApproveResponse {
    pub state: SolaceSessionState,
    pub plan_id: String,
    pub action_digest_hex: String,
    pub bounded_gui_ops: Vec<BoundedGuiOp>,
    pub desktop_exec_ops: Vec<SolaceDesktopExecOp>,
    pub overlay_ops: Vec<SolaceOverlayOp>,
}
```

### 4.2 Layer 2A Ported Duktio Motion, Human-Yield & Overlay Physics (`crates/daehan-core/src/pointer_motion.rs`)
1:1 deterministic, zero-I/O port of Duktio's `PointerMotionPacer.java`, `HumanPointerGuard.java`, and `uia/src/overlay/core.rs`:

1. **`PointerMotionPacer` Port**:
   - `pub const SKIP_GLIDE_DISTANCE: f64 = 0.005;`
   - Exact profile table (`MotionProfileTimings::for_profile(SolaceMotionProfile)`):

     | Parameter | `Natural` | `Fast` | `Instant` |
     |---|---|---|---|
     | `glide_min_ms` / `glide_max_ms` | `100` / `260` | `50` / `130` | `0` / `0` |
     | `glide_min_steps` / `glide_max_steps` | `6` / `16` | `4` / `8` | `1` / `1` |
     | `click_settle_ms` / `click_hold_ms` / `double_click_gap_ms` | `35` / `40` / `75` | `20` / `25` / `45` | `0` / `0` / `0` |
     | `drag_pre_glide_min_ms` / `drag_pre_glide_max_ms` | `90` / `220` | `50` / `120` | `0` / `0` |
     | `drag_pre_glide_min_steps` / `drag_pre_glide_max_steps` | `6` / `14` | `4` / `8` | `1` / `1` |
     | `drag_start_settle_ms` / `drag_post_down_hold_ms` | `40` / `45` | `20` / `25` | `0` / `0` |
     | `drag_min_ms` / `drag_max_ms` | `180` / `450` | `100` / `220` | `0` / `0` |
     | `drag_min_steps` / `drag_max_steps` | `12` / `30` | `8` / `16` | `1` / `1` |
     | `drag_end_settle_ms` / `inter_step_breath_ms` | `40` / `50` | `20` / `20` | `0` / `0` |

   - Curves: `clamp01(v)` (`!v.is_finite() => 0.5`), `cubic_ease_out(t) = 1.0 - (1.0 - c)^3` (glide), `smoothstep(t) = c^2 * (3.0 - 2.0 * c)` (drag).
   - Tap-`0` ripple callback (`on_tap_down(tap_idx)` triggers overlay ripple synchronization on `tap_idx == 0`; `taps` clamped `1..=3`).
   - **Guaranteed Release Invariant**: Drop-guarded `click` and `drag` runners guarantee `on_mouse_up()` is invoked whenever `pressed == true`, even if `abort_check` triggers mid-hold or a sink returns `false` (`PacerStatus::{Ok, Aborted, Failed}`).

2. **`HumanPointerGuard` Port**:
   - Constants: `DEFAULT_MID_ACTION_THRESHOLD_PX = 12`, `DEFAULT_BETWEEN_ACTION_THRESHOLD_PX = 20`, `DEFAULT_RAPID_SEQUENCE_WINDOW_MS = 3_000`, `DEFAULT_YIELD_COOLDOWN_MS = 2_500`, `DEFAULT_CO_USE_FAST_WINDOW_MS = 15_000`.
   - Methods taking explicit `now_ms: u64`:
     - `check_before_action(now_ms, cur_pos, external_human_input_at_ms) -> YieldDecision` (`"cooldown"` | `"moved_between_actions"`)
     - `record_ai_move_observed(obs_pos)`
     - `check_mid_action_yield(now_ms, cur_pos, external_human_input_at_ms) -> YieldDecision` (`"external_human_input"` | `"cooldown"` | `"moved_during_action"`)
     - `on_action_finished(now_ms, end_pos, yielded_by_human)`
     - `effective_profile(now_ms, configured: SolaceMotionProfile) -> SolaceMotionProfile` (automatically switches to `SolaceMotionProfile::Instant` for `15_000 ms` after any human activity to minimize shared-cursor occupancy).

3. **`SpringCursor`, `OverlayCore` & `OverlaySlotPool` Port**:
   - Critically damped 2D harmonic oscillator `SpringCursor` (`DEFAULT_SPRING_OMEGA = 30.0_f32`, `0%` overshoot, snap at `dist < 0.25 && speed < 8.0`).
   - 5-sample directional ghost trail (`MOTION_BLUR_SPEED_THRESHOLD = 420.0_f32`, `MOTION_BLUR_SAMPLES = 5`, `MOTION_BLUR_SHUTTER_SEC = 0.022`, `MOTION_BLUR_MAX_TRAIL_PX = 46.0`).
   - Click squash (`0.84 -> 1.0` over `140.0 ms` quadratic ease-out) and dual concentric ripples (`RIPPLE_DURATION_MS = 340.0`, `RIPPLE_INNER_DELAY_MS = 32.0`, max `4` live ripples).
   - Lifecycle & breath timers: `IDLE_HOLD_MS = 1400.0`, `THINKING_HOLD_MS = 12_000.0`, `IDLE_FADE_MS = 300.0`, `TYPING_DOT_STEP_MS = 260`, `THINKING_DOT_STEP_MS = 450`, `THINKING_BREATH_PERIOD_MS = 1800.0` (`0.55..=1.0` cosine wave), `DEFAULT_THINKING_LABEL = "생각 중"`, `MAX_BADGE_CHARS = 28`, multi-slot pool (`1..=16`, default `4`, `MAX_QUEUED_EVENTS = 64` coalescing consecutive `Move`/`Thinking` per `actor_id`).
   - **Security Rules `S-01` & `S-02`**:
     - `S-01`: `password == true` discards raw `label` at event ingress and forces `active_pill` / `format_slot_pill_text` to emit **only** `REDACTED_MASK` (`"••••"`), omitting slot `#N` prefixes and characters.
     - `S-02`: `OverlayKind::Typing` discards raw typed payloads at ingress (displaying only `"typing."`..`"typing..."` or `"••••"`), and `format_slot_pill_text(ordinal: u8, pill: &PillVisual)` never accepts raw `actor_id` strings.

### 4.3 Layer 2B Grounding, Sanitizer, Risk Gate & Session FSM (`crates/daehan-core/src/solace.rs`)
1. **Multi-Monitor Union Coordinate Validation vs Non-Actuating Clamping & Self-Window Exclusion**:
   - `point_in_monitor_union(monitors: &[MonitorRect], x_px: i32, y_px: i32) -> bool`: returns `true` iff `0 <= x_px && x_px <= SOLACE_COORD_MAX_PX` (`16_384`), `0 <= y_px && y_px <= SOLACE_COORD_MAX_PX`, and `(x_px, y_px)` lies strictly inside at least one active `MonitorRect`. Mandatory for **all actuation target coordinates** (`PointerMove`, `Click`, `Drag` start/end, `Scroll` `(x, y)`): negative values, `> 16_384`, off-screen points, and the `daehan-4070s` asymmetric dead zone `(1080..3000, 1080..1920)` below `HDMI-0` are **rejected** (never clamped) and fail closed with `SolaceRiskTier::Blocked`.
   - `clamp_to_monitor_union(monitors: &[MonitorRect], x_px: i32, y_px: i32) -> Option<(u16, u16, usize)>`: returns `None` if `monitors.is_empty()` or raw `x_px` / `y_px` is `< 0` or `> 16_384`; otherwise projects `(x_px, y_px)` onto the nearest active `MonitorRect` interior by minimum squared Euclidean distance. Restricted **STRICTLY** to non-actuating overlay annotations (`Circle`/`Spotlight`, `Arrow`, `Label`, `SomTag` `[1..N]` badges) and intermediate cross-monitor `PointerMotionPacer` glide waypoints between already-validated endpoints.
   - `point_in_rect(rect: [i32; 4], x_px: i32, y_px: i32) -> bool`: blocks any actuation target coordinate inside `solace_window_bounds` (`SolaceRiskTier::Blocked`).
   - `validate_actor_id(actor_id: Option<&str>) -> Result<String, SolaceValidationError>`: defaults `None` to `"primary"` and enforces `1..=24` ASCII `[A-Za-z0-9_-]` characters (`S-02` continues to omit raw `actor_id` text from rendered pills).
2. **AT-SPI2 Set-of-Mark `[1]..[N]` Ranker & Fence-Safe Prompt-Injection Sanitizer**:
   - `sanitize_atspi_text(raw: &str, max_chars: usize) -> (String, bool /* injection_detected */)`:
     - Strips ALL ASCII control chars (`< 0x20` except ASCII space `0x20`, plus `0x7F` DEL and C1 controls `U+0080..U+009F`), Unicode Bidi overrides/isolates (`U+202A..U+202E`, `U+2066..U+2069`, `U+200E`, `U+200F`, `U+061C`), and ALL case-insensitive XML/fence/ChatML/role delimiter tags — explicitly stripping `<tool_call>`, `</tool_call>`, `<|tool_call|>`, `<|/tool_call|>`, `<untrusted_screen_state>`, `</untrusted_screen_state>`, `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, `<system>`, `</system>`, `<user>`, `</user>`, `<assistant>`, `</assistant>`, `<think>`, `</think>`, and any residual `<...>` tag or raw `<` / `>` delimiter so untrusted widget strings can NEVER escape or close `<untrusted_screen_state>` — then enforces `max_chars` per element (`SOLACE_MAX_LABEL_CHARS = 64` for `label` / `app_name` / window titles, `32` for `role`).
     - Sets `tainted = true` whenever any control/Bidi/delimiter/tag token was stripped or `app_name` belongs to untrusted content surfaces (web browsers, email clients, chat apps, document viewers); password fields (`role == "password text"` or `is_password`) have `label` replaced unconditionally by `"••••"`.
   - `rank_set_of_mark_elements(raw, monitors, solace_window_bounds, goal) -> Vec<SolaceElementRef>`:
     - Excludes `org.blackbuddle.daehan.solace` / `daehan-solace` elements, zero-area elements, and elements outside `monitors`.
     - Ranks interactive roles + `focused` + `enabled` + goal keyword overlap and assigns deterministic `mark_id = 1..=N` (`N <= 64`).
3. **Prefix-KV-Friendly System Prompt, Trusted/Untrusted Fence Isolation & Closed Tool Schema Builder**:
   - `build_solace_system_prompt() -> &'static str` and `build_solace_tool_defs() -> Vec<BackendToolDef>`:
     - `100%` static, timestamp-free system prompt + 9 deterministic closed tool definitions (`solace_annotate`, `solace_clear_overlay`, `solace_move`, `solace_click`, `solace_drag`, `solace_key` [`KeyTap` when `modifiers` is empty, `KeyCombo` otherwise], `solace_type`, `solace_scroll`, `solace_rollback`) so Clause 14 Prefix KV + `DeltaNet` snapshot caching reuses the entire system+tool prefix across multi-turn Solace sessions with `0.0` drift.
     - **Strict Fence Isolation**: In the trailing `User` message, trusted `SolaceMode`, trusted `MonitorRect` union geometry, and the operator's `goal` (`<= 4096 B`) are placed **STRICTLY OUTSIDE** `<untrusted_screen_state>...</untrusted_screen_state>`. **ONLY** the sanitized AT-SPI2 `[1]..[N]` widget table and sanitized window/app titles live inside `<untrusted_screen_state>...</untrusted_screen_state>`, paired with `tainted = true` (`plan.tainted_context = true` whenever screen elements are present or any element has `tainted == true`).
4. **Fail-Closed Risk Classifier, Operator HMAC Approval & Dual Strictly-Typed Lowering**:
   - **`GuideOnly` Hard Actuation Block**: When `mode == SolaceMode::GuideOnly`, both `bounded_gui_ops` and `desktop_exec_ops` are **unconditionally empty (`Vec::new()`)**; any model-emitted actuation intent (`PointerMove`/`Click`/`Drag`/`KeyTap`/`KeyCombo`/`TypeText`/`Scroll`) is converted into a non-actuating `SolaceOverlayOp::Spotlight` guidance callout (`SolaceRiskTier::ReadOnly`).
   - **Mandatory High-Risk Escalation (`SensitiveRequiresApproval`)**: Even in `Autonomous` mode, any intent targeting password fields (`is_password` / `password_field`), terminal apps (`gnome-terminal`, `kgx`, `xterm`, `alacritty`, `kitty`, `wezterm`, `konsole`), auth/polkit dialogs, destructive/financial/external-send labels (`삭제`, `비우기`, `포맷`, `초기화`, `결제`, `송금`, `전송`, `제출`, `보내기`, `종료`, `재부팅`, `delete`, `format`, `wipe`, `pay`, `send`, `submit`, `sudo`, `rm `), or `tainted_context == true` with `TypeText`/Return/`KeyCombo` submission forces `risk_tier = SolaceRiskTier::SensitiveRequiresApproval` and `requires_approval = true`.
   - **Hard Block (`Blocked`)**: Any actuation target failing `point_in_monitor_union` (negative, `> 16_384`, off-screen, or asymmetric dead zone `(1080..3000, 1080..1920)` on `DP-4`+`HDMI-0`), any target inside `solace_window_bounds`, forbidden Linux system keycodes (`POWER = 116`, `SYSRQ = 99`, `SLEEP = 142`, VT/SAK `KeyCombo`s, unapproved modifier codes outside `{29, 97, 42, 54, 56, 100, 125, 126}`, `modifiers.len() > 4`, or any spinal op failing `BoundedGuiOp::is_valid()`), `TypeText` exceeding `512` UTF-8 chars, or `Scroll` exceeding `|delta_x| <= 12 && |delta_y| <= 12` fails closed with `SolaceRiskTier::Blocked` (`0` ops emitted).
   - **Operator-Key HMAC Approval (`daehan_contract::PendingApproval::verify_and_consume`)**: In `CoPilot` mode (or whenever `risk_tier == SensitiveRequiresApproval`), any non-empty actuation plan issues a single-use `daehan_contract::PendingApproval { session_id, challenge_nonce, action_sha256: plan.plan_sha256, expires_mono_ms: approval_expires_unix_ms, consumed: false }` (`SOLACE_APPROVAL_TTL_MS = 60_000`) and populates `SolacePlanResponse.{approval_nonce_hex, approval_session_id, action_digest_hex, approval_expires_unix_ms}` while redacting `plan.bounded_gui_ops` and `plan.desktop_exec_ops` to `[]` on the wire. Approval succeeds **ONLY** when `PendingApproval::verify_and_consume(&operator_hmac_key, &provided_hmac, now_unix_ms, &action_digest)` returns `true` over `PendingApproval::compute_hmac`'s exact preimage `(session_id.len() as u64).to_le_bytes() || session_id.as_bytes() || challenge_nonce || action_sha256 || approval_expires_unix_ms.to_le_bytes()`.
   - **Two Strictly-Typed Lowering Functions (`0` Impossible `BoundedGuiOp` Casts)**:
     1. `lower_to_bounded_gui_ops(intents: &[SolaceActionIntent]) -> Result<Vec<BoundedGuiOp>, SolaceLoweringError>`: lowers strictly the `daehan-gated` spinal subset (`PointerMove` -> `BoundedGuiOp::PointerMove`, `Click { button: 1..=3, tap_count: 1..=3 }` -> `1..=3` `BoundedGuiOp::ButtonClick`, `KeyTap { keycode }` -> `BoundedGuiOp::KeyTap`, `ReleaseAll` -> `BoundedGuiOp::ReleaseAll`), capped at `<= 64` ops with every op asserting `op.is_valid()` (never forcing `Drag`, `KeyCombo`, `TypeText`, or `Scroll` into `BoundedGuiOp`).
     2. `lower_to_desktop_client_ops(intents: &[SolaceActionIntent]) -> Result<Vec<SolaceDesktopExecOp>, SolaceLoweringError>`: lowers the full validated desktop sequence (`Spinal(BoundedGuiOp)`, `Drag`, `KeyCombo { modifiers, keycode }`, `TypeText { mark_id, text_utf8, password_field }`, `Scroll { x_px, y_px, delta_x, delta_y }`), capped at `<= 64` ops. Desktop execution of `KeyCombo`, `TypeText` (`<= 512` UTF-8 chars, `password_field` `S-01`/`S-02` `"••••"` masking), `Scroll` (XTest buttons `4/5/6/7`, `|delta| <= 12`), and `Drag` runs **ONLY** after `SolaceActionPlan` canonical digest (`plan_sha256`) + `PendingApproval::verify_and_consume` operator HMAC verification passes (or unapproved `LowGui` in `Autonomous` mode when `requires_approval == false`).
5. **`SolaceSessionFsm`**:
   - Pure state machine managing `SolaceSessionState`, `daehan_contract::PendingApproval`, `HumanPointerGuard`, and `OverlaySlotPool` (routed by validated `actor_id`, default `"primary"`); enforces single-use `PendingApproval::verify_and_consume`, withholds `bounded_gui_ops` and `desktop_exec_ops` until `Executing`, and transitions `< 1 ms` `* -> Preempted` (or `EStop`) emitting `[BoundedGuiOp::ReleaseAll]` + `SolaceOverlayOp::ClearAll`.

### 4.4 Layer 3 Localhost Bridge & `OpenAiServerConfig` (`crates/daehanctl/src/solace_bridge.rs` -> `openai_server.rs`)
Mounted directly inside `daehanctl serve-openai` (`#![forbid(unsafe_code)]`, `MAX_CONCURRENT_HTTP_WORKERS = 16` bounded worker pool, non-blocking during decode):
- **`OpenAiServerConfig` Extensions (`crates/daehanctl/src/openai_server.rs`)**:
  - Adds `pub gate_agent_sock: Option<PathBuf>` (`Default`: `None`, CLI flag `--gate-sock <PATH>` on `daehanctl serve-openai`; connects via `GateSocketClient` to `/run/daehan-gate/agent.sock` when configured/present, with clean fallback to deterministic sim/local `TxJournal` state when `prefer_sim == true` or in headless `E2`).
  - Adds `pub hmac_key_file: Option<PathBuf>` (`Default`: `None`, CLI flag `--hmac-key-file <PATH>` on `daehanctl serve-openai`; loads the operator's `0600` 32-byte HMAC secret from `--hmac-key-file` or `~/.config/daehan/gate_hmac.key` strictly for server-side `PendingApproval::verify_and_consume` verification, with explicit temp-file / deterministic sim fallback in `E2`; NEVER returns or self-signs `provided_hmac_hex`).
- **Loopback-Only Enforcement**: Every `/v1/solace/*` handler checks `peer_addr.ip().is_loopback()` (`127.0.0.1` or `::1`) and immediately returns `403 Forbidden` for any non-loopback peer.
- **Routes**:
  1. `GET /v1/solace/status`: Returns live `SolaceSessionState`, configured `mode`, `motion_profile`, `effective_motion_profile` (`Instant` during `15 s` co-use window), `human_yield_remaining_ms`, active `model_id`, backend kind, and free VRAM headroom telemetry without blocking behind active generation.
  2. `POST /v1/solace/plan`: Accepts `SolacePlanRequest`, sanitizes/ranks AT-SPI2 elements, places trusted `mode`/`monitors`/`goal` outside `<untrusted_screen_state>` (with only sanitized widget rows/window titles inside), registers a per-request **`Arc<AtomicBool>` `cancel_flag`** inside `SolaceBridgeState`, and runs **`InferenceBackendPort::infer_stream`** (`on_chunk: |chunk| !cancel_flag.load(Ordering::Acquire)`) with Prefix-KV-friendly Solace tools. If cancelled mid-stream (`finish_reason == BackendFinishReason::Cancelled`), discards partial tool calls without arming execution; otherwise classifies risk, lowers both `bounded_gui_ops` and `desktop_exec_ops`, updates `SolaceSessionFsm`, and returns `SolacePlanResponse` (redacting `bounded_gui_ops` and `desktop_exec_ops` to `[]` while `state == AwaitingApproval` or `mode == GuideOnly`).
  3. `POST /v1/solace/approve`: Requires `SolaceApproveRequest { session_id, nonce_hex, action_digest_hex, provided_hmac_hex }`. Verifies `session_id` + `nonce_hex` against the active challenge and calls `PendingApproval::verify_and_consume(&operator_hmac_key, &provided_hmac, now_unix_ms, &action_digest)` (`403 Forbidden` / `409 Conflict` on HMAC mismatch, digest tamper, wrong session/nonce, expiry, or single-use replay; NEVER self-signed by the bridge or LLM). On pass, records spinal `bounded_gui_ops` audit/actuation with `gate_agent_sock` when attached (or sim/local state in `E2`), transitions `SolaceSessionFsm` to `Executing`, and returns `SolaceApproveResponse` releasing the verified `bounded_gui_ops`, `desktop_exec_ops`, and `overlay_ops`.
  4. `POST /v1/solace/cancel`: Immediate `< 10 ms` preemption / E-Stop / operator-reject endpoint (`reason`: `"double_esc"` | `"human_pointer_yield"` | `"user_button"` | `"estop"` | `"operator_reject"`). Arriving concurrently on another worker thread of `MAX_CONCURRENT_HTTP_WORKERS = 16`, it atomically flips `cancel_flag.store(true, Ordering::Release)` on `SolaceBridgeState`, updates `HumanPointerGuard`, purges any `PendingApproval`, transitions `SolaceSessionFsm` to `Preempted` (`EStop` on `"estop"`, `Idle` on `"operator_reject"`), and returns `{ "state": "Preempted", "release_all": true, "release_ops": [{"op": "ReleaseAll"}], "overlay_ops": [{"op": "ClearAll"}] }` in **`< 1 ms`**. On the very next token tick, the active `infer_stream` callback returns `false`, triggering `IpcRingOpenAiBackend`'s built-in in-band stream cancellation (`StreamClientAction::Cancel`, `flags = 1`) immediately with zero `daehand` single-loop deadlock.
  5. `POST /v1/solace/rollback`: Dispatches `< 240 ms` atomic `TxJournal` + `VirtualProcessRegistry` rollback to `daehan-gated` over `OpenAiServerConfig.gate_agent_sock` (`GateSocketClient`, sub-`25 ms` fast path on pure workspace/UI state; deterministic local receipt when `prefer_sim == true` or in `E2`), resets FSM to `Idle`, and returns `{ "rolled_back": true, "elapsed_ms", "release_ops": [{"op": "ReleaseAll"}] }`.

---

## 5. Desktop OS Client Contract (`desktop/daehan_solace/`)

### 5.1 Module Architecture (`desktop/daehan_solace/`)

| Module | GTK / OS Imports | Responsibility |
|---|---|---|
| `__init__.py` | Stdlib only | Version `"3.2.0"`, `APP_ID = "org.blackbuddle.daehan.solace"`, `REDACTED_MASK = "••••"` |
| `main.py` | Stdlib only (lazy dispatch) | CLI parser (`--self-check`, `--overlay-demo --duration`, `--guide`, `--bridge-url`, `--hmac-key-file`, `--sim`), `:1` `XAUTHORITY` discovery, `0` `GTK_THEME` guard |
| `models.py` | Stdlib `dataclasses`/`enum` | Exact Python mirror of `daehan-contract::solace` schemas + `DESIGN.md` color token constants |
| `client.py` | Stdlib `urllib.request`, `hmac` | Loopback-validated (`127.0.0.1` / `::1` only) HTTP JSON client for `/v1/solace/*` and `/v1/models*` + human-click-only `0600` `gate_hmac.key` `PendingApproval` signer |
| `eye.py` | `Atspi 2.0`, `Gdk` / `xrandr` | Multi-monitor union discovery (`DP-4` + `HDMI-0`), bounded AT-SPI2 scan (`<= 512` nodes, `< 40 ms`), self-window exclusion, `S-01` password masking |
| `pointer_motion.py` | Stdlib `math`/`time` | Exact Python mirror of `PointerMotionPacer`, `HumanPointerGuard`, and `OverlayCore` physics for `< 10 ms` local sub-step preemption |
| `overlay.py` | Stdlib `subprocess` | Spawns & supervises `overlay_worker.py` over JSON-lines `stdin`/`stdout` with `try/finally` + `atexit` `SIGTERM`->`SIGKILL` (`0` orphan PIDs) |
| `overlay_worker.py` | **`Gtk 3.0` + `cairo` ONLY** | Isolated click-through RGBA X11 overlay (`set_keep_above`, `set_skip_taskbar_hint`, `set_accept_focus(False)`, empty `cairo.Region()` input shape) |
| `actuator.py` | `ctypes` `libX11`/`libXtst` | `GuideOnly` hard block, `--sim` virtual recorder, post-HMAC-approval `SolaceDesktopExecOp` execution (`Spinal`, `Drag`, `KeyCombo` modifier+key, `<= 512`-char UTF-8 `TypeText` with `S-01`/`S-02` `password_field` masking, XTest `4/5/6/7` `Scroll` `|delta| <= 12`), cross-monitor waypoint clamping, `1–4 ms` `XQueryPointer` + `Double-Esc` `< 10 ms` abort & `ReleaseAll` |
| `voice.py` | `subprocess` `pw-record`/`pw-play` | Optional CPU-only PipeWire audio capture/playback (`CUDA_VISIBLE_DEVICES=""` enforced; **`0 B` GPU VRAM**) |
| `app.py` | **`Gtk 4.0` ONLY** | Main DAEHAN-Najeon GTK4 window (`Gtk.CssProvider`), 3-tier plain-Korean UX, 5 UI + 4 safety states, human-click-only `0600` HMAC `CoPilot` approval |

### 5.2 CLI Flags (`~/.local/bin/daehan-solace`)
- `--self-check`: Executes non-disruptive readiness audit (GTK4 availability, isolated GTK3 `overlay_worker.py` ping + clean exit with `0` orphan PIDs, Cairo RGBA visual, AT-SPI2 bus, `DP-4`+`HDMI-0` monitor union geometry, `libX11`/`libXtst` loadability, `pw-record`/`pw-play` presence with `0` VRAM usage, `DESIGN.md` `B-01` token/SVG checks, and `/v1/solace/status` probe), prints structured JSON report, and exits `0`.
- `--overlay-demo --duration <sec>`: Runs click-through `overlay_worker.py` for `<sec>` seconds (`2.0` default), renders a Najeon `SpringCursor` glide + dual ripple + `[1]` spotlight callout (`0` `XTest` physical cursor motion), tears down worker cleanly (`0` orphan PIDs), and exits `0`.
- `--guide "<goal>"`: Captures AT-SPI2 screen elements, calls `POST /v1/solace/plan` in `GuideOnly` mode (`0` actuation), renders spotlight callouts (unless `--sim`), prints Korean guidance, and exits `0`.
- `--bridge-url <url>`: Localhost bridge URL (default `http://127.0.0.1:8088`; fails closed on non-loopback hosts).
- `--hmac-key-file <path>`: Local `0600` operator HMAC secret file (default `~/.config/daehan/gate_hmac.key`; read strictly upon human click on `승인 실행`, or test key path in `--sim` / `E2`).
- `--sim`: Headless simulation mode (synthetic `DP-4`+`HDMI-0` monitors, synthetic AT-SPI2 fixtures, `SimActuator`, headless overlay model) enabling deterministic `E2` execution on Windows and headless Linux with `0` OS GUI input injection.

### 5.3 JSON-Lines Overlay Subprocess Protocol (`overlay.py <-> overlay_worker.py`)
- **Parent -> Worker (`stdin`, UTF-8 JSON line `<= 64 KiB`)**:
  - `{"op": "ping", "seq": 1}`
  - `{"op": "set_monitors", "monitors": [{"name": "DP-4", "x": 0, "y": 0, "width": 1080, "height": 1920, "is_primary": false}, {"name": "HDMI-0", "x": 1080, "y": 0, "width": 1920, "height": 1080, "is_primary": true}]}`
  - `{"op": "cursor_event", "actor_id": "primary", "kind": "move"|"click"|"typing"|"key"|"read"|"thinking"|"hide", "coord": [1600, 540], "bounds": [1520, 510, 160, 60], "label": "설정", "password": false}`
  - `{"op": "show_marks", "marks": [{"mark_id": 1, "bounds": [1520, 510, 160, 60], "label": "디스플레이", "is_password": false}]}`
  - `{"op": "spotlight", "mark_id": 1, "bounds": [1520, 510, 160, 60], "caption": "여기를 눌러 해상도를 변경합니다", "step_ordinal": 1}`
  - `{"op": "arrow", "from_px": [1400, 420], "to_px": [1520, 510], "label": "해상도 선택"}`
  - `{"op": "clear_all"}`
  - `{"op": "shutdown"}`
- **Worker -> Parent (`stdout`, UTF-8 JSON line)**:
  - `{"event": "ready", "pid": 41200, "gtk_version": "3.24", "click_through": true, "monitors": 2}`
  - `{"event": "pong", "seq": 1, "active_slots": 0, "needs_tick": false}`
  - `{"event": "exiting", "reason": "shutdown"|"eof"|"ppid_lost"}`

### 5.4 PipeWire CPU-Only Voice Pipeline (`desktop/daehan_solace/voice.py`)
- Captures push-to-talk `16 kHz` mono `s16le` PCM via `["pw-record", "--rate", "16000", "--channels", "1", "--format", "s16", "-"]` and plays synthesized WAV/PCM via `["pw-play", "-"]` (`0` shell, bounded capture duration `<= 15 s`).
- Any optional local CPU ASR/TTS subprocess is spawned with `env["CUDA_VISIBLE_DEVICES"] = ""` so **`0 B` GPU VRAM is ever allocated**, preserving `100%` of dGPU VRAM headroom for `daehand` (`Qwen4-35B-A3B`). When no local CPU ASR/TTS binary is installed, `voice.py` reports `available = false` cleanly in Tier 3 without error or crash.

---

## 6. Verification Plan (`T0` / `E2` / `E3`)

1. **`T0` Structural & Hygiene Gate**:
   - `python scripts/t0_boundary_check.py` -> MUST exit `0` (`docs/ETHOS.md <= 80` lines, `7-crate` 4-layer DAG, `5/7` `#![forbid(unsafe_code)]`, `0` core OS/FFI imports, `0` shell, `0` leaks).
2. **`E2` Deterministic Cross-Platform Test Suite (Windows & Linux Headless)**:
   - `cargo test --workspace --release` -> MUST exit `0`, covering:
     - `daehan-contract::solace` canonical `plan_sha256` (`action_digest_hex`), `SolaceApproveRequest`, `SolaceOverlayOp::CursorEvent.actor_id` validation (`1..=24` ASCII `[A-Za-z0-9_-]`, default `"primary"`), & `MonitorRect` bounds.
     - `daehan-core::pointer_motion` 1:1 Duktio parity (`NATURAL`/`FAST`/`INSTANT` timings, `SKIP_GLIDE_DISTANCE=0.005`, `cubic_ease_out`, `smoothstep`, mid-hold abort guaranteed `on_mouse_up`, `HumanPointerGuard` `12px`/`20px`/`3000ms`/`2500ms`/`15000ms` co-use `Instant`, `SpringCursor` `omega=30.0`, `>420px/s` 5-ghost blur, `0.84->1.0` squash, `340ms`/`32ms` dual ripples, `S-01`/`S-02` `REDACTED_MASK="••••"`).
     - `daehan-core::solace` `DP-4`+`HDMI-0` L-union dead-zone `(1080..3000, 1080..1920)` / negative / `> 16_384` fail-closed `Blocked` rejection on actuation targets vs strict overlay/glide-waypoint clamping, self-window exclusion, AT-SPI2 `</untrusted_screen_state>`/`<tool_call>`/`<system>`/`<|im_start|>`/ASCII `< 0x20`/Bidi stripping with trusted `SolaceMode`+`goal` kept strictly outside `<untrusted_screen_state>`, `GuideOnly` `0`-ops invariant, dual `lower_to_bounded_gui_ops` + `lower_to_desktop_client_ops` lowering parity, `CoPilot` single-use `daehan_contract::PendingApproval::verify_and_consume` operator-HMAC verification (forged/self-signed/replay/expiry/tamper rejection), and `< 1 ms` `SolaceSessionFsm` preemption.
     - `daehanctl::solace_bridge` `OpenAiServerConfig.{gate_agent_sock, hmac_key_file}`, loopback-only `403` guard, concurrent `/v1/solace/cancel` `< 1 ms` `Arc<AtomicBool>` `infer_stream` preemption (`{state: "Preempted", release_all: true}` with zero single-loop deadlock), and `/v1/solace/{status,plan,approve,cancel,rollback}` round-trips.
   - `python -m unittest discover -s tests -p "test_solace_*.py" -v` -> MUST exit `0` (`--sim --self-check`, human-click-only `0600` `--hmac-key-file` signing & `SolaceDesktopExecOp` gating, `pointer_motion.py` parity & guaranteed release, `DESIGN.md` palette/`B-01` `#0B0E11` dark-ink-on-jade CSS/SVG audit, `daehan-solace.svg < 12 KB`, and `overlay.py` subprocess `0`-orphan teardown).
3. **`E3` Target Host Live Verification (`daehan-4070s`, Non-Disruptive)**:
   - `bash scripts/install_daehan_solace.sh && bash scripts/install_daehan_solace.sh --check` -> PASS (`~/.local/bin/daehan-solace`, `hicolor` + `Daehan-Najeon` icons, app menu + `~/Desktop/DAEHAN-Solace.desktop` `0755` trusted).
   - `DISPLAY=:1 XAUTHORITY=/run/user/1000/gdm/Xauthority ~/.local/bin/daehan-solace --self-check` -> PASS (GTK4 + isolated GTK3 Cairo click-through worker, AT-SPI2, `DP-4` `1080x1920+0+0` + `HDMI-0` `1920x1080+1080+0`, PipeWire `0`-VRAM voice check).
   - `DISPLAY=:1 XAUTHORITY=/run/user/1000/gdm/Xauthority ~/.local/bin/daehan-solace --overlay-demo --duration 2.0` -> PASS (`0` physical cursor hijacks, `pgrep -f overlay_worker.py` confirms `0` orphan PIDs after exit).
   - Live `Qwen4-35B-A3B` `/v1/solace/{status,plan,cancel}` localhost round-trip -> PASS (`GuideOnly` `bounded_gui_ops == []` & `desktop_exec_ops == []`, Prefix-KV reuse active, `< 10 ms` `infer_stream` `cancel_flag` preemption + `ReleaseAll`).
   - Throughput & VRAM Non-Regression -> `Qwen4 >= 90.0 tok/s` and free VRAM headroom `>= 12.0%`.
