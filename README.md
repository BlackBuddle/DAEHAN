<div align="center">

<img src="branding/png/daehan-logo-256.png" alt="DAEHAN HPE-BrainOS Master Emblem" width="136" height="136" />

# DAEHAN (`HPE-BrainOS v3.6.0`)

**`H`eterogeneous `P`rocessing `E`ngine BrainOS · `D`eterministic `A`gent `E`ngine on `H`ugePage-`A`ligned `N`ative-CPU & GPU**

*Brain-Inspired Heterogeneous GPU+CPU AI-Native Linux Runtime executing 35B MoE + 27L Vision models within a bounded 12 GiB desktop VRAM envelope.*<br/>
*Zero external Rust crates · Air-gapped `AF_UNIX` compute plane · Kernel-enforced Landlock & 0.190 ms hardware preemption.*

<p>
  <img src="https://img.shields.io/badge/Rust-0%20External%20Crates-3EC9B0?style=flat-square&logo=rust&logoColor=0B0E11&labelColor=10151B" alt="Rust 0 External Crates" />
  <img src="https://img.shields.io/badge/Ubuntu-24.04.5%20LTS-151C24?style=flat-square&logo=ubuntu&logoColor=E6F2EE&labelColor=10151B" alt="Ubuntu 24.04.5 LTS" />
  <img src="https://img.shields.io/badge/KV%20Cache-32K%20Planar%20RHT__INT8-C9B27C?style=flat-square&labelColor=10151B" alt="32K Planar RHT_INT8 KV" />
  <img src="https://img.shields.io/badge/Compute%20Plane-Air--Gapped%200%20std%3A%3Anet-3EC9B0?style=flat-square&labelColor=10151B" alt="Air-Gapped 0 std::net" />
  <img src="https://img.shields.io/badge/License-PolyForm--Noncommercial--1.0.0-1B2430?style=flat-square&labelColor=10151B" alt="PolyForm-Noncommercial-1.0.0" />
  <a href="paper/DAEHAN_Paper.pdf"><img src="https://img.shields.io/badge/Paper-IEEE%209--Page%20PDF-C9B27C?style=flat-square&logo=adobeacrobatreader&logoColor=0B0E11&labelColor=10151B" alt="IEEE Systems Architecture Paper PDF" /></a>
</p>

<img src="branding/svg/daehan-readme-banner.svg" alt="DAEHAN v3.6.0 Architectural Banner" width="100%" />

</div>

---

## Overview

**DAEHAN (`HPE-BrainOS v3.6.0`)** is a pure-Rust (`0` third-party crates), air-gapped AI-Native Linux runtime for Ubuntu 24.04.5+ designed to coexist cleanly with unmodified desktop applications (browsers, IDEs, containers, games, and CLIs) under strict memory and safety envelopes.

- **Single-Engine Heterogeneous Execution**: Runs a unified `4-bit` (`IQ4_XS`/`Q4_K`) `W4` compute graph via `DHHOT002` v3, `DHSLAB02` `ReadOnlyFileMmap`, runtime-loaded `libcuda.so.1` `0-Spill` (`<= 128`-reg) PTX kernels, `32K` Planar `RHT_INT8` KV (`-74.6%` KV footprint), `64 MiB` elastic VRAM chunks, and `500 ms` PSI/VRAM reclaim — falling back cleanly to `NativeCpuSimd` (`AVX-512`/`AVX2`/`Scalar` bit-exact `Q24.40`) when no GPU is present.
- **3-Plane Air-Gapped Separation**: Isolates **Control & Agent Harness (`daehanctl`)** from the **Air-Gapped Compute Engine (`daehand`, `0 std::net`, `AF_UNIX` only)** and the **Spinal Security Gate (`daehan-gated`, `#![forbid(unsafe_code)]`, Landlock + `HMAC-SHA256` + 2-Phase `TxJournal` WAL + `< 10 ms` `evdev` preemption)**.
- **Multimodal & Agent-Ready**: Integrates native pure-Rust `PNG`/`BMP`/`sensory://` 16-slot shared-memory vision (`DHSENS02`), GPU-batched `27L ViT`, OCP `F8_E4M3` streaming, `DHSLEEP1` orthogonal sleep consolidation (`0.0` KV/DeltaNet drift), 5-agent fleet connectors, `DAEHAN Solace` desktop companion, and the `DAEHAN-Najeon` Ubuntu theme.

---

## System Architecture

```mermaid
flowchart TB
    subgraph CTRL["Plane 1 · Control & Agent Fleet Harness (daehanctl)"]
        FLEET["5-Agent Fleet (Antigravity / OpenCode / Codex / Herdr / Orca) + Solace HUD"]
        GW["Unified 3-Route Gateway (127.0.0.1:8080/v1: chat / messages / responses + Drain)"]
    end

    subgraph COMP["Plane 2 · Air-Gapped Compute Engine (daehand · 0 std::net)"]
        IPC["/run/user/UID/daehan/ipc.ring (MAP_SHARED <=4 MiB DHFR/DHST CRC32C)"]
        SENS["/run/user/UID/daehan/sensory.ring (tmpfs DHSENS02 16-Slot sensory://)"]
        ENGINE["32K UnifiedComposableEngine (RHT_INT8 KV · 0-Spill PTX · 27L ViT · 10ms PSI · DHSLEEP1)"]
    end

    subgraph GATE["Plane 3 · Spinal Security Gate (daehan-gated · forbid unsafe)"]
        SPINE["CFG SafeExecSpec · TaintLattice · HMAC approve.sock · Landlock · evdev · TxJournal WAL"]
    end

    subgraph KERN["Ring 0 · Ubuntu 24.04.5+ Linux Kernel"]
        HW["libcuda.so.1 PTX · ReadOnlyFileMmap DHSLAB02 · io_uring O_DIRECT · Landlock ABI v4-v7"]
    end

    FLEET --> GW
    GW -->|"AF_UNIX / DHFR SSE"| IPC
    SENS -->|"0 Disk Writes"| ENGINE
    IPC --> ENGINE
    ENGINE --> HW
    ENGINE -->|"agent.sock (No Shell)"| SPINE
    FLEET -->|"approve.sock (HMAC-SHA256)"| SPINE
    SPINE --> HW
```

### Execution Planes

| Plane | Binary / Service | Privilege & Network Boundary | Core Responsibilities |
|---|---|---|---|
| **Control & Harness** | `daehanctl` (`daehan-openai.service`) | Loopback HTTP/SSE (`127.0.0.1:8080/v1`) · `#![forbid(unsafe_code)]` | Unified 3-route gateway, graceful drain, `apps/{solace,vlm}`, MCP stdio, 5-agent fleet `connect` |
| **Air-Gapped Compute** | `daehand` (`daehand.service`) | **Zero `std::net`** (`RestrictAddressFamilies=AF_UNIX`) · `#![forbid(unsafe_code)]` | `32K` `RHT_INT8` KV, `0-Spill` PTX, `27L ViT`, `10 ms` PSI control, `DHSLEEP1`, live hot-swap |
| **Spinal Security Gate** | `daehan-gated` (`daehan-gated.service`) | Split `agent.sock` / `approve.sock` · `#![forbid(unsafe_code)]` | CFG execution (0 shell), `TaintLattice`, Landlock, `evdev` preemption, `< 240 ms` 2-Phase WAL |

### `7-Crate` `4-Layer` Unidirectional Workspace DAG (`0` External Dependencies)

```text
Layer 4 · Control & Application Shell
  └── daehanctl           (3-Route OpenAI/Anthropic/Responses GW, 5-Agent Fleet, MCP, L4 apps/{solace,vlm})
        │
Layer 3 · Air-Gapped Resident Runtime
  └── daehand             (0 std::net AF_UNIX Daemon, 32K UnifiedComposableEngine, DHSENS02, 500ms Reclaim)
        │
Layer 2 · Hardware & Kernel Boundary Adapters (Dual Unsafe Quarantine)
  ├── daehan-cortex-gpu   (libcuda.so.1 FFI [1 unsafe file], 0-Spill PTX, Batched 27L ViT, P8/DeepSleep)
  ├── daehan-slab         (ReadOnlyFileMmap DHSLAB02, AVX-512/AVX2 Q24.40, F8_E4M3, DHPLE001, DHSLEEP1)
  └── daehan-gate         (forbid(unsafe): HMAC-SHA256, Landlock, VirtWayland/evdev, TxJournal WAL)
        │
Layer 1 · Pure Deterministic Core & Wire Contracts (0 OS I/O, forbid(unsafe))
  ├── daehan-core         (PNG/BMP codec, RHT_INT8 math, 16K PromptLookup, EMA Speculative Gate, PSI PID)
  └── daehan-contract     (DHHOT002 / DHSLAB02 / DHVIS001 / DHPLE001 / DHSLEEP1, DHFR/DHST, CRC32C/HMAC)
```

---

## Equal-Hardware Performance & Hard Safety Envelope

All measurements below are captured on equal consumer hardware (`Ubuntu 24.04.5 LTS`, `0 B` swap) with **no** hidden cloud offload.

### Equal-Hardware Coexistence (`RTX 4070 SUPER 12 GiB` + `i7-11700K` + `31 GiB DDR4`)

| Runtime / Configuration | Decode Throughput (`M=1` / `SPEC`) | TTFT (Cold / Warm `32K`) | Idle / Min Free VRAM | Peak Host RSS | Memory Coexistence Delta |
|---|---|---|---|---|---|
| **DAEHAN v3.6.0 (`32K RHT_INT8`)** | **`44.50`** (`M=1`, max `47.74`) · **`106.61–124.86 tok/s`** (`SPEC`) | **`1,058.7 ms`** / **`682.4 ms`** (**`8.33x`**) | **`3,718 MiB`** (**`66.4%` free** · `12.16%` min) | **`15,667.4 MiB`** | **Baseline (`>= 12%` VRAM floor preserved)** |
| `DAEHAN v3.4` (`4K F32 KV`) | `45.24 tok/s` (`M=1`, max `50.34`) | `2,085.2 ms` (cold) | `3,221 MiB` (`70.4%` free · `12.56%` min) | `22,018.1 MiB` | `1.97x` slower cold TTFT vs `v3.6.0` |
| `llama.cpp b13356` (`-ot Fit`, `4K`) | `48.57 tok/s` (`M=1`) | `742.1 ms` (cold) | `10,298 MiB` (`12.8%` free, static 24/7) | `21,474.8 MiB` | **`-27.0%` Peak Host RSS** by DAEHAN |
| `llama.cpp b13356` (`-ot Max`, `4K`) | `50.52 tok/s` (`M=1`) | `626.1 ms` (cold) | `11,432 MiB` (**`3.35%` min free · starvation**) | `25,524.0 MiB` | **`-38.6%` Peak Host RSS** by DAEHAN |

### End-to-End Architectural & Spinal Safety Envelope

| Subsystem / Invariant | Verified Measurement | Hard Contract / SLA |
|---|---|---|
| **PTX JIT & Cross-Tier Determinism** | `LOCAL_SIZE_BYTES == 0` · `<= 128` regs · `Q24.40` `0`-ULP | Associative GPU/CPU parity & `SOL%` gate |
| **Physical Hardware Preemption (`evdev`)** | **`0.190 ms`** physical preemption (`0` stuck keys) | `< 10.0 ms` human override SLA |
| **2-Phase `TxJournal` WAL Atomic Rollback** | **`20.6–31.0 ms`** (command + file SHA-256 + child teardown) | `< 240.0 ms` SLA · `100%` state restoration |
| **Orthogonal Sleep Consolidation (`DHSLEEP1`)** | **`0.0`** KV/`DeltaNet` drift · `0.000000` anchor interference | Base checkpoint `0 B` mutation · Gen A/B flip |
| **Zero-Shell Redteam & Air-Gap Gate** | `100/100` blocked · `0` `std::net` in `daehand` · `5/7` `forbid(unsafe)` | Verified by `python scripts/check_architecture.py` |

---

## 5-Agent Fleet & Multimodal Quick Start

### 1. Deploy Resident Services & Connect the 5-Agent Fleet

```bash
# Build & deploy resident systemd user services (daehan-gated + daehand + daehan-openai)
bash scripts/deploy_ubuntu.sh
systemctl --user is-active daehan-gated.service daehand.service daehan-openai.service

# Preview or apply configuration for all 5 agent harnesses (or pick one individually)
./target/release/daehanctl connect all --dry-run --endpoint http://127.0.0.1:8080 --model qwen4-35b-a3b
./target/release/daehanctl connect all --apply --workspace /path/to/repo --endpoint http://127.0.0.1:8080

# Individual fleet connectors: antigravity | opencode | codex | herdr | orca | all
./target/release/daehanctl connect antigravity --apply --workspace /path/to/repo --endpoint http://127.0.0.1:8080
./target/release/daehanctl connect opencode    --apply --workspace /path/to/repo --endpoint http://127.0.0.1:8080
./target/release/daehanctl connect codex       --apply --workspace /path/to/repo --endpoint http://127.0.0.1:8080
./target/release/daehanctl connect herdr       --apply --endpoint http://127.0.0.1:8080
./target/release/daehanctl connect orca        --apply --workspace /path/to/repo --endpoint http://127.0.0.1:8080
```

### 2. Multimodal `sensory://` VLM & `DAEHAN Solace v3.6.0` Desktop Companion HUD

```bash
# Zero-disk-write sensory:// multimodal VLM query via 16-slot tmpfs DHSENS02 ring
./target/release/daehanctl chat --ipc-ring "$XDG_RUNTIME_DIR/daehan/ipc.ring" \
  --image "sensory://0" --prompt "Inspect the active desktop window and summarize telemetry."

# Launch DAEHAN Solace v3.6.0 (hybrid AT-SPI2 + 27L ViT visual grounding with fail-closed
# password suppression, live unspoofed 4-gauge telemetry deck, 60 Hz optical Cairo reticle)
python -m desktop.daehan_solace.main --self-check --sim
python -m desktop.daehan_solace.main --overlay-demo --duration 2.0 --sim
```

### 3. `DAEHAN-Najeon` Ubuntu Theme (Landscape + Portrait) & Interactive Solace Studio

```bash
# Install user-space theme (16:9 landscape + 9:16 portrait XMLs; zero sudo required)
bash theme/install.sh --user-only

# Activate the 9:16 vertical portrait edition directly (1080x1920 / 1440x2560)
bash theme/install.sh --user-only --portrait

# Inspect interactive Theme, Dual-Monitor & Section 06 Solace v3.6.0 Reticle Studio locally
# - Theme & Solace v3.6.0 Studio: theme/preview/index.html#sec-solace
```

### 4. Local Verification Suite

```bash
python scripts/check_architecture.py
python scripts/verify_theme.py
python -m unittest discover -s tests -p "test_*.py"
cargo test --workspace --release
```

---

## Visual Identity — `DAEHAN-Najeon` (`16:9` & `9:16` Edition)

| Master Emblem (`Obsidian & Celadon S-Ribbon`) | Landscape (`16:9` · `1920x1080` / `2560x1440`) | Portrait (`9:16` · `1080x1920` / `1440x2560`) |
| :---: | :---: | :---: |
| <img src="branding/png/daehan-logo-256.png" alt="DAEHAN Master Emblem" width="160" /> | <img src="theme/wallpapers/daehan-najeon-dark-1920x1080.png" alt="DAEHAN-Najeon Landscape Wallpaper" width="380" /> | <img src="theme/wallpapers/daehan-najeon-dark-portrait-1080x1920.png" alt="DAEHAN-Najeon Portrait Wallpaper" width="128" /> |

---

## Repository Layout

```text
DAEHAN/
├── crates/                      # 7-crate 4-layer pure-Rust workspace (0 external crates)
│   ├── daehan-contract/         # L1 wire schemas, binary formats, CRC32C/HMAC
│   ├── daehan-core/             # L1 RHT_INT8 math, PNG/BMP codec, speculative EMA, PSI control
│   ├── daehan-slab/             # L2 ReadOnlyFileMmap DHSLAB02, AVX-512/AVX2, F8_E4M3, DHSLEEP1
│   ├── daehan-cortex-gpu/       # L2 libcuda.so.1 PTX (0-Spill), batched 27L ViT, P8/DeepSleep
│   ├── daehan-gate/             # L2 Landlock, HMAC-SHA256, VirtWayland/evdev, TxJournal WAL
│   ├── daehand/                 # L3 air-gapped AF_UNIX inference & reclaim daemon (0 std::net)
│   └── daehanctl/               # L4 3-route gateway, 5-agent connect, MCP stdio, apps/{solace,vlm}
├── desktop/                     # DAEHAN Solace v3.6.0 GTK4 HUD (AT-SPI2 + 27L ViT) + 60 Hz Cairo overlay
├── theme/                       # DAEHAN-Najeon GTK4/GTK3/GNOME 46/GDM3/Plymouth + 16:9 & 9:16 wallpapers
├── branding/                    # Master sculptural emblem (PNG/SVG), symbolic mark & README banner
├── paper/                       # Systems architecture paper (DAEHAN_Paper.pdf & DAEHAN_Paper.md)
├── docs/                        # Invariant contracts (INVARIANTS.md), architecture & deep design docs
├── probes/                      # Kernel Landlock, sensory, motor & first-principles roofline probes
├── scripts/                     # Build, deployment, architecture check & visual theme verification gates
├── tests/                       # Automated Python & desktop companion test suites
├── DESIGN.md                    # Frosted-obsidian & celadon visual identity specification
└── LICENSE                      # PolyForm Noncommercial License 1.0.0
```

---

<div align="center">
  <sub>
    <strong>HPE-BrainOS · DAEHAN v3.6.0</strong> — Architecture Paper: <a href="paper/DAEHAN_Paper.pdf">PDF</a> · <a href="paper/DAEHAN_Paper.md">Markdown</a> · Design Spec: <a href="DESIGN.md">DESIGN.md</a> · License: <a href="LICENSE">PolyForm-Noncommercial-1.0.0</a><br/>
    Copyright &copy; 2026 BlackBuddle. Strictly non-commercial; commercial use and AI/ML model training ingestion are prohibited (<a href="NOTICE">NOTICE</a>).
  </sub>
</div>
