<div align="center">

<img src="branding/png/daehan-logo-256.png" alt="DAEHAN HPE-BrainOS Master Emblem" width="136" height="136" />

# DAEHAN (`HPE-BrainOS v4.2.0`)

**`H`eterogeneous `P`rocessing `E`ngine BrainOS · `D`eterministic `A`gent `E`ngine on `H`ugePage-`A`ligned `N`ative-CPU & GPU**

*Brain-Inspired Heterogeneous GPU+CPU AI-Native Linux OS Runtime executing `Qwen4-35B-A3B` (`51.97 tok/s` `IQ4_XS`) and universal zero-conversion `GGUF`/`safetensors` models within a live-elastic `12 GiB` desktop VRAM envelope.*<br/>
*Zero external Rust crates · Air-gapped `AF_UNIX` compute plane · 3-Tier Causal Arbiter + Live `12%–80%` Reserve Dial · MCP-Free `/v1/os/*` Bus & `/ui` Console.*

<p>
  <img src="https://img.shields.io/badge/Release-v4.2.0-3EC9B0?style=flat-square&labelColor=10151B" alt="Release v4.2.0" />
  <img src="https://img.shields.io/badge/Rust-0%20External%20Crates-3EC9B0?style=flat-square&logo=rust&logoColor=0B0E11&labelColor=10151B" alt="Rust 0 External Crates" />
  <img src="https://img.shields.io/badge/Ubuntu-24.04.5%20LTS-151C24?style=flat-square&logo=ubuntu&logoColor=E6F2EE&labelColor=10151B" alt="Ubuntu 24.04.5 LTS" />
  <img src="https://img.shields.io/badge/KV%20Cache-32K%20Planar%20RHT__INT8-C9B27C?style=flat-square&labelColor=10151B" alt="32K Planar RHT_INT8 KV" />
  <img src="https://img.shields.io/badge/Compute%20Plane-Air--Gapped%200%20std%3A%3Anet-3EC9B0?style=flat-square&labelColor=10151B" alt="Air-Gapped 0 std::net" />
  <img src="https://img.shields.io/badge/License-PolyForm--Noncommercial--1.0.0-1B2430?style=flat-square&labelColor=10151B" alt="PolyForm-Noncommercial-1.0.0" />
  <a href="paper/DAEHAN_Paper.pdf"><img src="https://img.shields.io/badge/Paper-IEEE%209--Page%20PDF-C9B27C?style=flat-square&logo=adobeacrobatreader&logoColor=0B0E11&labelColor=10151B" alt="IEEE Systems Architecture Paper PDF" /></a>
</p>

<img src="branding/svg/daehan-readme-banner.svg" alt="DAEHAN v4.2.0 Architectural Banner" width="100%" />

</div>

---

## Overview

**DAEHAN (`HPE-BrainOS v4.2.0`)** is a pure-Rust (`0` third-party crates), air-gapped AI-Native Linux OS runtime for Ubuntu 24.04.5+ built to execute heavyweight MoE, Dense, Hybrid, and Vision models on consumer hardware while coexisting seamlessly with unmodified desktop apps (browsers, IDEs, containers, games, and CLIs).

- **Universal Heterogeneous Inference (`v4.0`–`v4.1`)**: Executes `Qwen4-35B-A3B` (`40L×256E` + `20.5B PLE` + `1L MTP` + `27L ViT`) at **`51.97 tok/s`** (`IQ4_XS` 8-workload mean, **`majflt 0`**, **`PPL 11.07`**) alongside zero-conversion `GGUF`/`safetensors` `NeuralGraphSpec` loading, a unified `Dense = 0-Routed MoE` Hot Spine, lossless Virtual-MoE (`DHSLAB02`) partitioning, `32K` Planar `RHT_INT8` KV (`-74.6%`), `0-Spill` (`<= 128`-reg) PTX kernels, and bit-exact `Q24.40` GPU/CPU parity.
- **3-Tier Causal Resource Arbiter & Live Coupled Reserve Dial (`v4.2`)**: Exports a `64 B` `DHARB001` shared-memory frame to `eBPF sched_ext` and pairs 4-factor causal separation (`ζ ≈ 1.0`, `GD-Size` reload-cost cache: **`-90.65%`** overhead, **`p = 0.000241`**, **`0`** oscillations) with a live **`12%–80%`** Coupled User Idle / Reserve Dial (`POST /v1/os/arbiter` / `POST /v1/os/settings`) coordinating `VRAM ↔ RAM ↔ NVMe SSD ↔ CPU/tok/s` with zero model unloads and zero self-eviction.
- **Open OS Core, MCP-Free Parallel OS Bus & Loopback Control Console (`v4.2`)**: Unifies taint/approval and hijack policies into a single detachable **`GuardHarness(Off | Audit | Enforce)`** while keeping **`seat0` `evdev` `< 10 ms` physical brake** (`0.190 ms` measured) and **`< 0.24 s` `TxJournal` WAL rollback** (`20.6–31.0 ms` measured) permanently active; exposes `/v1/os/{workspaces,input/parallel,ports,apps,guard,arbiter,settings,kv-hub,vision/fovea,tier3}` and the zero-crate loopback web console at **`http://127.0.0.1:8080/ui`**.
- **Zero-Copy Vision, Shared Radix KV Hub & Tier-3 Hippocampus (`v4.2`)**: Combines **`Fovea + Efference-Copy`** self-action subtraction (**`-94.94%`** ViT tokens, **`100.0%`** popup recall), `dup(fd)`-safe **`DMA-BUF -> CUDA`** dynamic FFI, **`SharedKvHub`** 64-bit hex zero-copy speculative branching (**`0 B`** copy), **`O(log N)`** 3-tier hippocampus indexing, and a strictly read-only **`l -> l+3`** raw NVMe Tier-3 prefetcher (`/dev/disk/by-partlabel/daehan-hippocampus`; default unattached on the current resident `Qwen4-35B-A3B` daemon).
- **L4 Domain Applications (`Solace` & `Saebyeok`)**: Hosts **L4 `Solace`** (`1-Token` subspace fast spine, `0-VRAM` resident CPU full-duplex voice + `PBFDAF` AEC, `DHSENS02` zero-copy screen prewarm + password ROI blackout, OS Control panel) and **L4 `Saebyeok`** (`--profile saebyeok` hardened robotics/edge profile + standalone **`Apache-2.0`** `adapters/saebyeok-*` with `0` imports from `PolyForm` `crates/`).

---

## System Architecture

```mermaid
flowchart TB
    subgraph CTRL["Plane 1 · Control, OS Bus & L4 Apps (daehanctl · forbid unsafe)"]
        UI["Loopback OS Console (127.0.0.1:8080/ui) · Solace HUD & 0-VRAM Voice · 5-Agent Fleet"]
        GW["Unified 3-Route GW (/v1/chat|messages|responses) + MCP-Free /v1/os/* Bus + Saebyeok ACP v1"]
    end

    subgraph COMP["Plane 2 · Air-Gapped Compute Engine (daehand · 0 std::net · forbid unsafe)"]
        IPC["/run/user/UID/daehan/ipc.ring (MAP_SHARED <=4 MiB DHFR/DHST CRC32C)"]
        SENS["/run/user/UID/daehan/sensory.ring (tmpfs DHSENS02 16-Slot + Fovea/Efference-Copy)"]
        ENGINE["NeuralGraphSpec UnifiedComposableEngine (RHT_INT8 · 0-Spill PTX · Causal Arbiter · SharedKvHub · DHSLEEP1)"]
    end

    subgraph GATE["Plane 3 · Open Spinal Gate (daehan-gated · forbid unsafe)"]
        SPINE["Detachable GuardHarness(Off|Audit|Enforce) · WS1..WS8 Parallel + /proc/net Ports · Permanent seat0 evdev & TxJournal WAL"]
    end

    subgraph KERN["Ring 0 · Ubuntu 24.04.5+ Linux Kernel"]
        HW["libcuda.so.1 PTX & DMA-BUF FFI · 64 B DHARB001 eBPF sched_ext · ReadOnlyFileMmap DHSLAB02 · Raw NVMe partlabel · Landlock"]
    end

    UI --> GW
    GW -->|"AF_UNIX / DHFR SSE"| IPC
    SENS -->|"0 Disk Writes"| ENGINE
    IPC --> ENGINE
    ENGINE --> HW
    ENGINE -->|"agent.sock (0 Shell)"| SPINE
    GW -->|"approve.sock + /v1/os/*"| SPINE
    SPINE --> HW
```

### Execution Planes

| Plane | Binary / Service | Privilege & Network Boundary | Core Responsibilities |
|---|---|---|---|
| **Control & OS Bus** | `daehanctl` (`daehan-openai.service`) | Loopback HTTP/SSE (`127.0.0.1:8080`) · `#![forbid(unsafe_code)]` | 3-route LLM gateway, `/v1/os/*` bus, `/ui` OS Control Console, `apps/{solace,vlm,saebyeok}`, 5-agent fleet `connect` |
| **Air-Gapped Compute** | `daehand` (`daehand.service`) | **Zero `std::net`** (`RestrictAddressFamilies=AF_UNIX`) · `#![forbid(unsafe_code)]` | `NeuralGraphSpec`, `Dense = 0-Routed MoE`, `32K RHT_INT8`, `0-Spill` PTX, 3-Tier Arbiter (`DHARB001`), `SharedKvHub`, `DHSLEEP1` |
| **Open Spinal Gate** | `daehan-gated` (`daehan-gated.service`) | Split `agent.sock` / `approve.sock` · `#![forbid(unsafe_code)]` | Detachable `GuardHarness(Off\|Audit\|Enforce)`, `WS1..WS8` parallel workspaces, `/proc/net` port control, permanent `seat0` `evdev` & `< 0.24 s` WAL |

### `7-Crate` `4-Layer` Unidirectional Workspace DAG (`0` External Dependencies)

```text
Layer 4 · Control, OS Bus & L4 Domain Applications
  └── daehanctl           (3-Route GW, /v1/os/* Bus, /ui Console, os_settings_http, 5-Agent Fleet, apps/{solace,vlm,saebyeok})
        │
Layer 3 · Air-Gapped Resident Runtime
  └── daehand             (0 std::net AF_UNIX Daemon, NeuralGraphSpec Engine, Causal Arbiter Tick, DHSENS02, Coupled Reclaim)
        │
Layer 2 · Hardware & Kernel Boundary Adapters (Dual Unsafe Quarantine)
  ├── daehan-cortex-gpu   (libcuda.so.1 + dup(fd) DMA-BUF FFI [1 unsafe file], 0-Spill PTX, Dense=0-Routed MoE, 27L ViT)
  ├── daehan-slab         (ReadOnlyFileMmap DHSLAB02, Virtual-MoE, AVX-512/AVX2 Q24.40, DHPLE001, DHSLEEP1, nvme_tier3_prefetch)
  └── daehan-gate         (forbid(unsafe): GuardHarness, parallel_workspace WS1..WS8, port_ctl, Landlock, seat0 evdev, TxJournal WAL)
        │
Layer 1 · Pure Deterministic Core & Wire Contracts (0 OS I/O, forbid(unsafe))
  ├── daehan-core         (arbiter, idle_budget, fovea_tiles, shared_kv_hub, RHT_INT8, PNG/BMP, tool_call_codec, PromptLookup, Q24.40)
  └── daehan-contract     (NeuralGraphSpec, arbiter_shm DHARB001, guard_harness, os_bus, os_settings, DHHOT002/DHSLAB02/DHSENS02/DHSLEEP1)
```

---

## Verified `E3` Performance, Causal Arbitration & Coexistence

All bare-metal measurements below are captured on equal consumer hardware (`daehan-4070s`: `RTX 4070 SUPER 12,282 MiB` + `i7-11700K` + `31 GiB DDR4`, `Ubuntu 24.04.5 LTS`, `0 B` swap) with **no** hidden cloud offload. Full falsification evidence is archived in [`docs/research/v42_theory_forge_findings.md`](docs/research/v42_theory_forge_findings.md) and [`docs/QWEN4-MODEL-PROFILES.md`](docs/QWEN4-MODEL-PROFILES.md).

### 1. Live Coupled User Idle / Reserve Dial (`daehan-4070s` `E3`, Resident `Qwen4-35B-A3B`)

Adjusting `POST /v1/os/arbiter` or `POST /v1/os/settings` live across `12% -> 45% -> 60% -> 12%` rebalances GPU VQ chunks, host RAM/PLE budget, and CPU core share **with `0` model unloads and `0` self-evictions**:

| Dial Step (`POST /v1/os/arbiter` / `settings`) | `nvidia-smi` Free VRAM | GPU VQ Chunks | RAM Slab Reclaim / PLE Cap | `cpu_ai_core_pct` | Live Chat Completion (`HTTP 200`, `max_tokens=64`) |
|---|---:|---:|---|---:|---|
| `A_12pct` (`12.0%` Max Speed) | `1,451 MiB` | `110 / 256` | `false` / `2,048 MiB` | `60%` | `64 tok / 2.557 s` (`25.03 wall tok/s`) |
| `B_45pct` (`45.0%` Balanced Coexistence) | **`5,355 MiB`** (`+3,904 MiB`) | `49 / 256` | `false` / `2,048 MiB` | `59%` | `64 tok / 2.073 s` (`30.88 wall tok/s`) |
| `C_60pct` (`60.0%` Low-Memory Coexistence) | **`7,147 MiB`** (`+5,696 MiB`) | `21 / 256` | `true` / **`1,536 MiB`** (`-512 MiB`) | `45%` | `64 tok / 6.705 s` (`9.54 wall tok/s`) |
| `D_12pct_recovery` (`12.0%`, `+2.5 s`) | **`1,451 MiB`** | **`110 / 256`** | `false` / **`2,048 MiB`** | `60%` | `38 tok / 2.069 s` (`18.37 wall tok/s`) · `0` unload · `0` self-eviction |

### 2. Native `Qwen4-35B-A3B` & Equal-Hardware Coexistence

| Runtime / Model Profile | Decode Throughput | Quality / Faults | Idle / Min Free VRAM | Peak Host RSS | Key Advantage |
|---|---|---|---|---|---|
| **DAEHAN v4.2 (`Qwen4-35B-A3B` `IQ4_XS`)** | **`51.97 tok/s`** (8-workload mean) | **`PPL 11.07`** (`-1.57%`) · **`majflt 0`** | `1,451–7,147 MiB` (live `12%–60%` dial) | **`17.7 GiB`** | `31.7 GB` footprint · `0` page faults · live elastic dial |
| `DAEHAN v4.2` (`Qwen4-35B-A3B` `VQFF k=2`) | `47.55 tok/s` (`50.9` warm) | `PPL 11.25` (baseline) · `2,322` `majflt` | `>= 12%` floor enforced | `23.5 GiB` | Preserved original `6.032b` profile (`< 0.1 s` symlink switch) |
| `DAEHAN v3.6` (`Qwen3.6-35B-A3B` `32K RHT_INT8`) | `44.50` (`M=1`) · `106.61–124.86 tok/s` (`SPEC`) | `0-ULP` `Q24.40` · `TTFT 682.4 ms` warm | `3,718 MiB` (`66.4%` free · `12.16%` min) | `15,667.4 MiB` | `-27.0%` to `-38.6%` lower RSS vs `llama.cpp` |
| `llama.cpp b13356` (`-ot Fit` / `-ot Max`, `4K`) | `48.57` / `50.52 tok/s` (`M=1`) | `4K` context | `10,298` / `11,432 MiB` (`3.35%` min free) | `21.5–25.5 GiB` | Static 24/7 allocation; starvation risk at `-ot Max` |

### 3. Verified `v4.2` Subsystem & Spinal Safety Envelope

| Subsystem / Invariant | Verified Measurement | Contract / Notes |
|---|---|---|
| **3-Tier Causal Resource Arbiter (`DHARB001` + `eBPF sched_ext`)** | **`-90.65%`** overhead (`3,825.7 -> 357.7 ms`) · **`p = 0.000241`** · **`0`** oscillations | `N = 16` paired seeds vs equal-budget baseline; `6/6` invariants PASS |
| **`Fovea + Efference-Copy` Vision Tile Selector** | **`-94.94%`** ViT tokens vs full-frame (`-59.69%` vs diff) · **`100.0%`** popup recall | `834/834` popups recalled (`0` missed), `p = 0.000241`, `dup(fd)` `DMA-BUF -> CUDA` |
| **`SharedKvHub` & `O(log N)` 3-Tier Hippocampus** | 64-bit hex `attach -> fork -> append -> commit` · **`0 B`** copy | `l -> l+3` raw NVMe Tier-3 prefetcher read-only; **default unattached (`attached: false`) on resident `Qwen4` daemon** |
| **PTX JIT & Cross-Tier Determinism** | `LOCAL_SIZE_BYTES == 0` · `<= 128` regs · `Q24.40` `0`-ULP | Zero-conversion `GGUF`/`safetensors` + `Dense = 0-Routed MoE` |
| **Permanent `seat0` Brake & `TxJournal` WAL Rollback** | **`0.190 ms`** physical `evdev` preemption · **`20.6–31.0 ms`** WAL rollback | `< 10.0 ms` / `< 240.0 ms` SLAs remain active even under `GuardMode::Off` |
| **Orthogonal Sleep (`DHSLEEP1`) & Provenance Integrity** | **`0.0`** KV/`DeltaNet` drift · **`393/393 = 100.0%`** Merkle-verified | `PROVENANCE.json` (`merkle_root_sha256: 2860e669...`); `0` `std::net` in `daehand` |

---

## Quick Start: OS Control Console, Fleet, `Solace` & `Saebyeok`

### 1. Deploy Services, Open Loopback OS Control Console & Tune the Live Reserve Dial

```bash
# Build & deploy resident systemd user services (daehan-gated + daehand + daehan-openai)
bash scripts/deploy_ubuntu.sh
systemctl --user is-active daehan-gated.service daehand.service daehan-openai.service

# Open the zero-crate Loopback OS Control Console in any local browser
xdg-open http://127.0.0.1:8080/ui

# Adjust the coupled VRAM <-> RAM <-> NVMe <-> CPU reserve dial live (12%..80%, 0 model unload)
curl -s http://127.0.0.1:8080/v1/os/arbiter -H 'Content-Type: application/json' \
  -d '{"reserve_pct":45.0,"idle_timeout_secs":180}'
curl -s http://127.0.0.1:8080/v1/os/settings

# Inspect MCP-Free Parallel OS Bus endpoints (loopback-only)
# /v1/os/{workspaces,input/parallel,ports,apps,guard,arbiter,settings,kv-hub,vision/fovea,tier3}
curl -s http://127.0.0.1:8080/v1/os/guard
```

### 2. Connect the 5-Agent Fleet, Launch L4 `Solace`, or Run L4 `Saebyeok` Robotics Profile

```bash
# Connect all 5 coding agent harnesses (antigravity | opencode | codex | herdr | orca)
./target/release/daehanctl connect all --apply --workspace /path/to/repo --endpoint http://127.0.0.1:8080

# Launch L4 DAEHAN Solace (1-Token fast spine, 0-VRAM full-duplex CPU voice, OS Control drawer)
python -m desktop.daehan_solace.main --self-check --sim
python -m desktop.daehan_solace.main --overlay-demo --duration 2.0 --sim

# Run L4 Saebyeok hardened robotics/edge profile (CascadeRouter hard-off, GuardMode::Off forbidden)
./target/release/daehanctl serve-openai --profile saebyeok --bind 127.0.0.1:8080
# Standalone Apache-2.0 ROS 2 / Edge / AI-Gate adapters: adapters/saebyeok-{ai-gate,ros2-reader,edge}/
```

### 3. `DAEHAN-Najeon` Ubuntu Theme & Local Verification Suite

```bash
# Install DAEHAN-Najeon user-space theme (16:9 landscape + 9:16 portrait; zero sudo)
bash theme/install.sh --user-only
bash theme/install.sh --user-only --portrait

# Run release architecture/drift gate, theme check, Python & Rust test suites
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

## Architecture Docs, Roadmap & Provenance

- **Roadmap (`v4.2 -> v5.0`)**: [`docs/ROADMAP-v4-v5.md`](docs/ROADMAP-v4-v5.md)
- **Architectural Ethos**: [`docs/ETHOS-v5.md`](docs/ETHOS-v5.md) (`v5.0` OS Sovereignty Contract) · [`docs/ETHOS.md`](docs/ETHOS.md) (`v4.2` Core Ethos)
- **Falsification & Live `E3` Findings**: [`docs/research/v42_theory_forge_findings.md`](docs/research/v42_theory_forge_findings.md) · [`docs/QWEN4-MODEL-PROFILES.md`](docs/QWEN4-MODEL-PROFILES.md)
- **System Navigation & Invariants**: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`docs/INVARIANTS.md`](docs/INVARIANTS.md) · [`DESIGN.md`](DESIGN.md)
- **Verified Code Provenance**: [`PROVENANCE.json`](PROVENANCE.json) (`393/393 = 100.0%` source files Merkle-verified, structural shingles & format watermarks)

---

## Repository Layout

```text
DAEHAN/
├── crates/                      # 7-crate 4-layer pure-Rust workspace (0 external crates)
│   ├── daehan-contract/         # L1 NeuralGraphSpec, arbiter_shm (DHARB001), guard_harness, os_bus, os_settings
│   ├── daehan-core/             # L1 arbiter, idle_budget, fovea_tiles, shared_kv_hub, RHT_INT8, PNG/BMP, Q24.40
│   ├── daehan-slab/             # L2 DHSLAB02, virtual_moe, nvme_tier3_prefetch, AVX-512/AVX2, DHPLE001, DHSLEEP1
│   ├── daehan-cortex-gpu/       # L2 libcuda.so.1 + dup(fd) dmabuf_import, 0-Spill PTX, Dense=0-Routed MoE, 27L ViT
│   ├── daehan-gate/             # L2 GuardHarness, parallel_workspace (WS1..WS8), port_ctl, Landlock, seat0 evdev, WAL
│   ├── daehand/                 # L3 air-gapped AF_UNIX compute & coupled-reclaim daemon (0 std::net)
│   └── daehanctl/               # L4 3-route GW, /v1/os/* bus, /ui console (os_settings_http), apps/{solace,vlm,saebyeok}
├── ui/os-console/               # Zero-crate Loopback OS Control Console (http://127.0.0.1:8080/ui)
├── desktop/                     # L4 DAEHAN Solace GTK4 HUD (1-Token spine, 0-VRAM CPU voice, OS Control drawer)
├── adapters/                    # Standalone Apache-2.0 Saebyeok ROS 2 / Edge / AI-Gate adapters (0 crates/ imports)
├── theme/                       # DAEHAN-Najeon GTK4/GTK3/GNOME 46/GDM3/Plymouth + 16:9 & 9:16 wallpapers
├── branding/                    # Master sculptural emblem (PNG/SVG), symbolic mark & README banner
├── experiments/                 # /theory-forge falsification probes, paired-seed JSONs & decision cards
├── openspec/                    # OpenSpec change proposals, designs & task ledgers
├── paper/                       # Systems architecture paper (DAEHAN_Paper.pdf & DAEHAN_Paper.md)
├── docs/                        # ARCHITECTURE.md, INVARIANTS.md, ETHOS.md, ETHOS-v5.md, ROADMAP-v4-v5.md, research/
├── probes/                      # eBPF sched_ext loader, Landlock, sensory, motor & roofline probes
├── scripts/                     # Build, deployment, architecture/release-drift check & theme verification gates
├── tests/                       # Automated Python, OS Control & desktop companion test suites
├── PROVENANCE.json              # 393/393 (100.0%) Merkle-verified source & binary watermark provenance ledger
├── DESIGN.md                    # Couture Ottchil & celadon visual identity specification
└── LICENSE                      # PolyForm Noncommercial License 1.0.0 (adapters/ under Apache-2.0)
```

---

<div align="center">
  <sub>
    <strong>HPE-BrainOS · DAEHAN v4.2.0</strong> — Architecture Paper: <a href="paper/DAEHAN_Paper.pdf">PDF</a> · <a href="paper/DAEHAN_Paper.md">Markdown</a> · Roadmap: <a href="docs/ROADMAP-v4-v5.md">ROADMAP-v4-v5</a> · Ethos: <a href="docs/ETHOS-v5.md">ETHOS-v5</a> · Provenance: <a href="PROVENANCE.json">PROVENANCE.json</a> · License: <a href="LICENSE">PolyForm-Noncommercial-1.0.0</a><br/>
    Copyright &copy; 2026 BlackBuddle. Strictly non-commercial; commercial use and AI/ML model training ingestion are prohibited (<a href="NOTICE">NOTICE</a>).
  </sub>
</div>
