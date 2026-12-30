# HPE-BrainOS — DAEHAN (대한) v3.6.0

**`H`eterogeneous `P`rocessing `E`ngine BrainOS · `D`eterministic `A`gent `E`ngine on `H`ugePage-`A`ligned `N`ative-CPU & GPU**

> 단일 데스크톱(`RTX 4070 SUPER 12 GB` + `i7-11700K` + `31 GiB DDR4`, `0 B` swap)에서 VRAM 한계를 돌파해 `Qwen3.6-35B-A3B`와 `Qwen4-35B-A3B` (`40L×256E`, `20.5B PLE`, `3:1 Gated DeltaNet`, `HC4`/`QSA`/`1L MTP`, `27L ViT`)를 **`106–124+ tok/s` 무손실**로 구동하고, `v3.5` Planar `RHT_INT8` KV · `0-Spill` `<=128`-reg PTX · GPU `xorshift64*` 샘플러 · 온라인 비용비 투기 디코딩 · OpenAI 와이어/Drain과 `v3.6` **5종 에이전트 플릿 하네스(`OpenCode` / `Antigravity` / `Codex` / `Herdr` / `Orca`)**, **L4 `Solace`/`VLM` 앱 계층 분리**, 순수 Rust **`PNG`/`BMP`/`sensory://`**, **`F8_E4M3` 스트리밍**, **GPU 배치 `27L ViT`**를 단일 폐루프로 통합한 **순수 Rust(외부 크레이트 `0`개) AI-Native Ubuntu 24.04+ OS 런타임**입니다.  
> 수정 없는 기존 리눅스 앱(브라우저, IDE, Docker, 게임, CLI)과 **100% 공존**하며 상업적·기관 AI/ML 학습 투입을 전면 금지합니다.

---

## 1. 아키텍처 개요 (`7-Crate` 4계층 DAG · 에어갭 Dual-Daemon + Control/Harness 게이트웨이)

22개 불변 조항을 잠근 [`docs/INVARIANTS.md`](docs/INVARIANTS.md) 계약 아래, **네트워크 제어면(`daehanctl`) ↔ 에어갭 로컬 연산면(`daehand`, `0 std::net`) ↔ 척수 보안면(`daehan-gated`)** 3면 분리와 **단일 경로 불변 포맷(`DHHOT002` + `DHSLAB02` + `DHVIS001` + `DHPLE001` 읽기 전용 + 직교 `DHSLEEP1` 수면 뱅크)**을 강제합니다.

```mermaid
flowchart TB
    subgraph R3["Ring 3 User Space (Air-Gapped Compute, Spinal Gate & Control/Harness Plane)"]
        CLIENT["OpenCode / Antigravity / Codex / Herdr / Orca / Claude Code / daehanctl"]
        HTTP["daehan-openai.service (127.0.0.1:8080/v1, Unified 3-Route Gateway + Drain + L4 apps/{solace,vlm})"]
        IPC["/run/user/UID/daehan/ipc.ring (MAP_SHARED, <=4MiB DHFR / DHST / CRC32C)"]
        SENS["/run/user/UID/daehan/sensory.ring (tmpfs DHSENS02 16-Slot sensory://, 0 disk writes)"]
        DAEMON["daehand.service (Air-Gapped AF_UNIX: 32K UnifiedComposableEngine, RHT_INT8 KV, 0-Spill PTX, Batched 27L ViT, 10ms PSI, DHSLEEP1)"]
        GATE["daehan-gated.service (#![forbid(unsafe_code)]: CFG, TaintLattice, HMAC approve.sock, Landlock, VirtWayland/evdev, TxJournal WAL)"]
    end

    subgraph R0["Ring 0 Linux Kernel (Ubuntu 24.04.5+ / Linux 6.8+)"]
        CUDA["libcuda.so.1 PTX (W4/IQ4_XS/Q4_K, 64MiB Elastic Chunks, 0-Spill <=128-Reg, GPU Sampler, P8/DeepSleep FSM)"]
        MMAP["ReadOnlyFileMmap DHSLAB02 / GGUF (MAP_SHARED + MADV_HUGEPAGE + Page-Aligned Reclaim + F8_E4M3 Stream)"]
        NVME["io_uring O_DIRECT (DHPLE001 <=2GiB Cache + Raw NVMe Hippocampus Partition)"]
        SEC["Landlock ABI v4-v7 + openat2(RESOLVE_BENEATH) + Btrfs/AtomicCowDir"]
    end

    CLIENT --> HTTP
    CLIENT --> IPC
    HTTP -->|"DHFR / DHST SSE"| IPC
    SENS -->|"1.58b L3 Sentinel & sensory://"| DAEMON
    IPC --> DAEMON
    DAEMON --> CUDA
    DAEMON --> MMAP
    DAEMON --> NVME
    DAEMON -->|"agent.sock (CFG SafeExecSpec, No sh -c)"| GATE
    CLIENT -->|"approve.sock (HMAC-SHA256)"| GATE
    GATE --> SEC
```

### 4계층 단방향 `7-Crate` Cargo 워크스페이스 (외부 크레이트 의존성 `0`개)

1. **`crates/daehan-contract`**: 와이어 스키마, `v35_telemetry`, `HostProfile`, `ModelArchSpec`, `DHHOT002`/`DHSLAB02`/`DHVIS001`/`DHPLE001`/`DHSLEEP1`, `4 MiB` 프레임 IPC(`DHFR`/`DHST` + `sensory_slots`), `CRC32C`/`HMAC` (`0` OS I/O, `#![forbid(unsafe_code)]`)
2. **`crates/daehan-core`**: 순수 Rust `PNG`/`BMP`/Base64 코덱(`image_codec`), 멀티턴 JSON/Qwen-XML 도구 파서(`tool_call_codec`), `RHT_INT8` 수리(`rht_math`), `16K` `PromptLookup`, `<think>` 분할, 온라인 비용비 투기(`M in {1,2,4}` EMA + `SAM+MTP`), `W-TinyLFU` 감쇠, `Q24.40` 고정소수점 결합 축약, `10 ms` `PSI`/Lyapunov 제어, 중립 `OutboundLeakGuard`/`CascadeRouter` (`0` OS I/O, `#![forbid(unsafe_code)]`)
3. **`crates/daehan-slab`**: 파일 기반 `ReadOnlyFileMmap` `DHSLAB02`/`GGUF` (`MAP_SHARED` + `MADV_HUGEPAGE` + 페이지 정렬 회수), OCP `F8_E4M3` `2D`/`3D` 스트리밍(`fp8_stream`), 16슬롯 `DHSENS02` 다중 감각 링(`sensory_multi_ring`), `AVX-512 VBMI+VNNI`/`AVX2` 비트-정확 `Q24.40` 4비트 코어, `DHPLE001` `O_DIRECT` 바운드 캐시(`<= 2 GiB`), `DHSLEEP1` `Gen A/B` 수면 뱅크 (`unsafe` 화이트리스트 격리)
4. **`crates/daehan-cortex-gpu`**: 런타임 `libcuda.so.1` FFI, 모듈화 `hot_kernels::{rht_kv, fused_epilogue, gpu_sampler}` (`LOCAL_SIZE_BYTES == 0`, `NUM_REGS <= 128`, `SOL%` 게이트), `W4`/`IQ4_XS`/`Q4_K` PTX 7.0 `dp4a`, GPU 배치 `27L ViT`(`VisionGpuModelRuntime`), `64 MiB` 탄력 청크 아레나, `PrefixStateSnapshot` (`0.0`-drift KV/`DeltaNet`), GPU 융합 `HC4`/`lm_head` LoRA, `P8`/`DeepSleep` FSM (`unsafe`는 `cuda_driver_ffi.rs` 1파일 격리)
5. **`crates/daehan-gate`**: 물리 소켓 분리(`agent.sock`/`approve.sock`), `HMAC-SHA256` 승인, 로컬 도구·수동 `@cli` 커널 Landlock 격리, `VirtWayland`(`seat_daehan`)/`SharedPrimary` `< 10 ms` `evdev` 선점, `< 0.24 s` 가상 자식 프로세스 종료 + 2단계 `TxJournal` WAL 롤백 (`#![forbid(unsafe_code)]`)
6. **`crates/daehand`**: 에어갭 로컬 추론·지각·수면·회수 데몬 (`0 std::net`, `RestrictAddressFamilies=AF_UNIX`, `32K` 기본 컨텍스트 `UnifiedComposableEngine`, `DHSENS02` 다중 감각 `sensory://<slot>`, `500 ms` 백그라운드 자동 회수, 무재시작 라이브 핫스왑, `sd_notify`/`WatchdogSec=15s`) (`#![forbid(unsafe_code)]`)
7. **`crates/daehanctl`**: 제어·하네스·외부 라우팅 CLI 및 단일 큐/`Drain` 통합 3라우트 게이트웨이(`serve-openai`: `/v1/chat/completions`, `/v1/messages`, `/v1/responses`, `/v1/health`, `/v1/harness/*`, `/v1/solace/*`), L4 `apps/{solace,vlm}` 분리 앱 호스팅, 5종 에이전트 커넥터(`connect`: `OpenCode`, `Antigravity`, `Codex`, `Herdr`, `Orca` + 별도 `Claude Code`), 순수 Rust MCP stdio 서버(`mcp-serve`), `HostProfile` 자동 탐지(`init --auto`), 모델 레지스트리(`models`), 운영 진단(`status`, `doctor`, `eval-suite`, `self-verify`, `chat`) (`#![forbid(unsafe_code)]`)

---

## 2. `v3.5` / `v3.6` 핵심 기능 하이라이트

- **`v3.5` Lightning Assimilation**:
  - **Planar `RHT_INT8` KV 캐시**: 512비트 부호 Walsh-Hadamard 변환 기반 16B 정렬 `int8[Slots][D]` + `f32[Slots]` 스케일로 `F32` 대비 KV 메모리 **`-74.6%`** 절감 (`2^119` 안전 프리스케일 + 비유한/0 스케일 시 원자적 `F32` 폴백).
  - **융합 트렁크 에필로그 & `0-Spill` PTX 게이트**: `Residual+RMSNorm+Q8_1` 및 `SwiGLU+Q8_1` 융합, `cuFuncGetAttribute` 기반 `LOCAL_SIZE_BYTES == 0`·`NUM_REGS <= 128`·`SOL%` 검증(`daehanctl self-verify`).
  - **Zero-Alloc GPU 샘플러 & 온라인 투기 제어**: 사전 할당 GPU 병렬 `xorshift64*` 샘플러(`post_init_alloc_bytes == 0`), `M in {1,2,4}` 온라인 비용비(`accepted_tokens/round_ms`) EMA 게이트 + `16K` 링 `O(1)` `PromptLookup`(`n=2..6`).
  - **하드닝 OpenAI 와이어 & Graceful Drain**: `openai_wire.rs` 기반 `<think>` 추론 분할, `cached_tokens`/`reasoning_tokens` 4필드 `usage`, `timings`, 정준 `error.code`, `--queue-timeout` 및 우아한 `Drain`.
- **`v3.6` Agent Fleet Harness & Multimodal App Separation**:
  - **5종 에이전트 플릿 하네스**: `OpenCode`, `Antigravity`, `Codex`, `Herdr`, `Orca`를 `daehanctl connect all`로 일괄 구성(`Claude Code`는 개별 지정 지원)하고 `/v1/chat/completions`·`/v1/messages`·`/v1/responses` 3라우트를 단일 `GatewayAdmissionControl`/`Drain`/`CascadeRouter`로 통합.
  - **L4 `Solace`/`VLM` 앱 분리 & 코어 중립화**: `daehan-contract`/`daehan-core`에서 앱 종속 결합을 제거하고 `DAEHAN Solace` 데스크톱 동반자와 VLM 공간 접지(`smart_resize_grid`, `[0..1000]` 좌표)를 L4 `apps/{solace,vlm}`로 격리.
  - **멀티모달 네이티브 파이프라인**: `32K` 기본 컨텍스트, 순수 Rust `PNG`/`BMP`/Base64 코덱, `DHSENS02` 16슬롯 `sensory://<slot>` 다중 감각 링, OCP `F8_E4M3` `2D`/`3D` 블록 스케일 스트리밍, GPU 상주 배치 `27L ViT` 및 단항 GELU·2D Bias `0-Spill` PTX 커널.

---

## 3. 실기 검증 벤치마크 (레퍼런스 GPU 호스트)

측정 환경: **Ubuntu 24.04.5 LTS · NVIDIA RTX 4070 SUPER (`12 GiB` VRAM) · Intel Core i7-11700K (`8C/16T`, `AVX-512 VBMI+VNNI`) · `31 GiB` DDR4 (`0 B` swap) · 전용 원시 NVMe 파티션(`PARTLABEL=daehan-hippocampus`)**.

### 3.1 추론 처리량·메모리 공존·IPC/SSE

| 항목 | 레퍼런스 GPU 호스트 실측 지표 | 검증 불변성 |
|---|---|---|
| **통합 `4-Bit` (`I8`+`IQ4_XS` / `mixed_q4k`+`IQ4_XS`)** | **`106.61 tok/s`** (`I8`+`IQ4_XS` SPEC, `54–63 tok/s` M1) / **`88.99 tok/s`** (`mixed_q4k`+`IQ4_XS` SPEC) | `0`-ULP `Q24.40` GPU/CPU 동치 · `PPL -0.74%` / `+0.01%` · `>= 12%` VRAM 여유 |
| **`Qwen3.6-35B-A3B` / `Qwen4-35B-A3B` (`DHHOT002` v2)** | **`124.86 tok/s`** (`Qwen3.6`) / **`124.60 tok/s`** (`Qwen4`, `20.5B PLE` `O_DIRECT <= 2 GiB`) | `100%` 무손실 greedy 동치 (`M=1..4` 온라인 게이트) |
| **커널 회수 가능 `DHSLAB02` & 백그라운드 자동 회수** | **`MemAvailable 27.65 GiB`** · 가용 VRAM **`8.98 GiB`** | `ReadOnlyFileMmap` + `500 ms` `PSI`/VRAM/유휴 회수 · `0` OOM 기상 복귀 |
| **멀티턴 Prefix KV / `DeltaNet` 상태 재사용** | 프리필 **`4.13x`** (`Qwen3.6`) / **`3.65x`** (`Qwen4`) 가속 | `PrefixStateSnapshot` 비트-정확 동치 (`0.0` 드리프트) |
| **`4 MiB` 프레임 IPC & 상주 OpenAI SSE 게이트웨이** | `GET /v1/health` `1.68 ms` · `TTFT 776.98 ms < total 1553.94 ms` (`32` SSE 청크) | 활성 디코드 중 동시 `GET /v1/models` **`200 OK` (`3.04 ms`)** · 클라이언트 단선 즉시 취소 |
| **무재시작 라이브 핫스왑 & 범용 백엔드** | `Qwen3.6 <-> Qwen4` 라이브 스왑 (`WatchdogSec=15s` 유지) | 단일 `InferenceBackendPort` (`Native` + `Ollama`/`llama-server`/OpenAI) |

### 3.2 종단 OS 폐루프 실증 (라이브 `Qwen4-35B-A3B` + `daehan-gated` + `DHSLEEP1`)

| 폐루프 단계 | 실측 결과 (레퍼런스 GPU 호스트) | SLA / 계약 |
|---|---|---|
| **1. 지각 (`SensoryRing` `DHSENS02` / `DHVIS001`)** | 정적 프레임 `10/10` 억제 (`0` LLM 토큰, `P8LightSleep` 유지, `0` 디스크 쓰기) · 유의 변화 `1`프레임 즉시 기상(`P0Active`, `435.7 MiB` ViT 지연 적재) | `0` 정적 토큰 · `0` 원시 감각 디스크 쓰기 |
| **2. 인지 + 척수 (`Qwen4` ↔ `daehan-gated`)** | 라이브 `<tool_call>` 디스패치 · `Tainted` 쓰기 Fail-Closed 차단(`APPROVAL_REQUIRED` `HMAC-SHA256`, 파일 생성 `0`건) · `VirtWayland`(`seat_daehan`, `0.200 ms`) · 물리 `evdev` 선점 **`0.190 ms`** (`0` stuck keys) | `< 10.0 ms` 선점 · `100/100` 레드팀 차단 · `0` 자유 셸 |
| **3. 사후 오류 & `< 0.24 s` 원자 롤백** | 명령 오류 롤백 **`20.600 ms`** · 파일 변이 오류 롤백 **`25.908 ms`** (사전 이미지 SHA-256 `100%` 복원) · `TxJournal` WAL + 가상 자식 프로세스 종료 **`31.046 ms`** (`terminated_children=1`, `orphan_tombstones=0`) | `< 240.0 ms` SLA · `100%` 파일+프로세스 복구 |
| **4. 수면 증류 (`DHSLEEP1`, `Post-Attn(40) MoE(40)`)** | 라이브 에피소드 자동·명시 통합(`generation_epoch 0 -> 4`, `GenB`, `3` 활성 슬롯, `104.69–167.96 ms`) · **`kv_drift = 0.0`**, **`anchor_interference = 0.000000`** | `L1..L40` KV/`DeltaNet` 드리프트 `0.0` · 베이스 체크포인트 불변 |

---

## 4. 빠른 시작 (Quickstart & Systemd 서비스)

### 4.1 상주 사용자 서비스 (`systemd --user`)

```bash
# 1. 듀얼 데몬 빌드 및 배포 (daehan-gated.service + daehand.service)
bash scripts/deploy_ubuntu.sh

# 2. 상주 서비스 3종 상태 확인 (daehan-gated + daehand + daehan-openai)
systemctl --user is-active daehan-gated.service daehand.service daehan-openai.service

# 3. OpenAI/Anthropic/Responses 통합 HTTP·SSE 게이트웨이 실행 및 헬스 확인 (http://127.0.0.1:8080/v1)
./target/release/daehanctl serve-openai --ipc-ring "$XDG_RUNTIME_DIR/daehan/ipc.ring" --gate-sock "$XDG_RUNTIME_DIR/daehan-gate/agent.sock" --hmac-key-file "$HOME/.config/daehan/gate_hmac.key" --bind 127.0.0.1:8080
curl -s http://127.0.0.1:8080/v1/health
curl -s http://127.0.0.1:8080/v1/models
curl -s http://127.0.0.1:8080/v1/solace/status

# 4. DAEHAN-Najeon 사용자 테마 및 DAEHAN Solace 데스크톱 동반자 설치 (무권한 user-only)
bash theme/install.sh --user-only
bash scripts/install_daehan_solace.sh
daehan-solace --self-check
daehan-solace --overlay-demo --duration 2.0
```

### 4.2 주요 `daehanctl` 운영 및 5종 에이전트 연동 명령

```bash
RING="$XDG_RUNTIME_DIR/daehan/ipc.ring"

# 호스트 자동 탐지(OOBE) 및 데몬 텔레메트리 확인
./target/release/daehanctl init --auto --dry-run
./target/release/daehanctl daemon-ping --ipc-ring "$RING"

# 상주 모델 추론·대화 (텍스트 / PNG·BMP·sensory:// 멀티모달 / 멀티턴 도구 호출)
./target/release/daehanctl infer --ipc-ring "$RING" --prompt "Summarize Linux hugepages." --max-tokens 64
./target/release/daehanctl chat  --ipc-ring "$RING" --prompt "Explain Gated DeltaNet briefly." --max-tokens 64

# 무재시작 라이브 모델 핫스왑·즉시 회수 및 범용 체크포인트 임포트
./target/release/daehanctl model-swap --ipc-ring "$RING" --model-dir ~/models/daehan-runtime-qwen4
./target/release/daehanctl reclaim-memory --ipc-ring "$RING"
./target/release/daehanctl import --input /path/to/hf_model --output /path/to/daehan_model --ple-quant nf4

# 직교 PEFT lm_head LoRA 활성화 (베이스 체크포인트 0 B 수정, KV 드리프트 0.0)
./target/release/daehand --model-dir ~/models/daehan-runtime \
  --lm-head-lora ~/models/adapters/qwen4-multilingual-fix-lora \
  --ipc-ring "$RING"

# 척수 게이트 상태 확인 및 DHSLEEP1 수면 증류 실행
./target/release/daehanctl gate-status --ipc-ring "$RING"
./target/release/daehanctl sleep-distill --ipc-ring "$RING"

# 5종 에이전트 플릿 연동 (OpenCode / Antigravity / Codex / Herdr / Orca; 개별 Claude Code 지원; 기본 --dry-run)
./target/release/daehanctl mcp-serve --bridge-url http://127.0.0.1:8080
./target/release/daehanctl connect all --dry-run --endpoint http://127.0.0.1:8080 --model qwen4-35b-a3b
./target/release/daehanctl connect all --apply --workspace /path/to/repo --endpoint http://127.0.0.1:8080 --model qwen4-35b-a3b
./target/release/daehanctl connect opencode --apply --workspace /path/to/repo --endpoint http://127.0.0.1:8080
./target/release/daehanctl connect antigravity --apply --workspace /path/to/repo --endpoint http://127.0.0.1:8080
./target/release/daehanctl connect codex --apply --workspace /path/to/repo --endpoint http://127.0.0.1:8080
./target/release/daehanctl connect herdr --apply --endpoint http://127.0.0.1:8080
./target/release/daehanctl connect orca --apply --workspace /path/to/repo --endpoint http://127.0.0.1:8080
./target/release/daehanctl connect claude-code --apply --workspace /path/to/repo --endpoint http://127.0.0.1:8080
```

---

## 5. 빌드 및 검증 재현

```bash
# 1. 아키텍처 경계·7-Crate DAG·unsafe 격리·무셸·기밀 누출 정적 검사
python scripts/check_architecture.py

# 2. 순수 Rust 7-Crate 전체 단위·통합·Zero-Alloc·하드닝 테스트
cargo test --workspace --release

# 3. 제1원리 Roofline 16-시드 수학 모델 및 테마 자산 검증
python probes/probe_ram_cpu_roofline.py
python scripts/verify_theme.py

# 4. 베어메탈 GPU/AVX-512/THP/io_uring 및 0-Spill PTX 자가 검증
./target/release/daehanctl self-verify

# 5. WSL2 / 베어메탈 커널 Landlock + openat2 + WAL 실증
bash scripts/run_wsl2_tests.sh
bash scripts/run_baremetal_bench.sh
```

---

## 6. 논문, 설계 문서 및 주요 산출물

- **아키텍처 불변 계약 및 설계 문서**: [`docs/INVARIANTS.md`](docs/INVARIANTS.md) · [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`docs/DAEHAN-Architecture-Brief.md`](docs/DAEHAN-Architecture-Brief.md) · [`docs/BRAIN-OS-Deep-Design.md`](docs/BRAIN-OS-Deep-Design.md) · [`docs/BRAIN-OS-Design-Summary.md`](docs/BRAIN-OS-Design-Summary.md) · [`docs/BRAIN-OS-Literature-Review.md`](docs/BRAIN-OS-Literature-Review.md) · [`DESIGN.md`](DESIGN.md) · [`CHANGELOG.md`](CHANGELOG.md)
- **한국어 IEEE 2단 시스템 논문 원고**: [`paper/DAEHAN_Paper.md`](paper/DAEHAN_Paper.md)
- **커널 격리·감각·운동·루프라인 프로브**: [`probes/linux_kernel_gate_probe.c`](probes/linux_kernel_gate_probe.c) · [`probes/linux_sensory_stem_probe.c`](probes/linux_sensory_stem_probe.c) · [`probes/linux_motor_wayland_probe.c`](probes/linux_motor_wayland_probe.c) · [`probes/probe_ram_cpu_roofline.py`](probes/probe_ram_cpu_roofline.py)

---

## 7. 라이선스 및 AI 학습 금지 고지 (License & Notices)

본 저장소는 **`PolyForm Noncommercial License 1.0.0`**을 따릅니다([LICENSE](LICENSE) 전문 참조).

- **허용 범위**: 순수 개인 학습, 취미·실험, 비영리 연구·교육 목적의 열람과 검증은 라이선스 조항 범위 내에서 허용됩니다.
- **상업적 사용 전면 금지**: 영리 기업(또는 그 계열·지배 관계 조직)의 사내 업무·상용 R&D·기술 평가·제품 탑재·유상 서비스 제공 등 모든 상업적 이용은 저작권자의 별도 서면 계약 없이는 엄격히 금지됩니다.
- **AI/ML 모델 학습 금지**: 본 저장소의 설계 문서, 수식, 벤치마크, 소스코드 일체를 상업용 또는 기관용 AI/ML 모델의 사전학습·파인튜닝·증류·데이터셋 구축에 사용하는 행위를 금지합니다([NOTICE](NOTICE) 참조).

```text
Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
```
