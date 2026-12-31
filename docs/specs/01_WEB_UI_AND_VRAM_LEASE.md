# 01. 내장 경량 웹 대시보드 (`/ui`) & GPU VRAM Lease/Evict · Token Pulse 호환 스펙

- **문서 ID**: `SAEBYEOK-SPEC-01`
- **상태**: 확정 초안 (M0 설계 기준선 → M2 구현 계약)
- **대상 크레이트**: `saebyeok-gateway` (HTTP/SSE/UI), `daehan-cortex-gpu` (`64 MiB` 탄력 청크 아레나), `daehan-core` (`VramLeasePolicy` · `InferenceBackendPort`), `daehan-slab` (`DHSLAB02` 웜 오프로드), `daehan-contract` (와이어/IPC 스키마)
- **기준 하드웨어**: Ubuntu 24.04+ · `NVIDIA RTX 4070 SUPER` (`12,288 MiB` 물리 VRAM = `192 × 64 MiB` 청크) · `Intel Core i7-13700K` (P코어 `0..15` / E코어 `16..23`, `AVX2`) · `31 GiB` DDR5 RAM · NVMe SSD

---

## 0. 결론 및 핵심 설계 결정 요약

1. **무번들러 단일 바이너리 내장 대시보드 (`http://127.0.0.1:8081/ui`)**:
   - 기존 `omx-digital-twin.service`(`127.0.0.1:8080`)와의 포트 충돌을 원천 차단하기 위해 `saebyeok-gateway` 기본 바인딩을 **`127.0.0.1:8081`**로 고정한다.
   - Node.js, npm, Vite, Webpack, 외부 폰트/스크립트 CDN을 일절 쓰지 않고 순수 HTML5 + CSS3 + Vanilla ES2022 모듈 3개 파일(`index.html`, `ui.css`, `ui.js`, 비압축 합계 `<= 64 KiB`)을 컴파일 타임 `include_bytes!`로 `saebyeok-gateway` 바이너리에 정적 내장한다.
   - 대시보드 서빙 및 SSE 브로드캐스터 워커는 **E코어(`16..23`)**에 `sched_setaffinity`로 격리하여 P코어(`0,2,4,6,8,10,12,14`) 추론 커널과 `10 Hz` 안전 하트비트에 지터를 유발하지 않는다.
2. **`64 MiB` 청크 단위 결정론적 VRAM Lease/Evict 및 비전 최우선 불변식 (`/v1/runtime/{status,lease,release,unload}`)**:
   - `RTX 4070 SUPER`의 `12,288 MiB`를 `192`개의 `64 MiB` 논리 청크로 관리하며, 우선순위를 **Tier 0 (OS/WebGL 안전 마진 `1,280 MiB`) > Tier 1 (`saebyeok-nova-vision` TensorRT FP16 상주 비전, Priority 100) > Tier 2 (`Auraji` RL 학습 · `Gazebo` 외부 Lease, Priority 80) > Tier 3 (LLM/VLM 가중치, Priority 40) > Tier 4 (LLM KV 캐시 · `PrefixStateSnapshot`, Priority 20)** 순으로 강제한다.
   - `Auraji` 강화학습(`tasks/*/train.py`) 또는 `Gazebo`가 `POST /v1/runtime/lease`를 호출하면 필요한 청크 수(`ceil(need_mib / 64)`)만큼만 Tier 4 → Tier 3 순서로 `DHSLAB02`(2MB HugePage 시스템 RAM)에 즉시 양보하며, **CUDA 가상 메모리 언매핑(`cuMemUnmap` + `cuMemRelease`) 또는 폴백 자식 프로세스 회수 후 NVML 실측 여유 VRAM(`fb_free`) 증가를 확인한 뒤에만 `200 OK`를 반환**한다 (부분 축출 목표 `< 250 ms`, 전량 언로드 `< 1,000 ms`).
   - 로컬 임대 프로세스가 비정상 종료되어 `release`를 호출하지 못하는 경우를 방어하기 위해 `pid` + `/proc/<pid>/stat` `starttime` 바인딩 기반 **2초 주기 죽은 임대자 회수기(Dead-Holder Reaper)**와 하드 TTL을 이중 적용한다.
3. **`Token Pulse` · `clew` · `Auraji` 100% 무오차 `usage`/TPS 스키마**:
   - 실제 설치된 `local.my-token-pulse` 파서(`parsers.ts`)의 프로토콜별 차감 규칙에 맞춰 **OpenAI/Gemini 호환 응답에서는 `prompt_tokens`에 `cached_tokens`를 포함하고 `completion_tokens`에 `reasoning_tokens`를 포함**하는 반면, **Anthropic `/v1/messages` 응답에서는 `input_tokens`에서 `cache_read_input_tokens`를 분리**하여 이중 합산 및 과소 계상을 원천 방지한다.
   - `Token Pulse`의 초 단위 양자화 필터(`minDuration = 2.0s`)와 상한(`MAX_REALISTIC_TPS = 450`)에 의해 고속 로컬 추론 TPS가 `null`로 버려지지 않도록 모든 타임스탬프를 **밀리초 정밀도(`RFC 3339 .3fZ`)**로 기록한다.

---

## 1. 근거 · 가정 · 한계 및 범위 밖 발견 사항

### 1.1 설계 근거 (`E1` 직접 확인 문서 및 코드)
- **포트 및 코어 분리 근거**: `PLAN.md` §1~§2.2, `docs/함정_기록.md` (포트 `8080` `omx-digital-twin.service` 충돌 → `127.0.0.1:8081` 분리; `i7-13700K` P코어 `0,2,4,6,8,10,12,14` 추론 핀닝 및 E코어 `16..23` 웹/하트비트/ROS 격리).
- **12GB VRAM 경합 및 비전/하트비트 안전 제약 근거**:
  - `docs/design_input/reports/07_carbon_deep1_ai_code.md` §0.3, §3.2 (`Auraji` `tasks/*/train.py:100-103` 최대 GPU 자동 점유로 인한 단일 12GB 카드 OOM 위험; `Beot` Zero-DB-Query SSE 브로드캐스터 및 엄격한 CSP/Host/Origin 검증 패턴).
  - `docs/design_input/reports/08_carbon_deep2_robotics_code.md` (`gate_watchdog` 300ms 지연 시 `gate_lock`, 450ms 시 영구 ESTOP 래치; `POST /v1/infer` 왕복 `<= 80 ms`, 결과 수명 `300 ms`; `/cmd_vel*` 발행 영구 금지).
  - `docs/design_input/reports/04_opus2_arch.md` §2.3, §3.2, §4.2 (인증 전 바디 읽기 금지, 루프백 + `tailscale serve` 단일 원격 경로, 클라우드 자동 우회 폴백 금지).
- **`Token Pulse` 및 `Beacon` 실코드 호환 근거 (`E1`)**:
  - `/home/young/.config/orca/plugins/local.my-token-pulse/.../src/parsers.ts` (`271-291행` TPS 유효 범위 `0.2s..=600s` & `<= 450 tok/s`, `703-709행` Claude 토큰 합산식, `961-983행` Codex/OpenAI `rawInput - cacheRead` 및 `rawOutput - reasoning` 차감식, `1085-1090행` 초 단위 타임스탬프 2.0초 필터, `1508-1534행` Gemini `usageMetadata` 및 `durationMs` TPS 계산).
  - `/home/young/.config/orca/plugins/local.my-token-pulse/.../src/pricing.ts` (`413-478행` 미등록 모델명의 에이전트별 기본 클라우드 단가 폴백 동작 확인).
  - `/home/young/.config/orca/plugins/local.beacon/.../src/linux.ts` (`18행` `nvidia-smi` 폴링 주기 3초 및 GPU 슬립 감지 구조).

### 1.2 가정 (Assumptions)
1. **NVIDIA 드라이버 및 CUDA VMM 지원**: 대상 데스크톱의 드라이버(`595.112.07`, CUDA 12.x 호환 `libcuda.so.1` 및 `libnvidia-ml.so.1`)가 CUDA Virtual Memory Management API(`cuMemCreate`, `cuMemAddressReserve`, `cuMemMap`, `cuMemUnmap`, `cuMemRelease`)의 `2 MiB` 물리 그래뉼러리티 위에서 `64 MiB` 청크 매핑/언매핑을 정상 지원한다고 가정한다.
2. **HugePage / 시스템 RAM 가용량**: `31 GiB` 시스템 RAM 중 최소 `12 ~ 16 GiB`를 `DHSLAB02` 웜 모델 가중치 및 `PrefixStateSnapshot` 스필 버퍼로 사용할 수 있어, VRAM 축출 시 NVMe 재읽기 없이 RAM ↔ VRAM DMA 스왑이 가능하다고 가정한다 (`vm.nr_hugepages` 미설정 시 일반 `mmap` + `madvise(MADV_HUGEPAGE)`로 자동 폴백).
3. **단일 GPU 토폴로지**: 본 스펙은 단일 NVIDIA GPU(`gpu_index = 0`, `RTX 4070 SUPER 12GB`) 전용으로 설계하며 다중 GPU 샤딩은 비목표로 둔다.

### 1.3 한계 및 범위 밖 기술 부채 보고 (Limitations & Out-of-Scope Findings)
1. **실기 수치 검증 경계 (`E3` 미실행)**: 본 문서는 M0 아키텍처 스펙이므로 `64 MiB × N` 청크 `cuMemUnmap` 지연 목표(`< 250 ms`)와 PCIe Gen4 재적재 속도(`< 400 ms`)는 하드웨어 대역폭 기반 설계 목표치이며, M2 통합 시험에서 NVML 실측(`E3`)으로 확정해야 한다.
2. **외부 CUDA 컨텍스트 비가시성 한계**: Xorg/Wayland 컴포지터나 서드파티 앱이 Lease API를 거치지 않고 직접 할당한 VRAM은 `saebyeokd`가 강제 축출할 수 없다. 이를 보완하기 위해 `saebyeokd`는 매 1초(및 Lease/적재 직전) NVML `fb_used`에서 자체 할당량을 뺀 `external_unmanaged_mib`를 역산하여 가용 청크 상한을 동적으로 축소한다.
3. **[범위 밖 발견 — `Token Pulse` 로컬 모델 가상 비용 집계 주의]**:
   - `local.my-token-pulse/src/pricing.ts:444-459`는 `explicitCostUsd === 0`을 무시하고(`> 0`일 때만 반영), 내장 요율표에 없는 모델명이 들어오면 에이전트 기본 클라우드 모델(`codex` → `gpt-6.1-sol`, `claude` → `claude-sonnet-4-6`) 단가를 적용하거나 부분 문자열(`opus`, `sonnet`, `haiku`, `mini`, `nano`, `lite`, `flash`, `gemini`, `gpt-`, `codex`)로 클라우드 단가를 매칭한다.
   - **새벽 측 방어**: 모든 로컬 모델 ID는 위 클라우드 키워드를 포함하지 않는 `saebyeok/<family>-<size>-<quant>` 형식(예: `saebyeok/qwen4-35b-a3b-fp8`, `saebyeok/qwen2.5-vl-7b-q4km`)으로 정규화한다.
   - **향후 개선안(1줄 제안, 본 작업 범위 밖)**: `local.my-token-pulse`의 `resolveRateUncached()` 상단에 `if (norm.startsWith('saebyeok') || norm.startsWith('local')) return { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }` 1줄을 추가하면 로컬 추론 비용이 정확히 `$0.00`으로 표시된다.

---

## 2. 아키텍처 개요 및 크레이트 · 코어 배치 경계

```text
┌──────────────────────────────────────────────────────────────────────────────────────┐
│                         Ubuntu 24.04 Desktop (127.0.0.1:8081)                        │
│  [브라우저 /ui]  [tailscale serve HTTPS]  [Auraji train.py / Gazebo]  [Orca / Agent] │
└────────┬────────────────────┬─────────────────────────┬──────────────────────┬───────┘
         │ GET /ui, SSE       │ Bearer + Host/Origin    │ POST /v1/runtime/*   │ /v1/*
         ▼                    ▼                         ▼                      ▼
┌──────────────────────────────────────────────────────────────────────────────────────┐
│ saebyeok-gateway (E-Cores 16..23 핀닝, Rust 단일 바이너리, 외부 웹 번들러 0개)       │
│  ├─ Auth & Origin Gate (인증 전 바디 읽기 금지, SHA-256 해시 토큰, viewer/infer/admin)│
│  ├─ Static UI Assets (`include_bytes!`: index.html, ui.css, ui.js + SHA-256 ETag)   │
│  ├─ Runtime Control Router (`/v1/runtime/{status,lease,release,unload,swap,events}`) │
│  ├─ Token Pulse Usage Normalizer (OpenAI / Anthropic / Gemini / stream-json 정규화)  │
│  └─ Zero-Query Broadcast Ring (`512` events, `StreamScrubber` 256B 시크릿 마스킹)    │
└────────┬──────────────────────────────────────────────┬──────────────────────────────┘
         │ 4MiB MAP_SHARED IPC Ring / UDS Control       │ Read-Only Health Probes (UDS)
         ▼                                              ▼
┌─────────────────────────────────────────┐   ┌────────────────────────────────────────┐
│ saebyeokd (P-Cores 0,2,4,6,8,10,12,14)  │   │ 독립 어댑터 프로세스 (E-Cores 16..23)  │
│  ├─ daehan-core: VramCoordinator FSM    │   │  ├─ saebyeok-heartbeat (10Hz, <50ms)   │
│  ├─ daehan-cortex-gpu: 192×64MiB Arena  │   │  ├─ saebyeok-nova-vision (TRT <=80ms)  │
│  │   + NVML Verifier + Dead-PID Reaper  │   │  └─ saebyeok-ros-ro (DOMAIN_ID=96,     │
│  └─ daehan-slab: DHSLAB02 31GB RAM Warm │   │      /nova_real/* 구독, /cmd_vel 금지) │
└─────────────────────────────────────────┘   └────────────────────────────────────────┘
```

### 2.1 파일 및 모듈 배치 구조 (목표 소스 트리)

```text
crates/
├── daehan-contract/src/
│   └── runtime_lease.rs        # VramChunkState, LeasePriority, RuntimeStatusWire, UsageWire
├── daehan-core/src/
│   └── vram_policy.rs          # 5-Tier 우선순위 계산기, Pre-flight 메모리 오라클, Lease FSM
├── daehan-cortex-gpu/src/
│   ├── chunk_arena.rs          # 192 × 64MiB CUmemGenericAllocationHandle 매핑/언매핑
│   ├── nvml_probe.rs           # libnvidia-ml.so.1 동적 심볼 로딩 (fb_used/free, temp, power)
│   └── reaper.rs               # 2초 주기 /proc/<pid>/stat starttime 검증 및 고아 Lease 회수
└── saebyeok-gateway/
    ├── src/
    │   ├── main.rs             # E코어(16..23) 친화성 설정 및 127.0.0.1:8081 리스너
    │   ├── auth_gate.rs        # Host/Origin 검증, 인증 전 바디 차단, 스코프(view/infer/admin)
    │   ├── runtime_api.rs      # /v1/runtime/{status,lease,release,unload,swap,events}
    │   ├── usage_pulse.rs      # Token Pulse / clew / Auraji 호환 usage & TPS 직렬화기
    │   └── ui_assets.rs        # 컴파일 타임 정적 에셋 서빙 + CSP + ETag
    └── assets/ui/
        ├── index.html          # 시맨틱 대시보드 마크업 (<= 14 KiB)
        ├── ui.css              # 다크/고대비 반응형 그리드 스타일 (<= 14 KiB)
        └── ui.js               # 무의존성 Vanilla ES2022 상태 스토어 + SSE + Canvas (<= 36 KiB)
```

---

## 3. 내장 경량 웹 대시보드 (`http://127.0.0.1:8081/ui`) 상세 설계

### 3.1 정적 임베딩 · 바이트 예산 · 보안 헤더 규약

1. **외부 빌드 도구 제로(Zero-Bundler) 원칙**:
   - `cargo build --release` 단일 명령만으로 웹 UI가 바이너리 `.rodata` 섹션에 포함된다 (`npm`, `node_modules`, `tsc`, `vite` 의존성 0개).
   - 자산 무결성 및 브라우저 캐시 최적화를 위해 빌드 스크립트(`build.rs`) 또는 초기화 시점에 각 파일의 `SHA-256` 앞 16바이트 hex를 계산해 `ETag: "<16hex>"`로 서빙하고 `If-None-Match` 일치 시 `304 Not Modified`(본문 0바이트)를 반환한다.
2. **라우팅 테이블 및 크기 상한**:

| HTTP 메서드 & 경로 | Content-Type | 크기 상한 | 인증 / 스코프 | 역할 |
| :--- | :--- | :---: | :--- | :--- |
| `GET /` | — | `0 B` | 공개(리다이렉트) | `307 Temporary Redirect` → `/ui` |
| `GET /ui` | `text/html; charset=utf-8` | `<= 14 KiB` | 정적 셸 로드 허용* | 단일 페이지 관제 대시보드 HTML 셸 |
| `GET /ui/ui.css` | `text/css; charset=utf-8` | `<= 14 KiB` | 정적 에셋 허용 | 시스템 모노스페이스/산세리프 기반 다크 UI |
| `GET /ui/ui.js` | `text/javascript; charset=utf-8` | `<= 36 KiB` | 정적 에셋 허용 | SSE 연결, 60s 차트, 192-청크 맵, 제어 액션 |
| `GET /ui/favicon.svg` | `image/svg+xml` | `<= 2 KiB` | 정적 에셋 허용 | 상태 점등 아이콘 (정상/임대중/경고) |

> **\*인증 처리 방식**: 브라우저가 `/ui` HTML/CSS/JS 셸 자체를 열 때는 기본 정적 문서만 내려주며(민감 정보 0바이트 포함), `ui.js`가 부팅 직후 `/v1/runtime/status`를 호출한다.
> - **루프백 직접 접속(`127.0.0.1:8081`, `Tailscale-User-Login` 및 프록시 헤더 없음)**: 읽기 전용 조회(`view`)는 즉시 열리고, 상태 변경 버튼(`Model Swap`, `Lease Release`, `VRAM Unload`) 클릭 시 로컬 관리 자격증명 확인 또는 미리보기 확인 모달을 거친다 (`--require-local-auth` 플래그 활성화 시 루프백 조회도 Bearer 필수).
> - **원격 `tailscale serve` 경유 접속**: `ui.js` 상단 잠금 배너에서 기기별 Bearer 자격증명을 입력받아 브라우저 `sessionStorage`(탭 종료 시 즉시 소멸, `localStorage`/쿠키/URL 쿼리스트링 저장 금지)에만 보관하고 모든 `fetch`에 `Authorization: Bearer ...`로 전송한다. SSE(`EventSource`)는 커스텀 헤더를 지원하지 않으므로 `POST /v1/runtime/sse-ticket`(`Authorization: Bearer ...` 인증 필수)으로 **30초 수명·1회용 루프백/세션 바인딩 티켓(Opaque Random ID)**을 발급받아 `GET /v1/runtime/events?ticket=<one_time_id>`로 연결함으로써 URL에 영구 자격증명이 남는 것을 원천 차단한다.

3. **강제 HTTP 응답 보안 헤더 (`ui_assets.rs`)**:
   ```http
   Content-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'
   X-Content-Type-Options: nosniff
   X-Frame-Options: DENY
   Referrer-Policy: no-referrer
   Cache-Control: no-cache, must-revalidate
   Cross-Origin-Opener-Policy: same-origin
   Cross-Origin-Resource-Policy: same-origin
   ```

4. **Rust 정적 에셋 임베딩 시그니처 (`crates/saebyeok-gateway/src/ui_assets.rs`)**:
   ```rust
   pub struct EmbeddedAsset {
       pub path: &'static str,
       pub mime: &'static str,
       pub bytes: &'static [u8],
       pub etag: &'static str, // build.rs에서 생성한 "\"<sha256_prefix_16hex>\""
   }

   pub static UI_INDEX_HTML: &[u8] = include_bytes!("../assets/ui/index.html");
   pub static UI_STYLES_CSS: &[u8] = include_bytes!("../assets/ui/ui.css");
   pub static UI_APP_JS: &[u8] = include_bytes!("../assets/ui/ui.js");
   pub static UI_FAVICON_SVG: &[u8] = include_bytes!("../assets/ui/favicon.svg");

   // 컴파일 타임 크기 예산 검증 (총합 64 KiB 초과 시 빌드 실패)
   const _: () = assert!(
       UI_INDEX_HTML.len() + UI_STYLES_CSS.len() + UI_APP_JS.len() + UI_FAVICON_SVG.len() <= 65_536,
       "Embedded Web UI bundle exceeds 64 KiB budget"
   );
   ```

### 3.2 대시보드 화면 레이아웃 및 6대 관제 패널 명세

브라우저 자체의 GPU WebGL/합성 메모리 점유를 최소화하기 위해 **3D WebGL/Three.js 및 CSS `backdrop-filter: blur()`를 전면 금지**하고, 단일 2D `<canvas>` 1개(TPS 스파크라인용)와 플랫 CSS Grid만 사용한다.

```text
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│ [SAEBYEOK 0.1] Host: 127.0.0.1:8081 │ State: READY_SERVING │ GPU: 54°C 118W │ Auth: ADMIN │
├─────────────────────────────────────────────┬────────────────────────────────────────────┤
│ [패널 1] RTX 4070 SUPER 12GB (192×64MiB 맵) │ [패널 2] 실시간 추론 처리량 (tok/s & Queue) │
│  Used: 8,192 / 12,288 MiB (Free: 4,096 MiB) │  Decode: 78.4 tok/s │ Prefill: 1,420 tok/s │
│  [■■■■■■■■■■■■■■■■■■■■░░░░░░░░] 192 Chunks  │  TTFT: 42 ms │ Queue: 1 active / 0 waiting │
│  ■ Sys(20) ■ Vision(10) ■ LLM(86) ■ KV(12)  │  [ 60s 1-sec TPS Sparkline Canvas (out/in)]│
│  ■ Lease(0) □ Free(64) │ RAM Warm: 9.4 GiB  │  DHSLAB02 Hit: 98.2% │ NVMe O_DIRECT: 0MB/s│
├─────────────────────────────────────────────┼────────────────────────────────────────────┤
│ [패널 3] 적재 모델 슬롯 & 사전 예산 스왑     │ [패널 4] GPU VRAM Lease & 즉시 양보/Evict  │
│  현재 슬롯: saebyeok/qwen2.5-vl-7b-q4km     │  활성 Lease (0건)                          │
│  백엔드: daehan_native_avx2_ptx (P-Cores)   │  - 없음 (Auraji RL / Gazebo 대기 중)       │
│  교체 대상: [saebyeok/qwen4-35b-a3b-fp8 ▼]  │  수동 제어:                                │
│  사전 계산: 필요 9,472 MiB / 가용 10,368 MiB│  [KV 캐시만 비우기] [RAM으로 웜 언로드]    │
│  판정: 적재 가능 (여유 896 MiB) [모델 스왑] │  [전량 완전 해제 (0 MiB)]                  │
├─────────────────────────────────────────────┴────────────────────────────────────────────┤
│ [패널 5] Physical AI 안전 경계: 10 Hz 하트비트 · NOVA L3 비전 · ROS 2 읽기 전용 어댑터   │
│  ● Heartbeat (10Hz): OK (주기 100.1ms, 지터 1.8ms, 경과 42ms < 300ms) │ chrony: +1.4ms   │
│  ● NOVA L3 (/v1/infer): Pinned 640MiB │ 최근 RTT 14.2ms (<=80ms) │ SHA256 Pin: MATCH     │
│  ● ROS 2 RO (DOMAIN=96, CycloneDDS LOCALHOST): 구독 6 토픽 (19.8Hz) │ /cmd_vel 발행: 0건 │
├──────────────────────────────────────────────────────────────────────────────────────────┤
│ [패널 6] 실시간 감사 · 런타임 로그 (SSE Ring 500줄, Secret Scrubber ON) [필터: ALL ▼][⏸]│
│  12:34:01.104 [AUDIT][cortex-gpu] Lease granted holder=auraji-sac-train chunks=112 ...   │
│  12:34:01.318 [INFO ][slab      ] Offloaded 86 weight chunks (5,504 MiB) to DHSLAB02     │
└──────────────────────────────────────────────────────────────────────────────────────────┘
```

#### 패널별 데이터 바인딩 및 인터랙션 규칙
1. **패널 1 — `192 × 64 MiB` 청크 아레나 그리드**:
   - `status.vram.chunk_map` (`192`글자 ASCII 상태 문자열: `S`=System/Unmanaged, `V`=VisionPinned, `L`=ExternalLease, `W`=ModelWeights, `K`=KvCache, `.`=Free)을 받아 `16 × 12` 셀 그리드로 렌더링한다.
   - 셀 호버 시 청크 번호(`#0..#191`), 물리 오프셋(`MiB`), 소유 슬롯/임대자(`holder`), 우선순위(`Tier 0..4`)를 툴팁으로 표시한다.
2. **패널 2 — 실시간 `tok/s` 및 `Token Pulse` 정합 모니터**:
   - 최근 60초(`outSeries[60]`, `inSeries[60]`) 1초 버킷 속도를 `<canvas width="480" height="96">`에 `requestAnimationFrame`으로 그린다. 탭이 백그라운드(`document.hidden === true`)일 때는 캔버스 리페인트를 즉시 중단하여 데스크톱 GPU 합성 부하를 0으로 줄인다.
3. **패널 3 — 사전 메모리 계산기(Pre-flight Oracle) 연동 모델 스왑**:
   - 드롭다운에서 교체 후보 모델을 고르면 즉시 로컬 카탈로그의 `estimated_weights_mib + estimated_kv_mib(ctx)`를 현재 `free_mib + evictable_llm_mib`와 대조한다.
   - 가용 한도를 초과하면(예: 외부 RL Lease `7,168 MiB` 활성 중 `14B` 모델 적재 시도) **`[모델 스왑]` 버튼을 비활성화**하고 `"거부: 활성 Lease(auraji-sac-train, 7,168 MiB) 반환 전까지 4,608 MiB 부족"`을 즉시 표시한다 (**미리보기 후 적용 원칙**).
   - 적재 가능 시 `[모델 스왑]` 클릭 → 변경 요약 확인 모달 → `POST /v1/runtime/swap` 호출.
4. **패널 4 — VRAM Lease / Evict 수동·긴급 제어**:
   - 활성 Lease 행마다 `holder`, `pid`, `granted_mib`(`chunks`), 남은 `ttl_remaining_s`(1초 로컬 카운트다운), `priority`를 표시한다.
   - 버튼 3종은 모두 실행 전 영향 범위(진행 중 추론 드레이닝 여부, Tier 1 비전 유지 여부)를 1줄로 미리 보여준 뒤 사용자 확인 시 `POST /v1/runtime/unload` 또는 `POST /v1/runtime/release`를 호출한다.
5. **패널 5 — ROS 2 · 10 Hz 하트비트 · NOVA L3 비전 상태 표시등**:
   - **`saebyeok-heartbeat` 상태 임계치 (`gate_watchdog_logic.py` 계약 직결)**:
     - `NORMAL` (초록): `last_age_ms < 200` 이고 `abs(chrony_offset_ms) < 10.0`
     - `WARN` (노랑): `200 <= last_age_ms < 300` 또는 `10.0 <= abs(chrony_offset_ms) <= 40.0`
     - `GATE_LOCK_RISK` (주황 점멸): `300 <= last_age_ms < 450` 또는 시계 오차가 `[-50, +300] ms` 경계 근접
     - `ESTOP_LATCHED` (빨강 고정 배너): `last_age_ms >= 450` 또는 프로세스 비응답 (`systemd` 상태 즉시 점검 경고 노출)
   - **`saebyeok-ros-ro` 불변식 배지**: `/cmd_vel` 및 `/cmd_vel_*` 토픽에 대한 새벽 측 발행자 수가 `0`임을 `pub_cmd_vel_count == 0` 필드로 매 폴링 검증해 표시한다 (`> 0` 감지 시 즉시 `INVARIANT_VIOLATION` 적색 경보).
6. **패널 6 — 실시간 로그 스트림 (Bounded DOM Ring)**:
   - 브라우저 메모리 누수를 막기 위해 클라이언트 로그 배열은 **최대 `500`행 고정 원형 버퍼**로 유지하며, 초과분은 가장 오래된 DOM 노드를 재사용(`element.textContent` 교체, `innerHTML` 사용 전면 금지로 XSS 원천 차단)한다.

### 3.3 실시간 SSE 스트림 규약 (`POST /v1/runtime/sse-ticket` & `GET /v1/runtime/events`)

- **브로드캐스터 구조**: `Beot` VER2의 Zero-DB-Query 패턴을 계승하여 `tokio::sync::broadcast::channel::<Arc<RuntimeSseFrame>>(512)` 링버퍼를 사용한다.
- **Keepalive 및 재동기화**:
  - `15.0초`마다 `: keepalive <unix_ms>\n\n` 주석 프레임을 전송해 `tailscale serve` 및 브라우저 프록시 유휴 단절을 방지한다.
  - 클라이언트가 `Last-Event-ID: <seq>` 헤더를 보내 재연결할 때 해당 `seq`가 512개 링버퍼 내에 남아 있으면 누락분만 리플레이하고, 밀려났으면(`RecvError::Lagged(n)`) 즉시 `event: resync\ndata: {"dropped": n}\n\n`을 발행해 클라이언트가 `GET /v1/runtime/status` 전체 스냅샷을 1회 재조회하게 한다.
- **이벤트 타입 4종**:
  1. `event: metrics` (1 Hz 주기, 유휴 시 변화가 없으면 3 Hz → 0.5 Hz 적응형 감속): VRAM 청크 맵, GPU 온도/전력, `live_tps`, 큐 길이, 하트비트 지터.
  2. `event: lease_change` (즉시 발행): Lease 승인/갱신/해제/만료/고아 회수 및 모델 슬롯 스왑/언로드 상태 전이.
  3. `event: inference_turn` (턴 완료 시 즉시 발행): `request_id`, `model`, `input_tokens`, `output_tokens`, `reasoning_tokens`, `cache_read_tokens`, `decode_tps`, `ttft_ms`.
  4. `event: log` (즉시 발행, 초당 최대 50건 토큰 버킷 쓰로틀): `StreamScrubber`(256B 슬라이딩 윈도우 비밀값·이메일 마스킹)를 통과한 구조화 로그 레코드.

---

## 4. GPU VRAM Lease / Evict 아키텍처 및 상태머신 (`64 MiB` 청크 기준)

### 4.1 `RTX 4070 SUPER` `12,288 MiB` (`192 × 64 MiB`) 5-Tier 우선순위 메모리 아키텍처

`daehan-cortex-gpu`의 탄력 청크 아레나(`ElasticChunkArena`)는 물리 GPU 메모리를 `CHUNK_BYTES = 64 * 1024 * 1024` (`67,108,864 B`) 단위 슬롯 `192`개로 구획한다.

| Tier | 우선순위 값 | 청크 상태 (`ChunkKind`) | 기본 예산 (`MiB` / 청크) | 선점(Preempt) 규칙 및 보호 계약 |
| :---: | :---: | :--- | :---: | :--- |
| **Tier 0** | `255` (고정) | `SystemReserved` (`S`) | `1,280 MiB` (`20` 청크, 동적 상향) | Ubuntu Wayland/Xorg + 브라우저 관제 UI + CUDA 컨텍스트 기본 마진. `max(1280, nvml_used_mib - saebyeok_mapped_mib + 384)`로 실시간 보정하며 **절대 할당 불가**. |
| **Tier 1** | `100` | `VisionPinned` (`V`) | `512 ~ 768 MiB` (`8 ~ 12` 청크) | **`saebyeok-nova-vision` (`POST /v1/infer`) 최우선 보호 슬롯.** LLM은 물론 일반 RL 학습 Lease(`priority < 100`)도 Tier 1을 축출할 수 없다. 실차 하트비트가 활성(`heartbeat.active_mission == true`)인 동안에는 `force_unpin_vision` 요청도 `409 Conflict`로 거부한다. |
| **Tier 2** | `80` (`90`*) | `ExternalLease` (`L`) | `0 ~ 10,240 MiB` (`0 ~ 160` 청크) | **`Auraji` RL 학습(`auraji-sac-train`) · `Gazebo` · `Isaac Sim` 명시적 임대 슬롯.** 요청 즉시 Tier 4 → Tier 3 청크를 `64 MiB` 단위로 강제 선점하여 물리 VRAM을 비워 준다. (*오프라인 전용 학습 `exclusive_offline`은 비전 미사용 시 `90`으로 승격 가능). |
| **Tier 3** | `40` | `ModelWeights` (`W`) | `4,224 ~ 9,600 MiB` (`66 ~ 150` 청크) | **LLM / VLM 양자화 가중치 슬랩.** Tier 1·2가 청크를 요구하면 상위 레이어 청크부터 `64 MiB` 단위로 언매핑하되, `DHSLAB02`(`31 GiB` 시스템 RAM HugePage 슬랩)의 원본 매핑은 유지하여 디스크 I/O 없이 즉시 복귀(Warm Reload)한다. |
| **Tier 4** | `20` | `KvCacheSnapshot` (`K`) | `512 ~ 3,072 MiB` (`8 ~ 48` 청크) | **탄력 KV 캐시 및 `PrefixStateSnapshot` 청크.** 메모리 압박이나 Lease 요청 시 **가장 먼저(0순위)** LRU 시퀀스 청크부터 `DHSLAB02`로 스필하거나 해제한다. |

#### 청크 산술 불변식 (Chunk Accounting Invariant)
모든 시점 `t`에서 다음 등식과 부등식이 성립해야 하며, 위반 시 `e3-verify` 및 런타임 `debug_assert!`가 즉시 트랩을 발생시킨다:
1. `TOTAL_CHUNKS == 192` (`12,288 MiB`)
2. `chunks(S) + chunks(V) + chunks(L) + chunks(W) + chunks(K) + chunks(Free) == 192`
3. `need_chunks(need_mib) = (need_mib + 63) / 64` (0 초과 정수, `64 MiB` 올림 정렬)
4. **비전 우선순위 선점 보장**: `saebyeok-nova-vision`이 동적 배치/텐서 버퍼로 추가 `ΔV` 청크(`<= 4` 청크, `256 MiB`)를 요구할 때 `chunks(Free) < ΔV`이면 `VramCoordinator`는 대기열 없이 **즉시(`0 ms` grace)** Tier 4(`K`) 청크 `ΔV - chunks(Free)`개를 회수하여 비전 추론 왕복 `<= 80 ms` SLA를 보호한다.

### 4.2 3계층 결정론적 유한 상태머신 (FSM)

#### A. 런타임 GPU 슬롯 상태머신 (`RuntimeGpuState`)

```mermaid
stateDiagram-v2
    [*] --> COLD_EMPTY
    COLD_EMPTY --> LOADING_MODEL : POST /v1/chat/* 또는 /v1/runtime/swap
    LOADING_MODEL --> READY_SERVING : 청크 매핑 & 워밍업 완료
    LOADING_MODEL --> COLD_EMPTY : 사전 예산 부족 / 해시 불일치 거부

    READY_SERVING --> DRAINING_FOR_YIELD : POST /v1/runtime/lease 또는 /unload
    DRAINING_FOR_YIELD --> PARTIAL_YIELDED : 일부 64MiB 청크만 양보 (KV 축소 / 하이브리드)
    DRAINING_FOR_YIELD --> LEASED_OFFLOADED : LLM 전량 언매핑 (DHSLAB02 RAM 웜 대기)
    DRAINING_FOR_YIELD --> COLD_EMPTY : keep_warm_in_ram=false 완전 해제

    PARTIAL_YIELDED --> READY_SERVING : POST /v1/runtime/release (청크 재매핑)
    PARTIAL_YIELDED --> DRAINING_FOR_YIELD : 추가 Lease 요청 / Unload

    LEASED_OFFLOADED --> RELOADING_WARM : Lease 해제/만료 후 추론 요청 도착
    RELOADING_WARM --> READY_SERVING : DHSLAB02 RAM -> GPU DMA (<400ms)

    READY_SERVING --> FAULT_OOM_RECOVERY : CUresult == CUDA_ERROR_OUT_OF_MEMORY
    FAULT_OOM_RECOVERY --> LEASED_OFFLOADED : Tier 4/3 비상 해제 & NVML 재동기화
```

#### B. 개별 Lease 생명주기 상태머신 (`LeaseState`)

| 현재 상태 | 트리거 이벤트 | 전이 조건 (Guard) | 다음 상태 | 부수 효과 (Action) |
| :--- | :--- | :--- | :--- | :--- |
| `(None)` | `POST /v1/runtime/lease` | `need_chunks <= free + evictable(Tier4, Tier3)` | `PREEMPTING` | 신규 `lease_id` 발급, 진행 중 디코드 스텝에 `preempt_notify` 시그널 |
| `(None)` | `POST /v1/runtime/lease` | `need_chunks > free + evictable` | `REJECTED` (`409`) | 상태 변경 없음, 부족 청크 수와 점유 내역 반환 |
| `PREEMPTING` | 청크 언매핑 + NVML 검증 통과 | `nvml_free_mib >= need_chunks * 64 - margin` | `ACTIVE` | 만료 시각 `now + ttl_secs` 등록, SSE `lease_change` 브로드캐스트 |
| `PREEMPTING` | `evict_timeout` (`1,500 ms`) 초과 | 자식 엔진 응답 지연 | `FORCE_RECLAIM` → `ACTIVE` | 폴백 `llama-server` 자식 프로세스 `SIGKILL` 후 즉시 물리 VRAM 회수 |
| `ACTIVE` | `POST /v1/runtime/lease` (동일 `idempotency_key` 또는 `renew_lease_id`) | 요청자 토큰 일치 & `ttl_secs <= 7200` | `ACTIVE` (갱신) | `expires_at_ms` 연장 (멱등 보장) |
| `ACTIVE` | `POST /v1/runtime/release` | `lease_id` 존재 & 소유자/관리자 일치 | `RELEASED` | 예약 청크를 `Free` 풀로 복귀, 대기 중 추론 워커 깨움(`Notify::notify_waiters`) |
| `ACTIVE` | 타이머 틱 (`now >= expires_at_ms`) | TTL 만료 | `EXPIRED` | `Free` 풀 복귀, 감사 로그 `[WARN] lease_expired` 기록 |
| `ACTIVE` | 2초 주기 `DeadHolderReaper` 점검 | `pid` 소멸 또는 `/proc/<pid>/stat` `starttime` 불일치 | `REAPED_ORPHAN` | 크래시한 `train.py`/`gz sim`의 고아 Lease 즉시 회수 및 `Free` 복귀 |
| `ACTIVE` | 관리자 `POST /v1/runtime/release` (`force: true`) | `Scope::Admin` 인증 | `REVOKED_ADMIN` | 강제 회수 (주의: 외부 PyTorch 프로세스가 아직 VRAM을 쓰고 있으면 `external_unmanaged_mib`가 높게 측정되므로 NVML 실측치 확인 전까지 Tier 3 재적재를 보류하는 안전 락 작동!) |

### 4.3 물리 VRAM 실제 반환 보장 메커니즘 (CUDA VMM & NVML Verification Gate)

> **[핵심 함정 방어]**: 사용자 공간 할당자 내부 프리리스트에만 청크를 돌려놓으면 Linux NVIDIA 드라이버(`nvidia.ko`)는 해당 페이지를 프로세스 주소 공간에 계속 잡아두므로, 직후 기동되는 `Auraji` PyTorch(`torch.cuda.mem_get_info()`)나 `Gazebo`가 즉시 `CUDA out of memory`로 죽는다.

이를 100% 막기 위해 `daehan-cortex-gpu`는 다음 **4단계 물리 회수 프로토콜**을 강제한다:

1. **Step 1 — 스텝 경계 드레이닝 (`<= grace_ms`, 기본 `150 ms`)**:
   - 현재 실행 중인 PTX 커널/디코드 토큰 1개 스텝만 완료(`cuStreamSynchronize(compute_stream)`)시키고 신규 디코드 스텝 진입을 원자적 플래그(`AtomicU8::PreemptRequested`)로 차단한다.
   - 활성 스트리밍 요청이 있으면 현재까지의 KV 접두사를 `DHSLAB02` RAM의 `PrefixStateSnapshot`(`CRC32C` 검증 포함)에 보존하고, SSE 스트림을 정상 종료 프레임(`finish_reason: "preempted_vram_lease"`)으로 닫는다.
2. **Step 2 — `64 MiB` 청크 물리 언매핑 (Native vs Fallback 분기)**:
   - **Native `daehan-cortex-gpu` 경로**: 각 `64 MiB` 슬롯은 고정 가상 주소 예약 영역(`cuMemAddressReserve`) 위에 `CUmemGenericAllocationHandle`로 매핑되어 있다. 축출 대상 청크 `k`에 대해 즉시 `cuMemUnmap(va_base + k * 64MiB, 64MiB)` → `cuMemRelease(alloc_handle[k])`를 호출하여 드라이버 페이지 테이블에서 물리 VRAM을 즉시 커널로 반환한다.
   - **외부 `llama-server` 자식 프로세스 폴백 경로**: `llama-server`는 자체 CUDA 컨텍스트가 메모리를 쥐고 있으므로, 부분 축출이 불가능할 경우 유휴 해제 엔드포인트를 호출하거나 자식 프로세스에 `SIGTERM`(300ms 미종료 시 `SIGKILL`)을 보내 프로세스 종료를 통해 커널이 `100%` 물리 VRAM을 즉시 회수하게 한다 (`saebyeokd` 본체와 하트비트는 별도 프로세스이므로 무중단 유지).
3. **Step 3 — NVML 실측 검증 게이트 (`nvmlDeviceGetMemoryInfo_v2`)**:
   - 언매핑 직후 `nvmlDeviceGetMemoryInfo_v2(device)`를 호출해 실제 드라이버가 보고하는 `memory.free`가 목표치(`granted_mib`) 이상 확보되었는지 최대 `500 ms` 동안 `10 ms` 간격으로 확인한다.
4. **Step 4 — 죽은 임대자 감시 및 외부 미반환 방어 (`DeadHolderReaper` & `ExternalUsageGuard`)**:
   - Lease 요청 시 로컬 클라이언트가 자신의 `pid`를 함께 보내면 `saebyeokd`는 즉시 `/proc/<pid>/stat`의 22번째 필드(`starttime`, 부팅 후 클럭 틱)를 읽어 `(pid, starttime_ticks)` 쌍으로 기록한다(PID 재사용 오판 원천 방지).
   - 2초 주기로 `/proc/<pid>/stat`을 확인해 프로세스가 종료되었으면 TTL(`900s` 등)을 기다리지 않고 **2초 이내에 Lease를 자동 회수(`REAPED_ORPHAN`)**한다.
   - 반대로 Lease가 해제/만료되었더라도 외부 프로세스가 아직 GPU 메모리를 놓지 않아 NVML `fb_free`가 부족하면, `VramCoordinator`는 무리하게 LLM을 재적재해 OOM을 내는 대신 `WAITING_EXTERNAL_VRAM_DRAIN` 서브상태에서 `503 Service Unavailable`(`Retry-After: 3`, `error.code = "external_vram_still_occupied"`)을 반환한다.

---

## 5. GPU VRAM Lease / Evict REST API 명세 (`/v1/runtime/*`)

모든 `/v1/runtime/*` 엔드포인트는 `127.0.0.1:8081` 및 Unix 도메인 소켓(`/run/user/$UID/saebyeok.sock`)에서 동일하게 제공된다.
- **공통 요청 방어 규칙**:
  1. `Host` 헤더는 `127.0.0.1:8081`, `localhost:8081`, 또는 설정된 Tailscale MagicDNS 호스트명과 정확히 일치해야 한다(불일치 시 **본문 읽기 전** `421 Misdirected Request`).
  2. 모든 `POST` 요청은 `Content-Type: application/json` 필수, 최대 본문 크기 **`16 KiB` 하드 캡**(`Content-Length > 16384` 또는 청크 스트림 초과 시 인증/파싱 전 `413 Payload Too Large`). 브라우저발 요청(`Origin` 헤더 존재)은 동일 출처(`Origin == http(s)://<Host>`)가 아니면 `403 Forbidden`.
  3. 인증 스코프: `GET /v1/runtime/status`는 `view | infer | admin` 허용(순수 로컬 루프백 기본 허용), 상태 변경 `POST /v1/runtime/{lease,release,unload,swap}`는 **`lease` 또는 `admin` 권한 토큰**(또는 동일 UID Unix 소켓 `SO_PEERCRED` 인증) 필수.

### 5.1 `GET /v1/runtime/status` — 통합 런타임 · VRAM · 어댑터 상태 조회

`local.beacon`, `Auraji` 감독 루프, `saebyeok status --json`, 웹 대시보드(`/ui`)가 공통으로 소비하는 단일 진실 공급원(SSOT) 엔드포인트다.

#### 응답 `200 OK` JSON 스키마 및 예시
```json
{
  "schema_version": "saebyeok.runtime.status.v1",
  "timestamp": "2026-12-30T12:34:56.789Z",
  "timestamp_ms": 1798634096789,
  "daemon": {
    "version": "0.1.0",
    "uptime_secs": 14820,
    "bind_addr": "127.0.0.1:8081",
    "runtime_state": "READY_SERVING",
    "cpu_affinity": {
      "inference_p_cores": [0, 2, 4, 6, 8, 10, 12, 14],
      "service_e_cores": [16, 17, 18, 19, 20, 21, 22, 23],
      "simd_isa": "AVX2"
    }
  },
  "gpu": {
    "index": 0,
    "name": "NVIDIA GeForce RTX 4070 SUPER",
    "driver_version": "595.112.07",
    "temp_c": 54,
    "power_draw_w": 118.4,
    "power_limit_w": 220.0,
    "utilization_gpu_pct": 62,
    "utilization_mem_pct": 48
  },
  "vram": {
    "chunk_size_mib": 64,
    "total_mib": 12288,
    "total_chunks": 192,
    "nvml_used_mib": 8192,
    "nvml_free_mib": 4096,
    "tiers": {
      "tier0_system_reserved_mib": 1280,
      "tier0_chunks": 20,
      "tier0_external_unmanaged_mib": 912,
      "tier1_vision_pinned_mib": 640,
      "tier1_chunks": 10,
      "tier2_leased_mib": 0,
      "tier2_chunks": 0,
      "tier3_model_weights_mib": 5504,
      "tier3_chunks": 86,
      "tier4_kv_cache_mib": 768,
      "tier4_chunks": 12,
      "free_allocatable_mib": 4096,
      "free_allocatable_chunks": 64,
      "max_leasable_now_mib": 10368,
      "max_leasable_now_chunks": 162
    },
    "chunk_map": "SSSSSSSSSSSSSSSSSSSSVVVVVVVVVVWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWKKKKKKKKKKKK................................................................"
  },
  "ram_slab": {
    "dhslab02_hugepage_enabled": true,
    "system_total_mib": 31744,
    "system_available_mib": 20480,
    "warm_cached_weights_mib": 5504,
    "prefix_snapshots_count": 3,
    "prefix_snapshots_mib": 192
  },
  "active_model": {
    "slot_id": "primary-llm",
    "model_id": "saebyeok/qwen2.5-vl-7b-q4km",
    "backend": "daehan_native_avx2_ptx",
    "quantization": "Q4_K_M",
    "context_length": 8192,
    "weights_vram_mib": 5504,
    "kv_vram_mib": 768,
    "keep_alive_ttl_secs": 900,
    "idle_for_secs": 12
  },
  "queue": {
    "active_requests": 1,
    "waiting_requests": 0,
    "max_queue_depth": 16,
    "live_decode_tps": 78.4,
    "live_prefill_tps": 1420.0,
    "avg_tps_60s": 74.1,
    "peak_tps_session": 96.2
  },
  "leases": [],
  "adapters": {
    "heartbeat": {
      "status": "NORMAL",
      "pid": 4182,
      "target_hz": 10.0,
      "measured_hz": 10.0,
      "last_age_ms": 42,
      "jitter_p99_ms": 1.8,
      "gate_lock_threshold_ms": 300,
      "estop_latch_threshold_ms": 450,
      "chrony_offset_ms": 1.4,
      "chrony_synced": true,
      "active_mission": false
    },
    "nova_vision": {
      "status": "READY_PINNED",
      "pid": 4185,
      "endpoint": "POST /v1/infer",
      "model_name": "rfdetr_nano_fp16",
      "model_sha256_verified": true,
      "pinned_vram_mib": 640,
      "last_rtt_ms": 14.2,
      "p99_rtt_ms": 21.6,
      "sla_limit_ms": 80,
      "result_ttl_ms": 300
    },
    "ros2_ro": {
      "status": "SUBSCRIBING",
      "pid": 4190,
      "domain_id": 96,
      "rmw_implementation": "rmw_cyclonedds_cpp",
      "localhost_only": true,
      "subscribed_topics_count": 6,
      "rx_rate_hz": 19.8,
      "pub_cmd_vel_count": 0,
      "zero_cmd_vel_invariant_ok": true
    }
  }
}
```

### 5.2 `POST /v1/runtime/lease` — `64 MiB` 청크 단위 VRAM 임대 및 즉시 양보

`Auraji` 강화학습(`tasks/*/train.py`) 또는 `Gazebo` 기동 직전에 호출하여 필요한 VRAM을 예약·확보한다.

#### 요청 JSON 스키마
```json
{
  "holder": "auraji-sac-train",
  "pid": 28491,
  "need_mib": 7168,
  "ttl_secs": 1800,
  "priority": "exclusive_train",
  "mode": "partial_chunk_yield",
  "grace_ms": 150,
  "keep_warm_in_ram": true,
  "idempotency_key": "auraji-loop42-iter07"
}
```
- **필드 검증 규칙**:
  - `holder` (`string`, 필수): `^[a-zA-Z0-9][a-zA-Z0-9._:-]{1,63}$` (로그 인젝션·제어문자 원천 차단).
  - `pid` (`u32`, 선택): 로컬 프로세스 PID. 제공 시 `/proc/<pid>/stat`의 `starttime`을 자동 바인딩해 프로세스 사망 시 2초 내 자동 회수한다.
  - `need_mib` (`u32`, 필수): `64 ..= 10880`. 내부에서 `granted_chunks = (need_mib + 63) / 64`, `granted_mib = granted_chunks * 64`로 `64 MiB` 단위로 올림 정렬한다 (`7168 MiB` → `112` 청크).
  - `ttl_secs` (`u32`, 기본 `900`, 범위 `10 ..= 14400`): 임대 유효 시간. 장기 RL 학습은 백그라운드 스레드 또는 학습 콜백에서 주기적으로 갱신(`renew_lease_id`)한다.
  - `priority` (`enum`, 기본 `"exclusive_train"`):
    - `"standard"` (우선순위 `75`): 가용 + Tier 4(KV 캐시)만 축출 가능, Tier 3 모델 가중치는 유지.
    - `"exclusive_train"` (우선순위 `80`): Tier 4 + Tier 3(LLM 가중치 전체) 즉시 축출. **단, Tier 1(`saebyeok-nova-vision` 상주 비전)은 절대 건드리지 않음.**
    - `"exclusive_offline"` (우선순위 `90`): 실차 주행/하트비트가 비활성(`adapters.heartbeat.active_mission == false`)일 때만 Tier 1 비전 슬롯까지 일시 언로드 허용. 실차 미션 활성 중 요청하면 즉시 `409 Conflict` (`error.code = "vision_safety_pinned"`)로 거부한다.
  - `mode` (`enum`, 기본 `"partial_chunk_yield"`):
    - `"partial_chunk_yield"`: 부족한 `64 MiB` 청크 개수만큼만 정확히 언매핑 (예: `3,072 MiB` = `48` 청크만 필요하고 현재 여유가 `4,096 MiB` = `64` 청크이면 **축출 0회, `0 ms`**로 즉시 임대 승인!).
    - `"full_unload"`: 요청 크기와 무관하게 Tier 3·Tier 4 LLM 슬롯 전체를 즉시 언매핑.
  - `grace_ms` (`u32`, 기본 `150`, 범위 `0 ..= 2000`): 진행 중 디코드 스텝 완료 대기 상한.

#### 응답 `200 OK` JSON 스키마
```json
{
  "lease_id": "lse_019417a8c2f07b12",
  "state": "ACTIVE",
  "holder": "auraji-sac-train",
  "bound_pid": 28491,
  "requested_mib": 7168,
  "granted_mib": 7168,
  "granted_chunks": 112,
  "evicted": {
    "kv_cache_chunks": 12,
    "model_weight_chunks": 36,
    "total_evicted_mib": 3072,
    "kept_warm_in_dhslab02": true,
    "tier1_vision_preserved": true
  },
  "evict_latency_ms": 184,
  "nvml_verified_free_mib": 7296,
  "granted_at": "2026-12-30T12:35:00.184Z",
  "expires_at": "2026-12-30T13:05:00.184Z",
  "expires_at_ms": 1798635900184
}
```

#### 임대 갱신(Renew) 규칙
기존 `lease_id` 보유자가 만료 전 `POST /v1/runtime/lease`에 `{"renew_lease_id": "lse_019417a8c2f07b12", "ttl_secs": 1800}`을 보내면 추가 축출 없이 `expires_at_ms`만 원자적으로 연장하고 `200 OK`를 반환한다.

### 5.3 `POST /v1/runtime/release` — 임대 반환 및 LLM 웜 복귀 허용

학습 또는 시뮬레이션 종료 시 호출하여 예약된 `64 MiB` 청크를 반환한다.

#### 요청 JSON 스키마
```json
{
  "lease_id": "lse_019417a8c2f07b12",
  "eager_reload_llm": false,
  "force": false
}
```
- `eager_reload_llm` (`bool`, 기본 `false`): `true`이면 반환 즉시 `DHSLAB02` RAM에 웜 보관된 기본 모델을 백그라운드로 재적재해 다음 에이전트 복기 턴(`auraji-agent`)의 첫 토큰 지연(TTFT)을 제거한다. `false`이면 다음 추론 요청 도착 시 On-Demand로 적재한다.
- `force` (`bool`, 기본 `false`): 타 소유자의 Lease를 관리자가 강제 회수할 때만 `true` (`Scope::Admin` 필수).

#### 응답 `200 OK` JSON 스키마
```json
{
  "lease_id": "lse_019417a8c2f07b12",
  "previous_state": "ACTIVE",
  "state": "RELEASED",
  "released_mib": 7168,
  "released_chunks": 112,
  "nvml_free_after_mib": 10368,
  "external_vram_drained": true,
  "runtime_state": "LEASED_OFFLOADED"
}
```
> 이미 만료되었거나 해제된 `lease_id`에 대해 호출해도 오류를 내지 않고 `200 OK` (`previous_state: "RELEASED" | "EXPIRED"`)를 반환하여 클라이언트 `finally:` 블록의 멱등성(Idempotency)을 보장한다.

### 5.4 `POST /v1/runtime/unload` — 수동 · 긴급 VRAM 즉시 비우기 (`saebyeok unload`)

Lease 예약 없이 즉시 GPU 메모리를 비우고 싶을 때(예: 사용자가 터미널에서 직접 Gazebo나 외부 CUDA 도구를 띄우기 직전 `saebyeok unload` 실행, 또는 웹 `/ui` 버튼 클릭) 사용한다.

#### 요청 JSON 스키마
```json
{
  "target": "llm_all",
  "keep_warm_in_ram": true,
  "grace_ms": 100,
  "reason": "manual_ui_evict"
}
```
- `target` (`enum`, 기본 `"llm_all"`):
  - `"kv_only"`: Tier 4 KV 캐시 청크만 즉시 해제 (모델 가중치는 GPU 유지).
  - `"llm_all"`: Tier 4 KV 캐시 + Tier 3 LLM/VLM 가중치 전량 해제 (`0 MiB` LLM VRAM). **Tier 1 비전 핀은 그대로 보호.**
  - `"all_mutable"`: 실차 미션 비활성 조건에서만 Tier 1 비전까지 포함해 새벽의 모든 GPU 할당을 `0 MiB`로 해제.

#### 응답 `200 OK` JSON 스키마
```json
{
  "unloaded_target": "llm_all",
  "freed_mib": 6272,
  "freed_chunks": 98,
  "saebyeok_remaining_vram_mib": 640,
  "nvml_free_after_mib": 10368,
  "kept_warm_in_dhslab02": true,
  "evict_latency_ms": 212,
  "runtime_state": "LEASED_OFFLOADED"
}
```

### 5.5 보조 엔드포인트 `POST /v1/runtime/swap` 및 표준 오류 코드 표

- **`POST /v1/runtime/swap`** (`Scope::Admin` 필수):
  - 요청: `{"model_id": "saebyeok/qwen4-35b-a3b-fp8", "context_length": 16384, "dry_run": false}`
  - `dry_run: true`이면 실제 언로드/적재 없이 Pre-flight 메모리 오라클 판정(`can_load: bool`, `required_mib`, `available_mib`, `deficit_mib`, `blocking_leases[]`)만 `200 OK`로 반환한다(웹 `/ui`의 미리보기 계산기와 동일 로직).

| HTTP 상태 | `error.code` | 발생 조건 및 클라이언트 행동 규약 |
| :---: | :--- | :--- |
| `400` | `invalid_chunk_request` | `need_mib == 0`, `ttl_secs` 범위 초과, 허용되지 않는 `holder` 문자열 |
| `401` | `unauthorized` | Bearer 자격증명 누락/만료/폐기 (본문 읽기 전 즉시 반환) |
| `403` | `insufficient_scope` / `origin_mismatch` | `infer`/`view` 토큰으로 `unload`/`swap` 시도 또는 브라우저 교차 출처 POST |
| `409` | `vision_safety_pinned` | 실차 하트비트/비전 활성 상태에서 Tier 1 비전 언핀(`exclusive_offline` / `all_mutable`) 요청 |
| `409` | `insufficient_vram_budget` | Tier 3·4를 전량 비워도 타 Lease 또는 비관리 외부 VRAM 때문에 `need_mib` 충족 불가 |
| `421` | `misdirected_host` | 허용 목록 밖의 `Host` 헤더 (DNS 리바인딩 방어) |
| `429` | `queue_full` | 추론 대기열 상한(`16`) 초과 (`Retry-After` 초 헤더 동반) |
| `503` | `vram_leased_unavailable` | 현재 활성 Lease(`exclusive_train`)로 인해 GPU LLM 추론이 일시 중지됨 (`Retry-After` 및 활성 `holder`/`expires_at` 포함, **클라우드 API 자동 우회 절대 금지**) |

### 5.6 `Auraji` 강화학습 (`tasks/*/train.py`) 연동 클라이언트 계약

`Auraji`의 9개 강화학습 과제 스크립트는 로컬 Unix 소켓(또는 `http://127.0.0.1:8081`)에 아래와 같이 20줄 미만의 표준 라이브러리(`urllib.request`, 외부 의존성 0개) 컨텍스트 매니저로 결합한다:

```python
# Auraji RL 학습 <-> 새벽 12GB VRAM 무충돌 임대 가드 레퍼런스
import json, os, urllib.request

class SaebyeokVramLease:
    def __init__(self, need_mib: int = 7168, holder: str = "auraji-sac-train", ttl_secs: int = 3600):
        self.base = os.environ.get("SAEBYEOK_URL", "http://127.0.0.1:8081")
        self.payload = {"holder": holder, "pid": os.getpid(), "need_mib": need_mib, "ttl_secs": ttl_secs}
        self.lease_id = None

    def __enter__(self):
        req = urllib.request.Request(
            f"{self.base}/v1/runtime/lease",
            data=json.dumps(self.payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            self.lease_id = json.loads(resp.read())["lease_id"]
        return self

    def __exit__(self, exc_type, exc, tb):
        if not self.lease_id:
            return
        req = urllib.request.Request(
            f"{self.base}/v1/runtime/release",
            data=json.dumps({"lease_id": self.lease_id}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req, timeout=2.0).read()
        except OSError:
            pass  # 데몬 측 DeadHolderReaper(2s)가 os.getpid() 종료 시 자동 회수
```

---

## 6. `Token Pulse` · `clew` · `Auraji` 호환 `usage` 및 TPS 스키마

### 6.1 내부 정준 토큰·타이밍 원장 구조체 (`CanonicalTurnMetrics`)

`saebyeok-gateway`의 모든 추론 응답은 백엔드(`daehan_native` 또는 `llama_server`)로부터 아래 단일 정준 구조체를 먼저 수집한 뒤 각 프로토콜의 회계 규칙에 맞춰 변환한다.

```rust
/// crates/daehan-contract/src/runtime_lease.rs
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CanonicalTokenCounts {
    /// 프리픽스/KV 캐시에 적중하지 않고 새로 연산한 입력 토큰 수
    pub uncached_input_tokens: u32,
    /// PrefixStateSnapshot / KV 프롬프트 캐시에서 재사용한 입력 토큰 수
    pub cache_read_tokens: u32,
    /// 이번 턴에 신규 스냅샷으로 기록된 캐시 생성 입력 토큰 수
    pub cache_write_tokens: u32,
    /// 최종 답변/툴콜 본문 출력 토큰 수 (`<think>` 블록 제외)
    pub non_reasoning_output_tokens: u32,
    /// 추론(`<think>...</think>` 또는 reasoning 채널) 출력 토큰 수
    pub reasoning_output_tokens: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct CanonicalTurnTimings {
    /// 게이트웨이 요청 수신 완료 시각 (UTC epoch milliseconds)
    pub request_start_ms: u64,
    /// 첫 생성 토큰(추론 또는 본문) 방출 시각 (UTC epoch milliseconds)
    pub first_token_ms: u64,
    /// 마지막 토큰 방출 완료 시각 (UTC epoch milliseconds)
    pub completion_end_ms: u64,
    /// 순수 프롬프트 평가(Prefill) 커널 소요 시간 (마이크로초)
    pub prefill_us: u64,
    /// 순수 토큰 생성(Decode) 커널 소요 시간 (마이크로초)
    pub decode_us: u64,
}
```

#### 결정론적 파생 지표 계산식 (`usage_pulse.rs`)
1. `total_input = uncached_input_tokens + cache_read_tokens + cache_write_tokens`
2. `total_generated = non_reasoning_output_tokens + reasoning_output_tokens`
3. `grand_total = total_input + total_generated`
4. `ttft_ms = first_token_ms.saturating_sub(request_start_ms)`
5. `wall_duration_ms = completion_end_ms.saturating_sub(request_start_ms)`
6. `prefill_tps = if prefill_us > 0 { (uncached_input_tokens as f64) / (prefill_us as f64 / 1_000_000.0) } else { 0.0 }`
7. `decode_tps = if decode_us > 0 { (total_generated as f64) / (decode_us as f64 / 1_000_000.0) } else { 0.0 }`
8. **`token_pulse_e2e_tps`**: `Token Pulse`(`parsers.ts:273-291`)가 실제 대시보드에 표시하는 벽시계 기반 생성 속도:
   - `wall_sec = (wall_duration_ms as f64) / 1000.0`
   - `token_pulse_e2e_tps = if (0.2..=600.0).contains(&wall_sec) { total_generated as f64 / wall_sec } else { decode_tps }`

### 6.2 프로토콜별 `Token Pulse` 무오차 매핑 매트릭스 (핵심 회계 불변식)

`local.my-token-pulse/src/parsers.ts`와 `wisp/crates/clew-observe/src/cost_actual_scan.rs`의 실제 차감 로직을 줄 단위로 역산하여 확정한 프로토콜별 필드 공식이다. **이 표의 포함/제외 공식을 어기면 캐시 토큰이나 추론 토큰이 2중 합산되거나 본문 출력에서 차감된다.**

| 출력 프로토콜 | 입력 토큰 필드 공식 | 캐시 토큰 필드 공식 | 출력 · 추론 토큰 필드 공식 | 근거 (`Token Pulse` 실코드) |
| :--- | :--- | :--- | :--- | :--- |
| **OpenAI Chat** (`/v1/chat/completions`) | `prompt_tokens = uncached_input + cache_read` **(캐시 포함 필수!)** | `prompt_tokens_details.cached_tokens = cache_read`<br>`prompt_tokens_details.cache_creation_tokens = cache_write` | `completion_tokens = non_reasoning + reasoning` **(추론 포함 필수!)**<br>`completion_tokens_details.reasoning_tokens = reasoning` | `parsers.ts:965` (`rawInput - cacheRead`), `969` (`rawOutput - reasoning`) |
| **OpenAI Responses / Codex** (`/v1/responses`) | `input_tokens = uncached_input + cache_read` **(캐시 포함 필수!)** | `input_tokens_details.cached_tokens = cache_read`<br>`cached_input_tokens = cache_read` | `output_tokens = non_reasoning + reasoning` **(추론 포함 필수!)**<br>`output_tokens_details.reasoning_tokens = reasoning` | `parsers.ts:961-971`, `cost_actual_scan.rs:56-72` |
| **Anthropic Messages** (`/v1/messages`) | `input_tokens = uncached_input` **(캐시 제외 필수!)** | `cache_read_input_tokens = cache_read`<br>`cache_creation_input_tokens = cache_write` | `output_tokens = non_reasoning + reasoning` | `parsers.ts:703-708` (`input + output + cacheRead + cacheWrite`) |
| **Google Gemini** (`:generateContent`) | `promptTokenCount = uncached_input + cache_read` **(캐시 포함 필수!)** | `cachedContentTokenCount = cache_read` | `candidatesTokenCount = non_reasoning` **(추론 제외 필수!)**<br>`thoughtsTokenCount = reasoning` | `parsers.ts:1510-1522` (`rawInput - cacheRead`, `output + reasoning`) |

### 6.3 프로토콜별 와이어 JSON 스키마 예시

#### 1) OpenAI `/v1/chat/completions` — 비스트리밍 및 SSE 최종 Usage 청크
- **SSE 스트리밍 규칙**: `stream: true` 요청 시 클라이언트가 `stream_options.include_usage`를 생략하더라도 기본값 `true`로 동작하며(명시적 `include_usage: false`일 때만 생략), 마지막 콘텐츠 델타 청크(`finish_reason: "stop" | "tool_calls" | "length" | "preempted_vram_lease"`) 직후, `data: [DONE]\n\n` 직전에 `choices: []`와 아래 `usage` 및 `x_saebyeok_metrics`가 담긴 최종 청크 1개를 반드시 전송한다.

```json
{
  "id": "chatcmpl-sb-019417b044a1",
  "object": "chat.completion.chunk",
  "created": 1798634100,
  "model": "saebyeok/qwen2.5-vl-7b-q4km",
  "choices": [],
  "usage": {
    "prompt_tokens": 2048,
    "completion_tokens": 384,
    "total_tokens": 2432,
    "prompt_tokens_details": {
      "cached_tokens": 1536,
      "cache_creation_tokens": 0,
      "audio_tokens": 0
    },
    "completion_tokens_details": {
      "reasoning_tokens": 128,
      "accepted_prediction_tokens": 0,
      "rejected_prediction_tokens": 0
    }
  },
  "timings": {
    "prompt_n": 512,
    "prompt_ms": 360.5,
    "prompt_per_second": 1420.25,
    "predicted_n": 384,
    "predicted_ms": 4897.9,
    "predicted_per_second": 78.40,
    "cache_n": 1536
  },
  "x_saebyeok_metrics": {
    "schema": "saebyeok.pulse.v1",
    "request_start_ts": "2026-12-30T12:34:55.102Z",
    "first_token_ts": "2026-12-30T12:34:55.463Z",
    "completion_end_ts": "2026-12-30T12:35:00.361Z",
    "ttft_ms": 361,
    "wall_duration_ms": 5259,
    "prefill_tps": 1420.25,
    "decode_tps": 78.40,
    "e2e_tps": 73.02,
    "uncached_input_tokens": 512,
    "cache_read_tokens": 1536,
    "cache_write_tokens": 0,
    "non_reasoning_output_tokens": 256,
    "reasoning_output_tokens": 128,
    "vram_used_mib": 8192,
    "kv_cache_chunks": 12,
    "backend": "daehan_native_avx2_ptx",
    "cost_usd": 0.0
  }
}
```
> 검증(`Token Pulse` `parsers.ts:961-983` 대입):
> - `uncachedInput = 2048 - 1536 = 512`
> - `nonReasoningOutput = 384 - 128 = 256`
> - `generatedOut = 256 + 128 = 384`
> - `total = 512 + 1536 + 0 + 384 = 2432`
> - `deltaSec = (1798634100361 - 1798634095102) / 1000 = 5.259s` (`0.2 <= 5.259 <= 600`) → `tps = 384 / 5.259 = 73.02 tok/s` (`<= 450`, 유효 판정!).

#### 2) Anthropic `/v1/messages` — `message_start` 및 `message_delta` SSE 규약
- `event: message_start`의 `message.usage`에 `input_tokens: 512`, `cache_read_input_tokens: 1536`, `cache_creation_input_tokens: 0`, `output_tokens: 0`을 기록하고, 마지막 `event: message_delta`의 최상위 `usage`에 최종 누적 `output_tokens: 384`를 기록한다 (`Claude Code` 및 `Token Pulse` `applyClaudeLines` 표준 규약).

#### 3) Google Gemini `:generateContent` — `usageMetadata` 및 `durationMs` 규약
```json
{
  "modelVersion": "saebyeok/qwen2.5-vl-7b-q4km",
  "durationMs": 5259,
  "usageMetadata": {
    "promptTokenCount": 2048,
    "cachedContentTokenCount": 1536,
    "candidatesTokenCount": 256,
    "thoughtsTokenCount": 128,
    "totalTokenCount": 2432
  }
}
```
> 검증(`Token Pulse` `parsers.ts:1508-1534` 대입): `durationMs = 5259 >= 200`이므로 타임스탬프 추정 오차 없이 즉시 `(256 + 128) / 5.259 = 73.02 tok/s`로 정밀 반영된다.

#### 4) `saebyeok agent --output-format stream-json` 및 로컬 트랜스크립트 JSONL 규약
`Auraji` `stream_usage.rs:33-209`(단조 증가 `total_cost_usd` 및 단계별 `cost_usd` 합산 일치 검사)와 `Token Pulse` 밀리초 타임스탬프 요건을 동시에 만족하는 NDJSON 레코드 포맷이다:

```jsonl
{"type":"turn_start","timestamp":"2026-12-30T12:34:55.102Z","session_id":"sb_sess_019417b0","cwd":"/home/young/orca/projects/saebyeok","model":"saebyeok/qwen2.5-vl-7b-q4km","reasoning_effort":"medium"}
{"type":"step_update","step":1,"timestamp":"2026-12-30T12:35:00.361Z","model":"saebyeok/qwen2.5-vl-7b-q4km","cost_usd":0.0,"duration_ms":5259,"tps":73.02,"usage":{"input_tokens":512,"cache_read_input_tokens":1536,"cache_creation_input_tokens":0,"output_tokens":256,"reasoning_output_tokens":128,"total_tokens":2432}}
{"type":"result","subtype":"success","is_error":false,"timestamp":"2026-12-30T12:35:00.362Z","num_turns":1,"duration_ms":5260,"total_cost_usd":0.0,"result":"...","usage":{"input_tokens":512,"cache_read_input_tokens":1536,"cache_creation_input_tokens":0,"output_tokens":256,"reasoning_output_tokens":128,"total_tokens":2432}}
```
- **필수 불변식 3가지**:
  1. `timestamp`는 절대 초 단위로 반올림(`...00Z`)하지 않고 **항상 밀리초 3자리(`.sssZ`)**로 출력한다 (`parsers.ts:1085-1090`의 `2.0s` 초 양자화 페널티 회피).
  2. `total_cost_usd == sum(step_update.cost_usd) == 0.0`을 항상 일치시켜 `Auraji` `ConflictingCostReport` 트랩을 원천 방지한다.
  3. 모델 식별자 `model`은 클라우드 요율 오매칭을 일으키는 키워드(`opus`, `sonnet`, `haiku`, `mini`, `nano`, `lite`, `flash`, `gemini`, `gpt-`, `codex`)를 배제하고 항상 `saebyeok/` 네임스페이스를 유지한다.

---

## 7. 검증 오라클 및 M2 합격선 (Verification Oracles & DoD)

구현 단계(M2)에서 본 스펙의 통과 여부는 다음 7개 결정론적 시험으로 판정한다:

| 시험 ID | 검증 항목 | 실행 방법 / 오라클 조건 | 합격 기준 (DoD) |
| :--- | :--- | :--- | :--- |
| **V-UI-01** | 무번들러 바이너리 내장 & 크기 예산 | `cargo test -p saebyeok-gateway` 컴파일 타임 `const assert!` + `GET http://127.0.0.1:8081/ui` | Node/npm 없이 빌드 성공, 에셋 총합 `<= 64 KiB`, `omx-digital-twin:8080` 무충돌 |
| **V-UI-02** | CSP · Origin · 인증 전 바디 차단 | 잘못된 `Host`/`Origin` 및 미인증 `20 KiB` `POST /v1/runtime/unload` 전송 | 바디 소비 `0 B`, `421` / `403` / `401` 즉시 반환, CSP에 `unsafe-inline` 0건 |
| **V-VRAM-01** | `64 MiB` 부분 청크 양보 및 NVML 실측 | `7B` 모델 적재 중 `POST /v1/runtime/lease` (`need_mib: 7168`) 호출 후 `nvidia-smi` 대조 | 요청 `<= 1,000 ms` 내 `200 OK` (부분 축출 `< 250 ms`), 실제 NVML `fb_free >= 7,168 MiB` 확인 |
| **V-VRAM-02** | 비전 최우선 불변식 보호 | `active_mission: true` 상태에서 `priority: "exclusive_offline"` 또는 `unload(all_mutable)` 호출 | `409 Conflict` (`vision_safety_pinned`), Tier 1 비전 슬롯 `POST /v1/infer` RTT `<= 80 ms` 유지 |
| **V-VRAM-03** | 크래시 임대자 고아 청크 자동 회수 | 더미 프로세스(`sleep 60`) `pid`로 Lease 획득 직후 `kill -9 <pid>` 전송 | `ttl_secs` 만료 전 **`<= 2.5초` 이내** `REAPED_ORPHAN` 전이 및 가용 청크 복원 |
| **V-HB-01** | E코어 격리 & 10 Hz 하트비트 무간섭 | `/ui` SSE 5개 탭 동시 구독 + VRAM Evict/Reload 20회 반복 중 하트비트 지터 계측 | `/ai_gate/heartbeat` 최대 간격 `< 150 ms` (지터 `< 50 ms`, `300 ms` `gate_lock` / `450 ms` `ESTOP` **0건**) |
| **V-PULSE-01** | `Token Pulse` 4대 프로토콜 회계 일치 | 동일 프롬프트(uncached `512`, cached `1536`, out `256`, think `128`)를 OpenAI/Anthropic/Gemini/stream-json 파서에 주입 | 4개 파서 모두 `input=512, cacheRead=1536, output=256, reasoning=128, total=2432` 및 유효 `tps > 0` 산출 (오차 `0` 토큰) |
