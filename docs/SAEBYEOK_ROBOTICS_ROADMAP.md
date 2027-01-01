<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
<!-- Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN) -->
# 대한-새벽 (`DAEHAN-SAEBYEOK`) 로보틱스 · 제어공학 · 기계공학 아키텍처 로드맵 (v2 — 다중 에이전트 검토 반영)

> **정체성**: 로봇 위에서 돌아가는 일반 LLM이 아니라, **실시간 제어 루프를 방해하지 않고 실패 시 안전 상태로 수렴하는 결정론적 로보틱스 브레인 OS**.
> **베이스 아키텍처 (방식 A+)**: 내부 코어(`crates/daehan-*` v3.8)는 상류 엔진과 동기화 호환을 유지하고, 외부 진입점(`scripts/saebyeok*`), `systemd/saebyeok-*.service` 6유닛, `adapters/saebyeok-*`, 독립 안전 크레이트(`saebyeok-safety`, `no_std`, `Apache-2.0`), 로보틱스 검증 스위트는 새벽 전용층으로 유지한다.
> **개정 근거**: 3종 최고사양 모델(`Claude Opus 5.6`, `Claude Fable 5.2`, `Gemini Carbon`)의 독립 감사 및 `E2`/`E3` 실측·`stem` 차원 검증 만장일치 결과를 반영하였다.

---

## 1. 다중 주파수 제어 계층 및 물리 코어 배치

| 계층 | 주기 / 특성 | 담당 구성 요소 | E/P-코어 (비중첩) | OOM 서열 | 격리 · 권한 경계 |
|---|---|---|---|---|---|
| **L0 서보 · 토크** | `1 kHz` (`< 1 ms`) | 모터 드라이버 · MCU · 물리 E-Stop | 새벽 외부 | - | 최종 안전 권위 (하드웨어 직결) |
| **L1 안전 하트비트** | `10 Hz` (결정론 지향) | `saebyeok-ai-gate` | E-코어 `16 17` 전용 | `-900` | GPU/ML 0-의존성, `CAP_SYS_NICE` 금지 |
| **L1 엣지 비전** | `20~60 Hz` (저지연) | `saebyeok-edge` | E-코어 `23` 전용 | `-600` | Tier-0 VRAM, 루프백/mTLS |
| **L2 상태 관측** | `5~50 Hz` | `saebyeok-ros2-reader` (`Nice=-5`) | E-코어 `18 19` 전용 | `-200` | `Publishers==0` 단방향 읽기 전용 |
| **L2/L3 권한 게이트** | 이벤트 기반 | `saebyeok-gated`, `saebyeok-gateway` | E-코어 `20 21 22` 전용 | `-200` / `+100` | WAL 롤백·Pre-Body·`--profile saebyeok` |
| **L3 VLM · LLM 추론** | `0.2~5 Hz` (비결정론) | `saebyeokd` | P-코어 `0,2,4,6,8,10,12,14` | `+300` | `0 std::net` 에어갭, victim-first |

### 핵심 불변식 (3종 감사 반영)
1. **Graceful Degradation (측정 가능 기준)**: AI 최대 부하 유무 A/B 비교에서 하위 제어 루프 마감 초과 증가 `0`건, `cyclictest` 최댓값 증가가 합의 예산 이내이며, L3 부재 시 L0~L2는 새벽 입력 없이 최소 위험 상태에 도달한다.
2. **제안 전용 (No Direct Actuation)**: L3는 제안만 생성한다. 모든 제안에는 취득 시각, 좌표계, 만료 시각(`valid_until`)이 필수이며, 최종 안전 권한은 로봇 L0/L2 제어기에 있다.
3. **소비자 시점 신선도 판정 (목표; P0는 mtime + `generated_wall_s` 적용)**: 스냅샷 신선도는 발행자가 아니라 소비자가 소비 시점에 재검증하며, 음수·역행·미래 스탬프·`NaN`은 클램프하지 않고 즉시 `stale` 거부한다.
4. **단일 작성자 원칙**: 추측 깊이(`M`)와 동시성 상한은 단일 중재기가 각 조속기 상한의 `min()`만 채택한다.
5. **안전 한계 불변성**: 안전 봉투 파라미터는 `models.toml`처럼 SHA-256 핀 고정 후 부팅 시 1회 적재하며, AI가 수정할 수 없다.

---

## 2. 개정 실행 순서 (ROI · 안전 우선순위)

### P0. 라이브 신선도 · 에지 플러시 · E-코어 비중첩 분할 (최우선 핫픽스)
- **대상 결함**:
  1. `ros2_state.rs`가 `generated_mono_ms`를 현재 시각과 대조하지 않아 reader 정지 시 `"stale": false`가 영구 `200 OK`로 반환되는 Fail-Open 결함.
  2. `reader.py`의 `keepalive_interval_ms=1000 > odom TTL 500 ms` 유령 신선도 결함 및 `store.py`의 `max(0.0, now - rx)` 음수 나이 마스킹.
  3. `safety/state`가 200 ms 주기 플러시와 2초 DDS 그래프 폴링에 막혀 `p99 < 250 ms` 예산을 초과하는 문제.
  4. `saebyeok-gateway`/`saebyeok-gated`가 `16-23` 전체를 점유해 L1(`16-17`)·L2(`18-19`)·edge(`23`)를 선점하는 문제.
- **완료 기준**:
  - `ros2_state.rs`가 파일 `mtime` + `generated_wall_s` 기반으로 스냅샷 나이(`> 2000 ms` 또는 `> +500 ms` 미래 스큐)와 `generated_mono_ms` 유한성을 실시간 검증해 `503 ros2_state_stale` Fail-Closed 반환 (토픽별 실시간 `stale` 재계산은 후속 과제로 분리).
  - `reader.py`: `keepalive_interval_ms=250`, `/robot/safety/state` 에지 즉시 플러시(20 ms rate-limit, `main()` 루프 매 `spin_once` 직후 반영), 9토픽 바인딩 완료 후 DDS 폴링 30초 완화.
  - `store.py`: `now_ms < rx_mono` 역행 시 `stale = True` Fail-Closed.
  - `systemd/` 6유닛 E-코어 비중첩 분할(`16-17` / `18-19` / `20-22` / `23`), `ros2-reader` `Nice=-5`, `deploy_saebyeok_stack.sh --verify-units` 통과.
  - *(참고)* `adapters/saebyeok-safety` 및 `probes/saebyeok_heartbeat_rt.c`는 현재 독립 라이브러리·도구 단계이며, 실기 런타임 프로세스 배선은 후속 마일스톤에서 연결한다.

### P2-Lite + P3. 독립 Apache-2.0 크레이트 `saebyeok-safety` (`no_std`, 외부 의존성 0)
- **위치 결정**: 방식 A+(상류 `crates/daehan-*` 무충돌 + `Apache-2.0` 어댑터 재사용) 유지를 위해 `crates/` 밖 독립 크레이트(`adapters/saebyeok-safety` 또는 별도 워크스페이스 멤버)로 분리한다.
- **포함 (실용적 최소 구현, 거부 우선 정책)**:
  1. **유한 실수 SI 뉴타입 7종** (`NaN`/`±Inf`/서브노멀 거부, 부정형 비교 `!(x <= limit)`): `Meters`, `Radians`(wrap_pi), `MetersPerSec`, `RadiansPerSec`, `MetersPerSecSq`, `RadiansPerSecSq`, `TimestampMonoNs` + `CoordFrame` 열거형 + `Validated<Proposal>` 타입 상태(비공개 생성자).
  2. **P3 2축 도달 가능 지연 게이트** (`stem` Tier-0 차원 검증 완료):
     - $\Delta t = \max(0, t_{\text{now}} - t_{\text{obs}}) + \Delta t_{\text{infer}}$ (`v=null`/stale 시 $v_{\max}$ 대입, 미래·역행 스탬프 즉시 거부)
     - 병진(속도 포화): $t_{\text{acc}} = \min(\Delta t, \max(0, v_{\max} - |v|)/a_{\max})$, $d_{\text{trans}} = |v|\Delta t + \frac{1}{2}a_{\max}t_{\text{acc}}^2 + a_{\max}t_{\text{acc}}(\Delta t - t_{\text{acc}})$
     - 회전(각속도 포화): $t_\alpha = \min(\Delta t, \max(0, \omega_{\max} - |\omega|)/\alpha_{\max})$, $\theta_{\text{err}} = |\omega|\Delta t + \frac{1}{2}\alpha_{\max}t_\alpha^2 + \alpha_{\max}t_\alpha(\Delta t - t_\alpha)$
     - 유효 오차: $d_{\text{err,eff}} = d_{\text{trans}} + 2 L_{\text{ref}} \sin(\min(\theta_{\text{err}}, \pi)/2) > d_{\text{margin}}$ 또는 $\theta_{\text{err}} > \theta_{\text{margin}}$ 시 `stale_motion_uncertainty` Fail-Closed 거부.
  3. **기구학 · 닫힌형 제동거리 검증기 (거부 우선)**:
     - 범위 초과·단위 오입력은 클램프하지 않고 **거부** (명시적 미세 허용 오차 내에서만 차동구동 곡률 $\kappa=\omega/v$ 보존 포화 허용).
     - 닫힌형 제동 속도 상한: $v_{\text{safe}} = \max(0, -a_{\text{brake}}\Delta t + \sqrt{(a_{\text{brake}}\Delta t)^2 + 2 a_{\text{brake}} d_{\text{clear}}})$.
  4. **향후 발행 경계**: 제안이 제어기로 나갈 때는 `saebyeok-ros2-reader`(`Publishers==0`)와 분리된 전용 발행 프로세스 + SROS2 권한 + Landlock 외 UDP 차단(`PrivateNetwork`/seccomp) 필수.
- **명시적 제외 (L0/L2 영역)**: 다변수 QP-CBF 솔버, 7구간 S-Curve/저크 보간기, 역동역학 토크·$I^2 t$ 전류 적분기.

### P4. 3-상태 슈미트 트리거 열 · 전력 폐루프 조속기
- **채터링 방지**: 1 Hz EMA($\beta=0.25$) + $6^\circ\text{C}$ 데드밴드 + 비대칭 체류 시간(과열 진입 즉시, 복귀 15~30초 유지 후 1단계씩 복귀).
- **상태 전이**: `Nominal` ($M_{\text{cap}}=8..12$) → `WarmDerate` ($M_{\text{cap}}=2$, $C_{\text{cap}}=1$, $T_{\text{gpu}}\ge 78^\circ\text{C}$ 등) → `CriticalClamp` ($M_{\text{cap}}=1$, 비긴급 `503`, $T_{\text{gpu}}\ge 84^\circ\text{C}$ 또는 단자전압 $V_{\text{batt}}\le V_{\text{crit}}$).
- **Fail-Closed 센서 규칙**: 센서 읽기 실패·TTL 초과·고착(stuck) 감지 시 `CriticalClamp` 보수값 적용. 단일 중재기가 `min(spec_gate_M, thermal_M)` 채택.

### P1-Safe. 하트비트 결정론화 (Python 무할당 → 네이티브 정적 데몬)
- **Python 단계 (단기)**: 매 틱 메시지·소켓 재사용, 불필요한 `spin_once` 제거, `gc.collect() + gc.freeze()`만 적용 (`gc.disable()` + `mlockall` + 유닛 전체 `SCHED_FIFO`는 스레드 스택 RSS 폭발 및 GIL·fork 역효과로 금지). `--hz` 범위 `[1, 100]` 고정, 기본 `--transport ros2` Fail-Closed.
- **네이티브 단계 (중기)**: `fork`/HTTP/GC가 없는 ~150 LoC Rust/C11 정적 하트비트 데몬으로 분리 후, 단일 RT 스레드에만 `SCHED_FIFO`(우선순위 `10~40`), `LimitRTTIME`, `CPUSchedulingResetOnFork=yes`, `CapabilityBoundingSet=`(무권한) 적용. L1만 시스템 유닛으로 배치해 `oom_score_adj=-900` 실효화.

### P5-Lite. 고정 링버퍼 블랙박스 & Layer-A 결정론 SIL
- **메모리·디스크 안전**: 2.4 MiB 고정 RAM 링버퍼(5 Hz × 60 s = 300슬롯, 원본 이미지 0 B·SHA-256만 포함), 별도 쿼터·토큰 버킷·`IOSchedulingClass=idle` 비동기 덤프, `scrub_token_secrets` 적용(`0600`).
- **결정론 재생 분리**: Layer-A(녹화된 센서 스냅샷 + LLM 제안 JSON을 `saebyeok-safety`에 주입하는 100% 비트 결정론 `cargo test`)와 Layer-B(실모델 E3 통계 검증) 이원화.

---

## 3. 로보틱스 1급 검증 KPI (개정 오라클)

| 지표 | 합격 기준 | 검증 경로 |
|---|---|---|
| 하트비트 기상/수신 간격 | 1차: 최대 간격 `< 150 ms` (구독자 기준), 품질: `p99.99 < 2.0 ms` ($\ge 10^5$ 표본) | `saebyeok-ai-gate` + E3 실부하 |
| 추론 비상 취소(`CANCEL_EPOCH`) | 실모델 프리필 중 `< 50 ms` | `daehand` 실모델 E2/E3 |
| 안전 상태 전파 지연 (`/robot/safety/state`) | 에지 트리거 플러시 기준 `p99 < 100 ms` (상한 `250 ms`) | `saebyeok-ros2-reader` + `daehanctl` |
| AI 최대 부하 A/B 제어 코어 스케줄링 | 마감 초과 증가 `0`건, `cyclictest`/`runqlat` 증가 합의 예산 이내 | E3 실모델+edge 병행 |
| 장시간 연속 운전 (`8h+`, 30분 워밍업 후) | RSS 기울기 `< 0.5 MiB/h`, 미회수 VRAM `0 B`, OOM·워치독 리셋 `0`건 | E3 장기 안정성 시험 |
