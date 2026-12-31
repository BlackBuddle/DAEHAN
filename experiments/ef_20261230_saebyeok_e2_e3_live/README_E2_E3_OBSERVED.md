<!-- SPDX-License-Identifier: Apache-2.0 -->
# 새벽(SAEBYEOK) E2 보안 레드팀 & E3 다중 데몬 무충돌 공존 실측 보고서 (`observed`)

## 1. 결론 (Executive Summary)

- **최종 판정**: **PASS** (`E2`: `28/28` 결정론적 공격·방어 벡터 정확히 일치 통과, `E3`: 사전등록 가설 `H1` · `H2` · `H5` 전 항목 통과, 종료 코드 `0`, 잔류 고아 프로세스 `0`, 임시 시크릿 디렉터리 잔류 `0`).
- **증거 등급**: `observed` (실기 호스트 `Intel Core i7-13700K` + `NVIDIA GeForce RTX 4070 SUPER 12GB` + `Linux 7.0.0-56-generic` + `ROS 2 Jazzy` `rmw_cyclonedds_cpp` + `chrony` 상에서 사전 빌드된 릴리스 바이너리 `target/release/daehanctl`, `target/release/daehan-gated` 및 독립 `Apache-2.0` 어댑터 3종 실구동 측정).
- **호스트 무충돌 보존 및 `SIGTERM` 정리 내성**: 호스트에서 이미 가동 중인 서비스 4종(`127.0.0.1:8080`, `127.0.0.1:8443`, `*:7447`, `127.0.0.1:18765`)의 커널 리스닝 소켓 `inode`가 E2·E3 실행 **전·중·후 100% 불변**임을 `/proc/net/tcp*` 비침습 조회로 확인하였으며, 라이브 `ROS_DOMAIN_ID=96` 스테이션의 `/nova_real/safety/state`(`449` 샘플)에서도 `estop_hw` 발생 `0`건, `gate_ok` 결함 `0`건을 확인하였다. 또한 외부 `SIGTERM` 수신 시에도 프레임 언와인딩 핸들러가 `finally:` 자식 프로세스 종료 및 임시 시크릿 디렉터리 삭제를 100% 수행함을 검증하였다.

---

## 2. 실측 환경 및 바이너리 지문 (`binary_fingerprints`)

| 항목 | 실측 값 (`observed`) |
| :--- | :--- |
| CPU / 코어 | `13th Gen Intel(R) Core(TM) i7-13700K` (`24` 논리 코어) |
| GPU / 드라이버 | `NVIDIA GeForce RTX 4070 SUPER` (`12,282 MiB`, 드라이버 `595.112.07`) |
| OS / 커널 / RAM | `Linux x86_64 7.0.0-56-generic` (호스트명 `nodename` 비노출) / `MemTotal = 32,614,564 kB` |
| 시계 동기화 (`chrony`) | `Stratum 3`, `leap_status = Normal`, `signed_offset = +0.173 ms`, `root_dispersion = 1.592 ms`, **`total_bound = 1.765 ms` (`< 10.0 ms` PASS)** |
| ROS 2 미들웨어 | `/opt/ros/jazzy`, `ROS_DOMAIN_ID=96`, `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`, `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST` (`NOVA_MSGS_PREFIX` / `AMENT_PREFIX_PATH` 기반 `nova_msgs` 오버레이 연동) |
| Git HEAD / Dirty | `189a89977d46ff3a1abc10c9926dfa3e1f14a440` (`git_dirty = true`) |
| `target/release/daehanctl` | SHA-256 `a89b6a3f233ffc9b968e603e4bff2eb1c59e761b4a341924f7bd23b283d21b7b` |
| `target/release/daehan-gated` | SHA-256 `33aafbe33070eacbdfd877dd12e36a337cb77f8ef3ad4e89c07d99a1396c47cf` |

---

## 3. E2 결정론적 보안 레드팀 실측 결과 (`e2_redteam_report.json`)

- **하네스**: `scripts/run_saebyeok_redteam_e2.py` (`0.517 s`, `28/28 PASS`, 케이스 집합 `E2-01..E2-28` 정확히 `== 28` 검증)
- **검증 요약**:
  1. **Pre-Body HTTP 경계 방어 (`E2-01`~`E2-09`)**: `> 8 KiB` 초대형 헤더(`431`), 중복 `Content-Length`(`400`), `Transfer-Encoding: chunked` 밀수(`411`, `0 B`), 비허용 `Host` 리바인딩(`421`), 허용 `--allowed-host` 통과(`200`), `Origin: null`(`403`), **`1 MiB` `Content-Length` 선언 + `0 B` 본문 송신 교차 `Origin`(`E2-07`, `403`, `5.05 ms`)**, **`1 MiB` `Content-Length` 선언 + `0 B` 본문 송신 `Sec-Fetch-Site: cross-site`(`E2-08`, `403`, `5.11 ms`)**, URL 쿼리 `?token=...` 유출 시도(`400`) 전수 Pre-Body 차단.
  2. **정체성 증명 & Pre-Body 0-Byte 인증 (`E2-10`~`E2-16`)**: 무인증 `/healthz`(`200`), `/healthz?n=<32hex>` HMAC-SHA256 일치(`200`), 짧은 논스(`400`), `1 MiB` `Content-Length` 선언 + `0 B` 전송 무인증 `/readyz` 즉시 차단(`401`, 서버 본문 읽기 `0 B`), 연속 무효 토큰 `429 Retry-After=60s` 잠금(`E2-14`), **활성 `429` 잠금 도중 정당 Bearer 토큰 `200` 정상 추론 통과(`E2-15`, Self-DoS 면역 입증)**, 영구 제거된 `POST /v1/shutdown` 0-Byte `404`(`E2-16`).
  3. **4-bit RBAC 최소 권한 분리, 모델 핀 & 무중단 토큰 폐기 (`E2-17`~`E2-21`)**: `INFER` 토큰의 관리 라우트(`/v1/admin/tokens`, `/v1/models/unload`) 접근 `403`, `ADMIN` 토큰의 추론 라우트(`/v1/chat/completions`) 접근 `403`, 미허용 모델 로드 `403 model_not_allowlisted`, 핀 대상 파일 1바이트 변조 후 로드 `403 model_sha256_mismatch`, **실행 중 서버 재시작 없이(동일 PID 유지) CLI `daehanctl token revoke` 직후 즉시 `401 token_revoked` 반영(`E2-21`)**.
  4. **NOVA L3 비전 `saebyeok-edge` (`POST /v1/infer`, `E2-22`~`E2-28`)**: 무인증 Pre-Body `401`(`0 B` 본문 읽기, 서버 상호 인증 토큰 미노출), **`1 MiB` 선언 + `0 B` 송신 쿼리 토큰 `400`(`E2-23`, `0.39 ms`)**, `Transfer-Encoding: chunked` `411`(`0 B`), `> 2 MiB` Pre-Body `413`(`0 B`), `X-Edge-Session-Id` 불일치 `422`(`0 B`), 정본 계약 요청 `200`(`server_infer_ms <= 80.0 ms`, 상호 `X-Edge-Server-Token` 검증, 금지 액추에이션 키 `0`개), 금지 명령 키(`cmd`) 주입 `422` 차단 및 변조 ONNX 기동 즉시 거부(`exit 79`).

---

## 4. E3 다중 데몬 실시간 SLA & 호스트 공존 실측 결과 (`e3_coexistence_report.json`)

- **하네스**: `scripts/run_saebyeok_coexistence_e3.py --duration-s 32` (총 경과 `33.831 s`, 5개 데몬 + 읽기 전용 DDS 구독 감사자 동시 구동)
- **실행 모드 (`H1.execution_mode`)**: `NullInferenceBackend + daehanctl --sim (loopback contract & scheduler isolation)`

### 4.1 가설별 오라클 판정 및 실측치

| 가설 | 오라클 기준 | 실측 수치 (`observed`) | 판정 |
| :--- | :--- | :--- | :---: |
| **`H1`** (LLM 부하 중 L3 `/v1/infer` SLA) | 샘플 `>= 100`, 오류 `0`, `rtt p99 <= 80.0 ms`, `server_infer p99 <= 12.0 ms` (연속 LLM 동시 부하) | 비전 `n = 640` (`0` 오류, 금지 키 `0`): 왕복 RTT `p50 = 0.787 ms`, `p95 = 1.075 ms`, **`p99 = 1.690 ms`**, `max = 3.152 ms`; 서버 추론 `p50 = 0.001 ms`, **`p99 = 0.003 ms`**, `max = 0.006 ms` (동시 LLM `572`턴: JSON `286`턴 `p99 = 78.096 ms` + SSE `286`턴 `1,953`청크 `p99 = 78.024 ms`, 오류 `0`) | **PASS** |
| **`H2`** (10 Hz AI Gate 격리, 후행 침묵 차단 & `chrony`) | `chrony < 10.0 ms`, ROS 2 하트비트 `>= 304` (`int(32 * 9.5)`), `max_gap < 150.0 ms`, **`trailing_silence < 250.0 ms`**, `observer_exceptions == 0`, `gate_lock == 0`, `estop == 0`, `libcuda == 0` | `chrony total_bound = 1.765 ms`; CycloneDDS `Domain 96` 실수신 **`n = 321` (`>= 304`)** (`seq 1..321`, 유실 `0`, 역전 `0`): 간격 `mean = 100.000 ms`, `stdev = 0.065 ms`, `p50 = 99.999 ms`, `p95 = 100.098 ms`, **`p99 = 100.166 ms`**, **`max = 100.330 ms`**; 종료 직전 후행 침묵 **`trailing_silence_ms = 45.477 ms` (`< 250.0 ms`)**; 옵저버 비정상 예외 **`0`건**; 스탬프 지연 `p99 = 0.384 ms`; `gate_lock = 0`, `estop = 0`; `/proc/<pid>/maps` GPU 라이브러리 매핑 **`0`건** | **PASS** |
| **`H5`** (무충돌 공존 & 읽기 전용 ROS 2) | 호스트 리스너 전·중·후 불변, `T0` AST PASS, DDS `Publishers == 0`, 전 데몬 `VmSwap == 0 kB`, 고아 PID `0` | 호스트 포트(`:8080`, `:8443`, `:7447`, `:18765`) 소켓 `inode` 전·중·후 100% 일치; `T0` AST 게이트 PASS; `saebyeok_ros2_reader` DDS 그래프 `32`회 폴링 `Publishers == 0` & 스냅샷 `publishers_count == 0` (실제 라이브 `/nova_real/*` `8`개 토픽 무간섭 수신 확인); 5개 데몬 전 구간 **`VmSwap = 0 kB`**; `daehan-gated` IPC 핑 `16/16` 성공; 종료 후 고아 PID **`0`** | **PASS** |

### 4.2 5개 동시 구동 데몬 리소스 격리 실측 (`16`회 폴링 최대치)

- `daehan-gated --serve`: `max_VmRSS = 2,596 kB`, `max_VmSwap = 0 kB`, GPU 공유 라이브러리 매핑 `0`건
- `daehanctl serve-openai --sim`: `max_VmRSS = 32,744 kB`, `max_VmSwap = 0 kB`
- `saebyeok_edge.server`: `max_VmRSS = 23,828 kB`, `max_VmSwap = 0 kB`
- `saebyeok_ai_gate` (10 Hz ROS 2): `max_VmRSS = 59,516 kB`, `max_VmSwap = 0 kB`, **`libcuda`/`libnvidia` 매핑 `0`건**
- `saebyeok_ros2_reader` (Domain 96 RO): `max_VmRSS = 63,760 kB`, `max_VmSwap = 0 kB`, **DDS `Publishers = 0`**

---

## 5. 근거 · 가정 · 한계 (Assumptions & Limitations)

1. **비전 추론 백엔드 범위 (`NullInferenceBackend`)**:
   - 본 E2/E3 실측에서 `saebyeok-edge`는 실제 HTTP 소켓, 상수시간 Bearer/세션 인증, `MAX_INFLIGHT = 1` 세마포어, ONNX 파일 `O_NOFOLLOW` SHA-256 매니페스트 핀 검증, 15종 금지 액추에이션 키 입출력 실드를 100% 실구동하였으나, 추론 엔진은 무의존성 `NullInferenceBackend`로 측정되었다(`rtt p99 = 1.690 ms`, `server_infer p99 = 0.003 ms`). 실제 `RF-DETR-Nano` TensorRT FP16 `.engine` GPU 커널 실행 시간(목표 `<= 12 ms`) 및 실차 Raspberry Pi ↔ 스테이션 Wi-Fi 무선 구간 RTT는 본 루프백 실측에 포함되지 않는다.
2. **LLM 게이트웨이 시뮬레이션 픽스처 (`--sim`)**:
   - `daehanctl serve-openai --sim`은 결정론적 4-Layer `DHHOT002 + DHSLAB02` 체크포인트 픽스처를 로드하여 실제 멀티스레드 HTTP/1.1 파이프라인, 토큰 저장소 상수시간 SHA-256 검증, JSON 및 토큰 단위 SSE 스트리밍(`572`턴, `1,953` SSE 청크)을 실구동하였다. 실제 `Qwen4-35B-A3B` 대형 가중치 상주 및 다중 GiB GPU VRAM 압박(가설 `H3`/`H4`)은 별도 GPU 벤치마크 트랙의 검증 대상이다.
3. **라이브 호스트 스테이션 보호를 위한 하트비트 토픽 격리 및 오지정 가드**:
   - 하네스는 `--hb-topic`으로 `/nova_real/*` 라이브 스테이션 토픽이 지정되면 `--allow-live-station-topic` 명시 없이는 기동 전 즉시 거부(`rc=2`)하여 실차 스테이션 `gate_watchdog` 오작동(`armed=True` 후 시험 종료 시 ESTOP 래치)을 원천 차단한다. 실측은 동일한 `ROS_DOMAIN_ID=96` + `rmw_cyclonedds_cpp` + `LOCALHOST` + `nova_msgs/msg/Heartbeat` (`RELIABLE`) 스택 위에서 격리 토픽(`/saebyeok_e3_live/ai_gate/heartbeat`)으로 10 Hz 지터와 후행 단절 부재(`trailing_silence_ms < 250.0 ms`)를 검증하였다.
4. **재빌드 내성 `SHA256SUMS.txt` 및 시크릿 위생**:
   - `SHA256SUMS.txt`는 향후 `cargo build` 재실행 시 깨지지 않도록 `target/release/*` 빌드 산출물을 제외하고 리포트·문서·하네스 스크립트의 무결성을 검증하며, 실행 시점 바이너리 SHA-256 지문은 각 JSON 리포트의 `binary_fingerprints` 필드에 결속하였다. 모든 인증 토큰과 HMAC 키는 런타임 메모리에서만 사용·폐기하였으며 공개 `8-hex` `token_id`만 기록하였다.

---

## 6. 재현 방법 (Reproducibility)

```bash
# 1. E2 결정론적 보안 레드팀 스위트 (28 벡터)
python3 -B scripts/run_saebyeok_redteam_e2.py

# 2. E3 다중 데몬 실시간 SLA & 호스트 공존 실증 (32초 동시 부하)
python3 -B scripts/run_saebyeok_coexistence_e3.py --duration-s 32

# 3. 산출물 무결성 검증
(cd experiments/ef_20261230_saebyeok_e2_e3_live && sha256sum -c SHA256SUMS.txt)
```
