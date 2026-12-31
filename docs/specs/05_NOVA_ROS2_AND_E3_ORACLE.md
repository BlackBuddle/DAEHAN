# `NOVA` L3 비전 · 10Hz 하트비트 · 읽기 전용 ROS 2 어댑터 & `E1/E2/E3` 연구 실증 오라클

> 작성: Carbon 워커 3 (`ROS2 & Verification Architect`, 2026-12-30)
> 기반 실측: 현 데스크톱(`/home/young/nova_station_v21`, `omx-digital-twin:8080`, `nova_gateway:8443`, `rmw_zenohd:7447`, `omx-mychew-pick:18765`)

---

## 1. 결론 (Executive Summary)

1. **`NOVA` L3 비전(`POST /v1/infer`) 계약 정본화**: 로컬 실가동 코드(`edge_protocol.py` vs `edge_server/app.py`) 8곳 불일치 확인 → **로봇 클라이언트(`edge_protocol.py` + `edge_client.py`) 와이어 포맷을 정본**으로 채택.
2. **포트 · 도메인 · RMW 무충돌 배치 (실측 기반)**:
   - `omx-digital-twin.service`: `127.0.0.1:8080` / `rmw_zenohd`: `*:7447` (`ROS_DOMAIN_ID=32`, `rmw_zenoh_cpp`)
   - `nova_gateway`: `127.0.0.1:8443` / `omx-mychew-pick`: `127.0.0.1:18765`
   - **새벽 확정 배정**: **LLM/OpenAI 게이트웨이 `127.0.0.1:18080`**, **L3 비전 서버 `<host>:8444` (TLS 1.3/mTLS + Bearer)**, **ROS 2 스테이션 `ROS_DOMAIN_ID=96` (`rmw_cyclonedds_cpp`, `LOCALHOST`)**.
3. **10 Hz `/ai_gate/heartbeat` 물리 프로세스 분리 및 `chrony` 강제**: 현 호스트 `systemd-timesyncd` 오프셋 `-33.918 ms` (지터 `14.237 ms`)로 `-50 ms` ESTOP 한계 직전. `libcuda.so` 미로드 순수 CPU 데몬(`saebyeok-ai-gate.service`) 분리 + `chrony` (`|offset| + root_dispersion < 10 ms`) `ExecStartPre` 하드 게이트 강제.
4. **읽기 전용 ROS 2 어댑터 4중 안전 잠금**: `T0` AST 정적 차단 + 런타임 `create_publisher` 예외/`os._exit(77)` + 단방향 `O_RDONLY` IPC + `ros2 node info` 발행 토픽 `0`개 오라클로 `/cmd_vel*` 발행 영구 봉쇄.
5. **라이선스 경계 분리**: `saebyeok-edge`, `saebyeok-ai-gate`, `saebyeok-ros2-reader`는 `DAEHAN` 크레이트를 링크하지 않는 **독립 `Apache-2.0` 프로세스(HTTP/UDS 분리)**로 유지해 `PolyForm-Noncommercial-1.0.0`과 `NOVA` 클린룸 스택의 라이선스 오염을 원천 차단.

---

## 2. `POST /v1/infer` 통일 계약 (요약)

- **엔드포인트**: `https://<host>:8444/v1/infer` (TLS 1.3/mTLS + `Authorization: Bearer` 상수시간 비교, 인증 전 본문 읽기 금지, 리다이렉트 거부)
- **요청 정본 필드**: `session_id`, `frame_seq` (`>=0`), `capture_stamp_s` (float 초), `encoding` (`jpeg`|`rgb8+zlib`|`mono8+zlib`), `width`, `height`, `source_width`, `source_height`, `rgb_b64`, `depth_matched` (+ 선택 `depth_stamp_s`, `depth_16uc1_zlib_b64`, `camera_fl_px`, `base_from_cam_se3`, `rtt_ms`, `pi_temp_c`). 바이트 상한: 클라이언트 `150,000 B`, 서버 하드캡 `2 MiB`.
- **응답 정본 필드**: `source_id` (`"saebyeok-l3-4070s"`), `session_id`, `seq` (`> last_seq`), `capture_stamp_s` (`abs(resp-req) <= 0.001s`), `model_id` (`"rfdetr_nano_trt_fp16"`), `model_sha256` (원본 ONNX SHA-256 핀), `server_infer_ms` (`<= 80.0`), `objects[]` (`class_id`, `confidence`, `footprint` 3..16점 `[-10,10]m`, `track_id`, `vx`, `vy`, `cov_xy`, `bbox_px` 정수 4개). 금지 명령 키 15종 절대 포함 금지, 응답 상한 `1 MiB`, `MAX_INFLIGHT = 1` (초과 시 즉시 `503 Retry-After: 0`).
- **GPU VRAM 3계층 우선순위 (`12,282 MiB` 실측)**:
  - **Tier 0 (절대 보호)**: `saebyeok-edge.service` (`RF-DETR-Nano` TRT FP16) — `768 MiB` 고정, CUDA 최고 우선순위 스트림(`-1`), 축출 불가.
  - **Tier 1 (탄력 회수)**: `saebyeokd.service` (LLM/VLM) — `6,656 MiB` 기본(`2,048~7,680 MiB`), `500 ms` 워치독 회수.
  - **Tier 2 (임대 전용)**: 외부 작업(`Auraji` RL, `omx-mychew-pick` YOLO, Gazebo) — `POST /v1/vram/lease` 승인 시 최대 `8,192 MiB` (`L3_ACTIVE` 중 `> 2,048 MiB` 요청 `409 Conflict`).

---

## 3. 10 Hz 하트비트 & 읽기 전용 ROS 2 어댑터

- **`saebyeok-ai-gate.service` (P4)**: `libcuda` 미로드, `CPUAffinity=0 2`, `Nice=-10`, `MemorySwapMax=0`. `saebyeokd` OOM/핫스왑 중에도 10 Hz `/nova_real/ai_gate/heartbeat` 유지(신규 플래닝만 `503`), `chronyc -c tracking` `< 10 ms` 강제.
- **`saebyeok-ros2-reader.service` (P5)**: `ROS_DOMAIN_ID=96`, `rmw_cyclonedds_cpp`, `LOCALHOST`. `/nova_real/*` 9개 토픽만 구독(`safety/state`, `link/state`, `mission/state`, `mission/events`, `nova/localization/health`, `nova/system_state`, `odom`, `perception/tracks`, `view/image/compressed`), `ReadOnlyNode` + `T0` AST 검사 + 단방향 `O_RDONLY` IPC + `ros2 node info` `Publishers == 0`.

---

## 4. `E1 / E2 / E3` 실증 오라클 (`i7-13700K` AVX2/AVX-VNNI + `RTX 4070 SUPER`)

- **비파괴 `ext4` 프로브**: 듀얼부팅 보호를 위해 raw 블록 디바이스(`/dev/nvme0n1p7`) 대신 `$XDG_CACHE_HOME/saebyeok/e3_odirect_probe.slab` (`fallocate 4 MiB`, `2 MiB` 정렬 `io_uring O_DIRECT`) 사용.
- **사전등록 5대 가설 (`experiments/ef_20261230_saebyeok_l3_runtime/`)**:
  - `H1`: LLM 부하 중 `/v1/infer` `p99 <= 80.0 ms` (`server_infer_ms p99 <= 12.0 ms`)
  - `H2`: 모델 스왑/OOM 중 `/ai_gate/heartbeat` `max_hb_gap_ms < 150 ms`, `gate_lock == 0`, `estop_latch == 0`
  - `H3`: P-코어 8스레드 고정 `2 MiB THP` + `AVX2/AVX-VNNI` `i32_diff == 0`, `f32_err <= 1e-5`
  - `H4`: `1.5 GiB` VRAM 스파이크 중 OOM `0`건 & Tier 0 무중단
  - `H5`: `omx`(`:8080`, `Domain 32`) + `nova_gateway`(`:8443`, `Domain 96`) + `saebyeok`(`:18080`, `:8444`, `Domain 96`) 교차 오염 `0`건, `VmSwap == 0 kB`
