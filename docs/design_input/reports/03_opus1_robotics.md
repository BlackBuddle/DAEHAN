# 새벽(SAEBYEOK) 설계 입력 조사: Robotics · ROS 2 · Embedded · Physical AI

- 작성: 2026-12-30, Opus-1 (읽기 전용 조사)
- 증거 등급: 표시가 없으면 `E1`(파일 읽기)이다. 빌드·시험·실기 실행은 하지 않았다.
- "문서 주장"은 문서에 적힌 값이다. 직접 재현하지 않았다.
- 경로 약어: `NOVA` = `D:\벗 서버\팀방\files\work`, `AURAJI` = `D:\03_Project_Nova\Auraji-main`

## 1. 결론

1. **데스크톱의 자리는 NOVA에 이미 있다.** NOVA는 `daehan-4070s`(RTX 4070 SUPER 12GB)를 "L3 Edge GPU 서버"로 정했다. 역할은 비안전 추론 오프로딩뿐이다. 이름과 GPU가 이번 데스크톱과 같다. 같은 PC인지는 사용자 확인이 필요하다.
2. **그 자리는 아직 비어 있다.** `edge_server/app.py`에는 GPU 추론 코드가 없다. AI 채팅에도 LLM 연결 코드가 없다. 새벽이 이 두 곳을 채우면 된다.
3. **바로 끼울 수는 없다.** 로봇 쪽 클라이언트와 `edge_server`의 요청·응답 필드가 서로 다르다(4.1절). 새벽 구현 전에 계약을 하나로 정해야 한다.
4. **새벽은 로봇을 움직이면 안 된다.** 새벽은 인식 결과와 제안만 낸다. 주행·정지·승인은 NOVA가 맡는다.
5. **권장 구조:** ROS 없는 추론 코어 + 얇은 어댑터(NOVA Edge, LLM API, MCP, 읽기 전용 ROS 2).

## 2. 프로젝트 현황

| 프로젝트 | 목적 · 도메인 | 언어 · 프레임워크 | 최근 활동 | 새벽과의 관계 |
|---|---|---|---|---|
| `AURAJI` | RL 정책 검토 → 제안 → 재학습 루프, 관제 뷰어 | Python 3.12, MCP, JSON Schema, Rust(`naru/`, `ver2/`), Vite/TS | **활발** (git 12-29) | **직접**: LLM·MCP·스트림 소비자 |
| `NOVA` | 자율주행 로봇 본체·관제 (정본) | ROS 2 Jazzy, Python 3.12, C++17, Gazebo Harmonic, PlatformIO | **활발** (`main` 12-28) | **직접**: L3 Edge, AI 채팅 |
| `D:\벗 서버\Project_Nova` | NOVA 운영 문서·보고서·감사 | Markdown, PDF, PPT | **활발** (문서 12-29, git 12-12) | 사양 근거 |
| `D:\벗 서버\Sever-work` | NOVA 이전 작업본 | NOVA와 같음 | 정체 (git 12-14) | 쓰지 않는다 |
| `D:\03_Project_Nova\Project_Nova\beot` | 옛 Beot 휴대판과 작업 데이터 | 실행 파일, 데이터 | 보관 성격 (~12-17) | 없음 |
| `D:\03_Project_Nova\주간 보고` | 01~08주차 보고 | Markdown, HTML, PDF | 활발 (08주차 12-29) | 없음 |
| `D:\벗 서버\백업_공유` | 공유 백업 스크립트와 결과 | Python | 목록만 확인 | 없음 |
| `D:\Nova 교재` | NOVA 교재(본편 PDF 1,421쪽, 문서 주장)와 오프라인 학습 앱 | Python 생성기 + vanilla JS | 최근 (git 12-16, 인계 12-22) | 간접: 한국어 RAG 자료 |
| `Project_PRIMM` | STM32 수업 자료, `STM32_StepBench` | vanilla JS, Python 표준 라이브러리 | 최근 (12-17, 미니프로젝트 12-28) | 간접: 로컬 LLM 해설 |
| `Elevator_Twin_Project` (PRIMM 안) | 8층 엘리베이터 HIL 디지털 트윈 | C(STM32), Python(RPi 5 ×2), three.js | 최근 (12-28) | 선택: 비전·상태 요약 |
| `D:\01_Study\STM32_Source` | STM32 실습 | C, STM32CubeIDE HAL, FreeRTOS | 최근 (12-17) | 없음 |
| `D:\01_Study\ROS` | **ROS 코드 아님.** Ubuntu 듀얼 부팅, Orca Linux 이전 도구 | C#, PowerShell, sh | 최근 (12-22~23) | 간접: Linux 이전 절차 |
| `C:\Users\이용빈\nova_ws` | 빈 `out/base_bench`만 있음 | 없음 | 12-25 | 없음 |
| `C:\Users\이용빈\altro-cpp` | 외부 오픈소스 AltroCpp (궤적 최적화) | C++, CMake, Eigen | 비활성 (원본 2021-09) | 없음. GPL v2 이상 고지 있음 |
| `PycharmProjects\DeepRacer` | `.idea`만 있음 | 없음 | 비활성 (2025-05) | 없음 |

- **정본 주의:** NOVA 사본이 세 곳 이상이다. 새벽은 `NOVA`만 기준으로 삼는다.

## 3. 아키텍처와 통신 프로토콜

### 3.1 NOVA 계층

| 계층 | 장치 | 주기 · 예산 | 책임 |
|---|---|---|---|
| L1 | Arduino Uno R3 | 100 Hz, 명령 타임아웃 200 ms, 워치독 250 ms | 모터, 낙차 감지, 정지 |
| L2 | Raspberry Pi 5 | 25 Hz, p99 ≤ 18 ms, 정책 ONNX p99 ≤ 5 ms | 주행, 안전 게이트, 경량 추론 |
| **L3** | **`daehan-4070s`** | 응답 타임아웃 80 ms, 결과 수명 300 ms | **무거운 비전, 3D 점군, 대형 모델 (비안전)** |
| Sim/Trainer | `nova-testbed` | 해당 없음 | Gazebo, RL 학습 |

- 센서: RPLIDAR C1 10 Hz, RealSense D435 640×480 @ 15 FPS.
- 불변식: L3가 끊겨도 로봇은 L1 + L2만으로 주행하고 정지한다.
- 근거: `D:\벗 서버\Project_Nova\docs\_archive\자율완성계획_2026-12-23\00_NOVA_v2_불변_팩트시트.md`, `NOVA\nova_edge\config\edge_client.yaml`

### 3.2 ROS 2 패턴

- **속도 명령 발행자는 하나다.** `/cmd_vel`은 `nova_safety_gate`만 발행한다.
  - 원격: `/cmd_vel_control` (20 Hz, 우선순위 100)
  - Nav2: `/cmd_vel_nav_raw` → smoother → collision monitor → `/cmd_vel_nav` (우선순위 50)
  - RL: `/cmd_vel_raw_policy` (10 Hz) → safety shield → `/cmd_vel_policy`
- **안전 상태:** `/safety/state`, `/safety/estop_lock`, `/safety/link_lock`, `/safety/gate_lock` 등은 reliable + transient_local이다.
- **센서:** best_effort QoS를 쓴다.
- **메시지:** `vision_msgs` Detection2D/3DArray, `nova_msgs`(TrackedObjectArray, MissionState, LocalizationHealth 등).
- **SLAM:** 기본은 `slam_toolbox`다. `external_rtabmap`은 선택이고 RGB-D가 필요하다.
- **RMW:** 실물 링크는 `rmw_cyclonedds_cpp`가 필수다. Zenoh 브리지 경유 서비스가 CycloneDDS 6/6, Fast DDS 0/6이었다(문서 주장).
- 근거: `NOVA\docs\contracts\contract_db_v2.yaml`, `NOVA\docs\comm\rmw_paths.md`, `NOVA\nova_ops\launch\real_robot.launch.py:222,469`

### 3.3 통신 프로토콜 목록

| 구간 | 프로토콜 | 핵심 값 | 근거 |
|---|---|---|---|
| Pi 5 ↔ Uno | NOVA link v1, USB serial | 115200 8N1, sync `A5 5A`, payload ≤ 32, CRC-16 | `NOVA\firmware\uno_r4_nova_link\PROTOCOL.md` |
| 로봇 ↔ 관제국 | Zenoh (`zenoh-bridge-ros2dds`), TLS | 허용 목록 방식 | `NOVA\docs\comm\real_link_tls.md`, `NOVA\nova_comm\config` |
| 로봇 ↔ L3 (방식 A) | HTTPS `POST /v1/infer` | Bearer 또는 mTLS, 상향 1.2 Mbps | `NOVA\nova_edge\nova_edge\edge_client.py` |
| 로봇 ↔ L3 (방식 B) | 전용 Zenoh mTLS | RGB ≤ 5 Hz, depth ≤ 2 Hz, heartbeat 20 Hz | `NOVA\nova_comm\config\edge_gate_contract.yaml` |
| 브라우저 ↔ 게이트웨이 | HTTPS `/api/v1/*`, `/ws/bridge` | 조종권 lease TTL 2.0 s | `NOVA\docs\contracts\auraji_interop_v1.yaml` |
| 시각화 | Foxglove WebSocket v1 | loopback, 토픽 허용 목록 | `NOVA\nova_view\config\foxglove_whitelist.yaml` |
| 영상 | WebRTC WHEP (MediaMTX) | H.264 640×480@15, 대체 JPEG 5~10 fps | `NOVA\nova_video\nova_video\whep_pipeline.py` |
| 아우라지 스트림 | `auraji.stream/1` | 32바이트 little-endian 헤더 `<HBBBBHIIqq` | `AURAJI\contracts\stream\1\README.md` |
| 기록 | MCAP | Foxglove 스키마 | `AURAJI\pyproject.toml` |
| 에이전트 ↔ 아우라지 | MCP stdio | 도구 11개 | `AURAJI\README.md` |
| 엘리베이터 STM32 ↔ RPi 5 | UART 프레임 | 115200, `AA`…`55`, payload ≤ 12 | `Elevator_Twin_Project\edge_rpi\common\protocol.py`, `config.py` |
| 엘리베이터 RPi 5 ↔ 웹 | HTTP 8080, WS 8081, TCP 9001 | 생존 타임아웃 250 ms | 위와 같은 `config.py` |

### 3.4 아우라지

- 본체 `auraji/`에는 ROS·Gazebo·로봇 이름을 넣지 않는다. 작업 팩과는 `contracts/v1` JSON Schema로만 만난다.
- 에이전트 종류는 `script`, `claude`, `antigravity` 셋뿐이다. **로컬 LLM 어댑터는 없다**(`AURAJI\auraji\agent.py`).
- 성공 조건은 MCP로 낸 제안(nonce 일치)이다. 자유 문장은 성공이 아니다.
- NOVA 쪽 연결은 읽기 전용이다. 조종은 NOVA 게이트웨이로만 한다.

### 3.5 STM32 / PlatformIO

- 찾은 `.ioc` 50개(깊이 4 이내)는 모두 `STM32F411RETx`다.
- 실습은 GPIO부터 PID, FreeRTOS, 3층 엘리베이터까지 있다. 공용 드라이버는 `00_Common_Drivers`에 있다.
- `STM32_Source`에서는 `platformio.ini`를 못 찾았다(깊이 4 이내). PlatformIO는 NOVA의 Uno 펌웨어에서 확인했다.

## 4. 새벽 설계에 바로 영향을 주는 발견

### 4.1 L3 요청·응답 계약이 서로 다르다 (가장 중요)

두 코드를 직접 비교했다. 로봇의 `edge_protocol.py`가 만드는 요청은 `edge_server/app.py`의 검증을 통과할 수 없다.

| 항목 | 로봇 클라이언트 `nova_edge\nova_edge\edge_protocol.py` | 서버 `edge_server\app.py` |
|---|---|---|
| 요청 순번 | `frame_seq` | `seq` (없으면 거부) |
| 요청 시각 | `capture_stamp_s` (초) | `frame_stamp_ns` (나노초, 없으면 거부) |
| 응답 시각 | `capture_stamp_s` 필수 | `frame_stamp_ns` |
| 응답 식별 | `source_id`, `model_id` 필수 | 없음 |
| 추론 시간 | `server_infer_ms` | `server_ms` |
| 물체 이름 | `class_id` | `label` |
| 바닥 외곽 | `footprint` (3~16점) | `footprint_xy` (1점 이상) |
| 상자 | `bbox_px` 필수 | 없음 |

**권장:** 로봇 클라이언트 형식을 기준으로 삼는다. 로봇 쪽 검증이 더 엄격하고, 수신 거부 규칙도 거기에 있다. 최종 결정은 NOVA 담당과 한다.

### 4.2 운반 방식이 두 가지로 적혀 있다

- `edge_client.py`는 HTTPS를 쓴다. `edge_gate_contract.yaml`과 `compose.edge.yaml`은 전용 Zenoh mTLS를 전제로 한다.
- 컨테이너는 `internal: true` 네트워크이고 포트 공개 설정이 보이지 않는다. 이 구성 그대로는 HTTPS 요청을 밖에서 받기 어렵다.
- **권장:** 1차는 HTTPS 하나로 시작한다. 이미 클라이언트 코드가 있다. Zenoh는 어댑터로 나중에 더한다.

### 4.3 L3 추론과 연결부가 미완성이다

- `app.py`는 `backend_fn`이 없으면 요청을 거부한다. 합성 응답을 켜도 요청 안의 `synthetic_objects`만 돌려준다.
- `real_robot.launch.py:443-445`는 `edge_enabled`와 `use_sim_time`만 넘긴다. 감사 보고서는 이때 인증값이 없으면 노드가 계속 재시작한다고 적었다. 재현은 하지 않았다.
- `/edge/obstacles`를 읽는 costmap overlay를 불러오는 launch 코드는 찾지 못했다. 감사 보고서도 구독자 0개로 적었다.
- 그래서 새벽만 완성해도 로봇 주행에는 결과가 반영되지 않는다. NOVA 쪽 수정이 함께 필요하다.
- 감사 근거: `D:\벗 서버\Project_Nova\docs\03_검토_감사\2026-12-27_블라인드_전면검토\reports\T1_E3_네온1_자율주행RL.md:118-132`

### 4.4 AI 채팅의 연결 지점은 `_planner_fn`이다

- 위치: `NOVA\nova_gateway\nova_gateway\web\ai_bridge.py:404-434`
- 이 함수가 없으면 채팅은 로봇 상태만 조회한다.
- 반환 형식: `{"reply": 문자열, "propose": (도구, 인자)}` 또는 `{"read": (도구, 인자)}`
- `nova_*`, `scripts`, `deploy`, `docker`, `edge_server`의 코드·설정에서 `ollama`, `vllm`, `llama.cpp`, `whisper`는 0건이었다. Ollama(`127.0.0.1:11434`)는 설계 문서에만 있다.
- 시험 코드 밖에서 `GatewayAiService`를 만드는 곳도 찾지 못했다. 실제 기동 시 AI 채팅은 꺼져 있을 가능성이 높다.
- LLM 주소 규칙: loopback이 아니면 `https`만 허용하고, URL에 계정 정보를 넣을 수 없다(`nova_ai_gate\nova_ai_gate\approval_contract.py:212-228`).

### 4.5 라이선스 충돌

- 팩트시트는 L3 모델의 예로 `YOLO11-seg`를 든다. `edge_server`와 컨테이너는 Apache-2.0/MIT만 허용한다.
- Ultralytics YOLO11은 AGPL-3.0으로 배포된다(일반 지식, 이번에 원문 확인 안 함).
- **권장:** 이미 선정된 `rfdetr_nano`(Apache-2.0, 관제국 CPU 346.87 ms, 문서 주장)를 GPU 첫 후보로 측정한다. 근거: `NOVA\models\perception\MODEL_CARD.yaml`

## 5. 새벽이 지원할 인터페이스

### 5.1 필수 (P0)

| # | 인터페이스 | 요구 사항 | 이유 |
|---|---|---|---|
| 1 | **NOVA Edge 추론** `POST /v1/infer` | HTTPS, Bearer 또는 mTLS, 요청 ≤ 2 MiB, 응답 ≤ 1 MiB, 물체 ≤ 32, 좌표 ±10 m, 순번 증가, 모델 SHA-256 고정. 입력은 `jpeg`, `rgb8+zlib`, `mono8+zlib` | L3 자리의 본 임무 |
| 2 | **명령 필드 금지** | 응답에 `cmd`, `twist`, `goal`, `estop_reset`, `speed_override` 등을 넣지 않는다 | 넣으면 로봇이 결과를 버린다 |
| 3 | **지연 예산** | 왕복 80 ms(클라이언트 기본값) 안에 응답한다. 늦은 프레임은 쌓지 않고 버린다 | 결과 수명 300 ms |
| 4 | **로컬 LLM API** | OpenAI 호환 `/v1/chat/completions`, loopback 기본, 스트리밍 | NOVA·아우라지·교재 앱이 함께 쓴다 |
| 5 | **도구 호출 + JSON Schema 출력** | 형식이 틀리면 실패로 돌려준다 | `_planner_fn`과 아우라지 제안이 구조화 출력을 요구한다 |
| 6 | **GPU 스케줄러** | 비전 우선, LLM 후순위, 모델별 VRAM 상한 | 12 GB를 함께 쓴다 |
| 7 | **상태·지표** | `/healthz`, `/readyz`, 추론 시간, 큐 길이, VRAM, GPU 온도 | 로봇이 L2 전환을 판단한다 |
| 8 | **시각 동기** | `chrony`, 오프셋 ≤ 10 ms, 원본 촬영 시각 보존 | 어긋나면 결과가 거부된다 |
| 9 | **Linux 서비스** | systemd 자동 시작, 비 root, 읽기 전용 컨테이너, 오프라인 동작 | 기존 컨테이너 방침과 같다 |

### 5.2 권장 (P1)

- **MCP 클라이언트:** 아우라지 도구 11개를 로컬 LLM이 쓰게 한다. 아우라지에는 새 에이전트 종류가 필요하다.
- **VLM:** 저주기 장면 설명과 이벤트 해설에 쓴다. 장애물 회피 입력으로는 쓰지 않는다.
- **읽기 전용 ROS 2 어댑터:** 별도 프로세스로 둔다. Jazzy + CycloneDDS, 도메인과 namespace(`/nova_real`)는 설정값으로 받는다.
  - 읽을 토픽: `/safety/state`, `/link/state`, `/odom`, `/map`, `/scan`, `/detections`, `/view/image/compressed`
- **Ollama 호환 주소 `127.0.0.1:11434`:** NOVA UI 설계 문서의 제공자 ID `ollama`와 맞춘다.
- **MCAP 읽기:** 실기 없이 기록으로 비전 모델을 회귀 시험한다.
- **감사 로그:** 모델 해시, 순번, 도구 호출, 결과를 남긴다. 비밀값과 원본 영상은 남기지 않는다.

### 5.3 나중 (P2)

- Zenoh mTLS 어댑터, Foxglove WebSocket과 `auraji.stream/1` 소비, WHEP 영상 수신.
- 음성 입출력(STT/TTS). 조사 범위에서 현재 쓰는 곳을 찾지 못했다.
- 엘리베이터 트윈의 로비 혼잡도 비전. 지금은 RPi 5가 맡는다.
- 교재·STM32 자료의 한국어 RAG.

### 5.4 넣지 않을 기능

| 기능 | 이유 |
|---|---|
| `/cmd_vel` 발행, 목표 직접 전송 | `/cmd_vel` 발행자는 안전 게이트 하나다. Edge ACL도 거부한다 |
| E-Stop 해제, AI 제안 자가 승인 | 사람 승인이 필수다. 제안 TTL은 60 s다 |
| 100 Hz / 25 Hz 실시간 제어 루프 | L1과 L2의 일이다. 네트워크 너머에서 하면 안 된다 |
| `map→odom` 발행, 자체 SLAM·Nav2 | 소유자는 Pi 5다 |
| 조종 화면, 3D 관제 콘솔 | 아우라지와 NOVA 게이트웨이가 이미 있다 |
| RL 학습, Gazebo·Isaac Sim | `nova-testbed`의 일이다. 12 GB를 비전·LLM과 다툰다 |
| 펌웨어 빌드·플래시, STM32 도구 | 추론 런타임과 관계없다 |
| 비압축 RGB·PointCloud2 수신 | 점군 1건이 4.9 MB다. 상향 한도는 1.2 Mbps다 |
| Windows 전용 기능 (DirectML, 트레이, Junction) | Linux 전용 목표다 |
| 평문 원격 포트 | NOVA 계약이 금지한다 |

### 5.5 권장 배치

```text
Pi 5 (L2) ──HTTPS /v1/infer──▶ [NOVA Edge 어댑터] ─┐
NOVA 게이트웨이 (_planner_fn) ▶ [OpenAI 호환 API] ─┤
아우라지 MCP 서버 ◀──────────── [MCP 클라이언트] ──┼─ 새벽 코어
ROS 2 토픽 (읽기 전용) ───────▶ [ROS 2 어댑터] ────┘  (스케줄러 · 모델 · 지표)
```

- 코어에는 `rclpy`를 넣지 않는다. 그래야 ROS 버전과 Python 버전에 묶이지 않는다.
- 비전은 ONNX Runtime(CUDA)으로 시작한다. NOVA 모델이 이미 ONNX/TFLite다. TensorRT는 측정 후 정한다.
- LLM은 별도 프로세스로 둔다. LLM이 죽어도 비전은 계속 돌아야 한다.
- **주의:** NOVA 게이트웨이가 다른 PC에 있으면 LLM 주소는 loopback이 아니다. 이때는 HTTPS와 인증이 필요하다.

### 5.6 최소 합격 기준 제안

1. 로봇 클라이언트의 실제 요청 바이트로 `/v1/infer` 계약 시험을 통과한다.
2. LLM 생성 중에도 비전 p99가 80 ms 예산 안에 든다. 네트워크 시간을 포함한다.
3. 새벽을 강제 종료하면 로봇이 250 ms 안에 `L2_FALLBACK`으로 간다.
4. 금지 필드, 오래된 시각, 순번 역행, 해시 불일치를 모두 거부한다.

## 6. 결정이 필요한 것

1. `daehan-4070s`가 이번 새벽 데스크톱과 같은 PC인가?
2. `/v1/infer` 계약의 정본은 어느 쪽인가? (추천: 로봇 클라이언트 형식)
3. 1차 운반 방식은 무엇인가? (추천: HTTPS)
4. NOVA 저장소 수정은 누가 맡는가? 새벽만으로는 4.1절과 4.3절이 풀리지 않는다.

## 7. 확인한 것

- 대상 폴더의 구조, 최근 git 기록, 주요 README·인계·계약 문서.
- 4.1절 필드 불일치: 두 코드를 직접 읽고 비교했다.
- 4.3절 `backend_fn` 부재 시 거부, launch 인자: 코드에서 읽었다.
- 4.4절 `_planner_fn` 반환 형식과 로컬 LLM 검색 0건.
- 각 근거 경로는 해당 절에 적었다.

## 8. 확인하지 못한 것

- 실기 상태. `D:\벗 서버\Project_Nova\HANDOFF.md`의 Stage 1~3 통과, 시험 557개 통과 등은 문서 주장이다.
- RTX 4070 SUPER의 실제 추론 시간과 VRAM 사용량. 측정 기록을 찾지 못했다.
- `daehan-4070s`의 현재 OS, 드라이버, 네트워크 상태.
- BlackBuddle/DAEHAN 런타임의 구조. 이번 대상 폴더에서 그 소스는 찾지 못했다. `BlackBuddle`은 GitHub 소유자 이름(`BlackBuddle/Nobi` 등)으로만 나왔다. 이름 검색은 대소문자를 구분했다.
- `AURAJI\ver2`의 완성도, `D:\벗 서버\백업_공유`의 내용(목록만 봤다).
- 전수 조사이지만 모든 파일의 본문을 읽지는 않았다. 구조, 계약, 진입점, 통신 코드를 우선했다.

## 9. 막힌 점

- 진행을 막은 문제는 없다.
- 옛 Beot 작업 폴더 여러 개는 `git log`가 실패했다. 원문: `fatal: not a git repository: C:/Users/KCCISTC/Desktop/beot-portable-1.1.8/...`. `gitdir`이 다른 PC 경로를 가리킨다.
- `grep -P`가 로캘 문제로 실패했다(`supports only unibyte and UTF-8 locales`). 그래서 `package.xml` 설명문은 뽑지 못했다. 패키지 목록과 종류는 다른 방법으로 확인했다.
- 비밀 파일(`.env`, 키, 토큰, 인증서)과 팀방 서버 데이터 파일은 규칙대로 열지 않았다.
