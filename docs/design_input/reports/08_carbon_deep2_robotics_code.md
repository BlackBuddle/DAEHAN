# Carbon-Deep-2 정밀 코드 조사 보고서: ROS 2 · 로보틱스 · 임베디드 · 실기 연동 및 데스크톱 '새벽(SAEBYEOK)' 접점 설계

- **조사 일자**: 2026-12-30
- **조사 에이전트**: `Carbon-Deep-2` (완전 읽기 전용 줄단위 코드 포렌식)
- **목적**: 데스크톱(`Ubuntu 24.04 LTS`, `NVIDIA RTX 4070 SUPER 12GB`, `Intel i7-13700K`, `31GB RAM`) 환경에서 BlackBuddle/DAEHAN을 개조해 Linux 전용 로컬 AI 런타임 **'새벽(SAEBYEOK)'**을 리빌딩하기 위한 ROS 2·로보틱스·임베디드 실기 연동 코드 레벨 설계 입력 자료 확보
- **비밀 보호 준수**: `.env*`, `*secret*`, `*token*`, `*key*`, `*credential*`, `*.pem`, `id_rsa*`, `.mcp-auth*` 등 민감 파일 미열람(0건), 보고서 내 비밀값·토큰·이메일 기록 0건(`[REDACTED]` 및 환경변수명만 표기)

---

## 0. 결론 및 핵심 요약 (Executive Summary)

1. **6개 대상 폴더 실태 결론**:
   - 실제 ROS 2 Jazzy 로봇·관제 풀스택 코드는 **`D:\03_Project_Nova\Project_Nova\beot\data\Beot\Project_Nova`**(28개 ROS 2 패키지 본선 스냅샷)와 **`D:\벗 서버\Project_Nova\docs\_archive\자율완성계획_2026-12-23\_통합배리어초안\`**(v2.1 신규 `nova_ai_gate`, `edge_server`, `real_robot.launch.py`, `gate_watchdog`, `ai_bridge.py` 등) 및 배포 번들(`_배포번들/trained_policies_v2.1_full_course/`)에 집중되어 있다 (`E1`).
   - **`D:\01_Study\ROS`에는 ROS 2 패키지나 노드 코드가 단 1줄도 없다.** 해당 폴더는 Windows 데이터를 같은 데스크톱의 듀얼부팅 `Ubuntu 24.04 LTS`로 이관하고 `setup_ros2_jazzy.sh`를 생성하는 C#/Bash 도구 모음이다 (`D:\01_Study\ROS\HANDOFF.compact.md:1-29`, `D:\01_Study\ROS\UbuntuDualBootSetup\InstallerAssistant.cs:332-383`).
   - **`D:\01_Study\Project_PRIMM`**과 **`D:\01_Study\STM32_Source`**에는 `micro-ROS`, `rosserial`, `CAN/FDCAN`, `SPI` 실사용 코드가 **0건**이며, 대신 **CRC-8/CRC-16 프레임 기반 고속 UART(115.2~460.8 kbps, Circular DMA+IDLE)**, **I2C**, **TIM 엔코더/PWM 1kHz·20Hz 제어 루프**, **FreeRTOS(CMSIS_V2) 3-태스크 선점 구조**, **RPi TCP JSONL + 무의존성 RFC-6455 WebSocket 서버**가 구현되어 있다 (`E1`).
   - **`D:\Nova 교재\학습앱`**은 69개 장(0-1장~부록)으로 구성된 오프라인 바닐라 JS 학습 앱(`file://` 동작)으로, 실기 런타임 코드는 없으나 NOVA 검출기 후보 비교(`RF-DETR Nano` vs `EfficientDet-Lite0`) 및 아키텍처 교안을 담고 있다 (`D:\Nova 교재\학습앱\assets\app.js:1-160`, `D:\Nova 교재\학습앱\data\chapters\23.js:1`).
2. **브리지·제어 사슬 핵심 사실**:
   - **`rosbridge_suite`(`rosbridge_server` JSON WebSocket)는 전체 코드베이스 어디에서도 사용하지 않는다.** 대신 ① 로봇↔관제 PC 구간은 **`zenoh-bridge-ros2dds` TCP/mTLS(`:7447`)**로 DDS 멀티캐스트를 완전 격리(`ROS_DOMAIN_ID` 로봇 `95` ↔ 관제 `96`, `/nova_real/...` 네임스페이스 매핑)하고, ② 관제 백엔드↔웹 UI 구간은 **`foxglove_bridge`(`127.0.0.1:8765`, `foxglove.websocket.v1` 이진 CDR)** 읽기 전용 프록시(`WSS /ws/bridge`)와 인증된 **`nova_gateway`(`:8443`, REST `/api/v1/*` + `WSS /ws/command`)**로 이원화되어 있다.
   - **`/cmd_vel` 단독 발행자 불변식**: 로봇에서 `/cmd_vel`을 발행하는 유일한 노드는 50 Hz `nova_safety_gate`(`STEP_P99_BUDGET_MS = 18.0 ms`)뿐이다. 어떠한 외부 AI나 원격 명령도 `nova_ai_gate` → `nova_mission` → `Nav2`/`policy_node` → `twist_mux` → `nova_safety_gate` → `nova_base_hw`(`ros2_control` 100 Hz POSIX `termios` `115200 8N1` + `CRC-16/CCITT-FALSE`) → `Uno R3`(100 Hz 루프, 200 ms 타임아웃, 250 ms 하드웨어 WDT) 사슬을 우회할 수 없다.
3. **데스크톱 '새벽(SAEBYEOK)' 런타임이 결합해야 할 5대 정밀 접점**:
   - **접점 A (ROS 2 스테이션 도메인 합류)**: 데스크톱 Ubuntu에서 `ROS_DOMAIN_ID=96`, `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`, `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`로 기동하여 로컬 `zenoh-bridge-ros2dds` 클라이언트와 통신 (`D:\03_Project_Nova\Project_Nova\beot\data\Beot\Project_Nova\nova_comm\config\dds_registry.yaml:193-198`).
   - **접점 B (자연어→미션 변환 및 2단계 인간 승인 게이트)**: `nova_gateway/web/ai_bridge.py:345-431`의 `GatewayAiService(..., planner_fn=...)` 콜백 및 `nova_ai_gate`(`gate_core.py:120-395`, `tool_policy.py:32-44`)의 허용목록(4 `READ`, 5 `WRITE`, 무제한 `STOP`)에 새벽 LLM 에이전트를 연결해 `nova.mission/1` JSON DSL 제안을 생성 (`HMAC-SHA256` `binding_mac` + `map_sha256` + 60초 TTL + 운영자 승인 필수).
   - **접점 C (초치명 안전 결합 — 10 Hz `/ai_gate/heartbeat` 비차단 독립 데몬)**: `ai_profile:=true`로 기동된 로봇의 `gate_watchdog`(`gate_watchdog_logic.py:13-20`)은 `/ai_gate/heartbeat`가 **300 ms**만 끊기거나 시계가 `[-50 ms, +300 ms]`를 벗어나면 즉시 `/safety/gate_lock=True`를 발행하고, **450 ms** 시점에 `nova_safety_gate`가 **영구 ESTOP 래치**(인간 감독관 2단계 리셋 전 주행 불가) 및 진행 중 AI 미션 취소(`on_gate_ok_changed(False)`)를 건다. 따라서 새벽의 LLM/VLM 추론 프로세스와 `AIGateNode` 10 Hz 하트비트 발행 루프는 **반드시 별도 프로세스(또는 GIL 비차단 독립 데몬)로 분리**하고 `chrony` NTP 오차를 `< 10 ms`로 묶어야 한다.
   - **접점 D (Pi 5 → RTX 4070 SUPER L3 고속 비전 오프로딩)**: `edge_server/app.py:72-197`(`https://daehan-4070s.local:8443/v1/infer`, 스텁 `_default_backend` 교체 + 누락된 mTLS/Bearer 인증 보강 필수) 또는 전용 `edge_gate_contract.yaml:1-63`(Zenoh mTLS `/edge/rgb/compressed` + `/edge/depth/compressed` → `/edge/results`)에 TensorRT FP16 검출기(`<= 8 ms` 추론, 클라이언트 `80 ms` 타임아웃 / `150 ms` RTT 감속 임계 이내)를 탑재한다.
   - **접점 E (비동기 VLM 장면 이해 · NLOS 스냅샷 · 관제 오프로딩)**: VLM(수백 ms~2초)은 `80 ms` 동기 L3 루프에 절대 넣지 않고, 스테이션의 `/nova_real/view/image/compressed`(5~10 Hz JPEG) 및 `/api/v1/snapshots`를 비동기 구독하여 `nova_ai_gate` 제안/관제 브리핑/Season 2 NLOS(`d435_thumb_url`) 보조 판독으로 연결한다. `RTX 4070 SUPER 12GB VRAM`은 **OS/3D 관제 UI(`~1.0 GB`) + 상주 TensorRT L3 검출기(`~0.6 GB`) + 통합 7B~8B Q4_K_M VLM/LLM(`~6.5 GB`, KV Q8_0) + 여유 헤드룸(`>= 2.5~4.0 GB`)**으로 파티셔닝하고 STT/TTS는 `i7-13700K`(31GB RAM) CPU/INT8로 분리하는 것이 무스왑 실시간성을 보장하는 최적 설계다.

---

## 1. 6개 대상 폴더 전수 인벤토리 및 역할 매트릭스

| 번호 | 대상 경로 | 핵심 정체 및 기준 버전 | 주요 코드 자산 규모 | ROS 2 코드 유무 |
|---|---|---|---|---|
| 1 | `D:\벗 서버\Project_Nova` | NOVA v2.1 리더십·감사·정본 규격·챔피언 ONNX 번들 및 v2.1 통합 아카이브 저장소 (`Stage 1~8` 완료, `HANDOFF.md:1-44`) | `docs/_archive/자율완성계획_2026-12-23/` 내 `.py` 373개, `.cpp/.h` 49개 (`nova_ai_gate`, `edge_server`, `real_robot.launch.py`, `gate_watchdog`, `auraji_bridge` 포함) + `_배포번들/` 챔피언 ONNX (`1.81 MB` x 2) | **있음** (v2.1 증분·통합본) |
| 2 | `D:\03_Project_Nova\Project_Nova` | `beot/data/Beot/Project_Nova` 내 ROS 2 Jazzy 28개 패키지 본선 워크스페이스 (`main@1b9a84c`, `HANDOFF.compact.md:1-66`) + `beot/data/Beot/tasks/` 3개 드래프트 워크트리 | 28개 `package.xml`, 19개 `*.launch.py`, `nova_msgs`(20 msg/3 srv/2 action), `firmware/uno_r4_nova_link`, `nova_ui`(TypeScript), `PORT_MANIFEST.yaml`, `contract_db_v2.yaml` | **있음** (본선 풀스택) |
| 3 | `D:\01_Study\Project_PRIMM` | STM32 PRIMM 실습 벤치(`STM32_StepBench/serve.py`) + **8층 엘리베이터 디지털 트윈**(Dual-STM32F411RE + Dual-RPi + 웹 관제, `HANDOFF.md:1-289`) | STM32 C 펌웨어(`protocol.h`, `uart_link.c`, `motion_ctrl.c`, `supervisor_ctrl.c`) + RPi Python(`floor_vision.py`, `lobby_bridge.py`, `hub_app.py`, `ws_server.py`) | **없음** (순수 C HAL + Python TCP/WS/UART) |
| 4 | `D:\01_Study\ROS` | 데스크톱 Windows → 듀얼부팅 `Ubuntu 24.04 LTS` 전환(`UbuntuDualBootSetup`) 및 Orca/Claude 설정 리눅스 이관 도구(`OrcaLinuxMigration`, 총 22개 파일) | C# WinForms(`SystemInspector.cs`, `InstallerAssistant.cs` 내 `setup_ros2_jazzy.sh` 생성기) + Bash(`2_리눅스_가져오기.sh`) | **없음** (ROS 2 설치 스크립트 생성기만 존재) |
| 5 | `D:\01_Study\STM32_Source` | `STM32F411RE` (`Nucleo-F411RE`, 100 MHz) 교육·실습 70여 개 CubeIDE 프로젝트 (`Ver.Dawni/`, `Ver.pro/`, `LCD1602_Vertical_Demo/`) | 공통 드라이버(`00_Common_Drivers/{pid.c, lcd.c, Encoder.c, Encoder_RPM.c, Ultrasonic.c, dcm.c}`) + 안전 래치 PID(`59_`), FreeRTOS 3-태스크(`60_LCD_Delay_3`), 3층 엘리베이터(`61_`) | **없음** (`micro-ROS`/`CAN`/`SPI` 0건) |
| 6 | `D:\Nova 교재\학습앱` | 69개 장으로 구성된 NOVA 로보틱스 오프라인 웹 교재 앱 (`index.html`, `assets/app.js`, `data/chapters/*.js`, 총 125개 파일) | 브라우저 `localStorage` 기반 학습·퀴즈·플래시카드·미니랩 바닐라 JS (`file://` 실행) | **없음** (교재 내 개념·수치·예시만 수록) |

> **경계 명시**: `D:\벗 서버\Project_Nova\HANDOFF.md:6-7` 및 감사 문서(`A1_전략_규모_아키텍처.md:14-15`)에 언급된 외부 실작업 워크트리(`D:/벗 서버/팀방/files/work` `@6e8a0ac`, `D:/03_Project_Nova/Auraji-main` `@4699b41`, `D:/OrcaData/workspaces/work/ro-v21-*`)는 본 조사의 6개 허용 대상 경로 밖이므로 접근하지 않았다(§5 '확인하지 못한 것'에 구분 기재).

---

## 2. [항목 1] ROS 2 패키지·노드·토픽·서비스·액션·런치·QoS·DDS/Zenoh 전수 추적

> **경로 약어 표기**: 아래 표에서 `[B2]`는 `D:\03_Project_Nova\Project_Nova\beot\data\Beot\Project_Nova`, `[B1-ARC]`는 `D:\벗 서버\Project_Nova\docs\_archive\자율완성계획_2026-12-23\_통합배리어초안`, `[B1-AUR]`는 `D:\벗 서버\Project_Nova\docs\_archive\자율완성계획_2026-12-23\_아우라지보강초안`을 뜻하며, 각 항목에 전체 상대경로와 정확한 줄번호(`:줄번호`)를 명기한다.

### 2.1 ROS 2 전체 패키지 인벤토리 (본선 28개 + v2.1 신규 확인 2개)

| 패키지명 | 빌드 타입 | 계층/역할 | 핵심 의존성 및 근거 (`파일경로:줄번호`) |
|---|---|---|---|
| `nova_msgs` | `ament_cmake` | 전 계층 공통 인터페이스 (20 `msg`, 3 `srv`, 2 `action`) | `rosidl_default_generators`, `std_msgs`, `geometry_msgs`, `action_msgs` (`[B2]\nova_msgs\package.xml:4-23`, `[B2]\nova_msgs\CMakeLists.txt:11-38`) |
| `nova_base_hw` | `ament_cmake` | L1 `ros2_control` `SystemInterface` 하드웨어 플러그인 (`NovaBaseSystem`) | `hardware_interface`, `pluginlib`, `rclcpp_lifecycle`, `diff_drive_controller`, `imu_sensor_broadcaster` (`[B2]\nova_base_hw\package.xml:4-32`) |
| `nova_control` | `ament_python` | L2 IMU 필터, 궤도 오도메트리, `robot_localization` EKF(50 Hz) | `rclpy`, `robot_localization`, `sensor_msgs`, `nav_msgs` (`[B2]\nova_control\package.xml:4-20`) |
| `nova_safety` | `ament_python` | L2 `twist_mux` + 유일 `/cmd_vel` 발행자 `nova_safety_gate` + v2.1 `gate_watchdog` | `rclpy`, `twist_mux`, `nova_msgs`, `std_srvs` (`[B2]\nova_safety\package.xml:4-23`, `[B1-ARC]\nova_safety\nova_safety\gate_watchdog_node.py:1-169`) |
| `nova_comm` | `ament_cmake` | L2/관제 DDS 도메인 레지스트리, Zenoh Wi-Fi/Edge 게이트 설정, 하트비트/링크 워치독 | `rclcpp`, `rclpy`, `nova_msgs` (`[B2]\nova_comm\package.xml:4-35`) |
| `nova_health` | `ament_cmake` | L2 토픽 신선도 감시(`GenericSubscription`), 시스템 상태(`SystemState`), 윈도우 워치독 | `rclcpp`, `diagnostic_msgs`, `nova_msgs`, `yaml-cpp` (`[B2]\nova_health\package.xml:4-33`) |
| `nova_perception` | `ament_python` | L3 D435 RGB-D 구동, 20 ms 동기 검출(`detector`), 바닥 낙차(`low_obstacle_node`), 다중 객체 추적(`tracking`) | `realsense2_camera`, `depth_image_proc`, `vision_msgs`, `python3-opencv` (`[B2]\nova_perception\package.xml:4-31`) |
| `nova_localization` | `ament_python` | L3 위치추정 건강도 평가(`localization_health`: `READY`/`DEGRADED`/`LOST`) | `rclpy`, `tf2_msgs`, `nova_msgs` (`[B2]\nova_localization\package.xml:3-17`) |
| `nova_navigation_bt` | `ament_cmake` | L3 Nav2 BehaviorTree 커스텀 조건 플러그인(`CheckLocalizationHealth`) | `behaviortree_cpp`, `nav2_behavior_tree`, `nova_msgs` (`[B2]\nova_navigation_bt\package.xml:4-22`) |
| `nova_nav` | `ament_cmake` | L3 `slam_toolbox` + Nav2(MPPI/RPP/RotationShim/CollisionMonitor), `nav_ready`, `keepout_mask`, `traversability_gate` | `nav2_bringup`, `slam_toolbox`, `nav2_mppi_controller`, `nova_navigation_bt` (`[B2]\nova_nav\package.xml:4-47`) |
| `nova_exploration` | `ament_cmake` | L3 미지 영역 Frontier 자율 탐사 액션 서버(`nova_exploration`) | `rclcpp_action`, `nav2_msgs`, `slam_toolbox`, `tf2_ros` (`[B2]\nova_exploration\package.xml:4-33`) |
| `nova_rl` | `ament_python` | L3 ONNX 정책 추론(`policy_node`, `nova-obs/2` 계약) + TTC/LiDAR 안전 쉴드(`safety_shield_node`) | `rclpy`, `nav2_msgs`, `nova_safety`, `ros_gz_interfaces` (`[B2]\nova_rl\package.xml:4-30`, `[B1-ARC]\nova_rl\nova_rl\onnx_policy.py:1-299`) |
| `nova_mission` | `ament_python` | L4 미션 엔진(`nova.mission/1` DSL), 중재기(`Arbiter` `AR1..AR6/HR/MR`), 이벤트 재생 서버 | `rclpy`, `nova_msgs`, `nova_service`, `nav2_msgs`, `slam_toolbox` (`[B2]\nova_mission\package.xml:4-27`) |
| `nova_service` | `ament_python` | 관제 측 미션·안전·인지 이벤트 수집, `EventAck` 발행, 결손 구간 `ReplayEvents` 복구 | `rclpy`, `nova_msgs` (`[B2]\nova_service\package.xml:4-16`, `[B2]\nova_service\nova_service\node.py:34-55`) |
| `nova_gateway` | `ament_python` | 관제 HTTPS/WSS 게이트웨이(`:8443`), RBAC/2단계 승인/운전 리스, ROS 어댑터, 외부 UDP E-Stop 훅, AI 브리지 | `rclpy`, `nova_msgs`, `nova_service`, `rosidl_runtime_py` (`[B2]\nova_gateway\package.xml:4-21`, `[B1-ARC]\nova_gateway\nova_gateway\web\ai_bridge.py:1-478`) |
| `nova_view` | `ament_cmake` | 관제 시각화 릴레이(Costmap PNG 압축 + 160x120 경량 점군 `/view/points`) 및 Foxglove 허용목록 | `rclpy`, `sensor_msgs_py`, `nova_msgs` (`[B2]\nova_view\package.xml:4-28`) |
| `nova_video` | `ament_python` | OpenH264(`<=2.0 Mbps`, GOP 1s) → MediaMTX WebRTC WHEP 및 JPEG 폴백(`<=1.5 Mbps`), coturn HMAC-SHA1 자격증명 | `rclpy`, `sensor_msgs`, `std_msgs` (`[B2]\nova_video\package.xml:4-17`, `[B2]\nova_video\nova_video\whep_pipeline.py:1-139`) |
| `nova_ops` | `ament_python` | 실기 통합 런치(`ops.launch.py`, v2.1 `real_robot.launch.py`), MCAP 블랙박스 스냅샷 트리거, Pi 발열 모니터 | `rosbag2_storage_mcap`, `rosbag2_interfaces`, `diagnostic_msgs` (`[B2]\nova_ops\package.xml:4-25`, `[B1-ARC]\nova_ops\launch\real_robot.launch.py:1-499`) |
| `nova_extsensors` | `ament_cmake` | 외부 천장/고정 카메라 마커 검출(`marker_detector`), 외부 자세 융합(`pose_fuser`), 외부 위험 구역 스텁 | `cv_bridge`, `eigen`, `libopencv-dev`, `nova_msgs` (`[B2]\nova_extsensors\package.xml:3-25`) |
| `nova_description` | `ament_cmake` | 로봇 URDF/xacro 및 `robot_state_publisher` (`rsp.launch.py`) | `xacro`, `robot_state_publisher` (`[B2]\nova_description\package.xml:4-18`) |
| `nova_arm_description` | `ament_cmake` | 시뮬레이션용 매니퓰레이터 URDF/제어기 스포너 및 `FollowJointTrajectory` 테스트 | `gz_ros2_control`, `joint_trajectory_controller` (`[B2]\nova_arm_description\package.xml:4-28`) |
| `nova_behavior` | `ament_python` | 초기 시뮬 데모 행동 노드(`behavior.py` — 실기에서는 `nova_mission`으로 대체) | `rclpy`, `nav2_msgs`, `vision_msgs` (`[B2]\nova_behavior\package.xml:4-24`) |
| `nova_map_check` | `ament_cmake` | 지도 무결성 및 메타 검증 유틸리티 | `python3-yaml` (`[B2]\nova_map_check\package.xml:4-14`) |
| `nova_sim` / `nova_sim_plugins` / `nova_worlds` / `nova_assets` / `nova_scenario` | `ament_cmake` / `ament_python` | Gazebo Sim 브리지, 깊이 센서 노이즈 주입(`depth_noise`), 접촉 감지(`contact_monitor`), 가상 E-Stop, 시나리오 러너 | `ros_gz_sim`, `ros_gz_bridge`, `gz_sim_vendor` (`[B2]\nova_sim\package.xml:4-24`, `[B2]\nova_sim_plugins\package.xml:4-34`, `[B2]\nova_scenario\package.xml:4-29`) |
| `nova_ai_gate` *(v2.1)* | `ament_python` | **AI 명령 승인 게이트** (`AIGateNode`, 4 READ / 5 WRITE / STOP 정책, HMAC 바인딩, 10 Hz `/ai_gate/heartbeat`) | `[B1-ARC]\nova_ai_gate\nova_ai_gate\{tool_policy.py:1-139, gate_core.py:1-395, gate_node.py:1-146}` |
| `nova_edge` + `edge_server` *(v2.1)* | `ament_python` + FastAPI/HTTP | Pi 5 L3 오프로딩 브리지(`edge_bridge_node`, `edge_fallback_guard_node`) 및 데스크톱 GPU 서버(`edge_server/app.py`) | `[B1-ARC]\edge_server\app.py:1-198`, `[B1-ARC]\docker\edge\compose.edge.yaml:1-41`, `D:\벗 서버\Project_Nova\docs\03_검토_감사\2026-12-27_블라인드_전면검토\facts\A3_자율주행_인지_RL_L3.md:132-160` |

### 2.2 커스텀 인터페이스 (`nova_msgs`) 전수 명세

`[B2]\nova_msgs\CMakeLists.txt:11-38`에 정의된 총 **25개 인터페이스(20 `msg` + 3 `srv` + 2 `action`)**는 다음과 같다.

- **안전·링크·시스템 메시지 (9종)**:
  1. `SafetyState.msg` (`:1-11`): `stamp`, `estop_hw`, `stop_lock`, `link_ok`, `gate_ok`, `lidar_ok`, `sonar_ok`, `ground_ok`, `speed_cap_mps`, `active_cmd_source`, `reason`
  2. `ShieldEvent.msg` (`:1-6`): `stamp`, `proposed_twist`, `applied_twist`, `min_ttc_s`, `min_obstacle_dist_m`, `reason`
  3. `Heartbeat.msg` (`:1-3`): `stamp`, `uint32 seq`, `string source_id` (`/station/heartbeat` 및 `/ai_gate/heartbeat` 공용)
  4. `LinkState.msg` (`:1-8`): `OK=0`, `DEGRADED=1`, `LOST=2`, `state`, `state_since`, `missed_beats`, `cause`
  5. `LinkQuality.msg` (`:1-7`): `iface`, `bssid_hash`, `rssi_dbm`, `tx_bitrate_mbps`, `tx_retries`, `rtt_ms`
  6. `SerialLinkState.msg` (`:1-9`): `connected`, `proto_version`, `firmware_git_hash`, `reset_cause`, `tx_frames`, `rx_frames`, `crc_errors`, `timeouts`
  7. `MotorTelemetry.msg` (`:1-12`): `mcu_time_us`, `left_ticks`, `right_ticks`, `left_vel_rad_s`, `right_vel_rad_s`, `left_pwm_duty`, `right_pwm_duty`, `battery_voltage_v`, `status_flags`, `fault_code`, `crc_error_count`
  8. `SystemState.msg` (`:1-13`): `NORMAL=0`, `DEGRADED=1`, `MRM_OPERATING=2`, `MRM_SUCCEEDED=3`, `FAULT=4`, `compute_profile`, `cpu_percent`, `ram_used_mb`, `cpu_temp_c`, `throttled`, `summary`
  9. `ContactEvent.msg` (`:1-6`): 시뮬레이션 충돌 검증용 (`contact`, `body_a`, `body_b`, `normal_force`, `min_actor_distance_m`)
- **인지·위치·외부센서·시각화 메시지 (8종)**:
  10. `GroundRisk.msg` (`:1-10`): `SUPPORTED=0`, `HAZARD_CANDIDATE=1`, `UNKNOWN=2`, `front_state`, `rear_state`, `min_supported_range_m`, `nearest_dropoff_dist_m`, `valid_depth_coverage`, `detail`
  11. `TrackedObject.msg` (`:1-9`) & 12. `TrackedObjectArray.msg` (`:1-3`): `track_id`, `source_id`, `class_label`, `score`, `is_predicted`, `observation_age_s`, `pose`, `velocity`, `map_version_hash`
  13. `PerceptionEvent.msg` (`:1-8`): `event_id`, `event_type`(`person`|`unknown_object`|`door_open`|`dropoff`|`sensor_fault`), `severity`(`1..3`), `track_id`, `map_pose`, `confidence`, `snapshot_relpath`
  14. `LocalizationHealth.msg` (`:1-12`): `READY=0`, `DEGRADED=1`, `LOST=2`, `UNINITIALIZED=3`, `scan_match_score`, `cov_xy_trace`, `cov_yaw`, `odom_divergence_m`, `map_hash`, `detail`
  15. `ExternalPoseEnvelope.msg` (`:1-7`): `header`(원본 카메라 캡처 시각 강제, `frame_id="map"`), `source_id`, `session_id`, `seq`, `map_hash`, `calibration_hash`, `pose`
  16. `ExternalHazard.msg` (`:1-11`): `NOT_CONFIGURED=0..UNKNOWN_FAULT=4`, `zone_id`, `level`, `valid_until`, `reason`
  17. `CostmapMeta.msg` (`:1-7`): `layer`(`global`|`local`), `resolution`, `width`, `height`, `origin`, `map_hash`
- **미션·감사 메시지 (3종)**:
  18. `MissionState.msg` (`:1-17`): `robot_id`, `mission_id`, `mission_type`, `revision`, `status`(`idle`|`running`|`paused`|`success`|`failure`|`cancelled`), `phase`, `held_reasons[]`, `held_classes[]`, `is_protected`, `slot_request_id`, `lease_holder`, `owner`, `current_step`
  19. `MissionEvent.msg` (`:1-14`): 재부팅 간 단조 증가 `uint64 seq`, `stamp`, `mission_id`, `revision`, `node_path`, `type`, `severity`, `reason`, `requester_{user,role,kind}`, `data_json`
  20. `EventAck.msg` (`:1-3`): 관제 `nova_service` → 로봇 `nova_mission` 연속 수신 확인 (`robot_id`, `uint64 seq`)
- **서비스 (3종)**:
  1. `StartMission.srv` (`:1-19`): 요청(`spec_json`, `format="nova.mission/1"`, `requester_{user,role,kind,approver}`, `request_id`, `replace`, `seen_mission_id`, `seen_revision`, `spec_hash`, `expires_at`) → 응답(`status`=`accepted`|`pending`|`rejected`, `reason`, `rule`=`AR1..AR6|HR|MR|BAD|VAL`, `mission_id`, `request_id`)
  2. `MissionCommand.srv` (`:1-18`): `command`(`pause`, `resume`, `stop`, `set_route`, `reset`, `takeover`, `takeover_answer`, `lease_request`, `lease_release`, `stop_notice`, `grant_give`, `grant_revoke`, `re_save_map`), `seen_mission_id`, `seen_revision`, `payload_json` → `status`(`accepted`|`pending`|`rejected`|`noop`), `rule`
  3. `ReplayEvents.srv` (`:1-9`): `from_seq`, `max_count`(기본 200, 하드 캡 500) → `ok`, `first_seq`, `last_seq`, `truncated`, `MissionEvent[] events`
- **액션 (2종)**:
  1. `Explore.action` (`:1-22`): 목표(`map_name`, `max_runtime_s`, `max_distance_m`, `target_coverage_ratio`, `checkpoint_path`) → 결과(`success`, `finish_reason`, `area_m2`, `map_saved`) / 피드백(`state`, `area_m2`, `frontier_count`, `goals_sent`, `blacklisted_count`, `elapsed_s`)
  2. `Relocalize.action` (`:1-11`): 목표(`local_window_only`, `search_radius_m`, `timeout_s`) → 결과(`success`, `estimated_pose`, `match_score`, `message`) / 피드백(`stage`, `elapsed_s`)

### 2.3 핵심 ROS 2 노드별 Pub / Sub / Service / Action 및 QoS 전수 매트릭스

> **QoS 약어 정의**:
> - `SENSOR` = `qos_profile_sensor_data` / `rclcpp::SensorDataQoS()` (`BEST_EFFORT`, `VOLATILE`, depth 5)
> - `LATCHED` = `RELIABLE` + `TRANSIENT_LOCAL`, depth 1
> - `EVENTS200` = `RELIABLE` + `TRANSIENT_LOCAL`, depth 200
> - `REL(n)` = `RELIABLE` + `VOLATILE`, depth `n`
> - `BE(n)` = `BEST_EFFORT` + `VOLATILE`, depth `n`

| 노드명 (패키지) | 구독 토픽 (QoS) | 발행 토픽 (QoS · 주기) | 서비스 / 액션 서버·클라이언트 | 코드 근거 (`파일경로:줄번호`) |
|---|---|---|---|---|
| `NovaBaseSystem` (`nova_base_hw`) | `diff_drive_controller` 경유 `/cmd_vel` (`REL(5)`) | `/nova_base/telemetry` (`SENSOR`, 50 Hz), `/nova_base/serial_state` (`LATCHED`), `/range/front` (`SENSOR`, 8.3 Hz), `/range/rear` (`SENSOR`, 8.3 Hz), `/safety/estop_hw` (`LATCHED`, 10 Hz+변화 시), `/wheel/odom` (50 Hz), `/imu/data_raw` (100 Hz) | 서버: `/nova_base/reset_fault` (`Trigger`), `/nova_base/software_estop` (`Trigger`) | `[B2]\nova_base_hw\src\nova_base_system.cpp:162-196`, `[B1-ARC]\nova_base_hw\src\nova_base_system.cpp:162-227` |
| `imu_filter_node` (`nova_control`) | `/imu/data_raw` (`SENSOR`) | `/imu/data` (`SENSOR`) | 없음 | `[B2]\nova_control\nova_control\imu_filter_node.py:18-25` |
| `ekf_node` (`robot_localization`) | `/wheel/odom`, `/imu/data` (`vyaw`만 융합, `two_d_mode: true`) | `/odom` (50 Hz), TF `odom -> base_footprint` | 표준 `robot_localization` 서비스 | `[B2]\nova_control\launch\control.launch.py:33-37`, `[B2]\nova_control\config\ekf.yaml:5-31` |
| `twist_mux` (`twist_mux`) | `/cmd_vel_control` (우선순위 100), `/cmd_vel_nav` (50), `/cmd_vel_policy` (40); 잠금(우선순위 255): `/safety/estop_lock`, `/safety/link_lock`, `/safety/gate_lock`, `/arm/lock` (모두 타임아웃 0.5 s) | `/cmd_vel_mux` (`REL(5)`) | 없음 | `[B2]\nova_safety\launch\safety.launch.py:20-22`, `[B2]\nova_safety\config\twist_mux.yaml:6-38` |
| `nova_safety_gate` (`nova_safety`) | `/cmd_vel_mux` (`REL(5)`), 소스 감시(`/cmd_vel_control`, `/cmd_vel_nav`, `/cmd_vel_policy`), `/scan` (`SENSOR`), `/range/front`·`/range/rear` (`SENSOR`), `/perception/ground_risk` (`REL(5)`), `/safety/estop_hw` (`LATCHED`), `/safety/link_lock` (`LATCHED`), `/safety/gate_lock` (`LATCHED`), v2.1 `/speed_limit`·`/edge/speed_limit` | **`/cmd_vel`** (`REL(5)`, **50 Hz 유일 발행자**), `/safety/state` (`LATCHED`, 10 Hz+변화 시), `/safety/estop_lock` (`LATCHED`, 10 Hz+변화 시) | 서버: `/safety/stop` (`Trigger`), `/safety/estop_reset` (`Trigger`) | `[B2]\nova_safety\nova_safety\safety_gate_node.py:30-81`, `[B1-ARC]\nova_safety\nova_safety\safety_gate_node.py:51,126-168` |
| `gate_watchdog` (`nova_safety`, v2.1) | `/ai_gate/heartbeat` (`REL(5)`) | `/safety/gate_lock` (`LATCHED`, 10 Hz+변화 시, 50 ms `STEADY_TIME` 평가) | 없음 | `[B1-ARC]\nova_safety\nova_safety\gate_watchdog_node.py:114-146` |
| `heartbeat_node` (`nova_comm`) | 없음 (`steady_clock` 타이머) | `/station/heartbeat` (`BE(1)`, 10 Hz) | 없음 | `[B2]\nova_comm\src\heartbeat_node.cpp:24-33` |
| `link_watchdog_node` (`nova_comm`) | `/heartbeat` (Zenoh 매핑 수신, `BE(10)`) | `/safety/link_lock` (`LATCHED`, 10 Hz+변화 시), `/link/state` (`LATCHED`, 1 Hz+변화 시) | 없음 | `[B2]\nova_comm\src\link_watchdog_node.cpp:47-66` |
| `link_monitor` (`nova_comm`) | Linux 무선 인터페이스 `/proc/net/wireless` / `iw` | `/link/quality` (`BE(5)`) | 없음 | `[B2]\nova_comm\nova_comm\link_monitor.py:50-58` |
| `topic_state_monitor` (`nova_health`) | 설정된 감시 토픽 목록 (`GenericSubscription`, `BE(5)`), `/safety/state` (`LATCHED`) | `/diagnostics_agg` (`REL(10)`, 1 Hz+변화 시), `/nova/system_state` (`REL(10)`, 1 Hz+변화 시) | 없음 | `[B2]\nova_health\src\topic_state_monitor_node.cpp:79-127` |
| `detector` (`nova_perception`) | `/rgbd_camera/camera_info` (`SENSOR`), `/rgbd_camera/depth_image` (`SENSOR`), `/rgbd_camera/image` (`SENSOR`) (`sync_slop_ms: 20.0`) | `/perception/detections_2d` (`REL(10)`), `/detections` (`Detection3DArray`, `REL(10)`) | 없음 | `[B2]\nova_perception\nova_perception\detector_node.py:41-63`, `[B2]\nova_perception\config\cp_pi.yaml:6-9` |
| `low_obstacle_node` (`nova_perception`) | `/rgbd_camera/points` (`SENSOR`) | `/perception/low_obstacles` (`SENSOR`), `/perception/ground_risk` (`REL(5)`) | 없음 | `[B2]\nova_perception\nova_perception\low_obstacle_node.py:67-80` |
| `tracking` (`nova_perception`) | `/detections` (`REL(10)`) | `/perception/tracks` (`TrackedObjectArray`, `REL(10)`) | 없음 | `[B2]\nova_perception\nova_perception\tracking_node.py:31-45` |
| `localization_health` (`nova_localization`) | 추정 자세 토픽, `/odom` (`SENSOR`), `/scan` (`SENSOR`), `/tf` (`SENSOR`) | `/nova/localization/health` (`TRANSIENT_LOCAL`, depth 1) | 없음 | `[B2]\nova_localization\nova_localization\health_node.py:29-50` |
| `nav_ready` / `keepout_mask` / `traversability_gate` (`nova_nav`) | `/map`, `/nova/localization/health`, `/perception/ground_risk`, `/perception/low_obstacles`, `/range/front`, `/range/rear` | `/nova/nav/ready` (`TRANSIENT_LOCAL`), keepout 필터 마스크·정보, `/nova/nav/traversability_points` (`SENSOR`), `/initialpose` (`REL(10)`) | 액션 클라이언트: `/navigate_to_pose`; 서비스 클라이언트: Nav2 lifecycle manager `is_active`/`manage_nodes` | `[B2]\nova_nav\scripts\nav_ready.py:27-53`, `[B2]\nova_nav\scripts\keepout_mask.py:25-34`, `[B2]\nova_nav\scripts\traversability_gate.py:49-61` |
| `nova_exploration` (`nova_exploration`) | `/map` (`LATCHED`), costmap, `/perception/ground_risk` (`REL(10)`), `/nova/localization/health` (`LATCHED`) | `/diagnostics` (`REL(10)`), `/nova/exploration/frontiers` (`SENSOR`) | **액션 서버**: `/nova/exploration/explore` (`Explore`); 클라이언트: `/navigate_to_pose`, `/slam_toolbox/save_map` | `[B2]\nova_exploration\src\exploration_node.cpp:88-138` |
| `policy_node` (`nova_rl`) | `/scan` (`SENSOR`), `/rgbd_camera/depth_image` (`SENSOR`), `/detections` (`REL(10)`), `/goal_point` (`REL(10)`), `/rl/status` (`REL(10)`), `/safety/state` (`LATCHED`) | `/cmd_vel_raw_policy` (`BE(1)`) | 액션 클라이언트: `navigate_to_pose` (폴백) | `[B2]\nova_rl\nova_rl\policy_node.py:40-80`, `[B2]\nova_rl\nova_rl\env.py:174-181` |
| `safety_shield_node` (`nova_rl`) | `/scan` (`SENSOR`), `/cmd_vel_raw_policy` (`BE(1)`) | `/cmd_vel_policy` (`REL(5)`), `/rl/shield_event` (`REL(10)`), `/rl/status` (`REL(10)`) | 없음 | `[B2]\nova_rl\nova_rl\safety_shield_node.py:34-100` |
| `mission` (`nova_mission`) | `/safety/state` (`LATCHED`), `/link/state` (`LATCHED`), `/battery_state` (`REL(10)`), `/mission/events/ack` (`REL(10)`), `/odom` (`REL(10)`), 카메라 `Image` (`SENSOR`) | `/mission/state` (`LATCHED`, 1 Hz+변화 시), `/mission/events` (`EVENTS200`), 모션 락 토픽 (`LATCHED`) | **서비스 서버**: `/mission/start` (`StartMission`), `/mission/command` (`MissionCommand`), `/mission/events/replay` (`ReplayEvents`); 클라이언트: `navigate_to_pose`, `/nova/exploration/explore`, `/slam_toolbox/save_map` | `[B2]\nova_mission\nova_mission\node.py:39-78`, `[B2]\nova_mission\nova_mission\ros_ports.py:46-196` |
| `service` (`nova_service`, 관제 측) | `/mission/events` (`EVENTS200`), `/safety/state` (`LATCHED`), `/perception/events` (`REL(10)`) | `/mission/events/ack` (`REL(10)`) | 클라이언트: `/mission/events/replay` (`ReplayEvents`) | `[B2]\nova_service\nova_service\node.py:24-55` |
| `RosAdapter` (`nova_gateway`, 관제 측) | `/nova_real` 네임스페이스 아래 `/link/state`, `/safety/state`, `/mission/state`, `/nova/localization/health`, `/nova_base/serial_state` (`LATCHED`), `/nova/system_state`, `/battery_state` (`REL(1)`), `/link/quality`, `/odom`, `/nova_base/telemetry` (`BE(1)`) | `/nova_real/cmd_vel_control` (`BE(1)`, 20 Hz 수동조종), `/nova_real/initialpose` (`REL(1)`) | 클라이언트: `/nova_real/safety/stop`, `/safety/estop_reset`, `/nova_base/reset_fault`, `/mission/start`, `/mission/command` | `[B2]\nova_gateway\nova_gateway\ros_adapter.py:91-118,276-382` |
| `nova_view_relay` (`nova_view`) | `/global_costmap/costmap`, `/local_costmap/costmap` (`RELIABLE`+`TRANSIENT_LOCAL`), `/rgbd_camera/points` (`SENSOR`) | `/view/costmap/global/compressed` (`REL(1)` PNG), `/view/costmap/local/compressed` (`REL(1)` PNG), `/view/costmap/meta` (`REL(1)`), `/view/points` (`SENSOR`, 160x120 경량 점군) | 없음 | `[B2]\nova_view\nova_view\relay.py:27-66` |
| `blackbox_trigger` & `thermal_monitor` (`nova_ops`) | `/diagnostics` (`REL(10)`), `/safety/state` (`REL(10)`) | `/diagnostics` (`REL(10)`) | 클라이언트: `/rosbag2_recorder/snapshot` (`rosbag2_interfaces/srv/Snapshot`) | `[B2]\nova_ops\nova_ops\blackbox.py:392-405`, `[B2]\nova_ops\nova_ops\thermal.py:70-77` |
| `ai_gate` (`nova_ai_gate`, v2.1) | `/safety/gate_lock` (`LATCHED`) | **`/ai_gate/heartbeat`** (`REL(5)`, **10 Hz** `timer_period=0.1s`, `source_id="ai_gate"`) | 인프로세스 `GateCore` API (`execute_read`, `propose_write`, `approve_proposal`, `execute_proposal`, `execute_stop`) → `nova_mission` / `/safety/stop` 포트 호출 | `[B1-ARC]\nova_ai_gate\nova_ai_gate\gate_node.py:84-136`, `[B1-ARC]\nova_ai_gate\nova_ai_gate\gate_core.py:120-395` |

### 2.4 런치(`*.launch.py`) 계층 구조 (본선 19개 + v2.1 실차 마스터 런치 1개)

1. **v2.1 실차 마스터 통합 런치 (`[B1-ARC]\nova_ops\launch\real_robot.launch.py:1-499`)**:
   - 단일 진입점으로 실차 전체 스택을 기동하며 `lidar_driver`(`sllidar_ros2` vs `rplidar_ros`), `enable_camera`(`d435.launch.py`), `enable_slam`, `enable_nav`, `enable_mission`, `enable_edge`(`nova_edge`), `ai_profile`(`ai_gate_required` 강제 연동), `zenoh_config` 인자를 조합한다 (`:115-245`).
   - `nova_base_hw`(`base.launch.py`) → `nova_control`(`control.launch.py`) → `nova_safety`(`safety.launch.py` + `gate_watchdog`) → `nova_health`(`health.launch.py`) → `nova_ops`(`ops.launch.py`) → 선택적 `d435.launch.py` / `nav.launch.py` / `exploration.launch.py` / `nova_mission` / `nova_edge` 순으로 조립한다 (`:260-485`).
2. **본선 19개 서브 런치 (`[B2]` 기준)**:
   - 하드웨어·제어·안전: `nova_description/launch/rsp.launch.py:1-26`, `nova_base_hw/launch/base.launch.py:1-56`, `nova_control/launch/control.launch.py:1-39`, `nova_safety/launch/safety.launch.py:1-28`, `nova_health/launch/health.launch.py:1-22`, `nova_ops/launch/ops.launch.py:1-76`
   - 통신·브리지: `nova_comm/launch/hil_pi.launch.py:1-112`, `nova_comm/launch/sim_link.launch.py:1-105`
   - 인지·주행·탐사·시각화: `nova_perception/launch/d435.launch.py:1-60`, `nova_nav/launch/nav.launch.py:1-125`, `nova_nav/launch/chain_sim.launch.py:1-42`, `nova_exploration/launch/exploration.launch.py:1-35`, `nova_view/launch/view.launch.py:1-18`
   - 시뮬·강화학습·데모: `nova_sim/launch/sim.launch.py:1-112`, `nova_sim_plugins/launch/sim2.launch.py:1-56`, `nova_rl/launch/rl_sim.launch.py:1-32`, `nova_scenario/launch/scenario.launch.py:1-28`, `nova_arm_description/launch/arm_sim.launch.py:1-44`, `nova_behavior/launch/demo.launch.py:1-34`

### 2.5 DDS 도메인 레지스트리, RMW 로컬 격리 및 Zenoh mTLS 게이트

1. **`ROS_DOMAIN_ID` 엄격 분리 (`[B2]\nova_comm\config\dds_registry.yaml:30-245`)**:
   - `Domain 0`: **사용 금지(`reserved_forbidden`)** — 외부 미설정 ROS 2 노드와의 우발적 토픽 오염 방지 (`:32-36`).
   - 개발자·CI 대역: 개인 개발 `11~29`, CI 병렬 샤드 `30~59`, 시뮬 브리지 테스트 `57`(로봇 시뮬) ↔ `67`(관제 시뮬) (`:40-175,219-230`).
   - **실기 운영 대역**:
     - `hil` (HIL 벤치): `ROS_DOMAIN_ID = 94` (`:181-186`)
     - **`real_robot_1` (실차 Pi 5 온보드)**: **`ROS_DOMAIN_ID = 95`** (`:187-192`)
     - **`station_prod` (데스크톱 관제 PC / 새벽 런타임 위치)**: **`ROS_DOMAIN_ID = 96`** (`:193-198`)
2. **Wi-Fi DDS 멀티캐스트 원천 차단 (이중 방어)**:
   - FastDDS 프로파일(`[B2]\nova_comm\config\fastdds_robot.xml:15-31`): `useBuiltinTransports=false` 후 `UDPv4` 인터페이스 화이트리스트에 `127.0.0.1`(`lo`)과 유선 `eth0`만 등록하여 `wlan0`로 RTPS Discovery 패킷이 나가는 것을 차단한다.
   - v2.1 표준 RMW(`D:\벗 서버\Project_Nova\docs\03_검토_감사\2026-12-27_블라인드_전면검토\facts\A4_통신_관제_보안_Auraji.md:24-27`): `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp` 및 `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`를 강제하여 호스트 내부 루프백에서만 DDS가 동작한다.
3. **로봇 ↔ 관제 Zenoh Wi-Fi 게이트 (`[B2]\nova_comm\config\wifi_gate_real.json5:1-110`, `wifi_gate_contract.yaml:1-119`)**:
   - 포트 및 보안: `PORT_MANIFEST.yaml:12-22` 및 `wifi_gate_real.json5:107-109`에 따라 **`tls/<station_ip>:7447`** 단일 TCP/mTLS 터널만 사용한다.
   - 네임스페이스 격리: 로봇 로컬 토픽 `/...`는 관제 스테이션(`Domain 96`)에서 모두 **`/nova_real/...`** 프리픽스로 매핑된다 (`wifi_gate_real.json5:9`).
   - 허용목록(`allow`) 외 전 토픽 차단 및 송신 주파수 캡(`pub_max_frequencies`, `wifi_gate_contract.yaml:50-95`):
     - 로봇 → 관제: `/scan`(`5 Hz`), `/odom`(`10 Hz`), `/imu/data`(`20 Hz`), `/range/front`·`/range/rear`(`5 Hz`), `/safety/state`(`2 Hz`), `/link/state`(`2 Hz`), `/link/quality`(`1 Hz`), `/nova/system_state`(`1 Hz`), `/nova/localization/health`(`2 Hz`), `/mission/state`(`2 Hz`), `/mission/events`(무제한, `EVENTS200`), `/view/image/compressed`(`10 Hz`), `/view/costmap/*/compressed`(`1 Hz`), `/view/points`(`2 Hz`), `/map`(`0.2 Hz`), `/tf`·`/tf_static`·`/camera/color/h264`(주파수 캡 미적용 — 브리지 드롭 시 TF 보간 깨짐 및 H.264 P-프레임 손상 방지, `:55-60,72-74`).
     - 관제 → 로봇: `/station/heartbeat` → `/heartbeat`(10 Hz `express: true`), `/cmd_vel_control`(20 Hz `express: true`), `/initialpose`, `/mission/events/ack`, 서비스(`/safety/stop`, `/safety/estop_reset`, `/nova_base/reset_fault`, `/mission/start`, `/mission/command`, `/mission/events/replay`).
4. **Pi 5 ↔ 데스크톱 GPU 전용 Edge Zenoh mTLS 게이트 (`[B1-ARC]\nova_comm\config\edge_gate_contract.yaml:1-63`)**:
   - 업링크(`Pi 5 -> Desktop 4070S`, 총 대역폭 상한 `1.2 Mbps`): `/edge/rgb/compressed`(640x480 JPEG q50, `<= 5 Hz`), `/edge/depth/compressed`(320x240 16UC1 zstd, `<= 2 Hz`), `/edge/camera_info`(`<= 5 Hz`) (`:15-38`).
   - 다운링크(`Desktop 4070S -> Pi 5`): `/edge/heartbeat`(`20 Hz`, `express: true`), `/edge/results`(최대 32개 지면 투영 객체 `|x|,|y| <= 10 m`, `<= 10 Hz`), `/edge/metrics`(`1 Hz`) (`:40-63`).

---

## 3. [항목 2] 통신 · 브리지 · 제어 루프 정밀 분석

### 3.1 웹 · 관제 브리지 구조 (`rosbridge` 미사용 증빙 및 Foxglove CDR + Gateway 이원 구조)

1. **`rosbridge_suite` 미사용 확인**:
   - 6개 대상 폴더 전체 검색 결과 `rosbridge_server` / `rosbridge_websocket` 의존성 및 코드는 **0건**이다. JSON 직렬화 오버헤드와 무인증 토픽 쓰기 위험 때문에 의도적으로 배제되었다 (`[B2]\nova_view\config\foxglove_whitelist.yaml:1-8`).
2. **읽기 전용 스트림 경로 — `foxglove_bridge` (`127.0.0.1:8765`, `foxglove.websocket.v1` 이진 CDR)**:
   - 스테이션 내부 루프백 `127.0.0.1:8765`에서 `foxglove_bridge`가 `foxglove_whitelist.yaml:9-22`(`'/view/.*'`, `'/scan'`, `'/map'`, `'/tf'`, `'/tf_static'`, `'/odom'`, `'/detections'`, `'/perception/detections_2d'`, `'/safety/state'`, `'/link/state'`, `'/range/front'`, `'/range/rear'`, `'/imu/data'`)만 노출한다 (`>100 MB/s` 원본 이미지/깊이/점군 원천 배제).
   - `nova_gateway`(`:8443`)가 인증된 세션에 한해 `WSS /ws/bridge`로 이를 읽기 전용 프록시하며, 프런트엔드(`[B2]\nova_ui\src\view\bridge.ts:82,163-180`)와 Auraji 브리지(`[B1-AUR]\naru_patches\auraji_bridge\foxglove_ws.py:13-16,138-227`, `ros_source.py:1-325`)가 클라이언트 광고/발행 프레임(`clientPublish`, `advertise`)을 거부하고 **순수 이진 CDR 디코딩**만 수행한다.
3. **명령·제어 경로 — `nova_gateway` (`:8443` HTTPS REST + `WSS /ws/command`)**:
   - 모든 쓰기 명령(수동 운전 리스 획득/갱신, 20 Hz `/cmd_vel_control` 조이스틱 프레임, 150 ms 서버 데드맨, 미션 시작/중지, E-Stop 및 2단계 리셋, AI 제안 승인)은 RBAC(역할 `viewer`/`operator`/`supervisor`)과 감사 로그(`audit.jsonl`)가 강제되는 `nova_gateway`를 통과한다 (`[B2]\nova_gateway\nova_gateway\ros_adapter.py:276-365`, `[B1-ARC]\nova_gateway\nova_gateway\web\routes\ai_video_audit.py:25-135`).
4. **참고: `Project_PRIMM` 무의존성 RFC-6455 WebSocket 서버 (`D:\01_Study\Project_PRIMM\미니프로젝트\8층_엘리베이터_디지털트윈_최종제출물\04_소스코드_및_시뮬레이터\edge_rpi\rpi2_hub\ws_server.py:29-143`, `hub_app.py:710-788`)**:
   - 외부 패키지 없이 Python 표준 `socket` + `hashlib.sha1` 핸드셰이크로 구현된 경량 WebSocket 브로드캐스트/명령 서버(`:8081`)와 HTTP 정적/API 서버(`:8080`)가 존재한다.

### 3.2 직렬 · 임베디드 버스 및 하위 제어 루프 (UART / I2C / PWM / DMA / WDT)

#### A. NOVA 실차 L1 직렬 링크 (`Pi 5` ↔ `Arduino Uno R3`, `NOVA link v1`)
- **호스트 드라이버 (`[B1-ARC]\nova_base_hw\src\nova_base_serial_io.hpp:48-56,343-399`, `nova_base_system.cpp:76-79,189-227`)**:
  - Linux POSIX `termios` 직접 제어(`B115200`, `8N1`, `CLOCAL | CREAD`, raw non-blocking) + 파일 디스크립터 독점 잠금(`flock(fd, LOCK_EX | LOCK_NB)` 및 `ioctl(fd, TIOCEXCL)`)으로 다중 프로세스의 `/dev/ttyACM0` 동시 오픈에 의한 프레임 파손을 원천 차단한다.
  - `HELLO_ACK` 핸드셰이크에서 MCU가 보고한 펌웨어 해시를 `expected_fw_hash` 파라미터와 대조하여 불일치 시 하드웨어 활성화를 거부한다 (`nova_base_system.cpp:76-79,211-225`).
  - `ros2_control` `read()`/`write()` 주기 **100 Hz**, `/wheel/odom` 및 `/nova_base/telemetry` 발행 **50 Hz**.
- **이진 프레임 규격 (`[B2]\firmware\uno_r4_nova_link\lib\nova_link\nova_link.h:12-43`)**:
  - 헤더 매직 `0xA5 0x5A` + `proto_ver`(`1`) + `msg_type`(`HELLO`, `CMD_VEL`, `HEARTBEAT`, `CLEAR_FAULT`, `SOFT_ESTOP`, `STATE`, `FAULT`) + `seq` + `len` + `payload` + **`CRC-16/CCITT-FALSE`(`poly=0x1021`, `init=0xFFFF`)**.
- **MCU 펌웨어 제어·안전 루프 (`[B1-ARC]\firmware\uno_r4_nova_link\src\main.cpp:32-41,189-297`, `lib\nova_link\nova_app.c:115-175`)**:
  - 타깃 보드: 디렉터리명은 초기 설계 흔적인 `uno_r4_nova_link`이나 실제 코드는 **ATmega328P(`Arduino Uno R3`)** 레지스터·워치독(`avr/wdt.h`, `WDTO_250MS`) 기준으로 동작한다 (`main.cpp:12,192`).
  - **100 Hz(`10 ms`) 메인 루프**: 명령 무수신 타임아웃 `NL_TIMEOUT_MS = 200`(실제 판정 `> 180 ms` 경과 시 즉시 PWM 0 차단 및 `TIMEOUT` 폴트 래치, `nova_app.c:124-139`), AVR 하드웨어 워치독 **250 ms**(`WDTO_250MS`).
  - **비엔코더 개루프 궤도 구동**: Devastator 탱크 섀시(기어비 45:1 금속 DC 모터, **휠 엔코더 없음**)를 구동하며, 과전류 방지를 위해 최대 듀티 `NL_DUTY_LIMIT = 860`(`86.0%`) 및 우측 트림 `952/1000`을 적용한다 (`main.cpp:35-41`, `nova_app.c:152-171`).
  - **I2C 및 초음파 센서 버스**:
    - `MPU-6050` IMU: I2C 주소 `0x68`, **400 kHz Fast-Mode**, I2C 버스 행(hang)에 의한 WDT 리셋을 막기 위해 `Wire.setWireTimeout(3000, true)`(`3 ms` 타임아웃 시 버스 자동 리셋) 적용 (`main.cpp:198-206`).
    - `HC-SR04` 초음파 2채널: 전방 하향 낙차 감지(`D8` Trig / `D2` INT0 Echo) + 후방 수평 장애물 감지(`D9` Trig / `D3` INT1 Echo), 음향 간섭 방지를 위한 **60 ms 시분할 교대 발사(TDM)** (`main.cpp:74-142,248-269`).

#### B. `Project_PRIMM` Dual-STM32F411RE 고신뢰 제어 아키텍처 (임베디드 확장 레퍼런스)
- **이진 E2E UART 프로토콜 (`D:\01_Study\Project_PRIMM\미니프로젝트\8층_엘리베이터_디지털트윈_최종제출물\04_소스코드_및_시뮬레이터\firmware\common\protocol.h:1-211`, `edge_rpi\common\protocol.py:11-180`)**:
  - AUTOSAR E2E Profile 1 착안 프레임: `[0xAA][SEQ][CMD: 0x60..0x67, 0x7F][LEN][PAYLOAD <= 12B][CRC-8(poly=0x07)][0x55]`, 고장 허용 시간 간격(`FTTI`) **250 ms**.
- **STM32 Circular DMA + IDLE 무손실 UART 드라이버 (`...\firmware\common\uart_link.c:19-131`)**:
  - `HAL_UARTEx_ReceiveToIdle_DMA()` + Half-Transfer 인터럽트 비활성화(`__HAL_DMA_DISABLE_IT(..., DMA_IT_HT)`), 8슬롯 비차단 TX 링 큐, `ORE/FE/NE` 에러 시 ISR 밖 지연 복구(`deferred recovery`) 패턴 구현.
- **이중 MCU 버스 및 1 kHz 모션 루프 (`...\stm32_m1_actuator\{m1_main.c:6-13,77-80,193-295, motion_ctrl.c:10-18,465-632}`, `...\stm32_m2_supervisor\{m2_main.c:5-11,58-65,163-261, supervisor_ctrl.c:10-17,67-143,395-439}`)**:
  - 보드 간(`M1 <-> M2`) `USART6` **460,800 bps** + 허브(`RPi2`) 연결 `USART2` **115,200 bps** + 하드웨어 안전 토크 차단선 **`PD2 -> PC4 EXTI4` HW-STO**.
  - `M1`: `TIM1` **1 kHz** 캐스케이드 PI 속도/위치 제어 및 $\sqrt{2 a \cdot \Delta x}$ 제동 곡선.
  - `M2`: 상·하단 이중 초음파 합 불변량(`sum-invariant`) 교차 검증, Challenge-Response 워치독, 폴트 시 직전 20프레임 동결 블랙박스(`supervisor_ctrl.c:395-439`).

#### C. `STM32_Source` 공통 드라이버 및 RTOS 패턴 / 미사용 버스 증빙
- **실사용 주변장치 (`D:\01_Study\STM32_Source\Ver.Dawni\`)**:
  - **PID 제어기 (`00_Common_Drivers\pid.c:36-71`)**: 목표값 급변 시 미분 킥을 막는 측정값 미분(`Derivative-on-Measurement`) + 출력 포화 시 오차 부호 기반 조건부 안티와인드업(`Conditional Anti-Windup`).
  - **3중 안전 래치 속도 제어 (`59_PID_Speed_Control\Core\Ap\AP_PID_SC.c:38-55,213-295`)**: `TIM` 엔코더(`Encoder.c:14`) + `50 ms`(20 Hz) PID ISR + `E-STOP(PC12)` / `MAIN_LOOP_TIMEOUT(1000 ms)` / `OVERSPEED(90 RPM, 4연속 사이클=200 ms)` 첫 고장 원인 래치 및 인터럽트 임계구역(`__disable_irq()`) 원자적 해제(`:155-171`).
  - **FreeRTOS CMSIS_V2 선점형 3-태스크 분리 (`60_LCD_Delay_3\Core\Ap\AP_LCD_Delay_RTOS.c:1-135`)**: `TIM4`를 HAL Timebase로 분리하고, 느린 I2C1 PCF8574 HD44780 LCD 갱신(`lcd.c:14-120`, 1회 ~180 ms, `StartTaskLcd` `Low`)을 `StartTaskSonic`(`AboveNormal`, 100 ms)과 `StartTaskLed`(`High`, 10 ms)가 선점하여 제어 지연을 제거.
  - **2단 감속·역전 제동·마이크로 넛지 제어 (`61_Elevator_3Floor\Core\Ap\AP_Elevator.c:11-350`)**: 50 Hz 초음파 3-샘플 중앙값 필터(`Median3`), 천장 하드 가드(`68 mm`), 스톨 부스트, `USART2` 폴링 원격 제어.
- **CAN / FDCAN / SPI / micro-ROS / rosserial 부재 증빙**:
  - `D:\01_Study\STM32_Source` 및 `D:\01_Study\Project_PRIMM` 전체 사용자 `*.c/*.h` 스캔 결과, CubeMX 기본 비활성 템플릿 주석(`/* #define HAL_CAN_MODULE_ENABLED */`, `/* #define HAL_SPI_MODULE_ENABLED */`) 외 실제 `HAL_CAN_*`, `HAL_FDCAN_*`, `HAL_SPI_*`, `rclc`, `micro_ros`, `rosserial` 호출은 **0건**이다. (단, NOVA 향후 2호기 확장 규격 문서 `D:\벗 서버\Project_Nova\docs\02_보고서\2026-12-29_리뉴얼_야망_규격\02_2호기_어댑터_규격.md:1-106`에만 CANopen/RS-485 `HardwareAdapter` 추상화 계획이 문서로 정의되어 있음).

### 3.3 TCP / UDP 및 비디오 스트리밍 프로토콜

1. **외부 하드웨어 비상정지 UDP 훅 (`[B2]\nova_gateway\nova_gateway\ext_estop_hook.py:1-135`)**:
   - 포트: 기본 `127.0.0.1:8445/UDP` (`NOVA_EXT_ESTOP_ADDR`, 와일드카드 `0.0.0.0`/`::` 바인딩 명시적 거부 `:92-94,122-124`).
   - 패킷 규격: `ESTOP <unix_seconds> <hex_HMAC_SHA256(NOVA_EXT_ESTOP_KEY, "ESTOP <unix_seconds>")>`, 타임스탬프 허용 오차 `MAX_AGE_S = 5.0 s`(`:29,39-47`).
   - 동작: 검증 통과 시 `Gateway.trigger_ext_estop()`을 호출해 즉시 속도 0 + `/safety/stop` 실행 및 운전 리스 차단(`409 estop_active` 래치), 로봇 응답 실패 시 `0.2 s` 간격으로 `5.0 s` 동안 재시도 (`:57-88`).
2. **WebRTC WHEP / OpenH264 + JPEG 자동 폴백 (`[B2]\nova_video\nova_video\whep_pipeline.py:25-139,255-300`)**:
   - 기본 전송: `OpenH264` (`BSD-2-Clause`, `constrained-baseline`, `zerolatency`, `640x480@15fps`, `GOP = 1.0 s`, `<= 2.0 Mbps`) → `/camera/color/h264` → 스테이션 `MediaMTX` WHEP (`http://127.0.0.1:8889/nova/cam/whep`), `coturn` 시간제한 `HMAC-SHA1` 자격증명 생성 (`:60-76,122-139`).
   - 폴백 전송: `RTT > 200 ms`, 패킷 손실 `> 5%`, 또는 여유 CPU 부족 시 `/view/image/compressed`(5~10 fps JPEG, `<= 1.5 Mbps`)로 히스테리시스 전환 (`:89-93,290-300`).
3. **ESP32-S3 Wi-Fi CSI NLOS UDP 패킷 규격 (`D:\벗 서버\Project_Nova\docs\02_보고서\2026-12-29_리뉴얼_야망_규격\03_ESP32S3_CSI_이벤트_스키마.md:1-76`)**:
   - Season 1/2 비가시선(NLOS) 코너 감지용 `134 Byte` 리틀엔디언 고정 길이 UDP 데이터그램 → 관제 PC의 격리된 `nova_csi_dmz` 수집기가 수신하여 `/external/hazard` (`ExternalHazard.msg`)로 변환하도록 설계됨(실제 C/Python 수신 노드는 아직 미구현 규격 단계).
4. **`Project_PRIMM` RPi1 ↔ RPi2 TCP 브리지 (`...\edge_rpi\rpi1_lobby\lobby_bridge.py:72-182`, `...\edge_rpi\common\ascii_protocol.py:1-92`)**:
   - RPi1(로비 비전) → RPi2(허브 `:9001/TCP`): JSON Lines(`JSONL`) 또는 `$F,<floor>,<conf>*<XOR_HEX>\r\n` ASCII 프레임 송신(지수 백오프 재연결).

### 3.4 카메라 · 비전 · 온보드 강화학습(RL) 추론 파이프라인

1. **Intel RealSense D435 온보드 파이프라인 (`[B2]\nova_perception\launch\d435.launch.py:1-60`, `detector_node.py:1-265`, `cp_pi.yaml:1-15`)**:
   - D435 컬러·깊이 `640x480 @ 15 fps` 구동 → `depth_image_proc/point_cloud_xyz_node`로 `/rgbd_camera/points` 생성.
   - `RgbdSynchronizer`가 컬러/깊이/CameraInfo를 **`sync_slop_ms = 20.0 ms`** 허용 오차로 동기화(`detector_node.py:52-60`, `cp_pi.yaml:8`)한 뒤 2D 검출 + 깊이 중앙값 역투영으로 3D 바운딩박스(`/detections`)를 생성하고 `tracking_node.py`가 `/perception/tracks`를 발행한다.
   - 모델 이원화: Pi 5 온보드(`cpu_threads: 2`)에서는 **`EfficientDet-Lite0 INT8`**로 `15.0 Hz` 처리율(CPU `38.7%`)을 달성했고(`cp_pi.yaml:9`, `D:\Nova 교재\학습앱\data\chapters\23.js:1`), 정확도 우선 후보로는 재배포가 가능한 **`RF-DETR Nano`**(x86 1스레드 중앙값 `346.87 ms`)가 선정되었다. (주의: AGPL 라이선스 오염 방지를 위해 Ultralytics YOLO 계열은 로봇 본체 패키지에 넣지 않고 데스크톱 `edge_server/` 내부로만 격리함 — `D:\벗 서버\Project_Nova\docs\03_검토_감사\2026-12-27_블라인드_전면검토\facts\A3_자율주행_인지_RL_L3.md:133`).
   - 바닥 지지/낙차 감시(`low_obstacle_node.py:67-145`): `/rgbd_camera/points`에서 바닥면 대비 돌출 저상 장애물(`/perception/low_obstacles`)과 전면 낙차 후보(`GroundRisk`, `cloud_timeout_s: 0.30`)를 계산해 `traversability_gate`와 `nova_safety_gate`로 전달한다.
2. **챔피언 ONNX 강화학습 정책 (`[B1-ARC]\nova_rl\nova_rl\onnx_policy.py:1-299`, `D:\벗 서버\Project_Nova\_배포번들\trained_policies_v2.1_full_course\point_goal_universal\{policy.yaml:1-26, export_seal.json:1-11}`)**:
   - 관측 계약 **`nova-obs/2`**:
     - `scan`: `float32[1, 24]` (360° LiDAR 24섹터 최소거리, 클립 `[0.12, 3.5] m`)
     - `depth`: `float32[1, 64, 64, 1]` (전방 깊이 영상 다운샘플, 클립 `[0.15, 4.0] m`)
     - `goal`: `float32[1, 3]` (`dist`, `cos(angle)`, `sin(angle)`)
   - 행동 출력: `action` `float32[1, 2]` → 선속도 `v ∈ [0.0, 0.22] m/s`, 각속도 `w ∈ [-0.9, 0.9] rad/s` (후진 0 강제).
   - 무결성 및 성능: 로드 시 `policy.yaml`의 SHA-256 해시 핀을 강제 검증하며(`onnx_policy.py:92-138`), 모델 크기는 **`1.81 MB`**(`point_goal_universal` 및 `object_goal_300of300`), Pi 5 CPU 단독 추론 지연은 유휴 **`p99 = 0.988 ms`**, 풀 부하 **`p50 = 1.865 ms / p99 = 3.783 ms`**로 데스크톱 GPU 오프로딩 없이 Pi 5 온보드에서 완결된다 (`D:\벗 서버\Project_Nova\HANDOFF.md:10,17`).
   - *(상호운용 주의)* `[B1-ARC]\docs\contracts\auraji_interop_v1.yaml:1-86`에 명시된 바와 같이 Auraji 측 `c45`(45차원 벡터) 정책과 NOVA `nova-obs/2`(텐서 딕셔너리) 정책은 관측 공간이 달라 **교차 로드를 엄격히 금지**한다.

### 3.5 Nav2 · SLAM · 미션 엔진 · 다계층 안전 게이트 제어 루프

1. **위치추정 및 주행 (`nova_control` + `nova_nav` + `nova_navigation_bt`)**:
   - `ekf_node`(`50 Hz`, `ekf.yaml:5-31`)가 `/wheel/odom`(`vx, vy, vyaw`)과 `/imu/data`(`vyaw`)를 융합해 `odom -> base_footprint` TF와 `/odom`을 발행하고, `slam_toolbox`가 `map -> odom` TF와 `/map`을 제공한다. (단, 비엔코더 섀시 특성상 `/wheel/odom`은 명령 적분 개루프 추정치이므로 LiDAR 스캔 매칭 및 `localization_health`가 필수다 — `PhD3_실차로보틱스_과잉안전_코드슬림화_감사.md:30-58`).
   - Nav2 BT는 매 틱 `CheckLocalizationHealth` C++ 조건 노드(`[B2]\nova_navigation_bt\src\check_localization_health.cpp:27-42`)를 실행해 `/nova/localization/health`가 `READY`(또는 허용 시 `DEGRADED`)이고 메시지 나이가 `[-0.1 s, +2.0 s]` 이내일 때만 주행을 지속한다.
2. **미션 엔진 및 중재기 (`[B2]\nova_mission\config\blocks.yaml:1-82`, `nova_mission\spec.py:1-70`, `arbiter.py:1-800`)**:
   - 미션 포맷 **`nova.mission/1`**: 허용 블록 9종(`MoveTo`, `PatrolRoute`, `Explore`, `WaitSec`, `CaptureSnapshot`, `SaveMap`, `Dock`, `Sequence`, `Loop`)만 화이트리스트로 실행한다 (`blocks.yaml:1-82`).
   - 중재 규칙(`Arbiter`): 우선순위 계층(비상/안전 `HR` > 수동 운전 리스 > 감독관 > 일반 운영자 > **AI(`requester_kind="ai"`)** > 스케줄러)과 상태 전이 규칙(`AR1..AR6`, `MR`)을 적용하며, `seen_mission_id`와 `seen_revision`이 현재 로봇 상태와 1이라도 어긋나면 Stale 명령으로 즉시 거부(`rejected`)한다.
3. **최종 보루 `nova_safety_gate` (`[B1-ARC]\nova_safety\nova_safety\safety_gate_node.py:51-315`, `gate_logic.py:416-477`)**:
   - 실행 주기 **50 Hz (`20 ms`)**, 루프 실행 시간 예산 **`STEP_P99_BUDGET_MS = 18.0 ms`** (`safety_gate_node.py:51`).
   - 센서 신선도 타임아웃 **0.40 s** (`/scan`, `/range/*`, `/perception/ground_risk` 중 하나라도 `> 0.40 s` 미갱신 시 fail-closed 정지, `:61-72`).
   - 물리 임계값(`gate_logic.py:416-477`):
     - 하드웨어/소프트웨어 E-Stop, `link_lock`, `gate_lock` 활성 → 즉시 `0.0 m/s` + 래치
     - 전방 LiDAR/초음파 장애물 **`<= 0.22 m` 정지**, **`<= 0.55 m` 선형 감속**
     - 전방 하향 초음파 낙차(절벽) **`20 ~ 69 mm` 감속**, **`>= 70 mm` 즉시 정지**
     - 속도 상한 병합: `merged_speed_cap = min(기본 상한, /speed_limit, /edge/speed_limit)` (`safety_gate_node.py:151-154`)

---

## 4. [항목 3] 데스크톱 '새벽(SAEBYEOK)' 런타임 ROS 2 브리지 접점 및 지연 / 12GB VRAM 설계

### 4.1 '새벽(SAEBYEOK)' ↔ NOVA ROS 2 정밀 연동 아키텍처

```
[데스크톱 Ubuntu 24.04 · RTX 4070 SUPER 12GB · i7-13700K · 31GB RAM · ROS_DOMAIN_ID=96]
  ├─ (프로세스 1: 비차단 안전 데몬) nova_ai_gate (AIGateNode + GateCore)
  │    ├─ 10 Hz /ai_gate/heartbeat 발행 (절대 블로킹 금지!)
  │    └─ 4 READ / 5 WRITE(HMAC 2단계 인간승인) / STOP 정책 집행
  ├─ (프로세스 2: 새벽 코어 LLM/VLM 런타임)
  │    ├─ 접점 B: GatewayAiService.planner_fn ──> nova_ai_gate.propose_write() ──> nova.mission/1
  │    └─ 접점 E: /nova_real/view/image/compressed & /api/v1/snapshots 비동기 구독 ──> VLM 장면 추론
  ├─ (프로세스 3: L3 고속 GPU 비전 서버) edge_server (TensorRT FP16 검출기 + mTLS/Bearer)
  │    └─ 접점 D: HTTPS POST :8443/v1/infer 또는 Edge Zenoh(:edge_gate) <──> 최대 32개 지면 Footprint 반환
  └─ (프로세스 4: 관제 브리지) zenoh-bridge-ros2dds (TCP/mTLS :7447) + nova_gateway(:8443) + foxglove_bridge(:8765)
                     ▲                                           ▲
                     │ Wi-Fi mTLS :7447 (/nova_real/*)           │ Wi-Fi mTLS (:8443 / Edge Zenoh <=1.2Mbps)
                     ▼                                           ▼
[실차 온보드 Raspberry Pi 5 · ROS_DOMAIN_ID=95 · CycloneDDS LOCALHOST]
  ├─ gate_watchdog (300ms 타임아웃 -> /safety/gate_lock -> 450ms ESTOP 래치)
  ├─ nova_mission (Arbiter + nova.mission/1 실행기) ──> Nav2 / nova_exploration / policy_node(1.81MB ONNX, 1.9ms)
  ├─ nova_edge (edge_bridge_node + edge_fallback_guard_node: 80ms 타임아웃, >150ms 시 L2 폴백 & 0.15m/s 감속)
  ├─ twist_mux ──> nova_safety_gate (50 Hz, 유일 /cmd_vel 발행자)
  └─ nova_base_hw (100 Hz termios 115200 CRC16) <──> Arduino Uno R3 (100 Hz, 200ms TO, 250ms WDT, I2C IMU + TDM Sonar)
```

#### 접점 1: 스테이션 ROS 2 네트워크 합류 규약
- 새벽 런타임의 ROS 2 브리지 노드는 데스크톱 Ubuntu에서 아래 환경변수로 기동해야 기존 관제 스택과 충돌 없이 합류한다 (`[B2]\nova_comm\config\dds_registry.yaml:193-198`, `A4_통신_관제_보안_Auraji.md:24-27`):
  - `ROS_DOMAIN_ID=96` (`station_prod`)
  - `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`
  - `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`
- 로봇 토픽 접근 시 반드시 **`/nova_real`** 네임스페이스 프리픽스(예: `/nova_real/safety/state`, `/nova_real/mission/state`, `/nova_real/odom`, `/nova_real/view/image/compressed`)를 사용한다 (`[B2]\nova_comm\config\wifi_gate_real.json5:9`).
- **절대 금지**: 새벽이 `/nova_real/cmd_vel_control`(20 Hz 수동 조이스틱 전용)이나 `/cmd_vel`에 직접 발행해서는 안 된다 (`[B1-ARC]\docs\contracts\ai_approval_contract_v1.yaml:25-38`).

#### 접점 2: 자연어 → 미션 변환 (`GatewayAiService.planner_fn` & `nova_ai_gate`)
- **기존 코드에 이미 준비된 꽂음 자리(Seam)**:
  - `[B1-ARC]\nova_gateway\nova_gateway\web\ai_bridge.py:345-431`의 `GatewayAiService` 생성자는 **`planner_fn(message: str, target: str) -> dict`** 콜백 주입을 받도록 설계되어 있으며, `POST /api/v1/ai/chat`(`ai_video_audit.py:67-95`) 호출 시 이 함수를 실행한다.
  - `[B1-ARC]\nova_ai_gate\nova_ai_gate\tool_policy.py:32-44` 및 `gate_core.py:120-395`에 정의된 허용 툴은 다음 10개로 고정되어 있다(그 외 `default-deny`):
    - **즉시 읽기(`READ`, 속도 제한 10회/10초)**: `get_robot_state`, `get_map_summary`, `get_recent_events`, `get_mission_status`
    - **2단계 승인 쓰기(`WRITE`, 속도 제한 1회/5초, TTL 60초)**: `start_mission`, `pause_mission`, `resume_mission`, `go_to_goal`, `set_route`
    - **무조건 즉시 정지(`STOP`, 속도 제한 없음·차단 불가)**: `emergency_stop`, `stop` → 즉시 `/safety/stop` 호출
- **무결성 바인딩 체인 (`gate_core.py:185-340`, `ai_approval_contract_v1.yaml:55-128`)**:
  1. 새벽 LLM이 사용자 자연어를 GBNF/JSON Schema 문법 제약 추론으로 위 툴 호출(`nova.mission/1` 9종 블록 조합 JSON)로 변환해 `propose_write()`에 전달한다.
  2. `GateCore`가 현재 3진 지도 해시(`nova-trinary-map-v1` `map_sha256`), 정규화된 미션 `spec_hash`, 현재 `seen_mission_id` 및 `seen_revision`, 만료 시각(`60 s`)을 묶어 `NOVA_AI_GATE_SECRET` 기반 `HMAC-SHA256` `binding_mac`을 생성한다.
  3. 인간 운영자가 UI(`POST /api/v1/ai/proposals/{id}/approve`)에서 승인하면 `decision_mac`이 발급되고 단 1회(`single-use`) `execute_proposal()`이 `/nova_real/mission/start` 또는 `/nova_real/mission/command`(`requester_kind="ai"`)를 호출한다. 승인 대기 중 지도나 미션 리비전이 바뀌면 로봇 `Arbiter`와 `GateCore` 양쪽에서 자동 무효화된다.

#### 접점 3: 초치명 안전 결합 — `10 Hz /ai_gate/heartbeat` 프로세스 격리
- **코드 근거 (`[B1-ARC]\nova_safety\nova_safety\gate_watchdog_node.py:114-146`, `gate_watchdog_logic.py:13-20,94-166`)**:
  - 실차를 `ai_profile:=true`로 띄우면 `validate_profile_args()`가 `ai_gate_required=True`를 강제한다 (`gate_watchdog_logic.py:26-29`).
  - 로봇의 `gate_watchdog`은 50 ms 주기로 `/ai_gate/heartbeat`(`source_id == "ai_gate"`, 단조 증가 `seq`)를 검사하여 **`DEFAULT_TIMEOUT_S = 0.3 s (300 ms)`** 동안 하트비트가 없거나 타임스탬프 나이가 **`[-0.05 s, +0.30 s]`**를 벗어나면 즉시 `/safety/gate_lock = True`를 발행한다.
  - `/safety/gate_lock = True`가 지속되거나 워치독이 450 ms(`GATE_LOCK_TIMEOUT_S = 0.45 s`) 침묵하면 `nova_safety_gate`가 **ESTOP을 영구 래치**하고(`safety_gate_node.py:259-265`), `GateCore.on_gate_ok_changed(False)`가 대기 중인 모든 AI 제안과 실행 중인 AI 미션을 즉시 취소한다 (`gate_core.py:140-165`).
  - 또한 새벽 프로세스가 재시작되어 `seq`가 `0`으로 리셋되면 `gate_watchdog`은 3회 연속 단조 증가 확인(`RESEQUENCE_CONFIRM_COUNT = 3`) 후 10회·1.0초 연속 정상 수신(`RECOVERY_MIN_COUNT = 10`, `RECOVERY_MIN_DURATION_S = 1.0`) 전까지 잠금을 풀지 않는다 (`gate_watchdog_logic.py:16-18,119-147`).
- **새벽 아키텍처 필수 설계 지침**:
  - `AIGateNode`(10 Hz 하트비트 발행)를 LLM 모델 로딩, Python GIL 점유 전처리, CUDA 초기화, 가비지 컬렉션이 일어나는 추론 워커와 **같은 단일 프로세스/이벤트 루프에 두면 300 ms 블로킹 즉시 실차가 급정지·래치된다.**
  - 반드시 경량 독립 데몬(`ai_gate_daemon`)으로 분리하고, 새벽 LLM 워커와는 로컬 Unix Domain Socket / HTTP(`127.0.0.1`) IPC로 통신하되 워커 헬스체크 실패 시에만 의도적으로 `GateCore` 건강 상태를 내리도록 설계해야 한다.

#### 접점 4: Pi 5 비전 오프로딩 (`edge_server` 고속 L3 검출 vs 비동기 VLM 분리)
- **경로 4-A — 실시간 L3 객체·장애물 Footprint 오프로딩 (`<= 80 ms` 동기 예산)**:
  - `[B1-ARC]\edge_server\app.py:72-197`은 `POST /v1/infer`(포트 `:8443`, `compose.edge.yaml:1-41`)를 제공하지만 현재 기본 백엔드가 테스트용 스텁(`_default_backend` `synthetic_objects`, `:166-171`)이다.
  - 새벽 런타임은 여기에 **TensorRT FP16 / ONNXRuntime-CUDA 검출기**(예: `RF-DETR-Nano` 또는 `edge_server` 격리 `YOLOv8s-TRT`)를 `backend_fn`으로 주입해야 한다.
  - **필수 보강 2건**:
    1. `edge_server/app.py` 자체에는 현재 클라이언트 인증 검사가 없으므로(`A4_통신_관제_보안_Auraji.md:134`, `PhD2_CPS보안_4차재확인.md:85-110`), 리버스 프록시 mTLS 또는 `HMAC/Bearer` 헤더 검증을 반드시 앞단에 추가해야 한다.
    2. `app.py:20-21,88-91`이 프레임 캡처 시각 오차를 `[-50 ms, +300 ms]`로 엄격히 제한하므로 데스크톱과 Pi 5 간 **`chrony` 로컬 NTP 동기화(`offset < 10 ms`)**가 선행되어야 한다.
  - 반환된 3D 지면 투영 좌표(`|x|, |y| <= 10 m`, 최대 32개)는 로봇 Costmap에 **`marking: true, clearing: false`**(오검출로 기존 LiDAR 장애물을 지우지 못하게 방어, `A3_자율주행_인지_RL_L3.md:141`)로만 반영되며, RTT `> 150 ms` 또는 하트비트 `> 250 ms` 지연 시 로봇 `edge_fallback_guard_node`가 자동으로 온보드 L2 모드로 폴백하고 `/edge/speed_limit`을 `0.15 m/s`로 낮춘다 (`A3:144-152`).
- **경로 4-B — 비동기 VLM 장면 이해 / 자연어 시각 질의 (`500 ~ 2,500 ms` 예산)**:
  - 7B급 VLM 추론은 이미지 인코딩(ViT) + 토큰 생성에 `400~1,800 ms`가 소요되므로 `80 ms` `/v1/infer` 경로에 넣으면 즉시 타임아웃 폴백을 유발한다.
  - 대신 새벽 VLM 워커는 스테이션 `Domain 96`에서 `/nova_real/view/image/compressed`(5~10 Hz JPEG)의 최신 키프레임을 링버퍼(depth 1)로 비동기 샘플링하거나 `CaptureSnapshot` 미션 블록이 저장한 `/api/v1/snapshots`(`ai_video_audit.py:25-65`) 및 Season 2 NLOS `d435_thumb_url`(`01_야망_정본_명세서.md:27-35`)을 읽어 장면 요약·이상 징후 판단 후 `nova_ai_gate` 제안/관제 알림으로 피드백해야 한다.

### 4.2 구간별 지연 시간(Latency) 예산 및 하드 타임아웃 요약표

| 구간 / 루프 | 실행 주기 | 소프트/감속 임계 | 하드 타임아웃 (폴트/정지) | 초과 시 시스템 동작 | 코드 근거 |
|---|---|---|---|---|---|
| `Uno R3` MCU 모터 루프 | `100 Hz` (10 ms) | — | **`180~200 ms`** (`NL_TIMEOUT_MS`) / **WDT `250 ms`** | 즉시 모터 PWM 0 차단 + `TIMEOUT` 폴트 래치 / MCU 리셋 | `[B1-ARC]\firmware\uno_r4_nova_link\lib\nova_link\nova_app.c:124-139`, `src\main.cpp:192` |
| `Uno R3` I2C (`MPU-6050`) | `100 Hz` | — | **`3.0 ms`** (`3000 us`) | I2C 버스 자동 리셋 (WDT 리셋 전 복구) | `[B1-ARC]\firmware\uno_r4_nova_link\src\main.cpp:205` |
| `nova_safety_gate` 스텝 | `50 Hz` (20 ms) | **`p99 <= 18.0 ms`** | 센서 신선도 **`400 ms`** | 루프 지연 경고 / 센서 stale 시 즉시 `/cmd_vel = 0` | `[B1-ARC]\nova_safety\nova_safety\safety_gate_node.py:51,61-72` |
| 수동 원격 조종 (`/cmd_vel_control`) | `20 Hz` (50 ms) | 서버 데드맨 **`150 ms`** | `twist_mux` **`500 ms`** | 0 속도 발행 → 입력 해제 | `[B2]\nova_gateway\nova_gateway\ros_adapter.py:290`, `[B2]\nova_safety\config\twist_mux.yaml:10-13` |
| 관제 링크 (`/station/heartbeat`) | `10 Hz` (100 ms) | 손실 경고 | `link_watchdog` → `/safety/link_lock` (`twist_mux` `500 ms`) | 원격 링크 단절 시 안전 정지 | `[B2]\nova_comm\src\heartbeat_node.cpp:31`, `link_watchdog_node.cpp:59-66` |
| **새벽 AI 게이트 (`/ai_gate/heartbeat`)** | **`10 Hz` (100 ms)** | 시계 오차 `[-50, +300] ms` | **`300 ms`** (`gate_watchdog`) → **`450 ms`** (`GateLockLatch`) | **`/safety/gate_lock=True` → 영구 ESTOP 래치 + AI 미션 전면 취소** | `[B1-ARC]\nova_safety\nova_safety\gate_watchdog_logic.py:13-20,94-178` |
| **Pi 5 ↔ 데스크톱 L3 비전 (`/v1/infer`)** | `5~10 Hz` | RTT **`150 ms`** | 클라이언트 **`80 ms`** / 하트비트 **`250 ms`** | `OFFLINE_L2_FALLBACK` 전환 + `/edge/speed_limit = 0.15 m/s` 감속 | `[B1-ARC]\edge_server\app.py:20-21`, `A3_자율주행_인지_RL_L3.md:132-152` |
| Pi 5 온보드 RL ONNX (`nova-obs/2`) | `10~20 Hz` | `p50 = 1.865 ms` | `p99 = 3.783 ms` (풀부하 실측) | `safety_shield_node` TTC 필터 → `twist_mux` | `D:\벗 서버\Project_Nova\HANDOFF.md:10,17` |
| 새벽 VLM + NL→미션 계획 | 온디맨드 / `0.5~1 Hz` | 추론 `0.5~2.5 s` | 인간 승인 TTL **`60.0 s`** | 만료 시 제안 자동 폐기 (`expired`) | `[B1-ARC]\docs\contracts\ai_approval_contract_v1.yaml:78-92` |

### 4.3 데스크톱 하드웨어 (`RTX 4070 SUPER 12GB` · `i7-13700K` · `31GB RAM`) 리소스 파티셔닝 설계

`RTX 4070 SUPER`의 가용 물리 VRAM은 **`12,288 MiB`**이다. CUDA 컨텍스트 파편화나 데스크톱 컴포지터·브라우저 WebGL 피크로 인해 VRAM이 100%에 도달하면 Windows와 달리 Linux NVIDIA 드라이버는 즉시 `cudaErrorMemoryAllocation (OOM)`을 발생시키거나 PCIe 시스템 RAM 폴백으로 L3 비전 지연을 `> 200 ms`로 폭증시킨다. 따라서 **상시 `>= 2.0 ~ 2.5 GB`의 VRAM 여유 헤드룸**을 남겨야 한다.

| 워크로드 컴포넌트 | 배치 연산기 | 권장 모델 / 런타임 규격 | 예상 VRAM 점유 | 예상 시스템 RAM (`31GB`) | 근거 및 운용 정책 |
|---|---|---|---|---|---|
| Ubuntu 24.04 Xorg/Wayland + Auraji/NOVA 3D 관제 UI (Three.js/WebGL) | GPU 상주 | 데스크톱 디스플레이 + 브라우저 1탭 | **`0.9 ~ 1.2 GB`** | `2.5 ~ 3.5 GB` | 관제 UI 동시 실행 시 필수 고정 비용 (Gazebo / Isaac Sim 동시 실행은 `+3~6 GB VRAM`이므로 실차 AI 운용 중에는 비활성화 권장) |
| **`edge_server` L3 고속 비전 백엔드** (접점 D) | **GPU 최우선 상주** (CUDA Stream 분리) | `RF-DETR-Nano` 또는 `YOLOv8s` **TensorRT FP16** (`640x480`, batch 1) | **`0.4 ~ 0.7 GB`** | `0.6 GB` | 추론 `3 ~ 7 ms` → Wi-Fi 포함 `80 ms` 예산 여유 통과. AGPL 모델 사용 시 `edge_server/` 프로세스 외부 임포트 금지 |
| **새벽 코어 통합 VLM + 미션 플래너** (접점 B & E) | **GPU 상주** (`llama.cpp` / `vLLM` / `SGLang` 중 택1, GBNF JSON 제약) | **단일 통합 7B~8B VLM `Q4_K_M`** (예: `Qwen2.5-VL-7B-Instruct-Q4_K_M` + `mmproj-fp16`, `ctx = 4096~8192`, KV 캐시 `Q8_0`, `n_batch = 512`) | **`5.8 ~ 6.8 GB`** | `2.0 ~ 3.0 GB` | LLM(8B `~5.3 GB`)과 별도 VLM(3B `~2.5 GB`)을 동시에 띄우면 합계 `~7.8 GB`로 12GB 한계에 근접함. **하나의 7B VLM으로 텍스트 툴콜(`planner_fn`)과 비동기 이미지 판독을 통합**하는 것이 VRAM `~2.0 GB` 절감 및 KV 캐시 안정성에 최적 |
| 음성 입출력 (STT / TTS / VAD — 새벽 음성 인터페이스 사용 시) | **`i7-13700K` CPU (24스레드)** 또는 소형 INT8 | VAD(`Silero` CPU) + TTS(`Kokoro/Piper ONNX` CPU) + STT(`faster-whisper-small/turbo` INT8 CPU/OpenVINO 또는 필요 시 GPU `~0.9 GB`) | **`0.0 GB`** (CPU 배치 시) / 선택 `0.9 GB` | `1.5 ~ 2.5 GB` | `i7-13700K` AVX2/VNNI + `31 GB DDR5` 여유분이 매우 크므로 음성/임베딩(`BGE-M3` 등)/RAG 인덱스는 CPU RAM에 배치해 GPU VRAM을 보호 |
| ROS 2 스테이션 스택 (`zenoh-bridge`, `nova_gateway`, `nova_ai_gate`, `foxglove_bridge`, 선택적 RTAB-Map/CSI DMZ) | **`i7-13700K` CPU** | Python/C++/Rust 데몬 (`ROS_DOMAIN_ID=96`) | **`0.0 GB`** (RTAB-Map CPU 모드 시) | `2.0 ~ 4.0 GB` | `AIGateNode`(10 Hz 하트비트)는 CPU 전용 경량 프로세스로 고정 (`nice -n -5` 권장) |
| **합계 및 안전 여유분** | — | — | **사용 `7.1 ~ 8.7 GB` / 여유 `3.5 ~ 5.1 GB`** | **사용 `~11 GB` / 여유 `~20 GB`** | **VRAM 피크 75% 이하 유지 → 무스왑·무OOM 결정론적 지연 달성** |

### 4.4 기존 박사급 감사(`PhD2`/`PhD3`)에서 확인된 연동 시 필수 방어 함정 4선

1. **`edge_server/app.py` 무인증 노출 함정**: `[B1-ARC]\edge_server\app.py:72-197`에는 요청 본문 스키마·타임스탬프 검증만 있고 인증 토큰/mTLS 검증이 없다 (`D:\벗 서버\Project_Nova\docs\03_검토_감사\2026-12-28_4차_박사급_최종재확인\PhD2_CPS보안_4차재확인.md:85-110`). 새벽에 통합할 때 동일 Wi-Fi 내 스푸핑된 `/v1/infer` 호출이나 역방향 주입을 막기 위해 mTLS 종단 또는 공유 비밀키 검증 미들웨어를 반드시 켜야 한다.
2. **Wi-Fi 게이트 `/safety/state` `2 Hz` 스로틀링과 스테이션 신선도 판정**: `wifi_gate_contract.yaml:61`에서 `/safety/state`의 무선 전송 상한이 `2 Hz`(주기 `500 ms`)로 제한되어 있다. 따라서 데스크톱 새벽의 상태 리더(`get_robot_state`)가 스테이션 측 `/nova_real/safety/state` 신선도 타임아웃을 `500 ms` 이하로 잡으면 정상 주행 중에도 거짓 `stale` 경보가 뜬다 — 스테이션 측에서는 `>= 1.5 s` 타임아웃과 `TRANSIENT_LOCAL` QoS를 사용해야 한다 (`PhD2_CPS보안_인터록_동시성_감사.md:145-178`).
3. **비엔코더 개루프 `/odom` 기반 정지/도착 판정 금지**: 실차 1호기(Devastator + Uno R3)는 휠 엔코더가 없어 `/wheel/odom`이 명령 속도 적분값이다. 모터가 장애물에 걸려 헛돌거나 슬립이 나도 `/odom`은 전진한 것으로 보고하므로, 새벽의 미션 검증·이상 감지는 반드시 LiDAR 스캔 매칭(`map -> base_footprint` TF 변화량 및 `/nova_real/nova/localization/health`의 `odom_divergence_m`)을 기준으로 삼아야 한다 (`PhD3_실차로보틱스_과잉안전_코드슬림화_감사.md:30-58`).
4. **Windows → Ubuntu 24.04 듀얼부팅 시 하드웨어 주의사항 (`D:\01_Study\ROS\UbuntuDualBootSetup\SystemInspector.cs:176,386-409,614-626`)**: 데스크톱에 이미 준비된 진단기 코드가 경고하듯, `RTX 4070 SUPER`에서 Secure Boot 활성 시 NVIDIA 독점 드라이버/CUDA 커널 모듈 서명(`MOK`) 등록이 누락되면 `nvidia-smi`가 로드되지 않아 새벽이 CPU 폴백되며, Intel `RST/VMD` 활성 시 NVMe 인식 문제가 발생할 수 있으므로 Ubuntu 부팅 직후 `nvidia-smi`와 `chronyc tracking`을 첫 부트 체크리스트로 고정해야 한다.

---

## 5. 확인한 것 (`파일경로:줄번호` 포함) vs 확인하지 못한 것 명확 구분

### 5.1 코드로 직접 확인 완료한 것 (`E1` 줄단위 열람 완료)
- **NOVA 본선 28개 ROS 2 패키지 및 인터페이스**: `D:\03_Project_Nova\Project_Nova\beot\data\Beot\Project_Nova` 내 28개 `package.xml`, `nova_msgs` 25종 전체(`CMakeLists.txt:11-38`), 19개 `*.launch.py`, 전체 노드의 `create_publisher`/`create_subscription`/`create_service`/`ActionServer`/`QoSProfile` 선언 줄번호.
- **DDS 도메인 · RMW · Zenoh Wi-Fi / Edge 게이트 · 포트 매니페스트**: `PORT_MANIFEST.yaml:1-45`, `docs/contracts/contract_db_v2.yaml:1-788`, `nova_comm/config/{dds_registry.yaml:1-351, fastdds_robot.xml:1-33, wifi_gate.json5:1-114, wifi_gate_real.json5:1-110, wifi_gate_contract.yaml:1-119}`, `[B1-ARC]\nova_comm\config\edge_gate_contract.yaml:1-63`.
- **v2.1 AI 승인 게이트 · 워치독 · Edge 서버 · 실차 마스터 런치**: `D:\벗 서버\Project_Nova\docs\_archive\자율완성계획_2026-12-23\_통합배리어초안\` 내 `ai_approval_contract_v1.yaml:1-152`, `auraji_interop_v1.yaml:1-86`, `nova_ai_gate/{tool_policy.py:1-139, gate_core.py:1-395, gate_node.py:1-146}`, `nova_safety/{safety_gate_node.py:1-423, gate_logic.py:1-477, gate_watchdog_node.py:1-169, gate_watchdog_logic.py:1-200}`, `nova_gateway/web/{ai_bridge.py:1-478, routes/ai_video_audit.py:1-135}`, `edge_server/app.py:1-198`, `nova_ops/launch/real_robot.launch.py:1-499`, `auraji_bridge/{foxglove_ws.py:1-227, ros_source.py:1-325}`.
- **L1 하드웨어 직렬 프로토콜 및 Uno R3 펌웨어**: `nova_base_hw/src/{nova_base_system.cpp:1-484, nova_base_serial_io.hpp:1-407}`, `firmware/uno_r4_nova_link/{lib/nova_link/nova_link.h:1-76, lib/nova_link/nova_app.c:1-202, src/main.cpp:1-298}`.
- **비전 · WebRTC · RL 챔피언 ONNX · 미션 엔진**: `nova_perception/{launch/d435.launch.py:1-60, detector_node.py:1-265, config/cp_pi.yaml:1-15}`, `nova_video/whep_pipeline.py:1-300`, `nova_view/{relay.py:1-66, config/foxglove_whitelist.yaml:1-22}`, `nova_rl/onnx_policy.py:1-299`, `_배포번들/trained_policies_v2.1_full_course/*/policy.yaml:1-26`, `nova_mission/{config/blocks.yaml:1-82, spec.py:1-70, ros_ports.py:1-358, arbiter.py:1-800}`.
- **STM32 · RPi · Ubuntu 이관 도구 · 학습앱 전수 확인**: `D:\01_Study\Project_PRIMM`(Dual-STM32F411RE E2E CRC8 DMA UART + 1 kHz PI + Dual-RPi TCP/RFC-6455 WS), `D:\01_Study\STM32_Source`(70+ 프로젝트, `pid.c`, `AP_PID_SC.c`, `AP_LCD_Delay_RTOS.c`, `AP_Elevator.c`, CAN/SPI/micro-ROS `0건`), `D:\01_Study\ROS`(ROS 패키지 `0건`, Ubuntu 24.04 듀얼부팅 및 Orca 리눅스 이관 도구), `D:\Nova 교재\학습앱`(69장 오프라인 교재 앱).

### 5.2 확인하지 못한 것 (`미확인` — 범위 외 경로 및 실기 런타임 미실행)
1. **허용된 6개 대상 폴더 바깥의 실작업 Git 워크트리 (`미확인`)**:
   - `D:\벗 서버\Project_Nova\HANDOFF.md:6-7`이 가리키는 최종 커밋 워크트리 **`D:/벗 서버/팀방/files/work` (`@6e8a0ac`)**, **`D:/03_Project_Nova/Auraji-main` (`@4699b41`)**, 및 감사 문서(`A1:14-15`)가 언급한 **`D:/OrcaData/workspaces/work/ro-v21-*`**는 지시된 6개 조사 대상 디렉터리 외부이므로 열람하지 않았다.
   - 특히 `nova_edge`의 로봇 측 파이썬 노드 본체(`edge_bridge_node.py`, `edge_fallback_guard_node.py`)는 `D:\벗 서버\Project_Nova` 내 감사 보고서(`A3_자율주행_인지_RL_L3.md:132-160`), `real_robot.launch.py`, `edge_gate_contract.yaml`, `edge_server/app.py`로 인터페이스와 파라미터가 교차 확인되었으나, 노드 원본 `.py` 파일 자체는 위 외부 워크트리(`files/work`)에만 존재하여 직접 줄번호 열람은 `미확인`이다.
2. **BlackBuddle / DAEHAN 원본 소스코드 (`미확인`)**:
   - 본 `Carbon-Deep-2`의 6개 할당 폴더 안에는 BlackBuddle/DAEHAN 자체 런타임 코드가 포함되어 있지 않다(`daehan-4070s.local` 호스트명과 연동 계약만 `edge_server`/문서에서 확인됨). 다른 조사 스트림의 결과와 결합해야 한다.
3. **실제 Ubuntu Linux / ROS 2 Jazzy / Pi 5 / RTX 4070 SUPER 실기 실행 검증 (`E2/E3 미확인`)**:
   - 현재 조사는 Windows 호스트에서의 완전 읽기 전용 정적 코드 조사(`E1`)로 수행되었으므로, Linux 부팅 후 `colcon build`, Zenoh mTLS 핸드셰이크, TensorRT 엔진 빌드 후 실제 VRAM 점유량 및 RTT 실측은 Ubuntu 환경에서 후속 `E2/E3` 검증이 필요하다.
4. **Season 1/2 리뉴얼 규격의 실코드 구현 여부 (`미확인`/미구현)**:
   - `D:\벗 서버\Project_Nova\docs\02_보고서\2026-12-29_리뉴얼_야망_규격\`의 `02_2호기_어댑터_규격.md`(CANopen/RS-485 어댑터) 및 `03_ESP32S3_CSI_이벤트_스키마.md`(`134B` UDP CSI 수집기 `nova_csi_dmz`)는 2026-12-29자 설계 명세서만 존재하며, 6개 대상 폴더 내 대응 구현 코드는 아직 존재하지 않음을 확인했다.
