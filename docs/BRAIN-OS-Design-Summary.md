<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# HPE-BrainOS (DAEHAN v3) 설계 논의 총정리: 초기 발상부터 실물 타겟 확정까지

- **정리 기준일**: `2026-12-14` (세션 1~5 설계·`E3` 마이크로벤치·`camera-ready` 계보 확정 전 과정 종합)
- **문서 목적**: 마스터 청사진([`BRAIN-OS-Deep-Design.md`](BRAIN-OS-Deep-Design.md)) 작성 전후에 오간 **핵심 설계 문답, 방향 전환 이유, 최신 백본·슬랩 계약 개편 합의, 실물 타겟 PC(`daehan-4070s`) 비파괴 `E3` 실측 및 `/evidence-forge` `camera-ready`(`10/10 PASS`) 결과**를 한 흐름으로 읽을 수 있도록 재구성한 종합 정리본
- **관련 기준 문서**:
  - `v3.1` 정식 마스터 청사진: [`docs/BRAIN-OS-Deep-Design.md`](BRAIN-OS-Deep-Design.md) · [`docs/ETHOS.md`](ETHOS.md) · [`docs/BRAIN-OS-Literature-Review.md`](BRAIN-OS-Literature-Review.md)
  - `daehan-4070s` `E3` 보정 11-Arm 프로브 및 카드: [`experiments/tf_20261214_brain_os_v31/decision_card.md`](../experiments/tf_20261214_brain_os_v31/decision_card.md) · [`probes/daehan_4070s_e3_microbench.c`](../probes/daehan_4070s_e3_microbench.c)
  - `camera-ready` 통계·계보 증빙 (`10/10 KS-EF-* PASS`): [`experiments/ef_20261214_brain_os_v31/derived/tables_figures.md`](../experiments/ef_20261214_brain_os_v31/derived/tables_figures.md)

---

## 1. 한눈에 보는 설계 진화 흐름 (`v1/v2` → `v3 초안` → `v3.1 확정안`)

대화를 거치며 프로젝트의 정체성과 물리 아키텍처는 아래 세 단계로 구체화되었다. 초안 문서인 [`BRAIN-OS-Deep-Design.md`](BRAIN-OS-Deep-Design.md)는 두 번째 열(`v3 초안`) 시점에 작성되어 원본 그대로 보존 중이며 그 이후 대화에서 세 번째 열(`v3.1 확정안`)까지 설계가 발전했다.

| 설계 축 | 기존 `DAEHAN v1/v2` (과거 구현) | `HPE-BrainOS v3 초안` (세션 1 문서화 시점) | **`HPE-BrainOS v3.1 확정안` (세션 2~4 합의 결과)** |
|---|---|---|---|
| **핵심 정체성** | `VRAM = 0 GB` 순수 CPU 추론 데몬 + 명령 차단 샌드박스 | `OS = AI 신경 엔진` (생체 뇌 모사 통합 신경 루프) | **`OS = AI 신경 엔진` + 이종 포트 분리형 실물 타겟 아키텍처** |
| **기준 실물 하드웨어** | 범용 Linux CPU 전용 가정 | 개발 노트북 (`Ryzen 9 6900HX` + `RTX 3070 Ti 8 GiB` + `DDR5` + `NVMe Gen4`) | **타겟 데스크탑 `daehan-4070s` (`i7-11700K AVX-512` + `RTX 4070 SUPER 12 GiB` + `32 GiB DDR4-3200` + `NVMe Gen3`)** |
| **주력 백본 (`D-01`)** | 소형 `1.58-bit` 테스트 슬랩 | 미확정 (`Qwen3-Omni-30B` / `Kimi-VL` / `DeepSeek-VL2` 후보 병기) | **`Qwen/Qwen3.6-35B-A3B` (`40L×256E`, `3:1 Gated DeltaNet + MTP + 27L ViT`) 확정** + `Qwen4 PLE` 확장 슬롯 예약 |
| **피질 메모리 분할** | CPU `HugePage` 단독 | `7.0 GiB` VRAM에 핫 Expert `21.3%` / DDR5에 콜드 `78.7%` (`4.37 GB`) | **`10.8 GiB` VRAM에 핫 Expert `~48~55%` (활성 요청 `80%+` GPU 직결) / DDR4 `HugePage`에 콜드 `~3.5~3.8 GB`** |
| **슬랩 바이너리 계약** | `DHSLAB01` (`1 Expert = 1 Slab`, `2 MiB` 정렬, 최대 `4,096`개) | 기존 슬랩 승계 가정 | **`DHSLAB02` 레이어 슈퍼슬랩 (`40`개 레이어 묶음 + 내부 `64 B` 정렬 `ExpertSubSlice` + `PleLookupPort`)** |
| **CPU 연산 커널** | `AVX2` (`256-bit vpshufb`) `1.58-bit` LUT | `AVX2` `1.65-bit` LUT | **`AVX-512 VBMI/VNNI` (`512-bit vpermb` 64B LUT) + `AVX2` 런타임 디스패치** + 스칼라 폴백 |
| **해마 스토리지** | 파일 기반 / 없음 | 일반 NVMe 위 `io_uring O_DIRECT` `2 MB` 슬랩 구상 | **`/dev/disk/by-partlabel/daehan-hippocampus` (`128 GiB` 전용 `2 MiB` 정렬 원시 파티션, 스왑 `0`) 구축 완료** |
| **코드 모듈 구조** | `6-Crate` (`forbid(unsafe)`, `daehan-slab`만 예외) | 기존 `6-Crate` 개편 표기 | **`7-Crate` (`daehan-cortex-gpu` 어댑터 크레이트 분리로 코어 순수성 및 Windows `--mode sim` 보존)** |

---

## 2. 대화 흐름으로 복기하는 9대 설계 전환점

### 전환점 1. 근본 명제의 재정립 — 왜 `OS = AI 신경 엔진`인가
- **출발 문제의식**: 프로젝트를 처음 시작할 때의 진짜 목표는 *"단일 GPU의 VRAM 용량 한계를 넘어 더 큰 멀티모달 모델을 빠르게 돌리고 신경망 효율을 극대화하는 것"*이었는데 기존 구현(`v1/v2`)은 어느새 `VRAM = 0` 순수 CPU 데몬과 보안 샌드박스 쪽으로 비껴나 있었다.
- **논리 정교화 (`우선 배정`만으로는 부족한 이유)**: 대화 초반에 *"OS가 CPU·RAM·VRAM을 AI에 우선 배정해 더 큰 모델을 돌린다"*는 명제를 세웠으나 곧바로 냉정한 반론 지점을 함께 점검했다. 단순히 OS 프로세스 우선순위(`nice`)를 높이거나 백그라운드 앱을 끈다고 물리 메모리 총량이 늘어나지는 않기 때문이다(`llama.cpp`도 크롬을 끄면 같은 RAM을 다 쓴다).
- **확정된 핵심 원리**: 같은 하드웨어에서 기존 엔진보다 더 큰 모델을 실용 속도로 돌리는 진짜 근거는 **자원 할당자가 신경망의 내부 구조(희소성, 다음 토큰의 활성 경로, 장기기억 참조 패턴)를 직접 알고 움직이며 신경망 출력 신호가 곧바로 OS 자원 배분에 참여한다는 점**에 있다.

### 전환점 2. 생물학적 뇌 경계 원칙 — 무엇을 하나로 합치고 무엇을 떼어낼 것인가
- **핵심 통찰**: 인간의 뇌도 전두엽(지각·기억·판단)과 뇌하수체(내장기관 자원 배분·백그라운드 대사 조절)가 기능상 구분되어 보이지만 결국 하나의 연결된 신경 덩어리로 움직인다. 퍼셉트론 자체가 뇌의 회로와 같으므로 감각·기억·추론·자원 배분을 별개 프로그램으로 쪼개 놓으면 발전이 막힌다.
- **실리콘 물리 법칙에 따른 최소 분리선**: 이 통찰을 실제 컴퓨터 위에서 깨지지 않게 구현하려고 생물학의 **'대뇌피질 vs 뇌간·척수'** 경계를 도입했다. 전두엽이 마취되거나 착각에 빠져도 심장 박동과 호흡을 맡는 뇌간은 멈추지 않듯 실리콘에서도 두 가지 물리 한계가 존재한다.
  1. **시간 척도 격차 ($10^4 \sim 10^5$배)**: 커널 인터럽트와 MMU 페이지 테이블 처리는 나노초~마이크로초(`ns~us`) 단위로 돌지만 거대 신경망 한 스텝은 밀리초(`ms`) 단위라 빠른 경로에 신경망을 얹으면 시스템이 멈춘다.
  2. **결정성 붕괴 위험**: 메모리 주소 경계 검사나 DMA 주소를 확률적 신경망에 맡기면 토큰 오차 한 번에 커널 패닉과 파일시스템 파손이 일어난다.
- **결론**: **지각·기억·추론·호르몬 자원 배분·행동 계획은 단일 통합 신경 루프로 합치되**, 하드웨어 드라이버·주소 경계 검사·과부하 하드 클램프(Brainstem Clamp)·`0.24초` 파일 롤백 게이트는 결정적 코드(뇌간·척수)로 분리해 안전선을 지킨다.

### 전환점 3. 기반 OS 전략 — 백지 커널 기각과 '리눅스 커널 바이패스 직결'
- **문답 핵심**: *"기존 리눅스를 기반으로 갈까, 밑바닥부터 새로 만들까?"*라는 질문에서 **기존 리눅스 커널 기반 직결 구조**를 채택했다.
- **백지 커널을 기각한 3대 이유**:
  1. 외장 GPU 텐서코어와 VRAM을 구동하는 `nvidia.ko` + GSP 펌웨어 스택은 수천만 줄 규모의 비공개·반공개 명세에 묶여 있어 자체 작성이 불가능하다.
  2. PCIe DMA, NVMe 컨트롤러, 멀티코어 부팅을 새로 짜느라 본질인 신경망 통합과 학습에 도달하기 전에 수년이 소모된다.
  3. 코랩과 로컬 GPU에서 PyTorch·CUDA·Triton 기반 조절 회로 학습과 수면 증류를 돌리려면 표준 Linux ABI가 필수다.
- **해법 (`Kernel-Bypass`)**: 리눅스 커널은 하드웨어 드라이버 공급자(뇌간)로만 쓰고 범용 OS의 눈먼 개입(임의 `4 KB` 스왑, 페이지 캐시 스래싱, 일반 CFS 스케줄링, 화면 캡처 복사)은 **`2 MB hugetlbfs` + CUDA Pinned DMA + `sched_ext`(eBPF 스케줄러) + `io_uring O_DIRECT` + `DRM/DMA-BUF`**로 우회해 엔진이 물리 자원을 직접 장악한다. 배포는 **1단계 Ubuntu 24.04+ 커널 직결 데몬**으로 완성한 뒤 **2단계 SteamOS 방식 전용 경량 리눅스 배포판**으로 진화시킨다.

### 전환점 4. 코랩 학습 한계 돌파와 분리형 뇌하수체 호르몬 제어
- **문답 핵심**: *"처음부터 다 학습시키면 코랩으로도 어렵지 않나?"*라는 현실 제약을 정면으로 반영해 **'본체 동결 + 조절 신경계 이식(Neural Grafting)'** 전략을 세웠다. 오픈 멀티모달 MoE 본체의 지능 가중치는 동결한 채 감각 차분 게이트와 대사 민감도 지도(`~15M` 파라미터 수준)만 코랩 단일 GPU에서 1회 추출한다.
- **고정 `λ` 라우터의 실패 반증 (`E2`)**: 코랩에서 $\mathcal{L} = D_{\text{KL}} + \lambda T$처럼 고정 가중치 `λ`로 라우터를 학습시키면 로컬 PC에서 다른 앱이 메모리를 압박(`PSI` 상승)하거나 `60 fps` 영상 입력이 쏟아질 때 가격 신호가 굳어 있어 SSD 쓰기량이 하루 `102.58 GB/day`까지 폭주한다.
- **분리형 제어 해법**:
  1. **코랩(오프라인 1회)**: 하드웨어와 무관한 모델 고유의 **정규화 한계 KL 왜곡 지도** $\hat{D}_{\text{KL}}(k, B_{\text{ssd}}, \tau_{\text{ret}}; \xi_t)$만 추출한다.
  2. **로컬 뇌하수체(`10 ms` 주기, `< 2 us`, 힙 할당 `0 B`)**: 실시간 커널 센서(`VRAM`, `PCIe` 인플라이트 바이트, `/proc/pressure` `PSI`, 일일 NVMe 쓰기 쿼터 `16 GB/day`)로 4대 가상 적자 큐(**호르몬 농도** $Q_{\text{vram}}, Q_{\text{bus}}, Q_{\text{dram}}, Q_{\text{tbw}}$)를 갱신하고 가법 분리된 볼록 임계값 비교(`exp()` 호출 `0회`)만으로 최적 활성 Expert 수 `k`, 해마 블록 수 `B_ssd`, 망막 임계치 `tau_ret`을 즉시 결정한다. 위급 상황(`NaN`, `PSI >= 25%`, `VRAM >= 98%`)에서는 뇌간 하드 클램프가 즉시 최소 안전 모드로 고정한다.

### 전환점 5. "그럼 CPU는?" — 데이터 시중꾼에서 3대 국면 주역으로 승격
- **문답 핵심**: GPU 중심 설계에서 CPU가 소외되지 않도록 CPU의 물리적 강점(대용량 RAM 직접 소유, `16 MiB L3` 초고속 캐시, 초저전력 상시 대기, 분기·색인·커널 제어)을 살려 시간대별 3대 주역 역할을 부여했다.
  1. **평시 대기 (전체 시간의 ~95%) — `L3` 상시 파수꾼 & 2단 GPU 절전(`P8 14.93W` / `DPMS-Off DeepSleep`)**: 화면이 멈춰 있거나 조용할 때 데스크탑 외장 GPU는 VRAM 가중치를 유지한 `P8`(`14.93 W`, 팬 `0%`, `0.1155 ms` 웜 기상) 경수면으로 대기하고 장기 부재(DPMS 오프) 시에만 VRAM 언로드 및 Best-Effort RTD3 심수면으로 전환하며, 평시에는 CPU `16 MiB L3` 캐시 안의 초소형 `1.58-bit` 파수꾼 신경망이 3중 감각의 예측 오차(Surprise)만 감시한다.
  2. **각성 집중 추론 — 콜드 피질 제자리 병렬 연산**: 콜드 Expert 가중치를 매 토큰 PCIe로 GPU에 복사하면 지연이 무너진다(`B0` 레이어 오프로드 `720.52 ms`). 대신 GPU가 VRAM 안의 공유 어텐션과 핫 Expert(`Q4.5`)를 돌리는 바로 그 시각에 **CPU가 `2 MB HugePage` RAM 제자리에서 콜드 Expert(`1.65-bit` SIMD LUT)를 동시 연산한 뒤 `4~8 KB` 크기의 결과 활성 벡터만 Pinned DMA로 GPU에 쏘아 합산**한다.
  3. **유휴 수면 진화 — 해마 기억 정제사**: 밤이나 유휴 구간에 하루 동안 쌓인 기억 슬랩을 스캔해 중복을 걷어내고 메타인지가 표시해 둔 핵심 시행착오 에피소드만 추려 GPU 단기 증류용 교보재로 정제한다.

### 전환점 6. 3중의 눈(`외부·화면·내부`) 메타인지와 이중 컴퓨터유즈(`척수 0.24초 롤백`)
- **감각의 뇌 직결 (어댑터 누더기 탈피)**: 인간의 망막이 간뇌가 밖으로 돌출된 뇌의 일부이듯 PNG 캡처 파일을 거치지 않고 커널 버퍼를 오픈 모델의 최전방 투영 가중치에 무복사(`Zero-Copy`)로 직결한다. 정지 화면·침묵 구간에서는 망막 시간 차분 게이트가 토큰 발행을 `0개`로 차단해 감각 홍수를 막는다.
- **3방향 시야와 메타인지 루프**:
  - **외부의 눈**: `V4L2` 웹캠 + `PipeWire` 오디오 링 (사용자 시선·표정·호출 감지, 휘발성 RAM에만 두며 단일 하드 킬스위치 제공)
  - **화면의 눈**: `DRM/KMS` · Wayland `DMA-BUF` + 접근성 트리 (디지털 작업 공간과 행동 결과 즉시 확인)
  - **내부의 눈 (자기 성찰)**: 토큰 출력 엔트로피, 은닉 상태 흔들림, 해마 기억 일치율 같은 인지 지표와 `PSI`·잔여 VRAM·일일 TBW 같은 신체 고유감각을 다음 스텝에 되먹임한다. 확신이 낮고 기억 일치율도 낮으면 즉답을 멈추고 `Expert 확장 → 해마 재검색 → 화면 중심와 재판독` 순으로 재사고하되 무한 루프 방지를 위해 **뇌간에 최대 `3회` 재성찰 상한**을 박고 기억·화면 결과와 3각 대조해 환각을 걸러낸다.
- **손발(컴퓨터유즈)과 기존 `daehan-gate`의 반전 결합**:
  - 정형 제어(`SafeExecSpec` 패킷, 자유 `sh -c` 금지)를 1순위로 쓰고 API가 없는 GUI 앱은 `DMA-BUF` 화면의 눈과 `uinput`/`libei` 가상 입력을 묶어 제어한다.
  - 사람의 마우스를 빼앗지 않도록 긴 작업은 **VRAM 내 AI 전용 독립 Wayland 가상 화면**에서 돌리고 메인 화면 공유 중 사람이 물리 마우스·키보드(`evdev`)를 건드리면 **`10 ms` 안에 즉시 양보**한다.
  - 초기에는 본체 밖으로 덜어내려 했던 기존 [`daehan-gate`](../crates/daehan-gate)(`Landlock` + `Taint` + `TxJournal` WAL)가 운동계의 **척수 반사 신경**으로 완벽히 재결합되었다. 실행 직후 화면·내부의 눈이 에러를 감지하면 어설프게 덧대어 수습하는 대신 **`0.24초` 만에 실행 직전 파일 상태로 롤백**하고 실패 원인을 수면 오답 노트로 넘긴다.

### 전환점 7. Direct-NVMe 해마와 2단계 수면 진화 루프
- **텍스트 RAG 폐기와 좌표계 영구 동결**: 과거 대화를 글자로 검색해 프롬프트에 다시 넣고 처음부터 재계산하는 대신 신경망이 이미 계산한 **KV 신경 상태 슬랩 자체**를 NVMe SSD에 영구 보존한다. 가중치가 바뀌면 옛날 KV 텐서의 좌표계가 틀어지므로 **본체 어텐션 투영 가중치(`K·V` 좌표계)는 영구 동결**한다.
- **지연 은폐**: RAM에는 `~1.5%` 크기의 Min/Max 대표 랜드마크 색인과 `2 MB` 단기 스테이징 링만 두고 실제 과거 블록은 레이어 연산 도중 `io_uring O_DIRECT`로 앞당겨 읽어(`l -> l+2..4`) NVMe 읽기 지연을 연산 시간 뒤로 숨긴다.
- **2단계 수면 루프**:
  1. **1단계 (해마 병합 기록 — SSD 수명 보호)**: 추론 중 `4 KB` 랜덤 쓰기를 전면 금지하고 유휴 시에만 `2 MB` 순차 블록으로 병합 기록해 일일 쓰기량을 `16 GB/day` 이하(`600 TBW` SSD 기준 기대 수명 `100~250년+`)로 묶는다.
  2. **2단계 (피질 시냅스 증류 — 살아 성장하는 직관)**: 밤(장기 유휴)에 GPU를 짧게 깨워 동결된 본체와 기존 Expert는 건드리지 않고 **MoE 예비 슬롯의 사용자 전용 '신생 마이크로 Expert(수십 MB)' 가중치에 낮 동안의 핵심 해결 맥락을 증류(Context-to-Weight Distillation)**한다. 오래 쓸수록 자주 쓰는 작업 습관이 검색 없는 직관(시냅스 가중치)으로 체화된다.

### 전환점 8. 최신 백본 심화 검토 — 왜 `Qwen3.6-35B-A3B` 주력 + `Qwen4 PLE` 예약인가
세션 2에서 *"최근 나온 Qwen 신모델은 안 되나? 장기적으로 무엇이 나을까?"*를 검토하며 미결이던 `D-01` 백본이 명확히 정리되었다.

- **초기 후보들의 한계 (`E1` 점검)**:
  - `DeepSeek-VL2`(`27.5B-A4.5B`): 기본 컨텍스트가 `4K`에 불과해 `128K+` 장기 해마 설계와 충돌하여 **탈락**.
  - `Kimi-VL-A3B`(`16.3B-A2.8B`): `MLA`로 KV는 작지만 `16B` 체급이라 VRAM 한계 돌파 실익이 작아 **보류**.
  - `Qwen3-Omni-30B-A3B`: 음성 스템(`AuT`)이 내장된 장점은 있으나 `48`개 전 레이어가 일반 GQA 어텐션이라 장기 컨텍스트 KV 용량과 NVMe 쓰기 부담이 크고 음성 합성용 `Talker(20L)`까지 떼어내야 한다.
- **`Qwen/Qwen3.6-35B-A3B` (`Apache-2.0`) 채택의 결정적 물리 이점**:
  1. **`3:1 Gated DeltaNet` 하이브리드로 해마 KV·SSD 쓰기 `~4.8배` 절감**: 전체 `40`개 레이어 중 `30`개(`75%`)가 문맥 길이와 무관한 $O(1)$ 고정 크기 순환 상태(`Gated DeltaNet`)로 작동하고 **오직 `10`개 레이어만 KV 캐시가 자란다**(`10,240 B/tok @ INT8`). 해마 SSD 용량과 일일 TBW 압박이 단번에 풀리고 아낀 VRAM만큼 핫 Expert를 더 적재할 수 있다.
  2. **`40L × 256 Experts` (`top-8 + 1 shared`) + 내장 `MTP` + 네이티브 `27L ViT`**: 레이어 수가 `48 -> 40`으로 줄어 토큰당 GPU↔CPU 동기화 횟수가 `17%` 감소하고 내장 다중 토큰 예측(`MTP`)이 콜드 `HugePage` 스윕 효율을 높이며 화면 공간 접지(`DMA-BUF` 컴퓨터유즈)와 에이전트 코딩 지능이 한 세대 앞선다. (청각 감시는 Phase 3에서 `300 MB` 미만 경량 ASR 스템을 `PipeWire` 앞단에 모듈형으로 붙여 해결한다.)
- **`Qwen/Qwen4-35B-A3B`와의 장기 호환 전략**:
  - `Qwen4-35B-A3B`는 본체 골격(`40L × 256E`, `3:1 DeltaNet`, `MTP`, `ViT`)이 `Qwen3.6`과 `90%+` 동일하며 Layer-2에 **`20.5B PLE`(Per-Layer/Engram N-gram 조회 테이블, `Q4` 기준 `~11.5 GB`, 합산 `57B`급)**와 `QSA` 희소 어텐션이 추가된 구조다.
  - 당장 `20.5B PLE`까지 얹으면 코랩 `113.6 GB(BF16)` 샤딩 부담과 RAM/NVMe 조회 변수가 늘어나므로 **1차 주력 백본은 순수 `35B`인 `Qwen3.6-35B-A3B`로 확정해 엔진을 안정화하되 슬랩 계약(`DHSLAB02`)에 `PleLookupPort` 확장 훅을 미리 비워 두어 추후 재설계 없이 `Qwen4`를 꽂을 수 있게 설계**했다.

### 전환점 9. 기존 코드 계약과의 정면 대조 — `DHSLAB02` 슈퍼슬랩과 `7-Crate` 분리
기존 저장소 코드([`slab_format.rs`](../crates/daehan-contract/src/slab_format.rs))를 대조하는 과정에서 구현 전 반드시 잡아야 할 두 가지 구조 충돌을 찾아내 해결책을 확정했다.

1. **`DHSLAB01` 패딩 폭증 문제 → `DHSLAB02` 레이어 슈퍼슬랩 개편**:
   - 기존 `.daehan-slab` v1은 `MAX_SLABS = 4096` 한도에 모든 슬랩 오프셋을 `2 MiB` 배수로 강제 정렬한다.
   - 그런데 `Qwen3.6-35B-A3B`는 총 Expert 수가 `40 × 256 = 10,240`개이고 `1.65-bit` 압축 시 개별 Expert 하나 크기는 수백 KB~`1 MiB` 남짓이다. 기존 방식대로 `1 Expert = 1 Slab`으로 담으면 `TooManySlabs` 에러가 날 뿐 아니라 매 Expert마다 `2 MiB` 뒤쪽이 빈 공간으로 버려져 콜드 RAM이 두 배 가까이 부풀어 오른다.
   - **해결책**: **레이어 단위로 콜드 Expert들을 연속 패킹한 `40`개 `2 MiB` 정렬 슈퍼슬랩(`DHSLAB02`)**을 두고 각 슈퍼슬랩 내부에는 캐시라인(`64 B`) 정렬 `ExpertSubSlice` 오프셋 테이블과 `PleLookupPort` 예약 필드를 둔다. HugePage TLB 미스 제거 이점은 그대로 챙기면서 패딩 낭비를 거의 `0%`로 없앤다.
2. **코어 `forbid(unsafe)` 보존 → `7-Crate` (`daehan-cortex-gpu` 신설)**:
   - 기존 워크스페이스는 전역 `unsafe_code = "forbid"`로 잠겨 있고 [`daehan-slab`](../crates/daehan-slab) 한 곳에만 SIMD·`mmap`용 `unsafe`가 격리되어 있다.
   - 여기에 CUDA 드라이버 FFI와 Pinned-DMA 코드를 섞으면 콜드 피질 안전성 감사 경계가 흐려지고 CUDA가 없는 Windows 개발 환경에서 테스트가 막힌다.
   - **해결책**: `10 ms` 호르몬 제어기는 순수 안전 Rust인 `daehan-core`에 두고 GPU 핫 피질과 `4~8 KB` Pinned-DMA 합산 브리지는 신설 7번째 크레이트인 **`crates/daehan-cortex-gpu`**(`HotCortexPort` 트레이트 + 결정적 `SimHotCortex` + 실물 CUDA 어댑터)로 분리한다.

---

## 3. 실물 타겟 데스크탑(`daehan-4070s`) 구축 결과 및 사양 실측 재매핑 (`E3`)

세션 2~3에서 실물 구동 타겟을 개발 노트북(`RTX 3070 Ti 8 GiB`)에서 **HoloKVM 프로젝트의 조작 대상 데스크탑(`daehan-4070s`, `RTX 4070 SUPER 12 GiB`)**으로 확정하고 세션 3에서 기존 Windows 11(`Disk 0` SATA SSD)을 전혀 건드리지 않은 채 `Disk 1`(`970 EVO Plus 1TB`) 뒷부분 `600 GiB`를 분할해 **네이티브 `Ubuntu 24.04.5 LTS` 듀얼부트 및 전용 원시 해마 파티션 구축까지 완료**했다.

### 3.1 왜 Windows `WSL2`가 아닌 네이티브 Ubuntu 파티션을 구축했는가
- `WSL2`의 가상 GPU 브리지(`/dev/dxg`) 위에서는 `cudaHostRegister` 기반 Pinned-DMA가 반가상화 계층을 거치며 PCIe 전송 지연 손실이 발생한다.
- 아울러 `HPE-BrainOS`의 핵심 커널 직결 수단인 `sched_ext`(eBPF 스케줄러), `DRM/DMA-BUF` 무복사 화면 직결, 외장 GPU 2단 전원 제어(`P8` 경수면 / `DPMS-Off DeepSleep`), `Direct-NVMe` 원시 파티션 `io_uring O_DIRECT`, 향후 함께 구동할 **`ROS 2 Jazzy`** 모두 네이티브 `Ubuntu 24.04 LTS`에서 제 성능을 낸다.

### 3.2 `daehan-4070s` 라이브 실측 하드웨어 및 디스크 지도 (`E3` 확인 완료)

| 구성 요소 | `daehan-4070s` 실측 사양 (`E3`) | `HPE-BrainOS` 아키텍처에 미치는 실질 영향 |
|---|---|---|
| **OS 및 커널** | `Ubuntu 24.04.5 LTS` · **`Linux 7.0.0-44-generic`** (UEFI GRUB Windows 11 듀얼부트, `SecureBoot = False`) | `CONFIG_SCHED_CLASS_EXT=y`, `CONFIG_HUGETLBFS=y`, `CONFIG_PSI=y`, `CONFIG_IO_URING=y`, `CONFIG_SECURITY_LANDLOCK=y` **5대 커널 기능 전원 기본 활성 확인** |
| **외장 GPU** | **`NVIDIA GeForce RTX 4070 SUPER`** (`12,282 MiB`, 여유 `11,621 MiB` → 가용 `~10.8 GiB`, Ada `SM89`, `504 GB/s`, 드라이버 `595.112.07`, **`PCIe Gen4 x16`**) | `8 GiB` 노트북 대비 핫 Expert 가용 VRAM이 `3.23 GiB → ~7.7 GiB`로 `2.4배` 확대. **라우팅 Expert 상위 `~48~55%`를 VRAM에 상주시켜 활성 요청의 `80%+`를 GPU 단독 처리** |
| **CPU 및 SIMD** | **`Intel Core i7-11700K @ 3.60GHz`** (`Rocket Lake`, `8C/16T`, **`16 MiB L3`**, **`AVX-512F/BW/VL/VBMI/VBMI2/VNNI`** 활성) | `16 MiB L3`에 `1.58-bit` 상시 파수꾼 상주 가능. 특히 **`AVX-512 VBMI`(`vpermb` 64바이트 인레지스터 LUT)와 `AVX512_VNNI`**를 지원해 기존 `AVX2`(`256-bit`) 대비 콜드 `1.65-bit` LUT 연산 처리량 대폭 상승 |
| **시스템 RAM** | **`32 GiB` 듀얼채널 `DDR4-3200`** (`2 × 16 GiB`, 여유 `29 GiB`, 스왑 `0 B`, 이론 `51.2 GB/s` · 실효 **`~44 GB/s`**) | 초기 임시 가정(`DDR5 64 GB/s`)보다 대역폭이 낮아 동질 `Q4.5` 오프로드(`B1`)는 더 심한 병목을 겪는 반면 **`1.65-bit` 압축(`콜드 RAM ~3.5~3.8 GB`) + `12 GiB` VRAM 핫 피질 결합의 상대 가속 이점은 오히려 더 커짐** |
| **루트 & 해마 SSD** | **`Samsung 970 EVO Plus 1TB` (`PCIe Gen3 x4`, 실효 순차 `~3.5 GB/s`, `600 TBW`)**<br>- `nvme0n1p6`: **`456 GiB` `Btrfs`** (`@`, `@home`, `@snapshots`)<br>- `nvme0n1p7`: **`128 GiB` 원시 파티션** (`PARTLABEL=daehan-hippocampus`, `2 MiB` 물리 정렬) | 파일시스템 오버헤드가 전혀 없는 **`128 GiB` 전용 Direct-NVMe 해마 슬랩 공간(`Qwen3.6` 기준 약 `1,200만 토큰` 분량 영구 KV 수용)** 확보 완료. `Gen3 3.5 GB/s`(`2 MB`당 `~0.57 ms`) 특성에 맞춰 선행 프리페치 거리를 `l -> l+3..4`로 넓혀 지연 은폐 |
| **네트워크 & 전원** | 유선 `eno1` 고정 사설 IP (`Wake-on: g` 및 `wol-eno1.service` 활성) + Tailscale 메시 VPN (`ssh daehan-4070s`) | 원격 SSH 즉시 접속 및 절전(`S3`) 상태 매직 패킷 원격 기상 지원 (완전 종료 `S5` WOL은 추후 BIOS `Power On By PCI-E` 1회 활성화 시 작동) |

---

## 4. 정량 반증(`E2`) 핵심 수치 및 기각·확정 원장

### 4.1 16-시드 디지털 트윈 반증 결과 요약 (`E2` 통과 기준선)
[`probe_brain_os_v3.py`](../experiments/tf_20261213_brain_os_v3/probe_brain_os_v3.py)에서 8종 물리·수치 불변량(`8/8 PASS`)과 4종 비정상 스트레스(`PSI -40%`, `60 fps` 폭주, `KL +25%` 오차, 복합 스트레스)를 검증한 핵심 지표는 다음과 같다. *(참고: `4070 Super` 열은 임시 `DDR5/Gen4` 가정 당시 `5.01 ms` 수치이며 다음 단계 첫 작업인 `Step 0`에서 위 `3.2절` 실측 `DDR4-3200 / Gen3 / AVX-512` 값으로 재보정할 예정이다.)*

- **`8 GiB` 노트북 기준 (`Profile-Host-3070Ti`, `E2`)**:
  - 레이어 스왑(`B0`): `Q-ETPOT 720.52 ms` (PCIe 및 페이지 캐시 스래싱으로 붕괴)
  - 동질 `Q4.5` 분할(`B1`, `Fiddler`+`Quest` 기준선): `Q-ETPOT 41.62 ms`, 콜드 RAM `12.26 GB`, NVMe 쓰기 `111.28 GB/day` (기대 수명 `14.8년`)
  - 코랩 고정 `λ` 라우터(`B2`): 평시 `19.63 ms`, 복합 스트레스 시 NVMe 쓰기 **`102.58 GB/day` 폭주** (수명 보호 실패)
  - **`HPE-BrainOS` 통합(`C_win`)**: `30.5B` 기준 **`Q-ETPOT 7.20 ms`** (`Raw 5.75 ms`, `B1` 대비 **`5.78배` 가속**, Wilcoxon `p = 0.000482`), `Qwen3.6-35B` 반영 시 **`5.61 ms`**, 콜드 RAM `3.81~4.37 GB`, 일일 NVMe 쓰기 **`6.57 GB/day` (기대 수명 `250.3년`)**.

### 4.2 기각된 가설 및 대안 목록 (Rejection Ledger)

| 기각 항목 | 기각 사유 요약 |
|---|---|
| **백지(Scratch) OS 커널 자체 제작** | 외장 GPU(`nvidia.ko`) 드라이버 장벽과 PyTorch/CUDA 학습 생태계 단절로 본질 도달 불가 |
| **거대 멀티모달 모델 백지 사전학습** | 단일 코랩 GPU 한도를 수천 배 초과하므로 오픈 본체 동결 + 조절 신경계(`~15M`) 이식으로 전환 |
| **단순 프로세스 우선순위(`nice`) 기반 대형 모델 구동론** | 물리 메모리 총량은 늘지 않으므로 '모델 내부 희소성·활성 경로를 아는 비대칭 배치'로 인과 재정립 |
| **코랩 고정 스칼라 `λ` 오프라인 라우터 (`B2`)** | 로컬 전경 앱 `PSI` 경합 및 감각 폭주 시 실시간 자원 가격을 반영하지 못해 SSD `TBW` 한도 붕괴 |
| **콜드 Expert 동질 `Q4.5` RAM 상주 (`B1` / `A1`)** | 콜드 RAM이 `11.9~12.3 GB`로 비대해지고 CPU 메모리 대역폭(`DDR4/DDR5`) 병목으로 지연 `2.3~5.7배` 악화 |
| **`DeepSeek-VL2` 백본 후보** | 기본 컨텍스트 `4K` 한계로 `128K~1M` 장기 해마 설계와 양립 불가 |
| **`DHSLAB01` (`1 Expert = 1 Slab`, `2 MiB` 개별 정렬)** | `40L × 256E = 10,240`개 Expert에서 `MAX_SLABS(4096)` 초과 및 `2 MiB` 패딩 손실(`~46%`) 발생 |

### 4.3 확정된 아키텍처 결정 및 남은 검증 과제 원장 (Decision Ledger)

| ID | 설계 항목 | 현재 상태 | 확정 내용 및 후속 검증 경로 |
|---|---|---|---|
| **D-01** | 주력 멀티모달 MoE 백본 | **확정** | `Qwen/Qwen3.6-35B-A3B` (`Apache-2.0`, `40L×256E`, `3:1 Gated DeltaNet + MTP + 27L ViT`) 채택 + `Qwen4-35B-A3B`(`20.5B PLE`) 호환용 `PleLookupPort` 예약 |
| **D-02** | 슬랩 바이너리 포맷 | **확정** | `DHSLAB02`: `40`개 레이어 단위 `2 MiB` 정렬 슈퍼슬랩 + 내부 `64 B` 정렬 `ExpertSubSlice` 테이블 |
| **D-03** | 크레이트 및 안전성 경계 | **확정** | `7-Crate` 구조: 코어 `forbid(unsafe)` 유지, 호르몬 제어기는 `daehan-core`, GPU·Pinned-DMA는 신설 `daehan-cortex-gpu`(`--mode sim` 지원)로 격리 |
| **D-04** | 주력 실물 검증 타겟 | **구축 완료 (`E3`)** | `daehan-4070s` (`i7-11700K AVX-512` + `RTX 4070 SUPER 12 GiB` + `32 GiB DDR4-3200` + `Ubuntu 24.04.5 LTS` `7.0.0-44-generic` + `456 GiB Btrfs` + `128 GiB Direct-NVMe 해마`) |
| **D-05** | CPU 콜드 피질 SIMD 계층 | **실측 완료 (`E3`)** | `i7-11700K` 8C 실측 **`AVX-512 VBMI+VNNI` `7,176.82 GOPS @ 4.40 GHz`(`Q4` FMA `248.42 GOPS` 대비 `28.89x`)** 및 비특권 `MADV_HUGEPAGE` `45.40 GB/s` 입증 완료; `daehan-slab` 런타임 디스패치로 구현 |
| **D-06** | 해마 프리페치 및 `DeltaNet` 정합 | **계약 확정 (`E3`/`E2`)** | `970 EVO Plus` 콜드 `2.740 GB/s`(`0.7654 ms/2 MiB`) 실측 반영 `l -> l+3..4` 프리페치, 루트 Btrfs `zstd` 우회용 `/dev/nvme0n1p7` `udev 0660` 강제, 슬랩 푸터 `30L DeltaNet` 요약 + `CacheBlend 8~15%` 결합 |
| **D-07** | 수면 증류 무표류 및 2단 전원 | **계약 확정 (`ETHOS`)** | 신생 마이크로 Expert는 **`Attn(40)` 이후 `MoE(40)` 슬롯 한정**(하류 KV 표류 `0.0`); `P8 14.93W`(`0.1155 ms` 기상) + `DPMS-Off DeepSleep` 복원 시 **1-블록 더미 PTX `P0` 킥**으로 `P2 Gen2` 스톨(`1.70s`) 차단 |

---

## 5. 확정 진행 현황 및 구현 진입 경로

1. **완료 (`E3` + `camera-ready` `10/10 PASS`)**: `daehan-4070s` 비파괴 `E3` 마이크로벤치 실측 보정([`decision_card.md`](../experiments/tf_20261214_brain_os_v31/decision_card.md)), `H1~H5` Holm `p_adj = 0.002412` `/evidence-forge` `camera-ready` 승격([`tables_figures.md`](../experiments/ef_20261214_brain_os_v31/derived/tables_figures.md)), [`ETHOS.md`](ETHOS.md) · [`BRAIN-OS-Deep-Design.md`](BRAIN-OS-Deep-Design.md) · [`BRAIN-OS-Literature-Review.md`](BRAIN-OS-Literature-Review.md) `v3.1` 정식 동기화 완료.
2. **현재 단계 (`openspec/` v2.0 잠금 → `7-Crate` Phase 1 구현)**: `DHSLAB02` 슈퍼슬랩, `AVX-512 VBMI/VNNI` + `AVX2` 콜드 피질, `10 ms` 4-큐 Lyapunov 호르몬 제어기(`36` 골든 벡터 동치), `daehan-cortex-gpu`(`HotCortexPort` 비동기 `40×8KB` Pinned-DMA + PTX `P0` 킥 + `SimHotCortex`) 스펙 잠금 후 Phase 1 코드 구현 및 `daehan-4070s` 실물 `E3` 검증으로 직행한다.
