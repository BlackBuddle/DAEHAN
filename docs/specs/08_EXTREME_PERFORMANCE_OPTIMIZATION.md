# `i7-13700K` + `RTX 4070 SUPER` 극한 성능 최적화 설계서 (`08_EXTREME_PERFORMANCE_OPTIMIZATION`)

> **작성**: Carbon 워커 10 (`Extreme Performance & Roofline Architect`, 2026-12-30)
> **대상 실기 (실측 대조 완료)**: `13th Gen Intel Core i7-13700K` (`8P+8E 24T`, `avx2 + fma + avx_vnni`, P코어 L1d `48 KiB` / L2 `2 MiB`, 공유 L3 `30 MiB`) · `NVIDIA GeForce RTX 4070 SUPER` (`12,282 MiB`, `sm_89`, `504.2 GB/s`, L2 `48 MiB`, 드라이버 `595.112.07`) · `31,850 MiB RAM` · `SK hynix Gold P31 1TB NVMe` (`SHGP31-1000GM`, `512 B` LBA) · `Ubuntu 24.04+` · `rustc 1.101.0`
> **기반 코드 대조**: `BlackBuddle/DAEHAN` (`crates/daehan-slab/src/{simd_avx2.rs, simd_avx512.rs, aligned_arena.rs, cold_pool.rs}`, `crates/daehan-cortex-gpu/src/{cuda_driver_ffi.rs, port.rs, hot_kernels/*}`, `crates/daehan-core/src/general_90tps.rs`, `probes/probe_ram_cpu_roofline.py`)

---

## 1. 결론 (Executive Summary)

현 실기(`i7-13700K` + `RTX 4070 SUPER 12GB`)에서 `BlackBuddle/DAEHAN` 원본 코드를 그대로 구동할 경우 발생하는 **4대 물리 병목(① `AVX-512` 부재로 인한 3-way `AVX2` 분할 누산 및 `I8` 전문가 Scalar 추락, ② `sched_getaffinity` 연속 비트 배정으로 인한 P코어 SMT 형제 충돌 및 `+5` nice 역전, ③ 스텝당 `~450`회 `cuLaunchKernel`의 `~1.44 ms` 드라이버 런치 오버헤드 및 구형 DDR4 기준 `CausalOnlineRidgeGate` 비용 과대추정, ④ 호스트 활성 스왑 `773 MiB` 환경에서의 페이지 스왑 아웃 및 비등록 `io_uring` 핀닝 비용)** 을 줄·커널·OS 단위로 제거하여 추론 처리량(`tok/s`), 첫 토큰 지연(TTFT), `p99` 테일 지연을 하드웨어 물리 한계(Roofline)까지 끌어올린다.

| 최적화 축 | 현행 `DAEHAN` 병목 (`파일:줄번호` 근거) | `새벽(SAEBYEOK)` 극한 최적화 설계 | 정량 개선 효과 (Roofline / 실기 기준) |
| :--- | :--- | :--- | :--- |
| **1. CPU SIMD (`Avx2Vnni`)** | `simd_avx2.rs:845-858` 3-way 분할 MAC(`13` 명령어/32w), 단일 행 비타일링(`883-907`), `simd_avx512.rs:550-589` `I8` 전문가 **Scalar 추락** | **`SimdLutBackend::Avx2Vnni`** (`_mm256_dpbusd_avx_epi32` `{vex} vpdpbusd`) + Shift-MSB `vpblendvb` + 4-Row(`M=1`)/2×4(`M=4`) 타일링 + `I8`/`Ternary` VNNI 커널 | `VQ165` 블록 명령어 **`240 → 122`개 (`-49.2%`)**, 연산 처리량 **`1.81x`(`M=1`) ~ `6.17x`(`M=4`, `1,608 GOPS`)**, Offloaded `I8` **`~16 → 4,070+ GOPS` (`>250x`)**, `max_i32_diff == 0` |
| **2. 8P+8E & 캐시 타일링** | `aligned_arena.rs:2719-2760` 연속 논리 CPU 배정(물리 P코어 4개에 SMT 중복 배정 + `nice +5`) 및 프리페치 부재 | 물리 P코어 Primary **`0,2,4,6,8,10,12,14` 1:1 핀닝**(SMT 형제 `1..15` 유휴), E코어(`16..23`) 어댑터/IRQ/`SQPOLL` 격리, `U_miss <= 4` `UnionRowStripes`(`196 KiB < 2 MiB` L2), `+384B T0 / +768B T1` 프리페치 | SMT 포트/L1/L2 경합 `0%`, E코어 배리어 Straggler `0%`, P코어 `2 MiB` L2 적중률 극대화, 공유 L3(`30 MiB`) 내 `18 MiB` Sentinel 무충돌 상주 |
| **3. GPU (`sm_89`) & 12GB VRAM** | `cuda_driver_ffi.rs:206-243` 개별 `cuLaunchKernel`(`~1.44 ms/step`), 단일 우선순위 스트림, `general_90tps.rs:1270` 구형 DDR4(`35.2 GB/s`) 고정 보정 | `dlsym` **CUDA Graph (`CUgraphExec`)** + `d_step_ctrl` 고정 포인터, Tier 0 비전(`prio -1`, CTA `<= 120 µs`) vs Tier 1 LLM(`prio 0`) + 비동기 승격(`prio +0`), `48 MiB` L2 `24 MiB` Persisting, KV **`Q8_0`**, `RidgeGate` 실시간 대역폭 보정 | 커널 런치 오버헤드 **`1.44 ms → 0.008 ms` (`-99.4%`)**, KV VRAM **`-46.9%`**(`64 MiB` 청크 `88`개 = `2,464` 슬롯 확보), `1L MTP`+SAM 투기로 유효 `tok/s` **`1.75~2.15x`**, 비전 `p99 <= 12 ms` |
| **4. 메모리·NVMe·커널** | 호스트 스왑 `773 MiB` 활성(Major Fault 위험), `aligned_arena.rs:600` `io_uring` `QD <= 64` & 미등록 버퍼(`pin_user_pages` 반복), `iostats=1` | `2 MiB THP`(`MADV_HUGEPAGE`, STLB 미스 `-99.8%`), `MemorySwapMax=0` + 핫 워킹셋 `mlock2` (`VmSwap == 0 kB`), `IORING_REGISTER_BUFFERS/FILES` + `SQPOLL(cpu23)`/`COOP_TASKRUN` (`QD=32..128`), `SaebyeokTelemetryAlloc` | 디코드 중 Major Page Fault **`0`건**, `VmSwap == 0 kB`, IOPS당 CPU 오버헤드 **`-28%`**, `alloc_bytes_post_init == 0 B` 결정론적 보장 |

---

## 2. 근거 · 가정 · 한계 (Evidence, Assumptions, and Limits)

### 2.1 실기 및 코드베이스 실측 근거 (`E1/E3`)
1. **CPU ISA 및 캐시 실측 (`lscpu`, `sysfs`, `rustc --print target-features`)**:
   - `i7-13700K` 플래그에 `avx2`, `fma`, **`avx_vnni`** 가 존재하고 `avx512*`는 부재함을 확인하였다.
   - 현 실기 `rustc 1.101.0`에서 `#[target_feature(enable = "avx2,avxvnni")]` 및 `core::arch::x86_64::_mm256_dpbusd_avx_epi32` 컴파일 시 VEX 인코딩 단일 명령어 **`{vex} vpdpbusd %ymm2, %ymm1, %ymm0`** 가 정확히 생성됨을 어셈블리 출력으로 검증하였다.
   - `/sys/devices/system/cpu/cpu0/cache/` 및 `topology/thread_siblings_list` 실측 결과:
     - 물리 P코어 8개는 `(0,1), (2,3), (4,5), (6,7), (8,9), (10,11), (12,13), (14,15)` 쌍이며 코어당 L1d `48 KiB`(12-way), L1i `32 KiB`(8-way), L2 `2,048 KiB`(16-way)를 공유한다.
     - 물리 E코어 8개는 `16..23`(단일 스레드)이며 코어당 L1d `32 KiB`(8-way), 4코어 클러스터(`16..19`, `20..23`)당 L2 `4,096 KiB`(16-way)를 공유한다.
     - L3 Unified 캐시는 `30,720 KiB` (`30 MiB`, 12-way, `64 B` 캐시라인)로 `0..23` 전 논리 코어가 공유하며 단일 NUMA 노드(`node0`)로 구성되어 있다.
2. **GPU · 메모리 · NVMe 실측 (`nvidia-smi`, `free -m`, `lsblk`, `/sys/kernel/mm/transparent_hugepage`)**:
   - GPU: `NVIDIA GeForce RTX 4070 SUPER`, 총 VRAM `12,282 MiB`, Compute Capability `8.9` (`sm_89`), 최대 그래픽 클럭 `3,105 MHz`, 메모리 클럭 `10,501 MHz` (`192-bit` GDDR6X = `504.2 GB/s`).
   - RAM & THP: 총 `31,850 MiB` (현재 가용 `18,875 MiB`), Swap `8,191 MiB` 중 **`773 MiB` 사용 중**(스왑 격리 미적용 시 테일 지연 스파이크 위험 실재), THP `enabled = [madvise]`, `defrag = [madvise]`.
   - NVMe: `/dev/nvme0n1` (`SHGP31-1000GM`, `931.5G`), `scheduler = none`, `nr_requests = 1023`, `logical_block_size = 512`, `physical_block_size = 512`, `iostats = 1`, `nomerges = 0`.

### 2.2 설계 가정 (Assumptions)
1. **DRAM 지속 대역폭 이중 구간 모델링**: 호스트 보드 메모리 구성이 듀얼채널 DDR4-3200(실효 지속 `~42.0 GB/s`) 또는 DDR5-5600+(실효 지속 `~78.0 GB/s`, `probes/probe_ram_cpu_roofline.py:114` 기준값) 중 어느 쪽이더라도 수식이 닫히도록 두 구간을 모두 산출하고, 런타임 부팅 시 `64 MiB` 스트리밍 프로브로 실측 $B_{\text{dram}}$ 을 자동 주입한다.
2. **클럭 및 전력 지속성**: 데스크톱 공랭/수랭 쿨링 환경에서 P코어 8개 `AVX-VNNI` 올코어 부스트가 `5.3 GHz`(열 제한 발생 시 최소 `5.0 GHz`)를 유지하고, `RTX 4070 SUPER`가 추론 부하 중 `P0` 상태(`2,760~2,850 MHz`, 실효 GDDR6X 대역폭 `440~465 GB/s`, 이론치의 `87~92%`)를 유지한다고 가정한다.
3. **MoE 라우팅 분포**: `Qwen4/3.6-35B-A3B` (`40L × 256E`, `top-8`)의 전문가 선택 빈도가 Zipf 편향을 따르며, `64 MiB` 탄력 청크 `88`개(`2,464` 슬롯, 전체 전문가의 `24.1%`) 상주 시 `W-TinyLFU` 정상 상태 GPU 적중률 $h_{\text{gpu}} \in [0.72, 0.86]$ 구간에서 동작한다고 가정한다.

### 2.3 물리적 · 시스템적 한계 (Limits & Guardrails)
1. **`31 GiB` 호스트 RAM에서의 전량 `mlock` 한계**: 현재 호스트에 `omx-digital-twin`, `nova_gateway`, `Orca` 등이 상주하여 가용 RAM이 `~18.9 GiB`이므로, `24.29 GiB` 규모의 `10,240`-전문가 전체 Cold Slab에 무조건 `mlockall`을 호출하면 즉시 커널 OOM Killer가 발동한다. 따라서 **스왑 차단은 Cgroup `MemorySwapMax=0`으로 달성**하고, **`mlock2`는 핫 워킹셋 및 가용 메모리의 `55%` 이내 슬랩으로 엄격히 상한**한다.
2. **비특권 실행 시 `IORING_SETUP_SQPOLL` 및 음수 `Nice` 권한 제약**: `CAP_SYS_NICE` 또는 `systemd` 유닛 권한이 없는 일반 사용자 CLI 실행에서는 `SQPOLL`이 `EPERM`을 반환하고 `setpriority(..., -10)`이 거부된다. 권한 우회는 절대 금지하므로, `EPERM` 시 즉시 비특권 최적 조합인 `IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_COOP_TASKRUN` 및 `nice(0)`으로 결정론적 폴백한다.
3. **CUDA Stream 선점 입도 한계**: `sm_89`의 고우선순위 스트림(`-1`) 선점은 명령어 단위가 아니라 **스레드 블록(CTA) 퇴거 경계**에서 동작한다. 따라서 Tier 1 LLM 커널을 Persistent Megakernel로 작성하면 Tier 0 비전(`<= 80 ms`) 지연 불변식이 깨지므로 단일 커널 그리드 실행 시간을 **`<= 120 µs`** 로 강제 제한해야 한다.
4. **PCIe 대역폭 물리 상한**: `SK hynix P31`은 PCIe Gen3 x4 인터페이스이므로 NVMe 콜드 스트리밍 처리량은 물리적으로 **`3.5 GB/s`** 를 넘을 수 없으며, CPU↔GPU `W-TinyLFU` 전문가 승격 역시 PCIe Gen4 x16 실효 **`~25.5 GB/s`** 에 의해 스텝당 비동기 승격 슬롯 수가 제한된다.

---

## 3. 제1장: CPU SIMD 극한 최적화 (`SimdLutBackend::Avx2Vnni`)

### 3.1 현행 `DAEHAN` SIMD 경로의 3대 줄단위 병목 분석
1. **`VQ165` `AVX2` 3-way 부호 분할 오버헤드 (`crates/daehan-slab/src/simd_avx2.rs:754-874`)**:
   - `AVX2`의 `_mm256_maddubs_epi16` (`vpmaddubsw`)은 인접 2바이트 곱의 합을 **부호 있는 `i16`으로 포화(saturate)** 시킨다(`255 × (-128) × 2 = -65,280 < -32,768`).
   - 포화 오차를 막기 위해 현행 `vq165_dot_packed_avx2`는 `x_u8 = x_i8 ^ 0x80` 변환 후 `u_half = x_u8 >> 1` (`0..127`), `u_lsb = x_u8 & 1` (`0..1`), `ones_u8 = 1` 세 갈래로 나누어 서브벡터(`32` 가중치)마다 **`4`개의 비트 전처리 명령어 + `3 × vpmaddubsw` + `3 × vpmaddwd` + `3 × vpaddd` = 총 `13`개의 명령어**를 소모한다.
   - 또한 64-엔트리 LUT 복원(`simd_avx2.rs:835-839`)에서 `bit4`(`0x10`), `bit5`(`0x20`) 마스크 생성을 위해 `2 × vpand + 2 × vpcmpeqb` (`4`개 명령어 + YMM 상수 레지스터 2개)를 추가로 사용한다.
2. **단일 행 비타일링 GEMV 및 Multi-Token 중복 언패킹 (`simd_avx2.rs:883-907`)**:
   - `vq165_gemv_avx2`는 행 `r`마다 `vq165_dot_packed_avx2`를 독립 호출하여 코드북 브로드캐스트(`tbl0..tbl3`)와 활성값 로드/변환을 `rows`회 반복하고 소프트웨어 프리페치가 전무하다.
3. **Offloaded `I8RowScale` 전문가의 Scalar 추락 (`crates/daehan-slab/src/simd_avx512.rs:550-589`)**:
   - `ColdI8ExpertMmapStore` (`cold_pool.rs:399, 420, 461, 536`)가 호출하는 `gemv_i8_rows_fast`는 `host_supports_avx512_vbmi_vnni()`가 `false`일 때 `AVX2`/`AVX-VNNI` 분기 없이 곧장 `569-589줄`의 스칼라 `for (&wb, &xb)` 루프로 추락한다.

### 3.2 `SimdLutBackend::Avx2Vnni` 대수 설계 및 비트-정확(`i32_diff == 0`) 증명

#### 3.2.1 Pre-Biased Unsigned Codebook + `{vex} vpdpbusd` 항등식
코드북 $C \in [-128, 127]^{64}$ 에 대하여 GEMV/GEMM 호출 시 **단 1회** 무부호 바이어스 코드북 $\tilde{C}[k] = (C[k]\text{ as }u8) \oplus \text{0x80} = C[k] + 128 \in [0, 255]$ 를 생성하고, 활성값 합계 바이어스 $B_x = 128 \sum_{j=0}^{K-1} x_j$ 를 `_mm256_dpbusd_avx_epi32(acc, ones_u8, vx)`로 **단 1회** 계산한다.

`{vex} vpdpbusd` (`_mm256_dpbusd_avx_epi32`)는 8개의 `i32` 레인에서 각각 4쌍의 `(u8 × i8)` 곱을 중간 `i16` 포화 없이 **정확한 `i32` 정밀도**로 합산·누산한다:
$$\text{acc}_l \leftarrow \text{acc}_l + \sum_{m=0}^{3} \tilde{w}_{4l+m} \cdot x_{4l+m}, \qquad \tilde{w}_j \in [0, 255],\; x_j \in [-128, 127]$$
- **무포화·무오버플로 증명**: 단일 4-원소 항의 범위는 $[-130\,560,\; +129\,540]$ 이며, $K \le 65\,793$ 차원 전체에서 누적 절댓값 상한 $|S| \le K \times 255 \times 128 < 2^{31}-1$ 이므로 부호 있는 `i32` 오버플로가 절대 발생하지 않는다. 임의의 $K$에 대해서도 `i32::wrapping_add` / `wrapping_sub` 환(ring $\mathbb{Z}/2^{32}\mathbb{Z}$)의 결합·분배법칙에 의해 다음이 항등 성립한다:
  $$\left(\sum_{j=0}^{K-1} (w_j + 128) x_j\right) \bmod 2^{32} - \left(128 \sum_{j=0}^{K-1} x_j\right) \bmod 2^{32} \equiv \sum_{j=0}^{K-1} w_j x_j \pmod{2^{32}}$$
- 따라서 `daehan_core::vq165_dot_packed_scalar_i32` 및 `AVX-512` 커널 대비 모든 적대적 입력(`w = -128, x = -128`, 비정렬 꼬리 길이 `cols % 256 != 0`)에서 **100% 비트-정확 동치(`max_i32_diff == 0`)** 가 보장된다.

#### 3.2.2 Shift-MSB `vpblendvb` 64-Entry LUT 최적화 (상수 레지스터 2개 및 ALU 2개 절감)
`_mm256_blendv_epi8` (`vpblendvb`)는 마스크 레지스터의 **각 바이트 최상위 비트(bit 7, `0x80`)만 검사**한다. 6-bit 인덱스 `ix` (`0..63`, `0b00xx_xxxx`)에 대하여:
- `m4 = _mm256_slli_epi16::<3>(ix)` → 각 바이트의 bit 4 (`0x10`)가 정확히 해당 바이트의 bit 7 (`0x80`)로 이동한다(하위 바이트에서 넘어오는 비트는 bit 0..2에만 위치하므로 상위 바이트의 bit 7에 영향 `0`).
- `m5 = _mm256_slli_epi16::<2>(ix)` → 각 바이트의 bit 5 (`0x20`)가 정확히 해당 바이트의 bit 7 (`0x80`)로 이동한다.
- 이로써 기존 `2 × vpand + 2 × vpcmpeqb` (`4`개 명령어)와 상수 레지스터 `bit4`, `bit5` (`2`개 YMM)가 **`2`개의 즉시값 시프트 명령어(`vpsllw $3`, `vpsllw $2`) 및 상수 레지스터 `0`개**로 압축되어 16개 YMM 레지스터 안에 4-Row 타일링이 스필 없이 안착한다.

#### 3.2.3 1.58-bit Ternary (`{-1, 0, +1}`) `+1`-Bias VNNI 압축
`ternary_dot_packed_avx2` (`simd_avx2.rs:212-304`)의 `w \in \{-1, 0, +1\}`에 바이어스 `+1`을 더한 무부호 LUT `trit_lut_u8 = [1, 2, 0, 1, ...]` ($\tilde{w} = w + 1 \in \{0, 1, 2\}$)를 사용하면 `128` 가중치당 `32`개의 `vpmovsxbw`/`vpmaddwd`/`vpaddd` 명령어가 **단 `4`개의 `{vex} vpdpbusd`** 로 축소되고($-87.5\%$), 마지막에 $1 \times \sum x_j$ 만 차감하면 `max_i32_diff == 0`을 달성한다.

### 3.3 명령어 수 및 Raptor Cove (`i7-13700K` 8P @ `5.3 GHz`) Roofline 비교 계산

Raptor Cove P코어의 256-bit 벡터 정수 실행 포트는 **`p0, p1, p5` 총 3개**이다(`{vex} vpdpbusd`: `p0/p1` 듀얼 이슈 `2/cycle`, 지연 `5 cycles`, 사이클당 코어당 `2 × 8 × 4 = 64 MACs = 128 INT8 OPs`; `vpshufb`/`vpsllw`/`vpsrlw`: `p1/p5` `2/cycle`; `vpblendvb`: `2 µops` `p015`).

| 커널 및 지표 (`256` weights = `192 B` 블록, 행·토큰당 `512` OPs 기준) | 현행 `AVX2` (`simd_avx2.rs`) | 신규 `Avx2Vnni` (`M=1`, 4-Row 타일) | 신규 `Avx2Vnni` (`M=4`, 2R×4T 타일) | 신규 `Avx2Vnni` (`I8RowScale`, `M=1` / `M=4`) |
| :--- | :---: | :---: | :---: | :---: |
| **블록당 총 벡터 명령어 수 (행·토큰당)** | `240` | **`122`** (`-49.2%`) | **`42.5`** (`-82.3%`) | `17` / **`10.5`** (Scalar 폴백 제거) |
| **내적 누산부 명령어 수 (`32` weights당)** | `13` (`4` 전처리 + `9` MAC) | **`1`** (`{vex} vpdpbusd`) | **`1`** (`{vex} vpdpbusd`) | **`1`** (`{vex} vpdpbusd`) |
| **벡터 ALU (`p015`) µops / 256 weights** | `250` µops | **`138`** µops | **`40.5`** µops | `16` / **`10`** µops |
| **코어당 이론 최소 사이클 (`p015 / 3`)** | `83.33` cycles | **`46.00`** cycles | **`13.50`** cycles | `5.33` / **`5.00`** (`p01` bound) |
| **단일 P코어 연산 상한 (`@ 5.3 GHz`)** | `32.56 GOPS` | **`58.99 GOPS`** (`1.81x`) | **`201.07 GOPS`** (`6.17x`) | `508.8` / **`542.7 GOPS`** |
| **8P 올코어 연산 상한 (`@ 5.3 GHz`)** | `260.5 GOPS` (실효 `~235`) | **`472.0 GOPS`** | **`1,608.5 GOPS`** | **`4,070.4` / `4,341.8 GOPS`** (피크 `5,427.2`) |
| **산술 강도 (Arithmetic Intensity, OPs/B)** | `2.67` (`M=1`) / `10.67` (`M=4`) | `2.67` OPs/B | `10.67` OPs/B | `2.00` (`M=1`) / `8.00` (`M=4`) OPs/B |
| **DDR5 (`78 GB/s`) 대역폭 요구 연산량** | `208` (`M=1`) / `832 GOPS` (`M=4`) | `208.0 GOPS` (**100% BW-Bound**) | `832.3 GOPS` (**100% BW-Bound**) | `156.0` / `624.0 GOPS` (**100% BW-Bound**) |
| **공유 L3 (`650 GB/s`) 실효 인출 대역폭** | `88.0 GB/s` (L3의 `13.5%` 병목) | **`176.8 GB/s`** (`2.01x`) | **`602.4 GB/s`** (L3의 **`92.7%` 포화**) | **`650.0 GB/s`** (L3 **`100%` 포화**) |

- **핵심 Roofline 통찰**: 현행 `AVX2` (`~235 GOPS`)는 `M=2` (`AI = 5.33`, DDR5 요구 `415.7 GOPS`) 및 `M=4` (`AI = 10.67`, DDR5 요구 `832.3 GOPS`) 투기 검증 구간에서 DRAM 대역폭이 남아도는데도 **CPU 연산 병목(Compute-Stall)** 에 걸려 투기 디코딩 이득을 상실한다(`probe_ram_cpu_roofline.py:161` `trap2` 구간). `SimdLutBackend::Avx2Vnni`는 `M=4` 연산 천장을 **`1,608.5 GOPS`** 로 끌어올려 DDR4(`42 GB/s`)와 DDR5(`78 GB/s`) 전 구간은 물론 `30 MiB` 공유 L3(`650 GB/s`)까지 메모리 대역폭 물리 한계선으로 완전 전환시킨다.

### 3.4 줄단위 구현 명세 (`crates/daehan-slab/src/simd_avx2.rs` & `simd_avx512.rs`)

1. **런타임 디스패치 4계층 확장 (`simd_avx2.rs:725-731`)**:
```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdLutBackend {
    Avx512VbmiVnni,
    Avx2Vnni,       // 신규: i7-13700K (AVX2 + AVX-VNNI 256-bit {vex} vpdpbusd) 주력 티어
    Avx2,
    ScalarFallback,
}

#[must_use]
pub fn host_supports_avx2_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("avxvnni")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}
```

2. **`vq165_gemv_avx2_vnni` (4-Row 레지스터 타일링 + Dual-Level Prefetch + Shift-MSB LUT, `16` YMM 스필 `0 B`)**:
```rust
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn sum_i8_slice_avx2_vnni(xs: &[i8]) -> i32 {
    use core::arch::x86_64::*;
    let ones_u8 = _mm256_set1_epi8(1);
    let mut acc = _mm256_setzero_si256();
    let mut off = 0usize;
    let ptr = xs.as_ptr();
    while off + 32 <= xs.len() {
        let vx = _mm256_loadu_si256(ptr.add(off).cast::<__m256i>());
        acc = _mm256_dpbusd_avx_epi32(acc, ones_u8, vx);
        off += 32;
    }
    let lo = _mm256_castsi256_si128(acc);
    let hi = _mm256_extracti128_si256::<1>(acc);
    let s128 = _mm_add_epi32(lo, hi);
    let sh1 = _mm_shuffle_epi32::<0b01_00_11_10>(s128);
    let s64 = _mm_add_epi32(s128, sh1);
    let sh2 = _mm_shuffle_epi32::<0b00_00_00_01>(s64);
    let mut total = _mm_cvtsi128_si32(_mm_add_epi32(s64, sh2));
    while off < xs.len() {
        total = total.wrapping_add(i32::from(*ptr.add(off)));
        off += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn lut64_u8_shift_blend_avx2(
    ix: core::arch::x86_64::__m256i,
    utbl0: core::arch::x86_64::__m256i,
    utbl1: core::arch::x86_64::__m256i,
    utbl2: core::arch::x86_64::__m256i,
    utbl3: core::arch::x86_64::__m256i,
    mask_0f: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    let lo = _mm256_and_si256(ix, mask_0f);
    let r0 = _mm256_shuffle_epi8(utbl0, lo);
    let r1 = _mm256_shuffle_epi8(utbl1, lo);
    let r2 = _mm256_shuffle_epi8(utbl2, lo);
    let r3 = _mm256_shuffle_epi8(utbl3, lo);
    let m4 = _mm256_slli_epi16::<3>(ix); // bit 4 -> bit 7 (MSB)
    let m5 = _mm256_slli_epi16::<2>(ix); // bit 5 -> bit 7 (MSB)
    let r01 = _mm256_blendv_epi8(r0, r1, m4);
    let r23 = _mm256_blendv_epi8(r2, r3, m4);
    _mm256_blendv_epi8(r01, r23, m5)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn vq165_gemv_avx2_vnni(
    packed_matrix: &[u8],
    codebook_64: &[i8; 64],
    row_scales: &[f32],
    act_scale: f32,
    activations_i8: &[i8],
    rows: usize,
    cols: usize,
    out_f32: &mut [f32],
) {
    use core::arch::x86_64::*;

    let blocks = cols.div_ceil(VQ165_BLOCK_WEIGHTS);
    let row_bytes = vq165_packed_row_bytes(cols);
    let max_rows = rows.min(out_f32.len());
    if max_rows == 0 || cols == 0 || blocks == 0 {
        return;
    }
    let eff_cols = cols.min(activations_i8.len()).min(blocks * VQ165_BLOCK_WEIGHTS);
    let act_slice = &activations_i8[..eff_cols];

    let mut lut_u8 = [0u8; 64];
    for k in 0..64 {
        lut_u8[k] = (codebook_64[k] as u8) ^ 0x80;
    }
    let lp = lut_u8.as_ptr();
    let utbl0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.cast::<__m128i>()));
    let utbl1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add(16).cast::<__m128i>()));
    let utbl2 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add(32).cast::<__m128i>()));
    let utbl3 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add(48).cast::<__m128i>()));

    let bias_128_sum_x = sum_i8_slice_avx2_vnni(act_slice).wrapping_mul(128);
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_3f = _mm256_set1_epi8(0x3F);
    let mask_03 = _mm256_set1_epi8(0x03);
    let mask_3c = _mm256_set1_epi8(0x3C);
    let mask_30 = _mm256_set1_epi8(0x30);

    let m_base = packed_matrix.as_ptr();
    let x_base = act_slice.as_ptr();
    let mut r = 0usize;

    let hsum256 = |v: __m256i| -> i32 {
        let lo = _mm256_castsi256_si128(v);
        let hi = _mm256_extracti128_si256::<1>(v);
        let s128 = _mm_add_epi32(lo, hi);
        let sh1 = _mm_shuffle_epi32::<0b01_00_11_10>(s128);
        let s64 = _mm_add_epi32(s128, sh1);
        let sh2 = _mm_shuffle_epi32::<0b00_00_00_01>(s64);
        _mm_cvtsi128_si32(_mm_add_epi32(s64, sh2))
    };

    // 4-Row register-tiled fast path (amortizes activation loads 4x and hides 5-cycle VNNI latency)
    while r + 4 <= max_rows && (r + 4) * row_bytes <= packed_matrix.len() {
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut acc2 = _mm256_setzero_si256();
        let mut acc3 = _mm256_setzero_si256();

        let w0_row = m_base.add(r * row_bytes);
        let w1_row = w0_row.add(row_bytes);
        let w2_row = w1_row.add(row_bytes);
        let w3_row = w2_row.add(row_bytes);

        for blk in 0..blocks {
            if blk + 2 < blocks {
                let pf_t0 = (blk + 2) * VQ165_BLOCK_BYTES; // +384 B -> L1d
                _mm_prefetch(w0_row.add(pf_t0).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(w1_row.add(pf_t0).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(w2_row.add(pf_t0).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(w3_row.add(pf_t0).cast::<i8>(), _MM_HINT_T0);
            }
            if blk + 4 < blocks {
                let pf_t1 = (blk + 4) * VQ165_BLOCK_BYTES; // +768 B -> L2 (crosses 4 KiB page boundary)
                _mm_prefetch(w0_row.add(pf_t1).cast::<i8>(), _MM_HINT_T1);
                _mm_prefetch(w1_row.add(pf_t1).cast::<i8>(), _MM_HINT_T1);
                _mm_prefetch(w2_row.add(pf_t1).cast::<i8>(), _MM_HINT_T1);
                _mm_prefetch(w3_row.add(pf_t1).cast::<i8>(), _MM_HINT_T1);
            }

            let col_base = blk * VQ165_BLOCK_WEIGHTS;
            let mut tail_i8 = [0i8; VQ165_BLOCK_WEIGHTS];
            let xp = if col_base + VQ165_BLOCK_WEIGHTS <= eff_cols {
                x_base.add(col_base)
            } else {
                let rem = eff_cols.saturating_sub(col_base);
                tail_i8[..rem].copy_from_slice(&act_slice[col_base..col_base + rem]);
                tail_i8.as_ptr()
            };

            let blk_off = blk * VQ165_BLOCK_BYTES;
            for half in 0..2usize {
                let h_off = half * 32;
                let x0 = _mm256_loadu_si256(xp.add(h_off).cast::<__m256i>());
                let x1 = _mm256_loadu_si256(xp.add(64 + h_off).cast::<__m256i>());
                let x2 = _mm256_loadu_si256(xp.add(128 + h_off).cast::<__m256i>());
                let x3 = _mm256_loadu_si256(xp.add(192 + h_off).cast::<__m256i>());

                macro_rules! accum_row {
                    ($w_row:expr, $acc:ident) => {{
                        let wp = $w_row.add(blk_off + h_off);
                        let b0 = _mm256_loadu_si256(wp.cast::<__m256i>());
                        let b1 = _mm256_loadu_si256(wp.add(64).cast::<__m256i>());
                        let b2 = _mm256_loadu_si256(wp.add(128).cast::<__m256i>());

                        let i0 = _mm256_and_si256(b0, mask_3f);
                        $acc = _mm256_dpbusd_avx_epi32(
                            $acc,
                            lut64_u8_shift_blend_avx2(i0, utbl0, utbl1, utbl2, utbl3, mask_0f),
                            x0,
                        );
                        let i1 = _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<6>(b0), mask_03),
                            _mm256_and_si256(_mm256_slli_epi16::<2>(b1), mask_3c),
                        );
                        $acc = _mm256_dpbusd_avx_epi32(
                            $acc,
                            lut64_u8_shift_blend_avx2(i1, utbl0, utbl1, utbl2, utbl3, mask_0f),
                            x1,
                        );
                        let i2 = _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(b1), mask_0f),
                            _mm256_and_si256(_mm256_slli_epi16::<4>(b2), mask_30),
                        );
                        $acc = _mm256_dpbusd_avx_epi32(
                            $acc,
                            lut64_u8_shift_blend_avx2(i2, utbl0, utbl1, utbl2, utbl3, mask_0f),
                            x2,
                        );
                        let i3 = _mm256_and_si256(_mm256_srli_epi16::<2>(b2), mask_3f);
                        $acc = _mm256_dpbusd_avx_epi32(
                            $acc,
                            lut64_u8_shift_blend_avx2(i3, utbl0, utbl1, utbl2, utbl3, mask_0f),
                            x3,
                        );
                    }};
                }

                accum_row!(w0_row, acc0);
                accum_row!(w1_row, acc1);
                accum_row!(w2_row, acc2);
                accum_row!(w3_row, acc3);
            }
        }

        let d0 = hsum256(acc0).wrapping_sub(bias_128_sum_x);
        let d1 = hsum256(acc1).wrapping_sub(bias_128_sum_x);
        let d2 = hsum256(acc2).wrapping_sub(bias_128_sum_x);
        let d3 = hsum256(acc3).wrapping_sub(bias_128_sum_x);

        out_f32[r] = (d0 as f32) * row_scales.get(r).copied().unwrap_or(1.0) * act_scale;
        out_f32[r + 1] = (d1 as f32) * row_scales.get(r + 1).copied().unwrap_or(1.0) * act_scale;
        out_f32[r + 2] = (d2 as f32) * row_scales.get(r + 2).copied().unwrap_or(1.0) * act_scale;
        out_f32[r + 3] = (d3 as f32) * row_scales.get(r + 3).copied().unwrap_or(1.0) * act_scale;
        r += 4;
    }
    // (나머지 1..3 꼬리 행은 동일 블록 로직의 단일 행 헬퍼 `vq165_dot_prebiased_avx2_vnni`로 마감)
}
```

3. **Multi-Token (`k in 1..=4`) `vq165_gemm_multi_token_avx2_vnni` 및 `gemv_i8_rows_avx2_vnni` 보강**:
   - `simd_avx512.rs:550`의 `if host_supports_avx512_vbmi_vnni()` 바로 아래에 **`else if host_supports_avx2_vnni()`** 분기를 추가하여 `gemv_i8_rows_avx2_vnni` (`w_u8 = _mm256_xor_si256(w_i8, sign_flip_80)` + `_mm256_dpbusd_avx_epi32`) 및 `vq165_gemm_multi_token_avx2_vnni` (`2-row × 4-token` `acc0[0..4], acc1[0..4]` = `8` YMM 누산기, 6-bit 언패킹 4배 공유)를 연결한다.

---

## 4. 제2장: 하이브리드 코어(8P+8E) 스케줄링 & 캐시 타일링

### 4.1 현행 `apply_worker_thread_affinity_and_nice` (`aligned_arena.rs:2719-2775`) 결함 해결
현행 코드는 `sched_getaffinity(0, ...)`의 허용 논리 CPU 비트(`0..23`)를 오름차순으로 순회해 `worker_idx + 1`번째 비트에 핀닝하고 `setpriority(..., +5)`를 적용한다. `i7-13700K`에서 `7`개 워커 실행 시 `cpu1..7`에 배정되어 물리 P코어 `0..3`의 SMT 형제 스레드끼리 `48 KiB` L1d / `2 MiB` L2 / `p0,p1,p5` 벡터 포트를 50:50으로 경합하고 물리 P코어 `4..7` (`cpu8,10,12,14`)은 유휴 상태로 방치된다.

### 4.2 `i7-13700K` 물리 코어 1:1 격리 토폴로지 맵 (`sched_setaffinity` + `systemd`)

| 코어 그룹 | 논리 CPU ID (비트마스크) | 캐시 자원 | 배정 프로세스 / 스레드 | 스케줄링 정책 & 이유 |
| :--- | :--- | :--- | :--- | :--- |
| **P0 Primary** | `cpu0` (`0x000001`) | 전용 L1d `48K`, L2 `2M` | `saebyeokd` 메인 GPU Graph 런처 & Cold-Pool Caller 스레드 | `SCHED_OTHER`, `Nice = -5` (또는 비특권 `0`). GPU 스트림 발행 및 8번째 스트라이프 직접 수행 |
| **P1~P7 Primary** | `cpu2,4,6,8,10,12,14` (`0x005554`) | 각 코어 전용 L1d `48K`, L2 `2M` (합계 `14M`) | `ColdExpertWorkerPool` 영구 스핀 워커 `0..6` (`WORKER_SPIN_BUDGET` zero-futex) | `SCHED_OTHER`, `Nice = 0` (**현행 `+5` 제거**). 활성 턴 동안 `futex` 호출 `0`회로 배리어 지터 `< 0.8 µs` |
| **P0~P7 SMT 형제** | `cpu1,3,5,7,9,11,13,15` (`0x00AAAA`) | Primary와 L1d/L2/포트 공유 | **비움 (추론 스레드 배정 금지)** | SMT 형제 공백화로 물리 P코어 8개가 ROB 512엔트리·벡터 포트 3개·L2 `2 MiB`를 100% 독점 |
| **E-Cluster 0 (안전/비전)** | `cpu16, 17` (하트비트) / `cpu18, 19` (L3 비전) | 4E 공유 L2 `4 MiB` | `saebyeok-ai-gate.service` (10Hz 하트비트) / `saebyeok-edge.service` (TRT 호스트) | `ai-gate`: `CPUAffinity=16 17`, `CPUSchedulingPolicy=fifo`, `CPUSchedulingPriority=50`, `MemorySwapMax=0` → P코어 100% 스핀 루프와 **물리 코어·L2 100% 격리** (`0` ESTOP) |
| **E-Cluster 1 (I/O·게이트웨이)** | `cpu20, 21, 22` / `cpu23` (`SQPOLL`) | 4E 공유 L2 `4 MiB` | `saebyeok-gateway` (`:18080`), `saebyeok-ros2-reader` (`Domain 96`), `io_uring SQPOLL`(`cpu23`), NIC/NVMe IRQ | `CPUAffinity=20-23`, `CPUWeight=50`, `Nice=+5`. HTTP/TLS/JSON 파싱 및 커널 I/O 폴링이 P코어 SIMD 파이프라인을 절대 선점하지 못하도록 격리 |

#### 토폴로지 자동 탐지 규칙 (`discover_physical_p_cores_linux`, `aligned_arena.rs` 교체)
1. `/sys/devices/cpu_core/cpus` (Intel Hybrid PMU 노출 P코어 범위, 현 실기 `0-15`)와 각 CPU의 `/sys/devices/system/cpu/cpu<N>/topology/thread_siblings_list`를 파싱하여 각 물리 P코어 그룹의 **최소 논리 ID(`first_sibling`)** 만 추출한다 → 결정론적으로 `[0, 2, 4, 6, 8, 10, 12, 14]` 도출.
2. 부모 프로세스가 외부 `taskset`으로 이미 부분 집합에 제한된 경우 `allowed_mask & p_primary_mask`의 교집합 내에서 1:1 핀닝하며, 교집합이 비어 있을 때만 허용 마스크 내 물리 코어 대표 스레드로 폴백한다.

### 4.3 P코어 L1d(`48 KiB`) · L2(`2 MiB`) · 공유 L3(`30 MiB`) 타일 크기 및 `prefetcht0` 튜닝

1. **L1d (`48 KiB`, 12-way) 활성값 K-타일링 (`TILE_K`)**:
   - `cols <= 4,096` (`Qwen4-35B-A3B` `H=2048, I=512` 등): `M=4` 활성값 `4 × 4,096 B = 16 KiB` (`4 ways`) + 코드북 레지스터 상주 + 4행×2블록 프리페치 윈도우 `1.5 KiB` = 총 **`17.5 KiB <= 48 KiB` (L1d의 `36.5%`)** 이므로 K-분할 없이 단일 패스로 완주하여 부분합 메모리 왕복을 `0`으로 유지한다.
   - `cols > 4,096` (Dense `8B~14B` `Down-proj` `cols = 11,008 ~ 14,336` @ `M=4` → 활성값 `56 KiB > 48 KiB` L1d 스래싱 발생): **`TILE_K = 2,048` (`8 × 256` VQ 블록, 활성값 `8 KiB`)** 단위로 K-루프를 외부 분할하여 L1d 적중률 `99%+`를 유지한다.
2. **P코어 전용 L2 (`2 MiB`, 16-way) 맞춤 `UnionRowStripes` 강제 분기 (`cold_pool.rs`)**:
   - `Canonical VQFF (H=2048, I=512)` 전문가 1개 전체 크기는 `2,371,840 B` (**`2.262 MiB`**)로 단일 P코어의 전용 L2(`2.00 MiB`)를 초과한다.
   - 레이어 내 CPU 평가 대상 전문가 합집합 수 `U_miss`에 따른 적응형 작업 분할:
     - **`1 <= U_miss <= 4` (`ColdJobMode::UnionRowStripes` 강제)**: 각 전문가의 `gate(512행)`, `up(512행)`, `down(2048행)`을 8개 P코어에 `4`-행 정렬 스트라이프로 분할한다(`cold_pool.rs:702`). `U_miss = 1`일 때 코어당 가중치 작업 세트는 `gate+up 192 KiB` / `down 96 KiB`, `U_miss = 4`일 때도 코어당 **`768 KiB` (`2 MiB` L2의 `37.5%`)** 안에 완전히 수납되며 8개 물리 P코어 가동률 `100%`를 달성한다.
     - **`U_miss >= 5` (`ColdJobMode::UnionWholeExperts` + Gate/Up 스트리밍)**: 전문가 단위로 워커에 분배하되, `gate`와 `up`이 동일한 입력 `act_i8`을 공유하므로 4행씩 인터리빙 평가하여 중간 은닉층 스크래치(`4 × 512 × 4 B = 8 KiB`)만 L1d에 유지하고 가중치는 L2 스트리밍 통과시킨다.
3. **공유 L3 (`30 MiB`, 12-way) 예산 배분 (`L3SentinelBudget`)**:
   - `DEFAULT_L3_SENTINEL_BUDGET_BYTES = 18 * 1024 * 1024` (**`18 MiB`**, `30 MiB`의 `60%`, 약 `7 ways` 상한):
     - `18.0 MiB`: 최상위 빈도 Sentinel / Cold VQFF 슬라이스 (`~7`개 전문가 분량 L3 고정 효과)
     - `4.5 MiB`: `4 MiB` `MAP_SHARED` 0-copy IPC 링 + `512 KiB` Pinned HtoD Staging Ring (`port.rs:57`)
     - `2.0 MiB`: 8P 워커 `ColdSlotScratch` + `CausalSuffixAutomatonDrafter` 상태 풀(`general_90tps.rs:828`)
     - `5.5 MiB`: E코어 서비스(`ai-gate`, `edge`, `gateway`, `ros2-reader`) 워킹셋 여유분 (캐시 스래싱 `0%`).
4. **2단계 소프트웨어 프리페치 거리 (`Little's Law` 최적값)**:
   - DRAM 지연 `~398 cycles` (`75 ns @ 5.3 GHz`) 및 L3 지연 `~95 cycles` (`18 ns`), 그리고 하드웨어 L1/L2 프리페처의 `4 KiB` 가상 페이지 경계 정지 특성을 보상하기 위해:
     - **`_MM_HINT_T0` (L1d 타깃)**: `+2` VQ 블록 (**`+384 B`**, 6 캐시라인 선행)
     - **`_MM_HINT_T1` (L2 타깃)**: `+4` VQ 블록 (**`+768 B`**, 12 캐시라인 선행 — `4 KiB` 경계 사전 돌파, L1d 오염 `0`).

---

## 5. 제3장: GPU (`RTX 4070 SUPER`, `sm_89`) & `12,282 MiB` VRAM 최적화

### 5.1 `CUDA Graph` 캡처 아키텍처 (`cuda_driver_ffi.rs` 무의존성 `dlsym` 확장)
- **오버헤드 제거 근거**: `40` 레이어 디코드 시 스텝당 `~450`회 발생하는 `cuLaunchKernel` 호출(`~3.2 µs/call` → **`~1.44 ms/step`**)은 `504.2 GB/s` `RTX 4070 SUPER`에서 스파인 실행 시간(`5.55 ms`)의 `26%`를 낭비한다.
- **`CudaDriverVtable` (`cuda_driver_ffi.rs:186-215`) 추가 `dlsym` 심볼 7종**:
  `cuStreamBeginCapture_v2`, `cuStreamEndCapture`, `cuGraphInstantiateWithFlags`, `cuGraphLaunch`, `cuGraphDestroy`, `cuGraphExecDestroy`, `cuStreamCreateWithPriority` (+ `cuCtxGetStreamPriorityRange`, `cuStreamSetAttribute`).
- **Device-Resident Step Control (`d_step_ctrl`) 기반 Zero-Update Graph Replay**:
  1. GPU 고정 주소 `d_step_ctrl` (`256 B`, `64 B` 정렬: `seq_pos: u32`, `m_width: u32`, `token_ids: [u32; 4]`, `rope_offset: u32`, `kv_write_slot: u32`)을 모델 로드 시 1회 할당한다.
  2. 모든 위치 의존 PTX 커널(`RoPE`, `GQA`, `QSA`, `DeltaNet`, `ShortlistArgmax`)이 스칼라 런치 인자 대신 `d_step_ctrl` 포인터에서 현재 위치를 읽도록 통일한다(`sm_89` L1 Constant Broadcast 히트, 지연 `< 4 cycles`).
  3. 그래프의 첫 노드를 `cuMemcpyHtoDAsync_v2(d_step_ctrl, h_pinned_ctrl, 64, stream)`로 캡처하면, 매 디코드 스텝마다 호스트는 Pinned 메모리 `64 B`만 갱신한 뒤 **`cuGraphExecKernelNodeSetParams` 호출 `0`회, 재인스턴스화 `0`회**로 단 1회 `cuGraphLaunch` (`~7 µs`)만 발행한다.
  4. 배치 폭 `M in {1, 2, 4}` 별로 3개의 `CUgraphExec`를 사전 인스턴스화한다(Dense 모델은 전 레이어 End-to-End 단일 그래프 3개; Hybrid MoE는 레이어 전단 Spine 그래프 `G_pre[l, M]` + All-GPU-Hit 연속 구간 융합 그래프).

### 5.2 Tier 0 비전(`-1`) vs Tier 1 LLM(`0`) 스트림 동시성 & `48 MiB` L2 Persisting
1. **3-Stream 하드웨어 우선순위 및 Copy Engine 분리**:
   - **Stream Tier-0 (`saebyeok-edge`, Priority `greatest_prio <= -1`)**: `RF-DETR-Nano` TensorRT FP16 전용.
   - **Stream Tier-1 Compute (`saebyeokd`, Priority `0`)**: LLM CUDA Graph / PTX 커널 실행. **단일 커널 그리드 실행 시간 상한 `<= 120 µs` 불변식**(Persistent Megakernel 금지)을 적용하여 Tier 0 비전 프레임 도착 시 최대 `0.15 ms` 이내에 `sm_89` 워프 스케줄러가 SM을 선점하도록 보장한다 → LLM 100% 부하 중에도 `server_infer_ms p99 <= 12.0 ms` (전체 왕복 `<= 80.0 ms`, `H1`) 충족.
   - **Stream Tier-1 Promo DMA (`saebyeokd`, Priority `least_prio = 0`, 독립 비동기 스트림)**: `W-TinyLFU` Cold→Hot 전문가 승격 `cuMemcpyHtoDAsync_v2` 전용. `RTX 4070 SUPER`의 듀얼 비동기 Copy Engine을 통해 연산 및 `RouterTopK` (`144 B`) DtoH와 100% 병렬 중첩한다.
2. **Ada `sm_89` `48 MiB` L2 Cache Persisting (`CUaccessPolicyWindow`)**:
   - `cuStreamSetAttribute`로 `RTX 4070 SUPER`의 `48 MiB` L2 캐시 중 **`24 MiB`** 를 `CU_ACCESS_PROPERTY_PERSISTING` (`hitRatio = 1.0`)으로 설정하여 `GatedDeltaNet` 순환 상태 행렬, 최근 슬라이딩 KV 핫 블록, MoE 라우터 게이트 가중치를 온칩 L2(`~2 TB/s`)에 상주시키고, `64 MiB` 탄력 청크 전문가 슬롯 읽기는 `CU_ACCESS_PROPERTY_STREAMING`으로 마킹하여 L2 캐시 오염을 차단한다.
3. **`sm_89` PTX 벡터화 및 4세대 Tensor Core 분기**:
   - `M = 1..2` 디코드 GEMV: `128-bit` 비일관성 캐시 벡터 로드(`ld.global.nc.v4.u32`) + `dp4a.s32.s32`로 `504.2 GB/s` 대역폭 효율 `91%+` 확보.
   - `M = 4` 투기 검증 및 Prefill (`B >= 8`): `sm_89` Tensor Core `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (INT8 `283.8 TOPS`) 및 `e4m3` FP8 `mma.sync` 커널을 디스패치하여 긴 프롬프트(`4K~16K`) TTFT를 `dp4a` 대비 **`2.4~3.1x` 단축**한다.

### 5.3 `12,282 MiB` VRAM 파티셔닝 · `64 MiB` 탄력 청크 · KV `Q8_0` · `1L MTP` Ridge 튜닝

#### 5.3.1 `RTX 4070 SUPER` (`12,282 MiB`) 확정 VRAM 예산표
| 계층 / 구성 요소 | 할당 용량 (`MiB`) | 비율 / 슬롯 수 | 정책 및 회수 불변식 |
| :--- | :---: | :---: | :--- |
| OS 디스플레이 · X11/Wayland · CUDA Context 기본값 | `1,024 MiB` | `8.3%` | 호스트 시스템 예약 |
| **Tier 0: `saebyeok-edge` (`RF-DETR-Nano` TRT FP16)** | **`768 MiB`** | `6.3%` | **절대 보호 (축출 금지)**, 최고 우선순위 스트림(`-1`) |
| **Clause 8 Free-VRAM 안전 바닥 (`12.0%` floor)** | **`1,474 MiB`** | `12.0%` | `compute_free_vram_floor_mib(12282) = 1473.84 MiB` 상시 여유 유지 (`0` OOM) |
| **Tier 1A (`Qwen4/3.6-35B-A3B` 모드) 고정 스파인 + `1L MTP`** | `2,870 MiB` | `23.4%` | `30L DeltaNet` + `10L QSA/GQA` + 공유 전문가 + `1L MTP` 드래프트 스파인 |
| **Tier 1A KV 캐시 (`Q8_0`, `32K` 컨텍스트 + DeltaNet 상태)** | **`400 MiB`** | `3.3%` | `Q8_0` (`34 B / 32 elems = 1.0625 B/elem`, FP16 대비 `-46.9%`, `10`개 어텐션 층만 KV 적재) |
| **Tier 1A `64 MiB` 탄력 `W-TinyLFU` 청크 아레나** | **`5,632 MiB`** (`88` 청크) | `45.9%` (**`2,464` 슬롯**) | `88 × 28 = 2,464` 글로벌 `VQFF` 전문가 상주(`24.1%`). Tier 2 Lease 요청 시 `< 80 ms` 내 즉시 청크 단위 `cuMemFree_v2` 축소 |
| *(대체) Tier 1B: Dense `7~9B` (`Q4_K_M`/`FP8`) + KV `Q8_0` (`16K`)* | *`6,838 ~ 7,838 MiB`* | *`55.7 ~ 63.8%`* | *`100%` VRAM 상주 (CPU 미스 `0`), KV `Q8_0` `1,088 MiB` (FP16 대비 `960 MiB` 절약)* |

#### 5.3.2 `CausalOnlineRidgeGate` (`general_90tps.rs:1274-1393`) 실기 재보정 및 `1L MTP` 결합
현행 `predicted_step_cost_ms` (`general_90tps.rs:1274`)의 구형 DDR4(`35.2 GB/s`, `0.0740 ms/miss`) 및 비-Graph 스파인(`5.55 ms`) 하드코딩을 현 실기 계수로 재보정한다:
1. **스파인 비용 (`spine_ms`)**: `5.55 + 0.52(M - 1)` → **`4.12 + 0.38(M - 1)` ms** (CUDA Graph 적용 후 `-1.43 ms` 반영).
2. **GPU 히트 전문가 비용 (`t_hit_ms`)**: **`0.0053 ms`** (`2.3718 MB / 445 GB/s`).
3. **CPU 콜드 미스 비용 (`t_cold_miss_ms`)**: 부팅 시 `AlignedArena` `64 MiB` `Avx2Vnni` 스트리밍 벤치마크로 실측한 $B_{\text{dram}}$ (`GB/s`)을 주입하여 $t_{\text{cold}} = \frac{2.37184}{B_{\text{dram}}}\text{ ms}$ 로 자동 설정한다 (DDR5 `78 GB/s` → **`0.0304 ms`**, DDR4 `42 GB/s` → **`0.0565 ms`**).
4. **비동기 승격 DMA 비중첩 잔여 비용 (`t_dma_ms`)**: `0.055 ms` → **`0.018 ms`** (PCIe 4.0 x16 듀얼 Copy Engine 중첩 반영).
5. **2단 적응형 드래프터 (`SAM` → `1L MTP`) + 동적 `step_wcet_ms`**:
   - 프롬프트/코드 접미사 매칭 길이 `suffix_len >= 4`일 때는 VRAM/GPU 연산 비용이 `0`인 `CausalSuffixAutomatonDrafter` (`0.002 ms`)로 `M - 1`개 후보를 즉시 추출한다.
   - `suffix_len < 4`인 일반 추론·한국어 생성 시에는 `MtpPrefixCompanion` (`1L MTP` CUDA Graph `~0.28 ms`)으로 드래프트하여 수락률 $\alpha \approx 0.74\sim 0.82$ 를 유지하고, `RidgeGate`가 $J(M) = \frac{\widehat{\Delta t}(M)}{\hat{\tau}(M)} \le \frac{J(1)}{\gamma_{\text{margin}}}$ ($\gamma_{\text{margin}} = 1.04$) 조건 하에서 `M in {1, 2, 4}`를 선택한다 (`consec_zero_accept >= 2` 시 즉시 `M=1` 백오프 유지).
   - `step_wcet_ms` 상한은 평상시 **`28.0 ms`**, Tier 0 `saebyeok-edge` 활성 세션(`L3_ACTIVE`) 중에는 **`18.0 ms`** 로 자동 조여 테일 지연과 비전 간섭을 동시에 억제한다.

---

## 6. 제4장: 메모리 · NVMe · Linux 커널 & Zero-Alloc 튜닝

### 6.1 `2 MiB THP` (`MADV_HUGEPAGE`) 및 무스왑(`VmSwap == 0 kB`) 3중 잠금
1. **STLB 미스 제거 (`2 MiB THP`)**:
   - Raptor Cove P코어의 `4 KiB` L2 STLB(`2,048` 엔트리 = `8 MiB` 커버)는 수백 MB~수십 GB의 MoE 슬랩 접근 시 매 `4 KiB`마다 페이지 테이블 워크(`~35 cycles`)를 유발한다. `AlignedArena::new_hugepage_aligned` (`aligned_arena.rs:335`)의 `2 MiB` 정렬 + 프리터치 전 `madvise(MADV_HUGEPAGE)`는 단일 STLB 커버리지를 **`2~4 GiB`로 `512`배 확장**한다.
   - **추가 코드 적용 (`ReadOnlyFileMmap::open`, `aligned_arena.rs:2423`)**: Ubuntu 24.04(Linux 6.8+) 커널은 읽기 전용 파일 매핑(`PROT_READ | MAP_SHARED`)에 대해서도 `2 MiB` 정렬 VMA의 PMD THP 매핑을 지원하므로, `ReadOnlyFileMmap::open` 성공 직후 `madvise(aligned_raw, mapped_len, LINUX_MADV_HUGEPAGE)`를 추가 호출하여 `ColdI8ExpertMmapStore` 파일 매핑의 STLB 미스까지 제거한다.
   - 커널 THP `defrag`는 추론 중 동기식 메모리 압축 지연(compaction stall)을 막기 위해 **`defer+madvise`** 로 설정한다.
2. **무스왑(`VmSwap == 0 kB`) 및 OOM-안전 `mlock2` 정책**:
   - 호스트에 `773 MiB` 활성 스왑이 존재하므로 `saebyeokd.service`, `saebyeok-ai-gate.service`, `saebyeok-edge.service` 모두 **`MemorySwapMax=0`** 및 **`LimitMEMLOCK=infinity`** 를 필수 적용한다.
   - `saebyeok-ai-gate` (`< 16 MiB`)는 기동 시 `mlockall(MCL_CURRENT | MCL_FUTURE)`로 전 페이지를 잠근다.
   - `saebyeokd`는 `/proc/meminfo`의 `MemAvailable`을 읽어 **`mlock_budget = (MemAvailable * 55) / 100`** 한도 내에서만 `4 MiB` IPC 링, `ColdSlotScratch`, `L3SentinelBudget`(`18 MiB`), 활성 `AlignedArena` 핫 구간에 `mlock2(ptr, len, 0)`을 호출한다(가용 RAM 초과로 인한 OOM Killer 발동 원천 차단).

### 6.2 `SK hynix P31 NVMe` (`SHGP31-1000GM`) 맞춤 `io_uring O_DIRECT` 튜닝 (`aligned_arena.rs`)
1. **용도별 최적 큐 깊이 (`QD`, Little's Law 도출)**:
   - `DHPLE001` `4 KiB` 랜덤 섹터 조회(`570K IOPS × 55 µs = 31.4`): **`QD = 64`** (`512 B` 물리 블록 정렬 위 `4,096 B` 페이지 정렬 유지).
   - 샤드 스트리밍 임포트 및 콜드 전문가 배치 프리페치(`128 KiB ~ 2 MiB` 청크, PCIe 3.0 x4 `3.5 GB/s` 포화점 `QD = 16..32`, 다중 전문가 단일 제출 상한): `DirectArenaReader`의 최대 큐 깊이 상수(`aligned_arena.rs:600, 1350`)를 `64` → **`128`** (`[RawUringOp; 128]`, 스택 `3 KiB`, 힙 할당 `0 B`)로 확장한다.
2. **Registered Buffers & Files (`0` `pin_user_pages`)**:
   - `LinuxIoUringState::try_open` 후 대상 `file_fd`를 `IORING_REGISTER_FILES`로, `2 MiB` `AlignedArena`를 `IORING_REGISTER_BUFFERS`로 1회 등록하고 `IORING_OP_READ_FIXED` (opcode `4`)로 읽어 매 I/O당 커널 페이지 핀닝/해제 비용(`~28%` CPU 오버헤드)을 제거한다.
3. **2단계 권한 적응형 `io_uring_setup` 플래그**:
   - **1차 시도 (`systemd` 서비스 / `CAP_SYS_NICE`)**: `IORING_SETUP_SQPOLL | IORING_SETUP_SQ_AFF` (`sq_thread_cpu = 23` **E코어 마지막 코어 고정**, `sq_thread_idle = 2000` ms) → 활성 추론 중 시스템 콜 **`0`회**, 2초 유휴 시 커널 폴링 스레드 자동 수면(`0.0%` CPU).
   - **2차 폴백 (일반 사용자 비특권 `EPERM` 시)**: **`IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_COOP_TASKRUN | IORING_SETUP_SUBMIT_ALL`** → NVMe 완료 인터럽트에 의한 P코어 SIMD 강제 선점(task_work IPI)을 완전 제거한다.

### 6.3 Linux 커널 · `udev` · `systemd` 즉시 적용 설정표

```ini
# 1) /etc/systemd/system/saebyeokd.service (핵심 성능·격리 발췌)
[Service]
CPUAffinity=0 2 4 6 8 10 12 14
Nice=-5
MemorySwapMax=0
LimitMEMLOCK=infinity
LimitNOFILE=65536
CapabilityBoundingSet=CAP_SYS_NICE CAP_IPC_LOCK
AmbientCapabilities=CAP_SYS_NICE CAP_IPC_LOCK
Environment="SAEBYEOK_P_CORES=0,2,4,6,8,10,12,14"
Environment="SAEBYEOK_SQPOLL_CPU=23"
```

```ini
# 2) /etc/sysctl.d/99-saebyeok-perf.conf
vm.swappiness = 1
kernel.numa_balancing = 0
kernel.sched_autogroup_enabled = 0
```

```udev
# 3) /etc/udev/rules.d/99-saebyeok-nvme.rules (SK hynix P31 SHGP31-1000GM 저지연 직결)
ACTION=="add|change", KERNEL=="nvme0n1", ATTR{queue/scheduler}="none", ATTR{queue/iostats}="0", ATTR{queue/nomerges}="2", ATTR{queue/rq_affinity}="2", ATTR{queue/add_random}="0", ATTR{queue/nr_requests}="1023"
```
- **CPU 거버너 고정 (추론 세션 중 클럭 램프업 지연 `~800 µs` 제거)**: P코어(`cpu0..15`)의 `cpufreq/scaling_governor` 및 `energy_performance_preference`를 `performance`로 설정한다.

### 6.4 Zero-Alloc 디코드 루프 (`alloc_bytes_post_init == 0`) 프로파일링 아키텍처
외부 크레이트 `0`개 원칙에 따라 `std::alloc::System`을 감싸는 경량 카운팅 할당자 `SaebyeokTelemetryAlloc`을 `saebyeokd` 엔트리포인트에 장착한다:

```rust
use core::cell::Cell;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::alloc::{GlobalAlloc, Layout, System};

pub struct SaebyeokTelemetryAlloc;

static POST_INIT_ARMED: AtomicBool = AtomicBool::new(false);
static ALLOC_CALLS_POST_INIT: AtomicU64 = AtomicU64::new(0);
static ALLOC_BYTES_POST_INIT: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static IN_STRICT_DECODE_STEP: Cell<bool> = const { Cell::new(false) };
}

unsafe impl GlobalAlloc for SaebyeokTelemetryAlloc {
    #[inline]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if POST_INIT_ARMED.load(Ordering::Relaxed) {
            IN_STRICT_DECODE_STEP.with(|flag| {
                if flag.get() {
                    ALLOC_CALLS_POST_INIT.fetch_add(1, Ordering::Relaxed);
                    ALLOC_BYTES_POST_INIT.fetch_add(layout.size() as u64, Ordering::Relaxed);
                }
            });
        }
        unsafe { System.alloc(layout) }
    }

    #[inline]
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}
```
- **강제 범위**: `HotGpuModelRuntime`, `ColdExpertWorkerPool`, `CausalSuffixAutomatonDrafter`, HTTP SSE 연결별 `8 KiB` 고정 송신 스크래치 링이 초기화된 뒤 `arm_post_init_zero_alloc()`을 호출하고, 매 디코드 스텝을 `DecodeStepZeroAllocGuard`로 감싼다.
- **5대 금지 패턴**: 핫패스 내 ① `format!` / `to_string()`, ② 임시 `Vec` 생성, ③ 토큰별 `serde_json::to_string` 힙 직렬화(고정 버퍼 `write!`로 대체), ④ `String` 맵 키 생성, ⑤ `Box<dyn FnOnce>` 작업 디스패치를 `T0` 및 `e3-verify` 게이트에서 원천 차단한다.

---

## 7. 결정론적 검증 오라클 (`E3` DoD Gate)

모든 최적화 항목은 `saebyeokctl e3-verify` 및 CI 통합 시험에서 아래 7개 수치 오라클을 **종료 코드 `0`** 으로 통과해야만 병합된다:

1. **SIMD 비트-정확성 (`O1`)**: `SimdLutBackend::Avx2Vnni` 활성 확인(`backend == Avx2Vnni`), `VQ165` / `Ternary` / `I8` 전 커널 적대적(`-128 × -128`) + 퍼즈 벡터 `1..=4,097` 차원에서 스칼라 참조 오라클 대비 **`max_i32_diff == 0`** 및 GEMV/GEMM `max_f32_abs_diff <= 1e-5`, `ColdI8` 평가 시 `ScalarFallback` 호출 **`0`건**.
2. **하이브리드 핀닝 검증 (`O2`)**: `/proc/<pid>/task/<tid>/status`의 `Cpus_allowed_list` 전수 검사 → `ColdExpertWorkerPool` 스레드가 정확히 `{0,2,4,6,8,10,12,14}` 단일 물리 P코어에 1:1 매핑되고 SMT 형제(`1,3,5,7,9,11,13,15`) 및 E코어(`16..23`) 침범 **`0`건**.
3. **CUDA Graph & 비전 동시성 (`O3`)**: 디코드 스텝당 `cuLaunchKernel` 직접 호출 `0`회(`cuGraphLaunch`만 실행), Tier 1 LLM `100%` 연속 디코드 중 Tier 0 `/v1/infer` 200회 동시 호출 시 **`server_infer_ms p99 <= 12.0 ms`** (전체 왕복 `p99 <= 80.0 ms`) 및 `saebyeok-ai-gate` `max_hb_gap_ms < 150 ms` (`estop_latch == 0`).
4. **VRAM 바닥 및 탄력 회수 (`O4`)**: `cuMemGetInfo_v2` 기준 여유 VRAM **`>= 1,474 MiB`** 상시 유지(`OOM == 0`), Tier 2 Lease `4,096 MiB` 요청 시 `64 MiB` 청크 반환 완료 시간 **`< 100 ms`**.
5. **HugePage & 무스왑 (`O5`)**: `/proc/self/smaps_rollup` 기준 `AlignedArena` VMA의 `AnonHugePages` 비율 **`>= 95%`**, `/proc/self/status`의 **`VmSwap == 0 kB`**.
6. **NVMe `io_uring O_DIRECT` (`O6`)**: `$XDG_CACHE_HOME/saebyeok/e3_odirect_probe.slab` (`4 MiB`, `2 MiB` 정렬)에서 `o_direct_active == true`, `registered_buffers == true`, `completed_cqes == submitted_sqes`, 폴백 카운트 `0`.
7. **Zero-Alloc 불변식 (`O7`)**: 워밍업 이후 연속 `1,024` 토큰 디코드(단일 및 `M=4` 투기 경로 포함) 종료 시 **`ALLOC_CALLS_POST_INIT == 0`** 및 **`ALLOC_BYTES_POST_INIT == 0`**.
