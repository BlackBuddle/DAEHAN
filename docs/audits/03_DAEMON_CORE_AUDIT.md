# 03. `daehan-contract` · `daehan-core` · `daehand` 전수 줄단위 감사서

- **작성**: Helium 워커 3 (2026-12-30)
- **감사 대상**: `crates/daehan-contract/src/*` (10파일, 10,438줄), `crates/daehan-core/src/*` (14파일, 16,101줄), `crates/daehand/src/*` (15파일, 20,011줄) — 총 **39파일, 46,550줄**
- **참고 스펙**: `docs/specs/01_WEB_UI_AND_VRAM_LEASE.md`, `07_LAYERED_ARCHITECTURE_AND_XTASK.md`, `11_FP8_AND_SHARD_STREAMING_IMPORTER.md`
- **제약 준수**: 소스 파일 미수정, 본 감사서 단독 생성. 비밀값·이메일 없음.

---

## 0. 결론 (Executive Summary)

전수 감사 결과 **즉시 수정해야 할 P0 결함 5건, 성능·안정성 핵심 P1 결함 10건, 확장·정리 P2 항목 6건**을 확인했다.

1. **[P0] 취소 전파(`StreamCancel` / `SLOT_OFF_CANCEL_EPOCH`) 실질 미구현**: `daemon.rs:2267-2280`의 `IpcControlOp::StreamCancel`은 실제 추론을 중단하지 않고 가짜 `"cancelled":true`를 돌려준다. `ipc_ring.rs:609-615` 및 `ipc.rs:106-114` 어디에도 `SLOT_OFF_CANCEL_EPOCH` 필드가 없다.
2. **[P0] 비원자적 `HotSwapModel` 및 단일 스레드 메인 루프 블로킹**: `daemon.rs:2125-2180`은 기존 모델을 먼저 `Drop`한 뒤 신규 모델을 적재하므로 실패 시 서비스가 `Unloaded`로 추락한다. `daemon.rs:1632`의 스트림 ACK 대기(`5 s`)와 `daemon.rs:1456`의 `500 ms` 회수 루프는 모두 추론과 같은 스레드에 묶여 있다.
3. **[P0] 구형 `i7-11700K` / `DDR4` 고정 계수 잔존**: `types.rs:24-40`(`daehan_4070s()`)에 `i7-11700K` / `DDR4-3200 45.30 GB/s` / `has_avx512: true`가, `general_90tps.rs:1270-1317`(`predicted_step_cost_ms`)에 `DDR4 35.2 GB/s` 기준 `0.0740 ms/cold miss` 등 고정 계수가 하드코딩돼 있다. `i7-13700K` (P/E 하이브리드, `AVX2` 전용, `DDR5`)에서 투기 폭 `M`과 `L3`/RAM 가정이 어긋난다.
4. **[P0] `ExternalOpenAiBackend` 루프백 미차단 및 `infer()` 장기 뮤텍스 독점**: `backend.rs:845-916`은 원격 `http://` 호스트를 막지 않아 `SPEC-07` §3.1(`NonLoopbackUpstreamForbidden`)에 위배된다. `backend.rs:480-483`은 전체 추론 동안 `self.inner.lock()`을 점유해 `hot_swap_model`/`unload_model`/`composable_v3_telemetry`가 모두 블로킹된다.
5. **[P0] `inference.rs`/`composable_engine.rs` 핫루프 스레드 생성·O(N²) 디코딩·다중 할당**: 두 엔진 모두 **매 토큰마다 `std::thread::scope`로 PLE 워커 스레드를 생성/조인**하고(`inference.rs:2743`, `composable_engine.rs:1680`), **매 생성 토큰마다 전체 `gen_ids`를 `decode_with_specials`로 O(N²) 재디코딩**한다(`inference.rs:3763-3798`, `composable_engine.rs:2262-2299`).

---

## 0.1 근거 · 가정 · 한계

- **근거**: 로컬 실파일 39개에 대한 직접 열람 및 정규식 전수 스캔(비테스트 코드의 `.unwrap()`/`.expect()`/`panic!`/`todo!`/`unimplemented!`/`unreachable!`/`unsafe`/`thread::sleep`/`DDR4`/`11700K`/포트/IPC 오프셋). 모든 `파일:줄번호`는 실제 라인 번호와 대조했다.
- **가정**: 후속 Carbon 워커는 `SPEC-01`, `SPEC-07`, `SPEC-11`의 기준 하드웨어(`i7-13700K` + `RTX 4070 SUPER 12 GiB` + `DDR5 31 GiB`)와 `crates.io` 외부 의존성 `0`개 원칙을 그대로 유지한다.
- **한계**:
  - 본 감사는 **정적 소스 코드 감사**이며, `cargo test`·`cargo clippy`·실기 GPU/NVML 벤치마크(`E3`)는 실행하지 않았다(수정 금지 제약).
  - `daehan-slab`, `daehan-cortex-gpu`, `daehan-gate`, `daehanctl`은 본 워커 범위 밖이므로 `daehand` 호출 경계만 확인했다.
  - 2,000줄 이상 대형 파일 중 도메인 순수 수학 모듈(`forward_oracle.rs`, `math.rs`, `solace.rs`, `pointer_motion.rs`, `vision.rs`)은 함수 목록·위험 패턴 전수 스캔 위주로 점검했다.

---

## 1. 성능 · 동시성 병목

### 1.1 `crates/daehand/src/ipc_ring.rs` — 고정 슬립 폴링·쿼타 O(N) 스캔·응답 회수 지연

| 위치 | 문제 | 영향 |
| :--- | :--- | :--- |
| `ipc_ring.rs:931, 993, 1239, 1388, 1452` | 5곳 모두 `std::thread::sleep(Duration::from_micros(50))` 고정 폴링. | 슬롯 대기/ACK 대기가 `50 µs`~수백 `µs` 양자화 지연과 불필요한 컨텍스트 스위치를 유발. |
| `ipc_ring.rs:766-815` (`count_active_slots_for_client`) | 슬롯 할당 루프(`931` 진입 전)마다 매 반복 `0..num_slots` 요청+응답 슬롯 전체를 원자적으로 훑음. | 경합 시 O(N) 원자 로드 + 캐시라인 바운싱 폭증. |
| `ipc_ring.rs:885-925` (`client_round_trip`) | 고정 `idx = 0..self.num_slots` 선형 탐색. | 슬롯 0에 경합이 집중되며 캐시라인 핑퐁 증가. |
| `ipc_ring.rs:1165-1168` (`daemon_publish_response`) & `ipc_ring.rs:1554-1565` (`reap_stuck_slots`) | 응답 발행 시 `resp_leases[slot_idx].deadline_mono_ns = 0`으로 두고 다음 `reap_stuck_slots` 틱에서야 TTL 무장. | `daemon.rs`가 추론으로 멈춘 동안 고아 `Completed` 응답 슬롯 TTL 타이머가 시작조차 못 함. |

### 1.2 `crates/daehand/src/daemon.rs` — 단일 스레드 루프 · `500 ms` 회수 · `200 µs` 유휴 폴링

| 위치 | 문제 | 영향 |
| :--- | :--- | :--- |
| `daemon.rs:1454-1495` (`500 ms` 회수 루프) | `if now.duration_since(last_reclaim_check) >= Duration::from_millis(500)`가 추론 실행부와 같은 단일 스레드 `while` 루프에 있음. | 장시간 prefill/decode 중 메모리 압박·VRAM 축출·`ipc_frame_state.evict_expired(now)`가 **전부 정지**. |
| `daemon.rs:1459-1495` | `500 ms`마다 `read_live_linux_psi()` 및 `read_host_meminfo_mib()` 동기 `/proc` 파일 읽기. | E코어 격리/백그라운드 타이머 없이 메인 루프 지터 발생. |
| `daemon.rs:2541` | 유휴 시 `std::thread::sleep(Duration::from_micros(200))` 무한 폴링. | 유휴 상태에서도 초당 ~5,000회 기상(전력·지터 낭비). `futex`/eventfd 대기 부재. |
| `daemon.rs:1632-1645` (`DHST` 스트림 루프) | `daemon_publish_stream_chunk(..., Duration::from_secs(5))`. | 클라이언트가 지연/사망하면 데몬 전체 메인 루프가 최대 `5 s` 블로킹. |
| `daemon.rs:1285-1307` (Watchdog 스레드) | `wd_in_long_op == true`면 무조건 `WATCHDOG=1` 전송. | 추론·`HotSwapModel` 중 실제 데드락이 발생해도 systemd가 영구 감지 불가. |

### 1.3 구형 `i7-11700K` / `DDR4` 고정 계수 (`types.rs`, `general_90tps.rs`)

| 위치 | 현재 값 (구형 기준) | 문제 |
| :--- | :--- | :--- |
| `daehan-contract/src/types.rs:24-40` | `HardwareProfile::daehan_4070s()`: `cores: 8`, `l3_bytes: 16 MiB`, `dram_bw_gbs: 45.30` (`DDR4-3200`), `cpu_fma_gops: 248.42`, `lut_speedup: 28.890`, `has_avx512: true`. | `i7-13700K`는 P/E 하이브리드, `30 MiB` L3, `DDR5`, **`AVX2` 전용(`has_avx512: false`)**. `SPEC-07`의 `saebyeok_13700k_4070s()` 프로파일이 없음. |
| `daehan-core/src/general_90tps.rs:41-55` | `static_hot_experts_per_layer`: `< 12_000 MiB -> 8`, else `16` 하드코딩. | `12 GiB` 경계(`RTX 4070 SUPER`)에서 비전 Tier 1 핀닝(`512~768 MiB`) 미반영. |
| `daehan-core/src/general_90tps.rs:1270-1317` | `CausalOnlineRidgeGate::predicted_step_cost_ms`: 주석·계수가 `DDR4 35.2 GB/s` 고정 (`0.0740 ms/cold miss`, `0.0058 ms/hit`, `spine_cpu = 21.60`, `spine = 5.55`, `t_dma_l = 0.055`). | `DDR5` 대역폭과 `AVX2` 실제 연산 비용에 맞지 않아 `M in {1, 2, 4}` 선택 오차 발생. `HardwareProfile` 주입형 파라미터화 필요. |

### 1.4 `crates/daehand/src/inference.rs` — 불필요 할당·복사·스레드 생성

| 위치 | 문제 | 영향 |
| :--- | :--- | :--- |
| `inference.rs:2743` (`forward_current_batch_with_head_mode`) | Layer 0에서 `overlap_ple_l0 == true`일 때 **매 스텝마다 `std::thread::scope`로 OS 스레드 생성/조인**. | 토큰당 스레드 spawn/join 오버헤드 + 캐시/스케줄러 지터. 상주 워커 채널 재사용 필요. |
| `inference.rs:3415` (`try_restore_prefix_cache`) | `let snap = self.prefix_cache[entry_idx].snapshot.clone();` | 대형 KV/`DeltaNet`/MTP 스냅샷 전체 딥 클론. 참조(`&snap`)로 복원 가능. |
| `inference.rs:3737` (`run_prompt_turn_with_options`) | `let first_token_logits = self.logits[..vocab_size].to_vec();` 무조건 실행. | 대형 vocab(152K~248K)에서 매 턴 `0.6~1.0 MiB` 무조건 복사. 호출자가 요청한 경우만 캡처해야 함. |
| `inference.rs:3763-3798` (`check_and_emit`) | **매 생성 토큰마다 `tokenizer.decode_with_specials(gen_ids, true)`로 전체 시퀀스 재디코딩** (`4263`, `4279`에서 종료 시 2회 추가). | 길이 `N` 생성 시 **O(N²)** 문자열 할당·디코딩. 증분 디코더/슬라이딩 윈도우로 교체 필요. |
| `inference.rs:3700-3709` | `endocrine_controller_step(1.1, ..., 2.0, 0.72, 20.0, false)` — 실시간 PSI 대신 상수 `2.0` 하드코딩. | 추론 턴 시작 시 실제 CPU/메모리 압박 미반영. |
| `inference.rs:4130` | 비-그리디(`temperature > 0`) 분기에서 `sync_elastic_vq_cache_vram(4)`를 루프 밖에서 1회만 호출. | 그리디 분기(`3851`: 매 16스텝)와 달리 긴 샘플링 디코드 중 VRAM 압박 대응 누락. |

### 1.5 `crates/daehand/src/composable_engine.rs` — 과도한 핫루프 힙 할당·GPU 왕복

| 위치 | 문제 | 영향 |
| :--- | :--- | :--- |
| `composable_engine.rs:125` (`HostI8Matrix::matvec_f32`) | 매 행렬곱 호출마다 `let mut x_i8 = vec![0i8; self.cols];` 힙 할당. | 레이어당 수회×40층×토큰당 수백 회 allocator 경합. |
| `composable_engine.rs:1461-1463, 1525-1526, 1564-1565, 1605-1610, 1630-1635` | `eval_layer_ffn`/`eval_layer_attention`에서 매 호출마다 `zeros`, `out_raw`, `router_logits`, `q24_acc`, `act_i8`, `scratch_gate`, `scratch_up`, `scratch_act_i8`, `exp_out`, `g_v`, `u_v`, `act`, `sh_out`, `attn_concat`, `scores` 등 다수 `vec!` 할당. | 제로 할당 핫루프 원칙 위반, L1/L2 캐시 오염. `V3TurnScratch` 재사용 버퍼로 통합 필요. |
| `composable_engine.rs:1680-1700` (`forward_token_logits`) | 매 토큰마다 `std::thread::scope`로 PLE 워커 스레드 생성/조인. | `inference.rs:2743`과 동일 병목. |
| `composable_engine.rs:1765, 1811, 1838, 1900, 1940, 1986` (`run_single_layer`) | `HC4` pre/post-mix에서 매 레이어×2회마다 GPU↔CPU 전체 `hc_streams` 업로드/다운로드 + `f32_slice_to_le_bytes`/`bytes_to_f32_vec` 힙 할당. | PCIe 왕복 병목(40층 기준 토큰당 80회 이상 동기 전송). GPU 상주 스트림 유지 필요. |
| `composable_engine.rs:2024-2088` (`draft_mtp_shortlist_token`) | `self.last_hidden_multi.clone()` 및 `act_u8: Vec<u8>` 변환·업로드/다운로드 매 스텝 반복. | 투기 드래프트가 이득보다 복사 오버헤드를 키움. |
| `composable_engine.rs:2191, 2236` (`generate_turn_with_options`) | Prefix 히트/저장 시 `self.states = cached_states.clone()`, `self.cached_prefix_states = Some(self.states.clone())`. | 전체 KV 캐시 수십~수백 MiB 딥 클론. |
| `composable_engine.rs:2262-2299` | 매 생성 토큰 `decode_with_specials(gen_ids, true)` O(N²) 재디코딩. | 장문 응답 시 급격한 TPS 저하. |
| `composable_engine.rs:2344-2360` | `self.hybrid_gate.select(..., 0.92, ..., QWEN4_STEP_WCET_MS, true)` — `h_gpu = 0.92` 및 `cpu_only = true` 하드코딩. | GPU/캐시 히트율 실측과 무관한 잘못된 투기 판단. |

### 1.6 `crates/daehand/src/backend.rs` — 락 경합

- **`backend.rs:480-483` (`NativeDaehanBackend::infer_impl`)**: `self.inner.lock()`을 획득한 채 전체 추론(수 초~수 분)을 수행한다. 이 동안 `hot_swap_model`(`758`), `unload_model`(`790`), `set_speculative_enabled`(`417`), `composable_v3_telemetry`(`434`)가 모두 블로킹된다. `health_check()`(`801`)만 `is_poisoned()` 비블로킹이다.

---

## 2. 안정성 · 보안 · IPC 무결성 감사

### 2.1 패닉 위험 (`unwrap()` / `expect()` — 비테스트 코드 전수 스캔)

| 파일:줄번호 | 코드 | 위험도 및 사유 |
| :--- | :--- | :--- |
| `daehan-core/src/pointer_motion.rs:1990` | `none_slot.as_mut().expect("just inserted")` | 낮음 (직전 삽입 불변식이나 인덱싱/매칭으로 제거 권고). |
| `daehan-core/src/tokenizer.rs:52, 639, 646, 659, 663, 687, 691, 708, 729` | `char::from_u32(...)` / `chars().next().expect(...)` (9건) | 중간 (리팩토링으로 경계 조건 깨지면 패닉). `if let Some(...)` 전환 권고. |
| `daehand/src/backend.rs:534` | `guard.as_mut().expect("engine loaded")` | 중간 (분기 리팩토링 시 패닉 가능). `match guard.as_mut()`로 제거 권고. |
| `daehand/src/composable_engine.rs:1837, 1939` | `self.layers[l].gpu_hc4_attn.as_ref().unwrap()` / `gpu_hc4_ffn.as_ref().unwrap()` | **높음** (`if let Some(ref hc) = ...`로 즉시 교체). |
| `daehand/src/daemon.rs:243, 2754` | `.expect("assembler present")`, `frames.last().expect("at least 1 frame")` | 중간 (`ok_or_else` 전파로 교체). |
| `daehand/src/lm_head_lora.rs:180` | `.expect("spawn daehan-lora worker thread")` | 중간 (`Result` 반환으로 교체 — 스레드 한도 초과 시 데몬 패닉 방지). |
| `daehand/src/sentinel.rs:111` | `AlignedArena::new_cacheline_aligned(packed_len).expect(...)` | 중간 (OOM 시 패닉 가능). |

> `daehan-contract/src/*`의 비테스트 코드에는 `unwrap`/`expect`/`panic!`/`unsafe`가 `0`건이다. (`todo!`/`unimplemented!`/`unreachable!`/`transmute`/`from_raw_parts`/`mem::zeroed`도 3개 크레이트 전수 `0`건).

### 2.2 데드락 · 블로킹 · 비원자적 상태 전이

1. **`daemon.rs:2125-2180` (`HotSwapModel` 비원자적 교체)**:
   - 교체 전에 `slot = DaemonRuntimeSlot::Unloaded { last_model_dir: prev_dir }`로 기존 엔진을 먼저 파괴한다. 신규 모델 파일 누락/CRC 손상 시 이전 모델도 잃어버린 채 `Unloaded`로 남는다.
2. **`daemon.rs:1632` (`daemon_publish_stream_chunk` 5초 블로킹)**:
   - 느린/크래시한 스트림 클라이언트가 ACK하지 않으면 데몬 전체가 5초간 멈추며 다른 슬롯·`Ping`·`SensoryOff`·`DaemonStop`까지 지연된다.
3. **`lm_head_lora.rs:146-240` (`LoraVocabPool`)**:
   - 현재 `done_count < target`을 `done_lock` 획득 후 재검사하므로 lost wakeup은 방어되어 있다. 단, `Drop` 시 `shutdown` 저장 전에 `wake_lock`을 잡고 `notify_all()`을 호출하는지 명시적 검증 테스트가 필요하다.
4. **`ipc_ring.rs:988-994` (`client_round_trip` 타임아웃 후 슬롯 미회수)**:
   - `Submitted` 이후 응답 대기 중 클라이언트가 타임아웃으로 반환되면 `req_slot`을 정리하지 않으므로, 데몬이 뒤늦게 응답을 쓰면 `Completed` 고아 슬롯이 되어 `RESPONSE_TTL_NS (5 s)` 동안 해당 클라이언트의 쿼타(`max(1, slots/4)`)를 점유한다.

### 2.3 IPC 프레임 손상 · ABA · 검증 누락

1. **`daehan-contract/src/ipc.rs:1572-1645` (`IpcLargeResponsePayload::decode_bytes`)**:
   - `IpcStreamDeltaPacket::decode_from`(`1690-1715`)와 달리 `finish_reason_code` 유효 범위(`1..=4`) 검증이 빠져 있어 손상된 코드가 통과할 수 있다.
2. **`daehan-contract/src/ipc.rs:1244` (`IpcFrameAssembler::push_frame`)**:
   - `self.frames[idx] = Some(frame.payload.clone())`로 불필요한 복사가 발생한다. 값 소유권 이동 API(`push_frame_owned(frame: IpcFramePacket)`) 추가가 유리하다.
3. **`daehand/src/ipc_ring.rs:609-615` (`SharedIpcRing` 레이아웃)**:
   - `SLOT_OFF_STATE_EPOCH(0)`, `PAYLOAD_LEN(8)`, `PAYLOAD_CRC(12)`, `CLIENT_PID(16)`, `CLIENT_ID(20)`, `PID_TICKS(24)`, `PAYLOAD(64)`만 정의되어 있고 **`32..64` 오프셋(`SLOT_OFF_CANCEL_EPOCH` 포함)이 비어 있다**.
   - `IpcSlotHeader`(`ipc.rs:106-114`)에도 `cancel_epoch: AtomicU64` 필드가 없다.
4. **`daehand/src/ipc_ring.rs:1013` (`client_round_trip` 응답 `Free` CAS)**:
   - `let _ = resp_state_atom.compare_exchange(...)` 결과를 무시한다. 데몬이 직전 `reap_stuck_slots`로 응답 슬롯을 이미 회수해 버린 경우에도 정상 반환되므로 메트릭/오류 구분이 불가능하다.
5. **ABA 방어 점검**: `epoch_u48` 패킹(`ipc.rs:133`, `ipc_ring.rs:78`)과 `pid_start_ticks`(`/proc/<pid>/stat` 22번째 필드, `ipc_ring.rs:25-49`) 조합은 **양호**하다. 다만 `read_process_start_ticks` 실패 시 `1`을 돌려주므로(`ipc_ring.rs:42`), 죽은 프로세스 오판/중복 위험을 막으려면 실패 시 `0` + fail-closed 정책으로 통일하는 것이 안전하다.

### 2.4 TTL 만료 · 취소 전파(`SLOT_OFF_CANCEL_EPOCH`) 누락

1. **`daemon.rs:2267-2280` (`IpcControlOp::StreamCancel`)**: 아무런 상태 변경 없이 `"cancelled":true`를 응답하는 **완전한 No-Op 버그**.
2. **`inference.rs:3605-4354` & `composable_engine.rs:2125-2480`**: 외부 `CancelSignal`/`cancel_epoch` 원자적 확인 지점이 없다. `on_token` 콜백 반환값 `false`로만 취소가 되므로, **prefill 도중**이나 **`stop_sequences` 버퍼링 중(`safe_emit_len == *emitted`)**에는 취소가 전혀 전파되지 않아 `SPEC-07`의 `<= 50 ms` 취소 SLA를 만족할 수 없다.
3. **`ipc_ring.rs:1495-1565` (`reap_stuck_slots`)**: `Claimed`와 `Completed` 고아 슬롯만 회수하며, **`Processing` 상태에서 클라이언트가 사망했는지(`/proc/<pid>/stat`) 검사하는 분기와 `cancel_epoch` 증분이 없다**.

### 2.5 HTTP 보안 (`daehand/src/backend.rs`)

1. **`backend.rs:845-916` (`ParsedHttpEndpoint::parse`)**: 루프백(`127.0.0.1`, `::1`, `localhost`) 외 원격 호스트를 거부하지 않는다 (`SPEC-07` §3.1 `NonLoopbackUpstreamForbidden` 위반).
2. **`backend.rs:1027-1065` (`parse_http_response`)**: `Content-Length`와 `Transfer-Encoding: chunked`가 **동시에 존재**할 때 거부하지 않고 `is_chunked`를 우선한다(RFC 7230 밀수 방어 미흡).
3. **`backend.rs:1089-1130` (`read_chunked_body`)**: `read_bounded_line(..., None, ...)`로 명시적 타임아웃이 누락됐으며(소켓 `read_timeout`에만 의존), `1129`에서 청크 끝 CRLF `read_exact` 오류와 내용을 검증하지 않는다.

---

## 3. 확장 연결 지점 (Spec-Aligned Extension Hooks)

### 3.1 `FP8 (F8_E4M3)` 추가 위치 (`SPEC-11` 정합)

- **대상**: `crates/daehan-core/src/safetensors.rs`
  - `SafetensorsDtype` (`21-32줄`): `F8_E4M3` 변형 추가.
  - `from_str_name` (`35-49줄`): `"F8_E4M3" => Some(Self::F8_E4M3)`.
  - `as_str_name` (`52-66줄`): `Self::F8_E4M3 => "F8_E4M3"`.
  - `elem_bytes` (`69-76줄`): `Self::F8_E4M3 => 1`.
  - `decode_tensor_bytes_to_f32` (`405-458줄`): **무스케일 단독 디코딩은 기존대로 `UnsupportedDtype` Fail-Closed 유지** (안전 불변식).
  - 신규 추가 위치 (`458줄` 직후, `#[cfg(test)]` 이전):
    - `pub const FP8_E4M3_LUT_BITS: [u32; 256]` (`0x78..=0x7E`는 `256..448` 정규수, `0x7F`/`0xFF`만 `NaN` Fail-Closed)
    - `pub const fn fp8_e4m3_to_f32(byte: u8) -> f32`
    - `pub enum Fp8ScaleLayout { PerTensorScalar, Block2D, Block3D }`
    - `pub fn dequantize_fp8_e4m3_subrange_to_f32(...)` (`F32 | BF16 | F16` 스케일 다형성 수용)

### 3.2 `VramLeaseTable` + `IpcControlOp 11..13` 추가 위치 (`SPEC-01` 정합)

- **계약 확장 (`crates/daehan-contract/src/ipc.rs`)**:
  - `IpcSlotHeader` (`106-114줄`): `_pad: [u8; 36]` 중 `8 B`를 할당해 `pub cancel_epoch: AtomicU64` 추가 (`_pad: [u8; 28]`).
  - `IpcControlOp` (`588-631줄`): 현재 `1..=10` 이후 `11..=13` 추가 (`from_u8` 포함). 권장 매핑:
    - `11 = VramLeaseAcquire` (`POST /v1/runtime/lease`)
    - `12 = VramLeaseRelease` (`POST /v1/runtime/release`)
    - `13 = VramLeaseStatus` (`GET /v1/runtime/status` / `unload` 포함 여부는 `SPEC-01` 스키마 기준 확장)
  - 신규 모듈 제안: `crates/daehan-contract/src/runtime_lease.rs` (`lib.rs:10-20`에 `pub mod runtime_lease;` 등록) + `net::DEFAULT_GATEWAY_PORT = 18080` (`SPEC-07` §1.3 드리프트 해소 정본).
- **공유 메모리 오프셋 (`crates/daehand/src/ipc_ring.rs:609-615`)**:
  - `const SLOT_OFF_CANCEL_EPOCH: usize = 32;` 추가 (기존 `SLOT_OFF_PID_TICKS = 24` 직후, `SLOT_OFF_PAYLOAD = 64` 이전 여유 공간 사용 — `64 B` 스트라이드 불변).
- **데몬 핸들러 (`crates/daehand/src/daemon.rs`)**:
  - `resets_idle` 판정 (`1519줄`), `match ctrl.op` (`1989-2500줄`): `11..=13` 분기 연결.
  - `VramLeaseTable` (`daehan-core` 순수 정책 `VramArbiterPort` + `daehand` `/proc/<pid>/stat` 생존 검증기 결합): `run_resident_daemon` 상태 구조체에 편입하고 `daemon.rs:1456` 회수 루프를 독립 스레드(또는 `<= 250 ms` 타이머 워커)로 분리.

### 3.3 5대 포트 트레이트 정리 포인트 (`SPEC-07` §3 정합)

| 포트 트레이트 (`SPEC-07`) | 현재 상태 | 정리/연결 위치 |
| :--- | :--- | :--- |
| **`InferenceBackendPort`** | `daehan-core/src/backend_port.rs:256-308`에 구버전 존재 | `ResponseFormatSpec`, `ReasoningEffort`, `PinnedModelSpec`(SHA-256 핀), `CancelSignal`, `TokenUsageBreakdown`, `BackendError::VramLeasedByExternal` / `NonLoopbackUpstreamForbidden` 추가 및 `infer`/`infer_stream`에 `cancel: &CancelSignal` 인자 도입. |
| **`VramArbiterPort`** | 미구현 (`general_90tps.rs`에 청크 계산 함수만 산재) | `crates/daehan-core/src/ports/vram_arbiter.rs` 신규 생성. `plan_lease`/`commit_lease`/`release_lease`/`reap_dead_and_expired`를 `general_90tps::plan_elastic_chunks_dynamic` 위에 구축. |
| **`PreBodySecurityPort`** | 미구현 (`VerifiedBodyPermit` 없음) | `crates/daehan-core/src/ports/security_gate.rs` 신규 생성 (`saebyeok-gateway` 분리 전 필수 선행). |
| **`SensoryRingPort`** | `daehand/src/sentinel.rs:297-470`에 `SharedSensoryRing`이 R/W 겸용으로 혼재 | `crates/daehan-core/src/ports/sensory_ring.rs`에 읽기 전용 트레이트 + `TaintedEnvelope<T>` 분리. 쓰기 메서드는 Layer 4 독립 어댑터(`saebyeok-ros2-reader`)로만 격리. |
| **`AgentConnectorPort`** | 미구현 | `crates/daehan-core/src/ports/agent_conn.rs` 신규 생성 (`MCP 256 KiB`/`8,800 B` 캡, `ACP v1`, `{file:...}` 참조 검증). |

> `daehan-core/src/lib.rs:11-26`에 `pub mod ports;` 추가하고 기존 `backend_port` 재수출을 유지해 하위 호환을 보장한다.

---

## 4. Carbon 구현 워커용 우선순위별 패치 지시서

> **공통 검증 전제**: 모든 패치 후 `cargo check --workspace --offline` 및 관련 단위 테스트를 실행한다. 외부 크레이트 `0`개, `#![forbid(unsafe_code)]` 위반 `0`건 유지.

### P0 (즉시 패치 — 정확성 · 안전 · 취소 SLA · 아키텍처 불변식)

1. **`SLOT_OFF_CANCEL_EPOCH` 및 실질 `StreamCancel` 구현**
   - **대상**:
     - `crates/daehan-contract/src/ipc.rs:106-114, 588-631, 1572-1645`
     - `crates/daehand/src/ipc_ring.rs:609-615, 1495-1565`
     - `crates/daehand/src/daemon.rs:1519, 1600-1655, 2267-2280`
     - `crates/daehand/src/inference.rs:3605-4250`
     - `crates/daehand/src/composable_engine.rs:2125-2450`
   - **수정 방향**:
     - `IpcSlotHeader`와 `SharedIpcRing` offset `32`에 `cancel_epoch: AtomicU64`(`SLOT_OFF_CANCEL_EPOCH = 32`)을 추가한다.
     - `IpcControlOp`에 `11..=13`(`VramLease*`) 및 `IpcLargeResponsePayload::decode_bytes`의 `finish_reason_code`(`1..=4`) 검증을 추가한다.
     - `daemon.rs`의 가짜 `StreamCancel` No-Op을 제거하고, 진행 중인 `request_id`의 `cancel_epoch`/`AtomicBool`을 올리는 제어 경로(슬롯 폴링 스레드 또는 제어 워커)를 연결한다.
     - `inference.rs`와 `composable_engine.rs`의 **prefill 루프 및 매 decode 스텝**에서 취소 플래그를 직접 확인해 `<= 50 ms` 내 즉시 종료(`BackendFinishReason::Cancelled`)하도록 고친다.
   - **검증 명령**:
     ```bash
     cargo test -p daehan-contract --offline -- ipc
     cargo test -p daehand --offline -- ipc_ring
     ```

2. **`HotSwapModel` 원자적 스왑 + 스트림 ACK 블로킹 완화 + `Processing` 고아 회수**
   - **대상**: `crates/daehand/src/daemon.rs:1632-1645, 2125-2180`, `crates/daehand/src/ipc_ring.rs:988-1020, 1495-1565`
   - **수정 방향**:
     - `HotSwapModel`에서 여유 VRAM이 충분하면 신규 모델 로드 성공 후 구 모델을 교체하고, VRAM이 부족해 선해제가 불가피할 때는 실패 시 `previous_model_dir` 복구 또는 명확한 `state = "unloaded_after_swap_error"` 구조화 상태를 반환한다.
     - `daemon_publish_stream_chunk` ACK 대기 상한을 짧은 구간 단위로 쪼개 `shutdown`/`cancel`을 즉시 감지한다.
     - `client_round_trip` 타임아웃 시 `req_slot` 취소 마킹을 기록하고, `reap_stuck_slots`가 `Processing` 슬롯의 클라이언트 생존(`pid` + `starttime`)과 `cancel_epoch`를 함께 점검하도록 확장한다.
   - **검증 명령**:
     ```bash
     cargo test -p daehand --offline -- daemon
     ```

3. **`ExternalOpenAiBackend` 루프백 강제 + HTTP 응답 밀수 방어 + `infer()` 락 축소**
   - **대상**: `crates/daehand/src/backend.rs:480-540, 845-916, 1027-1130`
   - **수정 방향**:
     - `ParsedHttpEndpoint::parse`에서 `127.0.0.1`, `::1`, `localhost` 외 호스트를 `NonLoopbackUpstreamForbidden`으로 차단한다.
     - `parse_http_response`에서 `Content-Length` + `Transfer-Encoding: chunked` 동시 수신을 즉시 거부하고, `read_chunked_body`에서 청크 종료 CRLF(`b"\r\n"`)를 엄격 검증한다.
     - `backend.rs:534`의 `expect("engine loaded")`를 제거하고, `NativeDaehanBackend`에서 메타데이터/텔레메트리/취소 신호를 `inner` 뮤텍스 밖 원자적/스냅샷 상태로 분리해 장시간 블로킹을 없앤다.
   - **검증 명령**:
     ```bash
     cargo test -p daehand --offline -- backend
     ```

4. **`i7-13700K` / `DDR5` / `AVX2` 프로파일 및 `general_90tps.rs` 계수 파라미터화**
   - **대상**: `crates/daehan-contract/src/types.rs:24-40`, `crates/daehan-core/src/general_90tps.rs:41-55, 1270-1317`
   - **수정 방향**:
     - `HardwareProfile::saebyeok_13700k_4070s()`(`has_avx2: true`, `has_avx512: false`, `30 MiB` L3, `DDR5` 실측치 기반)를 추가하고 `daehan_4070s()`는 하위 호환/비교용으로 유지하거나 명시적 deprecation 표기를 붙인다.
     - `CausalOnlineRidgeGate::predicted_step_cost_ms`의 `0.0740`/`0.0058`/`21.60`/`5.55`/`0.055` 고정 계수를 `StepCostModel` 구조체로 외부 주입 가능하게 분리한다(기본값 유지로 기존 골든 테스트 회귀 `0`건 보장, 런타임에 프로파일별 보정값 주입).
   - **검증 명령**:
     ```bash
     cargo test -p daehan-contract --offline -- types
     cargo test -p daehan-core --offline -- general_90tps
     ```

5. **`safetensors.rs` `F8_E4M3` 역양자화 코어 추가 (`SPEC-11`)**
   - **대상**: `crates/daehan-core/src/safetensors.rs:21-76, 405-458`
   - **수정 방향**: `SafetensorsDtype::F8_E4M3` (`elem_bytes = 1`), `FP8_E4M3_LUT_BITS: [u32; 256]`, `fp8_e4m3_to_f32`, `Fp8ScaleLayout`, `dequantize_fp8_e4m3_subrange_to_f32`를 추가한다. 무스케일 `decode_tensor_bytes_to_f32`는 계속 Fail-Closed로 둔다.
   - **검증 명령**:
     ```bash
     cargo test -p daehan-core --offline -- safetensors
     ```

### P1 (핵심 성능 최적화 — 핫루프 제로 할당·O(N²) 제거·폴링 개선)

6. **PLE 워커 스레드 상주화 (`thread::scope` 제거)**
   - **대상**: `crates/daehand/src/inference.rs:2743`, `crates/daehand/src/composable_engine.rs:1680-1700`
   - **수정 방향**: 매 토큰 스레드 생성/조인 대신 엔진 수명과 동일한 단일 상주 PLE 워커 + 원자/채널 요청-응답으로 교체한다.
7. **스트리밍/중단 시퀀스 O(N²) `decode_with_specials` 제거**
   - **대상**: `crates/daehand/src/inference.rs:3763-3798, 4263, 4279`, `crates/daehand/src/composable_engine.rs:2262-2299`
   - **수정 방향**: 마지막 N개 토큰/증분 문자열 버퍼만 유지해 stop sequence를 매 스텝 검사한다.
8. **`composable_engine.rs` 핫루프 힙 할당·`unwrap()`·GPU 왕복 제거**
   - **대상**: `crates/daehand/src/composable_engine.rs:125, 1461-1635, 1765-1990, 1837, 1939, 2024-2088, 2191, 2236, 2344-2360`
   - **수정 방향**:
     - `1837`, `1939`의 `.unwrap()` 2건을 `if let Some(ref hc) = ...`로 제거한다.
     - `HostI8Matrix::matvec_f32`를 스크래치 주입형 `matvec_into`로 바꾸고 `V3TurnScratch`를 도입한다.
     - `HC4` 스트림을 GPU 버퍼에 상주시켜 레이어간 업로드/다운로드를 제거하고, `hybrid_gate.select`에 실측 `h_gpu`와 실제 `cpu_only` 여부를 전달한다.
     - `PrefixCache` 히트/저장 시 전체 `LayerRuntimeState` 딥 클론을 제거한다.
9. **`inference.rs` 불필요 복사·PSI 상수·비그리디 VRAM 가드 수정**
   - **대상**: `crates/daehand/src/inference.rs:3415, 3700-3709, 3737, 4130`
   - **수정 방향**: `try_restore_prefix_cache` 클론 제거, `first_token_logits` 조건부 복사, `run_prompt_turn_with_options` 내 실시간 PSI 값 주입, 비-그리디 디코드 루프 내 16스텝 주기 `sync_elastic_vq_cache_vram(4)` 추가.
10. **비테스트 `.expect()` 정리 + `ipc_ring.rs`/`daemon.rs` 폴링 백오프**
    - **대상**: `daehand/src/ipc_ring.rs:931, 993, 1239, 1388, 1452`, `daehand/src/daemon.rs:243, 1454-1495, 2541, 2754`, `daehand/src/lm_head_lora.rs:180`, `daehand/src/sentinel.rs:111`, `daehan-core/src/tokenizer.rs:52, 639-729`
    - **수정 방향**:
      - `ipc_ring.rs`는 초기 스핀(예: `spin_loop` 수십 회) 후 지수 백오프(`10 µs → 50 µs → 200 µs`) 또는 Linux `futex`/eventfd 대기로 전환한다.
      - `daemon.rs` 유휴 루프와 `500 ms` 회수 루프를 타이머/워커와 분리하고, Watchdog 스레드는 장시간 작업에도 최대 상한(예: 180 s)을 둬 실제 무한 대기 시 systemd가 복구할 수 있게 한다.
      - 비테스트 `.expect()`는 모두 `Result` 반환/안전 패턴 매칭으로 교체한다.
    - **검증 명령**:
      ```bash
      cargo test -p daehan-core --offline
      cargo test -p daehand --offline
      ```

### P2 (구조 확장 · 정리 — `SPEC-07` 5계층 완성 준비)

11. **`daehan-core/src/ports/` 5대 포트 트레이트 모듈 신설**: `inference.rs`, `vram_arbiter.rs`, `security_gate.rs`, `sensory_ring.rs`, `agent_conn.rs` 구성 (`lib.rs:11-26` 등록, 기존 `backend_port` 재수출 유지).
12. **`daehan-contract/src/runtime_lease.rs` 및 `net::DEFAULT_GATEWAY_PORT = 18080` 정본화**.
13. **`IpcFrameAssembler::push_frame_owned`** 추가로 프레임당 페이로드 `clone()` 제거 (`ipc.rs:1244`).
14. **`read_process_start_ticks` 실패값 정책 정리** (`ipc_ring.rs:42`, `1` 대신 `0` 반환 + fail-closed).
15. **`ipc_ring.rs:766-815` 클라이언트 활성 슬롯 카운터 증분 캐시화** (`client_active_counts`와 동일하게 O(1)화).
16. **`daehan-core/src/pointer_motion.rs:1990` `expect` 제거** (단순 방어 코드 정리).

---

## 5. 범위 밖 발견 사항 (Out-of-Scope Notes)

1. **`daehan-contract` 내부 `types.rs` 외 포맷 파일 건전성**: `hot_format.rs`, `ple_format.rs`, `slab_format.rs`, `sleep_format.rs`, `vision_format.rs`, `crypto.rs`의 비테스트 코드에서 `unwrap`/`expect`/`unsafe`/구형 DDR4/금지 포트(`8080`/`8443`/`7447`/`18765`/`0.0.0.0`)가 `0`건임을 확인했다.
2. **`daehand/src/systemd_contract.rs:29` 런타임 경로 명칭**: 현재 `runtime_directory: "daehan"`, `ipc_ring.rs:11`의 `DEFAULT_IPC_RING_PATH = "/run/daehan/ipc.ring"`이 `SPEC-07` 목표 경로 `/run/saebyeok/`과 다르다. M0 리네이밍 단계에서 일괄 정합화하는 것을 권고한다.
3. **`daehand/src/sentinel.rs` `SharedSensoryRing`**: 현재 R/W 메서드가 한 구조체에 혼재하므로, `SPEC-07` §3.4의 `SensoryRingPort`(`O_RDONLY` 전용) 전환 시 별도 읽기 전용 래퍼 타입으로 분리해야 한다.
