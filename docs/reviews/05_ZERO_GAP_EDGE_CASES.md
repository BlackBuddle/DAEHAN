# 05. 극한 엣지케이스 · 장애복구 · Zero-Alloc · 캐시/동시성 사각지대 전수 감사 (`ZERO-GAP AUDIT`)

- **작성**: Neon 추가 리뷰어 3 (`Gemini Neon (High)`, 노력 수준: 높음, 2026-12-30)
- **검토 대상**:
  - 기존 감사서 4종: `docs/audits/00_BASELINE_E3_BEFORE.json`, `01_SLAB_SIMD_AUDIT.md`, `02_GPU_CORTEX_AUDIT.md`, `03_DAEMON_CORE_AUDIT.md`, `04_GATE_CTL_AUDIT.md`
  - 상세 스펙 11종: `docs/specs/01~11_*.md` 및 `docs/결정_기록.md`, `docs/함정_기록.md`
  - 실코드 사각지대 교차 검증: `crates/daehand/src/{ipc_ring.rs, daemon.rs}`, `crates/daehan-slab/src/{aligned_arena.rs, cold_pool.rs, sleep_bank.rs}`, `crates/daehan-cortex-gpu/src/cuda_driver_ffi.rs`, `crates/daehan-gate/src/journal.rs`
- **수정 범위**: 본 문서(`docs/reviews/05_ZERO_GAP_EDGE_CASES.md`) 단독 생성 (소스·타 문서 무수정, 비밀값·이메일 0건).

---

## 0. 결론 (Executive Summary)

기존 4개 크레이트 감사(`01~04`)와 11개 스펙(`01~11`)을 교차 감사하고 핵심 복구·IPC·CUDA·메모리 경로의 실코드를 직접 대조한 결과, **기존 설계·감사에서 완전히 빠져 있거나 스펙 자체의 물리적 가정이 틀어져 장애 시 시스템 전체를 즉사·영구 행(Hang)·교차 오염으로 몰고 갈 수 있는 치명적 사각지대 18건**을 도출하였다.

| 감사 축 | 치명적 신규 발견 (기존 `01~04` 및 `specs/01~11` 사각지대) | 정량적 안정성 · 성능 도약 효과 |
| :--- | :--- | :--- |
| **1. 극한 장애 복구 불변식** | ① **`tmpfs` `ftruncate` 스파스 할당으로 인한 `SIGBUS` 즉사** (`aligned_arena.rs:1926`, `sleep_bank.rs:920`)<br>② **`saebyeokd` OOM/`SIGKILL` 재기동 시 `create_daemon`의 `epoch=1` 리셋 + `zeroize_atomic()`이 일으키는 교차 클라이언트 응답 탈취(Cross-Client ABA) 및 `180 s` 워커 영구 행** (`ipc_ring.rs:661, 682, 976-995`)<br>③ **CUDA `Xid` Sticky Context Poisoning 후 영구 좀비화 + `Watchdog` 오탐 생존** (`cuda_driver_ffi.rs`, `daemon.rs:1285-1307`)<br>④ **`TxJournal` `.open` 복구 중 2차 정전 시 Boot-Loop 크래시 & 깨진 `.prep`의 영구 스냅샷 디스크 누수** (`journal.rs:456-496`) | 장애 복구 성공률 **100% 결정론화**, 무응답 좀비 시간 `∞ → < 3 s`, 교차 오염 **`0`건** |
| **2. 4자 동시 경합 (데드락·기아·역전)** | ① **CUDA Cross-Process Stream Priority 무효 함정**: 스펙 `05`/`08`은 별도 프로세스(`saebyeok-edge` vs `saebyeokd`)에 `cuStreamCreateWithPriority(-1 vs 0)` 선점을 가정했으나 **NVIDIA CUDA ABI상 스트림 우선순위는 동일 `CUcontext` 내부에서만 유효**하며 프로세스 간에는 타임슬라이스 동등 경합!<br>② **`gateway ↔ saebyeokd` AB-BA 데드락 & `5 s` 연쇄 붕괴** (`daemon.rs:1632` vs `backend.rs:480`)<br>③ **`0..N` 고정 선형 스캔으로 인한 `Slot-0` 독점 기아(Starvation)** (`ipc_ring.rs:885, 1030`)<br>④ **단일 스레드 메인 루프에서 `opencode2` 32K Prefill(`20 s`)이 `Auraji` VRAM Lease(`< 250 ms`)를 차단하는 우선순위 역전** | 4자 동시 부하 시 데드락·기아 **`0`건**, 비전 `p99 <= 12 ms` 실효 보장, Lease 응답 `60 s → < 100 ms` |
| **3. `31GiB+12GB+8GiB Swap` `p99.9` 스파이크** | ① **스펙 `08`의 `THP defrag=defer+madvise` 역설**: `MADV_HUGEPAGE`가 붙은 VMA에 폴트 시 커널이 **동기 Direct Compaction(`50~400 ms` 정지)**을 강제 발동!<br>② **`VmSwap == 0` 맹점**: `MemorySwapMax=0`은 익명 스왑만 막을 뿐, `kswapd`의 **File-backed `DHSLAB02` 페이지 캐시 축출(`pgmajfault`, `50~200 ms`)**은 못 막음!<br>③ **`WORKER_SPIN_BUDGET=32_768` (`0.86 ms`) 조기 만료로 인한 레이어당 7-워커 Thundering Herd Futex 스파이크** + `P8→P0` PCIe 재훈련(`15~45 ms`) + `ple_store` 전수 decay + `jbd2`/`nvidia` IRQ P코어 침범 | `p99.9` 스파이크 **`400+ ms → < 2.0 ms`** (`> 100x` 테일 안정화), `pgmajfault == 0` |
| **4. 경량화 + 성능 동시 달성 Top 7** | 전체 코드베이스 `~108,500`줄 중 거대 중복·레거시·비효율 경로를 7대 아키텍처 축으로 통합·절삭 | 순 코드량 **`-8,650`줄 (`-8.0%`) 감축**과 동시에 `ColdI8` **`250x`**, `reset_state` **`500x`**, 임포트 FD **`15,000x`**, 스텝 오버헤드 **`-1.44 ms`**, 힙 할당 **`0 B`** 동시 달성 |

---

## 0.1 근거 · 가정 · 한계

### 근거 (`E1` 직접 대조)
1. 문서 전수 대조: `docs/audits/00~04` 및 `docs/specs/01~11`, `docs/결정_기록.md`, `docs/함정_기록.md`.
2. 실코드 줄번호 직접 열람:
   - `crates/daehand/src/ipc_ring.rs:650-765, 960-1035`
   - `crates/daehand/src/daemon.rs:1255-1318, 1400-1560`
   - `crates/daehan-slab/src/aligned_arena.rs:1120-1235, 1855-1935`
   - `crates/daehan-slab/src/cold_pool.rs:585-680`
   - `crates/daehan-slab/src/sleep_bank.rs:680-765, 880-985`
   - `crates/daehan-cortex-gpu/src/cuda_driver_ffi.rs:640-730`
   - `crates/daehan-gate/src/journal.rs:420-525`
3. Linux 커널(`6.8+` Ubuntu 24.04) `tmpfs`/`THP`/`kswapd`/`io_uring`/`futex` 의미론 및 NVIDIA Ada Lovelace (`sm_89`, 드라이버 `595.112.07`) CUDA Driver ABI / VMM / 컨텍스트 스케줄링 규격.

### 가정 (Assumptions)
1. 대상 실기는 단일 호스트 `i7-13700K` (`8P+8E 24T`, `30 MiB` L3, `AVX2+AVX_VNNI`), `RTX 4070 SUPER` (`12,282 MiB` VRAM, `sm_89`, MIG 미지원), `31 GiB` RAM + `8 GiB` Swap, `SK hynix P31 NVMe` (`p4 ext4` 100GB 여유 + `p3 ntfs3` 469GB 여유)다.
2. 코어 Rust 워크스페이스의 외부 크레이트 `0`개, `#![forbid(unsafe_code)]` (`5`파일 격리), `PolyForm`↔`Apache-2.0` 프로세스 물리 분리 불변식을 그대로 준수한다.
3. 기본 게이트웨이 포트는 `127.0.0.1:18080`, `NOVA` L3 비전은 `:8444`, ROS 2 스테이션은 `Domain 96` 정본을 기준으로 한다.

### 한계 (Limitations)
1. 본 감사는 정적 코드·스펙 대조 및 시스템 아키텍처 추론에 기반하며, 실제 장애 주입(전원 차단, `Xid` 인젝션, `ENOSPC` 루프백 FS, `perf`/`ftrace` `p99.9` 계측)은 수정 금지 제약으로 실행하지 않았다(**미실행**).
2. `Top 7`의 코드량 감축(`-8,650`줄) 및 성능 배율은 감사서 `01~04`의 실측 라인 수와 Roofline 모델 기반 추정치이므로, 각 패치 후 `e3-verify`와 카오스 시험 하네스로 실측 검증해야 한다.
3. NVIDIA 클로즈드소스 드라이버(`nvidia.ko` `595.112.07`) 내부의 컨텍스트 스위칭 퀀텀(`~1~2 ms`)과 `cuMemUnmap` 글로벌 락 지연은 드라이버 마이너 업데이트에 따라 편차가 존재할 수 있다.

---

## 1. 극한 장애 시나리오별 복구 불변식 (전원 차단 · OOM · `SIGKILL` · `ENOSPC` · CUDA `Xid`)

### 1.1 전원 차단 (Power Loss) 및 갑작스러운 `SIGKILL`

#### 발견된 사각지대
| ID | 위치 (`파일:줄번호`) | 현재 결함 및 실패 메커니즘 |
| :--- | :--- | :--- |
| **REC-PWR-01** | `daehan-gate/src/journal.rs:456-466` | `recover_on_startup`이 `.prep` 파일이 정전으로 잘려 `deserialize_tx_record`가 실패하면 `if let Ok(rec)`를 건너뛰고 `.prep`만 지움 → 이미 생성된 `snapshots_root/<snap_id>` 디렉터리가 **영구 고아 누수**로 남아 디스크와 `cumulative_snapshot_bytes` 쿼타를 영구 잠식. |
| **REC-PWR-02** | `daehan-gate/src/journal.rs:484-496` | `.open` 복구 순서가 `restore_snapshot()` → `write_reverted_json_atomic()` → `remove_file(.open)` → `delete_snapshot()`임. `write_reverted_json_atomic()` 직후 `.open` 삭제 전에 2차 정전이 나면 재부팅 시 `reverted_history` 중복 기록, `delete_snapshot()` 도중 2차 정전이 나면 **스냅샷 일부 유실로 `restore_snapshot()`이 `NotFound` 에러를 내며 `daehan-gated` 기동 영구 불능(Boot-Loop)**. |
| **REC-PWR-03** | `daehan-slab/src/sleep_bank.rs:895-960` | `commit_next_generation_direct_aligned`가 최초 파일 생성 및 `f.set_len(target_total)` 이후 **부모 디렉터리 `sync_dir`를 0회 호출** (`fsync`는 파일 inode만 보장, ext4 디렉터리 엔트리 영속성 미보장). 또한 `cur_len != target_total` 분기(`919`)에서 기존 유효 세대가 있는 파일에 `f.set_len`을 직접 때려 이전 세대를 훼손할 위험. |
| **REC-PWR-04** | `daehan-slab/src/checkpoint_stream.rs:905, 1693`, `universal_import.rs:444`, `vision_stream.rs:188` | 임포트 라이터들이 최종 목적지 경로에 직접 쓰기 시작함. 임포트 중 정전/`SIGKILL` 발생 시 불완전한 `model.daehan-{hot,slab,ple,vis}` 파일이 정상 경로에 남아 다음 기동 시 깨진 모델 로드 시도 또는 수십 GB 고아 파일 방치. |
| **REC-PWR-05** | `daehan-slab/src/aligned_arena.rs:1142, 1168, 1188` | `io_uring` `submit_and_wait_ops`가 비-`EINTR` 오류 시 즉시 `std::process::abort()` (`SIGABRT`). DMA UAF 방어용 fail-stop 자체는 옳으나, 직전에 `stderr`/링 헤더에 마지막 에러 원인을 남기지 않으며 진행 중이던 `SleepBank` 또는 `SharedIpcRing` 슬롯이 정리 없이 방치됨. |

#### 강제할 복구 불변식 (`INV-REC-PWR`)
1. **WAL 2-Phase 복구 멱등성 & 고아 Sweep (`journal.rs`)**:
   - 기동 시 복구 순서: ① `.open` 처리 시 `reverted_history.contains(&rec.tx_id)`이면 스냅샷 복원을 건너뛰고 즉시 `.open` 삭제 + `sync_dir`, ② 복원 성공 시 **`remove_file(.open)` + `sync_dir(&self.journal_dir)`를 `delete_snapshot()`보다 반드시 먼저 실행**, ③ 복구 루프 종료 후 `snapshots_root` 전체를 스캔하여 활성 `.committed` 집합에 속하지 않는 모든 디렉터리를 전수 삭제(`GC Sweep`).
2. **SleepBank A/B 원자 세대 불변식 (`sleep_bank.rs`)**:
   - 최초 생성은 `.dhsleep1.tmp.<rand>` → `posix_fallocate` → `sync_all` → `rename` → `sync_dir(parent)`로 원자 완료하고, 이후 `Gen A / Gen B` 핑퐁 쓰기만 수행(`cur_len != target_total`이면 인플레이스 `set_len` 대신 에러 또는 새 파일 스테이징 교체).
3. **임포트 `.part` + `rename` + `sync_dir` 불변식**:
   - 모든 산출물 라이터는 `<target>.part.<pid>`로만 기록하고 `CRC32C` + 푸터 기록 + `sync_all()` 완료 후에만 `rename` + `sync_dir`. 기동/`import` 시작 시 `*.part.*` 자동 청소.

---

### 1.2 OOM Killer 및 `SIGKILL` — `SharedIpcRing` 교차 클라이언트 ABA & 영구 행(Hang)

#### 발견된 치명적 사각지대 (`REC-OOM-01`, **기존 감사 전면 누락**)
`docs/specs/03` §6.2는 3-데몬 OOM 우선순위(`daehan-gated -200 < saebyeok-gateway +100 < saebyeokd +300`)로 `saebyeokd`만 먼저 죽고 `saebyeok-gateway`가 살아남아 `503 engine_oom_restarting`을 반환한다고 설계했다. **그러나 실제 `ipc_ring.rs` 구현에서는 이 시나리오가 완전히 붕괴한다:**

1. `saebyeokd`가 OOM Killer(`SIGKILL`)에 맞으면 `HDR_OFF_SHUTDOWN`을 `1`로 기록할 기회 없이 즉사한다.
2. `saebyeok-gateway`의 활성 요청 스레드들은 `client_round_trip` (`ipc_ring.rs:978-994`) 루프에서 **`resp_state_atom == Completed(epoch)`와 `self.shutdown_requested()`만 검사**하며, `daemon_pid` 사망 여부나 `daemon_heartbeat_ms` 정체를 전혀 보지 않는다 → **`deadline` (`180 s`!)까지 최대 3분간 응답 없이 행(Hang)**.
3. `systemd`가 `RestartSec=2s` 뒤 새 `saebyeokd`를 띄우면, `SharedIpcRing::create_daemon` (`ipc_ring.rs:661-689`)이 **생존 중인 `saebyeok-gateway`가 그대로 `MAP_SHARED`로 매핑하고 있는 동일 파일 위에 `arena.zeroize_atomic()`을 덮어쓰고 모든 슬롯을 `epoch = 1` (`SlotState::Free`)로 초기화**한다!
4. **치명적 결과 (Cross-Client Response Hijacking / Epoch Reset ABA)**:
   - 구 `saebyeok-gateway` 스레드가 마침 `slot_idx = 0, epoch = 1`의 응답을 기다리고 있었다면, 새 `saebyeokd`가 새 클라이언트(예: `opencode2`)의 요청을 `slot_idx = 0, epoch = 1`로 처리해 `Completed(1)`을 쓰는 순간 **구 요청(예: 원격 노트북)이 남의 응답 페이로드를 자기 응답으로 탈취해 읽어 감!**
   - 반대로 `epoch = 42`를 기다리던 스레드는 영원히 `Completed(42)`를 보지 못하고 `180 s` 타임아웃까지 워커 슬롯을 점유해 `MAX_INFER_CONNECTIONS`를 고갈시킨다.

#### 강제할 복구 불변식 (`INV-REC-OOM`)
1. **Unlink-Before-Create (Inode 교체) + `daemon_generation: AtomicU64` 도입**:
   - `SharedIpcRing::create_daemon`은 절대 기존 `ipc.ring`을 인플레이스 `zeroize_atomic()` 하지 않는다.
   - 반드시 `<dir>/.ipc.ring.new.<pid>.<rand>`를 `O_CREAT|O_EXCL` + `posix_fallocate`로 새로 만들고 헤더에 **단조 증가 `daemon_boot_gen` (CSPRNG 64-bit 난수) + `(daemon_pid, daemon_pid_start_ticks)` + `daemon_heartbeat_mono_ms`**를 기록한 뒤 `fs::rename`으로 원자 교체한다.
   - 구 `saebyeokd` 종료 직전(graceful)에는 구 링에 `HDR_OFF_SHUTDOWN = 1`을 기록한다.
2. **클라이언트 측 `< 200 ms` Dead-Daemon 감지기 + 자동 Re-attach**:
   - `client_round_trip` 대기 루프는 매 `50 ms`마다 ① `daemon_heartbeat_mono_ms`가 `> 1,500 ms` 정체되었는지, ② `/proc/<daemon_pid>/stat`의 `starttime`이 `HDR_OFF_DAEMON_START_TICKS`와 일치하는지, ③ `stat(ring_path).ino() != mapped_ino`인지 검사한다.
   - 하나라도 불일치하면 **즉시 `Err(IpcError::DaemonRestarted)`로 현재 요청을 `503 engine_oom_restarting` 반환**하고, 게이트웨이는 구 `mmap`을 드롭한 뒤 새 inode의 `ipc.ring`을 `open_client()`로 재부착한다. **Cross-Client ABA 원천 `0`건, 좀비 행 `180 s → <= 0.2 s`**.
3. **고아 `Auraji`/외부 VRAM Lease & `saebyeok-ai-gate` 비결합 불변식**:
   - `saebyeokd` OOM 재기동 시 `VramLeaseTable` 상태가 메모리에서 증발하면, 재기동한 `saebyeokd`가 `Auraji`가 쓰고 있는 VRAM 위로 모델을 다시 올리려다 2차 OOM이 연쇄 폭발한다!
   - **해법**: `VramLeaseTable`을 `/run/saebyeok/vram_leases.json` (`tmpfs`, `0600`, `rename` 원자 갱신)에 영속화하고, `saebyeokd` 기동 시 이 테이블을 복원 + `/proc/<pid>/stat` `starttime` 생존 검증 + `nvmlDeviceGetMemoryInfo_v2` 실측 대조 후에만 모델 청크를 매핑한다.

---

### 1.3 디스크 풀 (`ENOSPC`) — `SIGBUS` 즉사 및 `tmpfs`/로그 연쇄 정지

#### 발견된 사각지대
| ID | 위치 (`파일:줄번호`) | 현재 결함 및 실패 메커니즘 |
| :--- | :--- | :--- |
| **REC-SPC-01** | `daehan-slab/src/aligned_arena.rs:1926` (`SharedMemoryArena::open_impl`) | `file.set_len(byte_len)` (`ftruncate`)만 호출하고 **`fallocate(fd, 0, 0, byte_len)` 미호출**. `/run/saebyeok/` (`tmpfs`) 공간 부족 시 `mmap`은 성공하고 직후 `zeroize_atomic()` 또는 첫 페이로드 기록 시 커널이 **`SIGBUS`로 프로세스를 즉시 강제 종료** (Rust `Result` 복구 불가). |
| **REC-SPC-02** | `daehan-slab/src/sleep_bank.rs:920` | 동일하게 `f.set_len(target_total)`만 호출해 스파스 파일 생성 후 `O_DIRECT` 쓰기 → `ENOSPC` 시 비활성 세대 부분 기록. |
| **REC-SPC-03** | `docs/specs/03` §7.1 (`gateway-audit.jsonl`) | 감사 로그(`audit.jsonl`) 회전(rotation) 및 크기 상한(`MaxSize`)과 `ENOSPC` 시 처리 정책이 미정의. `100 GB` `/` 파티션이 임포트·로그로 꽉 차면 감사 로그 쓰기 실패가 추론/비전 제어 경로를 연쇄 중단시키거나 디스크를 완전히 잠금. |
| **REC-SPC-04** | `docs/specs/11` (`StageAndClean`) | `Qwen4-35B-A3B-FP8` 스테이징 피크 `48.22 GB`는 정상 시 `100 GB`에서 안전하나, `Auraji` 체크포인트·ROS bag·코어 덤프가 `/`를 동시 점유할 때 사전 `statvfs` 여유 공간 게이트가 없으면 30번째 샤드에서 `ENOSPC`로 실패. |

#### 강제할 복구 불변식 (`INV-REC-SPC`)
1. **`mmap` 전 `posix_fallocate` 강제 (`Zero-SIGBUS` 불변식)**:
   - `SharedMemoryArena::open_impl` (`aligned_arena.rs:1926`)과 `sleep_bank.rs:920`에서 쓰기 가능한 `MAP_SHARED`/`O_DIRECT` 파일은 반드시 `fallocate(fd, 0, 0, byte_len)` (또는 `posix_fallocate`)로 물리 블록을 선점한 뒤에만 `mmap`/쓰기에 진입한다. 실패 시 `SIGBUS` 대신 깨끗한 `Err(NoSpace)`를 반환한다.
2. **예약 안전 마진(`statvfs`) Pre-Flight 게이트**:
   - `import` 시작 전: `available_bytes >= estimated_peak_bytes + 8 GiB` 미달 시 즉시 거부.
   - `TxJournal` WAL (`journal.rs:240`): 기존 `ENOSPC` 가드 유지 + `/var/lib/saebyeok` 전용 여유 `>= 512 MiB` 미만 시 신규 `Tier 2` 변이 거부(단, **기존 `.open` 롤백은 사전 예약된 백업 블록을 쓰므로 `ENOSPC` 중에도 반드시 성공해야 함** → `restore_snapshot` 시 새 임시 파일 생성 실패하면 `O_TRUNC` 없는 인플레이스 복구 폴백 또는 사전 예약 스페어 파일 `4 MiB` 유지).
3. **고정 상한 링 감사 로그**:
   - `gateway-audit.jsonl`은 2-파일 회전(`audit.jsonl` + `audit.jsonl.1`, 각 상한 `32 MiB`, 합계 `<= 64 MiB`) 고정. `ENOSPC` 발생 시 `audit_degraded_enospc` 카운터를 올리고 `/readyz`에 경고 노출(비전·하트비트·VRAM 해제 경로는 절대 블로킹 금지).

---

### 1.4 CUDA 드라이버 리셋 (`Xid` 오류) 및 GPU Hang / ECC Fault

#### 발견된 사각지대 (`REC-XID-01`, **기존 감사·스펙 전면 누락**)
- `daehan-cortex-gpu/src/cuda_driver_ffi.rs`에는 `CUDA_ERROR_OUT_OF_MEMORY (2)` 외의 치명적 CUDA 상태 코드 분류가 없으며, **`Sticky Context Error`(`700 ILLEGAL_ADDRESS`, `719 LAUNCH_FAILED`, `714 HARDWARE_STACK_ERROR`, `214 ECC_UNCORRECTABLE`, `999 UNKNOWN`)** 또는 **GPU 버스 이탈(`Xid 79` → `NVML_ERROR_GPU_IS_LOST = 15`, `CUDA_ERROR_NO_DEVICE = 100`, `CUDA_ERROR_DEVICE_UNAVAILABLE = 46`)** 발생 시 복구 상태머신이 전무하다.
- `Xid 31/43/45` 등으로 컨텍스트가 오염되면 `LinuxCudaDriverCortex`는 이후 모든 `cuLaunchKernel`에서 즉시 실패하면서도 `daemon.rs`는 종료하지 않고 `Watchdog`은 `WATCHDOG=1`을 계속 송신해 **영구 좀비 데몬**이 된다.
- 반대로 `Xid 79 (GPU fallen off the bus)`에서 `systemd` `Restart=always`가 무한 재기동하면 매 2초마다 `dlopen(libcuda)` → 커널 `nvidia.ko` 드라이버 락 경합을 일으켜 `saebyeok-ai-gate`와 호스트 전체에 커널 스파이크를 유발한다.

#### 강제할 복구 불변식 (`INV-REC-XID`)
`cuda_driver_ffi.rs`에 **3계층 `CudaFaultClass` 분류기**를 도입한다:

| `CudaFaultClass` | 해당 `CUresult` / `nvmlReturn_t` | 발생 대표 `Xid` | 결정론적 복구 행동 |
| :--- | :--- | :--- | :--- |
| **`TransientResource`** | `CUDA_ERROR_OUT_OF_MEMORY (2)`, `CUDA_ERROR_NOT_READY (600)` | 없음 (메모리 경합) | 컨텍스트 유지. Tier 4→3 `64 MiB` 청크 즉시 `cuMemUnmap` + NVML 재동기화 후 `503 vram_low` 반환. |
| **`ContextPoisoned`** | `700 (ILLEGAL_ADDRESS)`, `719 (LAUNCH_FAILED)`, `714 (HARDWARE_STACK_ERROR)`, `701 (LAUNCH_OUT_OF_RESOURCES)`, `716 (MISALIGNED_ADDRESS)`, `999 (UNKNOWN)` | `Xid 13, 31, 43, 45` | **즉시 `ctx_poisoned = true` 래치** → 진행 중 요청 `503 engine_cuda_resetting` 반환 → `saebyeokd`가 `HDR_OFF_SHUTDOWN = 1` 기록 후 **깨끗한 프로세스 종료(`Exit 75`)** (`cuCtxDestroy_v2`만으로는 드라이버 내부 리소스 잔류 위험이 있으므로 프로세스 경계 재생성이 가장 빠르고 완전; `systemd` `RestartSec=1s`로 새 프로세스 + 새 `CUcontext` 기동). |
| **`HardwareLost`** | `214 (ECC_UNCORRECTABLE)`, `46 (DEVICE_UNAVAILABLE)`, `100 (NO_DEVICE)`, `NVML_ERROR_GPU_IS_LOST (15)`, `NVML_ERROR_RESET_REQUIRED (23)` | `Xid 48, 63, 64, 79, 94, 95` | **무한 재기동(Crash-Loop) 금지!** `HardwareFaultLatched` 상태로 진입(GPU 호출 전면 중단, CPU-only 안전 모드 또는 `503 gpu_hardware_lost` 영구 응답), `saebyeok-edge` 및 `/readyz`·`/ui`에 적색 경보 발행, 로컬 운영자 개입(드라이버 리셋/재부팅) 대기. |

> **Watchdog 불변식 교정 (`daemon.rs:1285-1307`)**: `wd_in_long_op == true`라도 **하드 상한(`MAX_LONG_OP_SECS = 120 s` 또는 1토큰 진행 카운터 `token_progress_seq`가 `15 s`간 미증가)**을 초과하면 Watchdog 핑을 중단하여 진짜 데드락/CUDA 행 발생 시 `systemd`가 확정 회수하도록 수정한다.

---

## 2. 동시 4자 멀티클라이언트 경합 감사 (데드락 · 기아 · 우선순위 역전)

> **경합 주체 4자**:
> - **C1 (원격 노트북)**: Tailscale HTTPS → `saebyeok-gateway(:18080)` (장문 채팅/코드 리뷰 SSE)
> - **C2 (로컬 `opencode2`)**: `127.0.0.1:18080` (다중 병렬 도구/서브에이전트 추론 연타)
> - **C3 (`NOVA` L3 비전)**: `saebyeok-edge(:8444)` (별도 `Apache-2.0` 프로세스, `15 Hz` `RF-DETR-Nano` TRT FP16, `p99 <= 80 ms`)
> - **C4 (`Auraji` RL Lease)**: `POST /v1/runtime/lease` (`7,168 MiB` = `112 × 64 MiB` 청크 즉시 양보, `< 250 ms` 목표)

### 2.1 [치명적 발견 #1] CUDA Cross-Process Stream Priority 무효 → C3(`NOVA` L3 비전) 우선순위 역전

- **기존 스펙의 숨은 맹점 (`05` §2, `08` §5.2)**:
  - 스펙 `05`는 라이선스 분리(`Apache-2.0` vs `PolyForm`)와 장애 격리를 위해 `saebyeok-edge`(C3)와 `saebyeokd`(C1/C2)를 **서로 다른 OS 프로세스**로 분리하였다.
  - 동시에 스펙 `08` §5.2는 `saebyeok-edge`에 `cuStreamCreateWithPriority(-1)`, `saebyeokd`에 `priority 0`을 주어 `RTX 4070 SUPER` 하드웨어에서 비전이 LLM을 즉시 선점한다고 가정했다.
- **하드웨어/드라이버 실체**:
  - NVIDIA CUDA Driver ABI에서 **Stream Priority는 오직 동일 `CUcontext`(단일 프로세스) 내의 스트림 사이에서만 동작**한다.
  - 서로 다른 프로세스(`saebyeok-edge` vs `saebyeokd`)는 별도의 `CUcontext`를 가지며, RTX 4070 SUPER(MIG 미지원)의 GPU 하드웨어 채널 스케줄러는 두 컨텍스트를 **동등한 우선순위로 타임슬라이스(`~1~2 ms` 퀀텀)** 시분할한다.
  - 여기에 `saebyeokd`가 `CUDA Graph`로 40층 연속 커널(총 `~4.1 ms` 백투백 큐잉)을 한 번에 GPU 커맨드 큐에 쏟아부으면, `saebyeok-edge`의 비전 프레임이 컨텍스트 스위칭 경계와 `cuMemUnmap` 드라이버 전역 락에 걸려 `server_infer_ms`가 `12 ms` SLA를 초과(최악 `30~60 ms` 스파이크)한다!
  - *(주의: NVIDIA MPS를 켜면 스트림 우선순위는 먹히지만, MPS는 단일 GPU Fault Domain이므로 `saebyeokd`가 `Xid 31`이나 `SIGSEGV`를 내면 `saebyeok-edge`까지 함께 죽어 물리 안전이 파괴되므로 **MPS 도입 금지**!)*
- **확정 해법 (Cross-Process Cooperative GPU Yield — 라이선스·장애 격리 100% 유지)**:
  1. `/run/saebyeok/vision_yield.shm` (`64 B` 단일 캐시라인 `tmpfs`, `saebyeok-edge` `O_RDWR`, `saebyeokd` `O_RDONLY` — 링크 0건, 라이선스 오염 0건)에 `vision_active_epoch: AtomicU64` + `vision_busy: AtomicU32` 배치.
  2. `saebyeok-edge`가 `/v1/infer` 프레임 도착 직전 `vision_busy.store(1, Release)` → TRT 완료 직후 `0` (지속 시간 `~4~8 ms`).
  3. `saebyeokd`는 **단일 거대 40층 Graph 대신 4~8층 단위 서브그래프(`G_seg[0..7]`, 각 실행 시간 `<= 0.5 ms`)**로 쪼개고, 각 서브그래프 발행 전 `vision_busy.load(Acquire) != 0`이면 `cuStreamSynchronize` 후 최대 `8 ms` 동안 다음 GPU 제출을 양보(이 사이 CPU P코어 `ColdExpert` 작업만 진행)한다.
  4. **결과**: MPS 없이도 프로세스 격리와 라이선스 경계를 100% 지키면서 `saebyeok-edge`가 GPU SM·메모리 대역폭 `100%`를 `< 0.5 ms` 내에 사실상 독점 선점!

### 2.2 [치명적 발견 #2] `saebyeok-gateway` ↔ `saebyeokd` ↔ `Auraji` AB-BA 데드락 및 `5 s` 연쇄 정지

- **재현 시나리오**:
  1. C2(`opencode2`)가 SSE 스트리밍 추론을 시작해 `saebyeokd` 메인 스레드가 `daemon_publish_stream_chunk(..., Duration::from_secs(5))` (`daemon.rs:1632`)에서 `saebyeok-gateway`의 청크 ACK를 대기 중.
  2. 동시에 C1(원격 노트북)의 느린 Tailscale 링크 또는 C2의 일시적 지연으로 `gateway` 워커가 소켓 쓰기 백프레셔에 걸려 `DHST` ACK가 지연됨.
  3. 그 순간 C4(`Auraji`)가 `POST /v1/runtime/lease`를 호출하면:
     - `backend.rs:480`의 단일 `self.inner.lock()` 구조(또는 `saebyeokd` 단일 메인 스레드) 때문에 Lease 요청이 `saebyeokd` 메인 루프의 `DHST` 5초 대기 뒤에 줄을 선다.
     - 만약 `gateway`의 Lease 핸들러가 추론 워커 드레인을 기다리면서 `saebyeokd` 응답을 대기하고, `saebyeokd`는 `gateway`의 `DHST` ACK를 기다리는 구조가 형성되면 **완벽한 AB-BA 데드락(최소 5초, 최악 180초)**이 발생한다.
- **확정 해법 (Control-Plane / Data-Plane 물리 분리 + Non-Blocking Stream Cancel)**:
  1. **2-Plane IPC 분리**: `SharedIpcRing`을 추론 전용 Data Ring(`ipc_data.ring`)과 제어 전용 Control Ring/UDS(`control.sock`: `VramLease`, `StreamCancel`, `Status`, `Unload`)로 분리하고, `saebyeokd`에 **전용 Control 스레드(E코어 핀닝)**를 둔다.
  2. Control 스레드는 추론 메인 스레드를 기다리지 않고 **원자적 플래그 `PREEMPT_REQUESTED` / `SLOT_OFF_CANCEL_EPOCH`를 `< 0.1 ms` 내에 즉시 세트**한다.
  3. 추론 스레드는 매 레이어(또는 `<= 10 ms` 스텝 경계)마다 `PREEMPT_REQUESTED`를 확인해 즉시 디코드를 일시 정지/중단하고 `64 MiB` 청크를 `cuMemUnmap` 한다.
  4. `daemon_publish_stream_chunk`의 블로킹 대기를 `5 s` → **`20 ms` 단위 폴링 + `PREEMPT_REQUESTED`/`CANCEL_EPOCH` 체크**로 변경하고, `500 ms` 이상 클라이언트가 ACK하지 않으면(Slow Reader) 해당 스트림만 즉시 `SlowClientDropped`로 절단해 다른 3자의 진행을 절대 막지 않는다.

### 2.3 [치명적 발견 #3] `Slot-0` 고정 선형 스캔 기아(Starvation) 및 C1 vs C2 불공정 경합

- **재현 시나리오 (`ipc_ring.rs:885-925, 1030-1035`)**:
  - 클라이언트(`client_round_trip`)와 데몬(`daemon_try_consume_next`)이 **둘 다 `for idx in 0..self.num_slots` 고정 오름차순**으로 스캔한다.
  - C2(로컬 `opencode2`, RTT `0.1 ms`)와 C1(원격 노트북, Tailscale RTT `15~40 ms`)이 동시에 다중 턴을 보내면, `slot 0`이 비는 즉시 로컬 C2가 다시 `slot 0`을 채우고, `saebyeokd`는 매번 `idx = 0`부터 검사해 `slot 0`만 계속 소비한다 → `slot 1..7`에 대기 중인 C1(노트북)과 C4(`Auraji` Lease)가 **무한 기아(Starvation)**에 빠진다!
  - 더불어 `daemon.rs:1400-1450`의 `sleep_coord.consolidate_queued_episodes`(수면 증류)와 `WakeSurprise` 멀티모달 자동 추론이 `daemon_try_consume_next()` **이전**에 실행되므로, 백그라운드 수면 증류가 실시간 사용자 요청과 `Auraji` Lease를 선점하는 **역전 현상**도 존재한다.
- **확정 해법**:
  1. `daemon_try_consume_next`에 **Round-Robin 커서(`next_scan_idx = (idx + 1) % num_slots`) + Deficit Fair Queuing(토큰/클라이언트 ID별 공정 슬라이싱)** 적용.
  2. 게이트웨이의 `InferenceAdmissionQueue`에 **우선순위 3-버킷 스케줄러** 도입:
     - `P0 (Control/Lease/Cancel)`: 별도 Control Plane 즉시 처리 (데이터 큐 우회)
     - `P1 (Interactive Short / Stream)`: `opencode2`·노트북 대화형 요청 공정 라운드로빈 (`max_continuous_turns_per_client = 2`)
     - `P2 (Background / Batch / Sleep Consolidation)`: 큐 비어 있을 때 + `idle_secs >= 30 s`일 때만 실행, P0/P1 도착 시 즉시 선점 중단.

### 2.4 [치명적 발견 #4] `Auraji` Lease 해제 직후 vs `opencode2` 재적재 레이스 (Ping-Pong Thrashing)

- **재현 시나리오**:
  - `Auraji` 강화학습은 에폭/반복 사이(또는 `train.py` → `eval.py` 전환)에 `release` 직후 `1~3초` 만에 다시 `lease`를 잡거나, 반대로 `release`는 호출했으나 PyTorch CUDA 캐시 할당자/자식 프로세스가 실제 물리 VRAM을 완전히 놓기까지 `100~500 ms` 지연된다.
  - 이때 대기 중이던 C1/C2가 즉각 `64 MiB × 88` 청크(`5.5 GiB`)를 GPU에 재매핑하려 하면 **PCIe 스래싱 + 외부 미반환 VRAM 충돌로 OOM 폭발**이 발생한다.
- **확정 해법**:
  - `VramCoordinator`에 **Hysteresis Cooldown (`RELEASE_RELOAD_HOLDOFF_MS = 300 ms`) + NVML 실측 2회 연속 안정 확인(`nvml_free_mib`가 50ms 간격 2회 연속 목표치 이상)** 게이트를 강제하여, 외부 프로세스 VRAM 드레인이 끝나기 전 LLM 재매핑을 원천 차단한다.

---

## 3. `31 GiB RAM + 12 GB VRAM + Swap 8 GiB` 환경 `p99.9` 테일 지연 스파이크 8대 원인 및 제거 방안

`p50` 평균 속도가 90 tok/s라도 `p99.9`가 200~400 ms씩 튀면 `NOVA` L3 비전(`p99 <= 80 ms`), 10Hz 하트비트, 대화형 UX가 모두 깨진다. 실기 메모리 구성(`31 GiB` RAM + `12 GB` VRAM + `8 GiB` Swap)에서 발생하는 **8대 테일 스파이크 원인**을 물리 계층별로 분해하고 제거 방안을 확정한다.

| 순위 | 스파이크 원인 & 실코드/커널 위치 | 예상 `p99.9` 스파이크 | 왜 기존 설계(`08`)로 못 잡았는가? | 결정론적 제거 방안 |
| :---: | :--- | :---: | :--- | :--- |
| **1** | **THP `defrag=defer+madvise`의 동기 Direct Compaction 정지**<br>(`08` §6.1 권장값 + `aligned_arena.rs:335, 2463`) | **`+50 ~ 400 ms`** | `defer+madvise`는 **`MADV_HUGEPAGE` VMA에 대해 동기식 메모리 압축(Direct Compaction)을 발동**한다! `31 GiB` RAM 중 `24 GiB`를 쓰는 상태에서 페이지 폴트 시 추론 스레드가 커널 안에서 수백 ms 동결됨. | ① `/sys/kernel/mm/transparent_hugepage/defrag`를 **`defer`**(비동기 `kcompactd`만 허용, 동기 압축 0)로 변경.<br>② `AlignedArena` 및 `Hot` 슬랩은 초기화 시 `MAP_POPULATE` + 워밍업 터치 완료 후 `mlock2`로 **런타임 페이지 폴트 `0`건** 고정. |
| **2** | **`kswapd`의 File-backed `DHSLAB02` Page-Cache 축출 (`pgmajfault`)**<br>(`31 GiB RAM` + `8 GiB Swap` + `ReadOnlyFileMmap`) | **`+30 ~ 250 ms`** | `MemorySwapMax=0`과 `VmSwap == 0 kB` 체크는 **익명 메모리 스왑만 방지/감시**한다! `DHSLAB02`/`ColdI8`이 파일 `mmap`이면 `kswapd`가 클린 파일 페이지를 조용히 evict하고 다음 토큰에서 NVMe 메이저 폴트 폭탄이 터짐. | ① `saebyeokd.service`에 `MemoryLow=22G` (`cgroup v2` 페이지 캐시 보호 바닥) 설정.<br>② `vm.vfs_cache_pressure=50`, `vm.watermark_scale_factor=200`으로 `kswapd` 조기 백그라운드 회수 유도.<br>③ `e3-verify` 오라클에 **`/proc/<pid>/stat` `majflt` 델타 `== 0`** 추가! |
| **3** | **`W-TinyLFU` `ple_store.rs:256-282` 전수 Decay 정지** | **`+20 ~ 180 ms`** | `2 GiB` PLE 캐시(`~2,700만` 슬롯)가 decay 틱에 도달하는 순간 `for m in &mut self.meta { m.freq >>= 1; }` 전체 선형 순회 + `32 KiB` doorkeeper 전량 zeroing이 핫루프 스레드에서 동기 실행됨. | **Amortized Incremental Decay**로 전환: 1회 접근마다 `64`개 슬롯(캐시라인 1~2개)만 순환적으로 반감 + `doorkeeper`는 2-bank 세대 교대(double-buffered 16KiB×2)로 정지 시간 `O(N) → O(1)` (`< 100 ns`). |
| **4** | **`cold_pool.rs:594` `WORKER_SPIN_BUDGET=32_768` (`0.86 ms`) 조기 수면 + `CU_CTX_SCHED_SPIN` IRQ 충돌** | **`+0.3 ~ 8 ms` (매 레이어 반복)** | `32_768` `pause` 루프는 5.3GHz에서 `0.86 ms` 만에 만료 → GPU Spine(`4.1 ms`) 도중 7개 P코어 워커가 `futex_wait`으로 잠들었다가 깨어나는 **Thundering Herd** 매 레이어 발생! 게다가 `cuda_driver_ffi.rs:513`의 `CU_CTX_SCHED_SPIN`과 `nvme`/`nvidia` IRQ가 P코어(`0..14`)에 꽂혀 CFS 선점 유발. | ① `WORKER_SPIN_BUDGET`을 **실측 `TSC`/`Instant` 기반 `6.0 ms` (활성 턴 중 무수면, 턴 종료 후 즉시 `futex_wait`)**로 전환.<br>② `cuCtxCreate` 플래그를 `0x00` (`CU_CTX_SCHED_AUTO`)으로 변경.<br>③ `/proc/irq/*/smp_affinity_list`에서 `nvme0q*`, `nvidia`, `enp*` IRQ를 **E코어(`20-23`)**로 고정(`irqbalance` 제외). |
| **5** | **`RTX 4070 SUPER` `P8→P0` PCIe Gen1→Gen4 재훈련 & `i7-13700K` C6/PL1 스로틀링** | **`+15 ~ 50 ms`** | `00_BASELINE_E3_BEFORE.json`은 이미 `P2`에서 측정되어 `0.29 ms`였으나, 유휴 30초 후 GPU가 `P8 (PCIe Gen1)`로 떨어지고 CPU가 `C6/C10`에 들어가면 첫 토큰에서 PCIe 링크 재훈련(`15~45 ms`) 발생. 장기 풀부하(56s+) 시 `PL2→PL1` 강하로 클럭 급락. | ① `nvidia-smi -pm 1` (Persistence Mode) + 활성 세션 중 `5 s` 주기 초경량 `1-block` Keep-Warm P0 틱(또는 `L3_ACTIVE` 시 `P2` 이상 유지).<br>② 추론 중 `/dev/cpu_dma_latency`에 `0`을 써서 P코어 딥 C-State 진입 억제(RAII FD, 유휴 시 닫아 전력 절감). |
| **6** | **`cuMemUnmap` / `cuMemFree_v2` GPU TLB Shootdown & `sync_elastic_vq_cache_vram` 16스텝 주기 스파이크** | **`+5 ~ 40 ms`** | `inference.rs:3851`이 디코드 16스텝마다 VRAM 청크 리사이즈를 동기 호출하며, `cuMemUnmap`이 `nvidia.ko` 전역 락과 GPU MMU TLB 무효화를 유발해 동시 비전/디코드 스파이크 발생. | ① 정상 디코드 중에는 `64 MiB` 청크 **축소/확장 빈도를 히스테리시스(최소 2초 간격, `±2` 청크 데드밴드)**로 억제.<br>② 긴급 `Auraji` Lease 시에만 즉시 `cuMemUnmap` 실행. |
| **7** | **`SK hynix P31 NVMe` `jbd2` 저널 커밋 & `sleep_bank`/`audit.jsonl` 쓰기 간섭** | **`+10 ~ 80 ms`** | 추론 중 `audit.jsonl` 동기 쓰기나 `sleep_bank` `2 MiB` 쓰기가 같은 NVMe의 `ext4 jbd2` 커밋과 겹치면 `DHPLE001` `O_DIRECT` 읽기 지연이 FTL GC에 물려 급등. | ① `sleep_bank` 커밋은 **유휴 시간(`idle_secs >= 30 s`, 활성 추론 0건)에만** 실행 강제.<br>② `audit.jsonl` 쓰기는 E코어 비동기 링 버퍼 스레드에서 `250 ms` 배치 flush(추론 경로 I/O `0`회). |
| **8** | **소프트웨어 핫루프 스파이크 (`reset_state` 4,800회 sync + O(N²) 디코딩 + `thread::scope` + `device_buffers` O(N))** | **`+15 ~ 150 ms`** | 턴 시작 시 `reset_state`(`runtime.rs:3138`)가 `64 KiB` 동기 업로드 4,800회, 장문 끝에서 `decode_with_specials` O(N²), 매 토큰 `thread::scope` OS 스레드 생성/파기, 장기 실행 시 `device_buffers` 선형 탐색 증가. | 아래 **§4 Top 1, Top 5, Top 6**에서 구조적으로 100% 제거 (`reset_state` `< 0.2 ms`, 디코딩 `O(1)/tok`, 스레드 생성 `0`회). |

---

## 4. 코드량 경량화 + 성능 대폭 증가 동시 달성 고레버리지 개선안 Top 7

현재 7-Crate 총 코드량은 **`~108,500`줄**(`daehan-slab` 23,320 + `daehan-cortex-gpu` 20,146 + `contract/core/daehand` 46,550 + `gate/ctl` 18,485)이다. 아래 **Top 7**은 중복·레거시·비효율 경로를 구조적으로 통합·절삭하여 **코드량 순감소(`~-8,650`줄)**와 **핵심 성능·안정성 `2x ~ 500x` 도약**을 동시에 달성한다.

### Top 1. `M=1..4` 통합 `CUDA Graph` (`d_step_ctrl`) + 레거시 `M=1` 호스트 왕복 경로 삭제
- **대상**: `crates/daehan-cortex-gpu/src/hot_kernels/runtime.rs` (`1795-2177`, `3391-4058`, `5661-7200`, `7789-8176`) + `cuda_driver_ffi.rs`
- **경량화 (코드 절감)**: **`~-2,200`줄**
  - `forward_legacy.rs` 성격의 레거시 `M=1` 호스트 왕복 경로(`runtime.rs:5661-7200`, ~1,540줄)를 `M=1..4` 통합 배치 경로의 `m_width = 1` 특수화로 흡수 삭제.
  - 5중 중복 단일 전문가 SwiGLU (`~200`줄), 3중 중복 파일 로더 (`~160`줄), 2중 2D `Q24.40` 플러시 및 VQ/I8 축출 헬퍼 (`~180`줄), 2중 선형 런처 (`~120`줄) 일괄 통합.
- **성능 도약**:
  - `d_step_ctrl` (`64 B` Pinned HtoD) 기반 4~8층 분할 `CUgraphExec` (`M in {1,2,4}`) 적용 → **`cuLaunchKernel` `~450회 → ~8회/스텝`**, 런치 오버헤드 **`-1.44 ms/스텝`** 절감, `GQA`/`DeltaNet`/`PLE` 배치 루프 개별 런치 제거, `NOVA` L3 `vision_yield.shm` 협력 선점(`<= 0.5 ms`) 동시 충족.

### Top 2. 통합 파라미터화 `Avx2Vnni`/`Avx2` 커널 엔진 & 중복 배리어·래퍼 제거
- **대상**: `crates/daehan-slab/src/{simd_avx2.rs, simd_avx512.rs, cold_pool.rs, aligned_arena.rs, checkpoint_stream.rs}`
- **경량화 (코드 절감)**: **`~-900`줄**
  - `cold_pool.rs:1650-2280` 2-phase row-stripe 배리어 500+줄 중복을 단일 제네릭/함수 포인터 실행기로 통합.
  - `cold_pool.rs` & `checkpoint_stream.rs` 9곳 복붙 `all_opts.take().unwrap()` 4-토큰 슬라이스 조립 코드(`~250`줄)를 `collect_active_out_slices` 1개로 통합 (프로덕션 `unwrap()` 38건 일괄 제거).
  - `align_up_u64`/`align_up_64` 5중 중복을 단일 `pub(crate) const fn`으로 통합.
- **성능 도약**:
  - `simd_avx512.rs:525, 909` `I8` ScalarFallback 추락 제거 → **`ColdI8` / `DenseFFN` `~16 → 4,070+ GOPS` (`> 250x`)**.
  - `VQ165` `Avx2Vnni` (`vpdpbusd` + Shift-MSB `vpblendvb` + 4-Row 타일링 + `M=2/4` 멀티토큰) → 명령어 **`240 → 122개` (`-49.2%`)**.
  - `HybridCpuTopology` 8P-Primary 1:1 핀닝(`[8,10,0,2,4,6,12,14]`) + `nice 0` + `6 ms` 활성 스핀 → SMT 충돌 0%, 5.4GHz 선호 코어 100% 가동.

### Top 3. 통합 `StreamingSlabPipeline` (전 모델 `Dense/Mixtral/Qwen4/MTP` + `FP8` + `ShardReaderCache`)
- **대상**: `crates/daehan-slab/src/{universal_import.rs, checkpoint_stream.rs, vision_stream.rs}` + `daehan-core/src/safetensors.rs`
- **경량화 (코드 절감)**: **`~-1,600`줄**
  - `1,890`줄 `import_huggingface_model` + `580`줄 `convert_safetensors_to_daehan`을 공통 `ImportStep` 스테이지 파이프라인으로 통합.
  - 3중 중복 인터리브드 `Q/Gate` 분할, 3중 중복 PLE 인코더(`encode_ple_sector_into`), 4중 중복 비전 오픈·파싱, `Mixtral` 전용 RAM 누적 코드 전부 삭제 후 `StreamingSuperSlabWriter` 단일화.
- **성능 · 안정성 도약**:
  - `File::open` **`30,720+회 → <= 2 FD` (`15,000x` 시스템콜 절감)** + `POSIX_FADV_DONTNEED` 페이지 캐시 무오염.
  - `Mixtral` 임포트 피크 RAM **`OOM → < 1.0 GiB`**, `Qwen4-35B-A3B-FP8` 디스크 피크 **`110.9 GB(ENOSPC) → 48.2 GB` (`StageAndClean`)**, 레이어당 스레드 320회 생성/파기 → `1`개 풀 재사용.

### Top 4. 2-Plane `SharedIpcRing v2` (`futex` + Round-Robin + `daemon_boot_gen` + `cancel_epoch` + `fallocate`)
- **대상**: `crates/daehand/src/{ipc_ring.rs, daemon.rs}` + `crates/daehan-contract/src/ipc.rs` + `crates/daehan-slab/src/aligned_arena.rs`
- **경량화 (코드 절감)**: **`~-400`줄**
  - `ipc_ring.rs` 5곳 + `daemon.rs` 1곳의 분산 `sleep(50µs / 200µs)` 폴링 루프, O(N) 쿼타 스캔(`count_active_slots_for_client`), 바이트 루프 `SharedMemoryArena::{read,write}_bytes_atomic`을 단일 `AtomicU64` 블록 복사 + Linux `FUTEX_WAIT`/`WAKE`(또는 `eventfd`) 헬퍼로 통합.
  - 가짜 `StreamCancel` No-Op 및 `daemon.rs` 단일 루프 500ms 회수 중복 제거.
- **성능 · 안정성 도약**:
  - 유휴 시 CPU 기상 **`~5,000회/s → 0회/s`**, IPC 깨우기 지연 `50~200 µs → < 3 µs` (**`20x+`**).
  - Control/Data 2-Plane 분리 + `SLOT_OFF_CANCEL_EPOCH` → 취소 `< 50 ms`, Lease `< 100 ms`, `SIGBUS` · OOM 재기동 ABA · `Slot-0` 기아 · AB-BA 데드락 **전부 `0`건**.

### Top 5. `Zero-Alloc` 통합 `TurnScratch` + 상주 PLE 워커 1개 + 증분 UTF-8/Stop 디코더
- **대상**: `crates/daehand/src/{inference.rs, composable_engine.rs}` + `crates/daehan-slab/src/ple_store.rs`
- **경량화 (코드 절감)**: **`~-650`줄**
  - `inference.rs`와 `composable_engine.rs` 양쪽에 복붙된 매 토큰 `std::thread::scope` PLE 스폰, O(N²) `decode_with_specials` + `stop_sequences` 매칭, `PrefixCache` 딥 클론, `composable_engine.rs` 내 20여 개 핫루프 임시 `vec!` + `HC4` 매 레이어 호스트 왕복 직렬화 코드를 공용 `TurnScratch` + `IncrementalStopDecoder` + `ResidentPleWorker` 3개 모듈로 통합.
- **성능 도약**:
  - 4,096 토큰 장문 생성 시 디코딩 **`O(N²) → O(1)/tok`**, 토큰당 OS 스레드 생성 **`1회 → 0회`**, `HC4` PCIe 왕복 **`80회/tok → 0회/tok`**, 디코드 힙 할당 **`ALLOC_BYTES_POST_INIT == 0 B`**, `ple_store` decay 정지 **`180 ms → < 0.0001 ms`**.

### Top 6. 선언적 PTX 계약 검증 테이블 + `O(1)` Generational `DeviceBufferTable` + `cuMemsetD8Async` + `Q8_0` KV
- **대상**: `crates/daehan-cortex-gpu/src/{port.rs, cuda_driver_ffi.rs, hot_kernels/ptx_src.rs, hot_kernels/runtime.rs}`
- **경량화 (코드 절감)**: **`~-1,100`줄**
  - `port.rs:647-2007` (`1,360`줄) 수동 커널 계약 검증기를 선언적 디스크립터 테이블(`~250`줄)로 압축 (7개 커널 `checked_mul` 누락 P0 및 8B 정렬 누락을 구조적으로 영구 봉쇄).
  - `ptx_src.rs:62-97` 취약한 문자열 치환 `assert!` 및 `L_hd256_store` 8중 복붙 정리.
- **성능 · 안정성 도약**:
  - `reset_state` / `truncate_to_pos`: `64 KiB` 동기 업로드 `~4,800`회 → `cuMemsetD8Async` **`1`회 (`~100 ms → < 0.2 ms`, `500x`)**.
  - KV 캐시 `f32 → Q8_0`: **VRAM `-73.4%` (`3.76x` 절감)** 및 어텐션 디코드 대역폭 **`~3.7x` 가속** + Split-KV(`<= 120 µs` CTA 상한).
  - `I8_2D_*` `ld.global.v4.u32` 128-bit 벡터화 + `device_buffers` 영구 누수·O(N) 탐색 → **O(1) Generational Freelist** + `CudaFaultClass` (`Xid` 복구) + CUDA VMM `cuMemUnmap`/`cuMemRelease` + `nvmlDeviceGetMemoryInfo_v2` 검증 게이트.

### Top 7. 단일 `Pre-Body` Typestate HTTP 엔진(`VerifiedBodyPermit`) + `desktop-motor` 격리 + 클라우드 코드 삭제
- **대상**: `crates/daehanctl/src/{openai_server.rs, agent_compat.rs, solace_bridge.rs, mcp_server.rs, agent_connect.rs, main.rs}` + `crates/daehan-gate/src/{motor.rs, gate.rs, ipc_server.rs}`
- **경량화 (코드 절감)**: **`~-1,800`줄** (기본 헤드리스 빌드 기준 컴파일 제외 `desktop-motor` 포함 시 실제 바이너리 포함 코드 **`~-4,300`줄**)
  - `ExternalOpenAiBackend`, 클라우드 CLI 플래그, 무인증 `/v1/shutdown`, `solace_bridge.rs` Fail-Open 분기 전면 삭제.
  - `openai_server.rs`와 `agent_compat.rs`에 중복된 HTTP 헤더 파서, SSE 스트리밍 루프, JSON 입력 검증을 단일 `PreBodySecurityPort` (`VerifiedBodyPermit` Typestate) + 공용 SSE 워처(15s keepalive + 250ms FIN 감시)로 통합.
  - `desktop-motor` feature flag 기본 `OFF`로 `VirtWayland`/`evdev`/`solace_bridge` 완전 분리.
- **성능 · 보안 도약**:
  - P0 보안 결함 10건 일괄 종결(`0-Byte Pre-Auth`, `127.0.0.1:18080` 단일화, `/dev/urandom` CSPRNG, `256 KiB` MCP `poisoned` 래치, `decode_chunked_body` `checked_add`), 제어 평면 예약 8슬롯으로 풀부하 중에도 `/healthz`·`/readyz`·`/ui` **`< 5 ms`** 보장.

---

## 5. 통합 실행 우선순위 및 카오스 검증 오라클 (DoD 추가분)

기존 `09_TEST_MATRIX_AND_REDTEAM_PLAN.md`의 `RT-001..100`과 `E3` 오라클에 아래 **신규 6대 카오스/테일 검증 게이트 (`CH-01` ~ `CH-06`)**를 필수 편입할 것을 권고한다.

| 게이트 ID | 검증 대상 사각지대 | 결정론적 실행 방법 | 통과 오라클 |
| :---: | :--- | :--- | :--- |
| **`CH-01`** | `tmpfs` `ENOSPC` `SIGBUS` 방어 | `1 MiB` 크기로 마운트한 `tmpfs`에 `4 MiB` `SharedMemoryArena` 생성 시도 | `SIGBUS` 크래시 `0`건, 깨끗한 `Err(NoSpace)` 반환 |
| **`CH-02`** | `saebyeokd` `SIGKILL` 재기동 중 교차 클라이언트 ABA & 행 방어 | C1/C2 동시 8개 요청 진행 중 `kill -9 $(pidof saebyeokd)` 후 2초 뒤 재기동 | 구 요청 전수 `<= 500 ms` 내 `503 engine_oom_restarting` 반환, 교차 응답 탈취 **`0`건**, 신규 요청 정상 복구 |
| **`CH-03`** | `TxJournal` `.open` 2차 정전 + 깨진 `.prep` 고아 GC | `.prep` 바이트 절단 + `.open` 복원 후 스냅샷 일부 삭제 상태에서 `recover_on_startup` 재실행 | Boot-Loop `0`건, 고아 스냅샷 디렉터리 **`0`개**, `reverted_history` 중복 `0`건 |
| **`CH-04`** | CUDA `Xid` Sticky Poisoning & `HardwareLost` 분류 | 모의 FFI 훅으로 `CUresult=700 (ILLEGAL_ADDRESS)` 및 `NVML_ERROR_GPU_IS_LOST` 주입 | `700` 시 `Exit 75` 클린 재기동(`< 3 s`), `GPU_IS_LOST` 시 `HardwareFaultLatched` 진입(Crash-Loop `0`건) |
| **`CH-05`** | 4자 동시 경합 (C1+C2+C3+C4) 300초 스트레스 | 노트북 원격 + `opencode2` 연타 + `15 Hz` 비전(`vision_yield.shm`) + 30초 주기 `Auraji` 4 GiB Lease/Release | 데드락·기아 `0`건, 비전 `server_infer_ms p99 <= 12.0 ms`, Lease `< 250 ms`, 하트비트 `max_gap < 150 ms` |
| **`CH-06`** | `31 GiB` RAM + `8 GiB` Swap `p99.9` & `pgmajfault == 0` | `THP defrag=defer`, `MemoryLow=22G`, `MemorySwapMax=0` 하에서 `1,024` 토큰 연속 디코드 + 백그라운드 RAM 압박(`6 GiB`) | `ALLOC_BYTES_POST_INIT == 0`, `VmSwap == 0 kB`, **`majflt_delta == 0`**, `step_ms p99.9 / p50 <= 1.8x` |

### 권장 후속 조치 (Carbon 구현 착수 순서)
1. **1차 안전 기반 (`M1` 선행)**: `CH-01~04` 대상 패치 — `aligned_arena.rs` `posix_fallocate` + `ipc_ring.rs` Unlink-Rename/`daemon_boot_gen`/`futex`/2-Plane + `cuda_driver_ffi.rs` `CudaFaultClass` + `journal.rs` 2차 정전 멱등성 + `daemon.rs` Watchdog 상한.
2. **2차 성능·경량화 (`M2` 핵심)**: **Top 1~3** (`CUDA Graph` + `Avx2Vnni` + `StreamingSlabPipeline`) 및 **Top 5~6** (`TurnScratch` + `Q8_0` KV + `cuMemsetD8Async` + 선언적 `port.rs`).
3. **3차 동시성·보안 통합 (`M2~M3`)**: **Top 7** (`Pre-Body` Typestate + `desktop-motor` OFF) + `vision_yield.shm` Cross-Process Yield + Linux `defrag=defer`/`MemoryLow`/`IRQ affinity` 적용 후 `CH-05~06` 실측 통과.
