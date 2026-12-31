# M0 실행 런북: `DAEHAN` → `새벽(SAEBYEOK)` 초기화 및 베이스라인 실측

> 대상 경로: `/home/young/orca/projects/saebyeok`
> 실기 환경: Ubuntu 24.04+ · `RTX 4070 SUPER 12GB` (드라이버 `595.112.07`) · `i7-13700K` (P코어 `0..15`, 물리 `0,2,4,6,8,10,12,14` / E코어 `16..23`, AVX2) · `31GiB RAM` · `rustc 1.101.0` · `ROS 2 Jazzy` · `tailscale 1.106.6`

---

## 1. 사전 준비 (사용자 승인 후 실행)

1. **`BlackBuddle/DAEHAN` 소스 복제 (기존 `docs/`, `PLAN.md`, `ROADMAP.md`, `HANDOFF.md` 보존)**:
   ```bash
   gh repo clone BlackBuddle/DAEHAN /tmp/daehan_src
   # .git 제외하고 소스·크레이트·스크립트·프로브·테스트를 /home/young/orca/projects/saebyeok으로 복사
   # theme/ 및 branding/ 제외, experiments/ 과거 DAEHAN 결과물은 비우고 틀만 유지
   ```
2. **시계 동기화 도구 설치 (10Hz 하트비트 `< 10 ms` 불변식)**:
   ```bash
   sudo apt-get update && sudo apt-get install -y chrony
   chronyc tracking
   ```
3. **`libcuda.so.1` 런타임 존재 확인**:
   ```bash
   ldconfig -p | grep libcuda.so.1
   ```

---

## 2. M0 코드 클린업 및 Feature Flag 적용

1. **제거 대상**: `theme/`(Najeon 스킨), `branding/`
2. **선택화 (`desktop-motor` Cargo feature flag, 기본 off)**:
   - `crates/daehan-gate/Cargo.toml`: `[features] default = []`, `desktop-motor = []`
   - `VirtWayland` (`seat_daehan`) · `evdev` 선점 모듈을 `#[cfg(feature = "desktop-motor")]`로 감싸기
   - 기본 빌드 시 Wayland/evdev 오버헤드 `0`, 필요 시 `cargo build --release --features desktop-motor`로 즉시 활성화
3. **포트 충돌 분리**:
   - `daehan-openai.service` / `serve-openai` 기본 바인딩을 `127.0.0.1:8080` → **`127.0.0.1:8081`**로 변경 (`omx-digital-twin.service:8080`과 무충돌)
4. **P/E코어 격리 기본값 (`i7-13700K`)**:
   - 추론 워커(`AVX2` VQ-LUT): 물리 P코어 `0,2,4,6,8,10,12,14` (`taskset -c 0,2,4,6,8,10,12,14`)
   - 독립 프로세스(`saebyeok-heartbeat` 10Hz, `saebyeok-ros-ro`, 웹 대시보드): E코어 `16-23` (`taskset -c 16-23`)

---

## 3. M0 검증 게이트 (DoD — 모두 종료 코드 0 필수)

```bash
cd /home/young/orca/projects/saebyeok

# 1. T0 경계·7-Crate DAG·unsafe 격리·무셸·비밀값 게이트
python3 scripts/t0_boundary_check.py

# 2. 순수 Rust 7-Crate 릴리스 단위·통합 테스트
cargo test --workspace --release

# 3. 기본(헤드리스) 및 desktop-motor 피처 둘 다 빌드 확인
cargo build --workspace --release
cargo build --workspace --release --features desktop-motor

# 4. 베어메탈 RTX 4070 SUPER + i7-13700K AVX2 자가 검증 (베이스라인 기록)
./target/release/daehanctl e3-verify
```

### M0 수치 완료 기준 (DoD)
- `t0_boundary_check.py`: **0 오류**
- `cargo test --workspace --release`: **100% 통과**
- `e3-verify`:
  - `avx512_vbmi_vnni_supported`: `false` (i7-13700K 정상)
  - `max_i32_diff_avx2_vs_scalar`: **`0`** (비트-정확 동치 필수)
  - `CudaDriver` PTX 로드 성공, `DHSLAB02` 2MiB HugePage 정렬 통과
  - 실측 `tok/s` 및 레이턴시 JSON을 `experiments/m0_baseline_13700k_4070s/`에 SHA-256과 함께 기록
- `omx-digital-twin.service` (`:8080`): `active` 유지 (영향 0)


---

## 4. Carbon 워커 5 코드 실측 보강 사항 (필수 준수)

- **인플레이스 초기화 (충돌 0건 검증)**: `git init -b main && git remote add upstream https://github.com/BlackBuddle/DAEHAN.git && git fetch --depth=1 upstream main` 후 `comm -12` 충돌 0건 확인 → `git checkout -b main upstream/main` (기존 `PLAN`/`ROADMAP`/`HANDOFF`/`docs/` 무손실).
- **제거·보존 경계**: `branding/`(11개) + `theme/`(64개) + 테마 전용 스크립트 2개(`scripts/build_wallpaper_assets.py`, `scripts/verify_theme_e2.py`) 제거. **`experiments/tf_*/golden*.jsonl`, `locked_spec.md`, `probes/*.c` 5종, `docs/ETHOS.md`(≤80줄), `docs/ARCHITECTURE.md`는 절대 보존**.
- **`Cargo.toml` 1줄 규칙**: `desktop-motor` feature 추가 시 `daehand/Cargo.toml`과 `daehanctl/Cargo.toml`의 `[dependencies]`는 반드시 1줄 인라인 테이블(`default-features = false`) 유지.
- **P코어 8워커 고정**: `aligned_arena.rs`에 `discover_linux_physical_p_cores()` (`[0,2,4,6,8,10,12,14]`) 및 `default_physical_p_core_worker_count(8)` 추가(`cold_pool.rs:1459`, `e3_verify.rs:412` 연동) + `nice +5` 기본 제거.
- **포트 통일**: 게이트웨이 `127.0.0.1:18080`, `NOVA` L3 비전 `:8444` (`omx-digital-twin:8080` 및 `nova_gateway:8443`과 무충돌).
