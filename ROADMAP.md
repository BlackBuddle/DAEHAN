# 대한-새벽 (DAEHAN-SAEBYEOK) 진행 로드맵 (ROADMAP)

> 마지막 갱신: 2026-12-31 (정식 명칭 `대한-새벽 (DAEHAN-SAEBYEOK)` · 기본 모델 ID `daehan-saebyeok`)

| 단계 | 상태 | 비중 | 주요 산출물 |
| :--- | :---: | :---: | :--- |
| **M0: 설계 · 초기화 · 베이스라인 · 클린업** | **완료** | 20% | `PLAN.md`, `docs/specs/01~11`, `docs/audits/00~04`, `docs/reviews/01~06`, `branding/`·`theme/` 제거, `chrony` `< 0.45 ms`, 커밋 `5b9695e` |
| **M1: P/E코어 핀닝 · AVX-VNNI · FP8 · 핫루프** | **완료** | 25% | `VQ165` `3.47x`(`381.17 GOPS`), `I8` `17.1x`(`1.77 TOPS`), `Qwen4-35B-A3B-FP8`(`56.07 GiB` → `38 GiB` `DHHOT002v3+DHSLAB02+DHPLE001+DHVIS001+1L MTP` 실기 변환 & `RTX 4070 SUPER` 상주 추론 성공), `O(1)` 디코딩 |
| **M2: 보안 게이트웨이 · 웹 UI · Orca 연동** | **완료** | 25% | `127.0.0.1:18080` 상시 기동, `token_store.rs`(`sbt_` SHA-256 4비트 RBAC + Self-DoS `429`), `models.toml` 핀, `/healthz` HMAC + `/readyz`, 원격 닥터 `10/10 PASS`, Orca `opencode2`/MCP/Claude/Codex 실연동 |
| **M3: NOVA L3 · 10Hz 하트비트 · ROS 2 어댑터** | **완료** | 20% | 독립 `Apache-2.0` 어댑터 3종(`87/87 PASS`) `systemd --user` 상시 기동(`saebyeok-edge:8444`, `saebyeok-ai-gate` 10Hz, `saebyeok-ros2-reader` `Publishers==0`) + `:8080/:8443/:7447` 무간섭 공존 |
| **M4: E1/E2/E3 연구 실증 · 깃허브 공개** | **완료** | 10% | `16seed`(`6/6 PASS`), `e2_e3_live`(`28/28 PASS`), `systemd` 6-유닛(`5/5 PASS`), `verify_release_hygiene.py --strict-git-history`(`7/7 PASS`), GitHub `Dawnilove/saebyeok` push 완료 |
| **M5: `대한-새벽` 전수 개편 · `v3.6.0` 초월 이식 · 실측 대조** | **완료** | 추가 | 7-Crate + 3-Adapter 5대 원칙 개편(`daehan-saebyeok` 브랜드 통일, 순수 Rust JPEG 코덱, Orca `ACP v1` + `OpenCode 2` 1번 줄 고정, GPU `LmHead` LoRA + `HC4`, `cpu8` 5.4GHz AVX-VNNI, 180s 캐시 보존, `<50ms` 취소, Landlock ABI v8, Rust `432` + Python `102` = `534` 시험 통과, 오리지널 `DAEHAN v3.6.0` 대비 전 항목 실측 벤치마크 완료) |
