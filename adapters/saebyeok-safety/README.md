<!-- SPDX-License-Identifier: Apache-2.0 -->
# `saebyeok-safety`

독립 `Apache-2.0`, `#![no_std]`, `#![forbid(unsafe_code)]`, 외부 크레이트 의존성 `0`개의 로보틱스 물리 안전 검증 크레이트다. 상류 `crates/`와 링크나 소스 공유가 없으며, 제안(Proposal)이 하위 제어기로 넘어가기 전 **거부 우선(Reject-First)** 결정론 2차 방어선 역할을 수행한다.

## 구성 모듈

1. `units`: 유한 실수 SI 스칼라 뉴타입 7종(`Meters`, `Radians`, `MetersPerSec`, `RadiansPerSec`, `MetersPerSecSq`, `RadiansPerSecSq`, `TimestampMonoNs`) + 고정 좌표계 `CoordFrame` + `no_std` 결정론 `sqrt_f64`·`sin_half_angle`. `NaN`, `±Inf`, 서브노멀은 생성자에서 즉시 거부한다.
2. `aoi` (P3): 2축 도달 가능 지연 게이트(`evaluate_motion_aoi_gate`). 관측 지연과 추론 지연 합 $\Delta t$에 대해 속도 포화 병진 상한 $d_{\text{trans}}(\Delta t)$과 각속도 포화 회전 상한 $\theta_{\text{err}}(\Delta t)$을 계산하며, 역행·미래 스탬프 및 `v=None` 결손 시 Fail-Closed로 동작한다.
3. `envelope` (P2-Lite): `Validated<T>` 비공개 타입 상태, 단조 시퀀스·만료 시각 검사, 장애물 센서 결손 거부, 범위 초과·단위 오입력 **거부 우선** 정책, 허용 미세 오차 내 차동구동 곡률($\kappa=\omega/v$) 보존 포화, 닫힌형 제동 정지거리 속도 상한 $v_{\text{safe}}$, 모터 온도 2단 감속·정지 차단.

## 검증

```bash
cargo test --manifest-path adapters/saebyeok-safety/Cargo.toml
```
