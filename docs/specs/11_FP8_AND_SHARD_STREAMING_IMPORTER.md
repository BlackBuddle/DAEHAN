# `FP8 (F8_E4M3)` 역양자화 및 샤드 단위 스트리밍 임포터 상세 설계

> 작성: Carbon 워커 4 (`FP8 Streaming Importer Architect`, 2026-12-30)
> 실측 대상: `Qwen/Qwen4-35B-A3B-FP8` (33샤드, `60.166 GB`) · `Qwen/Qwen3.6-35B-A3B-FP8` (42샤드)

---

## 1. 실제 Hugging Face 헤더 실측 핵심 발견 3건

1. **PLE 공유 스칼라 스케일 (`model-00001` 단독 존재)**:
   - `Qwen4-35B-A3B-FP8`의 128개 PLE 샤드(`ngram_embedding.shard_{0..127}.weight`, `[1250028, 128]`, `F8_E4M3`, 합계 `20.48 GB`)는 개별 `.weight_scale_inv`가 아니라 **`model-00001`에만 있는 단일 공유 스칼라 `...ngram_embedding.weight_scale` (`BF16 [1] = 0x3BA8 = 0.005126953125`)**을 곱해 역양자화한다.
   - → 부모 모듈 공유 `.weight_scale` 탐색 + `model-00001` 삭제 후에도 유지되는 인메모리 스케일 캐시(`<= 8.1 MiB`) 필수.
2. **스케일 dtype 다형성**: `Qwen4`는 `F32`, `Qwen3.6`은 `BF16` → 스케일 디코더는 `F32 | BF16 | F16` 전수 수용 필수.
3. **비순차 샤드 수명과 피크 디스크 (`100 GB` 디스크 돌파)**:
   - 입력 `60.166 GB` + DAEHAN 출력(`NF4_G32` PLE) `39.782 GB` = 일괄 보관(`KeepAll`) 시 `99.95 GB`(`I8` 시 `110.87 GB`) → `ENOSPC`.
   - `ImportStep` 전순서(`InitMeta` → `PleSubShard(0..127)` → `Vision` → `GlobalHotHead` → `BackboneLayer(0..39)` → `HostTailEmbed` → `Mtp`) 기반 지연 스테이징 + 완료 즉시 `unlink`(`StageAndClean`) 적용 시 **피크 디스크 `48.22 GB` (`44.91 GiB`)**로 억제 (`100 GB` 여유에서 `> 40 GB` 마진 확보!).

---

## 2. 크레이트별 수정 지점

- **`crates/daehan-core/src/safetensors.rs`**:
  - `SafetensorsDtype::F8_E4M3` (`elem_bytes() = 1`) 추가 (`decode_tensor_bytes_to_f32` 단독 무스케일 호출은 계속 Fail-Closed 거부).
  - `const FP8_E4M3_LUT_BITS: [u32; 256]` + `pub const fn fp8_e4m3_to_f32(u8) -> f32` (주의: `0x78..=0x7E`는 `Inf`가 아니라 정규수 `256..448`, 오직 `0x7F`/`0xFF`만 `NaN` Fail-Closed).
  - `Fp8ScaleLayout::{PerTensorScalar, Block2D, Block3D}` + `dequantize_fp8_e4m3_subrange_to_f32` (연속 `block_c` 스팬 내부 나눗셈 `0`회).
- **`crates/daehan-slab/src/checkpoint_stream.rs`**:
  - `ImportStep`, `ShardCleanupMode::{KeepAll, StageAndClean, ConsumeTempInput}`, `ShardFetchPort`, `ShardSlotState::{Unopened, Loaded, Evicted}`.
  - `SafetensorsDirectoryStreamer` 내부 `Mutex<ShardSlot>` + `fp8_scale_cache`로 기존 `&self` 8스레드 병렬 VQ 피팅 API 100% 호환 유지 (`File::open`+`seek`+`read_exact` `16 MiB` 청크는 락 밖 병렬 실행).
  - `complete_step(&self, step: ImportStep)` 시 `last_step <= step`인 임시 샤드 즉시 `unlink` + `Drop` 잔여 `.part` 정리. (`ConsumeTempInput` 시 HF 캐시 심볼릭 링크 감지하면 Fail-Closed 차단).
- **`crates/daehan-slab/src/vision_stream.rs`**: `convert_safetensors_vision_with_streamer(streamer, ...)` 분리로 `Vision`을 `PLE` 직후 조기 추출(`model-00011` 핀 조기 해제).
- **`crates/daehan-slab/src/universal_import.rs`** & **`crates/daehanctl/src/main.rs`**: `quantization_config.weight_block_size` 파싱, `--staging-dir` / `--shard-source-dir` / `--consume-input-shards` CLI 옵션 추가.

---

## 3. 검증 오라클 (단위·회귀 테스트)
1. `test_fp8_e4m3_exhaustive_256_bit_exact_oracle`: `0x00..=0xFF` 256바이트 전수 비트 동치 + `0x78..=0x7E` 정규수(`256..448`) + `0x7F`/`0xFF` NaN Fail-Closed.
2. `test_fp8_e4m3_subrange_stitching_2d_tail_3d_bit_exact`: 비정렬 `[300, 260]` 2D 꼬리 & `[4, 256, 256]` 3D Fused 분할 서브레인지 `0 ULP` 일치.
3. `test_fp8_to_f32_to_nf4g32_vq165_i8_bit_exact_equivalence`: `dir_fp8` vs 사전 역양자화 `dir_f32_oracle` 출력(`model.daehan-ple`, `model.daehan-slab`, `model.daehan-hot`) 바이트 및 `CRC32C` 100% 일치.
4. `test_sharded_fp8_stage_and_clean_lifecycle_and_zero_orphan_on_error`: 동시 스테이징 `<= 3`샤드, 정상/오류 종료 후 잔여 `.part`/스테이징 파일 `0`개.
