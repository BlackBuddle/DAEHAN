<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# OpenSpec: `slab-and-lut-engine`

- **Version**: `2.2.0` (2026-12-14, `HPE-BrainOS v3.1` Phase 2 Direct-NVMe `io_uring O_DIRECT | O_DSYNC` `2 MiB` Extent Writer & Zero-Hardcoding Dynamic Topology Contract)
- **Source Files**: `crates/daehan-contract/**`, `crates/daehan-core/**`, `crates/daehan-slab/**`

## 1. Canonical `DHSLAB02` Layer SuperSlab Format & Dynamic Model Topology (`DHSLAB01` Retired)
- **Single-Format Simplicity Rule**: `DHSLAB01` (`1 Expert = 1 Slab`, `2 MiB` per-expert padding) is permanently retired with `0` dual-format compatibility shims. All code and tests target `magic = b"DHSLAB02"`, `abi_version = 2`.
- **Dynamic Topology in `64 B` File Header (`#[repr(C)]`, `0` Implicit Padding)**:
  - `magic = b"DHSLAB02"`, `abi_version = 2`, `flags`, `slab_align_bytes = 2_097_152` (`2 MiB`), `layer_count <= MAX_LAYERS (128)`, `experts_per_layer <= 512`, `ple_slot_bytes` (`640 KiB` default for `Qwen4 PLE` forward-compatibility), `expert_cohesion_rho_q16`, `deltanet_layer_count <= layer_count`.
  - **Promoted Manifest Topology Fields (formerly `reserved[0..3]`)**: `hidden_dim: u32` (`1..=65536`), `intermediate_dim: u32` (`1..=131072`), `activation_elem_bytes: u16` (`{1, 2, 4}`), `active_top_k_default: u16` (`1..=experts_per_layer`), `reserved: [u32; 2]`, `header_crc32c: u32`.
  - Derived `layer_activation_bytes = hidden_dim * activation_elem_bytes` MUST be `64 B`-aligned (`% 64 == 0`) and `<= 262_144 B` (`256 KiB`), driving GPU Pinned-DMA and cold-cortex buffers without hardcoded model dimensions.
- **Layer SuperSlab Record (`2 MiB`-aligned start)**: Packs one layer's `experts_per_layer × 32 B` `ExpertSubSlice` table (`sub_offset_64b`, `sub_len_64b`, `expert_id`, `rows`, `cols`, `sub_crc32c`), `64 B`-aligned cold expert payloads (`1.65-bit` 64-entry VQ packed weights), reserved `PleLookupPort` slot, and a `64 B`-aligned **`DeltaNetFooterSummary`** (recurrent-state checkpoint digest + `layer_crc32c`).
- **Contract-Layer Bounds Audit**: Pure-safe `daehan-contract` MUST verify `2 MiB` SuperSlab alignment, `64 B` (`AVX-512` cacheline) sub-slice and activation alignment, checked arithmetic (`checked_add`), strict non-overlap, and `CRC32C` BEFORE `daehan-slab` maps memory or invokes SIMD kernels.
- **Reader-Refcounted Epoch Hot-Swap & Quarantined `io_uring O_DIRECT` Arena Reader/Writer**: Verify incoming `DHSLAB02` descriptors before flipping generation atomically; reclaim old arenas only when `active_readers: AtomicU32 == 0`. Quarantined Linux `io_uring` (`SYS_io_uring_setup` / `SYS_io_uring_enter`) inside `daehan-slab::aligned_arena` provides both `DirectArenaReader` (`IORING_OP_READ`, `O_RDONLY | O_DIRECT`) and `DirectArenaWriter` (`IORING_OP_WRITE`, `O_WRONLY | O_CLOEXEC | O_DIRECT | O_DSYNC`, strictly `0` `O_CREAT`, `2 MiB` extent-alignment enforcement, disjoint file-range check, and VMA-first `munmap` synchronous ring drain on poison/drop) with deterministic `SafeFileFallback` on Windows/CI.

## 2. Unprivileged `MADV_HUGEPAGE` Arena & L3 Sentinel Budgeter
- **Host RAM Coexistence (`E3` Verified `45.40 GB/s` on `DDR4-3200`)**:
  - `ram_gb >= 16`: Map `2 MiB`-aligned anonymous memory with `madvise(MADV_HUGEPAGE)` (`100%` `2 MiB` PMD `AnonHugePages` backing on Ubuntu `24.04.5` `[madvise]` without root `MAP_HUGETLB` reservation; optional `hugetlbfs` pin when configured).
  - `ram_gb < 16`: `Elastic` mode (`MADV_HUGEPAGE` + `MADV_DONTNEED` instant reclamation under `PSI`, `2,000 ms` hysteresis cooldown).
- **L3 Cache Clamping**: Enforce `sentinel_1_58b_bytes + endocrine_hot_index_bytes <= floor(0.35 * l3_bytes)` (`<= 5.6 MiB` on `i7-11700K` / `Ryzen 6900HX` `16 MiB` L3) so the always-on `L3` sentinel never evicts itself during `P8` GPU sleep.

## 3. Runtime-Dispatched `AVX-512 VBMI+VNNI` / `AVX2` / `Scalar` LUT Ladder
- **Single Runtime CPUID Ladder**:
  1. **`AVX-512 VBMI+VNNI` (`crates/daehan-slab/src/simd_avx512.rs`, `64 B` slice align)**: Unpacks four `6-bit` (`1.65-bit/weight`) indices per `192 B` block, executes in-register `64 B` table lookup via `_mm512_permutexvar_epi8` (`vpermb`), and accumulates via `_mm512_dpbusd_epi32` (`vpdpbusd`) (`E3` measured `7,176.82 GOPS @ 4.40 GHz` across `8C` on `i7-11700K`).
  2. **`AVX2` Fallback (`crates/daehan-slab/src/simd_avx2.rs`, `32 B` slice align)**: 4-way `_mm256_shuffle_epi8` + `_mm256_blendv_epi8` + overflow-safe `i16`/`i32` accumulation (`E3` measured `1,380.40 GOPS`), plus `i16`-split `1.58-bit` ternary LUT (`0b11 -> 0`) for the `L3` sentinel.
  3. **Safe Scalar Reference (`daehan-core`)**: Automatic circuit-breaker fallback on missing SIMD flags, unaligned slice, `NaN`/`Inf` activation, or `CRC32C` mismatch (`fallback_count += 1`).
- **Zero Post-Init Heap Allocation**: After `SuperSlabArena` initialization completes, cold-cortex inference loops MUST execute `0` heap allocations (`post_init_alloc_bytes == 0`).

## 4. `E2` & `E3` Verification Commands
- `python scripts/t0_boundary_check.py`
- `cargo test -p daehan-contract -p daehan-core -p daehan-slab --release`
- `daehan-4070s` (`E3`): verify `AVX-512 VBMI+VNNI` parity (`max_abs_err <= 1e-5`) against `AVX2` and scalar reference with `AnonHugePages` `2 MiB` PMD backing.
