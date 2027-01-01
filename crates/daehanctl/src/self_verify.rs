// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Hardware & simulation self-verification runner (`daehanctl self-verify`).
//!
//! Default mode is strictly non-destructive (`0` bytes written to raw `PARTLABEL=daehan-hippocampus`);
//! opt-in `--verify-raw-roundtrip` exercises `4 MiB` (`0..4 MiB`) `io_uring O_DIRECT | O_DSYNC`
//! write -> readback -> guaranteed zero-restore proof on the blank `daehan-hippocampus` partition.

use core::hint::black_box;
use std::fs;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Instant;

use daehan_contract::{
    compute_contract_fingerprint_hex, compute_contract_fingerprint_sha256, compute_sol_pct,
    crc32c, encode_q16, verify_contract_provenance, EndocrineControlAction, GpuPowerState,
    KvQuantMode, ModelTopologySpec, SuperSlabHeader, DAEHAN_FORMAT_WATERMARKS, DAEHAN_LINEAGE_ID,
    DAEHAN_ORIGIN_AUTHOR, MAX_HOT_PTX_KERNEL_REGS,
};
use daehan_core::{
    vq165_dot_packed_scalar_i32, vq165_gemv_scalar_f32, vq165_pack_row_into,
    vq165_packed_row_bytes, LyapunovDeficitQueues,
};
use daehan_cortex_gpu::{
    f32_kv_token_bytes, kv_mode_byte_savings_fraction, load_builtin_hot_kernels,
    open_hot_cortex_auto, open_hot_cortex_from_header, planar_rht_kv_token_bytes,
    AllGpuFastPathFlag, CortexBackendKind, CortexError, HotExpertResidencyBitmap, KernelArg,
    KernelLaunchSpec, ALL_GPU_FASTPATH_FLAG_BYTES,
    BUILTIN_CHECK_RESIDENCY_BITMAP_FASTPATH_U32_MODULE_ID, DEFAULT_PIPELINE_LAYERS,
    LAYER_ACTIVATION_DMA_BYTES, RESIDENCY_BITMAP_BYTES, ROUTER_TOPK_RECORD_BYTES,
};
use daehan_slab::{
    host_supports_avx512_vbmi_vnni, read_linux_anon_hugepages_kb,
    read_linux_vma_anon_hugepages_kb, serialize_dhslab02, serialize_single_layer_dhslab02,
    AlignedArena, ColdExpertBuildEntry, DirectArenaReader, DirectArenaWriter, DirectIoBackendKind,
    DirectIoError, DirectReadReq, DirectWriteReq, EpochSlabStore, LayerSuperSlabBuildEntry,
    LoadedSuperSlabGeneration, SimdLutBackend, Vq165LutDispatcher, HUGEPAGE_ALIGN,
};
use daehand::{
    decode_and_verify_staged_record, discover_hippocampus_device, execute_full_brain_token_step,
    validate_raw_hippocampus_device_path, AdaptiveLookaheadPolicy, CoalescingWriteStagingRing,
    DailyTbwBudgetGuard, COALESCE_EXTENT_BYTES, DEFAULT_HIPPOCAMPUS_PARTLABEL_NAME,
    DEFAULT_RAW_HIPPOCAMPUS_PARTLABEL,
};

fn percentile_ms(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn backend_name(b: CortexBackendKind) -> &'static str {
    match b {
        CortexBackendKind::CudaDriver => "CudaDriver",
        CortexBackendKind::SimFallback => "SimFallback",
    }
}

fn simd_name(b: SimdLutBackend) -> &'static str {
    match b {
        SimdLutBackend::Avx512VbmiVnni => "Avx512VbmiVnni",
        SimdLutBackend::Avx2 => "Avx2",
        SimdLutBackend::ScalarFallback => "ScalarFallback",
    }
}

fn direct_io_name(b: DirectIoBackendKind) -> &'static str {
    match b {
        DirectIoBackendKind::LinuxKernelIoUring => "LinuxKernelIoUring",
        DirectIoBackendKind::SafeFileFallback => "SafeFileFallback",
    }
}

struct ScopedProbeFile(PathBuf);

impl Drop for ScopedProbeFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// Panic-safe & early-return-safe RAII guard that performs best-effort `4 MiB` (`2 x 2 MiB`)
/// `0x00` `O_DIRECT | O_DSYNC` zero-restore on `Drop` if disarmed verification has not succeeded.
struct RawExtentZeroRestoreGuard<'a> {
    dev_path: &'a Path,
    armed: bool,
}

impl<'a> RawExtentZeroRestoreGuard<'a> {
    fn new(dev_path: &'a Path) -> Self {
        Self {
            dev_path,
            armed: false,
        }
    }

    fn arm(&mut self) {
        self.armed = true;
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for RawExtentZeroRestoreGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        if let Ok(zero_4m) = AlignedArena::new_hugepage_aligned(2 * COALESCE_EXTENT_BYTES) {
            if let Ok(mut z_writer) = DirectArenaWriter::open_existing(
                self.dev_path,
                8,
                true,
                true,
                COALESCE_EXTENT_BYTES,
            ) {
                if z_writer.o_direct_active() {
                    let z_reqs = [
                        DirectWriteReq {
                            file_offset: 0,
                            arena_offset: 0,
                            byte_len: COALESCE_EXTENT_BYTES,
                        },
                        DirectWriteReq {
                            file_offset: COALESCE_EXTENT_BYTES as u64,
                            arena_offset: COALESCE_EXTENT_BYTES,
                            byte_len: COALESCE_EXTENT_BYTES,
                        },
                    ];
                    let _ = z_writer.write_batch_from_arena(&z_reqs, &zero_4m);
                }
            }
        }
    }
}

pub fn cmd_self_verify(args: &[String]) -> Result<(), String> {
    let mut prefer_sim = false;
    let mut verify_raw_roundtrip = false;
    let mut json_out: Option<PathBuf> = None;
    let mut kv_quant_mode = KvQuantMode::RhtInt8;
    let mut queue_timeout_secs = crate::openai_wire::DEFAULT_QUEUE_TIMEOUT_SECS;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--sim" => {
                prefer_sim = true;
                i += 1;
            }
            "--verify-raw-roundtrip" => {
                verify_raw_roundtrip = true;
                i += 1;
            }
            "--json-out" => {
                i += 1;
                let p = args.get(i).ok_or("--json-out requires a file path")?;
                json_out = Some(PathBuf::from(p));
                i += 1;
            }
            "--kv-quant" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--kv-quant requires 'rht_int8', 'f32', 'biphasic_q2', 'biphasic_q3', or 'biphasic_q4'")?;
                kv_quant_mode = KvQuantMode::parse_str(v)?;
                i += 1;
            }
            "--queue-timeout" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--queue-timeout requires a u64 seconds value")?;
                queue_timeout_secs = v
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --queue-timeout '{v}': {e}"))?;
                i += 1;
            }
            other => return Err(format!("unknown self-verify option '{other}'")),
        }
    }

    if verify_raw_roundtrip && prefer_sim {
        return Err(
            "--verify-raw-roundtrip cannot be combined with --sim (requires real raw NVMe block device)"
                .into(),
        );
    }

    // 0. Compile-time Contract Provenance Anchor & Watermark Verification
    let provenance_digest = verify_contract_provenance()
        .map_err(|e| format!("contract provenance verification failed: {e}"))?;
    if provenance_digest != compute_contract_fingerprint_sha256() {
        return Err("contract provenance SHA-256 digest mismatch".into());
    }
    let provenance_hex = compute_contract_fingerprint_hex();
    if provenance_hex.len() != 64 {
        return Err("contract provenance hex digest invalid length".into());
    }

    // =========================================================================
    // 1. Hot Cortex: runtime libcuda.so.1 + 1-block PTX P0 kick + 40x8KB async Pinned-DMA
    // =========================================================================
    let mut cortex = open_hot_cortex_auto(prefer_sim, DEFAULT_PIPELINE_LAYERS)
        .map_err(|e| format!("open_hot_cortex_auto failed: {e}"))?;
    let cortex_kind = cortex.backend_kind();
    let telem_init = cortex.live_gpu_telemetry();

    let deep = cortex
        .evaluate_power_transition(2400.0, false, 1800.0)
        .map_err(|e| e.to_string())?;
    if deep.new_state != GpuPowerState::DeepSleep {
        return Err(format!("expected DeepSleep state, got {:?}", deep.new_state));
    }
    let act_8kb = [0x3Cu8; LAYER_ACTIVATION_DMA_BYTES];
    if cortex.submit_layer_activation_dma(0, &act_8kb)
        != Err(CortexError::P0WakeKickRequiredBeforeDma)
    {
        return Err("DeepSleep fail-closed DMA guard did not trigger".into());
    }
    let wake_rep = cortex.wake_p0_if_needed().map_err(|e| e.to_string())?;
    if !wake_rep.p0_ptx_kick_fired || cortex.p0_kick_count() == 0 {
        return Err("mandatory 1-block PTX P0 wake kick did not fire".into());
    }

    let valid_ptx = b".version 7.0\n.target sm_80\n.address_size 64\n.visible .entry q4_hot_gemv()\n{\n    ret;\n}\n";
    cortex
        .load_module_image("q4_hot_gemv_mod", valid_ptx, "q4_hot_gemv")
        .map_err(|e| format!("load_module_image(PTX) failed: {e}"))?;
    load_builtin_hot_kernels(&mut *cortex)
        .map_err(|e| format!("load_builtin_hot_kernels failed: {e}"))?;
    let ptx_audit_attrs = cortex
        .audit_hot_kernels_zero_spill()
        .map_err(|e| format!("audit_hot_kernels_zero_spill failed (fail-closed): {e}"))?;
    let mut ptx_max_regs = 0u32;
    let mut ptx_max_local_bytes = 0u32;
    for attr in &ptx_audit_attrs {
        ptx_max_regs = ptx_max_regs.max(attr.num_regs);
        ptx_max_local_bytes = ptx_max_local_bytes.max(attr.local_size_bytes);
        if attr.local_size_bytes > 0 || attr.num_regs > MAX_HOT_PTX_KERNEL_REGS {
            return Err(format!(
                "PTX kernel '{}' failed 0-spill gate: local_size_bytes={}, num_regs={} (limit <= {})",
                attr.module_name, attr.local_size_bytes, attr.num_regs, MAX_HOT_PTX_KERNEL_REGS
            ));
        }
    }
    let ptx_audited_count = ptx_audit_attrs.len();
    for required_mod in [
        daehan_cortex_gpu::hot_kernels::BUILTIN_GQA_ATTN_SPLIT_KV_LOWBIT_LSE_F32_MODULE_ID,
        daehan_cortex_gpu::hot_kernels::BUILTIN_SPLIT_KV_LSE_MERGE_F32_MODULE_ID,
    ] {
        if !ptx_audit_attrs.iter().any(|a| a.module_name == required_mod) {
            return Err(format!(
                "Clause 21 PTX audit missing required biphasic module '{required_mod}'"
            ));
        }
    }

    let mut out_pipeline = vec![0u8; DEFAULT_PIPELINE_LAYERS * LAYER_ACTIVATION_DMA_BYTES];
    for _ in 0..50 {
        for l in 0..DEFAULT_PIPELINE_LAYERS {
            cortex
                .submit_layer_activation_dma(l, &act_8kb)
                .map_err(|e| e.to_string())?;
        }
        let _ = cortex
            .sync_token_pipeline(&mut out_pipeline)
            .map_err(|e| e.to_string())?;
    }

    let dma_tokens = 400usize;
    let mut dma_samples_ms = Vec::with_capacity(dma_tokens);
    let mut dma_sum_ms = 0.0f64;
    for tok in 0..dma_tokens {
        let t0 = Instant::now();
        for l in 0..DEFAULT_PIPELINE_LAYERS {
            cortex
                .submit_layer_activation_dma(l, &act_8kb)
                .map_err(|e| e.to_string())?;
        }
        if tok == 0 {
            // Verify PTX module launch on stream during first active token pass.
            cortex
                .launch_module_kernel(&KernelLaunchSpec::single_layer_1d(
                    "q4_hot_gemv_mod",
                    4,
                    128,
                    DEFAULT_PIPELINE_LAYERS - 1,
                ))
                .map_err(|e| e.to_string())?;
        }
        let sync_rep = cortex
            .sync_token_pipeline(&mut out_pipeline)
            .map_err(|e| e.to_string())?;
        let full_step_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if sync_rep.queued_layers != 40 || sync_rep.stream_sync_calls != 1 {
            return Err("invalid pipeline sync telemetry counters".into());
        }
        dma_sum_ms += full_step_ms;
        dma_samples_ms.push(full_step_ms);
    }
    let telem_active = cortex.live_gpu_telemetry();
    dma_samples_ms.sort_by(f64::total_cmp);
    let dma_mean_ms = dma_sum_ms / (dma_tokens as f64);
    let dma_p50_ms = percentile_ms(&dma_samples_ms, 0.50);
    let dma_p95_ms = percentile_ms(&dma_samples_ms, 0.95);
    let dma_p99_ms = percentile_ms(&dma_samples_ms, 0.99);
    if dma_mean_ms > 0.50 {
        return Err(format!(
            "40x8KB async Pinned-DMA mean {:.4} ms exceeded 0.50 ms budget",
            dma_mean_ms
        ));
    }

    // =========================================================================
    // 2. Cold Cortex: AVX-512 VBMI+VNNI 1.65-bit 64-entry VQ-LUT bit-exactness & GOPS
    // =========================================================================
    const ROWS: usize = 256;
    const COLS: usize = 4096;
    let row_bytes = vq165_packed_row_bytes(COLS);
    let mut codebook_64 = [0i8; 64];
    for (idx, slot) in codebook_64.iter_mut().enumerate() {
        *slot = if idx == 0 {
            -128
        } else if idx == 63 {
            127
        } else {
            ((idx as i16 * 4) - 128).clamp(-128, 127) as i8
        };
    }
    let mut raw_packed = vec![0u8; ROWS * row_bytes];
    let mut idx_row = vec![0u8; COLS];
    for r in 0..ROWS {
        for c in 0..COLS {
            idx_row[c] = ((r * 37 + c * 13 + 7) & 0x3F) as u8;
        }
        vq165_pack_row_into(
            &idx_row,
            COLS,
            &mut raw_packed[r * row_bytes..(r + 1) * row_bytes],
        );
    }
    let mut acts_i8 = vec![0i8; COLS];
    for (c, x) in acts_i8.iter_mut().enumerate() {
        *x = if c % 11 == 0 {
            -128
        } else if c % 13 == 0 {
            127
        } else {
            (((c * 29 + 17) % 251) as i32 - 125) as i8
        };
    }
    let row_scales: Vec<f32> = (0..ROWS)
        .map(|r| 0.0078125 * (1.0 + (r % 16) as f32 * 0.05))
        .collect();
    let act_scale = 0.03125f32;

    let single_ce = [ColdExpertBuildEntry::vq165(
        0,
        ROWS as u32,
        COLS as u32,
        &raw_packed,
    )];
    let single_slab =
        serialize_single_layer_dhslab02(&single_ce, 16, 256, 0.97).map_err(|e| e.to_string())?;
    let single_gen =
        LoadedSuperSlabGeneration::from_aligned_arena(single_slab).map_err(|e| e.to_string())?;
    let (_, aligned_vq_matrix) = single_gen
        .layer_expert_slice(0, 0)
        .ok_or("missing cold expert 0 in single_gen")?;

    let disp = Vq165LutDispatcher::new();
    let avx512_supported = host_supports_avx512_vbmi_vnni();
    let mut max_i32_diff_best: i64 = 0;
    let mut max_i32_diff_avx2: i64 = 0;

    for r in 0..ROWS {
        let r_slice = &aligned_vq_matrix[r * row_bytes..(r + 1) * row_bytes];
        let r_crc = crc32c(r_slice);
        let oracle = vq165_dot_packed_scalar_i32(r_slice, &codebook_64, &acts_i8);

        disp.set_force_scalar(false);
        disp.set_force_avx2_max(false);
        let (dot_best, _) =
            disp.dot_packed_checked(r_slice, &codebook_64, &acts_i8, Some(r_crc), 1.0);
        max_i32_diff_best = max_i32_diff_best.max((i64::from(dot_best) - i64::from(oracle)).abs());

        disp.set_force_avx2_max(true);
        let (dot_avx2, _) =
            disp.dot_packed_checked(r_slice, &codebook_64, &acts_i8, Some(r_crc), 1.0);
        max_i32_diff_avx2 = max_i32_diff_avx2.max((i64::from(dot_avx2) - i64::from(oracle)).abs());
    }
    disp.set_force_avx2_max(false);
    disp.set_force_scalar(false);
    if max_i32_diff_best != 0 || max_i32_diff_avx2 != 0 {
        return Err(format!(
            "VQ165 i32 bit-exact parity failed: best_diff={max_i32_diff_best}, avx2_diff={max_i32_diff_avx2}"
        ));
    }

    let mut out_scalar = vec![0.0f32; ROWS];
    let mut out_simd = vec![0.0f32; ROWS];
    vq165_gemv_scalar_f32(
        aligned_vq_matrix,
        &codebook_64,
        &row_scales,
        act_scale,
        &acts_i8,
        ROWS,
        COLS,
        &mut out_scalar,
    );
    let active_simd = disp.gemv_checked(
        aligned_vq_matrix,
        &codebook_64,
        &row_scales,
        act_scale,
        &acts_i8,
        ROWS,
        COLS,
        &mut out_simd,
        None,
    );
    let mut max_f32_abs_err = 0.0f32;
    for r in 0..ROWS {
        max_f32_abs_err = max_f32_abs_err.max((out_simd[r] - out_scalar[r]).abs());
    }
    if max_f32_abs_err > 1e-5 {
        return Err(format!(
            "VQ165 GEMV f32 max_abs_err {max_f32_abs_err} > 1e-5"
        ));
    }

    // Native Rust single-thread & multi-thread (up to 8 physical cores) 1.65b VQ-LUT throughput
    let ops_per_gemv = (2 * ROWS * COLS) as f64; // 2,097,152 Ops per 256x4096 GEMV
    let st_iters = 200usize;
    for _ in 0..16 {
        let _ = disp.gemv_checked(
            aligned_vq_matrix,
            &codebook_64,
            &row_scales,
            act_scale,
            &acts_i8,
            ROWS,
            COLS,
            &mut out_simd,
            None,
        );
    }
    let t_st = Instant::now();
    for _ in 0..st_iters {
        let _ = disp.gemv_checked(
            black_box(aligned_vq_matrix),
            black_box(&codebook_64),
            black_box(&row_scales),
            act_scale,
            black_box(&acts_i8),
            ROWS,
            COLS,
            &mut out_simd,
            None,
        );
        black_box(&out_simd);
    }
    let vq_1t_gops = (ops_per_gemv * (st_iters as f64)) / t_st.elapsed().as_secs_f64().max(1e-9) / 1e9;

    let worker_threads = thread::available_parallelism()
        .map(|n| (n.get() / 2).clamp(1, 8))
        .unwrap_or(1);
    let mt_iters = 600usize;
    let t_mt = Instant::now();
    thread::scope(|s| {
        for _ in 0..worker_threads {
            let row_scales_ref = &row_scales;
            let acts_ref = &acts_i8;
            let cb_ref = &codebook_64;
            s.spawn(move || {
                let local_disp = Vq165LutDispatcher::new();
                let mut local_out = [0.0f32; ROWS];
                for _ in 0..mt_iters {
                    let _ = local_disp.gemv_checked(
                        black_box(aligned_vq_matrix),
                        black_box(cb_ref),
                        black_box(row_scales_ref),
                        act_scale,
                        black_box(acts_ref),
                        ROWS,
                        COLS,
                        &mut local_out,
                        None,
                    );
                    black_box(&local_out);
                }
            });
        }
    });
    let vq_mt_gops = (ops_per_gemv * (mt_iters as f64) * (worker_threads as f64))
        / t_mt.elapsed().as_secs_f64().max(1e-9)
        / 1e9;

    // L1/L2-resident 32x512 (12 KiB packed) tile compute roofline across worker_threads
    const TILE_ROWS: usize = 32;
    const TILE_COLS: usize = 512;
    let tile_bytes = TILE_ROWS * vq165_packed_row_bytes(TILE_COLS);
    let tile_matrix = &aligned_vq_matrix[..tile_bytes];
    let tile_acts = &acts_i8[..TILE_COLS];
    let tile_scales = &row_scales[..TILE_ROWS];
    let tile_ops = (2 * TILE_ROWS * TILE_COLS) as f64;
    let tile_iters = 20_000usize;
    let t_tile = Instant::now();
    thread::scope(|s| {
        for _ in 0..worker_threads {
            let cb_ref = &codebook_64;
            s.spawn(move || {
                let local_disp = Vq165LutDispatcher::new();
                let mut local_out = [0.0f32; TILE_ROWS];
                for _ in 0..tile_iters {
                    let _ = local_disp.gemv_checked(
                        black_box(tile_matrix),
                        black_box(cb_ref),
                        black_box(tile_scales),
                        act_scale,
                        black_box(tile_acts),
                        TILE_ROWS,
                        TILE_COLS,
                        &mut local_out,
                        None,
                    );
                    black_box(&local_out);
                }
            });
        }
    });
    let vq_l2_roofline_gops = (tile_ops * (tile_iters as f64) * (worker_threads as f64))
        / t_tile.elapsed().as_secs_f64().max(1e-9)
        / 1e9;

    // =========================================================================
    // 3. DHSLAB02 2 MiB MADV_HUGEPAGE SuperSlab + Epoch Hot-Swap + MADV_DONTNEED
    // =========================================================================
    let layer_entries: Vec<LayerSuperSlabBuildEntry<'_>> = (0..8usize)
        .map(|l| LayerSuperSlabBuildEntry::new(l % 4 != 3, &single_ce))
        .collect();
    let multi_arena =
        serialize_dhslab02(&layer_entries, 256, 655_360, 0.97, 0).map_err(|e| e.to_string())?;
    let swap_bytes = multi_arena.as_slice().to_vec();
    let multi_gen =
        LoadedSuperSlabGeneration::from_aligned_arena(multi_arena).map_err(|e| e.to_string())?;
    let slab_len_bytes = multi_gen.arena_len();
    let slab_aligned_2m = multi_gen.is_hugepage_aligned();
    let slab_advised = multi_gen.hugepage_advised();
    let vma_ep1_kb = read_linux_vma_anon_hugepages_kb(multi_gen.arena_ptr_addr());

    if !slab_aligned_2m || slab_len_bytes % HUGEPAGE_ALIGN != 0 {
        return Err("DHSLAB02 arena failed 2 MiB alignment invariant".into());
    }

    let store = EpochSlabStore::new(multi_gen, 32);
    let new_epoch = store.hot_swap(&swap_bytes).map_err(|e| e.to_string())?;
    let vma_ep2_kb = {
        let rg = store.acquire_reader().map_err(|e| e.to_string())?;
        let g2 = rg.generation().ok_or("missing swapped generation")?;
        read_linux_vma_anon_hugepages_kb(g2.arena_ptr_addr())
    };

    let mut reclaim_probe =
        AlignedArena::new_hugepage_aligned(16 * 1024 * 1024).map_err(|e| e.to_string())?;
    let reclaim_before_kb = read_linux_vma_anon_hugepages_kb(reclaim_probe.as_ptr_addr());
    let _ = reclaim_probe
        .advise_dontneed_range(0, 16 * 1024 * 1024)
        .map_err(|e| e.to_string())?;
    let reclaim_after_kb = read_linux_vma_anon_hugepages_kb(reclaim_probe.as_ptr_addr());
    let proc_anon_huge_kb = read_linux_anon_hugepages_kb();

    if let (Some(ep1), Some(ep2)) = (vma_ep1_kb, vma_ep2_kb) {
        let expected_kb = (slab_len_bytes / 1024) as u64;
        if let Ok(thp) = fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled") {
            if thp.contains("[always]") || thp.contains("[madvise]") {
                if ep1 != expected_kb || ep2 != expected_kb {
                    return Err(format!(
                        "DHSLAB02 AnonHugePages PMD mismatch: ep1={ep1} kB, ep2={ep2} kB, expected={expected_kb} kB"
                    ));
                }
                if reclaim_after_kb.unwrap_or(0) != 0 {
                    return Err("MADV_DONTNEED failed to reclaim AnonHugePages".into());
                }
            }
        }
    }

    // =========================================================================
    // 4. Unified Full-Brain Token Step, Phase 2 Dynamic Topology + DP4A PTX GEMV,
    //    and Zero-Hardcoding Hippocampus (`sysfs` + `io_uring` Read-Only Probe)
    // =========================================================================
    let mut queues = LyapunovDeficitQueues::default();
    let full_step = execute_full_brain_token_step(
        &mut *cortex,
        &store,
        &disp,
        &mut queues,
        1.25,
        2.0,
        0.78,
        &act_8kb,
        &mut out_pipeline,
        0,
        0,
        &codebook_64,
        &row_scales,
        act_scale,
        &acts_i8,
        &mut out_simd,
    )
    .map_err(|e| format!("execute_full_brain_token_step failed: {e:?}"))?;

    let gpu_caps = cortex.device_caps().clone();
    let dynamic_vram_budget = cortex.resident_vram_bytes();

    // 4a. Phase 2-B1: Verify manifest-driven non-40L / non-8KB dynamic topology (24L x 10,240B)
    let dyn_topo = ModelTopologySpec::new(5120, 1536, 2, 6);
    let dyn_hdr = SuperSlabHeader::with_topology(24, 128, 655_360, encode_q16(0.96), 18, 0, dyn_topo);
    let mut dyn_cortex = open_hot_cortex_from_header(prefer_sim, &dyn_hdr)
        .map_err(|e| format!("open_hot_cortex_from_header(24x10KB) failed: {e}"))?;
    let _ = dyn_cortex.wake_p0_if_needed().map_err(|e| e.to_string())?;
    let act_10kb = vec![0x4Du8; 10_240];
    let mut out_dyn = vec![0u8; 24 * 10_240];
    for l in 0..24 {
        dyn_cortex
            .submit_layer_activation_dma(l, &act_10kb)
            .map_err(|e| e.to_string())?;
    }
    let dyn_sync = dyn_cortex
        .sync_token_pipeline(&mut out_dyn)
        .map_err(|e| e.to_string())?;
    if dyn_sync.queued_layers != 24 || dyn_cortex.layer_activation_bytes() != 10_240 {
        return Err("dynamic 24x10KB manifest topology pipeline verification failed".into());
    }
    drop(dyn_cortex);

    // 4b. Phase 2-B2: Parameterized PTX `daehan_dp4a_gemv_f32` (256x4096 INT8/FP32) parity & GOPS
    let mut gemv_w_i8 = vec![0i8; ROWS * COLS];
    for r in 0..ROWS {
        for c in 0..COLS {
            gemv_w_i8[r * COLS + c] = codebook_64[(r * 37 + c * 13 + 7) & 0x3F];
        }
    }
    let mut gemv_oracle = vec![0.0f32; ROWS];
    for r in 0..ROWS {
        let mut acc = 0i32;
        for c in 0..COLS {
            acc += i32::from(gemv_w_i8[r * COLS + c]) * i32::from(acts_i8[c]);
        }
        gemv_oracle[r] = (acc as f32) * (row_scales[r] * act_scale);
    }
    let w_u8: Vec<u8> = gemv_w_i8.iter().map(|&v| v as u8).collect();
    let x_u8: Vec<u8> = acts_i8.iter().map(|&v| v as u8).collect();
    let mut scales_u8 = Vec::with_capacity(ROWS * 4);
    for &s in &row_scales {
        scales_u8.extend_from_slice(&s.to_le_bytes());
    }

    let buf_w = cortex
        .alloc_device_buffer(w_u8.len())
        .map_err(|e| e.to_string())?;
    let buf_s = cortex
        .alloc_device_buffer(scales_u8.len())
        .map_err(|e| e.to_string())?;
    let buf_x = cortex
        .alloc_device_buffer(x_u8.len())
        .map_err(|e| e.to_string())?;
    let buf_y = cortex
        .alloc_device_buffer(ROWS * 4)
        .map_err(|e| e.to_string())?;

    cortex
        .upload_device_buffer(buf_w, 0, &w_u8)
        .map_err(|e| e.to_string())?;
    cortex
        .upload_device_buffer(buf_s, 0, &scales_u8)
        .map_err(|e| e.to_string())?;
    cortex
        .upload_device_buffer(buf_x, 0, &x_u8)
        .map_err(|e| e.to_string())?;

    let gemv_spec = KernelLaunchSpec::for_dp4a_gemv(ROWS as u32, 0);
    let gemv_args = [
        KernelArg::DeviceBuffer {
            buffer_id: buf_w,
            byte_offset: 0,
        },
        KernelArg::DeviceBuffer {
            buffer_id: buf_s,
            byte_offset: 0,
        },
        KernelArg::DeviceBuffer {
            buffer_id: buf_x,
            byte_offset: 0,
        },
        KernelArg::DeviceBuffer {
            buffer_id: buf_y,
            byte_offset: 0,
        },
        KernelArg::U32(ROWS as u32),
        KernelArg::U32(COLS as u32),
        KernelArg::F32(act_scale),
    ];

    // Warmup + numerical parity check
    for _ in 0..16 {
        cortex
            .launch_kernel_with_args(&gemv_spec, &gemv_args)
            .map_err(|e| e.to_string())?;
    }
    let mut y_bytes = vec![0u8; ROWS * 4];
    cortex
        .download_device_buffer(buf_y, 0, &mut y_bytes)
        .map_err(|e| e.to_string())?;

    let mut dp4a_max_abs_err = 0.0f32;
    for r in 0..ROWS {
        let got = f32::from_le_bytes([
            y_bytes[r * 4],
            y_bytes[r * 4 + 1],
            y_bytes[r * 4 + 2],
            y_bytes[r * 4 + 3],
        ]);
        dp4a_max_abs_err = dp4a_max_abs_err.max((got - gemv_oracle[r]).abs());
    }
    if dp4a_max_abs_err > 1e-4 {
        return Err(format!(
            "GPU DP4A PTX GEMV max_abs_err {dp4a_max_abs_err} exceeded 1e-4"
        ));
    }

    let dp4a_iters = 200usize;
    let t_dp4a = Instant::now();
    for _ in 0..dp4a_iters {
        cortex
            .launch_kernel_with_args(&gemv_spec, &gemv_args)
            .map_err(|e| e.to_string())?;
    }
    cortex
        .download_device_buffer(buf_y, 0, &mut y_bytes[..4])
        .map_err(|e| e.to_string())?;
    let dp4a_total_s = t_dp4a.elapsed().as_secs_f64().max(1e-9);
    let dp4a_mean_us = (dp4a_total_s * 1.0e6) / (dp4a_iters as f64);
    let dp4a_gops = (ops_per_gemv * (dp4a_iters as f64)) / dp4a_total_s / 1.0e9;

    cortex.free_device_buffer(buf_w).map_err(|e| e.to_string())?;
    cortex.free_device_buffer(buf_s).map_err(|e| e.to_string())?;
    cortex.free_device_buffer(buf_x).map_err(|e| e.to_string())?;
    cortex.free_device_buffer(buf_y).map_err(|e| e.to_string())?;

    // 4b-2. v3.7 40x256 Residency Bitmap GPU PTX fast-path gate (`daehan_check_residency_bitmap_fastpath_u32`):
    // exercises the GPU-side PTX kernel directly on live CUDA/Sim cortex (all-resident -> true,
    // 1-cold-miss -> false, matching `HotExpertResidencyBitmap::all_routed_experts_resident`).
    {
        const FASTPATH_M: usize = 4;
        const FASTPATH_K: usize = 8;
        const FASTPATH_LAYER: usize = 7;
        let mut bm = HotExpertResidencyBitmap::new();
        let mut router_raw = vec![0u8; FASTPATH_M * ROUTER_TOPK_RECORD_BYTES];
        let mut sample_ids = [0u32; FASTPATH_K];
        for m in 0..FASTPATH_M {
            for k in 0..FASTPATH_K {
                let eid = ((m * 17 + k * 29) % 256) as u32;
                if m == 0 {
                    sample_ids[k] = eid;
                }
                let off = m * ROUTER_TOPK_RECORD_BYTES + k * 4;
                router_raw[off..off + 4].copy_from_slice(&eid.to_le_bytes());
                let _ = bm.update_residency_bitmap_bit(FASTPATH_LAYER, eid, true);
            }
        }
        let b_router = cortex
            .alloc_device_buffer(router_raw.len())
            .map_err(|e| e.to_string())?;
        let b_bitmap = cortex
            .alloc_device_buffer(RESIDENCY_BITMAP_BYTES)
            .map_err(|e| {
                let _ = cortex.free_device_buffer(b_router);
                e.to_string()
            })?;
        let b_flag = cortex
            .alloc_device_buffer(ALL_GPU_FASTPATH_FLAG_BYTES)
            .map_err(|e| {
                let _ = cortex.free_device_buffer(b_bitmap);
                let _ = cortex.free_device_buffer(b_router);
                e.to_string()
            })?;
        let fastpath_res: Result<(), String> = (|| {
            cortex
                .upload_device_buffer(b_router, 0, &router_raw)
                .map_err(|e| e.to_string())?;
            cortex
                .upload_device_buffer(b_bitmap, 0, &bm.to_le_bytes())
                .map_err(|e| e.to_string())?;
            let fp_spec = KernelLaunchSpec::single_layer_1d(
                BUILTIN_CHECK_RESIDENCY_BITMAP_FASTPATH_U32_MODULE_ID,
                1,
                32,
                FASTPATH_LAYER,
            );
            let fp_args = [
                KernelArg::DeviceBuffer {
                    buffer_id: b_router,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: b_bitmap,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: b_flag,
                    byte_offset: 0,
                },
                KernelArg::U32(FASTPATH_LAYER as u32),
                KernelArg::U32(FASTPATH_M as u32),
                KernelArg::U32(FASTPATH_K as u32),
                KernelArg::U32(bm.num_layers() as u32),
                KernelArg::U32(bm.max_experts_per_layer() as u32),
                KernelArg::U32(bm.words_per_layer() as u32),
            ];
            cortex
                .launch_kernel_with_args(&fp_spec, &fp_args)
                .map_err(|e| e.to_string())?;
            let mut flag_raw = [0u8; ALL_GPU_FASTPATH_FLAG_BYTES];
            cortex
                .download_device_buffer(b_flag, 0, &mut flag_raw)
                .map_err(|e| e.to_string())?;
            let flag_all = AllGpuFastPathFlag::from_le_bytes(flag_raw);
            if !flag_all.is_all_gpu() || !bm.all_routed_experts_resident(FASTPATH_LAYER, &sample_ids)
            {
                return Err(format!(
                    "residency bitmap fast-path PTX expected all_resident=1, got {:?}",
                    flag_all
                ));
            }
            let _ = bm.update_residency_bitmap_bit(FASTPATH_LAYER, sample_ids[0], false);
            cortex
                .upload_device_buffer(b_bitmap, 0, &bm.to_le_bytes())
                .map_err(|e| e.to_string())?;
            cortex
                .launch_kernel_with_args(&fp_spec, &fp_args)
                .map_err(|e| e.to_string())?;
            cortex
                .download_device_buffer(b_flag, 0, &mut flag_raw)
                .map_err(|e| e.to_string())?;
            let flag_miss = AllGpuFastPathFlag::from_le_bytes(flag_raw);
            if flag_miss.is_all_gpu() || bm.all_routed_experts_resident(FASTPATH_LAYER, &sample_ids)
            {
                return Err(format!(
                    "residency bitmap fast-path PTX expected all_resident=0 after clear, got {:?}",
                    flag_miss
                ));
            }
            Ok(())
        })();
        let r_f = cortex.free_device_buffer(b_flag).map_err(|e| e.to_string());
        let r_b = cortex
            .free_device_buffer(b_bitmap)
            .map_err(|e| e.to_string());
        let r_r = cortex
            .free_device_buffer(b_router)
            .map_err(|e| e.to_string());
        fastpath_res?;
        r_f?;
        r_b?;
        r_r?;
    }

    // 4c. Phase 2-A: Dynamic PARTLABEL/sysfs discovery + adaptive lookahead + 2 MiB coalescing + io_uring probe
    validate_raw_hippocampus_device_path(Path::new(DEFAULT_RAW_HIPPOCAMPUS_PARTLABEL))?;
    if validate_raw_hippocampus_device_path(Path::new("/home/btrfs_zstd_regular.slab")).is_ok() {
        return Err("regular-file Btrfs fallback path was not rejected".into());
    }

    let dev_info = discover_hippocampus_device(None, DEFAULT_HIPPOCAMPUS_PARTLABEL_NAME)?;
    let partlabel_present = Path::new(DEFAULT_RAW_HIPPOCAMPUS_PARTLABEL).exists();

    // Verify 2 MiB RAM write-coalescing staging ring + Daily TBW cap (0 disk writes!)
    let mut staging_ring =
        CoalescingWriteStagingRing::new().map_err(|e| format!("staging ring error: {e:?}"))?;
    let _ = staging_ring
        .stage_persisted_micro_expert(39, 40, 7, &[0x5Cu8; 256])
        .map_err(|e| format!("stage micro-expert error: {e:?}"))?;
    let mut tbw_guard = DailyTbwBudgetGuard::default();
    let flush_ok_act = EndocrineControlAction {
        k_active: 8,
        b_ssd: 2,
        tau_ret: 0.35,
        sleep_flush_ok: 1,
    };
    let mut ram_sink_bytes = 0usize;
    let coalesced_bytes = staging_ring
        .flush_extent_if_authorized(&flush_ok_act, &mut tbw_guard, |ext| {
            ram_sink_bytes = ext.len();
            Ok(())
        })
        .map_err(|e| format!("ram flush error: {e:?}"))?;
    if coalesced_bytes != COALESCE_EXTENT_BYTES || ram_sink_bytes != COALESCE_EXTENT_BYTES {
        return Err("2 MiB write-coalescing extent size mismatch".into());
    }

    // Batched kernel io_uring read probe into 2 MiB-aligned MADV_HUGEPAGE AlignedArena
    let tmp_dir = std::env::current_dir()
        .map_err(|e| e.to_string())?
        .join(".tmp");
    fs::create_dir_all(&tmp_dir).map_err(|e| e.to_string())?;
    let probe_path = tmp_dir.join(format!("self_verify_uring_probe_{}.bin", std::process::id()));
    let _probe_cleanup = ScopedProbeFile(probe_path.clone());
    let mut probe_payload = vec![0u8; 256 * 1024];
    for (idx, b) in probe_payload.iter_mut().enumerate() {
        *b = ((idx * 17 + 13) & 0xFF) as u8;
    }
    fs::write(&probe_path, &probe_payload).map_err(|e| e.to_string())?;

    let mut uring_arena =
        AlignedArena::new_hugepage_aligned(COALESCE_EXTENT_BYTES).map_err(|e| e.to_string())?;
    let mut uring_reader =
        DirectArenaReader::open_read_only(&probe_path, 8, false, 4096).map_err(|e| e.to_string())?;
    let batch_reqs = [
        DirectReadReq {
            file_offset: 0,
            arena_offset: 0,
            byte_len: 128 * 1024,
        },
        DirectReadReq {
            file_offset: 128 * 1024,
            arena_offset: 128 * 1024,
            byte_len: 128 * 1024,
        },
    ];
    let uring_telem = uring_reader
        .read_batch_into_arena(&batch_reqs, &mut uring_arena)
        .map_err(|e| e.to_string())?;
    if &uring_arena.as_slice()[..256 * 1024] != probe_payload.as_slice() {
        return Err("io_uring batched arena read payload verification failed".into());
    }
    drop(uring_reader);

    // Strictly read-only O_DIRECT 2 MiB probe on raw partition (cold APST wake vs 8x steady-state warm)
    let mut raw_odirect_status = "device_absent";
    let mut raw_odirect_cold_wake_ms = -1.0f64;
    let mut raw_odirect_2mib_ms = -1.0f64;
    if dev_info.device_exists {
        match DirectArenaReader::open_read_only(
            &dev_info.canonical_dev_path,
            8,
            true,
            dev_info.logical_block_bytes,
        ) {
            Ok(mut raw_reader) => {
                let cold_req = [DirectReadReq {
                    file_offset: 0,
                    arena_offset: 0,
                    byte_len: COALESCE_EXTENT_BYTES,
                }];
                match raw_reader.read_batch_into_arena(&cold_req, &mut uring_arena) {
                    Ok(cold_rep) => {
                        raw_odirect_cold_wake_ms = cold_rep.elapsed_ms;
                        let mut warm_sum_ms = 0.0f64;
                        let mut warm_ok = true;
                        for step in 1..=8u64 {
                            let warm_req = [DirectReadReq {
                                file_offset: step * (COALESCE_EXTENT_BYTES as u64),
                                arena_offset: 0,
                                byte_len: COALESCE_EXTENT_BYTES,
                            }];
                            match raw_reader.read_batch_into_arena(&warm_req, &mut uring_arena) {
                                Ok(rep) => warm_sum_ms += rep.elapsed_ms,
                                Err(_) => {
                                    warm_ok = false;
                                    break;
                                }
                            }
                        }
                        if warm_ok {
                            raw_odirect_status = "pass_readonly_odirect_2mib";
                            raw_odirect_2mib_ms = warm_sum_ms / 8.0;
                        } else {
                            raw_odirect_status = "read_failed";
                        }
                    }
                    Err(_) => {
                        raw_odirect_status = "read_failed";
                    }
                }
                drop(raw_reader);
            }
            Err(DirectIoError::OpenFailed { errno: 13, .. }) => {
                raw_odirect_status = "eacces_needs_udev_0660";
            }
            Err(_) => {
                raw_odirect_status = "open_unavailable";
            }
        }
    }

    let adapt_lookahead = AdaptiveLookaheadPolicy::new(
        if raw_odirect_2mib_ms > 0.0 {
            raw_odirect_2mib_ms
        } else {
            0.7654
        },
        (dp4a_mean_us / 1000.0).max(0.256),
        2,
    );
    let adaptive_lead = adapt_lookahead.lead_distance();

    // 4d. Opt-in raw io_uring O_DIRECT | O_DSYNC 4 MiB (0..4 MiB) round-trip & zero-restore proof
    let mut rt_status = "skipped_readonly_default";
    let mut rt_written_bytes: usize = 0;
    let mut rt_write_2mib_ms = -1.0f64;
    let mut rt_staging_flush_2mib_ms = -1.0f64;
    let mut rt_batched_4mib_readback_ms = -1.0f64;
    let mut rt_dhslab02_crc_ok = false;
    let mut rt_vq165_gemv_ok = false;
    let mut rt_staged_moe40_crc_ok = false;
    let mut rt_zero_restored_ok = false;

    if verify_raw_roundtrip {
        if !partlabel_present {
            return Err(format!(
                "--verify-raw-roundtrip refused: '{}' symlink is absent (fallback raw device write forbidden)",
                DEFAULT_RAW_HIPPOCAMPUS_PARTLABEL
            ));
        }
        if dev_info.requested_path != Path::new(DEFAULT_RAW_HIPPOCAMPUS_PARTLABEL) {
            return Err(format!(
                "--verify-raw-roundtrip refused: requested_path '{}' != '{}'",
                dev_info.requested_path.display(),
                DEFAULT_RAW_HIPPOCAMPUS_PARTLABEL
            ));
        }
        if !dev_info.device_exists {
            return Err(format!(
                "--verify-raw-roundtrip requires existing raw block device '{}'",
                dev_info.canonical_dev_path.display()
            ));
        }
        if dev_info.read_only_flag {
            return Err(format!(
                "--verify-raw-roundtrip refused: '{}' is read-only",
                dev_info.canonical_dev_path.display()
            ));
        }
        if dev_info.capacity_bytes().unwrap_or(0) < (2 * COALESCE_EXTENT_BYTES) as u64 {
            return Err(format!(
                "--verify-raw-roundtrip refused: '{}' capacity < 4 MiB",
                dev_info.canonical_dev_path.display()
            ));
        }

        let full_4m_reqs = [
            DirectReadReq {
                file_offset: 0,
                arena_offset: 0,
                byte_len: COALESCE_EXTENT_BYTES,
            },
            DirectReadReq {
                file_offset: COALESCE_EXTENT_BYTES as u64,
                arena_offset: COALESCE_EXTENT_BYTES,
                byte_len: COALESCE_EXTENT_BYTES,
            },
        ];

        // Step 1: Strict Pre-Write Blank Guard (100% of bytes in 0..4 MiB MUST equal 0x00 so
        // `--verify-raw-roundtrip` can NEVER overwrite or zero-wipe a populated `DHSLAB02` partition).
        let mut guard_arena = AlignedArena::new_hugepage_aligned(2 * COALESCE_EXTENT_BYTES)
            .map_err(|e| format!("raw roundtrip guard arena alloc failed: {e}"))?;
        guard_arena.as_mut_slice().fill(0xFF);
        let mut guard_reader = DirectArenaReader::open_read_only(
            &dev_info.canonical_dev_path,
            8,
            true,
            dev_info.logical_block_bytes,
        )
        .map_err(|e| format!("raw roundtrip pre-write O_DIRECT open failed: {e}"))?;
        guard_reader
            .read_batch_into_arena(&full_4m_reqs, &mut guard_arena)
            .map_err(|e| format!("raw roundtrip pre-write 4 MiB O_DIRECT read failed: {e}"))?;
        drop(guard_reader);

        let guard_slice = guard_arena.as_slice();
        if guard_slice.iter().any(|&b| b != 0) {
            return Err(format!(
                "raw roundtrip blank-guard ABORTED (0 bytes written): '{}' offset 0..4 MiB contains non-zero bytes ({:02x?}); refusing to overwrite populated partition",
                dev_info.canonical_dev_path.display(),
                &guard_slice[..8]
            ));
        }
        drop(guard_arena);

        // Steps 2-3 protected by panic-safe RAII `RawExtentZeroRestoreGuard` + explicit Step 4 verification!
        let mut zero_guard = RawExtentZeroRestoreGuard::new(&dev_info.canonical_dev_path);
        let roundtrip_res: Result<(), String> = (|| {
            // Phase A: Canonical 4 MiB single-layer DHSLAB02 SuperSlab (header + Layer 0)
            let rt_slab = serialize_single_layer_dhslab02(&single_ce, 16, 256, 0.97)
                .map_err(|e| format!("serialize_single_layer_dhslab02 failed: {e}"))?;
            if rt_slab.len() != 2 * COALESCE_EXTENT_BYTES {
                return Err(format!(
                    "expected 4 MiB single-layer DHSLAB02 SuperSlab, got {} B",
                    rt_slab.len()
                ));
            }
            let expected_slab_crc = crc32c(rt_slab.as_slice());

            let mut writer = DirectArenaWriter::open_existing(
                &dev_info.canonical_dev_path,
                8,
                true,
                true,
                COALESCE_EXTENT_BYTES,
            )
            .map_err(|e| format!("DirectArenaWriter open_existing failed: {e}"))?;
            if !writer.o_direct_active() || !writer.dsync_active() {
                return Err("DirectArenaWriter failed to activate O_DIRECT + O_DSYNC".into());
            }

            zero_guard.arm();
            let w0 = writer
                .write_batch_from_arena(
                    &[DirectWriteReq {
                        file_offset: 0,
                        arena_offset: 0,
                        byte_len: COALESCE_EXTENT_BYTES,
                    }],
                    &rt_slab,
                )
                .map_err(|e| format!("raw O_DIRECT Extent 0 write failed: {e}"))?;
            rt_written_bytes += w0.total_bytes_written;
            rt_write_2mib_ms = w0.elapsed_ms;

            let w1 = writer
                .write_batch_from_arena(
                    &[DirectWriteReq {
                        file_offset: COALESCE_EXTENT_BYTES as u64,
                        arena_offset: COALESCE_EXTENT_BYTES,
                        byte_len: COALESCE_EXTENT_BYTES,
                    }],
                    &rt_slab,
                )
                .map_err(|e| format!("raw O_DIRECT Extent 1 write failed: {e}"))?;
            rt_written_bytes += w1.total_bytes_written;
            drop(writer);

            // Fresh 2-SQE batched 4 MiB O_DIRECT readback -> CRC32C -> LoadedSuperSlabGeneration -> VQ165 GEMV
            let mut readback_4m = AlignedArena::new_hugepage_aligned(2 * COALESCE_EXTENT_BYTES)
                .map_err(|e| format!("readback 4 MiB arena alloc failed: {e}"))?;
            let mut rb_reader = DirectArenaReader::open_read_only(
                &dev_info.canonical_dev_path,
                8,
                true,
                dev_info.logical_block_bytes,
            )
            .map_err(|e| format!("readback O_DIRECT reader open failed: {e}"))?;
            let rb_telem = rb_reader
                .read_batch_into_arena(&full_4m_reqs, &mut readback_4m)
                .map_err(|e| format!("readback 4 MiB 2-SQE O_DIRECT read failed: {e}"))?;
            rt_batched_4mib_readback_ms = rb_telem.elapsed_ms;
            drop(rb_reader);

            let actual_slab_crc = crc32c(readback_4m.as_slice());
            if actual_slab_crc != expected_slab_crc || readback_4m.as_slice() != rt_slab.as_slice()
            {
                return Err(format!(
                    "DHSLAB02 4 MiB O_DIRECT readback CRC32C mismatch (expected=0x{expected_slab_crc:08x}, got=0x{actual_slab_crc:08x})"
                ));
            }
            rt_dhslab02_crc_ok = true;

            let rb_gen = LoadedSuperSlabGeneration::from_aligned_arena(readback_4m)
                .map_err(|e| format!("LoadedSuperSlabGeneration from O_DIRECT readback failed: {e}"))?;
            let (_, rb_vq_matrix) = rb_gen
                .layer_expert_slice(0, 0)
                .ok_or("missing cold expert 0 in O_DIRECT readback DHSLAB02")?;
            let mut rb_out = vec![0.0f32; ROWS];
            let _ = disp.gemv_checked(
                rb_vq_matrix,
                &codebook_64,
                &row_scales,
                act_scale,
                &acts_i8,
                ROWS,
                COLS,
                &mut rb_out,
                None,
            );
            let mut rb_max_err = 0.0f32;
            for r in 0..ROWS {
                rb_max_err = rb_max_err.max((rb_out[r] - out_scalar[r]).abs());
            }
            if rb_max_err > 1e-5 {
                return Err(format!(
                    "O_DIRECT readback VQ165 GEMV max_abs_err {rb_max_err} > 1e-5"
                ));
            }
            rt_vq165_gemv_ok = true;

            // Phase B: CoalescingWriteStagingRing Post-Attn(40) MoE(40) micro-expert -> Extent 1 (2 MiB)
            let expected_micro_payload = [0xA5u8; 512];
            let mut rt_staging = CoalescingWriteStagingRing::new()
                .map_err(|e| format!("raw roundtrip staging ring init failed: {e:?}"))?;
            let staged_len = rt_staging
                .stage_persisted_micro_expert(39, 40, 7, &expected_micro_payload)
                .map_err(|e| format!("stage Post-Attn(40) micro-expert failed: {e:?}"))?;
            let mut rt_tbw = DailyTbwBudgetGuard::default();
            let flush_telem = rt_staging
                .flush_extent_to_raw_hippocampus(
                    &dev_info.canonical_dev_path,
                    COALESCE_EXTENT_BYTES as u64,
                    &flush_ok_act,
                    &mut rt_tbw,
                )
                .map_err(|e| format!("flush_extent_to_raw_hippocampus failed: {e:?}"))?;
            rt_written_bytes += flush_telem.total_bytes_written;
            rt_staging_flush_2mib_ms = flush_telem.elapsed_ms;

            // Fresh O_DIRECT readback of Extent 1 (2..4 MiB) + decode_and_verify_staged_record
            let mut ext1_arena = AlignedArena::new_hugepage_aligned(COALESCE_EXTENT_BYTES)
                .map_err(|e| format!("ext1 readback arena alloc failed: {e}"))?;
            let mut ext1_reader = DirectArenaReader::open_read_only(
                &dev_info.canonical_dev_path,
                8,
                true,
                dev_info.logical_block_bytes,
            )
            .map_err(|e| format!("ext1 O_DIRECT reader open failed: {e}"))?;
            ext1_reader
                .read_batch_into_arena(
                    &[DirectReadReq {
                        file_offset: COALESCE_EXTENT_BYTES as u64,
                        arena_offset: 0,
                        byte_len: COALESCE_EXTENT_BYTES,
                    }],
                    &mut ext1_arena,
                )
                .map_err(|e| format!("ext1 2 MiB O_DIRECT readback failed: {e}"))?;
            drop(ext1_reader);

            let (dec_layer, dec_expert, dec_payload) =
                decode_and_verify_staged_record(ext1_arena.as_slice(), 0)
                    .map_err(|e| format!("decode_and_verify_staged_record failed: {e}"))?;
            if dec_layer != 39
                || dec_expert != 7
                || dec_payload != expected_micro_payload.as_slice()
                || ext1_arena.as_slice()[staged_len..].iter().any(|&b| b != 0)
            {
                return Err(format!(
                    "staged MoE(40) readback mismatch (layer={dec_layer}, expert={dec_expert}, len={})",
                    dec_payload.len()
                ));
            }
            rt_staged_moe40_crc_ok = true;
            Ok(())
        })();

        // Step 4: Guaranteed Zero-Extent Restore (0..4 MiB) & O_DIRECT All-Zero Readback Proof.
        // `zero_guard` is disarmed ONLY after the `0xFF`-poisoned O_DIRECT readback confirms 100% zeros.
        let restore_res: Result<(), String> = if zero_guard.armed {
            (|| {
                let zero_4m = AlignedArena::new_hugepage_aligned(2 * COALESCE_EXTENT_BYTES)
                    .map_err(|e| format!("zero restore arena alloc failed: {e}"))?;
                let mut z_writer = DirectArenaWriter::open_existing(
                    &dev_info.canonical_dev_path,
                    8,
                    true,
                    true,
                    COALESCE_EXTENT_BYTES,
                )
                .map_err(|e| format!("zero restore DirectArenaWriter open failed: {e}"))?;
                if !z_writer.o_direct_active() || !z_writer.dsync_active() {
                    return Err("zero-restore writer missing O_DIRECT or O_DSYNC".into());
                }
                let z_reqs = [
                    DirectWriteReq {
                        file_offset: 0,
                        arena_offset: 0,
                        byte_len: COALESCE_EXTENT_BYTES,
                    },
                    DirectWriteReq {
                        file_offset: COALESCE_EXTENT_BYTES as u64,
                        arena_offset: COALESCE_EXTENT_BYTES,
                        byte_len: COALESCE_EXTENT_BYTES,
                    },
                ];
                let z_telem = z_writer
                    .write_batch_from_arena(&z_reqs, &zero_4m)
                    .map_err(|e| format!("zero restore 4 MiB O_DIRECT write failed: {e}"))?;
                rt_written_bytes += z_telem.total_bytes_written;
                drop(z_writer);

                let mut verify_zero = AlignedArena::new_hugepage_aligned(2 * COALESCE_EXTENT_BYTES)
                    .map_err(|e| format!("zero verify arena alloc failed: {e}"))?;
                verify_zero.as_mut_slice().fill(0xFF);
                let mut z_reader = DirectArenaReader::open_read_only(
                    &dev_info.canonical_dev_path,
                    8,
                    true,
                    dev_info.logical_block_bytes,
                )
                .map_err(|e| format!("zero verify DirectArenaReader open failed: {e}"))?;
                z_reader
                    .read_batch_into_arena(&full_4m_reqs, &mut verify_zero)
                    .map_err(|e| format!("zero verify 4 MiB O_DIRECT readback failed: {e}"))?;
                drop(z_reader);

                if verify_zero.as_slice().iter().any(|&b| b != 0) {
                    return Err(
                        "zero-restore O_DIRECT readback found non-zero byte in 0..4 MiB".into(),
                    );
                }
                rt_zero_restored_ok = true;
                zero_guard.disarm();
                Ok(())
            })()
        } else {
            Ok(())
        };

        if let Err(rt_err) = roundtrip_res {
            if let Err(z_err) = restore_res {
                return Err(format!("{rt_err}; ALSO zero-restore failed: {z_err}"));
            }
            return Err(rt_err);
        }
        restore_res?;
        rt_status = "pass_odirect_roundtrip_and_zero_restored";
    }

    let (init_pstate, init_watts, init_gen, init_width) = telem_init
        .map(|t| (t.pstate as i32, t.power_watts, t.curr_pcie_gen, t.curr_pcie_width))
        .unwrap_or((-1, 0.0, 0, 0));
    let (act_pstate, act_watts, act_gen, act_width, max_gen, max_width) = telem_active
        .map(|t| {
            (
                t.pstate as i32,
                t.power_watts,
                t.curr_pcie_gen,
                t.curr_pcie_width,
                t.max_pcie_gen,
                t.max_pcie_width,
            )
        })
        .unwrap_or((-1, 0.0, wake_rep.active_pcie_gen, wake_rep.active_pcie_width, 4, 16));

    let dp4a_bytes_moved = (ROWS as u64)
        .saturating_mul(COLS as u64)
        .saturating_add(COLS as u64)
        .saturating_add((ROWS as u64) * 4);
    let dp4a_flops = (ROWS as u64).saturating_mul(COLS as u64).saturating_mul(2);
    let dp4a_sol = compute_sol_pct(
        dp4a_bytes_moved,
        dp4a_flops,
        (dp4a_mean_us / 1.0e6).max(1.0e-9),
        gpu_caps.estimated_vram_bw_gbs.max(1.0) as f64,
        20.0,
    );
    let kv_d256_f32_bytes = f32_kv_token_bytes(2, 256);
    let kv_d256_rht_bytes = planar_rht_kv_token_bytes(2, 256);
    let kv_d256_savings_pct = kv_mode_byte_savings_fraction(KvQuantMode::RhtInt8, 256) * 100.0;
    let active_kv_savings_pct = kv_mode_byte_savings_fraction(kv_quant_mode, 256) * 100.0;
    println!(
        "  v3.8 Provenance      : lineage={}, author={}, watermarks={}, contract_sha256={}",
        DAEHAN_LINEAGE_ID,
        DAEHAN_ORIGIN_AUTHOR,
        DAEHAN_FORMAT_WATERMARKS.len(),
        provenance_hex,
    );
    println!(
        "  v3.5 PTX 0-Spill Gate: kernels_audited={}, max_local_bytes={}, max_regs={}/{}, kv_quant={}, d256_savings={:.2}% ({}B vs {}B), queue_timeout={}s",
        ptx_audited_count,
        ptx_max_local_bytes,
        ptx_max_regs,
        MAX_HOT_PTX_KERNEL_REGS,
        kv_quant_mode.as_str(),
        active_kv_savings_pct,
        kv_d256_rht_bytes,
        kv_d256_f32_bytes,
        queue_timeout_secs,
    );
    println!(
        "  v3.5 SOL% Roofline   : bw_sol_pct={:.2}%, compute_sol_pct={:.2}%, effective_sol_pct={:.2}%",
        dp4a_sol.bw_sol_pct,
        dp4a_sol.compute_sol_pct,
        dp4a_sol.effective_sol_pct,
    );

    let json_report = format!(
        "{{\n  \
           \"provenance\": {{\n    \
             \"origin_author\": \"{}\",\n    \
             \"lineage_id\": \"{}\",\n    \
             \"format_watermark_count\": {},\n    \
             \"contract_fingerprint_sha256\": \"{}\",\n    \
             \"verified\": true\n  \
           }},\n  \
           \"hot_cortex\": {{\n    \
             \"backend\": \"{}\",\n    \
             \"device_name\": \"{}\",\n    \
             \"sm_arch\": {},\n    \
             \"sm_count\": {},\n    \
             \"total_vram_bytes\": {},\n    \
             \"free_vram_bytes\": {},\n    \
             \"estimated_vram_bw_gbs\": {:.2},\n    \
             \"async_engine_count\": {},\n    \
             \"dynamic_resident_vram_budget_bytes\": {},\n    \
             \"init_pstate\": {},\n    \
             \"init_power_watts\": {:.2},\n    \
             \"init_pcie_gen\": {},\n    \
             \"init_pcie_width\": {},\n    \
             \"active_pstate\": {},\n    \
             \"active_power_watts\": {:.2},\n    \
             \"active_pcie_gen\": {},\n    \
             \"active_pcie_width\": {},\n    \
             \"max_pcie_gen\": {},\n    \
             \"max_pcie_width\": {},\n    \
             \"p0_ptx_kick_fired\": {},\n    \
             \"p0_wake_kick_ms\": {:.4},\n    \
             \"async_40x8kb_tokens\": {},\n    \
             \"async_40x8kb_mean_ms\": {:.4},\n    \
             \"async_40x8kb_p50_ms\": {:.4},\n    \
             \"async_40x8kb_p95_ms\": {:.4},\n    \
             \"async_40x8kb_p99_ms\": {:.4},\n    \
             \"budget_le_0_50_ms_pass\": true,\n    \
             \"dynamic_24x10kb_manifest_pass\": true,\n    \
             \"dp4a_gemv_shape\": [{}, {}],\n    \
             \"dp4a_gemv_max_f32_abs_err\": {:.8},\n    \
             \"dp4a_gemv_mean_us\": {:.3},\n    \
             \"dp4a_gemv_gops\": {:.2}\n  \
           }},\n  \
           \"v35_gates\": {{\n    \
             \"ptx_kernels_audited\": {},\n    \
             \"ptx_max_local_size_bytes\": {},\n    \
             \"ptx_max_num_regs\": {},\n    \
             \"ptx_zero_spill_pass\": true,\n    \
             \"kv_quant_mode\": \"{}\",\n    \
             \"queue_timeout_secs\": {},\n    \
             \"kv_d256_f32_bytes_per_tok\": {},\n    \
             \"kv_d256_rht_int8_bytes_per_tok\": {},\n    \
             \"kv_d256_rht_int8_savings_pct\": {:.2},\n    \
             \"bw_sol_pct\": {:.2},\n    \
             \"compute_sol_pct\": {:.2},\n    \
             \"effective_sol_pct\": {:.2}\n  \
           }},\n  \
           \"cold_cortex_vq165\": {{\n    \
             \"avx512_vbmi_vnni_supported\": {},\n    \
             \"active_backend\": \"{}\",\n    \
             \"full_brain_step_backend\": \"{}\",\n    \
             \"matrix_shape\": [{}, {}],\n    \
             \"max_i32_diff_vs_scalar\": {},\n    \
             \"max_i32_diff_avx2_vs_scalar\": {},\n    \
             \"max_f32_abs_err_vs_scalar\": {:.8},\n    \
             \"rust_1core_gops\": {:.2},\n    \
             \"rust_{}core_l3_expert_gops\": {:.2},\n    \
             \"rust_{}core_l2_roofline_gops\": {:.2}\n  \
           }},\n  \
           \"dhslab02_hugepage\": {{\n    \
             \"slab_bytes\": {},\n    \
             \"aligned_2mib\": {},\n    \
             \"madv_hugepage_advised\": {},\n    \
             \"vma_epoch1_anon_huge_kb\": {},\n    \
             \"vma_epoch2_hotswap_anon_huge_kb\": {},\n    \
             \"reclaim_probe_before_kb\": {},\n    \
             \"reclaim_probe_after_dontneed_kb\": {},\n    \
             \"process_anon_huge_kb\": {},\n    \
             \"active_epoch\": {}\n  \
           }},\n  \
           \"raw_hippocampus_readonly\": {{\n    \
             \"partlabel_symlink_present\": {},\n    \
             \"canonical_device\": \"{}\",\n    \
             \"kernel_block_name\": \"{}\",\n    \
             \"logical_block_bytes\": {},\n    \
             \"physical_block_bytes\": {},\n    \
             \"queue_nr_requests\": {},\n    \
             \"start_sector_512b\": {},\n    \
             \"start_2mib_aligned\": {},\n    \
             \"capacity_gib\": {:.2},\n    \
             \"adaptive_lookahead_lead_layers\": {},\n    \
             \"io_uring_backend\": \"{}\",\n    \
             \"io_uring_256kb_batch_ms\": {:.4},\n    \
             \"raw_odirect_status\": \"{}\",\n    \
             \"raw_odirect_cold_wake_ms\": {:.4},\n    \
             \"raw_odirect_2mib_ms\": {:.4},\n    \
             \"coalesced_staging_extent_bytes\": {},\n    \
             \"raw_bytes_written\": {},\n    \
             \"destructive_io_gated_needs_user\": {}\n  \
           }},\n  \
           \"raw_roundtrip\": {{\n    \
             \"enabled\": {},\n    \
             \"status\": \"{}\",\n    \
             \"write_2mib_ms\": {:.4},\n    \
             \"staging_flush_2mib_ms\": {:.4},\n    \
             \"batched_4mib_readback_ms\": {:.4},\n    \
             \"dhslab02_crc32c_verified\": {},\n    \
             \"vq165_gemv_verified\": {},\n    \
             \"staged_moe40_crc32c_verified\": {},\n    \
             \"zero_restored_verified\": {}\n  \
           }}\n\
         }}",
        DAEHAN_ORIGIN_AUTHOR,
        DAEHAN_LINEAGE_ID,
        DAEHAN_FORMAT_WATERMARKS.len(),
        provenance_hex,
        backend_name(cortex_kind),
        gpu_caps.device_name,
        gpu_caps.sm_arch(),
        gpu_caps.sm_count,
        gpu_caps.total_vram_bytes,
        gpu_caps.free_vram_bytes,
        gpu_caps.estimated_vram_bw_gbs,
        gpu_caps.async_engine_count,
        dynamic_vram_budget,
        init_pstate,
        init_watts,
        init_gen,
        init_width,
        act_pstate,
        act_watts,
        act_gen,
        act_width,
        max_gen,
        max_width,
        wake_rep.p0_ptx_kick_fired,
        wake_rep.wake_elapsed_ms,
        dma_tokens,
        dma_mean_ms,
        dma_p50_ms,
        dma_p95_ms,
        dma_p99_ms,
        ROWS,
        COLS,
        dp4a_max_abs_err,
        dp4a_mean_us,
        dp4a_gops,
        ptx_audited_count,
        ptx_max_local_bytes,
        ptx_max_regs,
        kv_quant_mode.as_str(),
        queue_timeout_secs,
        kv_d256_f32_bytes,
        kv_d256_rht_bytes,
        kv_d256_savings_pct,
        dp4a_sol.bw_sol_pct,
        dp4a_sol.compute_sol_pct,
        dp4a_sol.effective_sol_pct,
        avx512_supported,
        simd_name(active_simd),
        simd_name(full_step.cold_backend),
        ROWS,
        COLS,
        max_i32_diff_best,
        max_i32_diff_avx2,
        max_f32_abs_err,
        vq_1t_gops,
        worker_threads,
        vq_mt_gops,
        worker_threads,
        vq_l2_roofline_gops,
        slab_len_bytes,
        slab_aligned_2m,
        slab_advised,
        vma_ep1_kb.map_or(-1i64, |v| v as i64),
        vma_ep2_kb.map_or(-1i64, |v| v as i64),
        reclaim_before_kb.map_or(-1i64, |v| v as i64),
        reclaim_after_kb.map_or(-1i64, |v| v as i64),
        proc_anon_huge_kb.map_or(-1i64, |v| v as i64),
        new_epoch,
        partlabel_present,
        dev_info.canonical_dev_path.to_string_lossy().replace('\\', "/"),
        dev_info.kernel_block_name,
        dev_info.logical_block_bytes,
        dev_info.physical_block_bytes,
        dev_info.nr_requests,
        dev_info.start_sector_512b.map_or(-1i64, |v| v as i64),
        dev_info.aligned_2mib.unwrap_or(false),
        dev_info.capacity_gib(),
        adaptive_lead,
        direct_io_name(uring_telem.backend),
        uring_telem.elapsed_ms,
        raw_odirect_status,
        raw_odirect_cold_wake_ms,
        raw_odirect_2mib_ms,
        coalesced_bytes,
        rt_written_bytes,
        !verify_raw_roundtrip,
        verify_raw_roundtrip,
        rt_status,
        rt_write_2mib_ms,
        rt_staging_flush_2mib_ms,
        rt_batched_4mib_readback_ms,
        rt_dhslab02_crc_ok,
        rt_vq165_gemv_ok,
        rt_staged_moe40_crc_ok,
        rt_zero_restored_ok,
    );

    if let Some(out_file) = json_out {
        if let Some(parent) = out_file.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        fs::write(&out_file, format!("{json_report}\n")).map_err(|e| e.to_string())?;
    }

    println!("{json_report}");
    Ok(())
}
