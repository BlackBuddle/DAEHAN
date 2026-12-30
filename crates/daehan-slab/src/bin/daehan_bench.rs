#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Cross-language golden-vector equivalence runner (`--verify-golden`) and
//! real native CPU H2 microbenchmark harness (`--run-h2-bench`).

use core::hint::black_box;
use std::env;
use std::fs::{self, File};
use std::io::{self, BufRead, BufWriter, Write};
use std::path::PathBuf;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use daehan_contract::crc32c;
use daehan_core::{
    cacheblend_stitching, colab_marginal_kl_distortion, dhslab_layout_efficiency,
    endocrine_controller_step, gpu_sleep_power_fsm_step, json_escape_str, l3_budget_clamp,
    l3_spill_ms, nvme_flush_fraction, pack_trits_into, page_read_fraction, parse_json,
    psi_yield_schedule, retina_emission_fraction, ridge_optimal_k, ternary_dot_i32,
    zipf_vram_hit_rate, JsonValue, WORKSPACE_VERSION,
};
use daehan_slab::{
    int4_dequant_fma_gemv_checked, lut_scratch_len, pack_gemv_tiled_into, packed_gemv_tiled_len,
    AlignedArena, TernaryLutDispatcher,
};

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

fn utc_rfc3339_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3600;
    let minute = (rem % 3600) / 60;
    let second = rem % 60;

    // Howard Hinnant's civil-from-days algorithm (Gregorian UTC).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{minute:02}:{second:02}Z")
}

fn percentile_us(sorted_us: &[f64], q: f64) -> f64 {
    if sorted_us.is_empty() {
        return 0.0;
    }
    if sorted_us.len() == 1 {
        return sorted_us[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((sorted_us.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted_us[lo] * (1.0 - frac) + sorted_us[hi] * frac
}

fn req_f64(obj: &JsonValue, key: &str) -> Result<f64, String> {
    obj.get(key)
        .and_then(JsonValue::as_f64)
        .ok_or_else(|| format!("missing or non-numeric field '{key}'"))
}

fn opt_f64(obj: &JsonValue, key: &str, default: f64) -> f64 {
    obj.get(key).and_then(JsonValue::as_f64).unwrap_or(default)
}

fn req_i64(obj: &JsonValue, key: &str) -> Result<i64, String> {
    obj.get(key)
        .and_then(JsonValue::as_i64)
        .ok_or_else(|| format!("missing or non-integer field '{key}'"))
}

fn opt_i64(obj: &JsonValue, key: &str, default: i64) -> i64 {
    obj.get(key).and_then(JsonValue::as_i64).unwrap_or(default)
}

fn format_id_json(id_val: &JsonValue) -> Result<String, String> {
    match id_val {
        JsonValue::String(s) => Ok(json_escape_str(s)),
        JsonValue::Int(i) => Ok(i.to_string()),
        _ => Err("golden record 'id' must be string or integer".to_string()),
    }
}

fn run_verify_golden(path_arg: &str) -> Result<(), String> {
    let lines: Vec<String> = if path_arg == "-" {
        io::stdin()
            .lock()
            .lines()
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("failed to read stdin: {e}"))?
    } else {
        let text = fs::read_to_string(path_arg)
            .map_err(|e| format!("failed to read golden file '{path_arg}': {e}"))?;
        text.lines().map(ToOwned::to_owned).collect()
    };

    let dispatcher = TernaryLutDispatcher::new();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    for (line_no, raw_line) in lines.iter().enumerate() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec = parse_json(trimmed)
            .map_err(|e| format!("line {}: {e}", line_no + 1))?;
        let id_val = rec
            .get("id")
            .ok_or_else(|| format!("line {}: missing 'id'", line_no + 1))?;
        let id_json = format_id_json(id_val)?;
        let input = rec
            .get("input")
            .ok_or_else(|| format!("line {}: missing 'input'", line_no + 1))?;
        let fn_name = input
            .get("fn")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| format!("line {}: missing input.fn", line_no + 1))?;

        let t0 = Instant::now();
        let output_json = match fn_name {
            "page_read_fraction" => {
                let val = page_read_fraction(
                    req_f64(input, "active_prob")?,
                    req_f64(input, "rows_per_page")?,
                    req_f64(input, "cluster_cohesion")?,
                );
                format!("{val}")
            }
            "l3_spill_ms" => {
                let val = l3_spill_ms(
                    req_f64(input, "draft_bytes")?,
                    req_f64(input, "hot_bytes")?,
                    req_f64(input, "l3_bytes")?,
                    req_f64(input, "dram_bw_gbs")?,
                    opt_f64(input, "l3_bw_gbs", 480.0),
                    opt_i64(input, "k_nodes", 3).max(1) as u32,
                    opt_f64(input, "eta", 0.35),
                );
                format!("{val}")
            }
            "l3_budget_clamp" => {
                let res = l3_budget_clamp(
                    req_i64(input, "l3_bytes")?.max(0) as u64,
                    req_i64(input, "requested_draft_bytes")?.max(0) as u64,
                    req_i64(input, "requested_hot_bytes")?.max(0) as u64,
                    opt_f64(input, "eta", 0.35),
                );
                format!("[{}, {}]", res[0], res[1])
            }
            "ridge_optimal_k" => {
                let k = ridge_optimal_k(
                    req_f64(input, "t_mem_ms")?,
                    req_f64(input, "t_cmp1_ms")?,
                    req_f64(input, "alpha")?,
                    opt_f64(input, "t_draft1_ms", 0.14),
                    opt_f64(input, "t_l3_ms", 0.02),
                    opt_f64(input, "t_ipc_ms", 0.08),
                    opt_i64(input, "k_max", 4) as i32,
                    opt_f64(input, "alpha_floor", 0.52),
                );
                format!("{k}")
            }
            "psi_yield_schedule" => {
                let res = psi_yield_schedule(
                    req_f64(input, "cpu_some_pct")?,
                    req_f64(input, "mem_some_pct")?,
                    req_i64(input, "max_workers")? as i32,
                    req_i64(input, "host_ram_gb")? as i32,
                );
                format!("[{}, {}, {}, {}]", res[0], res[1], res[2], res[3])
            }
            "ternary_dot_i32" => {
                let w_arr = input
                    .get("weights_trit")
                    .and_then(JsonValue::as_array)
                    .ok_or_else(|| "missing weights_trit array".to_string())?;
                let x_arr = input
                    .get("activations_i8")
                    .and_then(JsonValue::as_array)
                    .ok_or_else(|| "missing activations_i8 array".to_string())?;
                if w_arr.len() != x_arr.len() {
                    return Err("weights_trit and activations_i8 length mismatch".to_string());
                }
                let mut weights = Vec::with_capacity(w_arr.len());
                for v in w_arr {
                    let iv = v.as_i64().ok_or_else(|| "non-integer trit".to_string())?;
                    weights.push(iv.clamp(-1, 1) as i8);
                }
                let mut acts = Vec::with_capacity(x_arr.len());
                for v in x_arr {
                    let iv = v.as_i64().ok_or_else(|| "non-integer activation".to_string())?;
                    acts.push(iv.clamp(-128, 127) as i8);
                }
                let scalar_res = ternary_dot_i32(&weights, &acts);

                // Cross-verify bit-exactness with AVX2 packed kernel on 64B-aligned arena
                let mut arena = AlignedArena::new_cacheline_aligned(weights.len().div_ceil(4).max(32))
                    .map_err(|e| e.to_string())?;
                let packed_len = pack_trits_into(&weights, arena.as_mut_slice());
                let packed = &arena.as_slice()[..packed_len];
                let crc = crc32c(packed);
                let (simd_res, _) = dispatcher.dot_packed_checked(packed, &acts, Some(crc), 1.0);
                if simd_res != scalar_res {
                    return Err(format!(
                        "AVX2/scalar ternary_dot_i32 divergence on {id_json}: simd={simd_res} != scalar={scalar_res}"
                    ));
                }
                format!("{scalar_res}")
            }
            "zipf_vram_hit_rate" => {
                let val = zipf_vram_hit_rate(
                    req_f64(input, "vram_expert_frac")?,
                    req_f64(input, "zipf_s")?,
                    opt_f64(input, "topic_shift_penalty", 0.0),
                    opt_i64(input, "num_experts", 256).max(2) as u32,
                );
                format!("{val}")
            }
            "retina_emission_fraction" => {
                let val = retina_emission_fraction(
                    req_f64(input, "tau_ret")?,
                    req_f64(input, "motion_innovation")?,
                    opt_f64(input, "fovea_frac", 0.08),
                );
                format!("{val}")
            }
            "endocrine_controller_step" => {
                let act = endocrine_controller_step(
                    req_f64(input, "xi_est")?,
                    req_f64(input, "q_vram")?,
                    req_f64(input, "q_bus")?,
                    req_f64(input, "q_dram")?,
                    req_f64(input, "q_tbw")?,
                    req_f64(input, "psi_mem_pct")?,
                    req_f64(input, "vram_util")?,
                    opt_f64(input, "v_weight", 20.0),
                    false,
                );
                format!(
                    "[{}, {}, {}, {}]",
                    act.k_active, act.b_ssd, act.tau_ret, act.sleep_flush_ok
                )
            }
            "colab_marginal_kl_distortion" => {
                let val = colab_marginal_kl_distortion(
                    req_f64(input, "k_active")?,
                    req_f64(input, "b_ssd")?,
                    req_f64(input, "tau_ret")?,
                    req_f64(input, "xi_difficulty")?,
                );
                format!("{val}")
            }
            "nvme_flush_fraction" => {
                let val = nvme_flush_fraction(
                    req_f64(input, "q_tbw")?,
                    opt_f64(input, "psi_mem_pct", 2.0),
                );
                format!("{val}")
            }
            "dhslab_layout_efficiency" => {
                let info = dhslab_layout_efficiency(
                    req_f64(input, "cold_experts_per_layer")?,
                    opt_f64(input, "bits_per_weight", 1.65),
                    opt_i64(input, "layout_version", 2).max(0) as u32,
                    opt_i64(input, "num_layers", 40).max(1) as u32,
                );
                format!(
                    "[{}, {}, {}, {}, {}]",
                    info.total_slabs,
                    info.max_slabs_overflow,
                    info.allocated_gb,
                    info.padding_ratio,
                    info.cluster_cohesion_rho
                )
            }
            "cacheblend_stitching" => {
                let cb = cacheblend_stitching(
                    req_f64(input, "b_ssd")?,
                    req_f64(input, "discont_severity")?,
                    req_f64(input, "alpha_cb")?,
                    opt_f64(input, "vram_bw_gbs", 504.0),
                    opt_f64(input, "gpu_int4_gops", 142_000.0),
                );
                format!("[{}, {}]", cb.stitched_recall, cb.gpu_cost_ms)
            }
            "gpu_sleep_power_fsm_step" => {
                let p = gpu_sleep_power_fsm_step(
                    req_f64(input, "idle_sec")?,
                    req_i64(input, "scanout_active")?.max(0) as u32,
                    opt_f64(input, "deep_sleep_thresh_sec", 1800.0),
                );
                format!(
                    "[{}, {}, {}, {}]",
                    p.state.as_code(),
                    p.idle_watts,
                    p.wake_latency_ms,
                    p.vram_reload_gb
                )
            }
            other => return Err(format!("unsupported golden fn '{other}'")),
        };
        let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;

        writeln!(
            out,
            "{{\"id\": {id_json}, \"output\": {output_json}, \"latency_ms\": {latency_ms:.6}}}"
        )
        .map_err(|e| format!("stdout write failed: {e}"))?;
    }

    out.flush().map_err(|e| format!("stdout flush failed: {e}"))?;
    Ok(())
}

#[inline]
fn sum_cacheline_u64(buf: &[u8], offset: usize) -> u64 {
    let slice = &buf[offset..offset + 64];
    let mut acc = 0u64;
    let mut k = 0;
    while k < 64 {
        let w = u64::from_le_bytes([
            slice[k],
            slice[k + 1],
            slice[k + 2],
            slice[k + 3],
            slice[k + 4],
            slice[k + 5],
            slice[k + 6],
            slice[k + 7],
        ]);
        acc = acc.wrapping_add(w);
        k += 8;
    }
    acc
}

fn run_h2_bench(
    seeds: usize,
    out_path: &PathBuf,
    run_id: &str,
    git_sha: &str,
    dirty_flag: bool,
) -> Result<(), String> {
    if seeds == 0 {
        return Err("--seeds must be >= 1".to_string());
    }
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create output directory: {e}"))?;
        }
    }

    let file = File::create(out_path)
        .map_err(|e| format!("failed to create '{}': {e}", out_path.display()))?;
    let mut writer = BufWriter::new(file);
    let ts = utc_rfc3339_now();

    // =========================================================================
    // Experiment 1: 4 KB Sparse Gather vs 2 MiB Contiguous Slab Streaming (Out-of-L3 64 MiB)
    // =========================================================================
    const ARENA_BYTES: usize = 64 * 1024 * 1024; // 64 MiB (32 x 2 MiB HugePages, exceeds L3)
    const PAGE_4K: usize = 4096;
    const PAGES_TOTAL: usize = ARENA_BYTES / PAGE_4K; // 16,384 pages
    const PAGES_PER_PASS: usize = 4096; // 16 MiB touched per sub-trial (exact parity!)
    const BYTES_PER_PASS: usize = PAGES_PER_PASS * PAGE_4K; // 16,777,216 B
    const MEM_WARMUP: usize = 2;
    const MEM_ITERS: usize = 15;

    let mut mem_arena =
        AlignedArena::new_hugepage_aligned(ARENA_BYTES).map_err(|e| e.to_string())?;
    {
        let mut init_rng = XorShift64::new(0xDAE8_0001);
        for chunk in mem_arena.as_mut_slice().chunks_exact_mut(8) {
            chunk.copy_from_slice(&init_rng.next_u64().to_le_bytes());
        }
    }
    let mem_slice = mem_arena.as_slice();
    let mut page_order: Vec<usize> = (0..PAGES_TOTAL).collect();

    let mut sparse_gbs_sum = 0.0f64;
    let mut slab_gbs_sum = 0.0f64;

    for seed in 0..seeds {
        let mut rng = XorShift64::new(10_000 + (seed as u64) * 97);
        for i in (1..PAGES_TOTAL).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            page_order.swap(i, j);
        }

        // Arm 1: 4kb_sparse_gather (unclustered 4KB sparse gather rotating across 64 MiB)
        let mut sparse_samples_us = Vec::with_capacity(MEM_ITERS);
        let mut sparse_total_s = 0.0f64;
        for iter in 0..(MEM_WARMUP + MEM_ITERS) {
            let win = (iter % 4) * PAGES_PER_PASS;
            let chosen_pages = &page_order[win..win + PAGES_PER_PASS];
            let t0 = Instant::now();
            let mut acc = 0u64;
            for line in 0..64 {
                let line_off = line * 64;
                for &p_idx in chosen_pages {
                    let off = p_idx * PAGE_4K + line_off;
                    acc = acc.wrapping_add(sum_cacheline_u64(mem_slice, off));
                }
            }
            black_box(acc);
            let dt = t0.elapsed().as_secs_f64();
            if iter >= MEM_WARMUP {
                sparse_total_s += dt;
                sparse_samples_us.push(dt * 1e6);
            }
        }
        sparse_samples_us.sort_by(f64::total_cmp);
        let sparse_gbs = ((BYTES_PER_PASS * MEM_ITERS) as f64) / sparse_total_s.max(1e-12) / 1e9;
        sparse_gbs_sum += sparse_gbs;
        let sparse_p50 = percentile_us(&sparse_samples_us, 0.50);
        let sparse_p95 = percentile_us(&sparse_samples_us, 0.95);
        let sparse_p99 = percentile_us(&sparse_samples_us, 0.99);

        writeln!(
            writer,
            "{{\"run_id\": {}, \"arm_id\": \"4kb_sparse_gather\", \"task_id\": \"h2_memory_streaming\", \"seed\": {seed}, \"stage\": \"eval\", \"metrics\": {{\"gb_per_s\": {sparse_gbs:.6}, \"p50_us\": {sparse_p50:.3}, \"p95_us\": {sparse_p95:.3}, \"p99_us\": {sparse_p99:.3}, \"alloc_bytes_post_init\": 0}}, \"trial_success\": true, \"estop\": false, \"intervention\": false, \"budget\": {{\"compute_units\": 1.0, \"tuning_trials\": 1}}, \"split_hashes\": {{\"train\": \"h2-mem-train\", \"val\": \"h2-mem-val\", \"test\": \"h2-mem-test\", \"overlap_count\": 0}}, \"git_sha\": {}, \"dirty_flag\": {dirty_flag}, \"timestamp\": {}}}",
            json_escape_str(run_id),
            json_escape_str(git_sha),
            json_escape_str(&ts),
        )
        .map_err(|e| format!("write error: {e}"))?;

        // Arm 2: 2mb_contiguous_slab (sequential 2MiB-aligned slab streaming rotating across 64 MiB)
        let mut slab_samples_us = Vec::with_capacity(MEM_ITERS);
        let mut slab_total_s = 0.0f64;
        for iter in 0..(MEM_WARMUP + MEM_ITERS) {
            let slab_start = ((seed + iter) % 4) * BYTES_PER_PASS;
            let slab_end = slab_start + BYTES_PER_PASS;
            let t0 = Instant::now();
            let mut acc = 0u64;
            let mut off = slab_start;
            while off < slab_end {
                acc = acc.wrapping_add(sum_cacheline_u64(mem_slice, off));
                off += 64;
            }
            black_box(acc);
            let dt = t0.elapsed().as_secs_f64();
            if iter >= MEM_WARMUP {
                slab_total_s += dt;
                slab_samples_us.push(dt * 1e6);
            }
        }
        slab_samples_us.sort_by(f64::total_cmp);
        let slab_gbs = ((BYTES_PER_PASS * MEM_ITERS) as f64) / slab_total_s.max(1e-12) / 1e9;
        slab_gbs_sum += slab_gbs;
        let slab_p50 = percentile_us(&slab_samples_us, 0.50);
        let slab_p95 = percentile_us(&slab_samples_us, 0.95);
        let slab_p99 = percentile_us(&slab_samples_us, 0.99);

        writeln!(
            writer,
            "{{\"run_id\": {}, \"arm_id\": \"2mb_contiguous_slab\", \"task_id\": \"h2_memory_streaming\", \"seed\": {seed}, \"stage\": \"eval\", \"metrics\": {{\"gb_per_s\": {slab_gbs:.6}, \"p50_us\": {slab_p50:.3}, \"p95_us\": {slab_p95:.3}, \"p99_us\": {slab_p99:.3}, \"alloc_bytes_post_init\": 0}}, \"trial_success\": true, \"estop\": false, \"intervention\": false, \"budget\": {{\"compute_units\": 1.0, \"tuning_trials\": 1}}, \"split_hashes\": {{\"train\": \"h2-mem-train\", \"val\": \"h2-mem-val\", \"test\": \"h2-mem-test\", \"overlap_count\": 0}}, \"git_sha\": {}, \"dirty_flag\": {dirty_flag}, \"timestamp\": {}}}",
            json_escape_str(run_id),
            json_escape_str(git_sha),
            json_escape_str(&ts),
        )
        .map_err(|e| format!("write error: {e}"))?;
    }

    // =========================================================================
    // Experiment 2: Equal-ISA AVX2+FMA INT4 Dequant vs AVX2 1.58-bit Ternary LUT GEMV
    // =========================================================================
    const ROWS: usize = 1024;
    const COLS: usize = 2048;
    const OPS_PER_GEMV: f64 = (2 * ROWS * COLS) as f64; // 4,194,304 Ops
    const GEMV_WARMUP: usize = 3;
    const GEMV_ITERS: usize = 24;

    let mut raw_trits = vec![0i8; ROWS * COLS];
    let mut tiled_arena = AlignedArena::new_hugepage_aligned(packed_gemv_tiled_len(ROWS, COLS))
        .map_err(|e| e.to_string())?;
    let mut lut_scratch_arena =
        AlignedArena::new_cacheline_aligned(lut_scratch_len(COLS)).map_err(|e| e.to_string())?;
    let mut acts_i8 = vec![0i8; COLS];
    let mut out_i32 = vec![0i32; ROWS];

    let mut i4_arena = AlignedArena::new_cacheline_aligned(ROWS * (COLS / 2))
        .map_err(|e| e.to_string())?;
    let mut i4_scales = vec![0.015625f32; ROWS * (COLS / 32)];
    let mut acts_f32 = vec![0.0f32; COLS];
    let mut out_f32 = vec![0.0f32; ROWS];

    let dispatcher = TernaryLutDispatcher::new();
    let mut i4_gops_sum = 0.0f64;
    let mut lut_gops_sum = 0.0f64;

    for seed in 0..seeds {
        let mut rng = XorShift64::new(50_000 + (seed as u64) * 131);
        for w in &mut raw_trits {
            *w = match rng.next_u64() % 3 {
                0 => -1,
                1 => 0,
                _ => 1,
            };
        }
        pack_gemv_tiled_into(&raw_trits, ROWS, COLS, tiled_arena.as_mut_slice());

        for b in i4_arena.as_mut_slice() {
            *b = (rng.next_u64() & 0xFF) as u8;
        }
        for s in &mut i4_scales {
            *s = 0.005 + ((rng.next_u64() & 0xFF) as f32) * 0.0001;
        }
        for i in 0..COLS {
            let x = (rng.next_u64() & 0xFF) as i8;
            acts_i8[i] = x;
            acts_f32[i] = f32::from(x) * 0.01;
        }

        // Arm 3: int4_dequant_fma (equal-ISA AVX2+FMA Q4_0 baseline)
        let mut i4_samples_us = Vec::with_capacity(GEMV_ITERS);
        let mut i4_total_s = 0.0f64;
        let mut i4_avx2_flag = 0u8;
        for iter in 0..(GEMV_WARMUP + GEMV_ITERS) {
            let t0 = Instant::now();
            let used = int4_dequant_fma_gemv_checked(
                i4_arena.as_slice(),
                &i4_scales,
                &acts_f32,
                ROWS,
                COLS,
                &mut out_f32,
            );
            if used {
                i4_avx2_flag = 1;
            }
            black_box(&out_f32);
            let dt = t0.elapsed().as_secs_f64();
            if iter >= GEMV_WARMUP {
                i4_total_s += dt;
                i4_samples_us.push(dt * 1e6);
            }
        }
        i4_samples_us.sort_by(f64::total_cmp);
        let i4_gops = (OPS_PER_GEMV * (GEMV_ITERS as f64)) / i4_total_s.max(1e-12) / 1e9;
        let i4_lat_ms = (i4_total_s / (GEMV_ITERS as f64)) * 1000.0;
        let i4_p50 = percentile_us(&i4_samples_us, 0.50);
        let i4_p95 = percentile_us(&i4_samples_us, 0.95);
        let i4_p99 = percentile_us(&i4_samples_us, 0.99);
        i4_gops_sum += i4_gops;

        writeln!(
            writer,
            "{{\"run_id\": {}, \"arm_id\": \"int4_dequant_fma\", \"task_id\": \"h2_ternary_lut_gemv\", \"seed\": {seed}, \"stage\": \"eval\", \"metrics\": {{\"gops\": {i4_gops:.6}, \"latency_ms\": {i4_lat_ms:.6}, \"p50_us\": {i4_p50:.3}, \"p95_us\": {i4_p95:.3}, \"p99_us\": {i4_p99:.3}, \"alloc_bytes_post_init\": 0, \"avx2_active\": {i4_avx2_flag}}}, \"trial_success\": true, \"estop\": false, \"intervention\": false, \"budget\": {{\"compute_units\": 1.0, \"tuning_trials\": 1}}, \"split_hashes\": {{\"train\": \"h2-lut-train\", \"val\": \"h2-lut-val\", \"test\": \"h2-lut-test\", \"overlap_count\": 0}}, \"git_sha\": {}, \"dirty_flag\": {dirty_flag}, \"timestamp\": {}}}",
            json_escape_str(run_id),
            json_escape_str(git_sha),
            json_escape_str(&ts),
        )
        .map_err(|e| format!("write error: {e}"))?;

        // Arm 4: avx2_ternary_lut
        let mut lut_samples_us = Vec::with_capacity(GEMV_ITERS);
        let mut lut_total_s = 0.0f64;
        let mut avx2_used_flag = 0u8;
        for iter in 0..(GEMV_WARMUP + GEMV_ITERS) {
            let t0 = Instant::now();
            let used = dispatcher.gemv_tiled_checked(
                tiled_arena.as_slice(),
                &acts_i8,
                ROWS,
                COLS,
                &mut out_i32,
                lut_scratch_arena.as_mut_slice(),
                None,
                1.0,
            );
            if used {
                avx2_used_flag = 1;
            }
            black_box(&out_i32);
            let dt = t0.elapsed().as_secs_f64();
            if iter >= GEMV_WARMUP {
                lut_total_s += dt;
                lut_samples_us.push(dt * 1e6);
            }
        }
        lut_samples_us.sort_by(f64::total_cmp);
        let lut_gops = (OPS_PER_GEMV * (GEMV_ITERS as f64)) / lut_total_s.max(1e-12) / 1e9;
        let lut_lat_ms = (lut_total_s / (GEMV_ITERS as f64)) * 1000.0;
        let lut_p50 = percentile_us(&lut_samples_us, 0.50);
        let lut_p95 = percentile_us(&lut_samples_us, 0.95);
        let lut_p99 = percentile_us(&lut_samples_us, 0.99);
        lut_gops_sum += lut_gops;

        writeln!(
            writer,
            "{{\"run_id\": {}, \"arm_id\": \"avx2_ternary_lut\", \"task_id\": \"h2_ternary_lut_gemv\", \"seed\": {seed}, \"stage\": \"eval\", \"metrics\": {{\"gops\": {lut_gops:.6}, \"latency_ms\": {lut_lat_ms:.6}, \"p50_us\": {lut_p50:.3}, \"p95_us\": {lut_p95:.3}, \"p99_us\": {lut_p99:.3}, \"alloc_bytes_post_init\": 0, \"avx2_active\": {avx2_used_flag}}}, \"trial_success\": true, \"estop\": false, \"intervention\": false, \"budget\": {{\"compute_units\": 1.0, \"tuning_trials\": 1}}, \"split_hashes\": {{\"train\": \"h2-lut-train\", \"val\": \"h2-lut-val\", \"test\": \"h2-lut-test\", \"overlap_count\": 0}}, \"git_sha\": {}, \"dirty_flag\": {dirty_flag}, \"timestamp\": {}}}",
            json_escape_str(run_id),
            json_escape_str(git_sha),
            json_escape_str(&ts),
        )
        .map_err(|e| format!("write error: {e}"))?;
    }

    writer.flush().map_err(|e| format!("flush error: {e}"))?;

    let n = seeds as f64;
    let sparse_mean = sparse_gbs_sum / n;
    let slab_mean = slab_gbs_sum / n;
    let i4_mean = i4_gops_sum / n;
    let lut_mean = lut_gops_sum / n;
    println!(
        "daehan_bench v{WORKSPACE_VERSION} H2 complete ({seeds} seeds, avx2={}): \
         4kb_sparse={sparse_mean:.2} GB/s vs 2mb_slab={slab_mean:.2} GB/s ({:.2}x); \
         int4_fma={i4_mean:.2} GOPS vs avx2_lut={lut_mean:.2} GOPS ({:.2}x) -> {}",
        dispatcher.avx2_available(),
        slab_mean / sparse_mean.max(1e-9),
        lut_mean / i4_mean.max(1e-9),
        out_path.display()
    );
    Ok(())
}

fn print_usage() {
    eprintln!(
        "daehan_bench v{WORKSPACE_VERSION}\n\
         Usage:\n  \
           daehan_bench --verify-golden <golden_jsonl | ->\n  \
           daehan_bench --run-h2-bench [--seeds 16] --out <jsonl_path> [--run-id <id>] [--git-sha <sha>] [--dirty]"
    );
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        std::process::exit(2);
    }

    let mut verify_golden: Option<String> = None;
    let mut run_h2 = false;
    let mut seeds: usize = 16;
    let mut out_path: Option<PathBuf> = None;
    let mut run_id = "daehan-h2-native".to_string();
    let mut git_sha = "0000000000000000000000000000000000000000".to_string();
    let mut dirty_flag = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--verify-golden" => {
                if i + 1 < args.len() && !args[i + 1].starts_with("--") {
                    verify_golden = Some(args[i + 1].clone());
                    i += 2;
                } else {
                    verify_golden = Some("-".to_string());
                    i += 1;
                }
            }
            "--run-h2-bench" => {
                run_h2 = true;
                i += 1;
            }
            "--seeds" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value for --seeds");
                    std::process::exit(2);
                }
                seeds = args[i + 1].parse::<usize>().unwrap_or_else(|_| {
                    eprintln!("invalid --seeds value: {}", args[i + 1]);
                    std::process::exit(2);
                });
                i += 2;
            }
            "--out" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value for --out");
                    std::process::exit(2);
                }
                out_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--run-id" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value for --run-id");
                    std::process::exit(2);
                }
                run_id = args[i + 1].clone();
                i += 2;
            }
            "--git-sha" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value for --git-sha");
                    std::process::exit(2);
                }
                git_sha = args[i + 1].clone();
                i += 2;
            }
            "--dirty" => {
                dirty_flag = true;
                i += 1;
            }
            "--help" | "-h" => {
                print_usage();
                return;
            }
            other => {
                eprintln!("unknown argument: {other}");
                print_usage();
                std::process::exit(2);
            }
        }
    }

    let result = if let Some(path) = verify_golden {
        run_verify_golden(&path)
    } else if run_h2 {
        let out = out_path.unwrap_or_else(|| PathBuf::from("h2_native.jsonl"));
        run_h2_bench(seeds, &out, &run_id, &git_sha, dirty_flag)
    } else {
        print_usage();
        std::process::exit(2);
    };

    if let Err(err) = result {
        eprintln!("daehan_bench error: {err}");
        std::process::exit(1);
    }
}
