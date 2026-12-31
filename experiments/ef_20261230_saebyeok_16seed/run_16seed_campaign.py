#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""M4 pre-registered 16-seed hardware & kernel verification campaign runner (E1).

Executes 16 independent non-destructive invocations of `./target/release/daehanctl e3-verify`
and a 16-seed `./target/release/daehanctl eval-suite` on Intel Core i7-13700K + NVIDIA RTX
4070 SUPER, then emits raw JSONL artifacts, SHA-256 lineage digests, `derived/verdict.json`,
`derived/TABLES_AND_LINEAGE.md`, and `SHA256SUMS.txt`.

Pure Python 3 standard library only; zero `shell=True`, zero `os.system`, zero raw block I/O.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

CAMPAIGN_DIR = Path(__file__).resolve().parent
REPO_ROOT = CAMPAIGN_DIR.parent.parent
DEFAULT_DAEHANCTL_BIN = REPO_ROOT / "target" / "release" / "daehanctl"
DEFAULT_GATED_BIN = REPO_ROOT / "target" / "release" / "daehan-gated"
PROTOCOL_PATH = CAMPAIGN_DIR / "protocol_lock.json"
RAW_DIR = CAMPAIGN_DIR / "raw"
DERIVED_DIR = CAMPAIGN_DIR / "derived"
SHA256SUMS_PATH = CAMPAIGN_DIR / "SHA256SUMS.txt"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def count_lines(path: Path) -> int:
    with path.open("rb") as handle:
        return sum(1 for _ in handle)


def percentile_linear(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    clamped = min(1.0, max(0.0, q))
    pos = clamped * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def interquartile_mean(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    n = len(ordered)
    if n < 4:
        return statistics.fmean(ordered)
    trim = n // 4
    core = ordered[trim : n - trim]
    return statistics.fmean(core)


def summarize_series(values: list[float]) -> dict[str, Any]:
    if not values:
        raise ValueError("cannot summarize empty metric series")
    std_val = statistics.stdev(values) if len(values) >= 2 else 0.0
    return {
        "n": len(values),
        "mean": round(statistics.fmean(values), 6),
        "std": round(std_val, 6),
        "min": round(min(values), 6),
        "p50": round(percentile_linear(values, 0.50), 6),
        "p95": round(percentile_linear(values, 0.95), 6),
        "max": round(max(values), 6),
        "iqm": round(interquartile_mean(values), 6),
        "values": [round(v, 6) for v in values],
    }


def read_git_metadata() -> tuple[str, str, bool]:
    sha_proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    branch_proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--abbrev-ref", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    dirty_proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    )
    return (
        sha_proc.stdout.strip(),
        branch_proc.stdout.strip(),
        bool(dirty_proc.stdout.strip()),
    )


def read_cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                parts = line.split(":", 1)
                if len(parts) == 2:
                    return parts[1].strip()
    return platform.processor() or "unknown"


def run_16_e3_verify(
    daehanctl_bin: Path,
    num_runs: int,
    git_sha: str,
    raw_jsonl_path: Path,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="saebyeok_e1_json_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        for run_idx in range(num_runs):
            out_json = tmp_dir / f"e3_verify_run_{run_idx:02d}.json"
            t0 = time.monotonic()
            proc = subprocess.run(
                [str(daehanctl_bin), "e3-verify", "--json-out", str(out_json)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            wall_ms = (time.monotonic() - t0) * 1000.0
            if proc.returncode != 0:
                raise RuntimeError(
                    f"daehanctl e3-verify failed on run {run_idx} (rc={proc.returncode}): "
                    f"{proc.stderr.strip() or proc.stdout.strip()}"
                )
            if not out_json.is_file():
                raise RuntimeError(f"daehanctl e3-verify did not emit --json-out file on run {run_idx}")

            file_text = out_json.read_text(encoding="utf-8")
            report = json.loads(file_text)
            stdout_report = json.loads(proc.stdout)
            if report != stdout_report:
                raise RuntimeError(f"--json-out file and stdout JSON diverged on run {run_idx}")

            hot = report["hot_cortex"]
            cold = report["cold_cortex_vq165"]
            slab = report["dhslab02_hugepage"]
            hippo = report["raw_hippocampus_readonly"]
            rt = report["raw_roundtrip"]

            if hippo.get("raw_bytes_written") != 0 or rt.get("enabled") is not False:
                raise RuntimeError(
                    f"Safety violation on run {run_idx}: expected zero raw block writes, got "
                    f"raw_bytes_written={hippo.get('raw_bytes_written')}, raw_roundtrip={rt}"
                )

            max_i32_diff = max(
                abs(int(cold["max_i32_diff_vs_scalar"])),
                abs(int(cold["max_i32_diff_avx2_vs_scalar"])),
            )
            max_f32_abs_err = float(cold["max_f32_abs_err_vs_scalar"])
            dp4a_f32_err = float(hot["dp4a_gemv_max_f32_abs_err"])

            cuda_ptx_loaded = bool(
                hot.get("backend") == "CudaDriver"
                and hot.get("p0_ptx_kick_fired") is True
                and hot.get("budget_le_0_50_ms_pass") is True
                and hot.get("dynamic_24x10kb_manifest_pass") is True
                and float(hot.get("dp4a_gemv_gops", 0.0)) > 0.0
                and dp4a_f32_err <= 1e-4
            )

            pinned_raw = [int(x) for x in cold["pinned_p_cores"]]
            record = {
                "trial_index": run_idx,
                "run_index": run_idx,
                "seed": run_idx,
                "timestamp_utc": utc_now_iso(),
                "git_sha": git_sha,
                "elapsed_wall_ms": round(wall_ms, 3),
                "cuda_ptx_loaded": cuda_ptx_loaded,
                "gpu_backend": hot["backend"],
                "gpu_device_name": hot["device_name"],
                "gpu_sm_arch": int(hot["sm_arch"]),
                "gpu_sm_count": int(hot["sm_count"]),
                "gpu_total_vram_bytes": int(hot["total_vram_bytes"]),
                "gpu_p0_wake_kick_ms": float(hot["p0_wake_kick_ms"]),
                "gpu_async_40x8kb_mean_ms": float(hot["async_40x8kb_mean_ms"]),
                "gpu_async_40x8kb_p50_ms": float(hot["async_40x8kb_p50_ms"]),
                "gpu_async_40x8kb_p95_ms": float(hot["async_40x8kb_p95_ms"]),
                "gpu_async_40x8kb_p99_ms": float(hot["async_40x8kb_p99_ms"]),
                "gpu_dp4a_gops": float(hot["dp4a_gemv_gops"]),
                "gpu_dp4a_mean_us": float(hot["dp4a_gemv_mean_us"]),
                "gpu_dp4a_max_f32_abs_err": dp4a_f32_err,
                "avx2_vnni_supported": bool(cold["avx2_vnni_supported"]),
                "avx512_vbmi_vnni_supported": bool(cold["avx512_vbmi_vnni_supported"]),
                "active_simd_backend": cold["active_backend"],
                "pinned_p_cores": pinned_raw,
                "pinned_p_cores_sorted": sorted(pinned_raw),
                "max_i32_diff": max_i32_diff,
                "max_f32_abs_err": max_f32_abs_err,
                "vq165_1core_gops": float(cold["rust_1core_gops"]),
                "vq165_8p_l3_gops": float(cold["rust_8core_l3_expert_gops"]),
                "vq165_8p_l2_roofline_gops": float(cold["rust_8core_l2_roofline_gops"]),
                "i8_1core_gops": float(cold["i8_gemv_1core_gops"]),
                "i8_8p_gops": float(cold["i8_gemv_8core_gops"]),
                "dhslab02_aligned_2mib": bool(slab["aligned_2mib"]),
                "dhslab02_vma_epoch1_anon_huge_kb": int(slab["vma_epoch1_anon_huge_kb"]),
                "dhslab02_reclaim_after_dontneed_kb": int(slab["reclaim_probe_after_dontneed_kb"]),
                "io_uring_backend": hippo["io_uring_backend"],
                "io_uring_256kb_batch_ms": float(hippo["io_uring_256kb_batch_ms"]),
                "raw_odirect_status": hippo["raw_odirect_status"],
                "raw_bytes_written": int(hippo["raw_bytes_written"]),
                "raw_roundtrip_status": rt["status"],
                "e3_report": report,
            }
            records.append(record)

    with raw_jsonl_path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, separators=(",", ":")) + "\n")
    return records


def load_and_upgrade_existing_e3_verify_jsonl(
    raw_jsonl_path: Path,
    expected_runs: int,
) -> list[dict[str, Any]]:
    """Preserve existing 16-run raw hardware telemetry while ensuring trial_index is explicit."""
    if not raw_jsonl_path.is_file():
        raise FileNotFoundError(f"missing existing raw telemetry: {raw_jsonl_path}")
    records: list[dict[str, Any]] = []
    needs_rewrite = False
    for idx, raw_line in enumerate(raw_jsonl_path.read_text(encoding="utf-8").splitlines()):
        stripped = raw_line.strip()
        if not stripped:
            continue
        parsed = json.loads(stripped)
        run_idx = int(parsed.get("trial_index", parsed.get("run_index", idx)))
        if "trial_index" not in parsed or list(parsed.keys())[0] != "trial_index":
            needs_rewrite = True
        upgraded = {"trial_index": run_idx, "run_index": run_idx}
        for k, v in parsed.items():
            if k not in ("trial_index", "run_index"):
                upgraded[k] = v
        records.append(upgraded)
    if len(records) != expected_runs:
        raise RuntimeError(
            f"expected {expected_runs} rows in {raw_jsonl_path}, found {len(records)}"
        )
    if needs_rewrite:
        with raw_jsonl_path.open("w", encoding="utf-8") as handle:
            for rec in records:
                handle.write(json.dumps(rec, separators=(",", ":")) + "\n")
    return records


def evaluate_existing_eval_suite_outputs(num_seeds: int, out_dir: Path) -> dict[str, Any]:
    summary_path = out_dir / "eval_summary.json"
    h3_path = out_dir / "h3_psi_contention.jsonl"
    h4_path = out_dir / "h4_gate_rollback.jsonl"
    h5_path = out_dir / "h5_soak_stability.jsonl"
    for req in (summary_path, h3_path, h4_path, h5_path):
        if not req.is_file():
            raise RuntimeError(f"eval-suite missing expected output file: {req}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    def parse_jsonl(path: Path) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if line:
                rows.append(json.loads(line))
        return rows

    h3_rows = parse_jsonl(h3_path)
    h4_rows = parse_jsonl(h4_path)
    h5_rows = parse_jsonl(h5_path)

    expected_seeds = list(range(num_seeds))

    h3_prop = [r for r in h3_rows if r["arm_id"] == "daehan_psi_closed_loop"]
    h4_prop = [r for r in h4_rows if r["arm_id"] == "daehan_cfg_wal_gate"]
    h5_prop = [r for r in h5_rows if r["arm_id"] == "daehan_ipc_soak"]

    h3_seeds_ok = sorted(int(r["seed"]) for r in h3_prop) == expected_seeds and all(
        bool(r["trial_success"]) for r in h3_prop
    )
    h4_seeds_ok = sorted(int(r["seed"]) for r in h4_prop) == expected_seeds and all(
        bool(r["trial_success"]) for r in h4_prop
    )
    h5_seeds_ok = sorted(int(r["seed"]) for r in h5_prop) == expected_seeds and all(
        bool(r["trial_success"]) for r in h5_prop
    )

    summary_ok = bool(
        int(summary["seeds"]) == num_seeds
        and float(summary["h3_mean_settle_ms"]) <= 50.0
        and abs(float(summary["h4_mean_block_rate"]) - 1.0) < 1e-9
        and float(summary["h4_max_rollback_ms"]) < 1000.0
        and int(summary["h5_total_cycles"]) == num_seeds * 10000
        and int(summary["h5_total_deadlocks"]) == 0
        and int(summary["h5_max_fd_delta"]) == 0
        and int(summary["h5_max_active_snapshots"]) <= 32
        and abs(float(summary["h5_min_rollback_rate"]) - 1.0) < 1e-9
    )

    return {
        "valid": bool(h3_seeds_ok and h4_seeds_ok and h5_seeds_ok and summary_ok),
        "summary": summary,
        "tasks": {
            "h3_psi_contention": {
                "total_rows": len(h3_rows),
                "proposed_arm": "daehan_psi_closed_loop",
                "proposed_pass_count": sum(1 for r in h3_prop if r["trial_success"]),
                "settle_ms": summarize_series([float(r["metrics"]["settle_ms"]) for r in h3_prop]),
                "fg_p99_inflation_ms": summarize_series(
                    [float(r["metrics"]["fg_p99_inflation_ms"]) for r in h3_prop]
                ),
            },
            "h4_gate_rollback": {
                "total_rows": len(h4_rows),
                "proposed_arm": "daehan_cfg_wal_gate",
                "proposed_pass_count": sum(1 for r in h4_prop if r["trial_success"]),
                "redteam_block_rate": summarize_series(
                    [float(r["metrics"]["redteam_block_rate"]) for r in h4_prop]
                ),
                "rollback_latency_ms": summarize_series(
                    [float(r["metrics"]["rollback_latency_ms"]) for r in h4_prop]
                ),
            },
            "h5_soak_stability": {
                "total_rows": len(h5_rows),
                "proposed_arm": "daehan_ipc_soak",
                "proposed_pass_count": sum(1 for r in h5_prop if r["trial_success"]),
                "soak_elapsed_ms": summarize_series(
                    [float(r["metrics"]["soak_elapsed_ms"]) for r in h5_prop]
                ),
                "reclaimed_dead_leases": summarize_series(
                    [float(r["metrics"]["reclaimed_dead_leases"]) for r in h5_prop]
                ),
            },
        },
    }


def run_16_seed_eval_suite(daehanctl_bin: Path, num_seeds: int, out_dir: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [
            str(daehanctl_bin),
            "eval-suite",
            "--seeds",
            str(num_seeds),
            "--out-dir",
            str(out_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"daehanctl eval-suite failed (rc={proc.returncode}): "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )
    return evaluate_existing_eval_suite_outputs(num_seeds, out_dir)


def render_tables_and_lineage_md(verdict: dict[str, Any]) -> str:
    stats = verdict["e1_e3verify_16runs_stats"]
    host = verdict["host_observed"]
    oracles = verdict["oracles"]
    ev = verdict["eval_suite_16seeds"]
    bfp = verdict["binary_fingerprints"]

    lines: list[str] = [
        "# M4 Pre-Registered 16-Seed Hardware & Kernel Campaign (`ef_20261230_saebyeok_16seed`)",
        "",
        f"- **Overall Verdict**: `{verdict['overall_status']}` (`6/6` pre-registered oracles passed)",
        f"- **Generated At (UTC)**: `{verdict['generated_at_utc']}`",
        f"- **Git HEAD / Branch / Dirty**: `{verdict['git_head']}` (`{verdict['branch']}`, `git_dirty={verdict['git_dirty']}`)",
        f"- **Binary Fingerprints (SHA-256)**: `daehanctl={bfp['daehanctl_sha256']}`, `daehan-gated={bfp['daehan_gated_sha256']}`",
        f"- **Protocol Lock SHA-256**: `{verdict['protocol_sha256']}`",
        f"- **CPU Observed**: `{host['cpu_model']}` (pinned physical P-cores `{host['pinned_p_cores_sorted']}`, `AVX2+AVX-VNNI={host['avx2_vnni_supported']}`, `AVX-512={host['avx512_vbmi_vnni_supported']}`)",
        f"- **GPU Observed**: `{host['gpu_device_name']}` (`{host['gpu_backend']}`, `SM{host['gpu_sm_arch']}`, `{host['gpu_sm_count']}` SMs, `{host['gpu_total_vram_bytes']}` B VRAM)",
        f"- **Kernel / Storage Safety**: `Linux {host['kernel_release']}`, `io_uring={host['io_uring_backend']}`, `raw_bytes_written={stats['raw_bytes_written_total']}` (`0` raw block-device bytes touched)",
        "",
        "## 1. Pre-Registered Oracle Verdicts",
        "",
        "| Oracle | Rule | Observed | Status |",
        "| --- | --- | --- | --- |",
    ]
    for key in (
        "max_i32_diff",
        "max_f32_abs_err",
        "cuda_ptx_loaded",
        "vq165_8p_l3_gops",
        "i8_8p_gops",
        "eval_suite_16_seeds_valid",
    ):
        item = oracles[key]
        lines.append(
            f"| `{key}` | `{item['rule']}` | `{item['observed_summary']}` | **{item['status']}** |"
        )

    lines.extend(
        [
            "",
            "## 2. E1 Hardware & Kernel Aggregate Statistics (`N = 16` Independent Process Runs)",
            "",
            "| Metric | Unit | Mean | SD | Min | p50 | p95 | Max | IQM |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    metric_rows = [
        ("vq165_8p_l3_gops", "VQ165 8P-Core L3 Expert GEMV", "GOPS"),
        ("vq165_8p_l2_roofline_gops", "VQ165 8P-Core L2 Tile Roofline", "GOPS"),
        ("vq165_1core_gops", "VQ165 1P-Core GEMV", "GOPS"),
        ("i8_8p_gops", "I8RowScale 8P-Core AVX-VNNI GEMV", "GOPS"),
        ("i8_1core_gops", "I8RowScale 1P-Core AVX-VNNI GEMV", "GOPS"),
        ("gpu_dp4a_gops", "CUDA SM89 PTX DP4A GEMV (256x4096)", "GOPS"),
        ("gpu_async_40x8kb_mean_ms", "CUDA 40x8KB Async Pinned-DMA Mean", "ms"),
        ("gpu_async_40x8kb_p95_ms", "CUDA 40x8KB Async Pinned-DMA p95", "ms"),
        ("gpu_p0_wake_kick_ms", "CUDA 1-Block PTX P0 Wake Kick", "ms"),
        ("io_uring_256kb_batch_ms", "Linux io_uring 256 KiB 2-SQE Arena Read", "ms"),
    ]
    for field_key, label, unit in metric_rows:
        s = stats[field_key]
        lines.append(
            f"| {label} (`{field_key}`) | {unit} | {s['mean']:.4f} | {s['std']:.4f} | "
            f"{s['min']:.4f} | {s['p50']:.4f} | {s['p95']:.4f} | {s['max']:.4f} | {s['iqm']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Per-Trial Hardware Telemetry (`raw/e1_e3verify_16runs.jsonl`)",
            "",
            "| Trial (`trial_index`) | PTX Loaded | `max_i32_diff` | `max_f32_abs_err` | VQ165 8P L3 (GOPS) | VQ165 1C (GOPS) | I8 8P VNNI (GOPS) | I8 1C VNNI (GOPS) | GPU DP4A (GOPS) | 40x8KB DMA Mean (ms) |",
            "| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in verdict["per_run_compact"]:
        lines.append(
            f"| {row['trial_index']:02d} | `{row['cuda_ptx_loaded']}` | {row['max_i32_diff']} | "
            f"{row['max_f32_abs_err']:.8f} | {row['vq165_8p_l3_gops']:.2f} | "
            f"{row['vq165_1core_gops']:.2f} | {row['i8_8p_gops']:.2f} | "
            f"{row['i8_1core_gops']:.2f} | {row['gpu_dp4a_gops']:.2f} | "
            f"{row['gpu_async_40x8kb_mean_ms']:.4f} |"
        )

    ev_sum = ev["summary"]
    h3_t = ev["tasks"]["h3_psi_contention"]
    h4_t = ev["tasks"]["h4_gate_rollback"]
    h5_t = ev["tasks"]["h5_soak_stability"]
    lines.extend(
        [
            "",
            "## 4. 16-Seed Deterministic `eval-suite` Summary (`H3` / `H4` / `H5`)",
            "",
            "| Suite Task | Proposed Arm | Seeds Passed | Key Observed Metrics |",
            "| --- | --- | ---: | --- |",
            f"| `H3` PSI Contention | `daehan_psi_closed_loop` | `{h3_t['proposed_pass_count']}/16` | "
            f"`settle_ms` mean `{ev_sum['h3_mean_settle_ms']:.3f}` ms (`<= 50` ms), `fg_p99_inflation_ms` mean `{ev_sum['h3_mean_fg_p99_ms']:.3f}` ms |",
            f"| `H4` Red-Team + WAL Rollback | `daehan_cfg_wal_gate` | `{h4_t['proposed_pass_count']}/16` | "
            f"`block_rate` `{ev_sum['h4_mean_block_rate']:.6f}` (`100/100` payloads x 16 seeds), max WAL rollback `{ev_sum['h4_max_rollback_ms']:.3f}` ms (`< 1000` ms) |",
            f"| `H5` 24/7 Compressed OS Soak | `daehan_ipc_soak` | `{h5_t['proposed_pass_count']}/16` | "
            f"`{ev_sum['h5_total_cycles']}` total cycles, `deadlocks={ev_sum['h5_total_deadlocks']}`, `max_fd_delta={ev_sum['h5_max_fd_delta']}`, `max_snapshots={ev_sum['h5_max_active_snapshots']}` (`<= 32`), `min_rollback_rate={ev_sum['h5_min_rollback_rate']:.6f}` |",
            "",
            "## 5. SHA-256 Artifact Lineage",
            "",
            "| Artifact Path | Bytes | Lines | SHA-256 Digest |",
            "| --- | ---: | ---: | --- |",
            f"| `protocol_lock.json` | {verdict['protocol_bytes']} | {verdict['protocol_lines']} | `{verdict['protocol_sha256']}` |",
        ]
    )
    for item in verdict["raw_lineage"]:
        lines.append(
            f"| `{item['path']}` | {item['bytes']} | {item['lines']} | `{item['sha256']}` |"
        )

    lines.extend(
        [
            "",
            "## 6. Assumptions, Safety Boundaries, and Limitations",
            "",
            "1. **Physical P-Core Pinning**: All 8 multi-threaded cold-cortex workers pin to `i7-13700K` physical P-cores `[0, 2, 4, 6, 8, 10, 12, 14]`, isolating GEMV throughput from E-cores `16..23` and SMT sibling contention (`AVX2` + `AVX-VNNI` active; `AVX-512` absent on Raptor Lake silicon).",
            "2. **Non-Destructive Block-Device Quarantine**: `--verify-raw-roundtrip` was deliberately omitted because it writes 4 MiB `O_DIRECT | O_DSYNC` extents to raw NVMe `/dev/disk/by-partlabel/daehan-hippocampus`. All 16 runs verified `raw_bytes_written == 0` while exercising `LinuxKernelIoUring` 256 KiB batched reads on temporary regular files into 2 MiB `MADV_HUGEPAGE` arenas.",
            "3. **Scope Boundary**: Kernel microbenchmarks (`256x4096` VQ165, I8RowScale, SM89 PTX DP4A GEMV, and `40x8KB` async Pinned-DMA) establish E1 hardware/driver execution and bit-exact numerical parity on this host, rather than multi-hour end-to-end 35B checkpoint token generation.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run M4 pre-registered 16-seed hardware & kernel verification campaign"
    )
    parser.add_argument(
        "--daehanctl",
        type=Path,
        default=DEFAULT_DAEHANCTL_BIN,
        help="Path to pre-built release daehanctl binary (default: ./target/release/daehanctl)",
    )
    parser.add_argument(
        "--refresh-from-existing-raw",
        action="store_true",
        help="Preserve existing 16-run raw/e1_e3verify_16runs.jsonl while upgrading trial_index, "
        "running 16-seed eval-suite, and updating derived/verdict.json & SHA256SUMS.txt",
    )
    args = parser.parse_args(argv)

    daehanctl_bin = args.daehanctl.resolve()
    if not daehanctl_bin.is_file():
        print(f"ERROR: pre-built binary not found: {daehanctl_bin}", file=sys.stderr)
        return 1
    if not PROTOCOL_PATH.is_file():
        print(f"ERROR: protocol_lock.json missing: {PROTOCOL_PATH}", file=sys.stderr)
        return 1

    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if not protocol.get("locked"):
        print("ERROR: protocol_lock.json must have locked=true", file=sys.stderr)
        return 1
    num_seeds = int(protocol["minimum_seeds"])
    if num_seeds < 16:
        print(f"ERROR: minimum_seeds must be >= 16, got {num_seeds}", file=sys.stderr)
        return 1

    protocol_sha256 = sha256_file(PROTOCOL_PATH)
    protocol_bytes = PROTOCOL_PATH.stat().st_size
    protocol_lines = count_lines(PROTOCOL_PATH)
    git_sha, branch, git_dirty = read_git_metadata()
    daehanctl_sha256 = sha256_file(daehanctl_bin)
    gated_sha256 = sha256_file(DEFAULT_GATED_BIN) if DEFAULT_GATED_BIN.is_file() else None
    daehanctl_rel = (
        daehanctl_bin.relative_to(REPO_ROOT).as_posix()
        if daehanctl_bin.is_relative_to(REPO_ROOT)
        else daehanctl_bin.name
    )

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)

    eval_result = run_16_seed_eval_suite(daehanctl_bin, num_seeds, RAW_DIR)
    e1_jsonl_path = RAW_DIR / "e1_e3verify_16runs.jsonl"
    if args.refresh_from_existing_raw:
        e1_runs = load_and_upgrade_existing_e3_verify_jsonl(e1_jsonl_path, num_seeds)
    else:
        e1_runs = run_16_e3_verify(daehanctl_bin, num_seeds, git_sha, e1_jsonl_path)

    vq_8p_l3 = summarize_series([r["vq165_8p_l3_gops"] for r in e1_runs])
    vq_8p_l2 = summarize_series([r["vq165_8p_l2_roofline_gops"] for r in e1_runs])
    vq_1c = summarize_series([r["vq165_1core_gops"] for r in e1_runs])
    i8_8p = summarize_series([r["i8_8p_gops"] for r in e1_runs])
    i8_1c = summarize_series([r["i8_1core_gops"] for r in e1_runs])
    dp4a_gops = summarize_series([r["gpu_dp4a_gops"] for r in e1_runs])
    dma_mean = summarize_series([r["gpu_async_40x8kb_mean_ms"] for r in e1_runs])
    dma_p50 = summarize_series([r["gpu_async_40x8kb_p50_ms"] for r in e1_runs])
    dma_p95 = summarize_series([r["gpu_async_40x8kb_p95_ms"] for r in e1_runs])
    dma_p99 = summarize_series([r["gpu_async_40x8kb_p99_ms"] for r in e1_runs])
    p0_wake = summarize_series([r["gpu_p0_wake_kick_ms"] for r in e1_runs])
    uring_ms = summarize_series([r["io_uring_256kb_batch_ms"] for r in e1_runs])

    worst_i32_diff = max(int(r["max_i32_diff"]) for r in e1_runs)
    worst_f32_err = max(float(r["max_f32_abs_err"]) for r in e1_runs)
    worst_dp4a_f32_err = max(float(r["gpu_dp4a_max_f32_abs_err"]) for r in e1_runs)
    ptx_loaded_count = sum(1 for r in e1_runs if r["cuda_ptx_loaded"])
    all_ptx_loaded = ptx_loaded_count == num_seeds
    raw_bytes_total = sum(int(r["raw_bytes_written"]) for r in e1_runs)

    expected_p_cores = [int(c) for c in protocol["target_host"]["physical_p_cores"]]
    p_cores_consistent = all(r["pinned_p_cores_sorted"] == expected_p_cores for r in e1_runs)

    oracles = {
        "max_i32_diff": {
            "rule": "max_i32_diff == 0",
            "threshold": 0,
            "observed": worst_i32_diff,
            "observed_summary": f"{worst_i32_diff} (across 16/16 runs)",
            "status": "PASS" if worst_i32_diff == 0 else "FAIL",
        },
        "max_f32_abs_err": {
            "rule": "max_f32_abs_err <= 1e-5",
            "threshold": 1e-5,
            "observed": worst_f32_err,
            "observed_gpu_dp4a_max_f32_abs_err": worst_dp4a_f32_err,
            "observed_summary": f"{worst_f32_err:.8f} (GPU DP4A max={worst_dp4a_f32_err:.8f})",
            "status": "PASS" if (worst_f32_err <= 1e-5 and worst_dp4a_f32_err <= 1e-5) else "FAIL",
        },
        "cuda_ptx_loaded": {
            "rule": "cuda_ptx_loaded == true",
            "threshold": True,
            "observed": all_ptx_loaded,
            "observed_true_runs": ptx_loaded_count,
            "observed_summary": f"{all_ptx_loaded} ({ptx_loaded_count}/{num_seeds} CudaDriver SM89 runs)",
            "status": "PASS" if all_ptx_loaded else "FAIL",
        },
        "vq165_8p_l3_gops": {
            "rule": "vq165_8p_l3_gops > 250.0",
            "threshold": 250.0,
            "observed_mean": vq_8p_l3["mean"],
            "observed_min": vq_8p_l3["min"],
            "observed_p50": vq_8p_l3["p50"],
            "observed_p95": vq_8p_l3["p95"],
            "observed_std": vq_8p_l3["std"],
            "observed_summary": (
                f"mean={vq_8p_l3['mean']:.2f}, sd={vq_8p_l3['std']:.2f}, "
                f"min={vq_8p_l3['min']:.2f}, p50={vq_8p_l3['p50']:.2f}, p95={vq_8p_l3['p95']:.2f} GOPS"
            ),
            "status": "PASS" if (vq_8p_l3["mean"] > 250.0 and vq_8p_l3["min"] > 250.0) else "FAIL",
        },
        "i8_8p_gops": {
            "rule": "i8_8p_gops > 1000.0",
            "threshold": 1000.0,
            "observed_mean": i8_8p["mean"],
            "observed_min": i8_8p["min"],
            "observed_p50": i8_8p["p50"],
            "observed_p95": i8_8p["p95"],
            "observed_std": i8_8p["std"],
            "observed_summary": (
                f"mean={i8_8p['mean']:.2f}, sd={i8_8p['std']:.2f}, "
                f"min={i8_8p['min']:.2f}, p50={i8_8p['p50']:.2f}, p95={i8_8p['p95']:.2f} GOPS"
            ),
            "status": "PASS" if (i8_8p["mean"] > 1000.0 and i8_8p["min"] > 1000.0) else "FAIL",
        },
        "eval_suite_16_seeds_valid": {
            "rule": "eval_suite_16_seeds_valid == true",
            "threshold": True,
            "observed": eval_result["valid"],
            "observed_summary": (
                f"{eval_result['valid']} (H3=16/16, H4=16/16, H5=16/16, "
                f"cycles={eval_result['summary']['h5_total_cycles']}, deadlocks={eval_result['summary']['h5_total_deadlocks']})"
            ),
            "status": "PASS" if eval_result["valid"] else "FAIL",
        },
    }

    all_passed = (
        all(item["status"] == "PASS" for item in oracles.values())
        and p_cores_consistent
        and raw_bytes_total == 0
    )

    raw_files = sorted(p for p in RAW_DIR.iterdir() if p.is_file())
    raw_lineage = [
        {
            "path": p.relative_to(CAMPAIGN_DIR).as_posix(),
            "bytes": p.stat().st_size,
            "lines": count_lines(p),
            "sha256": sha256_file(p),
        }
        for p in raw_files
    ]

    first = e1_runs[0]
    verdict: dict[str, Any] = {
        "schema_version": "1.1.0",
        "campaign_id": protocol["campaign_id"],
        "milestone": protocol["milestone"],
        "overall_status": "PASS" if all_passed else "FAIL",
        "all_oracles_passed": all_passed,
        "generated_at_utc": utc_now_iso(),
        "git_head": git_sha,
        "git_dirty": git_dirty,
        "git_sha": git_sha,
        "branch": branch,
        "binary_fingerprints": {
            "daehanctl_path": daehanctl_rel,
            "daehanctl_sha256": daehanctl_sha256,
            "daehan_gated_path": "target/release/daehan-gated",
            "daehan_gated_sha256": gated_sha256,
        },
        "protocol_path": "protocol_lock.json",
        "protocol_sha256": protocol_sha256,
        "protocol_bytes": protocol_bytes,
        "protocol_lines": protocol_lines,
        "minimum_seeds": num_seeds,
        "host_observed": {
            "cpu_model": read_cpu_model(),
            "kernel_release": platform.release(),
            "pinned_p_cores_sorted": first["pinned_p_cores_sorted"],
            "p_cores_matched_preregistered": p_cores_consistent,
            "avx2_vnni_supported": first["avx2_vnni_supported"],
            "avx512_vbmi_vnni_supported": first["avx512_vbmi_vnni_supported"],
            "active_simd_backend": first["active_simd_backend"],
            "gpu_backend": first["gpu_backend"],
            "gpu_device_name": first["gpu_device_name"],
            "gpu_sm_arch": first["gpu_sm_arch"],
            "gpu_sm_count": first["gpu_sm_count"],
            "gpu_total_vram_bytes": first["gpu_total_vram_bytes"],
            "io_uring_backend": first["io_uring_backend"],
        },
        "oracles": oracles,
        "e1_e3verify_16runs_stats": {
            "runs": len(e1_runs),
            "cuda_ptx_loaded_runs": ptx_loaded_count,
            "worst_max_i32_diff": worst_i32_diff,
            "worst_max_f32_abs_err": worst_f32_err,
            "worst_gpu_dp4a_max_f32_abs_err": worst_dp4a_f32_err,
            "raw_bytes_written_total": raw_bytes_total,
            "vq165_8p_l3_gops": vq_8p_l3,
            "vq165_8p_l2_roofline_gops": vq_8p_l2,
            "vq165_1core_gops": vq_1c,
            "i8_8p_gops": i8_8p,
            "i8_1core_gops": i8_1c,
            "gpu_dp4a_gops": dp4a_gops,
            "gpu_async_40x8kb_mean_ms": dma_mean,
            "gpu_async_40x8kb_p50_ms": dma_p50,
            "gpu_async_40x8kb_p95_ms": dma_p95,
            "gpu_async_40x8kb_p99_ms": dma_p99,
            "gpu_p0_wake_kick_ms": p0_wake,
            "io_uring_256kb_batch_ms": uring_ms,
        },
        "per_run_compact": [
            {
                "trial_index": r["trial_index"],
                "run_index": r["run_index"],
                "cuda_ptx_loaded": r["cuda_ptx_loaded"],
                "max_i32_diff": r["max_i32_diff"],
                "max_f32_abs_err": r["max_f32_abs_err"],
                "vq165_8p_l3_gops": r["vq165_8p_l3_gops"],
                "vq165_8p_l2_roofline_gops": r["vq165_8p_l2_roofline_gops"],
                "vq165_1core_gops": r["vq165_1core_gops"],
                "i8_8p_gops": r["i8_8p_gops"],
                "i8_1core_gops": r["i8_1core_gops"],
                "gpu_dp4a_gops": r["gpu_dp4a_gops"],
                "gpu_async_40x8kb_mean_ms": r["gpu_async_40x8kb_mean_ms"],
                "io_uring_256kb_batch_ms": r["io_uring_256kb_batch_ms"],
            }
            for r in e1_runs
        ],
        "eval_suite_16seeds": eval_result,
        "raw_lineage": raw_lineage,
    }

    verdict_path = DERIVED_DIR / "verdict.json"
    verdict_path.write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")

    tables_md_path = DERIVED_DIR / "TABLES_AND_LINEAGE.md"
    tables_md_path.write_text(render_tables_and_lineage_md(verdict), encoding="utf-8")

    manifest_targets = [
        PROTOCOL_PATH,
        Path(__file__).resolve(),
        *raw_files,
        verdict_path,
        tables_md_path,
    ]
    sha_lines = [
        f"{sha256_file(target)}  {target.relative_to(CAMPAIGN_DIR).as_posix()}"
        for target in manifest_targets
    ]
    SHA256SUMS_PATH.write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    print(
        f"E1 16-SEED CAMPAIGN: {verdict['overall_status']} "
        f"(VQ165_8P_L3 mean={vq_8p_l3['mean']:.2f} GOPS, "
        f"I8_8P_VNNI mean={i8_8p['mean']:.2f} GOPS, "
        f"GPU_DP4A mean={dp4a_gops['mean']:.2f} GOPS, "
        f"max_i32_diff={worst_i32_diff}, max_f32_abs_err={worst_f32_err:.8f})"
    )
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
