#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Deterministic bridge emitting canonical /evidence-forge raw JSONL from tf_20261214_brain_os_v31."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TF_DIR = ROOT / "experiments" / "tf_20261214_brain_os_v31"
EF_DIR = ROOT / "experiments" / "ef_20261214_brain_os_v31"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_state() -> tuple[str, bool]:
    head = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return head, bool(status)


def main() -> int:
    per_seed_path = TF_DIR / "per_seed_arms.jsonl"
    tf_results_path = TF_DIR / "results.json"
    lock_path = EF_DIR / "protocol_lock.json"

    tf_results_sha = _sha256_file(tf_results_path)
    per_seed_sha = _sha256_file(per_seed_path)
    lock_data = json.loads(lock_path.read_text(encoding="utf-8"))
    assert lock_data.get("locked") is True, "protocol_lock.json must be locked before emitting raw records"

    git_sha, dirty_flag = _git_state()
    now_iso = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    assert now_iso >= lock_data["locked_at"], f"Timestamp {now_iso} predates locked_at {lock_data['locked_at']}"

    raw_dir = EF_DIR / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = raw_dir / "daehan_4070s_11arms.jsonl"

    emitted = 0
    lines: list[str] = []
    for raw_line in per_seed_path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        rec = json.loads(raw_line)
        if rec["profile_id"] != "Profile-Target-daehan-4070s":
            continue
        seed = int(rec["seed"])
        arm_id = str(rec["arm_id"])
        split_hash = hashlib.sha256(f"daehan-4070s-v31-eval-seed-{seed:02d}".encode("utf-8")).hexdigest()[:16]
        canonical = {
            "run_id": f"tf_v31_{arm_id}_s{seed:02d}",
            "arm_id": arm_id,
            "task_id": "daehan_4070s_hybrid_desktop_trace",
            "seed": seed,
            "stage": "sim",
            "metrics": {
                "q_etpot_ms": float(rec["q_etpot_ms"]),
                "raw_tpot_ms": float(rec["raw_tpot_ms"]),
                "p99_step_ms": float(rec["p99_step_ms"]),
                "kv_recall_mean": float(rec["kv_recall_mean"]),
                "cold_ram_gb": float(rec["cold_ram_gb"]),
                "daily_nvme_gb": float(rec["daily_nvme_gb"]),
                "ssd_life_years": float(rec["ssd_life_years"]),
                "avg_idle_watts": float(rec["avg_idle_watts"]),
                "vram_oom_events": int(rec["vram_oom_events"]),
            },
            "trial_success": int(rec["vram_oom_events"]) == 0,
            "estop": False,
            "intervention": False,
            "budget": {
                "compute_units": 1.0,
                "tuning_trials": 1,
                "vram_usable_gib": 10.8,
                "dram_usable_gib": 28.0,
            },
            "split_hashes": {
                "eval": split_hash,
                "tf_results_sha256": tf_results_sha,
                "tf_per_seed_sha256": per_seed_sha,
            },
            "git_sha": git_sha,
            "dirty_flag": dirty_flag,
            "timestamp": now_iso,
        }
        lines.append(json.dumps(canonical))
        emitted += 1

    assert emitted == 11 * 16, f"Expected 176 canonical records (11 arms * 16 seeds), got {emitted}"
    out_jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "OK",
                "emitted_records": emitted,
                "out_jsonl": str(out_jsonl),
                "raw_sha256": _sha256_file(out_jsonl),
                "tf_results_sha256": tf_results_sha,
                "lock_sha256": lock_data["lock_sha256"],
                "locked_at": lock_data["locked_at"],
                "timestamp": now_iso,
                "git_sha": git_sha,
                "dirty_flag": dirty_flag,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
