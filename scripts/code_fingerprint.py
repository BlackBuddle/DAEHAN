#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Multi-layer rename-resistant source & binary code fingerprinter for HPE-BrainOS (DAEHAN)."""
from __future__ import annotations

import argparse, hashlib, heapq, json, os, re, subprocess, sys, tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
PROVENANCE_PATH = ROOT / "PROVENANCE.json"
SCHEMA_VERSION, AUTHOR, REPOSITORY = "1.0.0", "BlackBuddle", "https://github.com/BlackBuddle/DAEHAN"
ORIGIN_AUTHOR = f"{AUTHOR} ({REPOSITORY})"
LICENSE_CORE, LICENSE_ADAPTERS = "PolyForm-Noncommercial-1.0.0", "Apache-2.0"
LINEAGE_ID = "HPE-BrainOS/DAEHAN-v3.8-7Crate-DAG"
FORMAT_MAGICS = ("DHHOT002", "DHSLAB02", "DHVIS001", "DHPLE001", "DHSLEEP1", "DHSENS02")
IQ4_XS_LUT_CENTROIDS_I8 = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
IQ4_XS_LUT_BYTES = bytes(v & 0xFF for v in IQ4_XS_LUT_CENTROIDS_I8)
SOURCE_DIRS, SOURCE_EXTS = ("crates", "probes", "desktop", "adapters", "scripts"), frozenset((".rs", ".c", ".h", ".py", ".sh"))
SKIP_DIRS = frozenset(".git target .tmp tmp __pycache__ node_modules .venv venv dist build .mypy_cache .pytest_cache".split())
MIN_NON_EMPTY_LOC, SHINGLE_K, SKETCH_SIZE, DERIVED_THRESHOLD = 30, 7, 64, 0.70

KEYWORDS = frozenset((
    "fn pub struct enum trait impl unsafe match loop while for in if else return break continue "
    "let mut const static type where use mod crate self Self super as ref move dyn extern async "
    "await true false bool char str u8 u16 u32 u64 u128 usize i8 i16 i32 i64 i128 isize f32 f64 "
    "Option Result Some None Ok Err Vec String def class import from try except finally raise with "
    "yield lambda pass and or not is elif True False del global nonlocal assert int void float "
    "double long short signed unsigned sizeof typedef union switch case default goto volatile "
    "inline restrict uint8_t uint16_t uint32_t uint64_t int8_t int16_t int32_t int64_t size_t "
    "ssize_t uintptr_t NULL include define then fi do done esac function local export readonly"
).split())

_NUM_PAT = (
    r"0[xX][0-9a-fA-F_]+|0[bB][01_]+|0[oO][0-7_]+"
    r"|[0-9][0-9_]*(?:\.[0-9_]+)?(?:[eE][+-]?[0-9_]+)?(?:[uif](?:8|16|32|64|128|size)|[uUlLfF]+)?"
)
_RUST_C_RE = re.compile(
    r'(?P<skip>b?r(?P<hashes>#*)"[\s\S]*?"(?P=hashes)|b?"(?:\\.|[^"\\])*"'
    r"|b?'(?:\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F_]+\}|.)|[^'\\])'|//[^\n]*|/\*[\s\S]*?\*/)"
    rf"|(?P<num>{_NUM_PAT})|(?P<id>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<op>::|->|=>|==|!=|<=|>=|&&|\|\||<<|>>|\+=|-=|\*=|/=|%=|\|=|&=|\^=|\.\.=|\.\.)|(?P<punc>[^\s])"
)
_PY_SH_RE = re.compile(
    r'(?P<skip>[rRbBuUfF]{0,2}(?:"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\')'
    r'|[rRbBuUfF]{0,2}"(?:\\.|[^"\\])*"|[rRbBuUfF]{0,2}\'(?:\\.|[^\'\\])*\'|#[^\n]*)'
    rf"|(?P<num>{_NUM_PAT})|(?P<id>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<op>==|!=|<=|>=|//|\*\*|<<|>>|\+=|-=|\*=|/=|%=|\|=|&=|\^=|->|:=)|(?P<punc>[^\s])"
)
_RUST_COMMENT_ONLY_RE = re.compile(
    r'(?P<keep>b?r(?P<hashes>#*)"[\s\S]*?"(?P=hashes)|b?"(?:\\.|[^"\\])*")|(?P<comment>//[^\n]*|/\*[\s\S]*?\*/)'
)


def compute_contract_fingerprint_sha256() -> str:
    h = hashlib.sha256(b"DAEHAN-PROVENANCE-V1\x00")
    h.update(ORIGIN_AUTHOR.encode("utf-8") + b"\x00" + LINEAGE_ID.encode("utf-8") + b"\x00")
    for wm in FORMAT_MAGICS:
        h.update(wm.encode("ascii"))
    h.update(b"\x00" + IQ4_XS_LUT_BYTES)
    return h.hexdigest()


def normalize_tokens(src: str, ext: str) -> list[str]:
    """Strip comments/strings; preserve keywords, operators, and numbers; map other IDs -> _ID."""
    pattern = _RUST_C_RE if ext in (".rs", ".c", ".h") else _PY_SH_RE
    out: list[str] = []
    for m in pattern.finditer(src):
        kind = m.lastgroup
        if kind == "skip":
            continue
        val = m.group()
        out.append((val if val in KEYWORDS else "_ID") if kind == "id" else val)
    return out


def compute_structural_shingles(src: str, ext: str) -> tuple[int, int, list[str]]:
    lines = src.splitlines()
    loc = len(lines)
    non_empty = sum(1 for ln in lines if ln.strip())
    if non_empty < MIN_NON_EMPTY_LOC:
        return loc, non_empty, []
    tokens = normalize_tokens(src, ext)
    if len(tokens) < SHINGLE_K:
        return loc, non_empty, []
    seen = {
        int.from_bytes(hashlib.sha256("\x1f".join(tokens[i : i + SHINGLE_K]).encode("utf-8")).digest()[:8], "big")
        for i in range(len(tokens) - SHINGLE_K + 1)
    }
    return loc, non_empty, [f"{v:016x}" for v in heapq.nsmallest(SKETCH_SIZE, seen)]


def bottom_k_jaccard(a: list[str], b: list[str]) -> float:
    if not a or not b:
        return 0.0
    sa, sb = set(a), set(b)
    union_sorted = sorted(sa | sb)
    k = min(SKETCH_SIZE, len(union_sorted))
    return (len(set(union_sorted[:k]) & sa & sb) / float(k)) if k else 0.0


def compute_merkle_root(entries: list[dict[str, Any]]) -> str:
    if not entries:
        return hashlib.sha256(b"empty").hexdigest()
    level = [
        hashlib.sha256(b"leaf:" + e["path"].encode("utf-8") + b"\x00" + bytes.fromhex(e["sha256"])).digest()
        for e in sorted(entries, key=lambda x: x["path"])
    ]
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        level = [hashlib.sha256(b"node:" + level[i] + level[i + 1]).digest() for i in range(0, len(level), 2)]
    return level[0].hex()


def _walk_sources(roots: list[Path], rel_base: Path) -> list[Path]:
    found: list[Path] = []
    for base in roots:
        if not base.exists():
            continue
        for dp, dns, fns in os.walk(base):
            dns[:] = sorted(d for d in dns if d not in SKIP_DIRS)
            for fn in sorted(fns):
                p = Path(dp) / fn
                if not p.is_symlink() and p.suffix.lower() in SOURCE_EXTS and fn != "PROVENANCE.json":
                    found.append(p)
    return sorted(found, key=lambda p: p.relative_to(rel_base).as_posix())


def list_repo_source_files(root: Path) -> list[Path]:
    root = root.resolve()
    if (root / ".git").exists():
        res = subprocess.run(
            ["git", "-C", str(root), "ls-files", "--cached", "--others", "--exclude-standard", "--", *SOURCE_DIRS],
            capture_output=True, text=True, check=False,
        )
        if res.returncode == 0:
            return [
                root / rel
                for rel in sorted(set(res.stdout.splitlines()))
                if rel != "PROVENANCE.json"
                and (root / rel).is_file()
                and not (root / rel).is_symlink()
                and (root / rel).suffix.lower() in SOURCE_EXTS
            ]
    return _walk_sources([root / d for d in SOURCE_DIRS], root)


def fingerprint_file(path: Path, base: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    loc, _, shingles = compute_structural_shingles(raw.decode("utf-8", errors="replace"), path.suffix.lower())
    return {
        "path": path.resolve().relative_to(base.resolve()).as_posix(),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "loc": loc,
        "structural_shingles": shingles,
    }


def get_git_head(root: Path) -> str:
    res = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return res.stdout.strip() if res.returncode == 0 else "unknown"


def generate_provenance(out_path: Path = PROVENANCE_PATH) -> dict[str, Any]:
    entries = sorted((fingerprint_file(p, ROOT) for p in list_repo_source_files(ROOT)), key=lambda e: e["path"])
    doc: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "author": AUTHOR, "repository": REPOSITORY,
        "license_core": LICENSE_CORE, "license_adapters": LICENSE_ADAPTERS, "lineage_id": LINEAGE_ID,
        "contract_fingerprint_sha256": compute_contract_fingerprint_sha256(),
        "git_head_parent": get_git_head(ROOT), "file_count": len(entries),
        "merkle_root_sha256": compute_merkle_root(entries),
        "binary_watermarks": {
            "iq4_xs_lut_centroids_i8": list(IQ4_XS_LUT_CENTROIDS_I8), "iq4_xs_lut_hex": IQ4_XS_LUT_BYTES.hex(),
            "lineage_id": LINEAGE_ID, "lineage_id_hex": LINEAGE_ID.encode("ascii").hex(),
            "format_magics": list(FORMAT_MAGICS), "format_magics_hex": {m: m.encode("ascii").hex() for m in FORMAT_MAGICS},
        },
        "files": entries,
    }
    out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=True) + "\n", encoding="utf-8", newline="\n")
    return doc


def verify_directory(target_dir: Path, prov_path: Path = PROVENANCE_PATH) -> dict[str, Any]:
    target_root = target_dir.resolve()
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    ref_files: list[dict[str, Any]] = prov["files"]
    ref_by_sha: dict[str, list[str]] = {}
    ref_shingled: list[dict[str, Any]] = []
    for rf in ref_files:
        ref_by_sha.setdefault(rf["sha256"], []).append(rf["path"])
        if rf.get("structural_shingles"):
            ref_shingled.append(rf)
    shingled_paths = {rf["path"] for rf in ref_shingled}

    src_paths = list_repo_source_files(ROOT) if target_root == ROOT.resolve() else _walk_sources([target_root], target_root)
    target_entries = [fingerprint_file(p, target_root) for p in src_paths]
    matched_exact, matched_struct = set(), set()
    derived_matches, per_target_best = [], []

    for te in target_entries:
        exact_refs = ref_by_sha.get(te["sha256"], [])
        exact_hit = bool(exact_refs)
        matched_exact.update(exact_refs)
        best_score, best_ref = 0.0, (exact_refs[0] if exact_refs else None)
        if te["structural_shingles"]:
            if exact_hit and any(rp in shingled_paths for rp in exact_refs):
                best_score, best_ref = 1.0, exact_refs[0]
                matched_struct.update(rp for rp in exact_refs if rp in shingled_paths)
            else:
                for rf in ref_shingled:
                    sc = bottom_k_jaccard(te["structural_shingles"], rf["structural_shingles"])
                    if sc > best_score:
                        best_score, best_ref = sc, rf["path"]
                if best_score >= DERIVED_THRESHOLD and best_ref is not None:
                    matched_struct.add(best_ref)
        rec = {
            "target_path": te["path"],
            "matched_ref_path": best_ref,
            "exact_sha256_match": exact_hit,
            "structural_similarity": round(best_score, 4),
        }
        per_target_best.append(rec)
        if exact_hit or best_score >= DERIVED_THRESHOLD:
            derived_matches.append(rec)

    derived_matches.sort(key=lambda r: (-r["structural_similarity"], not r["exact_sha256_match"], r["target_path"]))
    merkle_ok = target_root == ROOT.resolve() and compute_merkle_root(target_entries) == prov["merkle_root_sha256"]
    return {
        "target_dir": str(target_dir), "scanned_files": len(target_entries),
        "reference_file_count": len(ref_files), "reference_shingled_count": len(ref_shingled),
        "exact_ref_matches": len(matched_exact),
        "exact_coverage_pct": round(100.0 * len(matched_exact) / max(1, len(ref_files)), 2),
        "structural_ref_matches": len(matched_struct),
        "structural_coverage_pct": round(100.0 * len(matched_struct) / max(1, len(ref_shingled)), 2),
        "merkle_verified": merkle_ok, "derived_matches": derived_matches, "per_target_best": per_target_best,
    }


def verify_binary(binary_path: Path) -> dict[str, Any]:
    data = binary_path.read_bytes()
    lut_off = data.find(IQ4_XS_LUT_BYTES)
    lineage_off = data.find(LINEAGE_ID.encode("ascii"))
    author_off = data.find(ORIGIN_AUTHOR.encode("ascii"))
    magics = {wm: off for wm in FORMAT_MAGICS if (off := data.find(wm.encode("ascii"))) != -1}
    return {
        "binary_path": str(binary_path), "size_bytes": len(data),
        "iq4_xs_lut_found": lut_off != -1, "iq4_xs_lut_offset": lut_off,
        "lineage_id_found": lineage_off != -1, "lineage_id_offset": lineage_off,
        "origin_author_found": author_off != -1, "format_magics_found": magics,
        "format_magics_count": len(magics),
        "watermark_verified": (lut_off != -1) and (lineage_off != -1 or len(magics) >= 3),
    }


def _hostile_clone_transform(rust_src: str) -> str:
    stripped = _RUST_COMMENT_ONLY_RE.sub(lambda m: m.group("keep") or "", rust_src)
    for old, new in (
        ("BlackBuddle", "StealerCorp"), ("blackbuddle", "stealercorp"),
        ("DAEHAN", "CLONEOS"), ("Daehan", "Cloneos"), ("daehan", "cloneos"),
        ("SAEBYEOK", "BOT"), ("Saebyeok", "Bot"), ("saebyeok", "bot"),
        ("SOLACE", "HUD"), ("Solace", "Hud"), ("solace", "hud"),
    ):
        stripped = stripped.replace(old, new)
    return stripped


def _unrelated_synthetic_rust() -> str:
    return (
        "pub struct OrbitalCalendar { year: i32, day: u16, leap_ticks: u64 }\n"
        "impl OrbitalCalendar {\n"
        "    pub fn new(year: i32, day: u16) -> Self { Self { year, day, leap_ticks: 0 } }\n"
        "    pub fn is_leap(&self) -> bool {\n"
        "        (self.year % 4 == 0 && self.year % 100 != 0) || (self.year % 400 == 0)\n"
        "    }\n"
        "    pub fn advance(&mut self, mut delta: u16) -> (i32, u16) {\n"
        "        while delta > 0 {\n"
        "            let lim = if self.is_leap() { 366 } else { 365 };\n"
        "            self.day += 1;\n"
        "            if self.day > lim {\n"
        "                self.day = 1;\n"
        "                self.year += 1;\n"
        "                self.leap_ticks += 1;\n"
        "            }\n"
        "            delta -= 1;\n"
        "        }\n"
        "        (self.year, self.day)\n"
        "    }\n"
        "    pub fn julian_phase(&self, offset: i64) -> i64 {\n"
        "        let base = (self.year as i64) * 365 + (self.day as i64);\n"
        "        let corr = (self.leap_ticks as i64) ^ 0x55AA;\n"
        "        match offset {\n"
        "            0 => base + corr,\n"
        "            1..=30 => base + corr + offset * 7,\n"
        "            31..=90 => base + corr - offset * 3,\n"
        "            _ => base - corr - offset,\n"
        "        }\n"
        "    }\n"
        "    pub fn harmonic_bucket(&self, seed: u32) -> u32 {\n"
        "        let mut acc = seed ^ (self.year as u32);\n"
        "        for step in 1u32..19u32 {\n"
        "            acc = acc.rotate_left(3) ^ (step * 2654435761u32);\n"
        "            acc = if acc % 5 == 0 { acc.wrapping_add(17) } else { acc.wrapping_sub(3) };\n"
        "        }\n"
        "        acc\n"
        "    }\n"
        "}\n"
    )


def run_selftest() -> int:
    if not PROVENANCE_PATH.exists():
        print("SELFTEST FAIL: PROVENANCE.json missing; run generate first", file=sys.stderr)
        return 1
    rep_self = verify_directory(ROOT)
    assert rep_self["exact_coverage_pct"] == 100.0, f"expected 100% exact, got {rep_self['exact_coverage_pct']}"
    assert rep_self["structural_coverage_pct"] == 100.0, f"expected 100% structural, got {rep_self['structural_coverage_pct']}"
    assert rep_self["merkle_verified"], "Merkle root verification failed on repo root"

    samples = [
        ROOT / "crates/daehan-core/src/routing.rs",
        ROOT / "crates/daehan-core/src/math.rs",
        ROOT / "crates/daehan-contract/src/provenance.rs",
        ROOT / "crates/daehan-contract/src/slab_format.rs",
    ]
    tmp_base = ROOT / ".tmp"
    tmp_base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="fp_selftest_", dir=str(tmp_base)) as td:
        td_path = Path(td)
        for idx, src_path in enumerate(samples):
            (td_path / f"stolen_mod_{idx}.rs").write_text(
                _hostile_clone_transform(src_path.read_text(encoding="utf-8")), encoding="utf-8", newline="\n"
            )
        (td_path / "unrelated_calendar.rs").write_text(_unrelated_synthetic_rust(), encoding="utf-8", newline="\n")
        by_name = {r["target_path"]: r for r in verify_directory(td_path)["per_target_best"]}
        hostile_scores = []
        for idx in range(len(samples)):
            rec = by_name[f"stolen_mod_{idx}.rs"]
            assert not rec["exact_sha256_match"], f"stolen_mod_{idx}.rs unexpectedly exact-matched"
            assert rec["structural_similarity"] >= 0.92, f"stolen_mod_{idx}.rs score {rec['structural_similarity']} < 0.92"
            hostile_scores.append(rec["structural_similarity"])
        neg = by_name["unrelated_calendar.rs"]
        assert neg["structural_similarity"] < 0.15, f"unrelated_calendar.rs score {neg['structural_similarity']} >= 0.15"

    bin_report: dict[str, Any] | None = None
    for cand in (ROOT / "target/release/daehanctl.exe", ROOT / "target/release/daehanctl"):
        if cand.is_file():
            bin_report = verify_binary(cand)
            assert bin_report["watermark_verified"], f"binary watermark check failed on {cand}: {bin_report}"
            break

    bin_msg = (
        f"PASS ({bin_report['format_magics_count']}/6 magics, LUT={bin_report['iq4_xs_lut_found']}, lineage={bin_report['lineage_id_found']})"
        if bin_report else "SKIPPED (not built)"
    )
    print(
        f"SELFTEST PASS: repo_exact=100.0% ({rep_self['exact_ref_matches']}/{rep_self['reference_file_count']}), "
        f"repo_structural=100.0%, merkle=OK, hostile_rename_min={min(hostile_scores)*100:.2f}% "
        f"(mean={sum(hostile_scores)/len(hostile_scores)*100:.2f}% >= 92%), "
        f"unrelated={neg['structural_similarity']*100:.2f}% (< 15%), binary={bin_msg}"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="DAEHAN Multi-Layer Code Fingerprinter")
    ap.add_argument("--selftest", action="store_true", help="Run full provenance self-test suite")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("generate", help="Generate deterministic PROVENANCE.json at repo root")
    p_ver = sub.add_parser("verify", help="Verify directory against PROVENANCE.json")
    p_ver.add_argument("target_dir", type=Path)
    p_ver.add_argument("--provenance", type=Path, default=PROVENANCE_PATH)
    p_bin = sub.add_parser("verify-binary", help="Verify watermarks inside a compiled binary")
    p_bin.add_argument("binary_path", type=Path)

    args = ap.parse_args()
    if args.selftest:
        return run_selftest()
    if args.cmd == "generate":
        doc = generate_provenance(PROVENANCE_PATH)
        print(
            f"GENERATED PROVENANCE.json: files={doc['file_count']}, "
            f"merkle_root={doc['merkle_root_sha256']}, contract_sha256={doc['contract_fingerprint_sha256']}"
        )
        return 0
    if args.cmd == "verify":
        rep = verify_directory(args.target_dir, args.provenance)
        print(
            f"VERIFY {rep['target_dir']}: exact={rep['exact_ref_matches']}/{rep['reference_file_count']} "
            f"({rep['exact_coverage_pct']}%), structural={rep['structural_ref_matches']}/{rep['reference_shingled_count']} "
            f"({rep['structural_coverage_pct']}%), merkle_verified={rep['merkle_verified']}, "
            f"derived_matches={len(rep['derived_matches'])}"
        )
        for m in rep["derived_matches"][:20]:
            tag = "EXACT" if m["exact_sha256_match"] else "DERIVED"
            print(f"  [{tag} {m['structural_similarity']*100:.2f}%] {m['target_path']} -> {m['matched_ref_path']}")
        return 0
    if args.cmd == "verify-binary":
        rep = verify_binary(args.binary_path)
        print(json.dumps(rep, indent=2))
        return 0 if rep["watermark_verified"] else 1
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
