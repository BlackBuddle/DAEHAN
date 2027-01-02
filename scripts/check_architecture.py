#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Structural boundary, 8-crate 4-layer DAG, triple unsafe quarantine (5/8 forbid unsafe),
DHSLAB02 single-format, dual L3 zero-net air-gap, zero-shell, and hygiene gate for HPE-BrainOS (DAEHAN).
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_UNSAFE_CRATES = [
    "daehan-contract",
    "daehan-core",
    "daehan-gate",
    "daehand",
    "daehanctl",
]

ALLOWED_UNSAFE_FILES = {
    "crates/daehan-slab/src/aligned_arena.rs",
    "crates/daehan-slab/src/simd_avx2.rs",
    "crates/daehan-slab/src/simd_avx512.rs",
    "crates/daehan-slab/tests/zero_alloc_hotloop.rs",
    "crates/daehan-cortex-gpu/src/cuda_driver_ffi.rs",
    "crates/daehan-comp/src/drm_egl_ffi.rs",
}

CURRENT_RELEASE_VERSION = "v4.2"
# Pre-release v5.0 crate(s) already enforced in the 8-crate DAG while docs/ARCHITECTURE.md
# stays synchronized to v4.2 until Wave 4 release hygiene promotion.
PRE_RELEASE_DOC_DEFER: set[str] = {"daehan-comp"}

EXPECTED_WORKSPACE_CRATES = [
    "daehan-contract",
    "daehan-core",
    "daehan-slab",
    "daehan-cortex-gpu",
    "daehan-gate",
    "daehan-comp",
    "daehand",
    "daehanctl",
]

# Strict 4-Layer Unidirectional 8-Crate Port-Adapter DAG (`daehan-comp` at Layer 3 parallel to `daehand`)
ALLOWED_CRATE_DEPS: dict[str, set[str]] = {
    "daehan-contract": set(),
    "daehan-core": {"daehan-contract"},
    "daehan-slab": {"daehan-contract", "daehan-core"},
    "daehan-cortex-gpu": {"daehan-contract", "daehan-core"},
    "daehan-gate": {"daehan-contract", "daehan-core"},
    "daehan-comp": {"daehan-contract", "daehan-core"},
    "daehand": {
        "daehan-contract",
        "daehan-core",
        "daehan-slab",
        "daehan-cortex-gpu",
        "daehan-gate",
    },
    "daehanctl": {
        "daehan-contract",
        "daehan-core",
        "daehan-slab",
        "daehan-cortex-gpu",
        "daehan-gate",
        "daehan-comp",
        "daehand",
    },
}

PURE_CORE_CRATES = ("daehan-contract", "daehan-core")
BANNED_CORE_IO_PATTERNS = [
    re.compile(r"\bstd::(?:fs|net|process)\b"),
    re.compile(r"\bstd::os::"),
    re.compile(r'\bextern\s+"C"'),
]

RETIRED_FORMAT_PATTERN = re.compile(r"DHSLAB01")

LEAK_PATTERNS = [
    re.compile(r"AGPL", re.IGNORECASE),
    re.compile(r"C:\\Users\\[A-Za-z0-9_.-]+\\"),
]

BANNED_SHELL_PATTERNS = [
    re.compile(r'Command::new\(\s*"(?:sh|bash|zsh|dash|cmd|powershell|pwsh)"'),
    re.compile(r"std::process::Command::new\(\s*\"/bin/sh\""),
    re.compile(r"libc::system\s*\("),
]

BANNED_DAEHAND_NET_PATTERNS = [
    re.compile(r"\bstd::net\b"),
]

BANNED_PROD_HOST_LITERALS = [
    ("hardcoded /home/<user>/", re.compile(r"/home/[a-z0-9_-]{3,}/")),
    ("hardcoded /dev/nvme<N>n<M>p<P>", re.compile(r"/dev/nvme\d+n\d+p\d+")),
    (r"\u{AC00}", re.compile(r"\\u\{AC00\}", re.IGNORECASE)),
]

BANNED_PTX_ISA_PATTERNS = [
    (
        "invalid PTX atom.{global,shared}.add.s64 (PTX ISA requires .u64 for 64-bit atom.add)",
        re.compile(r"\batom\.(?:global|shared)\.add\.s64\b"),
    ),
]


def _check_crate_deps() -> list[str]:
    errs: list[str] = []
    root_toml = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
    for crate in EXPECTED_WORKSPACE_CRATES:
        if f'"crates/{crate}"' not in root_toml:
            errs.append(f"Workspace Cargo.toml missing member 'crates/{crate}'")

    for crate, allowed in ALLOWED_CRATE_DEPS.items():
        cargo_toml = ROOT / "crates" / crate / "Cargo.toml"
        if not cargo_toml.exists():
            errs.append(f"Missing Cargo.toml for crate '{crate}'")
            continue
        text = cargo_toml.read_text(encoding="utf-8")
        if re.search(r"-lcuda\b", text):
            errs.append(f"Hard -lcuda link flag forbidden in {crate}/Cargo.toml")
        in_deps = False
        for raw in text.splitlines():
            line = raw.strip()
            if line.startswith("["):
                in_deps = line in ("[dependencies]", "[build-dependencies]")
                continue
            if in_deps and "=" in line and not line.startswith("#"):
                dep = line.split("=", 1)[0].strip()
                if dep not in allowed:
                    errs.append(f"DAG violation in {crate}: unexpected dependency '{dep}'")
    return errs


BANNED_PURE_CORE_APP_FILES = ("solace.rs", "pointer_motion.rs")


def _check_pure_core_and_single_format() -> list[str]:
    errs: list[str] = []
    for crate in PURE_CORE_CRATES:
        crate_dir = ROOT / "crates" / crate / "src"
        if not crate_dir.exists():
            continue
        for rs in crate_dir.rglob("*.rs"):
            rel = rs.relative_to(ROOT).as_posix()
            if rs.name in BANNED_PURE_CORE_APP_FILES:
                errs.append(
                    f"L4 app-domain file '{rs.name}' forbidden in pure core crate {crate}: {rel}"
                )
            txt = rs.read_text(encoding="utf-8")
            for pat in BANNED_CORE_IO_PATTERNS:
                if pat.search(txt):
                    errs.append(f"OS/FFI import '{pat.pattern}' forbidden in pure core file {rel}")

    for rs in (ROOT / "crates").rglob("*.rs"):
        rel = rs.relative_to(ROOT).as_posix()
        non_comment = "\n".join(
            line for line in rs.read_text(encoding="utf-8").splitlines()
            if not line.lstrip().startswith("//")
        )
        if RETIRED_FORMAT_PATTERN.search(non_comment):
            errs.append(f"Retired DHSLAB01 legacy format token found in {rel}")
    return errs


UNSAFE_TOKEN_PATTERN = re.compile(
    r"\bunsafe\s*(?:\{|fn\b|impl\b|trait\b|extern\b)|allow\s*\(\s*unsafe_code\s*\)"
)


def _strip_comments_and_strings(rust_src: str) -> str:
    lines = []
    for raw in rust_src.splitlines():
        if raw.lstrip().startswith("//"):
            continue
        no_line_comment = raw.split("//", 1)[0]
        no_strings = re.sub(r'"(?:\\.|[^"\\])*"', '""', no_line_comment)
        lines.append(no_strings)
    return "\n".join(lines)


def _check_unsafe_boundaries() -> list[str]:
    errs: list[str] = []
    for crate in FORBIDDEN_UNSAFE_CRATES:
        lib_rs = ROOT / "crates" / crate / "src" / "lib.rs"
        main_rs = ROOT / "crates" / crate / "src" / "main.rs"
        target = lib_rs if lib_rs.exists() else main_rs
        if not target.exists():
            errs.append(f"Missing crate root in {crate}")
            continue
        first_lines = "\n".join(target.read_text(encoding="utf-8").splitlines()[:5])
        if "#![forbid(unsafe_code)]" not in first_lines:
            errs.append(f"Missing #![forbid(unsafe_code)] at top of {target.relative_to(ROOT)}")

    for quarantine_crate in ("daehan-slab", "daehan-cortex-gpu", "daehan-comp"):
        lib_rs = ROOT / "crates" / quarantine_crate / "src" / "lib.rs"
        if not lib_rs.exists():
            errs.append(f"Missing crate root crates/{quarantine_crate}/src/lib.rs")
        else:
            first_lines = "\n".join(lib_rs.read_text(encoding="utf-8").splitlines()[:5])
            if "#![deny(unsafe_code)]" not in first_lines:
                errs.append(f"Missing #![deny(unsafe_code)] at top of crates/{quarantine_crate}/src/lib.rs")

    for rs in (ROOT / "crates").rglob("*.rs"):
        rel = rs.relative_to(ROOT).as_posix()
        sanitized = _strip_comments_and_strings(rs.read_text(encoding="utf-8"))
        if UNSAFE_TOKEN_PATTERN.search(sanitized):
            if rel not in ALLOWED_UNSAFE_FILES:
                errs.append(f"Unquarantined unsafe usage in {rel}")
    return errs


def _check_zero_shell_and_leaks() -> list[str]:
    errs: list[str] = []
    for rs in (ROOT / "crates").rglob("*.rs"):
        rel = rs.relative_to(ROOT).as_posix()
        if "/tests/" in rel:
            continue
        txt = rs.read_text(encoding="utf-8")
        for pat in BANNED_SHELL_PATTERNS:
            if pat.search(txt):
                errs.append(f"Banned shell execution pattern in {rel}: {pat.pattern}")

    res = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "--cached", "--others", "--exclude-standard"],
        capture_output=True,
        text=True,
        check=True,
    )
    for rel in res.stdout.splitlines():
        p = ROOT / rel
        if not p.is_file() or p.suffix.lower() == ".pdf":
            continue
        if rel == "scripts/check_architecture.py":
            continue
        try:
            content = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for pat in LEAK_PATTERNS:
            if pat.search(content):
                errs.append(f"Leak/license pattern '{pat.pattern}' matched in {rel}")
    return errs


def _check_doc_drift() -> list[str]:
    errs: list[str] = []
    arch_path = ROOT / "docs" / "ARCHITECTURE.md"
    if not arch_path.exists():
        errs.append("doc-drift: missing docs/ARCHITECTURE.md")
    else:
        arch = arch_path.read_text(encoding="utf-8")
        arch_head_10 = "\n".join(arch.splitlines()[:10])
        if CURRENT_RELEASE_VERSION not in arch_head_10:
            errs.append(
                f"doc-drift: docs/ARCHITECTURE.md first 10 lines missing '{CURRENT_RELEASE_VERSION}'"
            )
        for crate in EXPECTED_WORKSPACE_CRATES:
            if CURRENT_RELEASE_VERSION == "v4.2" and crate in PRE_RELEASE_DOC_DEFER:
                continue
            if crate not in arch:
                errs.append(f"doc-drift: crate '{crate}' missing from docs/ARCHITECTURE.md")
    for crate in EXPECTED_WORKSPACE_CRATES:
        if not (ROOT / "crates" / crate / "Cargo.toml").exists():
            errs.append(f"Missing crate Cargo.toml for '{crate}'")

    readme_path = ROOT / "README.md"
    if not readme_path.exists():
        errs.append("doc-drift: missing README.md")
    else:
        readme_lines = readme_path.read_text(encoding="utf-8").splitlines()
        readme_head_20 = "\n".join(readme_lines[:20])
        readme_tail_15 = "\n".join(readme_lines[-15:])
        if CURRENT_RELEASE_VERSION not in readme_head_20:
            errs.append(
                f"doc-drift: README.md first 20 lines missing '{CURRENT_RELEASE_VERSION}'"
            )
        if CURRENT_RELEASE_VERSION not in readme_tail_15:
            errs.append(
                f"doc-drift: README.md last 15 lines missing '{CURRENT_RELEASE_VERSION}'"
            )

    roadmap_path = ROOT / "docs" / "ROADMAP-v4-v5.md"
    if not roadmap_path.exists():
        errs.append("doc-drift: missing docs/ROADMAP-v4-v5.md")
    else:
        roadmap = roadmap_path.read_text(encoding="utf-8")
        if CURRENT_RELEASE_VERSION not in roadmap:
            errs.append(
                f"doc-drift: docs/ROADMAP-v4-v5.md missing '{CURRENT_RELEASE_VERSION}'"
            )

    invariants_path = ROOT / "docs" / "INVARIANTS.md"
    if not invariants_path.exists():
        errs.append("Missing docs/INVARIANTS.md")
    else:
        invariants_lines = len(invariants_path.read_text(encoding="utf-8").splitlines())
        if invariants_lines > 80:
            errs.append(f"docs/INVARIANTS.md exceeds 80-line contract ceiling ({invariants_lines} > 80)")
    return errs


def _strip_cfg_test_blocks(rust_src: str) -> str:
    """Return non-comment Rust lines excluding `#[cfg(test)]` items/modules."""
    out: list[str] = []
    lines = rust_src.splitlines()
    i = 0
    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()
        if stripped.startswith("//"):
            i += 1
            continue
        if stripped.startswith("#[cfg(test)]"):
            i += 1
            brace_depth = 0
            seen_brace = False
            while i < len(lines):
                cur = lines[i].split("//", 1)[0]
                if "{" in cur:
                    seen_brace = True
                brace_depth += cur.count("{") - cur.count("}")
                i += 1
                if seen_brace and brace_depth <= 0:
                    break
                if not seen_brace and cur.strip().endswith(";"):
                    break
            continue
        out.append(raw.split("//", 1)[0])
        i += 1
    return "\n".join(out)


def _check_v34_airgap_and_prod_hygiene() -> list[str]:
    errs: list[str] = []
    for airgapped_crate in ("daehand", "daehan-comp"):
        crate_src = ROOT / "crates" / airgapped_crate / "src"
        if crate_src.exists():
            for rs in crate_src.rglob("*.rs"):
                rel = rs.relative_to(ROOT).as_posix()
                prod_src = _strip_cfg_test_blocks(rs.read_text(encoding="utf-8"))
                for pat in BANNED_DAEHAND_NET_PATTERNS:
                    if pat.search(prod_src):
                        errs.append(f"Air-gap violation: '{pat.pattern}' forbidden in {rel}")

    for crate_src in (ROOT / "crates").glob("*/src"):
        for rs in crate_src.rglob("*.rs"):
            rel = rs.relative_to(ROOT).as_posix()
            if rs.name == "tests.rs":
                continue
            prod_src = _strip_cfg_test_blocks(rs.read_text(encoding="utf-8"))
            for label, pat in BANNED_PROD_HOST_LITERALS:
                if pat.search(prod_src):
                    errs.append(f"Banned production literal '{label}' found in {rel}")

    deploy_sh = ROOT / "scripts" / "deploy_ubuntu.sh"
    if deploy_sh.exists():
        deploy_txt = deploy_sh.read_text(encoding="utf-8")
        for label, pat in BANNED_PROD_HOST_LITERALS:
            if pat.search(deploy_txt):
                errs.append(
                    f"Banned hardcoded literal '{label}' found in scripts/deploy_ubuntu.sh"
                )
    return errs


def _strip_rust_comments_preserve_strings(rust_src: str) -> str:
    """Strip Rust `//` and nested `/* ... */` comments while preserving string literals and newlines."""
    out: list[str] = []
    i = 0
    n = len(rust_src)
    while i < n:
        ch = rust_src[i]
        nxt = rust_src[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and rust_src[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if i + 1 < n and rust_src[i] == "/" and rust_src[i + 1] == "*":
                    depth += 1
                    i += 2
                elif i + 1 < n and rust_src[i] == "*" and rust_src[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    if rust_src[i] == "\n":
                        out.append("\n")
                    i += 1
            continue
        if ch == "r" and (i == 0 or not (rust_src[i - 1].isalnum() or rust_src[i - 1] == "_") or (rust_src[i - 1] == "b" and (i == 1 or not (rust_src[i - 2].isalnum() or rust_src[i - 2] == "_")))):
            j = i + 1
            while j < n and rust_src[j] == "#":
                j += 1
            if j < n and rust_src[j] == '"':
                hashes = j - (i + 1)
                closing = '"' + ("#" * hashes)
                end = rust_src.find(closing, j + 1)
                if end == -1:
                    out.append(rust_src[i:])
                    break
                end_pos = end + len(closing)
                out.append(rust_src[i:end_pos])
                i = end_pos
                continue
        if ch == "'" and i + 2 < n:
            if rust_src[i + 1] != "\\" and rust_src[i + 1] != "'" and rust_src[i + 2] == "'":
                out.append(rust_src[i : i + 3])
                i += 3
                continue
            if rust_src[i + 1] == "\\":
                end = rust_src.find("'", i + 2)
                if end != -1 and end - i <= 12 and "\n" not in rust_src[i:end]:
                    out.append(rust_src[i : end + 1])
                    i = end + 1
                    continue
        if ch == '"':
            start = i
            i += 1
            while i < n:
                if rust_src[i] == "\\":
                    i += 2
                    continue
                if rust_src[i] == '"':
                    i += 1
                    break
                i += 1
            out.append(rust_src[start:i])
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _check_ptx_isa_guards() -> list[str]:
    errs: list[str] = []
    gpu_src = ROOT / "crates" / "daehan-cortex-gpu" / "src"
    if not gpu_src.exists():
        return errs
    for rs in sorted(gpu_src.rglob("*.rs")):
        rel = rs.relative_to(ROOT).as_posix()
        no_comments = _strip_rust_comments_preserve_strings(rs.read_text(encoding="utf-8"))
        for lineno, line in enumerate(no_comments.splitlines(), start=1):
            for label, pat in BANNED_PTX_ISA_PATTERNS:
                if pat.search(line):
                    errs.append(f"PTX ISA violation ({label}) in {rel}:{lineno}")
    return errs


def main() -> int:
    errors: list[str] = []
    errors.extend(_check_crate_deps())
    errors.extend(_check_pure_core_and_single_format())
    errors.extend(_check_unsafe_boundaries())
    errors.extend(_check_zero_shell_and_leaks())
    errors.extend(_check_v34_airgap_and_prod_hygiene())
    errors.extend(_check_ptx_isa_guards())
    errors.extend(_check_doc_drift())
    if errors:
        print("ARCHITECTURE CHECK: FAIL")
        for err in errors:
            print(f"  - {err}")
        return 1
    print(
        "ARCHITECTURE CHECK: PASS "
        "(8-crate 4-layer DAG, 5/8 forbid unsafe + triple quarantine, 0 DHSLAB01, 0 shell, 0 daehand/daehan-comp std::net, 0 prod host/Hangul literals, 0 banned PTX ISA, 0 leaks, 0 doc-drift)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
