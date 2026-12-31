<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
<!-- Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN) -->
# Qwen4-35B-A3B Model Profiles & Instant Restore Guide

This document records the two production native `Qwen/Qwen4-35B-A3B` (`40L x 256E + 20.5B PLE + 1L MTP + 27L ViT`) profiles supported by HPE-BrainOS (`DAEHAN`), their exact artifact byte fingerprints, rebuild recipes, and zero-copy symlink switching procedure.

Let `<MODELS_ROOT>` denote your local model root (for example `$HOME/models`), and `<MODELS_ROOT>/daehan-runtime-qwen4` denote the active runtime directory.

> **IMPORTANT**: `<MODELS_ROOT>/daehan-runtime-qwen4/model.daehan-sleep` (`16,777,216 B`) is a persistent regular file (`DHSLEEP1` sleep bank). NEVER overwrite or replace it with a symlink when switching profiles.

---

## 1. Profile Comparison (Verified `E3` on `RTX 4070 SUPER 12 GiB` + `31 GiB DDR4`)

| Metric | `IQ4XS_FIXED` (Default Active) | `VQFF k=2` (Preserved Native Original) |
|---|---|---|
| Directory | `<MODELS_ROOT>/Qwen4-35B-A3B-iq4xs` | `<MODELS_ROOT>/Qwen4-35B-A3B-daehan` |
| Quantization | `I8` Trunk + `4.25b IQ4_XS` Experts + `NF4` PLE | `I8` Trunk + `6.032b VQFF k=2` Experts + `NF4` PLE |
| Footprint | `31.7 GB` | `38.9 GB` |
| 8-Workload Mean Throughput | **`51.97 tok/s`** | `47.55 tok/s` (`50.9 tok/s` warm) |
| Perplexity (`PPL`) / `KLD` | **`11.07`** (`-1.57%`) / `0.0708` (PASS) | `11.25` (baseline) |
| Peak Process RSS | **`17.7 GiB`** (`-5.8 GiB`) | `23.5 GiB` |
| Major Page Faults (`majflt`) | **`0`** | `2,322` |

---

## 2. Exact Artifact Byte Fingerprints

| Artifact File | `IQ4XS_FIXED` (`4.25b IQ4_XS`) | `VQFF k=2` (`6.032b VQFF`) |
|---|---:|---:|
| `config.json` | `3,831` | `3,831` |
| `model_arch.json` | `1,272` | `1,272` |
| `model.daehan-hot` | `3,436,884,608` | `3,436,884,608` |
| `model.daehan-mtp-hot` | `55,381,568` | `55,381,568` |
| `model.daehan-mtp-slab` | `432,013,312` | `610,271,232` |
| `model.daehan-ple` | `10,922,921,984` | `10,922,921,984` |
| `model.daehan-slab` | `17,198,743,552` | `24,329,060,352` |
| `model.daehan-vis` | `456,892,160` | `456,892,160` |
| `tokenizer_config.json` | `7,334` | `7,334` |
| `tokenizer.json` | `13,305,274` | `13,305,274` |

---

## 3. Deterministic Rebuild Recipes

### Build `IQ4XS_FIXED` (`4.25b IQ4_XS` Experts + `I8` Trunk)
```bash
daehanctl import \
  --input "<MODELS_ROOT>/Qwen4-35B-A3B" \
  --output "<MODELS_ROOT>/Qwen4-35B-A3B-iq4xs" \
  --weight-quant iq4_xs \
  --trunk-quant i8 \
  --ple-quant nf4
```

### Rebuild `VQFF k=2` (`6.032b VQFF` Original)
Omitting `--weight-quant` selects the native `VQFF k=2` (`6.032 bpw`) default. Passing `--reuse-slab-ple-from` hardlinks the verified `DHPLE001` and `DHVIS001` artifacts from `Qwen4-35B-A3B-iq4xs` without recomputation:
```bash
daehanctl import \
  --input "<MODELS_ROOT>/Qwen4-35B-A3B" \
  --output "<MODELS_ROOT>/Qwen4-35B-A3B-daehan" \
  --trunk-quant i8 \
  --ple-quant nf4 \
  --reuse-slab-ple-from "<MODELS_ROOT>/Qwen4-35B-A3B-iq4xs"
```

---

## 4. Instant `< 0.1 s` Symlink Switch

When both `Qwen4-35B-A3B-iq4xs` and `Qwen4-35B-A3B-daehan` reside under `<MODELS_ROOT>`, switch profiles atomically without touching `model.daehan-sleep`:

```bash
MODELS_ROOT="${MODELS_ROOT:-$HOME/models}"
# Choose either Qwen4-35B-A3B-iq4xs or Qwen4-35B-A3B-daehan:
TARGET="$MODELS_ROOT/Qwen4-35B-A3B-iq4xs"
RUNTIME="$MODELS_ROOT/daehan-runtime-qwen4"

for f in config.json model_arch.json model.daehan-hot model.daehan-mtp-hot \
         model.daehan-mtp-slab model.daehan-ple model.daehan-slab \
         model.daehan-vis tokenizer_config.json tokenizer.json; do
  ln -sfn "$TARGET/$f" "$RUNTIME/$f"
done

# Guard: model.daehan-sleep must remain a regular file, never a symlink
test -f "$RUNTIME/model.daehan-sleep" && test ! -L "$RUNTIME/model.daehan-sleep"

systemctl --user restart daehand.service daehan-openai.service
```
