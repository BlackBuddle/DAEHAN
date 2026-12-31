#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Canonical probe entrypoint wrapper forwarding to probe_brain_os_v31."""
from __future__ import annotations

from probe_brain_os_v31 import get_invariants, main, run_probe

__all__ = ["get_invariants", "main", "run_probe"]

if __name__ == "__main__":
    raise SystemExit(main())
