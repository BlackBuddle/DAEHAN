# SPDX-License-Identifier: Apache-2.0
"""Pytest path bootstrap so saebyeok-edge tests run from any working directory."""
from __future__ import annotations

from pathlib import Path
import sys

_TESTS_DIR = str(Path(__file__).resolve().parent)
_PKG_ROOT = str(Path(__file__).resolve().parent.parent)
for _entry in (_PKG_ROOT, _TESTS_DIR):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)
