# SPDX-License-Identifier: Apache-2.0
"""Pytest path bootstrap so saebyeok-ai-gate tests run from any working directory."""
from __future__ import annotations

from pathlib import Path
import sys

_PKG_ROOT = str(Path(__file__).resolve().parent.parent)
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)
