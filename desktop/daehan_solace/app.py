# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Public facade for DAEHAN Solace (撫民) controller, GTK4 stylesheet, and GUI runner.

CRITICAL ISOLATION INVARIANT:
- Unidirectional module graph: `app.py -> {controller, gtk_theme, gtk_window}` (0 cycles).
- NEVER imports `Gtk 3.0` (`Gtk 4.0` lives exclusively in `gtk_theme.py` & `gtk_window.py`).
- NEVER exports or relies on `GTK_THEME`.
"""
from __future__ import annotations

from .controller import ActivityLogEntry, SolaceAppController
from .gtk_theme import NAJEON_GTK4_CSS, validate_gtk4_css
from .gtk_window import DaehanSolaceWindow, run_gtk4_app

__all__ = [
    "ActivityLogEntry",
    "DaehanSolaceWindow",
    "NAJEON_GTK4_CSS",
    "SolaceAppController",
    "run_gtk4_app",
    "validate_gtk4_css",
]
