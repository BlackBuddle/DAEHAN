# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""L4-Adapter: Direct D-Bus AT-SPI2 semantic actuation with 0.5 s modal-dialog deadline,
`_bus = None` timeout reset, `/proc` Chrome accessibility hint probe, and optional
`tesseract` TSV (`conf >= 25`) zero-element OCR fallback.
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, Callable, Protocol

from .models import ElementRef, SOLACE_MAX_ELEMENTS, SOLACE_MAX_LABEL_CHARS

ATSPI_DEADLINE_SEC: float = 0.5
CHROME_A11Y_HINT: str = "CHROME_A11Y_HINT"
OCR_MIN_CONFIDENCE: int = 25


class AtspiDbusTransport(Protocol):
    def enable_a11y_status(self, timeout_sec: float) -> bool: ...
    def do_action(self, service: str, path: str, action_index: int, timeout_sec: float) -> bool: ...
    def set_text_contents(self, service: str, path: str, text: str, timeout_sec: float) -> bool: ...
    def set_current_value(self, service: str, path: str, value: float, timeout_sec: float) -> bool: ...
    def close(self) -> None: ...


class _GioAtspiTransport:
    """Lazy Gio.DBusConnection transport targeting AT-SPI2 accessibility bus."""

    def __init__(self) -> None:
        import importlib
        gi = importlib.import_module("gi")
        gi.require_version("Gio", "2.0")
        gi_repo = importlib.import_module("gi.repository")
        Gio = gi_repo.Gio
        GLib = gi_repo.GLib

        self._Gio = Gio
        self._GLib = GLib
        self._session = Gio.bus_get_sync(Gio.BusType.SESSION, None)
        addr_var = self._session.call_sync(
            "org.a11y.Bus", "/org/a11y/bus", "org.a11y.Bus", "GetAddress",
            None, GLib.VariantType.new("(s)"), Gio.DBusCallFlags.NONE, int(ATSPI_DEADLINE_SEC * 1000), None,
        )
        a11y_addr = str(addr_var.unpack()[0])
        self._a11y = Gio.DBusConnection.new_for_address_sync(
            a11y_addr,
            Gio.DBusConnectionFlags.AUTHENTICATION_CLIENT | Gio.DBusConnectionFlags.MESSAGE_BUS_CONNECTION,
            None, None,
        )

    def _timeout_ms(self, timeout_sec: float) -> int:
        return max(50, int(float(timeout_sec) * 1000.0))

    def enable_a11y_status(self, timeout_sec: float) -> bool:
        _ = self._session.call_sync(
            "org.a11y.Bus", "/org/a11y/bus", "org.freedesktop.DBus.Properties", "Set",
            self._GLib.Variant("(ssv)", ("org.a11y.Status", "IsEnabled", self._GLib.Variant("b", True))),
            None, self._Gio.DBusCallFlags.NONE, self._timeout_ms(timeout_sec), None,
        )
        return True

    def do_action(self, service: str, path: str, action_index: int, timeout_sec: float) -> bool:
        res = self._a11y.call_sync(
            service, path, "org.a11y.atspi.Action", "DoAction",
            self._GLib.Variant("(i)", (int(action_index),)),
            None, self._Gio.DBusCallFlags.NONE, self._timeout_ms(timeout_sec), None,
        )
        return bool(res.unpack()[0]) if res is not None else True

    def set_text_contents(self, service: str, path: str, text: str, timeout_sec: float) -> bool:
        res = self._a11y.call_sync(
            service, path, "org.a11y.atspi.EditableText", "SetTextContents",
            self._GLib.Variant("(s)", (text,)),
            None, self._Gio.DBusCallFlags.NONE, self._timeout_ms(timeout_sec), None,
        )
        return bool(res.unpack()[0]) if res is not None else True

    def set_current_value(self, service: str, path: str, value: float, timeout_sec: float) -> bool:
        _ = self._a11y.call_sync(
            service, path, "org.freedesktop.DBus.Properties", "Set",
            self._GLib.Variant("(ssv)", ("org.a11y.atspi.Value", "CurrentValue", self._GLib.Variant("d", float(value)))),
            None, self._Gio.DBusCallFlags.NONE, self._timeout_ms(timeout_sec), None,
        )
        return True

    def close(self) -> None:
        try:
            self._a11y.close_sync(None)
        except Exception as exc:
            logging.getLogger(__name__).debug("AT-SPI transport close ignored: %s", exc)


@dataclass(frozen=True)
class SemanticActionResult:
    ok: bool
    timed_out: bool = False
    bus_reset: bool = False
    error: str | None = None


class AtspiDbusActuator:
    """Direct D-Bus AT-SPI2 actuator enforcing 0.5 s modal-dialog deadline & `_bus = None` reset."""

    def __init__(
        self,
        *,
        deadline_sec: float = ATSPI_DEADLINE_SEC,
        bus_factory: Callable[[], AtspiDbusTransport] | None = None,
    ) -> None:
        self._deadline_sec = max(0.05, float(deadline_sec))
        self._bus_factory = bus_factory if bus_factory is not None else _GioAtspiTransport
        self._bus: AtspiDbusTransport | None = None
        self.reset_count: int = 0
        self.a11y_enabled: bool = False

    def diagnostics_snapshot(self) -> dict[str, Any]:
        return {"reset_count": self.reset_count, "a11y_enabled": self.a11y_enabled}

    def _ensure_bus(self) -> AtspiDbusTransport:
        if self._bus is None:
            self._bus = self._bus_factory()
        return self._bus

    def _reset_bus(self) -> None:
        old = self._bus
        self._bus = None
        self.reset_count += 1
        if old is not None:
            try:
                old.close()
            except Exception as exc:
                logging.getLogger(__name__).debug("AT-SPI bus reset close ignored: %s", exc)

    def _run_guarded(self, fn: Callable[[AtspiDbusTransport], bool]) -> SemanticActionResult:
        try:
            bus = self._ensure_bus()
            ok = bool(fn(bus))
            return SemanticActionResult(ok=ok)
        except TimeoutError as exc:
            self._reset_bus()
            return SemanticActionResult(ok=False, timed_out=True, bus_reset=True, error=str(exc) or "modal_timeout")
        except Exception as exc:
            msg = str(exc)
            is_to = "timeout" in msg.lower() or "timed out" in msg.lower()
            if is_to:
                self._reset_bus()
            return SemanticActionResult(ok=False, timed_out=is_to, bus_reset=is_to, error=msg)

    def ensure_a11y_enabled(self) -> SemanticActionResult:
        res = self._run_guarded(lambda b: b.enable_a11y_status(self._deadline_sec))
        if res.ok:
            self.a11y_enabled = True
        return res

    def do_action(self, dbus_service: str, dbus_path: str, action_index: int = 0) -> SemanticActionResult:
        if not dbus_service or not dbus_path:
            return SemanticActionResult(ok=False, error="missing_dbus_target")
        return self._run_guarded(lambda b: b.do_action(dbus_service, dbus_path, int(action_index), self._deadline_sec))

    def set_text_contents(self, dbus_service: str, dbus_path: str, text_utf8: str) -> SemanticActionResult:
        if not dbus_service or not dbus_path:
            return SemanticActionResult(ok=False, error="missing_dbus_target")
        return self._run_guarded(lambda b: b.set_text_contents(dbus_service, dbus_path, text_utf8, self._deadline_sec))

    def set_current_value(self, dbus_service: str, dbus_path: str, value: float) -> SemanticActionResult:
        if not dbus_service or not dbus_path:
            return SemanticActionResult(ok=False, error="missing_dbus_target")
        return self._run_guarded(lambda b: b.set_current_value(dbus_service, dbus_path, float(value), self._deadline_sec))

    def close(self) -> None:
        self._reset_bus()


def detect_chrome_missing_a11y_hint(proc_root: str | Path = "/proc") -> str | None:
    """Inspect `/proc/<pid>/cmdline` and emit `CHROME_A11Y_HINT` if Chrome/Chromium lacks `--force-renderer-accessibility`."""
    root = Path(proc_root)
    if not root.is_dir():
        return None
    try:
        entries = list(root.iterdir())
    except OSError:
        return None
    for entry in entries:
        if not entry.name.isdigit():
            continue
        cmd_file = entry / "cmdline"
        try:
            raw = cmd_file.read_bytes()
        except OSError:
            continue
        if not raw:
            continue
        args = [a for a in raw.decode("utf-8", errors="ignore").split("\x00") if a]
        if not args:
            continue
        exe = os.path.basename(args[0]).lower()
        if any(tok in exe for tok in ("chrome", "chromium", "brave", "msedge")):
            if not any(a.startswith("--force-renderer-accessibility") for a in args):
                return CHROME_A11Y_HINT
    return None


def parse_tesseract_tsv(
    tsv_text: str,
    *,
    min_conf: int = OCR_MIN_CONFIDENCE,
    start_mark_id: int = 1,
    offset_x: int = 0,
    offset_y: int = 0,
    max_elements: int = SOLACE_MAX_ELEMENTS,
) -> list[ElementRef]:
    """Parse `tesseract ... tsv` output filtering `conf >= min_conf` into bounded `ElementRef` items."""
    out: list[ElementRef] = []
    mark_id = max(1, int(start_mark_id))
    lines = tsv_text.splitlines()
    for line in lines[1:] if lines and lines[0].lower().startswith("level\t") else lines:
        cols = line.split("\t")
        if len(cols) < 12:
            continue
        try:
            left, top, width, height = int(cols[6]), int(cols[7]), int(cols[8]), int(cols[9])
            conf = float(cols[10])
        except ValueError:
            continue
        text = cols[11].strip()
        if conf < float(min_conf) or not text or width <= 0 or height <= 0:
            continue
        out.append(
            ElementRef(
                mark_id=mark_id,
                app_name="ocr.tesseract",
                role="ocr text",
                label=text[:SOLACE_MAX_LABEL_CHARS],
                bounds=(offset_x + left, offset_y + top, width, height),
                focused=False,
                enabled=True,
                is_password=False,
                tainted=True,
            )
        )
        mark_id += 1
        if len(out) >= max_elements:
            break
    return out


def ocr_fallback_from_bmp_bytes(bmp_bytes: bytes, *, min_conf: int = OCR_MIN_CONFIDENCE) -> list[ElementRef]:
    """Optional `tesseract` TSV (`conf >= 25`) fallback when AT-SPI yields 0 elements (zero disk writes)."""
    tess = shutil.which("tesseract")
    if not tess or not bmp_bytes:
        return []
    try:
        res = subprocess.run(
            [tess, "stdin", "stdout", "-l", "kor+eng", "tsv"],
            input=bmp_bytes,
            capture_output=True,
            timeout=3.0,
            check=False,
        )
        if res.returncode != 0:
            return []
        return parse_tesseract_tsv(res.stdout.decode("utf-8", errors="replace"), min_conf=min_conf)
    except (OSError, subprocess.SubprocessError):
        return []
