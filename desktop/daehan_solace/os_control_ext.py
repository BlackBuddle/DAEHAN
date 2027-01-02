# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""GTK4 Native File Dialog, API Fallback Picker, Accessibility Sync & W9-C Compositor/OOBE/Quant Helpers.

Hard invariants:
- Lazy GTK 4.0 import ONLY (NEVER `Gtk 3.0`), headless-safe when `gi`/GTK4 is absent.
- Zero `shell=True`, zero `sudo`, zero hardcoded user paths, zero purple/magenta hexes.
"""
from __future__ import annotations

import logging, math, os, shutil, subprocess
from pathlib import Path
from typing import Any, Callable

from .os_control_client import (
    DEFAULT_FONT_SCALE_PCT, MAX_FONT_SCALE_PCT, MAX_PARALLEL_WORKSPACES, MIN_FONT_SCALE_PCT,
    OsControlClient, OsControlResponse, OsSettings,
)

_LOG = logging.getLogger(__name__)
FONT_SCALE_STEPS: tuple[int, ...] = (100, 110, 125, 140, 150)
A11Y_TOGGLE_SPECS: tuple[tuple[str, str], ...] = (
    ("high_contrast", "고대비"), ("reduce_motion", "동작 줄이기"),
    ("screen_reader_hints", "스크린 리더 힌트"), ("keyboard_hints", "키보드 힌트"),
    ("ubuntu_a11y_sync", "우분투 접근성 연동"),
)
PATH_PICKER_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("scan", "dir", "스캔 경로", "모델 스캔 디렉터리 경로"),
    ("import", "model", "가져오기", "모델 파일 경로 (.gguf / .safetensors)"),
    ("export", "dir", "내보내기", "변환·내보내기 출력 디렉터리"),
)
_FOLDER_MODES: frozenset[str] = frozenset({"dir", "folder", "select_folder", "scan", "export"})

# Couture Ottchil WCAG AAA High-Contrast & Motion/Scale overrides (0 purple hexes)
A11Y_GTK4_CSS: str = (
    ".daehan-high-contrast { background-color: #080B0E; color: #F7FAFC; border: 2px solid #3A4E63; }\n"
    ".daehan-high-contrast label.solace-muted, .daehan-high-contrast label.solace-section-label { color: #D6E2EC; }\n"
    ".daehan-high-contrast button:focus-visible, .daehan-high-contrast entry:focus-visible { outline: 2px solid #4FD1BE; outline-offset: 2px; }\n"
    ".daehan-reduce-motion, .daehan-reduce-motion * { transition-duration: 0ms; animation-duration: 0ms; }\n"
    + "".join(f".daehan-scale-{p} {{ font-size: {p}%; }}\n" for p in range(105, 155, 5))
)
_ATTACHED_DISPLAY_IDS: set[int] = set()


def _try_load_gtk4_gio() -> tuple[Any, Any] | None:
    try:
        import gi  # type: ignore[import-not-found]
        gi.require_version("Gtk", "4.0")
        from gi.repository import Gio, Gtk  # type: ignore[import-not-found]
        return (Gtk, Gio)
    except Exception:
        return None


def default_ubuntu_a11y_script_path() -> Path:
    """Resolve `theme/ubuntu-defaults/apply_ubuntu_defaults.sh` relative to repo root."""
    return Path(__file__).resolve().parents[2] / "theme" / "ubuntu-defaults" / "apply_ubuntu_defaults.sh"


def _extract_a11y_fields(settings: OsSettings | dict[str, Any] | Any) -> tuple[int, bool, bool]:
    getter = settings.get if isinstance(settings, dict) else (lambda k, d: getattr(settings, k, d))
    raw_pct = getter("font_scale_pct", DEFAULT_FONT_SCALE_PCT)
    hc, rm = bool(getter("high_contrast", False)), bool(getter("reduce_motion", False))
    if isinstance(raw_pct, bool) or not isinstance(raw_pct, int):
        raise ValueError(f"font_scale_pct must be an integer in 100..=150, got {raw_pct!r}")
    if not (MIN_FONT_SCALE_PCT <= raw_pct <= MAX_FONT_SCALE_PCT):
        raise ValueError(f"font_scale_pct={raw_pct} out of bounds ({MIN_FONT_SCALE_PCT}..={MAX_FONT_SCALE_PCT})")
    return (raw_pct, hc, rm)


def build_ubuntu_a11y_sync_command(
    settings: OsSettings | dict[str, Any] | Any, script_path: str | Path, dry_run: bool = True,
) -> list[str]:
    """Build exact argv list for `apply_ubuntu_defaults.sh --a11y-only` (zero shell=True, zero sudo)."""
    clean_script = str(script_path or "").strip()
    if not clean_script or any(ord(ch) < 32 or ord(ch) == 127 for ch in clean_script):
        raise ValueError("script_path must be a non-empty path without control characters")
    pct, high_contrast, reduce_motion = _extract_a11y_fields(settings)
    cmd = ["bash", clean_script, "--a11y-only", "--font-scale", f"{pct / 100.0:.2f}",
           "--high-contrast", "1" if high_contrast else "0", "--reduce-motion", "1" if reduce_motion else "0"]
    return cmd + (["--dry-run"] if dry_run else [])


def run_ubuntu_a11y_sync(
    settings: OsSettings | dict[str, Any] | Any, script_path: str | Path | None = None,
    *, dry_run: bool = True, timeout_s: float = 10.0,
) -> dict[str, Any]:
    """Execute Ubuntu a11y sync argv safely with `shell=False` when script and bash are present."""
    target = Path(script_path) if script_path is not None else default_ubuntu_a11y_script_path()
    cmd = build_ubuntu_a11y_sync_command(settings, target, dry_run=dry_run)
    if not target.is_file():
        return {"ok": False, "skipped": True, "cmd": cmd, "reason": "script_missing"}
    if os.name != "posix":
        return {"ok": False, "skipped": True, "cmd": cmd, "reason": "non_posix_host"}
    bash_bin = shutil.which("bash")
    if not bash_bin:
        return {"ok": False, "skipped": True, "cmd": cmd, "reason": "bash_unavailable"}
    try:
        proc = subprocess.run([bash_bin, *cmd[1:]], shell=False, check=False, capture_output=True, text=True, timeout=max(1.0, float(timeout_s)))
        return {"ok": proc.returncode == 0, "skipped": False, "returncode": int(proc.returncode), "cmd": cmd, "stdout": proc.stdout.strip()[:400], "stderr": proc.stderr.strip()[:400]}
    except Exception as exc:
        return {"ok": False, "skipped": False, "cmd": cmd, "reason": str(exc)}


def _ensure_a11y_css_provider(widget: Any, gtk_mod: Any | None = None) -> None:
    if gtk_mod is None or not (hasattr(gtk_mod, "CssProvider") and hasattr(gtk_mod, "StyleContext")):
        return
    try:
        display = widget.get_display() if hasattr(widget, "get_display") else None
        if display is None or id(display) in _ATTACHED_DISPLAY_IDS:
            return
        provider = gtk_mod.CssProvider()
        provider.load_from_data(A11Y_GTK4_CSS.encode("utf-8"))
        gtk_mod.StyleContext.add_provider_for_display(display, provider, getattr(gtk_mod, "STYLE_PROVIDER_PRIORITY_APPLICATION", 600))
        _ATTACHED_DISPLAY_IDS.add(id(display))
    except Exception as exc:
        _LOG.debug("A11y CSS provider attach skipped: %s", exc)


def apply_panel_a11y_css(
    widget: Any, settings: OsSettings | dict[str, Any] | Any, *, gtk_mod: Any | None = None,
) -> list[str]:
    """Apply `daehan-high-contrast`, `daehan-reduce-motion`, and `daehan-scale-{pct}` CSS classes cleanly."""
    try:
        pct, high_contrast, reduce_motion = _extract_a11y_fields(settings)
    except ValueError:
        pct, high_contrast, reduce_motion = (DEFAULT_FONT_SCALE_PCT, False, False)
    scale_cls = f"daehan-scale-{pct}"
    active = [scale_cls] + (["daehan-high-contrast"] if high_contrast else []) + (["daehan-reduce-motion"] if reduce_motion else [])
    if widget is None or not (hasattr(widget, "add_css_class") and hasattr(widget, "remove_css_class")):
        return active
    _ensure_a11y_css_provider(widget, gtk_mod)
    if hasattr(widget, "get_css_classes"):
        existing = widget.get_css_classes()
        if isinstance(existing, (list, tuple, set)):
            for cls_name in list(existing):
                if isinstance(cls_name, str) and cls_name.startswith("daehan-scale-"):
                    widget.remove_css_class(cls_name)
    for step in range(MIN_FONT_SCALE_PCT, MAX_FONT_SCALE_PCT + 1):
        widget.remove_css_class(f"daehan-scale-{step}")
    widget.add_css_class(scale_cls)
    (widget.add_css_class if high_contrast else widget.remove_css_class)("daehan-high-contrast")
    (widget.add_css_class if reduce_motion else widget.remove_css_class)("daehan-reduce-motion")
    return active


def _pick_from_browse_data(data: dict[str, Any], is_folder: bool) -> str | None:
    entries = [e for e in (data.get("entries") or []) if isinstance(e, dict)]
    cur = str(data.get("current_path") or "").strip()
    if is_folder:
        if cur:
            return cur
        cand = next((str(e.get("path") or "").strip() for e in entries if e.get("kind") == "dir" and str(e.get("path") or "").strip()), "")
        return cand or next((str(r.get("path") or "").strip() for r in (data.get("quick_roots") or []) if isinstance(r, dict) and str(r.get("path") or "").strip()), None)
    for pred in (lambda e: bool(e.get("is_model_hint")) and e.get("kind") == "file", lambda e: bool(e.get("is_model_hint")), lambda e: e.get("kind") == "file"):
        cand = next((str(e.get("path") or "").strip() for e in entries if pred(e) and str(e.get("path") or "").strip()), "")
        if cand:
            return cand
    return cur or None


def open_native_or_api_picker(
    parent_window: Any, mode: str, initial_path: str, client: Any | None,
    on_selected: Callable[[str], Any] | None, *, gtk_mod: Any | None = None, gio_mod: Any | None = None,
) -> dict[str, Any]:
    """Open GTK4 `Gtk.FileDialog` (`select_folder`/`open`) or gracefully fall back to `client.browse_fs`."""
    norm_mode = str(mode or "dir").strip().lower()
    is_folder, clean_init = norm_mode in _FOLDER_MODES, str(initial_path or "").strip()
    Gtk, Gio = gtk_mod, gio_mod
    if Gtk is None:
        loaded = _try_load_gtk4_gio()
        if loaded is not None:
            Gtk, Gio = loaded[0], (Gio or loaded[1])
    if Gtk is not None and hasattr(Gtk, "FileDialog"):
        try:
            dialog = Gtk.FileDialog()
            if hasattr(dialog, "set_title"):
                dialog.set_title("폴더 선택" if is_folder else "모델 파일 선택")
            if clean_init and Gio is not None and hasattr(Gio, "File") and hasattr(dialog, "set_initial_folder"):
                init_dir = clean_init if is_folder else (str(Path(clean_init).parent) if ("/" in clean_init or "\\" in clean_init) else clean_init)
                if init_dir:
                    dialog.set_initial_folder(Gio.File.new_for_path(init_dir))
            picked_box: list[str | None] = [None]

            def _on_finish(dlg: Any, result: Any, *_extra: Any) -> None:
                try:
                    gfile = dlg.select_folder_finish(result) if is_folder else dlg.open_finish(result)
                    path_str = gfile.get_path() if gfile is not None and hasattr(gfile, "get_path") else None
                    if isinstance(path_str, str) and path_str.strip():
                        picked_box[0] = path_str.strip()
                        if on_selected is not None:
                            on_selected(picked_box[0])
                except Exception as exc:
                    _LOG.debug("GTK4 FileDialog cancelled or unavailable: %s", exc)

            if is_folder and hasattr(dialog, "select_folder"):
                dialog.select_folder(parent_window, None, _on_finish)
                return {"backend": "gtk4_file_dialog", "ok": True, "mode": "select_folder", "selected": picked_box[0]}
            if not is_folder and hasattr(dialog, "open"):
                dialog.open(parent_window, None, _on_finish)
                return {"backend": "gtk4_file_dialog", "ok": True, "mode": "open", "selected": picked_box[0]}
        except Exception as exc:
            _LOG.debug("Falling back from GTK4 FileDialog to browse_fs: %s", exc)

    if client is None or not hasattr(client, "browse_fs"):
        return {"backend": "none", "ok": False, "selected": None, "error": "browse_fs client unavailable"}
    resp = client.browse_fs(path=clean_init, filter_mode="dir" if is_folder else ("all" if norm_mode == "all" else "model"))
    if isinstance(resp, OsControlResponse):
        ok, data, err = resp.ok, resp.data, resp.error
    elif isinstance(resp, dict):
        ok, data, err = bool(resp.get("ok", True)), resp["data"] if isinstance(resp.get("data"), dict) else resp, resp.get("error")
    else:
        return {"backend": "api_browse_fs", "ok": False, "selected": None, "error": "unexpected browse_fs response"}
    selected = _pick_from_browse_data(data, is_folder) if ok else None
    if selected and on_selected is not None:
        on_selected(selected)
    return {"backend": "api_browse_fs", "ok": ok, "selected": selected, "current_path": str(data.get("current_path") or ""), "entries": list(data.get("entries") or []), "quick_roots": list(data.get("quick_roots") or []), "error": err}


def build_path_pickers_gtk(
    gtk_mod: Any, controller: Any, parent_getter: Callable[[], Any],
    run_async: Callable[[Callable[[], Any]], None], sync_ui: Callable[[], None],
) -> tuple[Any, Callable[[], None]]:
    """Build scan/import/export path entries with `찾아보기` buttons wired to `open_native_or_api_picker`."""
    box = gtk_mod.Box(orientation=gtk_mod.Orientation.VERTICAL, spacing=4)
    title = gtk_mod.Label(label="모델 경로 탐색 (스캔 · 가져오기 · 내보내기)")
    title.add_css_class("solace-section-label"); title.set_xalign(0.0); box.append(title)
    entries: dict[str, Any] = {}
    for role, mode, label_ko, placeholder in PATH_PICKER_SPECS:
        row = gtk_mod.Box(orientation=gtk_mod.Orientation.HORIZONTAL, spacing=6)
        lbl = gtk_mod.Label(label=label_ko); lbl.add_css_class("solace-muted"); lbl.set_xalign(0.0)
        entry = gtk_mod.Entry(); entry.add_css_class("solace-entry"); entry.set_hexpand(True); entry.set_placeholder_text(placeholder)
        btn = gtk_mod.Button(label="찾아보기"); btn.add_css_class("solace-secondary"); entries[role] = entry

        def _make_pick(r: str = role, m: str = mode, e: Any = entry) -> Callable[[Any], None]:
            def _on_click(_b: Any) -> None:
                init_p = e.get_text().strip() or controller.get_path_value(r)
                if hasattr(gtk_mod, "FileDialog"):
                    open_native_or_api_picker(parent_getter(), m, init_p, controller.client, lambda p: (controller.set_path_value(r, p), sync_ui()), gtk_mod=gtk_mod)
                else:
                    run_async(lambda: open_native_or_api_picker(parent_getter(), m, init_p, controller.client, lambda p: controller.set_path_value(r, p), gtk_mod=gtk_mod))
            return _on_click

        btn.connect("clicked", _make_pick()); row.append(lbl); row.append(entry); row.append(btn); box.append(row)

    def _sync_paths() -> None:
        for role, _m, _l, _ph in PATH_PICKER_SPECS:
            val = controller.get_path_value(role)
            if val and entries[role].get_text() != val:
                entries[role].set_text(val)

    return (box, _sync_paths)


def build_a11y_settings_gtk(
    gtk_mod: Any, controller: Any, run_async: Callable[[Callable[[], Any]], None],
) -> tuple[Any, Callable[[], None]]:
    """Build `접근성 및 우분투 연동` controls wired to `controller.patch_settings`."""
    box = gtk_mod.Box(orientation=gtk_mod.Orientation.VERTICAL, spacing=6)
    title = gtk_mod.Label(label="접근성 및 우분투 연동")
    title.add_css_class("solace-section-label"); title.set_xalign(0.0); box.append(title)
    scale_row = gtk_mod.Box(orientation=gtk_mod.Orientation.HORIZONTAL, spacing=4); scale_row.set_homogeneous(True)
    scale_buttons: dict[int, Any] = {}
    for pct in FONT_SCALE_STEPS:
        btn = gtk_mod.Button(label=f"{pct}%"); btn.add_css_class("solace-seg"); btn.add_css_class("numeric")
        btn.connect("clicked", lambda _b, _p=pct: run_async(lambda: controller.update_a11y_settings(font_scale_pct=_p)))
        scale_buttons[pct] = btn; scale_row.append(btn)
    box.append(scale_row)
    row_a = gtk_mod.Box(orientation=gtk_mod.Orientation.HORIZONTAL, spacing=4); row_a.set_homogeneous(True)
    row_b = gtk_mod.Box(orientation=gtk_mod.Orientation.HORIZONTAL, spacing=4); row_b.set_homogeneous(True)
    toggle_buttons: dict[str, Any] = {}
    for idx, (field_key, label_ko) in enumerate(A11Y_TOGGLE_SPECS):
        btn = gtk_mod.Button(label=label_ko); btn.add_css_class("solace-seg")
        btn.connect("clicked", lambda _b, _k=field_key: run_async(lambda: controller.update_a11y_settings(**{_k: not bool(getattr(controller.state, _k, False))})))
        toggle_buttons[field_key] = btn; (row_a if idx < 3 else row_b).append(btn)
    box.append(row_a); box.append(row_b)
    a11y_lbl = gtk_mod.Label(label=controller.state.a11y_summary_ko())
    a11y_lbl.add_css_class("solace-muted"); a11y_lbl.add_css_class("numeric"); a11y_lbl.set_xalign(0.0); box.append(a11y_lbl)

    def _sync_a11y() -> None:
        st = controller.state
        for pct, btn in scale_buttons.items():
            (btn.add_css_class if st.font_scale_pct == pct else btn.remove_css_class)("active")
        for field_key, btn in toggle_buttons.items():
            (btn.add_css_class if bool(getattr(st, field_key, False)) else btn.remove_css_class)("active")
        a11y_lbl.set_text(st.a11y_summary_ko())

    return (box, _sync_a11y)


def _call_os_bus(client: OsControlClient | str | Any, method: str, path: str, payload: dict[str, Any] | None = None) -> OsControlResponse:
    if isinstance(client, str):
        try:
            cli: Any = OsControlClient(base_url=client)
        except ValueError as exc:
            return OsControlResponse(False, False, 0, {}, str(exc), "invalid_client")
    else:
        cli = client
    if cli is None or not hasattr(cli, "_request"):
        return OsControlResponse(False, False, 0, {}, "valid OsControlClient or loopback URL required", "invalid_client")
    return cli._request(method, path, payload=payload)


def _ws_transition(client: OsControlClient | str | Any, ws_id: int, action: str) -> OsControlResponse:
    if isinstance(ws_id, bool) or not isinstance(ws_id, int) or not (1 <= ws_id <= MAX_PARALLEL_WORKSPACES):
        return OsControlResponse(False, False, 422, {}, f"workspace id must be 1..={MAX_PARALLEL_WORKSPACES}, got {ws_id!r}", "invalid_workspace_id")
    return _call_os_bus(client, "POST", f"/v1/os/workspaces/{int(ws_id)}/{action}", payload={})


def get_compositor_status(client: OsControlClient | str | Any) -> OsControlResponse:
    """Query `GET /v1/os/compositor` for honest `daehan-comp` attachment & `WS1..WS8` state."""
    return _call_os_bus(client, "GET", "/v1/os/compositor")


def workspace_takeover(client: OsControlClient | str | Any, ws_id: int) -> OsControlResponse:
    """Request `POST /v1/os/workspaces/{id}/takeover` (`AiParallel -> HumanTakeover`, `1..=8`)."""
    return _ws_transition(client, ws_id, "takeover")


def workspace_handback(client: OsControlClient | str | Any, ws_id: int) -> OsControlResponse:
    """Request `POST /v1/os/workspaces/{id}/handback` (`HumanTakeover -> AiParallel`, `1..=8`)."""
    return _ws_transition(client, ws_id, "handback")


def get_oobe_status(client: OsControlClient | str | Any) -> OsControlResponse:
    """Query `GET /v1/os/oobe/status` for the 4-step guided onboarding checklist."""
    return _call_os_bus(client, "GET", "/v1/os/oobe/status")


def estimate_quant(client: OsControlClient | str | Any, params_b: float, target_vram_gib: float = 12.0) -> OsControlResponse:
    """Query `POST /v1/os/models/estimate-quant` for `IQ4_XS`/`Q4_K`/`I8`/`mixed_q4k` comparison."""
    if isinstance(params_b, bool) or not isinstance(params_b, (int, float)) or not math.isfinite(float(params_b)) or not (0.5 <= float(params_b) <= 1000.0):
        return OsControlResponse(False, False, 422, {}, "params_b must be a finite number in 0.5..=1000.0", "invalid_params_b")
    if isinstance(target_vram_gib, bool) or not isinstance(target_vram_gib, (int, float)) or not math.isfinite(float(target_vram_gib)) or not (1.0 <= float(target_vram_gib) <= 512.0):
        return OsControlResponse(False, False, 422, {}, "target_vram_gib must be a finite number in 1.0..=512.0", "invalid_target_vram_gib")
    return _call_os_bus(client, "POST", "/v1/os/models/estimate-quant", payload={"params_b": float(params_b), "target_vram_gib": float(target_vram_gib)})
