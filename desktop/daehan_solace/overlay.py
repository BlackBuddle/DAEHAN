# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Subprocess supervisor for the isolated GTK3/Cairo overlay worker (zero orphan PIDs)."""
from __future__ import annotations

import atexit
import json
import os
import queue
import subprocess
import sys
import threading
import time
from typing import Any, Callable

from .models import ElementRef, MonitorRect, OverlayOp
from .overlay_worker import OverlaySceneState


class OverlayController:
    """Manages the isolated GTK3 overlay child process over stdin/stdout JSON-lines.

    Guarantees clean SIGTERM -> SIGKILL teardown via context manager, try/finally, and atexit.
    Supports `sim=True` (in-process OverlaySceneState) and `headless_subprocess=True` (real
    subprocess running `--headless` for cross-platform 0-orphan IPC verification).
    """

    def __init__(
        self,
        monitors: list[MonitorRect] | None = None,
        sim: bool = False,
        headless_subprocess: bool = False,
    ) -> None:
        self._monitors = monitors if monitors else MonitorRect.reference_dual()
        self._sim = bool(sim)
        self._headless_subprocess = bool(headless_subprocess)
        self._local_scene: OverlaySceneState | None = OverlaySceneState(self._monitors) if self._sim else None
        self._proc: subprocess.Popen[str] | None = None
        self._stdout_queue: queue.Queue[dict[str, Any] | None] | None = None
        self._stdout_thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._ready_info: dict[str, Any] | None = None
        self._seq: int = 0
        self._closed: bool = False
        atexit.register(self.close)

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    @property
    def ready_info(self) -> dict[str, Any] | None:
        return dict(self._ready_info) if self._ready_info is not None else None

    @property
    def local_scene(self) -> OverlaySceneState | None:
        return self._local_scene

    def __enter__(self) -> "OverlayController":
        self.start()
        return self

    def __exit__(self, _exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
        self.close()

    def start(self, timeout_sec: float = 4.0) -> dict[str, Any]:
        with self._lock:
            if self._sim:
                self._closed = False
                if self._local_scene is None:
                    self._local_scene = OverlaySceneState(self._monitors)
                self._ready_info = {
                    "event": "ready",
                    "pid": os.getpid(),
                    "gtk_version": "sim",
                    "click_through": True,
                    "monitors": len(self._monitors),
                }
                return dict(self._ready_info)

            if self._proc is not None and self._proc.poll() is None:
                return dict(self._ready_info or {"event": "ready", "pid": self._proc.pid})

            worker_mod = f"{__package__}.overlay_worker" if __package__ else "desktop.daehan_solace.overlay_worker"
            cmd = [sys.executable, "-m", worker_mod]
            if self._headless_subprocess:
                cmd.append("--headless")

            env = dict(os.environ)
            env.pop("GTK_THEME", None)  # DESIGN.md M-05: NEVER export GTK_THEME
            env["PYTHONUNBUFFERED"] = "1"

            # Direct argv execution (0 shell)
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
            )
            out_q: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=64)
            reader = threading.Thread(
                target=self._stdout_reader_loop,
                args=(proc, out_q),
                name="solace-overlay-stdout",
                daemon=True,
            )
            self._proc = proc
            self._stdout_queue = out_q
            self._stdout_thread = reader
            self._closed = False
            atexit.register(self.close)
            reader.start()

        ready = self._read_event_with_timeout(
            timeout_sec,
            predicate=lambda d: d.get("event") == "ready",
        )
        if ready is None:
            self.close()
            raise RuntimeError("Overlay worker failed to emit ready handshake")
        self._ready_info = ready
        self.set_monitors(self._monitors)
        return dict(ready)

    @staticmethod
    def _stdout_reader_loop(
        proc: subprocess.Popen[str],
        out_q: queue.Queue[dict[str, Any] | None],
    ) -> None:
        stdout = proc.stdout
        if stdout is None:
            try:
                out_q.put_nowait(None)
            except queue.Full:
                pass
            return
        try:
            for line in stdout:
                text = line.strip()
                if not text:
                    continue
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if not isinstance(parsed, dict):
                    continue
                while True:
                    try:
                        out_q.put_nowait(parsed)
                        break
                    except queue.Full:
                        try:
                            out_q.get_nowait()
                        except queue.Empty:
                            break
        except Exception:
            pass
        finally:
            while True:
                try:
                    out_q.put_nowait(None)
                    break
                except queue.Full:
                    try:
                        out_q.get_nowait()
                    except queue.Empty:
                        break

    def _read_event_with_timeout(
        self,
        timeout_sec: float,
        predicate: Callable[[dict[str, Any]], bool] | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            out_q = self._stdout_queue
        if out_q is None:
            return None
        deadline = time.monotonic() + max(0.1, float(timeout_sec))
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                return None
            try:
                item = out_q.get(timeout=rem)
            except queue.Empty:
                return None
            if item is None:
                return None
            if predicate is None or predicate(item):
                return item

    def _send(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        with self._lock:
            if self._sim:
                if self._local_scene is None:
                    self._local_scene = OverlaySceneState(self._monitors)
                return self._local_scene.process_command(payload)
            proc = self._proc
        if proc is None or proc.poll() is not None or proc.stdin is None:
            return None
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        # Never hold self._lock across blocking pipe writes so close() cannot deadlock
        with self._write_lock:
            if proc.poll() is not None or proc.stdin is None:
                return None
            try:
                proc.stdin.write(line)
                proc.stdin.flush()
            except (OSError, ValueError):
                return None
        return None

    def ping(self, timeout_sec: float = 2.0) -> dict[str, Any] | None:
        with self._lock:
            self._seq += 1
            seq = self._seq
        cmd = {"op": "ping", "seq": seq}
        if self._sim:
            return self._send(cmd)
        self._send(cmd)
        return self._read_event_with_timeout(
            timeout_sec,
            predicate=lambda d: d.get("event") == "pong" and d.get("seq") == seq,
        )

    def set_monitors(self, monitors: list[MonitorRect]) -> None:
        self._monitors = list(monitors)
        self._send({"op": "set_monitors", "monitors": [m.to_dict() for m in self._monitors]})

    def set_hud(self, mode_tag: str, visible: bool = True) -> None:
        self._send({"op": "set_hud", "mode": mode_tag, "visible": bool(visible)})

    def send_cursor_event(
        self,
        kind: str,
        coord: tuple[int, int] | None = None,
        bounds: tuple[int, int, int, int] | None = None,
        label: str | None = None,
        password: bool = False,
        actor_id: str | None = None,
    ) -> None:
        payload: dict[str, Any] = {
            "op": "cursor_event",
            "kind": kind,
            "password": bool(password),
        }
        if actor_id is not None:
            payload["actor_id"] = actor_id
        if coord is not None:
            payload["coord"] = [int(coord[0]), int(coord[1])]
        if bounds is not None:
            payload["bounds"] = [int(b) for b in bounds]
        if label is not None and not password and kind != "typing":
            payload["label"] = label
        self._send(payload)

    def show_marks(self, elements: list[ElementRef]) -> None:
        self._send(
            {
                "op": "show_marks",
                "marks": [
                    {
                        "mark_id": e.mark_id,
                        "bounds": list(e.bounds),
                        "label": e.label,
                        "is_password": e.is_password,
                    }
                    for e in elements[:64]
                ],
            }
        )

    def spotlight(
        self,
        bounds: tuple[int, int, int, int],
        caption: str,
        mark_id: int | None = None,
        step_ordinal: int = 1,
    ) -> None:
        self._send(
            {
                "op": "spotlight",
                "mark_id": mark_id,
                "bounds": [int(b) for b in bounds],
                "caption": caption,
                "step_ordinal": int(step_ordinal),
            }
        )

    def arrow(
        self,
        from_px: tuple[int, int],
        to_px: tuple[int, int],
        label: str | None = None,
    ) -> None:
        payload: dict[str, Any] = {
            "op": "arrow",
            "from_px": [int(from_px[0]), int(from_px[1])],
            "to_px": [int(to_px[0]), int(to_px[1])],
        }
        if label:
            payload["label"] = label
        self._send(payload)

    def clear_all(self) -> None:
        self._send({"op": "clear_all"})

    def apply_overlay_ops(self, ops: list[OverlayOp]) -> None:
        for op in ops:
            self._send(op.to_dict())

    def close(self) -> None:
        atexit.unregister(self.close)
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._sim:
                if self._local_scene is not None:
                    self._local_scene.clear_all()
                return
            proc = self._proc
            self._proc = None
            self._stdout_queue = None
            self._stdout_thread = None

        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                if self._write_lock.acquire(timeout=0.15):
                    try:
                        proc.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
                        proc.stdin.flush()
                    except (OSError, ValueError):
                        pass
                    finally:
                        self._write_lock.release()
                try:
                    proc.stdin.close()
                except (OSError, ValueError):
                    pass
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=0.5)
        finally:
            for stream in (proc.stdin, proc.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except (OSError, ValueError):
                        pass
