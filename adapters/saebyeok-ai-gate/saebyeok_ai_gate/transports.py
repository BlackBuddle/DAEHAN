# SPDX-License-Identifier: Apache-2.0
"""Heartbeat transport implementations and systemd `NOTIFY_SOCKET` helper for `saebyeok-ai-gate`."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib
import json
import os
import socket
import sys
import threading
from typing import Callable, Protocol

DEFAULT_ROS2_TOPIC = "/saebyeok/ai_gate/heartbeat"


@dataclass(frozen=True)
class HeartbeatSample:
    """Single 10 Hz heartbeat wire payload (`stamp`, `seq`, `source_id`, `mono_ns`)."""

    stamp_sec: int
    stamp_nanosec: int
    seq: int
    source_id: str
    mono_ns: int

    def to_dict(self) -> dict[str, int | str]:
        return asdict(self)


class HeartbeatTransport(Protocol):
    """Injectable transport abstraction decoupling timing logic from ROS 2 middleware."""

    def publish(self, sample: HeartbeatSample) -> None:
        """Emit a single heartbeat sample."""

    def close(self) -> None:
        """Release any underlying transport resources."""


class NullTransport:
    """Zero-op transport for dry-run verification."""

    def publish(self, sample: HeartbeatSample) -> None:
        _ = sample

    def close(self) -> None:
        return None


class JsonLinesTransport:
    """Line-buffered JSON transport writing each heartbeat to a file-like stream."""

    def __init__(self, stream: object | None = None) -> None:
        self._stream = sys.stdout if stream is None else stream

    def publish(self, sample: HeartbeatSample) -> None:
        write_fn = getattr(self._stream, "write", None)
        flush_fn = getattr(self._stream, "flush", None)
        if callable(write_fn):
            write_fn(json.dumps(sample.to_dict(), sort_keys=True) + "\n")
        if callable(flush_fn):
            flush_fn()

    def close(self) -> None:
        return None


class InMemoryTransport:
    """Thread-safe in-memory transport for deterministic unit testing and jitter measurement."""

    def __init__(
        self,
        on_publish: Callable[[HeartbeatSample], None] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._samples: list[HeartbeatSample] = []
        self._closed = False
        self._on_publish = on_publish

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    def snapshot(self) -> list[HeartbeatSample]:
        with self._lock:
            return list(self._samples)

    def count(self) -> int:
        with self._lock:
            return len(self._samples)

    def intervals_ms(self) -> list[float]:
        samples = self.snapshot()
        return [
            (samples[idx].mono_ns - samples[idx - 1].mono_ns) / 1_000_000.0
            for idx in range(1, len(samples))
        ]

    def publish(self, sample: HeartbeatSample) -> None:
        with self._lock:
            self._samples.append(sample)
        if self._on_publish is not None:
            self._on_publish(sample)

    def close(self) -> None:
        with self._lock:
            self._closed = True


class Ros2RclpyTransport:
    """ROS 2 publisher transport emitting `Heartbeat` messages on the configured topic."""

    def __init__(
        self,
        *,
        topic: str = DEFAULT_ROS2_TOPIC,
        node_name: str = "saebyeok_ai_gate",
        qos_depth: int = 5,
    ) -> None:
        msg_pkg = os.environ.get("SAEBYEOK_HEARTBEAT_MSG_PKG", "saebyeok_msgs.msg").strip() or "saebyeok_msgs.msg"
        try:
            rclpy_mod = importlib.import_module("rclpy")
            qos_mod = importlib.import_module("rclpy.qos")
            hb_msgs_mod = importlib.import_module(msg_pkg)
        except ImportError as exc:  # pragma: no cover - requires live ROS 2 environment
            raise RuntimeError(
                f"ROS 2 rclpy and {msg_pkg} are required for Ros2RclpyTransport"
            ) from exc

        self._rclpy = rclpy_mod
        self._heartbeat_cls = getattr(hb_msgs_mod, "Heartbeat")
        self._owns_context = not bool(rclpy_mod.ok())
        if self._owns_context:
            rclpy_mod.init()

        qos_profile = qos_mod.QoSProfile(
            depth=int(qos_depth),
            reliability=qos_mod.ReliabilityPolicy.RELIABLE,
        )
        self._node = rclpy_mod.create_node(node_name)
        self._publisher = self._node.create_publisher(
            self._heartbeat_cls,
            topic,
            qos_profile,
        )
        # Pre-allocate reusable Heartbeat message once to avoid per-tick heap churn.
        self._msg = self._heartbeat_cls()

    def publish(self, sample: HeartbeatSample) -> None:  # pragma: no cover - live ROS 2 path
        msg = self._msg
        msg.stamp.sec = int(sample.stamp_sec)
        msg.stamp.nanosec = int(sample.stamp_nanosec)
        msg.seq = int(sample.seq)
        msg.source_id = str(sample.source_id)
        self._publisher.publish(msg)

    def close(self) -> None:  # pragma: no cover - live ROS 2 path
        try:
            self._node.destroy_node()
        finally:
            if self._owns_context and self._rclpy.ok():
                self._rclpy.shutdown()


class SdNotifier:
    """Minimal pure-stdlib systemd `NOTIFY_SOCKET` client (`READY=1` / `WATCHDOG=1`)."""

    def __init__(self, notify_socket: str | None = None) -> None:
        raw_addr = os.environ.get("NOTIFY_SOCKET", "") if notify_socket is None else notify_socket
        if raw_addr.startswith("@"):
            raw_addr = "\0" + raw_addr[1:]
        self._address = raw_addr
        self._sock: socket.socket | None = None

    @property
    def enabled(self) -> bool:
        return bool(self._address)

    def notify(self, state: str) -> bool:
        if not self._address:
            return False
        try:
            if self._sock is None:
                self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            self._sock.sendto(state.encode("utf-8"), self._address)
            return True
        except OSError:
            self.close()
            return False

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None


def create_transport(mode: str, *, topic: str = DEFAULT_ROS2_TOPIC) -> HeartbeatTransport:
    """Instantiate transport by CLI mode (`auto`, `ros2`, `stdout`, `null`)."""
    normalized = mode.strip().lower()
    if normalized == "null":
        return NullTransport()
    if normalized == "stdout":
        return JsonLinesTransport()
    if normalized == "ros2":
        return Ros2RclpyTransport(topic=topic)
    if normalized == "auto":
        try:
            return Ros2RclpyTransport(topic=topic)
        except RuntimeError:
            return NullTransport()
    raise ValueError(f"unsupported transport mode: {mode!r}")
