# SPDX-License-Identifier: Apache-2.0
"""Frozen 9-topic whitelist and station TTL / ring-buffer policy definitions."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType


class TopicWhitelistError(PermissionError, ValueError):
    """Raised when attempting to subscribe to or ingest a non-whitelisted ROS 2 topic."""


@dataclass(frozen=True, slots=True)
class TopicSpec:
    """Immutable specification for an approved read-only telemetry topic."""

    topic: str
    key: str
    ttl_ms: int | None
    ring_buffer_max: int | None = None
    ros_type_name: str = ""
    qos_depth: int = 10
    qos_best_effort: bool = False
    summarize_kind: str | None = None


_TOPIC_SPECS: tuple[TopicSpec, ...] = (
    TopicSpec(
        topic="/robot/safety/state",
        key="safety_state",
        ttl_ms=1500,
        ring_buffer_max=None,
    ),
    TopicSpec(
        topic="/robot/link/state",
        key="link_state",
        ttl_ms=1500,
        ring_buffer_max=None,
    ),
    TopicSpec(
        topic="/robot/mission/state",
        key="mission_state",
        ttl_ms=1500,
        ring_buffer_max=None,
    ),
    TopicSpec(
        topic="/robot/mission/events",
        key="mission_events",
        ttl_ms=None,
        ring_buffer_max=200,
    ),
    TopicSpec(
        topic="/robot/localization/health",
        key="localization_health",
        ttl_ms=1500,
        ring_buffer_max=None,
    ),
    TopicSpec(
        topic="/robot/system_state",
        key="system_state",
        ttl_ms=2500,
        ring_buffer_max=None,
    ),
    TopicSpec(
        topic="/robot/odom",
        key="odom",
        ttl_ms=500,
        ring_buffer_max=None,
    ),
    TopicSpec(
        topic="/robot/perception/tracks",
        key="perception_tracks",
        ttl_ms=500,
        ring_buffer_max=None,
    ),
    TopicSpec(
        topic="/robot/view/image/compressed",
        key="view_image_compressed",
        ttl_ms=1000,
        ring_buffer_max=None,
        qos_depth=1,
        qos_best_effort=True,
        summarize_kind="compressed_image",
    ),
)

ALLOWED_TOPICS: Mapping[str, TopicSpec] = MappingProxyType(
    {spec.topic: spec for spec in _TOPIC_SPECS}
)

FROZEN_TOPIC_WHITELIST: frozenset[str] = frozenset(ALLOWED_TOPICS.keys())


def validate_robot_namespace(raw_ns: str) -> str:
    """Validate an optional deployment robot namespace prefix (e.g. '/robot', '/ugv01')."""
    if not isinstance(raw_ns, str) or not raw_ns:
        raise TopicWhitelistError("Robot namespace must be a non-empty string")
    if raw_ns != raw_ns.strip() or not raw_ns.startswith("/") or "\x00" in raw_ns:
        raise TopicWhitelistError(f"Malformed robot namespace rejected: {raw_ns!r}")
    stripped = raw_ns.rstrip("/")
    if not stripped or ".." in stripped.split("/"):
        raise TopicWhitelistError(f"Invalid robot namespace rejected: {raw_ns!r}")
    for seg in stripped.split("/")[1:]:
        if not seg or not all(ch.isascii() and (ch.isalnum() or ch == "_") for ch in seg):
            raise TopicWhitelistError(f"Invalid namespace segment {seg!r} in {raw_ns!r}")
    return stripped


def build_allowed_topics(robot_ns: str = "/robot") -> Mapping[str, TopicSpec]:
    """Build an immutable 9-topic read-only whitelist pinned once at startup for `robot_ns`."""
    ns = validate_robot_namespace(robot_ns)
    if ns == "/robot":
        return ALLOWED_TOPICS
    remapped: dict[str, TopicSpec] = {}
    for spec in _TOPIC_SPECS:
        suffix = spec.topic[len("/robot") :]
        remapped_topic = f"{ns}{suffix}"
        remapped[remapped_topic] = TopicSpec(
            topic=remapped_topic,
            key=spec.key,
            ttl_ms=spec.ttl_ms,
            ring_buffer_max=spec.ring_buffer_max,
            ros_type_name=spec.ros_type_name,
            qos_depth=spec.qos_depth,
            qos_best_effort=spec.qos_best_effort,
            summarize_kind=spec.summarize_kind,
        )
    return MappingProxyType(remapped)


def validate_topic(
    topic: str,
    *,
    allowed_topics: Mapping[str, TopicSpec] | None = None,
) -> TopicSpec:
    """Return the frozen TopicSpec if `topic` is whitelisted, else fail closed."""
    if not isinstance(topic, str) or not topic:
        raise TopicWhitelistError("Topic name must be a non-empty string")
    if topic != topic.strip() or "\x00" in topic:
        raise TopicWhitelistError(f"Malformed topic name rejected: {topic!r}")
    table = ALLOWED_TOPICS if allowed_topics is None else allowed_topics
    spec = table.get(topic)
    if spec is None:
        raise TopicWhitelistError(
            f"Topic {topic!r} is outside the frozen 9-topic read-only whitelist"
        )
    return spec
