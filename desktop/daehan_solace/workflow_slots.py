# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""L4-Core: Zero-PII `WorkflowLesson` recorder/matcher and `CompactContextFolder`.

Strips raw pixel coordinates, emails, phone numbers, card/secret tokens, and enforces
the 24-shortcut whitelist + max 8 steps per recorded lesson.
Zero OS, UI, HTTP, mmap, socket, ctypes, or subprocess imports.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

MAX_LESSON_STEPS: int = 8

ALLOWED_SHORTCUTS: frozenset[str] = frozenset({
    "ctrl+c", "ctrl+v", "ctrl+x", "ctrl+z", "ctrl+y", "ctrl+a",
    "ctrl+s", "ctrl+f", "ctrl+l", "ctrl+t", "ctrl+w", "ctrl+r",
    "ctrl+n", "ctrl+p", "ctrl+tab", "ctrl+shift+tab", "ctrl+shift+t",
    "alt+tab", "alt+left", "alt+right", "alt+f4",
    "super", "escape", "enter",
})

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    re.compile(r"\b\d{3}[-.\s]?\d{3,4}[-.\s]?\d{4}\b"),
    re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
    re.compile(r"\b(?:sk-|ghp_|AIza|Bearer\s+)[A-Za-z0-9_\-]{8,}\b", re.IGNORECASE),
    re.compile(r"(?:password|passwd|secret|token|pin|비밀번호|암호)\s*[:=]?\s*\S+", re.IGNORECASE),
)
_COORD_RE = re.compile(r"\b\d{2,5}\s*[,xX]\s*\d{2,5}\b")


def scrub_pii_text(text: str) -> str:
    """Redact emails, phones, card numbers, secrets, and raw pixel coordinates."""
    out = text.strip()
    for pat in _SECRET_PATTERNS:
        out = pat.sub("{{text}}", out)
    out = _COORD_RE.sub("{{control}}", out)
    return out


@dataclass(frozen=True)
class LessonStep:
    action: str  # "click_control" | "type_slot" | "shortcut" | "scroll"
    slot: str  # "{{control}}" | "{{text}}" | normalized shortcut | direction


@dataclass
class WorkflowLesson:
    app_name: str
    goal_template: str
    steps: list[LessonStep] = field(default_factory=list)
    hits: int = 0


class WorkflowLessonStore:
    """Zero-PII parameterized workflow memory with 24-shortcut whitelist & max 8 steps."""

    def __init__(self, max_lessons: int = 64) -> None:
        self._max_lessons = max(1, int(max_lessons))
        self._lessons: list[WorkflowLesson] = []

    @property
    def lessons(self) -> list[WorkflowLesson]:
        return list(self._lessons)

    def record(
        self,
        app_name: str,
        goal: str,
        raw_steps: list[dict[str, Any]],
    ) -> WorkflowLesson | None:
        """Parameterize and store a clean zero-PII lesson (<= 8 steps)."""
        clean_app = re.sub(r"[^A-Za-z0-9._-]", "", app_name.strip().lower())[:48]
        if not clean_app:
            return None
        template = scrub_pii_text(goal)
        if not template:
            return None

        parsed: list[LessonStep] = []
        for item in raw_steps[:MAX_LESSON_STEPS]:
            act = str(item.get("action") or item.get("op") or "").strip().lower()
            if act in ("click", "buttonclick", "semanticatspi", "click_control"):
                parsed.append(LessonStep("click_control", "{{control}}"))
            elif act in ("typetext", "type_text", "type_slot"):
                if bool(item.get("password_field", False)):
                    continue  # Never record password entry steps
                parsed.append(LessonStep("type_slot", "{{text}}"))
            elif act in ("keycombo", "key_combo", "shortcut"):
                combo = str(item.get("shortcut") or "").strip().lower().replace(" ", "")
                if combo in ALLOWED_SHORTCUTS:
                    parsed.append(LessonStep("shortcut", combo))
            elif act == "scroll":
                direction = "up" if int(item.get("delta_y", 0)) > 0 else "down"
                parsed.append(LessonStep("scroll", direction))
        if not parsed:
            return None

        for existing in self._lessons:
            if existing.app_name == clean_app and existing.goal_template == template:
                existing.steps = parsed
                existing.hits += 1
                return existing

        lesson = WorkflowLesson(app_name=clean_app, goal_template=template, steps=parsed, hits=1)
        if len(self._lessons) >= self._max_lessons:
            self._lessons.pop(0)
        self._lessons.append(lesson)
        return lesson

    def match(self, app_name: str, goal: str) -> WorkflowLesson | None:
        """Return matching lesson by app_name and overlapping scrubbed keywords."""
        clean_app = re.sub(r"[^A-Za-z0-9._-]", "", app_name.strip().lower())[:48]
        q_clean = re.sub(r"\{\{[a-z_]+\}\}", " ", scrub_pii_text(goal).lower())
        q_tokens = set(re.findall(r"[가-힣A-Za-z0-9]+", q_clean))
        if not q_tokens:
            return None
        best: tuple[float, WorkflowLesson] | None = None
        for lesson in self._lessons:
            if lesson.app_name != clean_app:
                continue
            l_clean = re.sub(r"\{\{[a-z_]+\}\}", " ", lesson.goal_template.lower())
            l_tokens = set(re.findall(r"[가-힣A-Za-z0-9]+", l_clean))
            if not l_tokens:
                continue
            overlap = len(q_tokens & l_tokens) / float(max(len(q_tokens), len(l_tokens)))
            if overlap >= 0.5 and (best is None or overlap > best[0]):
                best = (overlap, lesson)
        return best[1] if best is not None else None


@dataclass(frozen=True)
class TurnEntry:
    role: str
    text: str


class CompactContextFolder:
    """Bounded conversation context folder (`keep_turns=4`, `budget_chars=6000`)."""

    def __init__(self, keep_turns: int = 4, budget_chars: int = 6_000) -> None:
        self._keep_turns = max(1, int(keep_turns))
        self._budget_chars = max(256, int(budget_chars))
        self._turns: list[TurnEntry] = []

    def add_turn(self, role: str, text: str) -> None:
        clean = scrub_pii_text(text)
        if clean:
            self._turns.append(TurnEntry(role=role.strip().lower() or "user", text=clean))

    def fold(self) -> str:
        """Keep last `keep_turns` verbatim and fold older turns into compact summary within budget."""
        if not self._turns:
            return ""
        recent = self._turns[-self._keep_turns :]
        older = self._turns[: -self._keep_turns]
        parts: list[str] = []
        if older:
            summary_items = [f"{t.role}:{t.text[:60]}" for t in older[-6:]]
            parts.append("[이전 요약] " + " | ".join(summary_items))
        for t in recent:
            parts.append(f"[{t.role}] {t.text}")
        joined = "\n".join(parts)
        if len(joined) <= self._budget_chars:
            return joined
        return joined[-self._budget_chars :]
