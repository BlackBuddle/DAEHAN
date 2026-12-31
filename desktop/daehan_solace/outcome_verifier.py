# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""L4-Application: Post-action OutcomeVerifier comparing pre/post luma + AT-SPI state.

Zero direct Gtk, gi, or Xlib imports.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from .frame_diff import GRID_PIXELS, diff_gray
from .models import ElementRef, OutcomeVerdict


@dataclass(frozen=True)
class ActionSnapshot:
    luma_160x90: tuple[int, ...] | None = None
    focused_app: str = ""
    focused_label: str = ""
    element_states: tuple[tuple[str, str, str, bool, bool], ...] = field(default_factory=tuple)

    @classmethod
    def capture(
        cls,
        elements: Sequence[ElementRef],
        luma_160x90: Sequence[int] | None = None,
    ) -> "ActionSnapshot":
        focused_app = ""
        focused_label = ""
        states: list[tuple[str, str, str, bool, bool]] = []
        for e in elements:
            if e.focused and not focused_app:
                focused_app = e.app_name
                focused_label = e.label
            states.append((e.app_name, e.role, e.label, bool(e.focused), bool(e.enabled)))
        luma_tuple = (
            tuple(int(v) for v in luma_160x90)
            if (luma_160x90 is not None and len(luma_160x90) == GRID_PIXELS)
            else None
        )
        return cls(
            luma_160x90=luma_tuple,
            focused_app=focused_app,
            focused_label=focused_label,
            element_states=tuple(states),
        )


class OutcomeVerifier:
    """Detect silent actuation failures (`claimed_done_but_wrong`) after executing GUI ops."""

    def __init__(self, noise_tol: int = 12) -> None:
        self._noise_tol = max(0, int(noise_tol))

    def verify(
        self,
        pre: ActionSnapshot,
        post: ActionSnapshot,
        *,
        executed_ops: int = 1,
    ) -> OutcomeVerdict:
        if executed_ops <= 0:
            return OutcomeVerdict(
                verdict="skipped",
                screen_changed=False,
                atspi_changed=False,
                detail_ko="실행된 동작이 없어 사후 검증을 생략했습니다.",
            )

        atspi_changed = (
            pre.focused_app != post.focused_app
            or pre.focused_label != post.focused_label
            or pre.element_states != post.element_states
        )

        screen_changed = False
        mean_d = 0.0
        frac = 0.0
        has_luma = (pre.luma_160x90 is not None) and (post.luma_160x90 is not None)
        if has_luma:
            assert pre.luma_160x90 is not None and post.luma_160x90 is not None
            gd = diff_gray(pre.luma_160x90, post.luma_160x90, noise_tol=self._noise_tol)
            screen_changed = gd.changed
            mean_d = gd.mean
            frac = gd.frac

        if not has_luma and not pre.element_states and not post.element_states:
            return OutcomeVerdict(
                verdict="skipped",
                screen_changed=False,
                atspi_changed=False,
                detail_ko="비교 가능한 화면·접근성 스냅샷이 없습니다.",
            )

        if not screen_changed and not atspi_changed:
            return OutcomeVerdict(
                verdict="claimed_done_but_wrong",
                screen_changed=False,
                atspi_changed=False,
                luma_mean_diff=mean_d,
                luma_changed_frac=frac,
                detail_ko="동작 완료를 보고했으나 화면 변화와 AT-SPI 상태 변화가 모두 감지되지 않았습니다.",
            )

        return OutcomeVerdict(
            verdict="verified_changed",
            screen_changed=screen_changed,
            atspi_changed=atspi_changed,
            luma_mean_diff=mean_d,
            luma_changed_frac=frac,
            detail_ko="동작 후 화면 또는 AT-SPI 상태 변화가 확인되었습니다.",
        )
