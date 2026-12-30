# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Live segmented telemetry gauges, rolling sparklines & status pills for DAEHAN Solace.

Pure-Python math/models run deterministically headlessly; optional GTK4/Cairo
renderers gracefully degrade when GTK4 is absent or mocked in unit tests.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any

from .models import (
    ACCENT_GOLD,
    ACCENT_JADE,
    BG_0,
    BG_1,
    BORDER_HAIRLINE,
    FG_1,
    FG_2,
    STATUS_ERR,
    STATUS_OK,
    STATUS_STALE,
    STATUS_WARN,
    SafetyState,
    SolaceMode,
    SolaceStatus,
    hex_to_rgb_float,
)

VRAM_RESERVE_FLOOR_PCT: float = 12.0
VRAM_RESERVE_WARN_PCT: float = 18.0
PSI_10MS_WARN_PCT: float = 25.0
PSI_10MS_ERR_PCT: float = 50.0
KV_FREE_WARN_PCT: float = 20.0
KV_FREE_ERR_PCT: float = 10.0


def clamp_finite(value: float, lo: float, hi: float, default: float | None = None) -> float:
    """Clamp `value` into `[lo, hi]`, returning `default` (or `lo`) for NaN/Inf."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return lo if default is None else default
    if not math.isfinite(v):
        return lo if default is None else default
    return max(lo, min(hi, v))


@dataclass(frozen=True)
class SegmentedGaugeSnapshot:
    key: str
    label: str
    value: float
    min_value: float
    max_value: float
    unit: str
    ratio: float
    segments: int
    lit_segments: int
    severity: str  # "ok" | "warn" | "err" | "stale"
    accent_hex: str
    display_text: str


class SegmentedGaugeModel:
    """Pure-Python segmented telemetry gauge with threshold-aware Najeon severity."""

    def __init__(
        self,
        key: str,
        label: str,
        *,
        min_value: float = 0.0,
        max_value: float = 100.0,
        unit: str = "%",
        segments: int = 12,
        warn_threshold: float | None = None,
        err_threshold: float | None = None,
        higher_is_better: bool = True,
    ) -> None:
        self.key = key
        self.label = label
        self.min_value = float(min_value)
        self.max_value = max(self.min_value + 1e-6, float(max_value))
        self.unit = unit
        self.segments = max(4, min(32, int(segments)))
        self.warn_threshold = warn_threshold
        self.err_threshold = err_threshold
        self.higher_is_better = bool(higher_is_better)
        self._value: float | None = None

    @property
    def value(self) -> float | None:
        return self._value

    def update(self, raw_value: float | None) -> SegmentedGaugeSnapshot:
        if raw_value is None:
            self._value = None
        else:
            try:
                f = float(raw_value)
            except (TypeError, ValueError):
                f = float("nan")
            self._value = clamp_finite(f, self.min_value, self.max_value) if math.isfinite(f) else None
        return self.snapshot()

    def _severity(self, val: float | None) -> tuple[str, str]:
        if val is None:
            return ("stale", STATUS_STALE)
        if self.higher_is_better:
            if self.err_threshold is not None and val < self.err_threshold:
                return ("err", STATUS_ERR)
            if self.warn_threshold is not None and val < self.warn_threshold:
                return ("warn", STATUS_WARN)
            return ("ok", STATUS_OK)
        if self.err_threshold is not None and val >= self.err_threshold:
            return ("err", STATUS_ERR)
        if self.warn_threshold is not None and val >= self.warn_threshold:
            return ("warn", STATUS_WARN)
        return ("ok", STATUS_OK)

    def snapshot(self) -> SegmentedGaugeSnapshot:
        val = self._value
        sev, color = self._severity(val)
        if val is None:
            ratio = 0.0
            lit = 0
            text = f"-- {self.unit}".strip()
            v_num = self.min_value
        else:
            span = self.max_value - self.min_value
            ratio = clamp_finite((val - self.min_value) / span, 0.0, 1.0)
            lit = int(round(ratio * self.segments))
            if ratio > 0.0 and lit == 0:
                lit = 1
            lit = max(0, min(self.segments, lit))
            text = f"{val:.1f} {self.unit}".strip() if self.unit != "%" else f"{val:.1f}%"
            v_num = val
        return SegmentedGaugeSnapshot(
            key=self.key,
            label=self.label,
            value=v_num,
            min_value=self.min_value,
            max_value=self.max_value,
            unit=self.unit,
            ratio=ratio,
            segments=self.segments,
            lit_segments=lit,
            severity=sev,
            accent_hex=color,
            display_text=text,
        )


class SparklineSeries:
    """Bounded rolling sparkline ring buffer producing normalized SVG/Cairo coordinates."""

    def __init__(
        self,
        capacity: int = 32,
        *,
        min_floor: float = 0.0,
        max_ceiling: float | None = None,
    ) -> None:
        self.capacity = max(4, min(256, int(capacity)))
        self.min_floor = float(min_floor)
        self.max_ceiling = float(max_ceiling) if max_ceiling is not None else None
        self._samples: deque[float] = deque(maxlen=self.capacity)

    def push(self, raw_value: float) -> float | None:
        try:
            f = float(raw_value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(f):
            return None
        val = max(self.min_floor, f)
        if self.max_ceiling is not None:
            val = min(self.max_ceiling, val)
        self._samples.append(val)
        return val

    def samples(self) -> list[float]:
        return list(self._samples)

    def clear(self) -> None:
        self._samples.clear()

    def latest(self) -> float | None:
        return self._samples[-1] if self._samples else None

    def normalized_points(self, width: float, height: float, pad: float = 2.0) -> list[tuple[float, float]]:
        """Project rolling samples into `(x, y)` coordinates inside `[pad, w-pad] x [pad, h-pad]`."""
        w = max(4.0, float(width))
        h = max(4.0, float(height))
        p = max(0.0, min(pad, min(w, h) * 0.25))
        pts = list(self._samples)
        if not pts:
            return []
        lo = min(self.min_floor, min(pts))
        hi = max(pts)
        if self.max_ceiling is not None:
            hi = max(hi, self.max_ceiling)
        span = max(1e-6, hi - lo)
        inner_w = max(1.0, w - 2.0 * p)
        inner_h = max(1.0, h - 2.0 * p)
        if len(pts) == 1:
            y = p + inner_h * (1.0 - clamp_finite((pts[0] - lo) / span, 0.0, 1.0))
            return [(p, y), (p + inner_w, y)]
        step_x = inner_w / float(len(pts) - 1)
        out: list[tuple[float, float]] = []
        for idx, val in enumerate(pts):
            norm = clamp_finite((val - lo) / span, 0.0, 1.0)
            x = p + idx * step_x
            y = p + inner_h * (1.0 - norm)
            out.append((x, y))
        return out


@dataclass(frozen=True)
class StatusPillSpec:
    key: str
    text: str
    severity: str  # "ok" | "warn" | "err" | "stale"
    accent_hex: str


class TelemetryDeckModel:
    """Owns the 4 live hardware/runtime gauges, rolling sparklines & agent/mode status pills."""

    def __init__(self, sparkline_capacity: int = 24) -> None:
        self.vram_gauge = SegmentedGaugeModel(
            "vram",
            "VRAM Reserve",
            min_value=0.0,
            max_value=100.0,
            unit="%",
            segments=12,
            warn_threshold=VRAM_RESERVE_WARN_PCT,
            err_threshold=VRAM_RESERVE_FLOOR_PCT,
            higher_is_better=True,
        )
        self.psi_gauge = SegmentedGaugeModel(
            "psi",
            "10ms PSI",
            min_value=0.0,
            max_value=100.0,
            unit="%",
            segments=12,
            warn_threshold=PSI_10MS_WARN_PCT,
            err_threshold=PSI_10MS_ERR_PCT,
            higher_is_better=False,
        )
        self.kv_gauge = SegmentedGaugeModel(
            "kv",
            "32K RHT_INT8 KV",
            min_value=0.0,
            max_value=100.0,
            unit="%",
            segments=12,
            warn_threshold=KV_FREE_WARN_PCT,
            err_threshold=KV_FREE_ERR_PCT,
            higher_is_better=True,
        )
        self.tps_gauge = SegmentedGaugeModel(
            "tps",
            "Throughput",
            min_value=0.0,
            max_value=150.0,
            unit="tok/s",
            segments=12,
            warn_threshold=20.0,
            err_threshold=5.0,
            higher_is_better=True,
        )
        self.vram_spark = SparklineSeries(sparkline_capacity, min_floor=0.0, max_ceiling=100.0)
        self.psi_spark = SparklineSeries(sparkline_capacity, min_floor=0.0, max_ceiling=100.0)
        self.kv_spark = SparklineSeries(sparkline_capacity, min_floor=0.0, max_ceiling=100.0)
        self.tps_spark = SparklineSeries(sparkline_capacity, min_floor=0.0, max_ceiling=150.0)
        self.connected: bool = False
        self.mode: SolaceMode = SolaceMode.GUIDE_ONLY
        self.safety_state: SafetyState = SafetyState.DISCONNECTED
        self.backend_kind: str = "offline"

    def ingest_status(
        self,
        status: SolaceStatus,
        *,
        mode: SolaceMode,
        safety_state: SafetyState,
        psi_10ms_pct: float | None = None,
        kv_free_pct: float | None = None,
    ) -> dict[str, SegmentedGaugeSnapshot]:
        self.connected = bool(status.connected)
        self.mode = mode
        self.safety_state = safety_state
        self.backend_kind = status.backend_kind or ("local" if status.connected else "offline")

        vram_val = status.vram_free_pct if status.connected else None
        raw_tps = status.decode_tok_s if status.decode_tok_s is not None else status.tokens_per_sec
        tps_val = raw_tps if status.connected else None
        eff_psi = (psi_10ms_pct if psi_10ms_pct is not None else status.psi_10ms_pct) if status.connected else None
        eff_kv = (kv_free_pct if kv_free_pct is not None else status.kv_free_pct) if status.connected else None

        snaps = {
            "vram": self.vram_gauge.update(vram_val),
            "psi": self.psi_gauge.update(eff_psi),
            "kv": self.kv_gauge.update(eff_kv),
            "tps": self.tps_gauge.update(tps_val),
        }
        if vram_val is not None:
            self.vram_spark.push(vram_val)
        if eff_psi is not None:
            self.psi_spark.push(eff_psi)
        if eff_kv is not None:
            self.kv_spark.push(eff_kv)
        if tps_val is not None:
            self.tps_spark.push(tps_val)
        return snaps

    def snapshots(self) -> dict[str, SegmentedGaugeSnapshot]:
        return {
            "vram": self.vram_gauge.snapshot(),
            "psi": self.psi_gauge.snapshot(),
            "kv": self.kv_gauge.snapshot(),
            "tps": self.tps_gauge.snapshot(),
        }

    def status_pills(self) -> list[StatusPillSpec]:
        mode_sev = "ok" if self.mode is SolaceMode.GUIDE_ONLY else ("warn" if self.mode is SolaceMode.CO_PILOT else "ok")
        mode_hex = ACCENT_JADE if mode_sev == "ok" else ACCENT_GOLD

        if self.safety_state is SafetyState.E_STOP:
            safe_pill = StatusPillSpec("safety", "E-STOP", "err", STATUS_ERR)
        elif self.safety_state is SafetyState.AWAITING_APPROVAL:
            safe_pill = StatusPillSpec("safety", "APPROVAL", "warn", STATUS_WARN)
        elif self.safety_state is SafetyState.PREEMPTED:
            safe_pill = StatusPillSpec("safety", "YIELD", "warn", STATUS_WARN)
        elif not self.connected:
            safe_pill = StatusPillSpec("safety", "OFFLINE", "stale", STATUS_STALE)
        else:
            safe_pill = StatusPillSpec("safety", "AIR-GAP OK", "ok", STATUS_OK)

        agent_pill = StatusPillSpec(
            "agent",
            f"FLEET · {self.backend_kind.upper()[:10]}",
            "ok" if self.connected else "stale",
            ACCENT_JADE if self.connected else STATUS_STALE,
        )
        return [
            StatusPillSpec("mode", self.mode.hud_tag(), mode_sev, mode_hex),
            safe_pill,
            agent_pill,
        ]


def draw_segmented_gauge_cairo(
    ctx: Any,
    width: float,
    height: float,
    snap: SegmentedGaugeSnapshot,
    spark: SparklineSeries | None = None,
) -> None:
    """Render segmented gauge + optional rolling sparkline onto a Cairo context."""
    bg = hex_to_rgb_float(BG_0)
    track = hex_to_rgb_float(BORDER_HAIRLINE)
    accent = hex_to_rgb_float(snap.accent_hex)
    gold = hex_to_rgb_float(ACCENT_GOLD)
    fg = hex_to_rgb_float(FG_1)
    muted = hex_to_rgb_float(FG_2)

    ctx.set_source_rgba(*bg, 0.0)
    ctx.paint()

    seg_y = 2.0
    seg_h = max(6.0, min(9.0, height * 0.28))
    gap = 2.5
    seg_w = max(2.0, (width - gap * (snap.segments - 1)) / float(snap.segments))

    for i in range(snap.segments):
        x = i * (seg_w + gap)
        ctx.rectangle(x, seg_y, seg_w, seg_h)
        if i < snap.lit_segments:
            col = gold if (i == snap.segments - 1 and snap.severity == "ok") else accent
            ctx.set_source_rgba(*col, 0.94)
        else:
            ctx.set_source_rgba(*track, 0.65)
        ctx.fill()

    if spark is not None and height >= 24.0:
        sp_top = seg_y + seg_h + 4.0
        sp_h = max(6.0, height - sp_top - 2.0)
        pts = spark.normalized_points(width, sp_h, pad=1.5)
        if len(pts) >= 2:
            ctx.new_path()
            ctx.move_to(pts[0][0], sp_top + pts[0][1])
            for px, py in pts[1:]:
                ctx.line_to(px, sp_top + py)
            ctx.set_source_rgba(*accent, 0.85)
            ctx.set_line_width(1.4)
            ctx.stroke()
            lx, ly = pts[-1]
            ctx.new_sub_path()
            ctx.arc(lx, sp_top + ly, 2.2, 0.0, math.tau)
            ctx.set_source_rgba(*fg, 0.95)
            ctx.fill()
        else:
            ctx.set_source_rgba(*muted, 0.35)
            ctx.set_line_width(1.0)
            ctx.move_to(0.0, sp_top + sp_h * 0.5)
            ctx.line_to(width, sp_top + sp_h * 0.5)
            ctx.stroke()


def build_telemetry_deck_widget(gtk_mod: Any, deck: TelemetryDeckModel) -> tuple[Any, Any]:
    """Build a compact 2x2 GTK4 telemetry gauge + sparkline deck and return `(widget, refresh_fn)`."""
    outer = gtk_mod.Box(orientation=gtk_mod.Orientation.VERTICAL, spacing=6)
    outer.add_css_class("solace-telemetry-deck")

    pill_row = gtk_mod.Box(orientation=gtk_mod.Orientation.HORIZONTAL, spacing=6)
    pill_labels: dict[str, Any] = {}
    for p in deck.status_pills():
        lbl = gtk_mod.Label(label=p.text)
        lbl.add_css_class("solace-status-pill")
        lbl.add_css_class("numeric")
        pill_labels[p.key] = lbl
        pill_row.append(lbl)
    outer.append(pill_row)

    grid = gtk_mod.Grid()
    grid.set_column_spacing(8)
    grid.set_row_spacing(6)
    grid.set_column_homogeneous(True)

    cells: list[tuple[str, Any, Any, SparklineSeries]] = []
    specs = [
        ("vram", deck.vram_spark, 0, 0),
        ("psi", deck.psi_spark, 1, 0),
        ("kv", deck.kv_spark, 0, 1),
        ("tps", deck.tps_spark, 1, 1),
    ]
    for key, spark, col, row in specs:
        card = gtk_mod.Box(orientation=gtk_mod.Orientation.VERTICAL, spacing=3)
        card.add_css_class("solace-gauge-cell")
        hdr = gtk_mod.Box(orientation=gtk_mod.Orientation.HORIZONTAL, spacing=4)
        snap = deck.snapshots()[key]
        lbl_name = gtk_mod.Label(label=snap.label)
        lbl_name.add_css_class("solace-gauge-name")
        lbl_name.set_xalign(0.0)
        lbl_name.set_hexpand(True)
        lbl_val = gtk_mod.Label(label=snap.display_text)
        lbl_val.add_css_class("solace-gauge-val")
        lbl_val.add_css_class("numeric")
        hdr.append(lbl_name)
        hdr.append(lbl_val)
        card.append(hdr)

        area = gtk_mod.DrawingArea()
        area.set_content_height(30)
        area.set_hexpand(True)
        area.set_draw_func(
            lambda _a, ctx, w, h, _k=key, _sp=spark: draw_segmented_gauge_cairo(
                ctx, float(w), float(h), deck.snapshots()[_k], _sp
            )
        )
        card.append(area)
        grid.attach(card, col, row, 1, 1)
        cells.append((key, lbl_val, area, spark))

    outer.append(grid)

    def _refresh() -> None:
        snaps = deck.snapshots()
        for key, lbl_val, area, _sp in cells:
            lbl_val.set_text(snaps[key].display_text)
            area.queue_draw()
        for p in deck.status_pills():
            lbl = pill_labels.get(p.key)
            if lbl is None:
                continue
            lbl.set_text(p.text)
            for cls_name in ("sev-ok", "sev-warn", "sev-err", "sev-stale"):
                lbl.remove_css_class(cls_name)
            lbl.add_css_class(f"sev-{p.severity}")

    _refresh()
    return (outer, _refresh)
