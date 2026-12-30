# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Optical celadon S-arc reticle, spring-damped ripple clamping & Cairo renderer.

Pure-Python `OpticalReticleState` clamps animation step dt, reticle rotation angle,
ripple radii/alpha, and bounded pointer trail deterministically for unit tests.
Cairo rendering draws the S-arc + crimson/indigo dual-dot rotating reticle cleanly
without importing Gtk 4.0.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any

from .models import (
    ACCENT_FG,
    ACCENT_GOLD,
    ACCENT_JADE,
    BG_0,
    BG_1,
    BORDER_HAIRLINE,
    FG_1,
    STATUS_WARN,
    hex_to_rgb_float,
)
from .pointer_motion import (
    PillMode,
    THINKING_BREATH_ALPHA_MAX,
    THINKING_BREATH_ALPHA_MIN,
)

EMBLEM_CRIMSON = "#D64545"
EMBLEM_INDIGO = "#2B6CB0"
RETICLE_OMEGA_RAD_PER_SEC: float = 2.4
RETICLE_MAX_DT_MS: float = 100.0
RETICLE_RADIUS_PX: float = 17.5
TRAIL_MAX_POINTS: int = 12
RIPPLE_MAX_RADIUS_PX: float = 48.0


@dataclass(frozen=True)
class ClampedRippleSample:
    x: float
    y: float
    outer_radius: float
    outer_alpha: float
    outer_stroke: float
    inner_radius: float | None
    inner_alpha: float
    inner_stroke: float


class OpticalReticleState:
    """Deterministic optical S-arc reticle + smooth pointer trail state."""

    def __init__(self, max_trail: int = TRAIL_MAX_POINTS) -> None:
        self.max_trail = max(2, min(32, int(max_trail)))
        self.angle_rad: float = 0.0
        self.trail: deque[tuple[float, float]] = deque(maxlen=self.max_trail)

    def reset(self) -> None:
        self.angle_rad = 0.0
        self.trail.clear()

    def step(self, dt_ms: float) -> float:
        """Advance reticle angle with clamped dt in [0, 100] ms and wrap to [0, tau)."""
        if not math.isfinite(dt_ms) or dt_ms <= 0.0:
            return self.angle_rad
        clamped_dt = min(RETICLE_MAX_DT_MS, float(dt_ms))
        self.angle_rad = (self.angle_rad + RETICLE_OMEGA_RAD_PER_SEC * (clamped_dt / 1000.0)) % math.tau
        return self.angle_rad

    def record_pointer(self, x: float, y: float) -> None:
        if not (math.isfinite(x) and math.isfinite(y)):
            return
        if self.trail:
            px, py = self.trail[-1]
            if math.hypot(x - px, y - py) < 2.0:
                return
        self.trail.append((float(x), float(y)))

    def dual_dot_offsets(self, radius: float = RETICLE_RADIUS_PX) -> tuple[tuple[float, float], tuple[float, float]]:
        """Return opposite crimson & indigo orbital dot offsets `(dx, dy)` on the reticle."""
        r = max(4.0, min(40.0, float(radius)))
        a = self.angle_rad
        crimson = (r * math.cos(a), r * math.sin(a))
        indigo = (-crimson[0], -crimson[1])
        return (crimson, indigo)

    @staticmethod
    def clamp_ripple(
        x: float,
        y: float,
        outer_radius: float,
        outer_alpha: float,
        outer_stroke: float,
        inner_radius: float | None = None,
        inner_alpha: float = 0.0,
        inner_stroke: float = 1.0,
    ) -> ClampedRippleSample:
        """Clamp spring-damped ripple parameters cleanly to safe visual bounds."""
        orad = max(2.0, min(RIPPLE_MAX_RADIUS_PX, float(outer_radius) if math.isfinite(outer_radius) else 2.0))
        oalp = max(0.0, min(1.0, float(outer_alpha) if math.isfinite(outer_alpha) else 0.0))
        ostk = max(0.5, min(6.0, float(outer_stroke) if math.isfinite(outer_stroke) else 1.0))
        irad = None
        if inner_radius is not None and math.isfinite(inner_radius):
            irad = max(1.0, min(orad, float(inner_radius)))
        ialp = max(0.0, min(1.0, float(inner_alpha) if math.isfinite(inner_alpha) else 0.0))
        istk = max(0.5, min(5.0, float(inner_stroke) if math.isfinite(inner_stroke) else 1.0))
        return ClampedRippleSample(
            x=float(x),
            y=float(y),
            outer_radius=orad,
            outer_alpha=oalp,
            outer_stroke=ostk,
            inner_radius=irad,
            inner_alpha=ialp,
            inner_stroke=istk,
        )


def draw_rounded_rect(ctx: Any, x: float, y: float, w: float, h: float, r: float) -> None:
    rad = min(r, w * 0.5, h * 0.5)
    ctx.new_sub_path()
    ctx.arc(x + w - rad, y + rad, rad, -math.pi * 0.5, 0.0)
    ctx.arc(x + w - rad, y + h - rad, rad, 0.0, math.pi * 0.5)
    ctx.arc(x + rad, y + h - rad, rad, math.pi * 0.5, math.pi)
    ctx.arc(x + rad, y + rad, rad, math.pi, math.pi * 1.5)
    ctx.close_path()


def _draw_cursor_triangle(
    ctx: Any,
    tip_x: float,
    tip_y: float,
    scale: float,
    fill: tuple[float, float, float],
    outline: tuple[float, float, float],
    accent_dot: tuple[float, float, float],
    alpha: float,
) -> None:
    if alpha <= 0.004:
        return
    s = max(0.5, min(2.5, scale))
    ctx.new_path()
    ctx.move_to(tip_x, tip_y)
    ctx.line_to(tip_x, tip_y + 20.0 * s)
    ctx.line_to(tip_x + 14.5 * s, tip_y + 14.2 * s)
    ctx.close_path()
    ctx.set_source_rgba(*fill, alpha)
    ctx.fill_preserve()
    ctx.set_source_rgba(*outline, alpha * 0.92)
    ctx.set_line_width(1.35 * min(1.5, s))
    ctx.stroke()

    ctx.new_sub_path()
    ctx.arc(tip_x + 4.8 * s, tip_y + 12.8 * s, 1.7 * s, 0.0, math.tau)
    ctx.set_source_rgba(*accent_dot, alpha)
    ctx.fill()


def _draw_optical_reticle(
    ctx: Any,
    cx: float,
    cy: float,
    reticle: OpticalReticleState,
    master: float,
    jade: tuple[float, float, float],
    gold: tuple[float, float, float],
    crimson: tuple[float, float, float],
    indigo: tuple[float, float, float],
) -> None:
    """Draw optical celadon S-arc + crimson/indigo dual-dot rotating reticle."""
    r = RETICLE_RADIUS_PX
    ang = reticle.angle_rad
    ctx.set_line_cap(1)  # CAIRO_LINE_CAP_ROUND

    # Twin opposing celadon S-ribbon orbital arcs
    ctx.new_sub_path()
    ctx.arc(cx, cy, r, ang + 0.18, ang + 1.42)
    ctx.set_source_rgba(*jade, 0.78 * master)
    ctx.set_line_width(1.85)
    ctx.stroke()

    ctx.new_sub_path()
    ctx.arc(cx, cy, r, ang + math.pi + 0.18, ang + math.pi + 1.42)
    ctx.set_source_rgba(*jade, 0.78 * master)
    ctx.set_line_width(1.85)
    ctx.stroke()

    # Subtle pale-gold inner optical gimbal arc
    ctx.new_sub_path()
    ctx.arc(cx, cy, r * 0.74, ang + 1.75, ang + 2.65)
    ctx.set_source_rgba(*gold, 0.62 * master)
    ctx.set_line_width(1.0)
    ctx.stroke()

    # Crimson & Indigo dual Taegeuk orbital dots
    (dx1, dy1), (dx2, dy2) = reticle.dual_dot_offsets(r)
    ctx.new_sub_path()
    ctx.arc(cx + dx1, cy + dy1, 2.6, 0.0, math.tau)
    ctx.set_source_rgba(*crimson, 0.94 * master)
    ctx.fill()

    ctx.new_sub_path()
    ctx.arc(cx + dx2, cy + dy2, 2.6, 0.0, math.tau)
    ctx.set_source_rgba(*indigo, 0.94 * master)
    ctx.fill()


def render_cairo_scene(ctx: Any, scene: Any) -> None:
    """Render full 60 Hz click-through DAEHAN Solace Cairo scene."""
    import cairo  # type: ignore[import-not-found]

    ctx.set_operator(cairo.OPERATOR_CLEAR)
    ctx.paint()
    ctx.set_operator(cairo.OPERATOR_OVER)
    if not scene.has_visuals():
        return

    vx, vy, vw, vh = scene.bounding_rect()
    jade = hex_to_rgb_float(ACCENT_JADE)
    gold = hex_to_rgb_float(ACCENT_GOLD)
    bg_pill = hex_to_rgb_float(BG_1)
    border = hex_to_rgb_float(BORDER_HAIRLINE)
    fg_pearl = hex_to_rgb_float(FG_1)
    ink_dark = hex_to_rgb_float(ACCENT_FG)
    outline_dark = hex_to_rgb_float(BG_0)
    amber = hex_to_rgb_float(STATUS_WARN)
    crimson = hex_to_rgb_float(EMBLEM_CRIMSON)
    indigo = hex_to_rgb_float(EMBLEM_INDIGO)

    font_setter = getattr(ctx, "select_font_face")
    font_setter("Noto Sans CJK KR", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)

    # 1. Set-of-Mark [1..N] badges
    for m in scene.marks:
        bx, by, bw, bh = m.bounds
        lx, ly = bx - vx, by - vy
        draw_rounded_rect(ctx, lx, ly, max(12, bw), max(12, bh), 6.0)
        ctx.set_source_rgba(*jade, 0.78)
        ctx.set_line_width(1.6)
        ctx.stroke()

        tag = f"[{m.mark_id}]"
        ctx.set_font_size(11.5)
        ext = ctx.text_extents(tag)
        pw, ph = max(22.0, ext.width + 10.0), 18.0
        px = max(2.0, min(vw - pw - 2.0, lx))
        py = max(2.0, ly - ph - 2.0) if ly >= ph + 4.0 else min(vh - ph - 2.0, ly + 2.0)
        draw_rounded_rect(ctx, px, py, pw, ph, 4.0)
        ctx.set_source_rgba(*jade, 0.96)
        ctx.fill_preserve()
        ctx.set_source_rgba(*gold, 0.85)
        ctx.set_line_width(1.0)
        ctx.stroke()
        ctx.set_source_rgba(*ink_dark, 1.0)
        ctx.move_to(px + (pw - ext.width) * 0.5 - ext.x_bearing, py + (ph + ext.height) * 0.5 - 1.0)
        ctx.show_text(tag)

    # 2. Spotlights
    for sp in scene.spotlights:
        bx, by, bw, bh = sp.bounds
        lx, ly = bx - vx, by - vy
        draw_rounded_rect(ctx, lx - 3.0, ly - 3.0, bw + 6.0, bh + 6.0, 10.0)
        ctx.set_source_rgba(*jade, 0.14)
        ctx.fill_preserve()
        ctx.set_source_rgba(*jade, 0.95)
        ctx.set_line_width(2.4)
        ctx.stroke()
        draw_rounded_rect(ctx, lx - 6.0, ly - 6.0, bw + 12.0, bh + 12.0, 12.0)
        ctx.set_source_rgba(*gold, 0.75)
        ctx.set_line_width(1.1)
        ctx.stroke()

        if sp.caption:
            prefix = f"{sp.step_ordinal}. " if sp.step_ordinal > 0 else ""
            cap_text = f"{prefix}{sp.caption}"
            ctx.set_font_size(12.5)
            ext = ctx.text_extents(cap_text)
            pw, ph = min(320.0, ext.width + 20.0), 28.0
            px = max(6.0, min(vw - pw - 6.0, lx))
            py = ly + bh + 10.0
            if py + ph > vh - 6.0:
                py = max(6.0, ly - ph - 10.0)
            draw_rounded_rect(ctx, px, py, pw, ph, 7.0)
            ctx.set_source_rgba(*bg_pill, 0.92)
            ctx.fill_preserve()
            ctx.set_source_rgba(*gold, 0.85)
            ctx.set_line_width(1.2)
            ctx.stroke()
            ctx.save()
            draw_rounded_rect(ctx, px + 4.0, py, max(1.0, pw - 8.0), ph, 5.0)
            ctx.clip()
            ctx.set_source_rgba(*fg_pearl, 0.98)
            ctx.move_to(px + 10.0, py + 18.5)
            ctx.show_text(cap_text)
            ctx.restore()

    # 3. Arrows
    for arr in scene.arrows:
        fx, fy = arr.from_px[0] - vx, arr.from_px[1] - vy
        tx, ty = arr.to_px[0] - vx, arr.to_px[1] - vy
        ctx.set_source_rgba(*gold, 0.95)
        ctx.set_line_width(2.5)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.move_to(fx, fy)
        ctx.line_to(tx, ty)
        ctx.stroke()
        angle = math.atan2(ty - fy, tx - fx)
        head = 11.0
        ctx.move_to(tx, ty)
        ctx.line_to(tx - head * math.cos(angle - 0.45), ty - head * math.sin(angle - 0.45))
        ctx.line_to(tx - head * math.cos(angle + 0.45), ty - head * math.sin(angle + 0.45))
        ctx.close_path()
        ctx.set_source_rgba(*jade, 0.98)
        ctx.fill()
        if arr.label:
            ctx.set_font_size(11.5)
            ext = ctx.text_extents(arr.label)
            pw, ph = ext.width + 14.0, 22.0
            mx = max(4.0, min(vw - pw - 4.0, (fx + tx - pw) * 0.5))
            my = max(4.0, min(vh - ph - 4.0, (fy + ty) * 0.5 - 26.0))
            draw_rounded_rect(ctx, mx, my, pw, ph, 6.0)
            ctx.set_source_rgba(*bg_pill, 0.92)
            ctx.fill_preserve()
            ctx.set_source_rgba(*border, 0.95)
            ctx.set_line_width(1.0)
            ctx.stroke()
            ctx.set_source_rgba(*fg_pearl, 0.98)
            ctx.move_to(mx + 7.0, my + 15.0)
            ctx.show_text(arr.label)

    # 4. Smooth Pointer Trail + Active Optical Reticle + SpringCursor Slots
    trail_pts = list(scene.reticle.trail)
    if len(trail_pts) >= 2:
        total = len(trail_pts) - 1
        for i in range(total):
            x0, y0 = trail_pts[i][0] - vx, trail_pts[i][1] - vy
            x1, y1 = trail_pts[i + 1][0] - vx, trail_pts[i + 1][1] - vy
            frac = float(i + 1) / float(total)
            ctx.move_to(x0, y0)
            ctx.line_to(x1, y1)
            ctx.set_source_rgba(*jade, 0.34 * frac)
            ctx.set_line_width(1.0 + 1.8 * frac)
            ctx.stroke()

    for slot in scene.pool.active_slots():
        core = slot.core
        master = core.master_alpha()
        if master <= 0.002 or not core.cursor.initialized:
            continue
        cx, cy = core.cursor.x - vx, core.cursor.y - vy

        for rip in core.active_ripples():
            clamped = OpticalReticleState.clamp_ripple(
                rip.x - vx,
                rip.y - vy,
                rip.outer.radius,
                rip.outer.alpha,
                rip.outer.stroke_width,
                rip.inner.radius if rip.inner is not None else None,
                rip.inner.alpha if rip.inner is not None else 0.0,
                rip.inner.stroke_width if rip.inner is not None else 1.0,
            )
            ctx.new_sub_path()
            ctx.arc(clamped.x, clamped.y, clamped.outer_radius, 0.0, math.tau)
            ctx.set_source_rgba(*jade, clamped.outer_alpha * master)
            ctx.set_line_width(clamped.outer_stroke)
            ctx.stroke()
            if clamped.inner_radius is not None:
                ctx.new_sub_path()
                ctx.arc(clamped.x, clamped.y, clamped.inner_radius, 0.0, math.tau)
                ctx.set_source_rgba(*fg_pearl, clamped.inner_alpha * master)
                ctx.set_line_width(clamped.inner_stroke)
                ctx.stroke()

        _draw_optical_reticle(ctx, cx, cy, scene.reticle, master, jade, gold, crimson, indigo)
        for g in reversed(core.motion_blur()):
            _draw_cursor_triangle(ctx, cx + g.dx, cy + g.dy, g.scale, jade, outline_dark, jade, g.alpha * master)
        _draw_cursor_triangle(ctx, cx, cy, core.cursor_scale(), fg_pearl, outline_dark, jade, master)

        pill = core.active_pill()
        if pill is not None:
            ctx.set_font_size(12.0)
            ext = ctx.text_extents(pill.text)
            pw, ph = max(56.0, min(180.0, ext.width + 32.0)), 26.0
            px = cx + 18.0 if cx + 18.0 + pw <= vw - 6.0 else cx - 10.0 - pw
            px = max(6.0, min(vw - pw - 6.0, px))
            py = cy + 20.0 if cy + 20.0 + ph <= vh - 6.0 else cy - 10.0 - ph
            py = max(6.0, min(vh - ph - 6.0, py))
            draw_rounded_rect(ctx, px, py, pw, ph, 6.0)
            ctx.set_source_rgba(*bg_pill, 0.92 * master)
            ctx.fill_preserve()
            ctx.set_source_rgba(*(amber if pill.locked else border), 0.95 * master)
            ctx.set_line_width(1.1)
            ctx.stroke()

            icon_x, icon_y = px + 11.0, py + ph * 0.5
            if pill.locked:
                ctx.set_source_rgba(*amber, master)
                ctx.arc(icon_x, icon_y - 2.2, 2.6, math.pi, 0.0)
                ctx.set_line_width(1.3)
                ctx.stroke()
                draw_rounded_rect(ctx, icon_x - 3.6, icon_y - 1.5, 7.2, 5.5, 1.2)
                ctx.fill()
            elif pill.mode is PillMode.THINKING:
                b = max(THINKING_BREATH_ALPHA_MIN, min(THINKING_BREATH_ALPHA_MAX, core.thinking_breath_alpha()))
                ctx.new_sub_path()
                ctx.arc(icon_x, icon_y, 2.6, 0.0, math.tau)
                ctx.set_source_rgba(*jade, b * master)
                ctx.fill()
            else:
                ctx.new_sub_path()
                ctx.arc(icon_x, icon_y, 2.6, 0.0, math.tau)
                ctx.set_source_rgba(*jade, master)
                ctx.fill()

            ctx.save()
            draw_rounded_rect(ctx, px + 19.0, py, max(1.0, pw - 23.0), ph, 4.0)
            ctx.clip()
            ctx.set_source_rgba(*(amber if pill.locked else fg_pearl), 0.96 * master)
            ctx.move_to(px + 21.0, py + 17.0)
            ctx.show_text(pill.text)
            ctx.restore()

    # 5. Top-right HUD pill
    if scene.hud_visible:
        pm = scene.primary_monitor()
        hud_text = f"DAEHAN SOLACE · {scene.hud_mode} · ESC×2 STOP"
        ctx.set_font_size(11.5)
        ext = ctx.text_extents(hud_text)
        pw, ph = ext.width + 28.0, 26.0
        px = (pm.x - vx) + pm.width - pw - 16.0
        py = (pm.y - vy) + 40.0
        draw_rounded_rect(ctx, px, py, pw, ph, 7.0)
        ctx.set_source_rgba(*bg_pill, 0.92)
        ctx.fill_preserve()
        ctx.set_source_rgba(*gold, 0.72)
        ctx.set_line_width(1.0)
        ctx.stroke()
        ctx.new_sub_path()
        ctx.arc(px + 10.0, py + ph * 0.5, 3.0, 0.0, math.tau)
        ctx.set_source_rgba(*jade, 1.0)
        ctx.fill()
        ctx.set_source_rgba(*fg_pearl, 0.96)
        ctx.move_to(px + 19.0, py + 17.0)
        ctx.show_text(hud_text)
