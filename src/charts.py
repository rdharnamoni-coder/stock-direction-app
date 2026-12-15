# Written with help from Claude (Anthropic) as a coding assistant, Dec 2026; read, run and tested by the author. See README > Credits.
"""Server-side SVG graphics, so the page needs no JavaScript library and no internet.

Animation is pure CSS (static/style.css); every element's resting state is its final state, so the
graphics are complete when motion is turned off (prefers-reduced-motion) or the page is printed.
"""
from __future__ import annotations

import math
from html import escape

import numpy as np
import pandas as pd

GLOW = ('<filter id="gglow" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="4" result="b"/>'
        '<feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>')


def gauge_svg(p_up: float, label: str) -> str:
    """Half-dial from 0% (certain DOWN) to 100% (certain UP). The needle sweeps to P(UP); the bright arc shows the
    distance from the 50% coin-flip mark, which is what matters for a weak signal."""
    cx, cy, r = 160, 150, 118

    def pt(frac, rad):
        a = math.pi * (1 - frac)                       # 0 -> left, 1 -> right
        return cx + rad * math.cos(a), cy - rad * math.sin(a)

    def arc(f0, f1, rad):
        (x0, y0), (x1, y1) = pt(f0, rad), pt(f1, rad)
        sweep = 1 if f1 >= f0 else 0
        return f"M{x0:.1f} {y0:.1f} A{rad} {rad} 0 0 {sweep} {x1:.1f} {y1:.1f}"

    ticks = "".join(
        f'<line x1="{pt(f, r - 20)[0]:.1f}" y1="{pt(f, r - 20)[1]:.1f}" x2="{pt(f, r - 9)[0]:.1f}" '
        f'y2="{pt(f, r - 9)[1]:.1f}" class="g-tick{" g-mid" if f == 0.5 else ""}"/>'
        for f in [i / 10 for i in range(11)])
    side = "up" if label == "UP" else "down"
    angle = (p_up - 0.5) * 180                          # 0 deg = pointing at the 50% mark
    value_arc = (f'<path d="{arc(0.5, p_up, r)}" class="g-value {side}" pathLength="1"/>'
                 if abs(p_up - 0.5) > 0.002 else "")
    return (
        f'<svg viewBox="0 -14 320 254" class="gauge" role="img" aria-label="P(UP) {p_up:.1%}">'
        f'<defs><linearGradient id="gg" x1="0" x2="1"><stop offset="0" stop-color="#FF5C7A"/>'
        f'<stop offset=".5" stop-color="#3A4670"/><stop offset="1" stop-color="#2DE1A6"/></linearGradient>{GLOW}</defs>'
        f'<path d="{arc(0, 1, r)}" class="g-track"/>'
        f'<path d="{arc(0, 1, r)}" stroke="url(#gg)" class="g-arc"/>'
        f'{value_arc}{ticks}'
        f'<text x="{cx}" y="{cy - r - 20}" class="g-flip" text-anchor="middle">50% coin flip</text>'
        f'<g class="g-needle-g" style="--a: {angle:.2f}deg">'
        f'<line x1="{cx}" y1="{cy}" x2="{cx}" y2="{cy - r + 28}" class="g-needle {side}"/>'
        f'<circle cx="{cx}" cy="{cy - r + 28}" r="4.5" class="g-tip {side}"/></g>'
        f'<circle cx="{cx}" cy="{cy}" r="9" class="g-hub {side}"/>'
        f'<text x="{cx}" y="{cy + 60}" class="g-val {side}" text-anchor="middle">'
        f'<tspan data-count="{p_up * 100:.1f}" data-dec="1">{p_up * 100:.1f}</tspan>%</text>'
        f'<text x="{cx}" y="{cy + 82}" class="g-cap" text-anchor="middle">probability of UP</text>'
        f'<text x="{pt(0, r)[0]:.0f}" y="{cy + 24}" class="g-end" text-anchor="middle">0% DOWN</text>'
        f'<text x="{pt(1, r)[0]:.0f}" y="{cy + 24}" class="g-end" text-anchor="middle">100% UP</text>'
        f'</svg>')


def _diverging(z: float) -> str:
    """Blue below the training mean, red above, as in the Milestone 2 notebook, with a dark middle for a dark page."""
    t = max(-1.0, min(1.0, z / 3.0))
    mid, end = (30, 39, 72), ((255, 92, 122) if t > 0 else (78, 125, 255))
    w = abs(t) ** 0.8                                     # lifts small values so the texture stays visible
    return "#{:02x}{:02x}{:02x}".format(*(round(m + (e - m) * w) for m, e in zip(mid, end)))


def heatmap_svg(window: np.ndarray, features: list[str], dates: list[str]) -> str:
    """The exact scaled input the model reads: features x days, red = above the training mean, blue = below."""
    L, F = window.shape
    cw, ch, left, top = 15, 15, 112, 8
    w, h = left + L * cw + 8, top + F * ch + 32
    cells = []
    for j in range(F):
        for i in range(L):
            z = float(window[i, j])
            cells.append(f'<rect x="{left + i * cw}" y="{top + j * ch}" width="{cw - 2}" height="{ch - 2}" rx="2.5" '
                         f'fill="{_diverging(z)}" class="hm-c" style="--i:{i + j // 3}">'
                         f'<title>{escape(features[j])} on {escape(dates[i])}: z = {z:+.2f}</title></rect>')
    labels = "".join(f'<text x="{left - 8}" y="{top + j * ch + 11.5}" class="hm-lbl" text-anchor="end">{escape(f)}</text>'
                     for j, f in enumerate(features))
    axis = (f'<text x="{left}" y="{h - 8}" class="hm-lbl">{escape(dates[0])}</text>'
            f'<text x="{left + L * cw - 2}" y="{h - 8}" class="hm-lbl" text-anchor="end">{escape(dates[-1])} (day t)</text>')
    return f'<svg viewBox="0 0 {w} {h}" class="heatmap" role="img" aria-label="Model input window">{"".join(cells)}{labels}{axis}</svg>'


def price_chart_svg(closes: pd.DataFrame, lookback: int, width: int = 720, height: int = 230) -> str:
    """Line chart of recent closes with the model's input window shaded; the line draws itself on load."""
    d = closes.reset_index(drop=True)
    if len(d) < 2:
        return ""
    pad_l, pad_r, pad_t, pad_b = 60, 16, 14, 28
    w, h = width - pad_l - pad_r, height - pad_t - pad_b
    lo, hi = float(d["close"].min()), float(d["close"].max())
    span = (hi - lo) or 1.0
    lo, hi = lo - 0.06 * span, hi + 0.06 * span
    x = lambda i: pad_l + w * i / (len(d) - 1)          # noqa: E731
    y = lambda v: pad_t + h * (1 - (v - lo) / (hi - lo))  # noqa: E731
    pts = [f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(d["close"])]
    path = "M" + " L".join(pts)
    area = f"{x(0):.1f},{pad_t + h} " + " ".join(pts) + f" {x(len(d) - 1):.1f},{pad_t + h}"
    x0 = x(max(0, len(d) - lookback))
    xe, ye = x(len(d) - 1), y(d["close"].iloc[-1])
    parts = [f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" aria-label="Recent closing prices">',
             '<defs><linearGradient id="pa" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="#36C5F0" stop-opacity=".26"/>'
             '<stop offset="1" stop-color="#36C5F0" stop-opacity="0"/></linearGradient>'
             '<linearGradient id="cl" x1="0" x2="1"><stop offset="0" stop-color="#7C6CFF"/><stop offset="1" stop-color="#36C5F0"/></linearGradient></defs>',
             f'<rect x="{x0:.1f}" y="{pad_t}" width="{pad_l + w - x0:.1f}" height="{h}" class="c-window"/>',
             f'<text x="{x0 + 8:.1f}" y="{pad_t + h - 9}" class="c-lbl">Model input, last {lookback} days</text>']
    for frac in (0, 0.5, 1):
        v = lo + (hi - lo) * frac
        parts.append(f'<line x1="{pad_l}" x2="{pad_l + w}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="c-grid"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{y(v) + 4:.1f}" class="c-axis" text-anchor="end">{v:,.2f}</text>')
    for i, anchor in ((0, "start"), (len(d) - 1, "end")):
        parts.append(f'<text x="{x(i):.1f}" y="{height - 8}" class="c-axis" text-anchor="{anchor}">'
                     f'{escape(pd.Timestamp(d["date"].iloc[i]).date().isoformat())}</text>')
    parts += [f'<polygon points="{area}" fill="url(#pa)" class="c-area"/>', f'<path d="{path}" class="c-line" pathLength="1"/>',
              f'<circle cx="{xe:.1f}" cy="{ye:.1f}" r="5" class="c-dot"/>', f'<circle cx="{xe:.1f}" cy="{ye:.1f}" r="5" class="c-ring"/>',
              "</svg>"]
    return "".join(parts)
