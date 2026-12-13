"""Deterministic, publication-ready SVG rendering.

No plotting library is used.  Every coordinate is snapped to six decimal
places before being formatted to two, which removes the last-bit differences
that floating point arithmetic can introduce between platforms and makes the
generated files byte-for-byte reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass

from .mediation import MediationResult
from .sensitivity import SensitivityResult

__all__ = ["render_mediation_svg", "render_sensitivity_svg"]

INK = "#1f2933"
MUTED = "#52606d"
GRID = "#d9e2ec"
ACCENT = "#2563eb"
ACCENT_SOFT = "#2563eb"
TEAL = "#0f766e"
NEGATIVE = "#b91c1c"
PANEL = "#f5f7fa"


def _snap(value: float) -> float:
    snapped = round(float(value), 6)
    if snapped == 0.0:
        return 0.0
    return snapped


def fmt(value: float) -> str:
    """Format a coordinate with deterministic snapping and two decimals."""

    return f"{_snap(value):.2f}"


def num(value: float, places: int = 3) -> str:
    """Format a reported number with a fixed number of decimals."""

    if value != value:  # NaN
        return "n/a"
    return f"{_snap(value):.{places}f}"


def esc(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


@dataclass
class _Bar:
    label: str
    estimate: float
    low: float
    high: float


class _Canvas:
    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self._parts: list[str] = []

    def add(self, fragment: str) -> None:
        self._parts.append(fragment)

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        fill: str,
        stroke: str | None = None,
        stroke_width: float = 1.0,
        rx: float = 0.0,
        opacity: float | None = None,
    ) -> None:
        attrs = [
            f'x="{fmt(x)}"',
            f'y="{fmt(y)}"',
            f'width="{fmt(w)}"',
            f'height="{fmt(h)}"',
            f'fill="{fill}"',
        ]
        if rx:
            attrs.append(f'rx="{fmt(rx)}"')
        if stroke is not None:
            attrs.append(f'stroke="{stroke}"')
            attrs.append(f'stroke-width="{fmt(stroke_width)}"')
        if opacity is not None:
            attrs.append(f'fill-opacity="{fmt(opacity)}"')
        self.add(f"<rect {' '.join(attrs)}/>")

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        stroke: str = INK,
        width: float = 1.0,
        dash: str | None = None,
        marker_end: bool = False,
    ) -> None:
        attrs = [
            f'x1="{fmt(x1)}"',
            f'y1="{fmt(y1)}"',
            f'x2="{fmt(x2)}"',
            f'y2="{fmt(y2)}"',
            f'stroke="{stroke}"',
            f'stroke-width="{fmt(width)}"',
        ]
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        if marker_end:
            attrs.append('marker-end="url(#arrow)"')
        self.add(f"<line {' '.join(attrs)}/>")

    def path(
        self,
        d: str,
        *,
        fill: str = "none",
        stroke: str | None = None,
        width: float = 1.0,
        opacity: float | None = None,
        dash: str | None = None,
    ) -> None:
        attrs = [f'd="{d}"', f'fill="{fill}"']
        if opacity is not None:
            attrs.append(f'fill-opacity="{fmt(opacity)}"')
        if stroke is not None:
            attrs.append(f'stroke="{stroke}"')
            attrs.append(f'stroke-width="{fmt(width)}"')
            attrs.append('stroke-linejoin="round"')
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        self.add(f"<path {' '.join(attrs)}/>")

    def text(
        self,
        x: float,
        y: float,
        value: str,
        *,
        size: float = 12.0,
        fill: str = INK,
        anchor: str = "start",
        weight: str = "normal",
        italic: bool = False,
    ) -> None:
        attrs = [
            f'x="{fmt(x)}"',
            f'y="{fmt(y)}"',
            f'font-size="{fmt(size)}"',
            f'fill="{fill}"',
            f'text-anchor="{anchor}"',
        ]
        if weight != "normal":
            attrs.append(f'font-weight="{weight}"')
        if italic:
            attrs.append('font-style="italic"')
        self.add(f"<text {' '.join(attrs)}>{esc(value)}</text>")

    def to_string(self) -> str:
        head = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" '
            f'height="{self.height}" viewBox="0 0 {self.width} {self.height}" '
            'role="img" font-family="DejaVu Sans, Helvetica, Arial, sans-serif">\n'
            "<defs>\n"
            '<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" '
            'markerWidth="7" markerHeight="7" orient="auto-start-reverse">\n'
            f'<path d="M0,0 L10,5 L0,10 z" fill="{MUTED}"/>\n'
            "</marker>\n"
            "</defs>\n"
        )
        body = "\n".join(self._parts)
        return f"{head}{body}\n</svg>\n"


def _nice_ticks(low: float, high: float, count: int = 5) -> list[float]:
    if high <= low:
        return [low]
    raw = (high - low) / (count - 1)
    magnitude = 10 ** _floor_log10(raw)
    for mult in (1.0, 2.0, 2.5, 5.0, 10.0):
        step = mult * magnitude
        if step >= raw:
            break
    first = _ceil_to(low, step)
    ticks = []
    value = first
    while value <= high + 1e-12:
        ticks.append(round(value, 10))
        value += step
    return ticks


def _floor_log10(value: float) -> int:
    import math

    if value <= 0.0:  # pragma: no cover - defensive
        return 0
    return int(math.floor(math.log10(value)))


def _ceil_to(value: float, step: float) -> float:
    import math

    return math.ceil(value / step - 1e-12) * step


def render_mediation_svg(result: MediationResult) -> str:
    """Render the decomposition schematic and effect bars."""

    fit = result.fit
    canvas = _Canvas(1040, 660)
    canvas.rect(0, 0, 1040, 660, fill="#ffffff")

    canvas.text(48, 48, "Causal mediation decomposition", size=22, weight="bold")
    subtitle = (
        f"N = {fit.n}   |   outcome: {fit.spec.outcome_family}"
        f"   |   interaction: {'yes' if fit.spec.interaction else 'no'}"
        f"   |   {result.sim_method}, {result.n_sims} draws"
    )
    canvas.text(48, 72, subtitle, size=12, fill=MUTED)

    # ---- causal diagram -------------------------------------------------
    def node(x: float, y: float, label: str, sub: str) -> None:
        canvas.rect(x, y, 168, 62, fill=PANEL, stroke=GRID, rx=10)
        canvas.text(x + 84, y + 27, label, size=15, weight="bold", anchor="middle")
        canvas.text(x + 84, y + 45, sub, size=11, fill=MUTED, anchor="middle")

    node(60, 168, "Treatment", fit.spec.treatment)
    node(436, 96, "Mediator", fit.spec.mediator)
    node(812, 168, "Outcome", fit.spec.outcome)

    canvas.line(232, 192, 430, 132, marker_end=True)
    canvas.line(610, 132, 808, 192, marker_end=True)
    canvas.line(232, 212, 808, 212, marker_end=True)

    canvas.text(330, 154, "a", size=14, fill=TEAL, weight="bold", italic=True)
    canvas.text(710, 154, "b", size=14, fill=TEAL, weight="bold", italic=True)
    canvas.text(520, 203, "c' (direct)", size=12, fill=MUTED, anchor="middle")

    # ---- effect bars ----------------------------------------------------
    canvas.text(48, 296, "Effect estimates with 95% confidence intervals", size=15, weight="bold")

    bars = [
        _Bar("ACME", result.acme.estimate, result.acme.ci_low, result.acme.ci_high),
        _Bar("ADE", result.ade.estimate, result.ade.ci_low, result.ade.ci_high),
        _Bar(
            "Total effect",
            result.total_effect.estimate,
            result.total_effect.ci_low,
            result.total_effect.ci_high,
        ),
    ]

    left = 232.0
    right = 650.0
    low = min([0.0] + [b.low for b in bars])
    high = max([0.0] + [b.high for b in bars])
    span = high - low
    if span <= 0.0:
        span = 1.0
    pad = 0.10 * span
    lo = low - pad
    hi = high + pad

    def x_of(value: float) -> float:
        return left + (value - lo) / (hi - lo) * (right - left)

    zero_x = x_of(0.0)
    canvas.line(zero_x, 316, zero_x, 518, stroke=GRID, width=1.0)

    row_tops = [336, 406, 476]
    bar_height = 26.0
    for bar, top in zip(bars, row_tops):
        mid = top + bar_height / 2.0
        canvas.text(216, mid + 4, bar.label, size=13, anchor="end", fill=INK)
        low_x = x_of(min(bar.estimate, 0.0))
        high_x = x_of(max(bar.estimate, 0.0))
        colour = ACCENT if bar.estimate >= 0.0 else NEGATIVE
        canvas.rect(
            low_x,
            top,
            max(high_x - low_x, 0.0),
            bar_height,
            fill=colour,
            opacity=0.82,
            rx=3,
        )
        ci_low_x = x_of(bar.low)
        ci_high_x = x_of(bar.high)
        canvas.line(ci_low_x, mid, ci_high_x, mid, stroke=INK, width=1.4)
        canvas.line(ci_low_x, mid - 7, ci_low_x, mid + 7, stroke=INK, width=1.4)
        canvas.line(ci_high_x, mid - 7, ci_high_x, mid + 7, stroke=INK, width=1.4)
        label = f"{num(bar.estimate)}  [{num(bar.low)}, {num(bar.high)}]"
        canvas.text(668, mid + 4, label, size=11, fill=MUTED, anchor="start")

    # axis tick marks
    ticks = _nice_ticks(lo, hi, 5)
    for value in ticks:
        x = x_of(value)
        canvas.line(x, 516, x, 522, stroke=MUTED, width=1.0)
        canvas.text(x, 538, num(value, 3), size=10, fill=MUTED, anchor="middle")

    # ---- proportion mediated panel -------------------------------------
    canvas.rect(842, 300, 166, 150, fill=PANEL, stroke=GRID, rx=12)
    canvas.text(858, 330, "Proportion", size=14, weight="bold")
    canvas.text(858, 348, "mediated", size=14, weight="bold")
    if result.proportion_mediated is not None:
        pm = result.proportion_mediated
        canvas.text(858, 382, num(pm.estimate), size=24, weight="bold", fill=TEAL)
        canvas.text(
            858, 404, f"CI [{num(pm.ci_low)}, {num(pm.ci_high)}]", size=10, fill=MUTED
        )
        canvas.text(858, 424, f"p = {num(pm.p_value, 4)}", size=10, fill=MUTED)
    else:
        canvas.text(858, 382, "n/a", size=22, weight="bold", fill=MUTED)
        canvas.text(858, 404, "TE is zero", size=10, fill=MUTED)

    # ---- notes ----------------------------------------------------------
    canvas.text(48, 578, "ACME: average causal mediation effect", size=11, fill=MUTED)
    canvas.text(48, 594, "ADE: average direct effect", size=11, fill=MUTED)
    canvas.text(
        48,
        640,
        "Synthetic data only. Generated by clinical-mediation 1.0.0.",
        size=10,
        fill=MUTED,
    )
    return canvas.to_string()


def render_sensitivity_svg(result: SensitivityResult) -> str:
    """Render the ACME(rho) curve with its confidence ribbon."""

    canvas = _Canvas(920, 660)
    canvas.rect(0, 0, 920, 660, fill="#ffffff")

    canvas.text(60, 46, "Sensitivity of the ACME to residual correlation", size=20, weight="bold")
    canvas.text(
        60,
        70,
        "Imai-Keele-Yamamoto correlated-residual analysis",
        size=12,
        fill=MUTED,
    )

    left, right = 96.0, 852.0
    top, bottom = 104.0, 512.0

    rhos = [row.rho for row in result.grid]
    lo_rho, hi_rho = min(rhos), max(rhos)
    lows = [row.ci_low for row in result.grid]
    highs = [row.ci_high for row in result.grid]
    y_low = min(min(lows), 0.0)
    y_high = max(max(highs), 0.0)
    if y_high - y_low <= 0.0:
        y_high = y_low + 1.0
    pad_y = 0.10 * (y_high - y_low)
    y_low -= pad_y
    y_high += pad_y

    def x_of(rho: float) -> float:
        return left + (rho - lo_rho) / (hi_rho - lo_rho) * (right - left)

    def y_of(value: float) -> float:
        return bottom - (value - y_low) / (y_high - y_low) * (bottom - top)

    canvas.rect(left, top, right - left, bottom - top, fill="#ffffff", stroke=GRID)

    # y grid and labels
    for value in _nice_ticks(y_low, y_high, 6):
        y = y_of(value)
        canvas.line(left, y, right, y, stroke=GRID, width=0.8)
        canvas.text(left - 12, y + 4, num(value, 3), size=10, fill=MUTED, anchor="end")

    # x ticks
    for value in _nice_ticks(lo_rho, hi_rho, 7):
        x = x_of(value)
        canvas.line(x, bottom, x, bottom + 6, stroke=MUTED, width=1.0)
        canvas.text(x, bottom + 22, num(value, 2), size=10, fill=MUTED, anchor="middle")

    canvas.text((left + right) / 2.0, bottom + 44, "rho  (residual correlation)", size=12, fill=INK, anchor="middle")
    canvas.text(96, 98, "ACME(rho)", size=11, fill=MUTED)

    # confidence ribbon
    upper = [(x_of(row.rho), y_of(row.ci_high)) for row in result.grid]
    lower = [(x_of(row.rho), y_of(row.ci_low)) for row in result.grid]
    d_parts = [f"M {fmt(upper[0][0])},{fmt(upper[0][1])}"]
    for x, y in upper[1:]:
        d_parts.append(f"L {fmt(x)},{fmt(y)}")
    for x, y in reversed(lower):
        d_parts.append(f"L {fmt(x)},{fmt(y)}")
    d_parts.append("Z")
    canvas.path(" ".join(d_parts), fill=ACCENT, opacity=0.16)

    # zero line
    zero_y = y_of(0.0)
    canvas.line(left, zero_y, right, zero_y, stroke=MUTED, width=1.2, dash="6 4")
    canvas.text(right - 6, zero_y - 7, "ACME = 0", size=10, fill=MUTED, anchor="end")

    # the curve
    points = [(x_of(row.rho), y_of(row.acme)) for row in result.grid]
    d_curve = [f"M {fmt(points[0][0])},{fmt(points[0][1])}"]
    for x, y in points[1:]:
        d_curve.append(f"L {fmt(x)},{fmt(y)}")
    canvas.path(" ".join(d_curve), fill="none", stroke=ACCENT, width=2.4)

    # rho at zero marker
    star = result.rho_at_zero
    if lo_rho <= star <= hi_rho:
        sx = x_of(star)
        canvas.line(sx, top, sx, bottom, stroke=TEAL, width=1.2, dash="4 4")
        canvas.text(
            sx + 8,
            top + 18,
            f"rho* = {num(star, 3)}",
            size=12,
            fill=TEAL,
            weight="bold",
        )
        canvas.rect(sx - 3.5, zero_y - 3.5, 7, 7, fill=TEAL, rx=3.5)

    # legend
    canvas.rect(628, 60, 20, 10, fill=ACCENT, opacity=0.30, rx=2)
    canvas.text(658, 69, "95% confidence ribbon", size=11, fill=MUTED)
    canvas.line(628, 82, 648, 82, stroke=ACCENT, width=2.4)
    canvas.text(658, 86, "ACME(rho)", size=11, fill=MUTED)

    canvas.text(
        60,
        596,
        f"R_M^2 x R_Y^2 at the zero crossing = {num(result.r2_product_at_zero, 4)}"
        f"   |   {result.n_sims} bootstrap replicates",
        size=11,
        fill=MUTED,
    )
    canvas.text(
        60,
        626,
        "Synthetic data only. Generated by clinical-mediation 1.0.0.",
        size=10,
        fill=MUTED,
    )
    return canvas.to_string()
