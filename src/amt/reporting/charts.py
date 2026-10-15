"""Inline SVG/HTML charts for the report (no external libraries, so the report is one file).

Follows the data-viz rules used in this project: one y-axis, thin 2px lines, 8px end dots with a
surface ring, hairline recessive grid, a legend whenever there are two or more series, text in ink
colours rather than series colours, and a table view for every chart so nothing depends on colour or hover.
"""
from __future__ import annotations

import html
import json
import math

from .events import BarChart, HeatTable, LineChart

W, H = 720, 300
ML, MR, MT, MB = 56, 64, 14, 40  # margins: left, right, top, bottom
MAX_POINTS = 240


def _esc(s) -> str:
    return html.escape(str(s), quote=True)


def _fmt(v: float, decimals: int) -> str:
    if abs(v) >= 10000:
        return f"{v / 1000:.0f}K"
    return f"{v:.{decimals}f}" if decimals else f"{v:.0f}"


def nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if hi <= lo:
        hi = lo + 1
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    start = math.floor(lo / step) * step
    ticks, v = [], start
    while True:
        ticks.append(round(v, 10))
        if v >= hi - step * 1e-9:  # the last tick must reach the data maximum
            return ticks
        v += step


def _downsample(xs: list[float], ys: list[float]) -> tuple[list[float], list[float]]:
    if len(xs) <= MAX_POINTS:
        return xs, ys
    idx = sorted({round(i * (len(xs) - 1) / (MAX_POINTS - 1)) for i in range(MAX_POINTS)})
    return [xs[i] for i in idx], [ys[i] for i in idx]


def line_chart(chart: LineChart, chart_id: str) -> str:
    series = [(s, *_downsample(s.xs, s.ys)) for s in chart.series if s.xs]
    if not series:
        return f'<div class="chart empty"><h4>{_esc(chart.title)}</h4><p>No data.</p></div>'
    all_x = [x for _, xs, _ in series for x in xs]
    all_y = [y for _, _, ys in series for y in ys]
    x0, x1 = min(all_x), max(all_x)
    y_ticks = nice_ticks(min(0.0, min(all_y)), max(all_y))
    y0, y1 = y_ticks[0], y_ticks[-1]
    px = lambda x: ML + (x - x0) / ((x1 - x0) or 1) * (W - ML - MR)  # noqa: E731
    py = lambda y: MT + (1 - (y - y0) / ((y1 - y0) or 1)) * (H - MT - MB)  # noqa: E731

    parts = [f'<svg class="svg-chart" viewBox="0 0 {W} {H}" role="img" aria-label="{_esc(chart.title)}">']
    for t in y_ticks:
        y = py(t)
        parts.append(f'<line class="grid" x1="{ML}" x2="{W - MR}" y1="{y:.1f}" y2="{y:.1f}"/>')
        parts.append(f'<text class="tick" x="{ML - 8}" y="{y + 4:.1f}" text-anchor="end">{_fmt(t, chart.decimals if max(y_ticks) < 10 else 0)}</text>')
    for t in nice_ticks(x0, x1, 6):
        if x0 <= t <= x1:
            parts.append(f'<text class="tick" x="{px(t):.1f}" y="{H - MB + 18}" text-anchor="middle">{_fmt(t, 0)}</text>')
    parts.append(f'<line class="axis" x1="{ML}" x2="{W - MR}" y1="{py(y0):.1f}" y2="{py(y0):.1f}"/>')
    if chart.x_label:
        parts.append(f'<text class="axis-label" x="{(ML + W - MR) / 2:.0f}" y="{H - 4}" text-anchor="middle">{_esc(chart.x_label)}</text>')
    if chart.y_label:
        parts.append(f'<text class="axis-label" transform="translate(12 {(MT + H - MB) / 2:.0f}) rotate(-90)" text-anchor="middle">{_esc(chart.y_label)}</text>')

    placed: list[float] = []
    for s, xs, ys in series:
        pts = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in zip(xs, ys))
        parts.append(f'<polyline class="line s{s.slot + 1}" points="{pts}"/>')
    for s, xs, ys in series:
        ex, ey = px(xs[-1]), py(ys[-1])
        parts.append(f'<circle class="dot s{s.slot + 1}" cx="{ex:.1f}" cy="{ey:.1f}" r="4.5"/>')
        if all(abs(ey - p) >= 15 for p in placed):  # end value only when it will not collide; the legend carries the names
            placed.append(ey)
            parts.append(f'<text class="end-label" x="{ex + 9:.1f}" y="{ey + 4:.1f}">{_fmt(ys[-1], chart.decimals)}</text>')
    parts.append(f'<line class="xhair" x1="0" x2="0" y1="{MT}" y2="{H - MB}" visibility="hidden"/>')
    parts.append(f'<rect class="hit" x="{ML}" y="{MT}" width="{W - ML - MR}" height="{H - MT - MB}" fill="transparent"/>')
    parts.append("</svg>")

    data = {
        "x0": x0, "x1": x1, "ml": ML, "mr": MR, "w": W, "decimals": chart.decimals,
        "series": [{"name": s.name, "slot": s.slot + 1, "xs": xs, "ys": ys, "ypx": [round(py(y), 1) for y in ys]} for s, xs, ys in series],
    }
    legend = ""
    if len(series) >= 2:
        legend = '<ul class="legend">' + "".join(
            f'<li><span class="key s{s.slot + 1}"></span>{_esc(s.name)}</li>' for s, _, _ in series
        ) + "</ul>"
    step = max(1, len(series[0][1]) // 20)
    header = "".join(f"<th>{_esc(s.name)}</th>" for s, _, _ in series)
    rows = "".join(
        f"<tr><td>{_fmt(series[0][1][i], 0)}</td>"
        + "".join(f"<td>{_fmt(ys[i], chart.decimals)}</td>" if i < len(ys) else "<td></td>" for _, _, ys in series)
        + "</tr>"
        for i in range(0, len(series[0][1]), step)
    )
    table = (
        f'<details class="table-view"><summary>Table view</summary><div class="tablewrap"><table><thead><tr><th>{_esc(chart.x_label or "x")}</th>{header}</tr></thead>'
        f"<tbody>{rows}</tbody></table></div></details>"
    )
    note = f'<p class="chart-note">{_esc(chart.note)}</p>' if chart.note else ""
    return (
        f'<figure class="chart linechart" id="{chart_id}" data-chart="{_esc(json.dumps(data))}"><h4>{_esc(chart.title)}</h4>{legend}'
        f'<div class="plot">{"".join(parts)}<div class="tooltip" hidden></div></div>{note}{table}</figure>'
    )


def _shorten(text: str, limit: int = 46) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def bar_chart(chart: BarChart, chart_id: str) -> str:
    if not chart.labels:
        return f'<div class="chart empty"><h4>{_esc(chart.title)}</h4><p>No data.</p></div>'
    top = chart.max_value or max(max(chart.values), 1e-9)
    row_h, bar_h, label_w, right = 32, 20, 330, 60
    height = row_h * len(chart.labels) + 10
    parts = [f'<svg class="svg-chart bars" viewBox="0 0 {W} {height}" role="img" aria-label="{_esc(chart.title)}">']
    span = W - label_w - right
    parts.append(f'<line class="axis" x1="{label_w}" x2="{label_w}" y1="0" y2="{height - 6}"/>')
    for i, (label, v) in enumerate(zip(chart.labels, chart.values)):
        y = 5 + i * row_h
        w = max(2.0, v / top * span)
        r = min(4, w)
        # 4px rounded data end, square at the baseline
        parts.append(
            f'<g class="bar-row" tabindex="0"><title>{_esc(label)}: {_fmt(v, chart.decimals)}</title>'
            f'<text class="bar-label" x="{label_w - 10}" y="{y + bar_h / 2 + 4:.1f}" text-anchor="end">{_esc(_shorten(label))}</text>'
            f'<path class="bar s1" d="M{label_w},{y} H{label_w + w - r:.1f} Q{label_w + w:.1f},{y} {label_w + w:.1f},{y + r:.1f} V{y + bar_h - r:.1f} '
            f'Q{label_w + w:.1f},{y + bar_h} {label_w + w - r:.1f},{y + bar_h} H{label_w} Z"/>'
            f'<text class="bar-value" x="{label_w + w + 8:.1f}" y="{y + bar_h / 2 + 4:.1f}">{_fmt(v, chart.decimals)}</text></g>'
        )
    parts.append("</svg>")
    note = f'<p class="chart-note">{_esc(chart.note)}</p>' if chart.note else ""
    return f'<figure class="chart barchart" id="{chart_id}"><h4>{_esc(chart.title)}</h4>{"".join(parts)}{note}</figure>'


def heat_table(chart: HeatTable, chart_id: str) -> str:
    flat = [v for row in chart.values for v in row if v is not None]
    top = max(flat) if flat else 1.0
    head = "".join(f"<th>{_esc(c)}</th>" for c in chart.col_labels)
    rows = []
    for label, row in zip(chart.row_labels, chart.values):
        cells = []
        for col, v in zip(chart.col_labels, row):
            if v is None:
                cells.append('<td class="none">–</td>')
            else:
                pct = round(60 * v / top) if top else 0  # capped at 60% so text keeps its contrast
                cells.append(f'<td style="background:color-mix(in srgb, var(--s1) {pct}%, var(--surface))" title="{_esc(label)} / {_esc(col)}: {_fmt(v, chart.decimals)}">{_fmt(v, chart.decimals)}</td>')
        rows.append(f"<tr><th>{_esc(label)}</th>{''.join(cells)}</tr>")
    note = f'<p class="chart-note">{_esc(chart.note)}</p>' if chart.note else ""
    return (
        f'<figure class="chart heat" id="{chart_id}"><h4>{_esc(chart.title)}</h4><div class="tablewrap"><table><thead><tr><th></th>{head}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>{note}</figure>"
    )


def render_chart(chart, chart_id: str) -> str:
    if isinstance(chart, LineChart):
        return line_chart(chart, chart_id)
    if isinstance(chart, BarChart):
        return bar_chart(chart, chart_id)
    if isinstance(chart, HeatTable):
        return heat_table(chart, chart_id)
    raise TypeError(f"unknown chart type {type(chart).__name__}")
