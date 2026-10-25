"""Pareto chart of a `RoutingReport` as a standalone SVG string (no plotting dependency).

x = share of answered turns sent to the large model, y = quality relative to always-large.
One series (each point is direct-labelled with its router), the frontier as a line, and the
plan's target box (<= 30% large calls, >= 95% quality) as a recessive dashed region.
"""

import math
from collections.abc import Callable
from html import escape

from codemix.domain.routing_eval import PolicyResult, RoutingReport

W, H = 640, 400
LEFT, RIGHT, TOP, BOTTOM = 64, 24, 48, 56
_STYLE = """
  .surface { fill: #fcfcfb; } .ink { fill: #0b0b0b; } .ink-2 { fill: #52514e; }
  .grid { stroke: #e4e3df; } .axis { stroke: #8a8984; }
  .mark { fill: #2a78d6; stroke: #fcfcfb; stroke-width: 2; } .line { stroke: #2a78d6; }
  .target { fill: #2a78d6; fill-opacity: 0.06; stroke: #8a8984; stroke-dasharray: 4 4; }
  @media (prefers-color-scheme: dark) {
    .surface { fill: #1a1a19; } .ink { fill: #f0efec; } .ink-2 { fill: #c3c2b7; }
    .grid { stroke: #33322f; } .axis { stroke: #77766f; }
    .mark { fill: #3987e5; stroke: #1a1a19; } .line { stroke: #3987e5; }
    .target { fill: #3987e5; }
  }
  text { font: 12px system-ui, -apple-system, sans-serif; }
  .title { font-size: 15px; font-weight: 600; }
"""


def _y_domain(points: list[tuple[PolicyResult, float]], target: float) -> tuple[float, float]:
    ys = [y for _, y in points] + [100 * target, 100.0]
    return 5 * math.floor((min(ys) - 2) / 5), 5 * math.ceil((max(ys) + 1) / 5)


def to_svg(report: RoutingReport) -> str:
    points = [(p, 100 * (p.quality_vs_large or 0.0)) for p in report.policies]
    lo, hi = _y_domain(points, report.target_quality)
    pw, ph = W - LEFT - RIGHT, H - TOP - BOTTOM

    def sx(pct: float) -> float:
        return LEFT + pw * pct / 100

    def sy(pct: float) -> float:
        return TOP + ph * (hi - pct) / (hi - lo)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" '
        f'height="{H}" role="img" aria-label="Routing quality versus large-model calls">',
        f"<style>{_STYLE}</style>",
        f'<rect class="surface" width="{W}" height="{H}"/>',
        f'<text class="ink title" x="{LEFT}" y="24">Routing: quality vs large-model calls</text>',
        f'<text class="ink-2" x="{LEFT}" y="40">{escape(report.split)}, '
        f"{report.n_rows} turns</text>",
    ]
    for i in range(int(lo), int(hi) + 1, 5):
        y = sy(i)
        parts += [
            f'<line class="grid" x1="{LEFT}" x2="{W - RIGHT}" y1="{y:.1f}" y2="{y:.1f}"/>',
            f'<text class="ink-2" x="{LEFT - 8}" y="{y + 4:.1f}" text-anchor="end">{i}%</text>',
        ]
    for pct in (0, 25, 50, 75, 100):
        parts.append(
            f'<text class="ink-2" x="{sx(pct):.1f}" y="{H - BOTTOM + 18}" '
            f'text-anchor="middle">{pct}%</text>'
        )
    tx, ty = sx(100 * report.target_large_ratio), sy(100 * report.target_quality)
    parts += [
        f'<rect class="target" x="{LEFT}" y="{TOP}" width="{tx - LEFT:.1f}" '
        f'height="{ty - TOP:.1f}"/>',
        f'<text class="ink-2" x="{LEFT + 6}" y="{TOP + 16}">target</text>',
        f'<line class="axis" x1="{LEFT}" x2="{W - RIGHT}" y1="{TOP + ph}" y2="{TOP + ph}"/>',
        f'<text class="ink-2" x="{LEFT + pw / 2:.1f}" y="{H - 14}" text-anchor="middle">'
        "Large-model calls (% of answered turns)</text>",
        f'<text class="ink-2" transform="translate(16 {TOP + ph / 2:.1f}) rotate(-90)" '
        'text-anchor="middle">Quality vs always-large</text>',
    ]
    frontier = sorted((p.large_ratio, y) for p, y in points if p.on_frontier)
    if len(frontier) > 1:
        path = " ".join(f"{sx(100 * x):.1f},{sy(y):.1f}" for x, y in frontier)
        parts.append(f'<polyline class="line" fill="none" stroke-width="2" points="{path}"/>')
    parts += _marks(points, sx, sy)
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


Scale = Callable[[float], float]


def _marks(points: list[tuple[PolicyResult, float]], sx: Scale, sy: Scale) -> list[str]:
    """Ringed dots with a hover title and a direct label, nudged apart when they collide."""
    out: list[str] = []
    placed: list[tuple[float, float]] = []
    for p, y in sorted(points, key=lambda py: -py[1]):
        cx, cy = sx(100 * p.large_ratio), sy(y)
        tip = (
            f"{p.policy}: quality {p.quality:.3f} ({y:.1f}% of always-large), "
            f"{p.large_ratio:.1%} large calls, relative cost {p.relative_cost:.2f}"
        )
        out.append(
            f'<circle class="mark" cx="{cx:.1f}" cy="{cy:.1f}" r="5">'
            f"<title>{escape(tip)}</title></circle>"
        )
        right = cx > W - RIGHT - 160
        lx, ly = (cx - 10 if right else cx + 10), cy + 4
        while any(abs(ly - py) < 14 and abs(lx - px) < 150 for px, py in placed):
            ly += 14
        placed.append((lx, ly))
        anchor = "end" if right else "start"
        label = f"{p.policy} ({y:.0f}%, {p.large_ratio:.0%} large)"
        out.append(
            f'<text class="ink" x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}">'
            f"{escape(label)}</text>"
        )
    return out
