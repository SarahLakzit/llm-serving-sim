"""Hand-written SVG charts (no dependencies).

Just enough plotting to show simulation results honestly: line charts
with axes, gridlines, legend, and value labels. Same style as Project 3.
"""

COLORS = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2"]


def _fmt(v):
    if v >= 1000:
        return f"{v/1000:.1f}k"
    if v == int(v):
        return str(int(v))
    return f"{v:.1f}"


def line_chart(path, title, x_label, y_label, series, width=760, height=420,
               log_y=False):
    """series: list of (name, color_or_None, [(x, y), ...])."""
    import math
    ml, mr, mt, mb = 70, 20, 48, 88
    pw, ph = width - ml - mr, height - mt - mb

    all_x = [x for _, _, pts in series for x, _ in pts]
    all_y = [y for _, _, pts in series for _, y in pts]
    x_min, x_max = min(all_x), max(all_x)

    if log_y:
        y_lo = min(y for y in all_y if y > 0)
        lo_decade = math.floor(math.log10(y_lo))
        hi_decade = math.ceil(math.log10(max(all_y)))

        def sy(y):
            frac = (math.log10(max(y, 1e-9)) - lo_decade) / (hi_decade - lo_decade or 1)
            return mt + ph - frac * ph

        y_ticks = [(10 ** d, sy(10 ** d)) for d in range(lo_decade, hi_decade + 1)]
    else:
        y_max = max(all_y) * 1.08 or 1.0

        def sy(y):
            return mt + ph - y / y_max * ph

        y_ticks = [(y_max * (5 - i) / 5, mt + ph * i / 5) for i in range(6)]

    def sx(x):
        return ml + (x - x_min) / (x_max - x_min or 1) * pw

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" font-family="Helvetica, Arial, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="white"/>',
        f'<text x="{width/2}" y="26" text-anchor="middle" font-size="17" '
        f'font-weight="bold">{title}</text>',
    ]

    # gridlines + y ticks
    for val, gy in y_ticks:
        out.append(f'<line x1="{ml}" y1="{gy:.1f}" x2="{ml+pw}" y2="{gy:.1f}" '
                   f'stroke="#e5e7eb" stroke-width="1"/>')
        out.append(f'<text x="{ml-8}" y="{gy+4:.1f}" text-anchor="end" '
                   f'font-size="11" fill="#6b7280">{_fmt(val)}</text>')

    # x ticks at each distinct x value
    for x in sorted(set(all_x)):
        out.append(f'<text x="{sx(x):.1f}" y="{mt+ph+18}" text-anchor="middle" '
                   f'font-size="11" fill="#6b7280">{_fmt(x)}</text>')
        out.append(f'<line x1="{sx(x):.1f}" y1="{mt+ph}" x2="{sx(x):.1f}" '
                   f'y2="{mt+ph+5}" stroke="#9ca3af"/>')

    # axes
    out.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#111827"/>')
    out.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="#111827"/>')
    out.append(f'<text x="{ml+pw/2}" y="{height-46}" text-anchor="middle" '
               f'font-size="13">{x_label}</text>')
    out.append(f'<text x="18" y="{mt+ph/2}" text-anchor="middle" font-size="13" '
               f'transform="rotate(-90 18 {mt+ph/2})">{y_label}</text>')

    # series
    for i, (name, color, pts) in enumerate(series):
        color = color or COLORS[i % len(COLORS)]
        pts = sorted(pts)
        d = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts)
        out.append(f'<polyline points="{d}" fill="none" stroke="{color}" '
                   f'stroke-width="2.5"/>')
        for x, y in pts:
            out.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3.5" '
                       f'fill="{color}"/>')

    # legend
    lx = ml + 10
    ly = mt + 14
    for i, (name, color, _) in enumerate(series):
        color = color or COLORS[i % len(COLORS)]
        out.append(f'<rect x="{lx}" y="{ly + i*20 - 9}" width="12" height="12" '
                   f'fill="{color}" rx="2"/>')
        out.append(f'<text x="{lx+18}" y="{ly + i*20 + 2}" font-size="12" '
                   f'fill="#111827">{name}</text>')

    out.append('</svg>')
    with open(path, "w") as fh:
        fh.write("\n".join(out))
