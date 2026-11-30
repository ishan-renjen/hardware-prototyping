"""Minimal VCD reader and waveform renderer (matplotlib) for the timing simulation.

GTKWave is the interactive viewer (see arith_timing.gtkw); this draws the same
kind of picture straight to PNG so it can run headless.

    python timesim/plot_vcd.py build/arith_timing.vcd out.png --start 20 --end 180
"""
import argparse
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

_UNITS_NS = {"s": 1e9, "ms": 1e6, "us": 1e3, "ns": 1.0, "ps": 1e-3, "fs": 1e-6}

BG, GRID, TEXT = "#ffffff", "#e6e8eb", "#1f2328"
WIRE, BUS_EDGE, BUS_FILL = "#1a7f37", "#0969da", "#ddf4ff"
X_COLOR, HILITE = "#cf222e", "#fff8c5"


def parse_vcd(path):
    """Returns {signal name: [(time_ns, value_str), ...]} and {name: width}.

    Names are hierarchical without the top scope (e.g. "sum", "u_add.c").
    value_str is a binary string ("0101", may contain x/z) for every width.
    """
    scale = 1.0
    codes = {}  # id code -> list of names
    widths = {}
    scope = []
    changes = {}
    t = 0.0
    with open(path) as f:
        text = f.read()
    header, _, body = text.partition("$enddefinitions")
    m = re.search(r"\$timescale\s*(\d+)\s*(\w+)\s*\$end", header)
    if m:
        scale = int(m.group(1)) * _UNITS_NS[m.group(2)]
    for tok in re.finditer(r"\$(scope|upscope|var)\b(.*?)\$end", header, re.S):
        kind, rest = tok.group(1), tok.group(2).split()
        if kind == "scope":
            scope.append(rest[1])
        elif kind == "upscope":
            scope.pop()
        else:
            width, code, name = int(rest[1]), rest[2], rest[3]
            full = ".".join(scope[1:] + [name])
            codes.setdefault(code, []).append(full)
            widths[full] = width
            changes[full] = []
    for line in body.splitlines()[1:]:
        line = line.strip()
        if not line or line.startswith("$"):
            continue
        c = line[0]
        if c == "#":
            t = int(line[1:]) * scale
        elif c in "bBrR":
            value, code = line[1:].split()
            for name in codes.get(code, ()):
                changes[name].append((t, value.lower().rjust(widths[name], "0")))
        elif c in "01xXzZ":
            for name in codes.get(line[1:], ()):
                changes[name].append((t, c.lower()))
    return changes, widths


def bit(changes, index):
    """The waveform of one bit of a bus (index 0 = LSB), with repeated values dropped."""
    out = []
    for t, v in changes:
        b = v[-1 - index] if index < len(v) else "0"
        if not out or out[-1][1] != b:
            out.append((t, b))
    return out


def segments(changes, start, end):
    """[[t0, t1, value]] covering [start, end], merging repeated values."""
    pts = []
    for t, v in changes:
        if t <= start:
            pts = [(start, v)]
        elif t < end:
            pts.append((t, v))
        else:
            break
    segs = []
    for i, (t, v) in enumerate(pts):
        t1 = pts[i + 1][0] if i + 1 < len(pts) else end
        if t1 <= t:
            continue  # several changes at one instant: keep the last
        if segs and segs[-1][2] == v:
            segs[-1][1] = t1
        else:
            segs.append([t, t1, v])
    return segs


def fmt_bus(value, signed=False, decimal=False):
    if any(ch in "xz" for ch in value):
        return "X"
    n = int(value, 2)
    width = len(value)
    if decimal:
        if signed and n >= 1 << (width - 1):
            n -= 1 << width
        return str(n)
    return f"{n:0{(width + 3) // 4}x}"


def draw_wire(ax, y, segs, h=0.6):
    xs, ys = [], []
    for t0, t1, v in segs:
        level = y + (h if v == "1" else 0 if v == "0" else h / 2)
        xs += [t0, t1]
        ys += [level, level]
        if v in "xz":
            ax.fill_between([t0, t1], y, y + h, color=X_COLOR, alpha=0.25, lw=0)
    ax.plot(xs, ys, color=WIRE, lw=1.3, solid_joinstyle="miter")


def draw_bus(ax, y, segs, span, h=0.6, fmt=fmt_bus, min_label_frac=0.035):
    slant = span * 0.0025
    for t0, t1, v in segs:
        w = t1 - t0
        s = min(slant, w / 2)
        bad = any(ch in "xz" for ch in v)
        poly = Polygon(
            [(t0, y + h / 2), (t0 + s, y + h), (t1 - s, y + h), (t1, y + h / 2), (t1 - s, y), (t0 + s, y)],
            closed=True, facecolor=X_COLOR if bad else BUS_FILL, alpha=0.35 if bad else 1.0,
            edgecolor=BUS_EDGE, lw=1.0)
        ax.add_patch(poly)
        if w >= span * min_label_frac:
            ax.text((t0 + t1) / 2, y + h / 2, fmt(v), ha="center", va="center",
                    fontsize=7.5, family="monospace", color=TEXT, clip_on=True)


def plot_waves(rows, start, end, out, title, highlights=(), markers=(), row_height=0.42):
    """rows: list of (label, changes, kind, fmt) with kind "wire" or "bus".

    highlights: [(t0, t1, text)] shaded time windows; markers: [(t, text)] vertical lines.
    """
    span = end - start
    fig_h = 0.9 + row_height * len(rows) + (0.4 if markers else 0)
    fig, ax = plt.subplots(figsize=(15, fig_h), dpi=150)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    for i, (label, changes, kind, fmt) in enumerate(rows):
        y = len(rows) - 1 - i
        segs = segments(changes, start, end)
        if kind == "wire":
            draw_wire(ax, y, segs)
        else:
            draw_bus(ax, y, segs, span, fmt=fmt or fmt_bus)
        ax.text(start - span * 0.008, y + 0.3, label, ha="right", va="center",
                fontsize=8.5, family="monospace", color=TEXT)
        ax.axhline(y - 0.2, color=GRID, lw=0.6, zorder=0)
    for t0, t1, text in highlights:
        ax.axvspan(t0, t1, color=HILITE, zorder=-1)
        ax.text((t0 + t1) / 2, len(rows) - 0.25, text, ha="center", va="bottom", fontsize=7.5, color="#7d4e00")
    # Marker labels start just right of their line; a label that would run into
    # the previous one on its row drops to the next row.
    row_ends = []
    char_w = span * 0.0045  # approx. width of one 7 pt character on a 15 in figure
    for t, text in sorted(markers):
        ax.axvline(t, color="#8c959f", lw=0.8, ls="--", zorder=0)
        if not text:
            continue
        x = t + span * 0.004
        row = next((i for i, e in enumerate(row_ends) if x > e), len(row_ends))
        if row == len(row_ends):
            row_ends.append(0)
        row_ends[row] = x + len(text) * char_w
        ax.text(x, -0.5 - 0.32 * row, text, ha="left", va="top", fontsize=7, color="#57606a")
    ax.set_xlim(start, end)
    ax.set_ylim(-0.75 - 0.32 * len(row_ends) if markers else -0.4, len(rows) + 0.1)
    ax.set_yticks([])
    ax.set_xlabel("time (ns)", fontsize=9, color=TEXT)
    ax.tick_params(axis="x", labelsize=8, colors=TEXT)
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.set_title(title, fontsize=11, color=TEXT, loc="left")
    fig.tight_layout()
    fig.savefig(out, facecolor=BG)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("vcd")
    p.add_argument("png")
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--end", type=float, default=None)
    p.add_argument("--signals", nargs="+", help="names to plot (default: all top-level)")
    args = p.parse_args()
    changes, widths = parse_vcd(args.vcd)
    names = args.signals or [n for n in changes if "." not in n]
    end = args.end or max(t for n in names for t, _ in changes[n][-1:])
    rows = [(n, changes[n], "wire" if widths[n] == 1 else "bus", None) for n in names]
    plot_waves(rows, args.start, end, args.png, args.vcd)


if __name__ == "__main__":
    main()
