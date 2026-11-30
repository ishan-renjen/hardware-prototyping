"""Renders terminal output (with its ANSI colours) to a PNG that looks like a terminal capture.

    python timesim/arith_jax.py --color | python timesim/term2png.py -o capture.png --title "arith_jax.py"
    python timesim/term2png.py output.txt -o capture.png

Understands the colour codes the timesim scripts print (bold, dim, red, green, yellow,
blue, magenta, cyan). Uses DejaVu Sans Mono, which ships with matplotlib, so the image
looks the same on every machine. Needs Pillow (installed with matplotlib).
"""
import argparse
import os
import re
import sys

import matplotlib
from PIL import Image, ImageDraw, ImageFont

FONT_DIR = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
SGR = re.compile(r"\x1b\[([0-9;]*)m")

THEME = {
    "bg": (13, 17, 23), "bar": (33, 38, 45), "border": (48, 54, 61),
    "text": (230, 237, 243), "dim": (125, 133, 144), "title": (160, 168, 178),
    "prompt": (121, 192, 255),
    30: (110, 118, 129), 31: (248, 81, 73), 32: (63, 185, 80), 33: (210, 153, 34),
    34: (88, 166, 255), 35: (188, 140, 255), 36: (57, 197, 207), 37: (230, 237, 243),
}
LIGHTS = [(255, 95, 86), (255, 189, 46), (39, 201, 63)]


def segments(line):
    """[(text, bold, dim, colour-code or None)] for one line with ANSI SGR codes."""
    out, bold, dim, fg, pos = [], False, False, None, 0
    for m in SGR.finditer(line):
        if m.start() > pos:
            out.append((line[pos:m.start()], bold, dim, fg))
        for code in [int(c) for c in m.group(1).split(";") if c] or [0]:
            if code == 0:
                bold, dim, fg = False, False, None
            elif code == 1:
                bold = True
            elif code == 2:
                dim = True
            elif code == 22:
                bold = dim = False
            elif 30 <= code <= 37:
                fg = code
            elif code == 39:
                fg = None
        pos = m.end()
    if pos < len(line):
        out.append((line[pos:], bold, dim, fg))
    return out


def render(text, path, title="", prompt=None, size=15, scale=2, max_cols=None):
    """Draws text (ANSI colours allowed) in a terminal window and saves it as a PNG."""
    lines = text.expandtabs(8).rstrip("\n").split("\n")
    if prompt:
        lines.insert(0, "\x00PROMPT" + prompt)
    plain = [SGR.sub("", l.replace("\x00PROMPT", "$ ")) for l in lines]
    cols = max_cols or max(len(l) for l in plain)

    px = size * scale
    regular = ImageFont.truetype(os.path.join(FONT_DIR, "DejaVuSansMono.ttf"), px)
    bold = ImageFont.truetype(os.path.join(FONT_DIR, "DejaVuSansMono-Bold.ttf"), px)
    ui = ImageFont.truetype(os.path.join(FONT_DIR, "DejaVuSansMono.ttf"), int(px * 0.85))
    char_w = regular.getlength("M")
    line_h = int(px * 1.45)
    pad = 22 * scale
    bar_h = 34 * scale

    width = int(pad * 2 + cols * char_w)
    height = int(bar_h + pad * 2 + line_h * len(lines))
    img = Image.new("RGB", (width, height), THEME["bg"])
    d = ImageDraw.Draw(img)

    # window chrome: title bar, traffic lights, title
    d.rectangle([0, 0, width, bar_h], fill=THEME["bar"])
    d.line([0, bar_h, width, bar_h], fill=THEME["border"], width=scale)
    r = 6 * scale
    for i, colour in enumerate(LIGHTS):
        cx = 18 * scale + i * 20 * scale
        d.ellipse([cx - r, bar_h // 2 - r, cx + r, bar_h // 2 + r], fill=colour)
    if title:
        tw = ui.getlength(title)
        d.text(((width - tw) / 2, bar_h / 2), title, font=ui, fill=THEME["title"], anchor="lm")

    y = bar_h + pad
    for line in lines:
        x = pad
        if line.startswith("\x00PROMPT"):
            d.text((x, y), "$ ", font=bold, fill=THEME["prompt"])
            d.text((x + 2 * char_w, y), line[len("\x00PROMPT"):], font=regular, fill=THEME["text"])
        else:
            for chunk, is_bold, is_dim, fg in segments(line):
                colour = THEME[fg] if fg else (THEME["dim"] if is_dim else THEME["text"])
                if is_dim and fg:
                    colour = tuple(int(c * 0.7) for c in colour)
                d.text((x, y), chunk, font=bold if is_bold else regular, fill=colour)
                x += char_w * len(chunk)
        y += line_h

    d.rectangle([0, 0, width - 1, height - 1], outline=THEME["border"], width=scale)
    img.save(path, optimize=True)
    return width, height


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("input", nargs="?", help="text file (default: standard input)")
    p.add_argument("-o", "--out", required=True, help="PNG to write")
    p.add_argument("--title", default="", help="window title")
    p.add_argument("--prompt", help="command to show on a $ line above the output")
    p.add_argument("--size", type=int, default=15, help="font size in points (default 15)")
    args = p.parse_args()
    text = open(args.input).read() if args.input else sys.stdin.read()
    w, h = render(text, args.out, args.title, args.prompt, args.size)
    print(f"wrote {args.out} ({w}x{h})")


if __name__ == "__main__":
    main()
