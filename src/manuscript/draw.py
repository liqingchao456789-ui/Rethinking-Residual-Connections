"""Shared drawing primitives. Coordinates are in PDF points from the top left."""

import hashlib
import io
import itertools
import math
import re
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
import reportlab
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from .records import avg, num, raw

# Match the typesetting used for the paper on macOS. Never package system fonts.
MAC = Path("/System/Library/Fonts")
FACES = {
    "C": ("STHeiti Light.ttc", 1),
    "CB": ("STHeiti Medium.ttc", 1),
    "A": ("Supplemental/Arial.ttf", 0),
    "B": ("Supplemental/Arial Bold.ttf", 0),
    "T": ("Supplemental/Times New Roman.ttf", 0),
    "TI": ("Supplemental/Times New Roman Italic.ttf", 0),
    "TB": ("Supplemental/Times New Roman Bold.ttf", 0),
}
LABELS = {}
GRAPHICS = {}
latin_scale = 1.0


def configure(folder, portable=False):
    """Select a complete font set for this run. The alternate set works offline."""
    global output, latin_scale
    output = folder
    LABELS.clear()
    GRAPHICS.clear()
    latin_scale = 1.0
    if not portable and all((MAC / p).is_file() for p, _ in FACES.values()):
        for role, (file, index) in FACES.items():
            pm.registerFont(TTFont(role, str(MAC / file), subfontIndex=index))
        return "macOS"
    # Vera is wider than Arial on the axes. Leave some space before tick labels.
    latin_scale = 0.90
    chinese = raw("reference/paper/fonts/ManuscriptSC.ttf")
    vera = Path(reportlab.__file__).parent / "fonts"
    for role in ("C", "CB"):
        pm.registerFont(TTFont(role, io.BytesIO(chinese)))
    for role, filename in {
        "A": "Vera.ttf",
        "B": "VeraBd.ttf",
        "T": "Vera.ttf",
        "TI": "VeraIt.ttf",
        "TB": "VeraBd.ttf",
    }.items():
        pm.registerFont(TTFont(role, str(vera / filename)))
    return "portable"


black = "#202020"
gray = "#616161"
light = "#dadada"
wh = "#ffffff"
blue = "#0072B2"
orange = "#D55E00"
W = 462.0
H = None
can = None
name = None


def start(k, h):
    global can, H, name, txtboxes
    H = h
    name = f"Figure_{k}"
    txtboxes = []
    can = Canvas(str(output / (name + ".pdf")), pagesize=(W, H), invariant=1, pageCompression=1)
    can.setAuthor("")
    can.setTitle("Figure " + str(k))
    rect(0, 0, W, H, wh)


def end():
    """Export one real vector PDF and the RGB raster used for Word (8 px/point)."""
    # Each text object is a single BT ... ET record with this ReportLab version.
    # Compare all other drawing commands to the original vector plots. Text is
    # checked separately to allow differences in glyph outlines and advances.
    lines = can.getCurrentPageContent().splitlines()
    shapes = [line.strip() for line in lines if line.strip() and not line.strip().endswith(" ET")]
    GRAPHICS[name] = hashlib.sha256("\n".join(shapes).encode("ascii")).hexdigest()
    can.showPage()
    can.save()
    LABELS[name] = [row[0] for row in txtboxes]
    with pdfium.PdfDocument(str(output / (name + ".pdf"))) as doc:
        page = doc[0]
        bitmap = page.render(scale=8)
        try:
            bitmap.to_pil().convert("RGB").save(
                output / (name + ".png"), dpi=(576, 576), compress_level=6
            )
        finally:
            bitmap.close()
            page.close()


def text(x, y, s, sz=8.8, a="c", f=None, col=black, limit=None, baseline=0.0):
    s = str(s)
    if f is None:
        f = "C" if re.search("[\u3000-\u9fff\uff00-\uffef]", s) else "A"
    if f in ("A", "B"):
        sz *= latin_scale
    font = pm.getFont(f)
    for q in s:
        if ord(q) not in font.face.charWidths and ord(q) > 32:
            raise ValueError((f, q, s))
    width = pm.stringWidth(s, f, sz)
    x0 = x - {"c": 0.5, "r": 1.0, "l": 0.0}[a] * width
    if (
        x0 < -0.03
        or x0 + width > W + 0.02
        or (limit and width > limit + 0.1)
        or y - sz * 0.57 < -0.2
        or y + sz * 0.57 > H + 0.1
    ):
        raise ValueError(
            f"{name}: text outside figure or reserved width: {s!r} at {x0:.1f}, {y:.1f} ({width:.1f} pt, limit {limit})"
        )
    can.setFont(f, sz)
    can.setFillColor(HexColor(col))
    can.drawString(
        x0,
        H
        - y
        - sz * ({"C": 0.346, "CB": 0.346, "TI": 0.29, "T": 0.29, "TB": 0.29}.get(f, 0.343))
        + baseline,
        s,
    )
    txtboxes.append([s, x0, x0 + width, y, sz])
    return width


def mathtext(x, y, chunks, fs=10, col=black):
    parts = [(v, kind, pm.stringWidth(v, kind, fs)) for v, kind in chunks]
    x -= sum(w for _, _, w in parts) / 2
    for v, kind, w in parts:
        text(x, y, v, fs, "l", kind, col)
        x += w


def label(x, y, k, s="", width=208, sz=9.65):
    text(x, y, "(" + k + ")", 10.5, "l", "B")
    if s:
        text(x + 18, y, s, sz, "l", "C", limit=width - 18)


def stroke(x0, y0, x1, y1, col=black, w=0.75, dash=()):
    can.setLineWidth(w)
    can.setStrokeColor(HexColor(col))
    can.setDash(list(dash))
    can.line(x0, H - y0, x1, H - y1)
    can.setDash([])


def rect(x, y, w, h, fill=None, edge=None, weight=0.65):
    if fill:
        can.setFillColor(HexColor(fill))
    if edge:
        can.setLineWidth(weight)
        can.setStrokeColor(HexColor(edge))
    can.rect(x, H - y - h, w, h, stroke=bool(edge), fill=bool(fill))


def poly(points, fc=black, ec=None, lw=0.8):
    p = can.beginPath()
    for j, (x, y) in enumerate(points):
        (p.moveTo if j == 0 else p.lineTo)(x, H - y)
    p.close()
    can.setFillColor(HexColor(fc))
    can.setStrokeColor(HexColor(ec or fc))
    can.setLineWidth(lw)
    can.drawPath(p, fill=1, stroke=int(ec is not None))


def arrow(x, y, xx, yy, col=black, lw=0.85, size=4.2, pattern=()):
    d = math.atan2(yy - y, xx - x)
    dx, dy = size * math.cos(d), size * math.sin(d)
    stroke(x, y, xx - 0.8 * dx, yy - 0.8 * dy, col, lw, pattern)
    poly(
        [
            (xx, yy),
            (xx - dx - 0.43 * dy, yy - dy + 0.43 * dx),
            (xx - dx + 0.43 * dy, yy - dy - 0.43 * dx),
        ],
        col,
    )


def path(points, col=black, lw=0.85, size=4.2, dash=(), tip=True):
    for j, (a, b) in enumerate(itertools.pairwise(points)):
        if tip and j == len(points) - 2:
            arrow(*a, *b, col, lw, size, dash)
        else:
            stroke(*a, *b, col, lw, dash)


def circ(x, y, r=2.3, fill=black, line=black, lw=0.8):
    can.setFillColor(HexColor(fill))
    can.setStrokeColor(HexColor(line))
    can.setLineWidth(lw)
    can.circle(x, H - y, r, fill=1, stroke=1)


def junction(x, y):
    circ(x, y, 1.55, black, black, 0.25)


def plus(x, y):
    circ(x, y, 6.5, wh, black, 0.8)
    stroke(x - 3.45, y, x + 3.45, y, black, 0.83)
    stroke(x, y - 3.45, x, y + 3.45, black, 0.83)


def marker(x, y, shape="o", c=black, r=2.42, solid=True, lw=0.9):
    fill = c if solid else wh
    if shape == "o":
        circ(x, y, r, fill, c, lw)
    elif shape == "s":
        rect(x - r, y - r, 2 * r, 2 * r, fill, c, lw)
    elif shape == "^":
        poly(
            [(x, y - 1.2 * r), (x - r * 1.1, y + r * 0.91), (x + r * 1.1, y + r * 0.91)], fill, c, lw
        )
    elif shape == "d":
        poly(
            [(x - 1.22 * r, y), (x, y - r * 1.22), (x + r * 1.22, y), (x, y + r * 1.22)], fill, c, lw
        )
    else:
        raise ValueError(shape)


def unit(x, y, w, h, t, col=black, size=8.9, face=None):
    rect(x, y, w, h, wh, col, 0.8)
    text(x + w / 2, y + h / 2, t, size, "c", face, black, limit=w - 3)


def axis(l, r, y, low, high, ticks, top=None, grid=True, ref=None, zero=False, ticksize=8.1):
    x = lambda z: l + (z - low) * (r - l) / (high - low)
    for v in ticks:
        xp = x(v)
        if v != ref and top is not None and grid:
            stroke(xp, top, xp, y, light, 0.4)
        stroke(xp, y, xp, y + 2.4, black, 0.59)
        text(xp, y + 8.3, num(v), ticksize)
    if top is not None and ref is not None:
        stroke(x(ref), top, x(ref), y, gray, 0.71, () if zero else (3, 2))
    stroke(l, y, r, y, black, 0.63)
    return x


def errbar(x, y, row, col=blue, shape="o", size=2.35, closed=True):
    v = avg(row)
    lo, hi = float(row["lo"]), float(row["hi"])
    assert lo < v < hi
    px0 = x(lo)
    px1 = x(hi)
    stroke(px0, y, px1, y, col, 1.03)
    for px in (px0, px1):
        stroke(px, y - 2.55, px, y + 2.55, col, 0.88)
    marker(x(v), y, shape, col, size, closed, 0.8)
    return v


def make_ramp(u):
    z = np.array(
        [
            [245, 249, 253],
            [204, 226, 242],
            [132, 187, 219],
            [67, 145, 195],
            [22, 91, 157],
            [8, 45, 101],
        ],
        dtype=float,
    )
    v = min(1, max(0, u)) * 5
    i = min(int(v), 4)
    return "#{:02x}{:02x}{:02x}".format(
        *tuple(np.round(z[i] + (v - i) * (z[i + 1] - z[i])).astype("int"))
    )
