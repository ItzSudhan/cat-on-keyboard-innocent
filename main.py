"""Deny Everything: a cat caught on the keyboard.

Draws one 1024x1024 PNG with the Python standard library only:
a supersampled scanline rasteriser, a tiny bitmap font and a
hand-written PNG encoder (zlib + crc32). Fully deterministic.
"""
import math
import os
import struct
import zlib

OUT = 1024
SS = 3                     # supersampling factor
W = OUT * SS


# ----------------------------------------------------------------- canvas
class Canvas:
    def __init__(self, w, h, bg):
        self.w, self.h = w, h
        self.p = [bytearray([c]) * (w * h) for c in bg]
        self._tables = {}

    def _table(self, c, a):
        key = (c, a)
        t = self._tables.get(key)
        if t is None:
            t = bytes(min(255, max(0, int(v * (1 - a) + c * a + 0.5))) for v in range(256))
            self._tables[key] = t
        return t

    def span(self, y, x0, x1, col, a=1.0):
        if y < 0 or y >= self.h:
            return
        x0 = max(0, x0)
        x1 = min(self.w, x1)
        if x1 <= x0:
            return
        i0 = y * self.w + x0
        i1 = y * self.w + x1
        n = x1 - x0
        if a >= 1.0:
            for k in range(3):
                self.p[k][i0:i1] = bytes([col[k]]) * n
        else:
            a = round(a, 3)
            for k in range(3):
                pl = self.p[k]
                pl[i0:i1] = pl[i0:i1].translate(self._table(col[k], a))

    def downsample(self, f):
        ow, oh = self.w // f, self.h // f
        planes = []
        inv = f * f
        half = inv // 2
        for pl in self.p:
            out = bytearray(ow * oh)
            for oy in range(oh):
                rows = [pl[(oy * f + j) * self.w:(oy * f + j + 1) * self.w] for j in range(f)]
                cols = [r[i::f] for r in rows for i in range(f)]
                out[oy * ow:(oy + 1) * ow] = bytes((sum(v) + half) // inv for v in zip(*cols))
            planes.append(out)
        return ow, oh, planes


def write_png(path, w, h, planes):
    raw = bytearray()
    for y in range(h):
        row = bytearray(3 * w)
        for k in range(3):
            row[k::3] = planes[k][y * w:(y + 1) * w]
        raw += b"\x00" + row

    def chunk(tag, data):
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(bytes(raw), 9))
    png += chunk(b"IEND", b"")
    with open(path, "wb") as fh:
        fh.write(png)


C = Canvas(W, W, (0, 0, 0))


def hexc(s):
    s = s.lstrip("#")
    return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))


# ------------------------------------------------------------- primitives
# All coordinates are in the 1024 output space; they are scaled here.
def fill_poly(pts, col, a=1.0):
    if isinstance(col, str):
        col = hexc(col)
    P = [(x * SS, y * SS) for x, y in pts]
    ys = [p[1] for p in P]
    y0 = max(0, int(math.floor(min(ys))))
    y1 = min(C.h - 1, int(math.ceil(max(ys))))
    n = len(P)
    edges = []
    for i in range(n):
        xa, ya = P[i]
        xb, yb = P[(i + 1) % n]
        if ya == yb:
            continue
        if ya > yb:
            xa, ya, xb, yb = xb, yb, xa, ya
        edges.append((ya, yb, xa, (xb - xa) / (yb - ya)))
    for y in range(y0, y1 + 1):
        yc = y + 0.5
        xs = [xa + (yc - ya) * k for ya, yb, xa, k in edges if ya <= yc < yb]
        if len(xs) < 2:
            continue
        xs.sort()
        for i in range(0, len(xs) - 1, 2):
            C.span(y, int(xs[i] + 0.5), int(xs[i + 1] + 0.5), col, a)


def ellipse_pts(cx, cy, rx, ry, rot=0.0, n=120, a0=0.0, a1=2 * math.pi):
    cr, sr = math.cos(rot), math.sin(rot)
    pts = []
    for i in range(n):
        t = a0 + (a1 - a0) * i / n
        x, y = rx * math.cos(t), ry * math.sin(t)
        pts.append((cx + x * cr - y * sr, cy + x * sr + y * cr))
    return pts


def ellipse(cx, cy, rx, ry, col, a=1.0, rot=0.0):
    fill_poly(ellipse_pts(cx, cy, rx, ry, rot), col, a)


def circle(cx, cy, r, col, a=1.0):
    ellipse(cx, cy, r, r, col, a)


def rect(x0, y0, x1, y1, col, a=1.0):
    fill_poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], col, a)


def rrect_pts(x0, y0, x1, y1, r, n=10):
    pts = []
    for cx, cy, s in ((x1 - r, y0 + r, -math.pi / 2), (x1 - r, y1 - r, 0),
                      (x0 + r, y1 - r, math.pi / 2), (x0 + r, y0 + r, math.pi)):
        for i in range(n + 1):
            t = s + (math.pi / 2) * i / n
            pts.append((cx + r * math.cos(t), cy + r * math.sin(t)))
    return pts


def rrect(x0, y0, x1, y1, r, col, a=1.0):
    fill_poly(rrect_pts(x0, y0, x1, y1, r), col, a)


def line(x0, y0, x1, y1, w, col, a=1.0, cap=True):
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / L * w / 2, dx / L * w / 2
    fill_poly([(x0 + nx, y0 + ny), (x1 + nx, y1 + ny), (x1 - nx, y1 - ny), (x0 - nx, y0 - ny)], col, a)
    if cap:
        circle(x0, y0, w / 2, col, a)
        circle(x1, y1, w / 2, col, a)


def bezier(p0, p1, p2, p3, n=40):
    out = []
    for i in range(n + 1):
        t = i / n
        u = 1 - t
        out.append((u ** 3 * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t ** 3 * p3[0],
                    u ** 3 * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t ** 3 * p3[1]))
    return out


def polyline(pts, w, col, closed=False):
    seq = pts + [pts[0]] if closed else pts
    for i in range(len(seq) - 1):
        line(seq[i][0], seq[i][1], seq[i + 1][0], seq[i + 1][1], w, col, cap=False)
    for x, y in seq:
        circle(x, y, w / 2, col)


def taper(pts, w0, w1, col):
    """Stroke whose width goes from w0 to w1 (tails, whiskers)."""
    n = len(pts) - 1
    for i in range(n):
        wa = w0 + (w1 - w0) * i / n
        wb = w0 + (w1 - w0) * (i + 1) / n
        (xa, ya), (xb, yb) = pts[i], pts[i + 1]
        L = math.hypot(xb - xa, yb - ya) or 1.0
        nx, ny = -(yb - ya) / L, (xb - xa) / L
        fill_poly([(xa + nx * wa / 2, ya + ny * wa / 2), (xb + nx * wb / 2, yb + ny * wb / 2),
                   (xb - nx * wb / 2, yb - ny * wb / 2), (xa - nx * wa / 2, ya - ny * wa / 2)], col)
        circle(xb, yb, wb / 2, col)
    circle(pts[0][0], pts[0][1], w0 / 2, col)


# ------------------------------------------------------------------ font
FONT = {
    "a": ["00000", "00000", "01110", "00001", "01111", "10001", "01111"],
    "b": ["10000", "10000", "11110", "10001", "10001", "10001", "11110"],
    "c": ["00000", "00000", "01111", "10000", "10000", "10000", "01111"],
    "d": ["00001", "00001", "01111", "10001", "10001", "10001", "01111"],
    "e": ["00000", "00000", "01110", "10001", "11111", "10000", "01111"],
    "f": ["00110", "01001", "01000", "11110", "01000", "01000", "01000"],
    "g": ["00000", "00000", "01111", "10001", "01111", "00001", "11110"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "G": ["01110", "10001", "10000", "10111", "10001", "10001", "01111"],
    "h": ["10000", "10000", "11110", "10001", "10001", "10001", "10001"],
    "i": ["00100", "00000", "01100", "00100", "00100", "00100", "01110"],
    "j": ["00010", "00000", "00110", "00010", "00010", "10010", "01100"],
    "k": ["10000", "10000", "10010", "10100", "11000", "10100", "10010"],
    "l": ["01100", "00100", "00100", "00100", "00100", "00100", "01110"],
    "m": ["00000", "00000", "11010", "10101", "10101", "10101", "10101"],
    "n": ["00000", "00000", "11110", "10001", "10001", "10001", "10001"],
    "o": ["00000", "00000", "01110", "10001", "10001", "10001", "01110"],
    "p": ["00000", "11110", "10001", "10001", "11110", "10000", "10000"],
    "q": ["00000", "01111", "10001", "10001", "01111", "00001", "00001"],
    "r": ["00000", "00000", "10110", "11001", "10000", "10000", "10000"],
    "s": ["00000", "00000", "01111", "10000", "01110", "00001", "11110"],
    "t": ["01000", "01000", "11110", "01000", "01000", "01001", "00110"],
    "u": ["00000", "00000", "10001", "10001", "10001", "10011", "01101"],
    "v": ["00000", "00000", "10001", "10001", "10001", "01010", "00100"],
    "w": ["00000", "00000", "10001", "10001", "10101", "10101", "01010"],
    "x": ["00000", "00000", "10001", "01010", "00100", "01010", "10001"],
    "y": ["00000", "10001", "10001", "10001", "01111", "00001", "01110"],
    "z": ["00000", "00000", "11111", "00010", "00100", "01000", "11111"],
    ";": ["00000", "01100", "01100", "00000", "01100", "00100", "01000"],
    "'": ["01100", "00100", "01000", "00000", "00000", "00000", "00000"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    ",": ["00000", "00000", "00000", "00000", "01100", "00100", "01000"],
    ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
    "]": ["01110", "00010", "00010", "00010", "00010", "00010", "01110"],
    "[": ["01110", "01000", "01000", "01000", "01000", "01000", "01110"],
    "/": ["00001", "00010", "00010", "00100", "01000", "01000", "10000"],
    "!": ["00100", "00100", "00100", "00100", "00100", "00000", "00100"],
    " ": ["00000"] * 7,
    "_": ["00000", "00000", "00000", "00000", "00000", "00000", "11111"],
}


def text(x, y, s, px, col, a=1.0, gap=1):
    for ch in s:
        g = FONT[ch]
        for r, bits in enumerate(g):
            c = 0
            while c < 5:
                if bits[c] == "1":
                    e = c
                    while e < 5 and bits[e] == "1":
                        e += 1
                    rect(x + c * px, y + r * px, x + e * px, y + (r + 1) * px, col, a)
                    c = e
                else:
                    c += 1
        x += (5 + gap) * px
    return x


# ================================================================== scene
def background():
    top, bot = hexc("#2b2447"), hexc("#4a3a63")
    for y in range(0, 640):
        t = y / 640
        col = tuple(int(top[k] + (bot[k] - top[k]) * t) for k in range(3))
        rect(0, y, OUT, y + 1, col)
    # desk
    rect(0, 600, OUT, OUT, "#6e4a33")
    rect(0, 600, OUT, 612, "#87603f")
    # screen glow on wall and desk
    for i in range(14):
        r = 560 - i * 30
        ellipse(330, 300, r * 1.05, r * 0.85, "#7dffb0", 0.025)


def monitor():
    # stand
    fill_poly([(285, 470), (375, 470), (390, 625), (270, 625)], "#24222e")
    ellipse(330, 630, 120, 22, "#1a1822")
    # bezel
    rrect(28, 38, 632, 520, 26, "#14131b")
    rrect(36, 46, 624, 512, 22, "#2c2a37")
    # screen
    rrect(58, 66, 602, 490, 10, "#081a12")
    # faint scanlines
    for y in range(70, 488, 6):
        rect(60, y, 600, y + 2, "#000000", 0.18)
    # inner glow
    for i in range(8):
        rrect(58 + i * 6, 66 + i * 6, 602 - i * 6, 490 - i * 6, 10, "#1d6b42", 0.06)


GREEN = hexc("#6dff9c")
GLOW = hexc("#2fd16a")


def glow_text(x, y, s, px, col=GREEN, glow=GLOW):
    for d in (5, 3):
        text(x - d * 0.5, y - d * 0.5, s, px, glow, 0.10, gap=1)
        text(x + d * 0.5, y + d * 0.5, s, px, glow, 0.10, gap=1)
    return text(x, y, s, px, col)


def screen_text():
    px = 6
    lh = 56
    x0, y0 = 82, 86
    lines = [
        "asdfjkl;;;;;;",
        "jjjjjjjjjjjjj",
        "dfdfdfffffff",
        ";;;;;;;mmmmmm",
        "kkkk]]]]]]]]",
    ]
    for i, s in enumerate(lines):
        glow_text(x0, y0 + i * lh, s, px)
    # the alibi, typed last, in white
    y = y0 + 5 * lh + 8
    glow_text(x0, y, "it was the DOG", px, hexc("#ffffff"), hexc("#9fffc4"))
    y += lh
    rect(x0, y, x0 + 5 * px, y + 7 * px, "#ffffff")  # cursor


def keyboard():
    # perspective keyboard: top edge narrower than bottom
    tl, tr, br, bl = (60, 690), (990, 690), (1020, 965), (10, 965)
    fill_poly([(tl[0] - 8, tl[1] - 8), (tr[0] + 8, tr[1] - 8), (br[0] + 8, br[1] + 10), (bl[0] - 8, bl[1] + 10)], "#2a1c14")
    fill_poly([tl, tr, br, bl], "#cfcac0")
    fill_poly([(bl[0], bl[1] - 14), (br[0], br[1] - 14), br, bl], "#a9a397")
    rows = 5
    ky0, ky1 = 706, 945

    def lerp(a, b, t):
        return a + (b - a) * t

    for r in range(rows):
        ya = lerp(ky0, ky1, r / rows) + 3
        yb = lerp(ky0, ky1, (r + 1) / rows) - 3
        # x extents at this row
        ta = (ya - 690) / (965 - 690)
        tb = (yb - 690) / (965 - 690)
        lxa, rxa = lerp(tl[0], bl[0], ta) + 18, lerp(tr[0], br[0], ta) - 18
        lxb, rxb = lerp(tl[0], bl[0], tb) + 18, lerp(tr[0], br[0], tb) - 18
        n = 14 - (r == 4) * 6
        widths = [1.0] * n
        if r == 4:
            widths = [1.3, 1.3, 1.3, 5.5, 1.3, 1.3, 1.3, 1.3]
        tot = sum(widths)
        acc = 0.0
        for k, wdt in enumerate(widths):
            fa, fb = acc / tot, (acc + wdt) / tot
            acc += wdt
            q = [(lerp(lxa, rxa, fa) + 3, ya), (lerp(lxa, rxa, fb) - 3, ya),
                 (lerp(lxb, rxb, fb) - 3, yb), (lerp(lxb, rxb, fa) + 3, yb)]
            fill_poly([(x, y + 5) for x, y in q], "#8e887c")
            fill_poly(q, "#f5f2ea")
            fill_poly([q[0], q[1], (q[1][0], q[1][1] + 6), (q[0][0], q[0][1] + 6)], "#ffffff")


ORANGE = hexc("#f2933b")
DARK = hexc("#c4621c")
CREAM = hexc("#fff3e0")
INK = hexc("#3a2014")
PINK = hexc("#f47f93")


def cat():
    O = 9  # outline width
    # ---- tail (behind body), curling around the right
    tail = bezier((930, 860), (1040, 820), (1030, 650), (950, 600), 40)
    taper(tail, 62 + O * 2, 38 + O * 2, INK)
    taper(tail, 62, 38, ORANGE)
    for t in (0.35, 0.6, 0.85):
        i = int(t * 40)
        x, y = tail[i]
        line(x - 22, y - 8, x + 22, y + 8, 12, DARK)

    body = ellipse_pts(800, 715, 175, 215)
    haunch = ellipse_pts(865, 845, 135, 95)
    head = ellipse_pts(772, 360, 170, 142)
    ear_l = [(632, 300), (628, 150), (738, 236)]
    ear_r = [(806, 232), (916, 150), (912, 300)]
    # outlines
    for shp in (body, haunch):
        polyline(shp, O * 2, INK, closed=True)
    # fills
    for shp in (body, haunch):
        fill_poly(shp, ORANGE)
    # chest bib
    ellipse(760, 640, 82, 120, CREAM)
    # body stripes
    for k in range(3):
        y = 600 + k * 50
        line(915, y, 960, y + 14, 15, DARK)
    # second front leg, planted on the keys
    leg = rrect_pts(712, 730, 786, 930, 34)
    polyline(leg, O * 2, INK, closed=True)
    fill_poly(leg, ORANGE)
    ellipse(760, 640, 82, 120, CREAM)  # bib overlaps the top of the leg
    ellipse(749, 905, 46 + O, 26 + O, INK)
    ellipse(749, 905, 46, 26, CREAM)
    for dx in (-15, 15):
        line(749 + dx, 890, 749 + dx, 918, 4, INK)
    line(740, 800, 770, 806, 10, DARK)
    line(740, 840, 770, 846, 10, DARK)

    # ---- arm reaching to the keys (paw still on them)
    arm = bezier((700, 620), (640, 660), (600, 720), (560, 800), 30)
    taper(arm, 74 + O * 2, 64 + O * 2, INK)
    taper(arm, 74, 64, ORANGE)
    line(612, 712, 650, 728, 11, DARK)
    line(590, 748, 628, 766, 11, DARK)
    # paw pressing down
    ellipse(552, 812, 58 + O, 36 + O, INK)
    ellipse(552, 812, 58, 36, CREAM)
    for dx in (-24, 0, 24):
        line(552 + dx, 790, 552 + dx * 1.15, 836, 4, INK)
    # impact lines around the paw
    for ang in (200, 230, 260, 290, 320):
        a = math.radians(ang)
        line(552 + math.cos(a) * 82, 812 + math.sin(a) * 58,
             552 + math.cos(a) * 112, 812 + math.sin(a) * 82, 7, INK)

    # ---- head
    for shp in (head, ear_l, ear_r):
        polyline(shp, O * 2, INK, closed=True)
    fill_poly(ear_l, ORANGE)
    fill_poly(ear_r, ORANGE)
    fill_poly([(650, 270), (648, 190), (712, 240)], PINK)
    fill_poly([(830, 240), (894, 190), (892, 270)], PINK)
    fill_poly(head, ORANGE)
    # forehead stripes
    for dx, h in ((-34, 54), (0, 64), (34, 54)):
        line(772 + dx, 224, 772 + dx * 0.8, 224 + h, 15, DARK)
    # cheek stripes
    line(612, 360, 650, 368, 11, DARK)
    line(616, 392, 650, 392, 11, DARK)
    line(932, 360, 894, 368, 11, DARK)
    line(928, 392, 894, 392, 11, DARK)
    # muzzle
    ellipse(772, 432, 88, 55, CREAM)
    # blush
    ellipse(668, 420, 30, 16, PINK, 0.55)
    ellipse(878, 420, 30, 16, PINK, 0.55)

    # eyes: huge, innocent, looking up and away
    for ex in (706, 838):
        ellipse(ex, 345, 52 + 6, 60 + 6, INK)
        ellipse(ex, 345, 52, 60, "#ffffff")
        circle(ex + 18, 328, 31, "#1c120d")
        circle(ex + 8, 316, 11, "#ffffff")
        circle(ex + 30, 342, 5, "#ffffff")
    # raised brows
    polyline(bezier((664, 268), (684, 250), (716, 248), (738, 262), 12), 9, INK)
    polyline(bezier((806, 262), (828, 248), (860, 250), (880, 268), 12), 9, INK)

    # nose + whistling mouth
    fill_poly([(758, 405), (788, 405), (773, 424)], PINK)
    polyline([(758, 405), (788, 405), (773, 424)], 4, INK, closed=True)
    line(773, 424, 773, 440, 5, INK)
    ellipse(790, 456, 15, 17, INK)
    ellipse(790, 458, 8, 9, "#7a2b2b")

    # whiskers
    for dy, ang in ((-8, -0.18), (10, 0.0), (28, 0.18)):
        for side in (-1, 1):
            x0 = 772 + side * 70
            ln = 130 if side > 0 else 104
            pts = [(x0, 430 + dy), (x0 + side * ln, 430 + dy + ln * ang)]
            line(pts[0][0], pts[0][1], pts[1][0], pts[1][1], 4, INK)

    # sweat drop (caught!)
    drop = []
    for i in range(60):
        t = 2 * math.pi * i / 60
        drop.append((624 + 21 * math.sin(t) * math.sin(t / 2), 226 - 30 * math.cos(t)))
    polyline(drop, 8, INK, closed=True)
    fill_poly(drop, "#8fd3ff")
    ellipse(616, 244, 5, 8, "#ffffff")

    # whistle notes
    note(958, 262, 0.95)
    note(944, 112, 0.75)


def note(x, y, s):
    ellipse(x, y, 17 * s, 12 * s, INK, rot=-0.4)
    line(x + 14 * s, y - 4 * s, x + 14 * s, y - 62 * s, 7 * s, INK, cap=False)
    fill_poly([(x + 10 * s, y - 64 * s), (x + 36 * s, y - 50 * s), (x + 36 * s, y - 38 * s), (x + 17 * s, y - 48 * s)], INK)


def dog():
    """The framed party: peeks in from the corner, reading the screen."""
    O = 8
    FUR = hexc("#e9d3b0")
    EAR = hexc("#8a5a36")
    cx, cy = 150, 965
    head = ellipse_pts(cx, cy, 104, 92)
    ear_l = ellipse_pts(cx - 98, cy + 10, 34, 70, rot=0.35)
    ear_r = ellipse_pts(cx + 98, cy + 10, 34, 70, rot=-0.35)
    for shp in (head, ear_l, ear_r):
        polyline(shp, O * 2, INK, closed=True)
    fill_poly(head, FUR)
    fill_poly(ear_l, EAR)
    fill_poly(ear_r, EAR)
    # eyes looking up at the screen
    for ex in (cx - 38, cx + 38):
        ellipse(ex, cy - 22, 22, 25, "#ffffff")
        polyline(ellipse_pts(ex, cy - 22, 22, 25, n=48), 6, INK, closed=True)
        circle(ex + 2, cy - 33, 12, "#1c120d")
        circle(ex - 2, cy - 37, 4, "#ffffff")
    # worried brows
    line(cx - 58, cy - 62, cx - 22, cy - 72, 8, INK)
    line(cx + 22, cy - 72, cx + 58, cy - 62, 8, INK)
    # nose and dropped jaw
    ellipse(cx, cy + 18, 22, 15, INK)
    circle(cx - 6, cy + 13, 4, "#ffffff")
    ellipse(cx, cy + 58, 20, 20, INK)
    ellipse(cx, cy + 64, 12, 10, PINK)
    # the question mark
    qx, qy = cx + 118, cy - 150
    hook = [(qx - 26 + 26 * math.cos(t) + 26, qy - 40 + 30 * math.sin(t))
            for t in [math.pi * (1.0 + 1.5 * i / 24) for i in range(25)]]
    hook += bezier(hook[-1], (qx + 10, qy - 2), (qx, qy - 2), (qx, qy + 14), 12)[1:]
    polyline(hook, 30, "#ffffff")
    circle(qx, qy + 46, 17, "#ffffff")
    polyline(hook, 17, INK)
    circle(qx, qy + 46, 11, INK)


def screen_light_on_cat():
    # cool screen light on the side of the cat facing the monitor
    for i in range(6):
        ellipse(560 - i * 8, 420, 120 - i * 15, 260 - i * 30, "#9fffc8", 0.05)


def main():
    background()
    monitor()
    screen_text()
    keyboard()
    cat()
    dog()
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    w, h, planes = C.downsample(SS)
    write_png(os.path.join(out_dir, "entry.png"), w, h, planes)


if __name__ == "__main__":
    main()
