"""
WISTERIA TUNNEL  -  a film drawn entirely with Python
=====================================================
Six lines of code type themselves on screen and a world grows out of them: a river,
flowering banks and a tunnel of wisteria. The camera glides through it from morning
to moonlight. Every blossom, ripple, star and piano note is code.

HOW TO RUN
  1. Install Python 3.10 or newer.
  2. pip install numpy numba opencv-python pillow imageio-ffmpeg
  3. Quick look (one picture):    python wisteria_tunnel.py --still 8
     Small preview film:          python wisteria_tunnel.py --width 540
     Full HD film with music:     python wisteria_tunnel.py
     4K film with music:          python wisteria_tunnel.py --width 2160

MAKE IT YOURS
  --line1 "..." --line2 "..."     the two big lines at the end
  --line3 "..." --line4 "..."     the two small lines under them
  --clean                         no writing at all
  --seed 7                        a different arrangement of flowers
  --out film.mp4                  name of the finished video

Full HD took about 11 minutes and under 1 GB of memory on a small two-core computer.

Keep the "fonts" folder next to this file for the same lettering. Without it, the film
uses a similar font from your computer.
"""
import argparse, math, os, re, subprocess, time, wave
import cv2
import numpy as np
from numba import njit, prange
from PIL import Image, ImageDraw, ImageFont

_a = argparse.ArgumentParser(description="Wisteria Tunnel: a film drawn with Python")
_a.add_argument("--width", type=int, default=1080, help="540, 1080 or 2160")
_a.add_argument("--fps", type=int, default=30)
_a.add_argument("--seed", type=int, default=42)
_a.add_argument("--still", type=float, nargs="+", help="save single pictures at these seconds")
_a.add_argument("--clean", action="store_true")
_a.add_argument("--line1", default="Keep going.")
_a.add_argument("--line2", default="It gets beautiful.")
_a.add_argument("--line3", default="Comment BLOOM to get the prompt")
_a.add_argument("--line4", default="Made with Python")
_a.add_argument("--out", default="wisteria_tunnel.mp4")
OPT = _a.parse_args()

W = OPT.width // 18 * 18              # picture size (always 9:16)
H = W * 16 // 9
DUR = 30.0
TAU = 2 * math.pi

# ----------------------------------------------------------------------
# THE SCENE, in the same six lines that are typed on screen
# ----------------------------------------------------------------------
RIPPLES, FLOWERS, WISTERIA, FIREFLIES = 6, 5200, 1300, 420
SCRIPT = ['world.sky("morning", "moonlight")', f"world.river(ripples={RIPPLES})", f"world.banks(flowers={FLOWERS})",
          f"world.tunnel(wisteria={WISTERIA})", f"world.fireflies({FIREFLIES})", "world.glide(seconds=26)"]
TYPING = [(0.27, 0.70), (0.97, 1.36), (1.46, 1.93), (1.95, 2.38), (2.55, 2.94), (2.96, 3.38)]


def ease(a, b, x):
    u = np.clip((x - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


def mix(a, b, u):
    return np.asarray(a, float) * (1 - u) + np.asarray(b, float) * u


# ----------------------------------------------------------------------
# CAMERA. Lengths are in "eye heights": the camera floats 1.0 above the water.
# ----------------------------------------------------------------------
def travel(t):
    ramp = lambda u, d: max(0, u) ** 2 / (2 * d) if u < d else u - d / 2
    return 0.95 * ramp(t - 2.4, 2.3) - 0.86 * ramp(t - 20, 6.6)


Z_OPEN = travel(23.0) + 1.25            # where the tunnel ends and the lake begins


def river_x(z):
    """How far the river has wandered sideways at distance z."""
    return (0.36 * (np.sin(0.62 * z + 0.2) + 0.42 * np.sin(1.13 * z + 1.0))) * (1 - ease(Z_OPEN - 6, Z_OPEN + 1, z))


def river_w(z):
    """Half the width of the river."""
    return 0.80 + 0.05 * np.sin(z * 2.1) + 1.10 * ease(Z_OPEN - 4.0, Z_OPEN + 3.5, z)


class View:
    def __init__(s, t):
        s.t, s.z = t, travel(t)
        s.x = float(river_x(s.z + 1.2)) + 0.03 * math.sin(t * 0.5)
        s.dusk, s.night, s.lit = float(ease(4, 12, t)), float(ease(12, 18.5, t)), float(ease(17, 21, t))
        s.hor = (345 + 51 * float(ease(21.8, 26.4, t))) / 360          # horizon height, in picture widths
        s.moon = (float(np.interp(t, [0, 16, 20, 21, 23, 24.8, 30], [.52, .46, .56, .57, .521, .50, .505])),
                  float(np.interp(t, [0, 12, 16, 19, 21, 23, 24, 25.2, 26.4, 30], [.80, .90, .92, .83, .65, .463, .33, .245, .240, .262])))
        s.moon_r = 0.045 + 0.011 * float(ease(20, 21, t)) + 0.039 * float(ease(21, 26, t))
        fog = mix((246, 216, 226), (240, 166, 184), s.dusk)
        fog = mix(fog, (104, 72, 168), s.night)
        s.fog = mix(fog, (92, 90, 206), s.lit)
        g = mix((1.0, .97, 1.03), (1.0, .85, 1.0), s.dusk)
        g = mix(g, (.80, .64, 1.04), s.night)
        s.gain = mix(g, (1.02, .98, 1.40), s.lit)                        # light on the wisteria
        g = mix((1.02, 1.0, .98), (1.03, .90, .86), s.dusk)
        g = mix(g, (.72, .64, .86), s.night)
        s.bank = mix(g, (.80, .80, 1.14), s.lit)                         # light on the river banks


# ----------------------------------------------------------------------
# PAINTING THE FLOWERS. Each one is drawn once, large, then reused at every size.
# ----------------------------------------------------------------------
class Canvas:
    def __init__(s, w, h, big=2):
        s.w, s.h, s.k = w, h, big
        s.c = np.zeros((h * big, w * big, 3), np.uint8)
        s.a = np.zeros((h * big, w * big), np.uint8)

    def _go(s, f, col):
        f(s.c, tuple(float(np.clip(v, 0, 255)) for v in col))
        f(s.a, 255)

    def oval(s, x, y, rx, ry, ang, col):
        k = s.k * 16
        s._go(lambda im, c: cv2.ellipse(im, (int(x * k), int(y * k)), (max(1, int(rx * k)), max(1, int(ry * k))), ang, 0, 360, c, -1, cv2.LINE_AA, 4), col)

    def poly(s, pts, col):
        p = np.int32(np.array(pts) * s.k * 16)
        s._go(lambda im, c: cv2.fillPoly(im, [p], c, cv2.LINE_AA, 4), col)

    def line(s, pts, w, col):
        p = np.int32(np.array(pts) * s.k * 16)
        s._go(lambda im, c: cv2.polylines(im, [p], False, c, max(1, round(w * s.k)), cv2.LINE_AA, 4), col)

    def done(s):
        im = np.dstack([s.c, s.a])
        return cv2.resize(im, (s.w, s.h), interpolation=cv2.INTER_AREA)


# light petal, dark lip
STRANDS = [((230, 92, 176), (148, 18, 104)), ((160, 110, 224), (86, 36, 164)), ((122, 116, 226), (58, 46, 178)),
           ((240, 232, 242), (172, 156, 222)), ((230, 184, 238), (146, 78, 200)), ((190, 134, 200), (108, 52, 134)),
           ((128, 82, 206), (62, 28, 134)), ((250, 178, 212), (210, 84, 150)), ((176, 128, 236), (104, 48, 190)),
           ((206, 176, 240), (122, 84, 206)), ((146, 146, 236), (78, 70, 198)), ((206, 66, 150), (122, 14, 88))]


def strand(r, light, lip):
    """One hanging wisteria cluster: hundreds of small hooded blossoms round a green stem."""
    w, h = 320, 1600
    c = Canvas(w, h, 1)
    light, lip = np.array(light, float), np.array(lip, float)
    ph, items = r.uniform(0, 6), []
    stem = lambda u: w / 2 + 14 * math.sin(ph + u * 4)
    c.line([(stem(u), 20 + u * (h - 70)) for u in np.linspace(0, 1, 40)], 5, (62, 112, 48))
    n = 460
    for i in range(n):
        u = 1 - (1 - (i + r.random()) / n) ** 0.72
        a = r.uniform(0, TAU)
        half = 126 * min(1, u / 0.07 + 0.35) ** 0.6 * (1 - u) ** 0.80 * (0.86 + 0.16 * math.sin(u * 19 + ph) + 0.10 * math.sin(u * 47 + 2 * ph)) * r.uniform(0.60, 1.22) + 5
        size = (24 - 9.5 * u) * r.uniform(0.82, 1.16)
        items.append((math.sin(a), stem(u) + math.cos(a) * half, 44 + u * (h - 100) + r.uniform(-8, 8), size, u))
    for d, x, y, s, u in sorted(items):
        side = (x - w / 2) / 130
        b = (0.76 + 0.27 * d - 0.10 * side + 0.08 * (1 - u)) * r.uniform(0.86, 1.14)
        pale = np.clip(0.34 * (1 - u) ** 2 + r.uniform(-0.08, 0.16), 0, 0.6)
        L = (light * (1 - pale) + np.array([248, 238, 232]) * pale) * b
        D = lip * (0.55 + 0.5 * b)
        t = r.uniform(-14, 14)
        for dx, dy, rr, f in ((-0.44, -0.04, 0.54, 0.84), (0.44, -0.04, 0.54, 0.78), (0, -0.30, 0.64, 1.04)):
            c.oval(x + dx * s, y + (dy + 0.07) * s, rr * s * 1.04, rr * s * 1.0, 0, L * f * 0.45 + D * 0.38)
            c.oval(x + dx * s, y + dy * s, rr * s, rr * s * 0.94, 0, L * f)
        c.oval(x + 0.04 * s, y + 0.44 * s, 0.50 * s, 0.60 * s, t, D)
        c.oval(x - 0.06 * s, y + 0.36 * s, 0.24 * s, 0.32 * s, t, D * 0.72 + L * 0.28)
        c.oval(x + 0.02 * s, y + 0.02 * s, 0.16 * s, 0.08 * s, t, np.array([224, 206, 120]) * min(1, b + .1))
    return c.done()


def crown(r, cols):
    """The round heads of flat, five-petalled flowers at the top of the canopy."""
    w, h = 512, 432
    c = Canvas(w, h, 1)
    items = []
    for i in range(185):
        q = (i + 0.5) / 185
        rad, a = math.sqrt(q), i * 2.39996 + r.uniform(-.2, .2)
        wob = 1 + 0.14 * math.sin(3 * a + 1) + 0.10 * math.sin(5 * a)
        items.append((-rad + r.uniform(-.28, .28), rad * wob, a))
    for _, rad, a in sorted(items):
        x, y = w / 2 + math.cos(a) * rad * 200, h / 2 + math.sin(a) * rad * 165
        col = np.array(cols[r.integers(len(cols))], float) * (1.18 - 0.30 * rad - 0.22 * math.sin(a) * rad) * r.uniform(0.70, 1.22)
        s, flat, tilt = r.uniform(21, 31), max(0.45, 1 - 0.5 * rad * rad), r.uniform(0, TAU)
        for back in (1, 0):
            for j in range(5):
                v = tilt + j * TAU / 5
                px, py = math.cos(v) * s * 0.62, math.sin(v) * s * 0.62
                g = px * flat * math.cos(a) - py * math.sin(a), px * flat * math.sin(a) + py * math.cos(a)
                c.oval(x + g[0], y + g[1] + 2.5 * back, s * 0.52 * (flat + 1) / 2, s * 0.50, 0, col * (0.62 if back else 0.95 + 0.07 * math.cos(v)))
        c.oval(x, y, s * 0.20, s * 0.18, 0, col * 0.22 + (20, 8, 30))
    return c.done()


CROWNS = [[(104, 60, 176), (78, 42, 142), (136, 92, 200)], [(206, 92, 168), (156, 54, 128), (236, 206, 214)],
          [(120, 74, 206), (92, 60, 180), (150, 110, 220)], [(176, 96, 190), (130, 60, 150), (214, 160, 220)],
          [(76, 122, 70), (54, 96, 58), (100, 146, 84)]]


def peony(r, col):
    c, m = Canvas(256, 256, 1), 128
    col = np.array(col, float)
    for ring, (rad, n, s) in enumerate(((88, 11, 36), (62, 9, 34), (38, 7, 28), (17, 5, 19))):
        for j in range(n):
            a = j * TAU / n + ring * 0.37 + r.uniform(-.08, .08)
            x, y = m + math.cos(a) * rad, m + math.sin(a) * rad * 0.94
            f = (0.82 + 0.06 * ring - 0.17 * math.sin(a)) * r.uniform(.93, 1.06)
            for e in (-0.28, 0.28):
                c.oval(x - math.sin(a) * s * e * 1.4 + math.cos(a) * 2, y + math.cos(a) * s * e * 1.4 + 4 + math.sin(a) * 2, s * 0.68, s * 0.68, 0, col * f * 0.66)
            for e in (-0.28, 0.28):
                c.oval(x - math.sin(a) * s * e * 1.4, y + math.cos(a) * s * e * 1.4, s * 0.63, s * 0.63, 0, col * f + (12, 10, 10))
            c.oval(x + math.cos(a) * s * .32, y + math.sin(a) * s * .32, s * .40, s * .40, 0, col * f * 1.05 + (22, 20, 20))
    for j in range(16):
        a, d = r.uniform(0, TAU), r.uniform(0, 15)
        c.oval(m + math.cos(a) * d, m + math.sin(a) * d, 4.5, 4.5, 0, np.array([246, 190, 70]) * r.uniform(.8, 1.06))
    return c.done()


def hedge(r):
    """A leafy cushion that hangs over the edge of the water."""
    w, h = 560, 440
    c = Canvas(w, h, 1)
    p1, p2 = r.uniform(0, 6, 2)
    top = lambda x: 105 + 215 * abs(x / w - 0.5) ** 2.1 * 2.6 + 24 * math.sin(x * .021 + p1) + 14 * math.sin(x * .055 + p2)
    c.oval(w / 2, h * .66, w * .40, h * .27, 0, (24, 44, 22))
    leaves = []
    for _ in range(2300):
        x = np.clip(r.normal(.5, .23), .06, .94) * w
        y = top(x) + (r.random() ** 1.2) * (h - 40 - top(x)) * (1 - .45 * abs(x / w - .5) * 2)
        leaves.append((r.random() + (y / h) * -.5, x, y))
    for _, x, y in sorted(leaves):
        v = np.clip((y - top(x)) / 210, 0, 1)
        lump = .5 + .5 * math.sin(x * .045 + 2 * math.sin(y * .03)) * math.cos(y * .04 + x * .01)
        col = mix((128, 170, 46), (18, 50, 22), min(1, v ** .8 + .30 * lump * (v > .05))) * r.uniform(.52, 1.34)
        c.oval(x, y, r.uniform(9, 14), r.uniform(4, 6), r.uniform(0, 180), col)
    for _ in range(27):
        x = r.uniform(.12, .88) * w
        y, s = top(x) + r.random() * 200, r.uniform(8, 13)
        col = np.array([(246, 176, 206), (240, 184, 214), (206, 160, 230)][r.integers(3)]) * r.uniform(.86, 1.04)
        t = r.uniform(0, TAU)
        for j in range(5):
            c.oval(x + math.cos(t + j * TAU / 5) * s * .7, y + math.sin(t + j * TAU / 5) * s * .7, s * .58, s * .58, 0, col)
        c.oval(x, y, s * .27, s * .27, 0, (240, 200, 90))
    return c.done()


def grass(r):
    w, h = 320, 360
    c = Canvas(w, h, 1)
    for i in range(130):
        x, tall, lean = r.uniform(40, 280), r.uniform(.45, .97) * h, r.uniform(-46, 46)
        f = r.uniform(.5, 1.15)
        if i % 11 == 0:
            q, y = r.uniform(12, 18), h - tall * .8
            c.poly([(x, h), (x + lean * .3 - q, h - tall * .4), (x + lean, y), (x + lean * .3 + q, h - tall * .4)], np.array([36, 92, 52]) * f)
        else:
            c.poly([(x - 3.4, h), (x + lean * .35 - 2, h - tall * .55), (x + lean, h - tall), (x + lean * .35 + 2, h - tall * .55), (x + 3.4, h)], np.array([32, 72, 38]) * f)
    im = c.done()
    f = np.clip((h - np.arange(h)) / 60, 0, 1)[:, None, None]
    return (im * f).astype(np.uint8)


def trunk(r):
    w, h = 128, 1024
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    v = yy / h
    half = 30 + 22 * v ** 2.2 + 3 * np.sin(yy * .05)
    n = cv2.resize(r.random((64, 32)).astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    n2 = cv2.resize(r.random((22, 64)).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    e = (xx - w / 2 + (n - .5) * 6) / half
    m = np.clip((1 - np.abs(e)) * half, 0, 1)
    f = (.58 + .34 * np.sqrt(np.clip(1 - e * e, 0, 1)) - .20 * e) * (.62 + .40 * n + .34 * n2)
    return np.dstack([np.clip(np.array([88, 52, 60]) * f[..., None], 0, 255) * m[..., None], m * 255]).astype(np.uint8)


def petal(r, k):
    c = Canvas(96, 96, 2)
    c.oval(48, 48, 36, (30, 20, 11, 24)[k], 28 * k, (250, 196, 236))
    c.oval(43, 45, 24, (18, 11, 5, 14)[k], 28 * k, (255, 220, 246))
    return c.done()


def glow():
    y, x = (np.mgrid[0:128, 0:128] - 63.5) / 63.5
    d = np.hypot(x, y)
    v = np.clip(np.exp(-d * d * 9) * .42 + np.exp(-d * d * 110) * 1.1 + .20 * np.exp(-np.abs(x * y) * 420) * np.exp(-d * 5), 0, 1) * np.clip((1 - d) * 4, 0, 1)
    return v.astype(np.float32)


class Atlas:
    """All sprites and their smaller copies, packed one after another in memory."""

    def __init__(s):
        s.data, s.at, s.n = [], [], 0

    def add(s, im):
        levels = []
        while len(levels) < 8:
            levels.append((s.n, im.shape[1], im.shape[0]))
            s.data.append(im.reshape(-1))
            s.n += im.size
            im = cv2.resize(im, (max(2, im.shape[1] // 2), max(2, im.shape[0] // 2)), interpolation=cv2.INTER_AREA)
        s.at.append(levels)
        return len(s.at) - 1

    def pack(s):
        return np.concatenate(s.data), np.array(s.at, np.int64)


@njit(cache=True, parallel=True, fastmath=True)
def paint(img, data, at, L, fog):
    """Draws a back-to-front list of sprites. Columns of L:
    sprite, centre x, top y, width, height, sway at the bottom, gain r g b, fog, alpha, lift"""
    FH, FW = img.shape[:2]
    bands = 16
    for b in prange(bands):
        Y0, Y1 = FH * b // bands, FH * (b + 1) // bands
        for i in range(L.shape[0]):
            k = int(L[i, 0]); cx = L[i, 1]; ty = L[i, 2]; w = L[i, 3]; h = L[i, 4]; sway = L[i, 5]
            if ty >= Y1 or ty + h <= Y0 or w < .4 or h < .4:
                continue
            ratio = max(at[k, 0, 1] / w, at[k, 0, 2] / h * .9)
            lev = 0
            while lev < 7 and ratio > 1.45:
                ratio *= .5
                lev += 1
            o, sw, sh = at[k, lev]
            f = L[i, 9]; al = L[i, 10]
            gr = L[i, 6] * (1 - f) * al; gg = L[i, 7] * (1 - f) * al; gb = L[i, 8] * (1 - f) * al
            fr = fog[0] * f * al / 255; fg = fog[1] * f * al / 255; fb = fog[2] * f * al / 255
            for y in range(max(Y0, int(math.ceil(ty))), min(Y1, int(ty + h) + 1)):
                v = (y - ty) / h
                if v < 0 or v >= 1:
                    continue
                sy = v * sh - .5
                y0 = int(math.floor(sy)); fy = sy - y0
                ya = min(max(y0, 0), sh - 1); yb = min(max(y0 + 1, 0), sh - 1)
                left = cx - w / 2 + sway * v * v
                x0 = max(0, int(math.ceil(left))); x1 = min(FW, int(left + w) + 1)
                sc = sw / w
                for x in range(x0, x1):
                    sx = (x - left) * sc - .5
                    xf = int(math.floor(sx)); fx = sx - xf
                    xa = min(max(xf, 0), sw - 1); xb = min(max(xf + 1, 0), sw - 1)
                    p = o + (ya * sw + xa) * 4; q = o + (ya * sw + xb) * 4
                    m = o + (yb * sw + xa) * 4; n = o + (yb * sw + xb) * 4
                    c0 = (1 - fx) * (1 - fy); c1 = fx * (1 - fy); c2 = (1 - fx) * fy; c3 = fx * fy
                    a = data[p + 3] * c0 + data[q + 3] * c1 + data[m + 3] * c2 + data[n + 3] * c3
                    if a < 1:
                        continue
                    u = 1 - a * al / 255
                    img[y, x, 0] = img[y, x, 0] * u + (data[p] * c0 + data[q] * c1 + data[m] * c2 + data[n] * c3) * gr + a * fr
                    img[y, x, 1] = img[y, x, 1] * u + (data[p + 1] * c0 + data[q + 1] * c1 + data[m + 1] * c2 + data[n + 1] * c3) * gg + a * fg
                    img[y, x, 2] = img[y, x, 2] * u + (data[p + 2] * c0 + data[q + 2] * c1 + data[m + 2] * c2 + data[n + 2] * c3) * gb + a * fb


@njit(cache=True)
def add_glow(img, g, cx, cy, r, cr, cg, cb):
    FH, FW = img.shape[:2]
    n = g.shape[0]
    for y in range(max(0, int(cy - r)), min(FH, int(cy + r) + 1)):
        for x in range(max(0, int(cx - r)), min(FW, int(cx + r) + 1)):
            v = g[min(n - 1, max(0, int((y - cy + r) / (2 * r) * n))), min(n - 1, max(0, int((x - cx + r) / (2 * r) * n)))]
            img[y, x, 0] += (255 - min(255, img[y, x, 0])) / 255 * v * cr
            img[y, x, 1] += (255 - min(255, img[y, x, 1])) / 255 * v * cg
            img[y, x, 2] += (255 - min(255, img[y, x, 2])) / 255 * v * cb


# ----------------------------------------------------------------------
# WATER: a mirror, folded by a few moving waves
# ----------------------------------------------------------------------
def smooth_noise(r, n, size):
    a = sum(cv2.resize(np.tile(r.random((n * 2**i, n * 2**i)).astype(np.float32), (1, 1)), (size, size), interpolation=cv2.INTER_CUBIC) * .55**i for i in range(4))
    a = (a - a.mean()) / a.std()
    k = np.clip(np.minimum(np.arange(size), size - 1 - np.arange(size)) / (size * .2), 0, 1).astype(np.float32)
    a = a * k + np.roll(a, size // 2, 1) * (1 - k)
    return (a * k[:, None] + np.roll(a, size // 2, 0) * (1 - k[:, None])).astype(np.float32)


@njit(cache=True, fastmath=True)
def look(n, u, v):
    s = n.shape[0]
    fu, fv = math.floor(u), math.floor(v)
    a, b = u - fu, v - fv
    i, j, i2, j2 = int(fu) % s, int(fv) % s, (int(fu) + 1) % s, (int(fv) + 1) % s
    return (n[j, i] * (1 - a) + n[j, i2] * a) * (1 - b) + (n[j2, i] * (1 - a) + n[j2, i2] * a) * b


@njit(cache=True, parallel=True, fastmath=True)
def water(img, mir, noise, waves, t, hor, camx, camz, cen, wid, dz, tone, shine, lane, ground, fog, power, reveal, ripple):
    FH, FW = img.shape[:2]
    mh, mw = mir.shape[:2]
    top = int(hor * FW)
    nw = waves.shape[0]
    for y in prange(top, FH):
        dy = max((y + .5) / FW - hor, .0012)
        z = min(1 / dy, 90.)
        Z = camz + z
        k = min(cen.shape[0] - 1, int(z / dz))
        c, w = cen[k], wid[k]
        far = math.exp(-z / 14)
        far2 = min(1., max(0., (z - 3.5) / 7))
        fg = 1 - math.exp(-max(0., z - 6) / 34)
        foot = z * z / FW                                       # how much water one pixel row covers
        for x in range(FW):
            X = (x / FW - .5) * z + camx
            wx = look(noise, X * 190, Z * 520 + t * 26)
            wy = look(noise, X * 74 + 90, Z * 150 - t * 17)
            s, sx = 0., 0.
            for i in range(nw):
                fz = waves[i, 0]
                fade = 1 / (1 + (foot * fz * .55) ** 2)
                p = Z * fz + X * waves[i, 1] * 1.7 + wy * 1.75 + wx * .55 + t * waves[i, 2] + waves[i, 3]
                s += math.sin(p) * waves[i, 4] * fade
                sx += math.cos(p * .8 + i) * waves[i, 4] * fade
            s = (s + wx * .18) * ripple
            sx = (sx + wy * .3) * ripple
            # the mirrored picture, pushed about by the waves
            u = (x / FW + sx * (.0040 + .0055 * min(dy, .5))) * mw
            v = (dy + s * (.004 + .030 * min(dy, .6)) + .002) * mw
            iu = min(mw - 2, max(0, int(u))); iv = min(mh - 2, max(0, int(v)))
            fu = min(1., max(0., u - iu)); fv = min(1., max(0., v - iv))
            hi = max(0., s * .52 + .24 + .15 * wy + .05 * wx)
            hi = hi ** 1.7 * 1.05 + .45 * far2
            ln = math.exp(-((x / FW - lane[0] + sx * .02) / (lane[1] + min(dy, .45) * lane[2])) ** 2)
            sp = hi * ln * power
            d = abs(X - c)
            edge = min(1., max(0., (w - d) / .34))              # banks darken the water beside them
            edge = .42 + .58 * edge * (2 - edge)
            land = min(1., max(0., (d - w - .14) * FW * dy * .8))
            for q in range(3):
                m = (mir[iv, iu, q] * (1 - fu) + mir[iv, iu + 1, q] * fu) * (1 - fv) + (mir[iv + 1, iu, q] * (1 - fu) + mir[iv + 1, iu + 1, q] * fu) * fv
                b = m * (.44 + .20 * (1 - far)) + tone[q] * (.75 + .25 * s)
                b = b * edge
                sp2 = min(1., sp * (.35 + .65 * edge))
                b = b * (1 - sp2) + shine[q] * sp2
                b = b * (1 - land) + ground[q] * (.95 + .05 * wx) * land
                b = b * (1 - fg) + fog[q] * fg
                img[y, x, q] = img[y, x, q] * (1 - reveal) + b * reveal


# ----------------------------------------------------------------------
# THE WORLD
# ----------------------------------------------------------------------
class World:
    def __init__(s, seed):
        print("growing the flowers ...", flush=True)
        r = np.random.default_rng(seed)
        A = Atlas()
        s.strand = [A.add(strand(r, *c)) for c in STRANDS]
        s.crown = [A.add(crown(r, c)) for c in CROWNS]
        s.peony = [A.add(peony(r, c)) for c in ((250, 158, 172), (248, 184, 200), (232, 176, 226), (206, 194, 238), (246, 140, 156), (252, 206, 214))]
        s.hedge = [A.add(hedge(r)) for _ in range(4)]
        s.grass = [A.add(grass(r)) for _ in range(3)]
        s.trunk = [A.add(trunk(r)) for _ in range(2)]
        s.petal = [A.add(petal(r, k)) for k in range(4)]
        s.data, s.at = A.pack()
        s.glow = glow()
        s.noise = smooth_noise(r, 8, 512)
        s.cloud = smooth_noise(r, 3, 1024)
        s.stars = r.random((420, 4))
        s.ridge = [sum(np.interp(np.linspace(0, 1, 1200), np.linspace(0, 1, n), r.normal(size=n)) * .55**k for k, n in enumerate((14, 34, 80, 190))) for _ in range(3)]
        s.waves = np.array([(17 + 7.5 * i + r.uniform(-1, 1), (-1) ** i * r.uniform(1.2, 3.4), 1.1 + .22 * i, r.uniform(0, 6), 1 / (1 + .16 * i)) for i in range(RIPPLES)])
        s.waves[:, 4] /= np.sqrt((s.waves[:, 4] ** 2).sum() / 1.6)
        s.items(r)
        s.flies = np.stack([r.uniform(-2.6, 2.6, FIREFLIES), r.uniform(-.85, 1.0, FIREFLIES), r.uniform(8, Z_OPEN + 14, FIREFLIES), r.uniform(0, 6.28, FIREFLIES)], 1)
        s.drift = np.stack([r.random(52), r.random(52), r.uniform(.2, 1, 52), r.uniform(0, 6.28, 52)], 1)
        s.float = np.stack([r.uniform(-1.6, 1.6, 620), r.uniform(1, Z_OPEN + 14, 620), r.uniform(.010, .021, 620), r.integers(0, 4, 620)], 1)
        s.write = Writing()

    def items(s, r):
        """Everything that stands or hangs: sprite, x, z, top, height, width, kind, phase, light.
        Heights are measured from the camera's eye; the water is at -1."""
        R = []
        # the tunnel
        pick = np.array([14, 13, 13, 12, 9, 6, 9, 9, 12, 7, 10, 12], float)
        for i in range(WISTERIA):
            z = r.uniform(.5, Z_OPEN)
            x = r.uniform(-2.65, 2.65)
            side = min(1, abs(x) / 1.5)
            low = .13 - .75 * side**1.6
            tip = low + (r.random() ** 1.25) * (2.1 - .3 * side)
            if z > Z_OPEN - 3.2:
                tip = max(tip, .62 * (1 - .8 * side) + r.uniform(0, .5))
            long = r.uniform(.75, 1.45) * (1 + .15 * side)
            wide = long * r.uniform(.17, .25)
            R.append((s.strand[r.choice(12, p=pick / pick.sum())], x, z, tip + long, long, wide, 0, r.uniform(0, 6.28), r.uniform(.84, 1.12)))
        for i in range(150):
            z, x = r.uniform(.8, Z_OPEN), r.uniform(-3, 3)
            q = r.uniform(.38, .66)
            R.append((s.crown[r.choice(5, p=[.32, .27, .21, .20, 0])], x, z, r.uniform(1.3, 2.7), q * r.uniform(.6, .84), q, 1, 0, r.uniform(.85, 1.1)))
        # the avenue of trees beside the lake
        z = Z_OPEN - 3.0
        while z < Z_OPEN + 26:
            for sd in (-1, 1):
                zz, x = z + r.uniform(-.4, .4), sd * (3.30 + r.uniform(-.2, .3))
                R.append((s.trunk[r.integers(2)], x, zz + .02, 1.75, 2.72, .42, 2, -sd * r.uniform(.12, .42), 1))
                for j in range(30):                                  # a dome of blossom round each tree
                    a, b = r.uniform(-1, 1), r.uniform(-.8, .6)
                    high = 3.05 - 1.15 * a * a - .4 * b * b + r.uniform(-.5, .25)
                    long = min(high - r.uniform(.30, .85), r.uniform(1.1, 2.0))
                    R.append((s.strand[r.choice(12, p=np.array([7, 17, 8, 24, 17, 2, 4, 12, 18, 17, 7, 2]) / 135)], x + a * 1.30, zz + b, high, long, long * r.uniform(.24, .32), 0, r.uniform(0, 6.28), r.uniform(.98, 1.24)))
                for j in range(7):
                    q, a = r.uniform(.55, 1.0), r.uniform(-1, 1)
                    R.append((s.crown[r.choice((1, 2, 3, 3))], x + a * 1.15, zz + r.uniform(-.3, .7), 3.55 - 1.0 * a * a + r.uniform(-.3, .35), q * .84, q, 1, 0, r.uniform(1.05, 1.35)))
            z += 1.75
        # the banks: a hedge at the water's edge, then grass and peonies behind it
        z = .7
        end = Z_OPEN + 26
        while z < end:
            for sd in (-1, 1):
                q = r.uniform(.42, .74)
                zz = z + r.uniform(-.08, .08)
                R.append((s.hedge[r.integers(4)], sd * (float(river_w(zz)) + .16 + r.uniform(-.03, .08)), zz, -1 + q * .70, q * .76, q, 3, r.uniform(0, 1), r.uniform(.86, 1.08)))
                R.append((s.hedge[r.integers(4)], sd * (float(river_w(zz)) + .46), zz + .1, -1 + q * .72, q * .72, q, 3, r.uniform(0, 1), r.uniform(.66, .86)))
            z += .20 if z < Z_OPEN + 6 else .30
        for i in range(FLOWERS):
            z = r.uniform(.8, end)
            sd = r.choice((-1, 1))
            x = sd * (float(river_w(z)) + .34 + 3.2 * r.random() ** 1.55)
            if i % 4 == 0:
                q = r.uniform(.48, .72)
                R.append((s.grass[r.integers(3)], x, z + .03, -1 + q * .95, q, q * .92, 3, 0, r.uniform(.7, 1.05)))
            else:
                q = r.uniform(.12, .215)
                R.append((s.peony[r.integers(6)], x, z, -1 + r.uniform(.36, .70), q * r.uniform(.78, .95), q, 4, r.uniform(0, 6.28), r.uniform(.9, 1.08)))
        R = np.array(R, float)
        R[:, 1] += river_x(R[:, 2])
        s.R = R[np.argsort(-R[:, 2])]

    def sprites(s, v, FW, mirror=False):
        """Projects the world onto the picture. For the reflection, heights are measured from below."""
        R, t = s.R, v.t
        z = R[:, 2] - v.z
        R = R[(z > .42) & (z < 34)]
        z = R[:, 2] - v.z
        kind = R[:, 6]
        hang = (kind <= 2)
        born = np.where(hang, ease(0, 1, (t - 2.32 - .035 * np.minimum(z, 9) - .06 * np.sin(R[:, 7] * 3)) / .42), ease(0, 1, (t - 1.80 - .03 * np.minimum(z, 8)) / .38))
        keep = born > .01
        R, z, kind, hang, born = R[keep], z[keep], kind[keep], hang[keep], born[keep]
        if not len(R):
            return np.zeros((0, 11))
        q = FW / z
        L = np.zeros((len(R), 11))
        top, high = R[:, 3] + (2 if mirror else 0), R[:, 4] * np.where(kind == 4, 1, born)
        top = np.where(kind >= 3, top - R[:, 4] * (1 - born) * .95, top)
        L[:, 0] = R[:, 0]
        L[:, 1] = FW / 2 + (R[:, 1] - v.x) * q
        L[:, 2] = v.hor * FW - top * q if not mirror else 1.45 * FW - top * q
        L[:, 3], L[:, 4] = R[:, 5] * q, high * q
        wind = np.sin(R[:, 7] + t * 1.15 + R[:, 2] * .5)
        L[:, 5] = np.where(kind == 0, .045 * wind * R[:, 4], np.where(kind == 2, R[:, 7], 0)) * q
        L[:, 1] += np.where(kind == 4, .006 * wind, 0) * q
        near = np.clip(1.10 - .035 * z, .8, 1.08)[:, None]
        gain = np.where(hang[:, None], v.gain, v.bank) * near * R[:, 8:9]
        gain = np.where((kind == 1)[:, None], gain * (.86 + .12 * v.lit), gain)
        gain = np.where((kind == 2)[:, None], np.array([.78, .66, .82]) * (1 - .15 * v.lit), gain)
        gain = np.where(((kind == 4) & (v.lit > 0))[:, None], gain * (1 + .16 * v.lit), gain)
        L[:, 6:9] = gain
        reach = 11.5 + 3 * v.dusk + 6 * v.night + 14 * v.lit
        L[:, 9] = np.clip((1 - np.exp(-np.maximum(z - 1.8, 0) / reach)) * np.where(hang, 1, .80), 0, .93)
        L[:, 10] = np.where(kind <= 1, np.clip((z - .42) / .35, 0, 1), 1) * np.where(hang, np.clip(born * 3, 0, 1), 1)
        on = (L[:, 1] + L[:, 3] > 0) & (L[:, 1] - L[:, 3] < FW)
        return L[on]

    def sky(s, v):
        t = v.t
        FW = 540
        FHs = int(v.hor * FW) + 2
        y, x = np.mgrid[0:FHs, 0:FW].astype(np.float32) / FW
        f = y / v.hor
        at = [0, .17, .35, .52, .70, .84, .93, 1]
        day = [(166, 140, 190), (190, 161, 206), (213, 181, 216), (238, 208, 226), (253, 233, 238), (255, 250, 243), (255, 253, 244), (252, 240, 236)]
        eve = [(112, 58, 166), (142, 76, 176), (174, 102, 178), (208, 134, 178), (236, 166, 172), (250, 196, 170), (255, 216, 176), (255, 224, 188)]
        nig = [(24, 26, 78), (32, 35, 96), (40, 44, 116), (47, 52, 134), (58, 62, 156), (74, 78, 184), (98, 96, 206), (118, 112, 220)]
        pal = mix(mix(day, eve, v.dusk), nig, v.night)
        im = np.stack([np.interp(f[:, 0], at, pal[:, c]) for c in range(3)], -1)[:, None].repeat(FW, 1).astype(np.float32)
        mx, my = v.moon
        d = np.hypot(x - mx, y - my)
        u = ((x * 420 + t * 3) % 1023).astype(np.float32)
        cl = cv2.remap(s.cloud, u, ((y * 640) % 1023).astype(np.float32), cv2.INTER_LINEAR)
        cl2 = cv2.remap(s.cloud, (u * 1.7 + 200) % 1023, ((y * 1500 + 300) % 1023).astype(np.float32), cv2.INTER_LINEAR)
        cl = np.clip(.5 + .36 * cl + .22 * cl2, 0, 1.6)
        im += (cl - .5)[..., None] * mix((14, 10, 14), (58, 48, 78), v.night)
        im += (np.exp(-(d / .30) ** 2) * v.night * 1.0)[..., None] * np.array([34, 37, 48])
        im += (np.exp(-(d / .13) ** 2) * v.night)[..., None] * np.array([20, 21, 27])
        im += (np.exp(-(d / .20) ** 2) * (1 - v.night) * v.dusk)[..., None] * np.array([34, 34, 20])
        out = cv2.resize(im.astype(np.float32), (W, round(FHs * W / FW)), interpolation=cv2.INTER_CUBIC)
        out = out[: int(v.hor * W)]
        k = W / 1080
        if v.night > .2:
            for a, b, m, p in s.stars:
                X, Y = (a * 1.05 - .02 + t * .0006) * W, b * .98 * out.shape[0]
                g = (v.night - .2) / .8 * m**3 * (175 + 60 * math.sin(p * 40 + t * 2)) * (1 - .5 * b)
                if g > 6 and math.hypot(X / W - mx, Y / W - my) > v.moon_r * 1.1:
                    q = max(.7, (.8 + 1.1 * m**6) * k)
                    cv2.circle(out, (int(X * 16), int(Y * 16)), int(q * 16), tuple(float(o) + g for o in out[int(Y), min(W - 1, max(0, int(X)))]), -1, cv2.LINE_AA, 4)
        plain = out.copy()                                       # for the reflection
        # the full moon
        mr = v.moon_r * W
        show = float(ease(12.5, 17, t))
        Y0, Y1, X0, X1 = max(0, int(my * W - mr - 2)), min(out.shape[0], int(my * W + mr + 3)), max(0, int(mx * W - mr - 2)), int(mx * W + mr + 3)
        if show > 0 and Y1 > Y0:
            yy, xx = np.mgrid[Y0:Y1, X0:X1].astype(np.float32)
            p, q = (xx - mx * W) / mr, (yy - my * W) / mr
            rr = np.hypot(p, q)
            tex = cv2.remap(s.cloud, (p * 90 + 300).astype(np.float32), (q * 90 + 500).astype(np.float32), cv2.INTER_LINEAR)
            c = np.array([236, 232, 214]) - (rr**3 * 20 + np.clip(tex, -.5, 2) * 9 - 5 * q)[..., None] * np.array([1, .95, .9])
            m = (np.clip((1 - rr) * mr + .5, 0, 1) * show)[..., None]
            out[Y0:Y1, X0:X1] = out[Y0:Y1, X0:X1] * (1 - m) + c * m
        # hills
        yy = np.arange(out.shape[0])[:, None]
        for i, (lift, amp, c1, c2, c3) in enumerate(((.034, .011, (222, 184, 214), (206, 128, 172), (64, 62, 162)), (.006, .010, (190, 150, 196), (146, 88, 158), (42, 42, 126)))):
            line = np.interp(np.linspace(60, 900, W) + t * 3, np.arange(1200), s.ridge[i])
            up = v.hor * W - (lift + amp * line * (1 if i == 0 else 1.2)) * W
            m = np.clip(yy - up[None] + .5, 0, 1)[..., None]
            col = mix(mix(c1, c2, v.dusk), c3, v.night)
            out, plain = out * (1 - m) + col * m, plain * (1 - m) + col * m
        return out.astype(np.float32), plain.astype(np.float32)

    def frame(s, t):
        v = View(t)
        img = np.empty((H, W, 3), np.float32)
        sky, plain = s.sky(v)
        top = sky.shape[0]
        begin = float(ease(.72, 1.22, t))
        sky = mix((8, 7, 36), sky, begin).astype(np.float32)
        img[:top] = sky
        plain = mix((8, 7, 36), plain, begin).astype(np.float32)
        img[top:] = (8, 7, 36)
        # 1. a small upside-down copy of the world, for the river to reflect
        mw = min(720, W)
        mir = np.empty((int(1.45 * mw), mw, 3), np.float32)
        mir[:] = cv2.resize(plain, (mw, len(mir)), interpolation=cv2.INTER_AREA)
        paint(mir, s.data, s.at, s.sprites(v, mw, True), v.fog)
        mir = cv2.GaussianBlur(mir[::-1].copy(), (0, 0), sigmaX=mw / 520, sigmaY=mw / 130)
        # 2. the water
        dz = .02
        Z = v.z + np.arange(4600) * dz
        shine = mix(mix((255, 244, 240), (255, 206, 200), v.dusk), (178, 184, 244), v.night)
        tone = mix(mix((44, 24, 62), (50, 18, 58), v.dusk), (4, 3, 34), v.night)
        ground = mix((58, 74, 40), (40, 52, 34), v.dusk) * mix((1, 1, 1), (.42, .46, .86), v.night)
        if t < 2.4:
            ground = mix((112, 124, 92), ground, float(ease(1.8, 2.3, t)))
        power = (1.0 - .10 * v.dusk) * (1 - .60 * ease(12, 16, t) + .62 * ease(17, 20.5, t) - .14 * ease(22, 26, t))
        lane = np.array([mix(.5, v.moon[0], v.night), .10 + .03 * (1 - v.night), .42 + .06 * (1 - v.night)], float)
        water(img, mir, s.noise, s.waves, t, v.hor, v.x, v.z, river_x(Z).astype(np.float64), river_w(Z).astype(np.float64), dz,
              tone, shine, lane, ground, mix(v.fog, sky[-1].mean(0), .55), float(power), float(ease(.78, 1.25, t)), float(ease(1.15, 1.6, t)))
        # 3. petals resting on the water
        P = s.float
        z = P[:, 1] - v.z
        ok = (z > 1.0) & (z < 9) & (np.abs(P[:, 0]) < river_w(P[:, 1]) * .92) & (t > 2.6)
        if ok.any():
            q = W / z[ok]
            L = np.zeros((ok.sum(), 11))
            L[:, 0] = s.petal[0]
            L[:, 1] = W / 2 + (P[ok, 0] + river_x(P[ok, 1]) - v.x + .01 * np.sin(t + P[ok, 1] * 9)) * q
            L[:, 3], L[:, 4] = P[ok, 2] * 2.2 * q, P[ok, 2] * .85 * q
            L[:, 2] = v.hor * W + q - L[:, 4] / 2
            L[:, 6:9], L[:, 9], L[:, 10] = v.gain * .95, .1, .9
            paint(img, s.data, s.at, L, v.fog)
        # 4. everything that stands and hangs
        paint(img, s.data, s.at, s.sprites(v, W), v.fog)
        # 5. mist, fireflies and drifting petals
        day = 1 - v.night
        if day > 0 and t > 1:
            yy, xx = np.mgrid[0:160, 0:90].astype(np.float32) / 90
            m = np.exp(-((xx - .53) / .42) ** 2 - ((yy - v.hor + .01) / np.where(yy < v.hor, .17, .055)) ** 2) * .34 * day * float(ease(1, 2.6, t))
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
            img = img * (1 - m) + mix((255, 236, 236), (255, 200, 190), v.dusk).astype(np.float32) * m
        img = np.ascontiguousarray(img, np.float32)
        if v.night > .05:
            for x, y, z0, a in s.flies:
                z = z0 - v.z
                if not .7 < z < 11:
                    continue
                f = v.night * (.25 + .75 * (.5 + .5 * math.sin(a * 5 + t * 2.1)) ** 2) * min(1, (11 - z) / 4)
                X = W / 2 + (x + river_x(z0) - v.x + .10 * math.sin(t * .7 + a)) * W / z
                Y = v.hor * W - (y + .10 * math.cos(t * .6 + a * 2)) * W / z
                add_glow(img, s.glow, X, Y, max(3 * W / 1080, min(.070, .13 / z) * W * (.6 + .5 * f)), 255 * f, 214 * f, 222 * f)
        if t > 2.7:
            D = s.drift[np.argsort(s.drift[:, 2])]
            L = np.zeros((len(D), 11))
            size = (.0035 + .022 * D[:, 2] ** 9 + .0035 * D[:, 2]) * W
            L[:, 0] = [s.petal[int(a * 3 + t * (1 + a * .2)) % 4] for a in D[:, 3]]
            L[:, 1] = ((D[:, 0] + .05 * np.sin(D[:, 3] + t * .9) + t * .013) % 1.16 - .08) * W
            L[:, 2] = ((D[:, 1] + (t * .030 + v.z * .028) * D[:, 2]) % 1.16 - .08) * H
            L[:, 3], L[:, 4] = size * 1.7, size * 1.7
            L[:, 6:9], L[:, 10] = mix((1, 1, 1), (.86, .84, 1.06), v.night), .92 * float(ease(2.7, 3.4, t))
            paint(img, s.data, s.at, L, v.fog)
        # 6. a soft glow round everything bright, darker corners, then the writing
        small = cv2.resize(img, (W // 4 if W > 600 else W // 2, H // 4 if W > 600 else H // 2), interpolation=cv2.INTER_AREA)
        hot = np.maximum(small - mix((222, 222, 222), (128, 120, 160), v.lit).astype(np.float32), 0)
        n = small.shape[1]
        cv2.circle(hot, (int(v.moon[0] * n), int(v.moon[1] * n)), int(v.moon_r * n * 1.06), (0, 0, 0), -1) if v.night > .5 else None
        halo = cv2.GaussianBlur(hot, (0, 0), n * .008) * .34 + cv2.GaussianBlur(hot, (0, 0), n * .035) * (.14 + .20 * v.lit)
        img += cv2.resize(halo.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        yy, xx = np.mgrid[-1:1:160j, -1:1:90j].astype(np.float32)
        img *= cv2.resize(1.02 - .13 * (xx * xx * .8 + yy * yy) ** 1.4, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
        if not OPT.clean:
            s.write.panel(img, t)
            s.write.closing(img, t)
        img *= float(ease(.04, .34, t) * (1 - ease(29.4, 29.97, t)))
        return np.clip(img + .5, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------
# WRITING
# ----------------------------------------------------------------------
def font(names, size):
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
    for n in names:
        for p in (os.path.join(here, n), n):
            try:
                return ImageFont.truetype(p, max(6, round(size)))
            except OSError:
                pass
    return ImageFont.load_default(max(6, round(size)))


ROMAN = ("CormorantGaramond-Medium.ttf", "georgia.ttf", "Georgia.ttf", "times.ttf", "LiberationSerif-Regular.ttf", "DejaVuSerif.ttf")
ITALIC = ("CormorantGaramond-MediumItalic.ttf", "georgiai.ttf", "Georgia Italic.ttf", "timesi.ttf", "LiberationSerif-Italic.ttf", "DejaVuSerif-Italic.ttf")
MONO = ("LiberationMono-Regular.ttf", "consola.ttf", "Menlo.ttc", "cour.ttf", "DejaVuSansMono.ttf")


class Writing:
    def __init__(s):
        k = s.k = W / 360
        s.mono, s.tab = font(MONO, 12.2 * k), font(MONO, 9 * k)
        s.lines = []
        for text, names, y, size, a, b, col in ((OPT.line1, ROMAN, 164.5, 43, 23.75, 24.9, "#fffaf0"), (OPT.line2, ITALIC, 206, 37.5, 24.9, 26.0, "#ffd99c"),
                                                (OPT.line3, ROMAN, 467, 21, 26.8, 27.8, "#f3ecff"), (OPT.line4, ROMAN, 493.5, 14.5, 27.5, 28.3, "#c3bce4")):
            f = font(names, size * k)
            while f.getlength(text) > W * .92:
                size *= .96
                f = font(names, size * k)
            im = Image.new("RGBA", (W, round(size * 1.9 * k)))
            d, x = ImageDraw.Draw(im), (W - f.getlength(text)) / 2
            for part in re.split("(BLOOM)", text):
                d.text((x, im.height / 2), part, fill="#ffb3e2" if part == "BLOOM" else col, font=f, anchor="lm")
                x += f.getlength(part)
            q = np.asarray(im).astype(np.float32)
            m = q[..., 3] / 255
            s.lines.append((q[..., :3], m, cv2.GaussianBlur(m, (0, 0), 3.2 * k), cv2.GaussianBlur(m, (0, 0), 6 * k), round(y * k - im.height / 2), a, b))

    def panel(s, img, t):
        k = s.k
        show = float(ease(.10, .30, t) * (1 - ease(3.58, 3.98, t)))
        if show <= 0:
            return
        w, h = round(314 * k), round(143 * k)
        im = Image.new("RGBA", (w, h))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((1, 1, w - 2, h - 2), 10 * k, (14, 10, 40, 222), (160, 128, 200, 190), max(1, round(.7 * k)))
        for j, c in enumerate(("#ff7a90", "#ffcc66", "#7be0a0")):
            d.ellipse(((13 + 11 * j - 3) * k, 11 * k, (13 + 11 * j + 3) * k, 17 * k), c)
        d.text((52 * k, 14 * k), "wisteria.py", "#a99acb", font=s.tab, anchor="lm")
        names = {"world": "#c9a0ff"} | dict.fromkeys(("sky", "river", "banks", "tunnel", "fireflies", "glide"), "#8fdcff")
        for i, (line, (a, b)) in enumerate(zip(SCRIPT, TYPING)):
            if t < a:
                break
            n = int(min(1, (t - a) / (b - a)) * len(line))
            x, y = 14 * k, (34 + 17.2 * i) * k
            for w0 in re.findall(r'"[^"]*"|[A-Za-z_]+|[0-9]+|.', line):
                c = "#ffe09a" if w0[0] == '"' else "#ffb27a" if w0.isdigit() else names.get(w0, "#f4eeff")
                d.text((x, y), w0[: max(0, n)], c, font=s.mono, anchor="lm")
                x += s.mono.getlength(w0[: max(0, n)])
                n -= len(w0)
            if t < b + .12 and int(t * 5) % 2 == 0:
                d.rectangle((x + k, y - 6.5 * k, x + 6.5 * k, y + 6.5 * k), "#d5a8ff")
        q = np.asarray(im).astype(np.float32)
        a = q[..., 3:] / 255 * show
        y, x = round(443 * k), round(23 * k)
        img[y : y + h, x : x + w] = img[y : y + h, x : x + w] * (1 - a) + q[..., :3] * a

    def closing(s, img, t):
        for col, m, near, wide, y, a, b in s.lines:
            if t <= a:
                continue
            u = (t - a) / (b - a)
            wipe = ease(0, .45, 1.45 * u - np.linspace(.15, .85, W) * 1.0 + .0)[None].astype(np.float32) if u < 1.2 else 1
            R = img[y : y + len(m)]
            R *= 1 - (.45 * near * wipe)[..., None]
            R += (wide * wipe * .30)[..., None] * np.array([255, 200, 190], np.float32)
            q = (m * wipe)[..., None]
            R[:] = R * (1 - q) + col * q


# ----------------------------------------------------------------------
# MUSIC: piano, strings and bells, all made from sine waves
# ----------------------------------------------------------------------
def make_music(path):
    SR = 48000
    N = int(SR * DUR)
    out = np.zeros((N + SR * 6, 2))
    r = np.random.default_rng(3)
    hz = lambda m: 440 * 2 ** ((m - 69) / 12)

    def piano(at, m, vel, pan=0.):
        n = int(SR * 4.5)
        t = np.arange(n) / SR
        f = hz(m)
        s = sum(np.sin(TAU * f * k * math.sqrt(1 + .0004 * k * k) * t + k) * vel ** (.35 * k) / k**1.5 * np.exp(-t * (.75 + .5 * k) * (f / 262) ** .45) for k in range(1, 8) if f * k < 14000)
        put(at, s * np.minimum(1, t / .006) * np.minimum(1, (4.5 - t) / .3) * vel, pan)

    def strings(at, dur, m, vel, pan=0.):
        n = int(SR * (dur + 1.6))
        t = np.arange(n) / SR
        s = 0
        for d in (-.05, .02, .06):
            p = TAU * hz(m + d) * t + .10 * np.sin(TAU * 4.6 * t + d * 40)
            s = s + sum(np.sin(k * p + d * 90) / k**1.9 for k in range(1, 6))
        put(at, s * np.minimum(1, t / 1.1) * np.clip((dur + 1.6 - t) / 1.6, 0, 1) ** 1.4 * vel, pan)

    def bell(at, m, vel, pan=0.):
        t = np.arange(int(SR * 2.6)) / SR
        put(at, (np.sin(TAU * hz(m) * t) + .35 * np.sin(TAU * hz(m) * 2.76 * t) * np.exp(-t * 4)) * np.exp(-t * 2.0) * np.minimum(1, t / .003) * vel, pan)

    def put(at, s, pan):
        i = int(at * SR)
        s = s[: len(out) - i]
        out[i : i + len(s), 0] += s * math.cos((pan + 1) * math.pi / 4)
        out[i : i + len(s), 1] += s * math.sin((pan + 1) * math.pi / 4)

    G, Em, C, D = (43, 50, 55, 59, 62), (40, 47, 55, 59, 64), (36, 48, 52, 55, 64), (38, 50, 54, 57, 62)
    song = [(0, 4, G), (4, 2, G), (6, 4, Em), (10, 2, C), (12, 2, D), (14, 4, Em), (18, 2, C), (20, 2, D), (22, 4, G), (26, 2, C), (28, 2, G)]
    for at, dur, ch in song:
        e = .30 + .70 * float(ease(2, 22, at)) - .35 * float(ease(25, 29, at))
        for j, m in enumerate(ch):
            strings(at, dur, m + (0 if j else 0), .030 * e * (1.3 if j == 0 else 1), (j - 2) * .28)
            if at >= 14:
                strings(at, dur, m + 12, .014 * e, (2 - j) * .3)
        piano(at, ch[0], .30 * e + .05, -.2)
        arp = [ch[1], ch[2], ch[3], ch[4], ch[3] + 12, ch[4], ch[3], ch[2]]
        step = .5
        for i in range(int(dur / step)):
            piano(at + i * step + r.uniform(0, .012), arp[i % 8] + 12 * (at >= 10), (.17 if i % 4 else .23) * (.55 + .45 * e), .35 * math.sin(i * 1.7))
    for at, m in ((2, 74), (3, 78), (4, 79), (5.5, 74), (6, 76), (7.5, 79), (8, 74), (9, 78), (10, 79), (11, 76), (12, 78), (13, 81), (14, 83), (15.5, 79), (16, 76), (17, 78), (18, 79), (19, 84), (20, 81), (21, 78), (22, 83), (23, 86), (24, 83), (25, 79), (26, 76), (27, 79), (28, 83)):
        piano(at, m, .20 + .16 * float(ease(6, 22, at)), .15)
    for i, (a, b) in enumerate(TYPING):                               # a tiny bell for every line of code
        bell(b, (79, 83, 86, 90, 91, 95)[i], .055, -.4 + .16 * i)
    for i in range(26):
        bell(13 + i * .62 + r.uniform(-.1, .1), int(r.choice((79, 83, 86, 88, 91, 95))), .022, r.uniform(-.8, .8))
    for i, m in enumerate((67, 71, 74, 79, 83, 86, 91)):
        bell(21.55 + i * .07, m, .05, -.6 + .2 * i)
    # the sound of a large, soft room
    n = int(SR * 2.8)
    t = np.arange(n) / SR
    size = 1 << int(np.ceil(np.log2(len(out) + n)))
    wet = np.zeros_like(out)
    for c in range(2):
        room = np.convolve(r.normal(size=n), np.ones(14) / 14, "same") * np.exp(-t * 2.3) * np.minimum(1, t / .02)
        room /= np.sqrt((room**2).sum())
        wet[:, c] = np.fft.irfft(np.fft.rfft(out[:, c], size) * np.fft.rfft(room, size), size)[: len(out)]
    a = (out + .42 * wet)[:N]
    t = np.arange(N) / SR
    a *= (np.minimum(1, t / .05) * np.clip((DUR - t) / 1.6, 0, 1))[:, None]
    a = np.tanh(a / np.abs(a).max() * 1.5) * .82
    with wave.open(path, "wb") as f:
        f.setnchannels(2), f.setsampwidth(2), f.setframerate(SR)
        f.writeframes((a * 32767).astype("<i2").tobytes())


# ----------------------------------------------------------------------
def main():
    world = World(OPT.seed)
    if OPT.still:
        for t in OPT.still:
            name = f"wisteria_{t:04.1f}s.png"
            Image.fromarray(world.frame(min(max(t, 0), DUR - .01))).save(name)
            print("saved", name)
        return
    import imageio_ffmpeg

    print("composing the music ...", flush=True)
    sound = OPT.out + ".wav"
    make_music(sound)
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(OPT.fps), "-i", "-",
           "-i", sound, "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "224k", "-movflags", "+faststart", OPT.out]
    pipe = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n, t0 = int(DUR * OPT.fps), time.time()
    for i in range(n):
        pipe.stdin.write(world.frame(i / OPT.fps).tobytes())
        if i % 30 == 29:
            print(f"{100 * (i + 1) // n}%  ({time.time() - t0:.0f} s)", flush=True)
    pipe.stdin.close()
    if pipe.wait():
        raise SystemExit("The video could not be saved.")
    os.remove(sound)
    print("done:", OPT.out)


if __name__ == "__main__":
    main()
