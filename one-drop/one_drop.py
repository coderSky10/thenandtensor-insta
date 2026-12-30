"""
ONE DROP  -  a film drawn entirely with Python
==============================================
A drop falls, the splash freezes into a crown, the crown catches fire and folds
into a rose, and the rose blows away as sparks and ash. It is the same 175,000
points all the way, and every point is a tiny letter or symbol.

HOW TO RUN
  1. Install Python 3.10 or newer.
  2. pip install numpy numba opencv-python pillow imageio-ffmpeg
  3. Quick look (one picture):    python one_drop.py --still 11
     Small preview film:          python one_drop.py --width 540
     Full HD film with music:     python one_drop.py
     4K film with music:          python one_drop.py --width 2160

MAKE IT YOURS
  --line1 "..." --line2 "..."     the two big lines at the end
  --line3 "..."                   the small line under them
  --clean                         no writing at all
  --seed 7                        different sparks, stars and ash
  --out film.mp4                  name of the finished video

Keep the "fonts" folder next to this file for the same lettering.
"""
import argparse, math, os, re, subprocess, time, wave
import cv2
import numpy as np
from numba import njit, prange
from PIL import Image, ImageDraw, ImageFont

_a = argparse.ArgumentParser(description="One Drop: a film drawn with Python")
_a.add_argument("--width", type=int, default=1080, help="540, 1080 or 2160")
_a.add_argument("--fps", type=int, default=30)
_a.add_argument("--seed", type=int, default=42)
_a.add_argument("--still", type=float, nargs="+", help="save single pictures at these seconds")
_a.add_argument("--clean", action="store_true")
_a.add_argument("--line1", default="It won't last.")
_a.add_argument("--line2", default="Bloom anyway.")
_a.add_argument("--line3", default="Comment FIRE to get the prompt")
_a.add_argument("--out", default="one_drop.mp4")
OPT = _a.parse_args()

W = OPT.width // 18 * 18
H = W * 16 // 9
VIEW = W * 4 // 3                      # the picture; the code scrolls underneath
DUR = 25.0
TAU, pi = 2 * math.pi, math.pi
WATER, SIZE, FLOAT = 0.0, 1.7, 0.5


def ss(a, b, x):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


# ----------------------------------------------------------------------
# THE FORMULAS. This is the text that scrolls under the picture,
# and it is also the code that really runs.
# ----------------------------------------------------------------------
LISTING = '''# ONE DROP: water, fire, ash. The same points all the way.
HIT   = 2.6                    # the drop touches the water
STOP  = 4.1                    # and time holds its breath
TURN  = np.linspace(-6*pi/3.6, 15*pi, 1900)[:, None]
X     = np.linspace(0, 1, 92)[None, :]
AGE   = (TURN - TURN[0])/(TURN[-1] - TURN[0])   # 0 rim, 1 heart
def clock(t):                  # slow motion, then stillness
    s = np.arange(0, max(t, .01), .01)
    slow = 1 - .985*ss(3.1, STOP, s) + .45*ss(5.6, 7.5, s)
    return slow.sum()*.01
def crown(s):                  # the splash, s seconds old
    rise = 1 - np.exp(-(np.maximum(s, 0)/.42)**1.5)
    tips = np.abs(np.cos(TURN*5.5 + .4*np.sin(2*TURN)))**1.8
    tips = tips*(.8 + .3*np.sin(3*TURN + 1))
    high = (.55 + .85*tips)*X**.85*rise
    wide = (.35 + .85*rise) + .75*X**1.8*rise + .10*(AGE - .2)
    return wide, WATER + high
def rose(open):                # one line of maths, every petal
    lean = 1.30*np.exp(-(TURN - TURN[0])/(8.6*pi))*open
    lip = 1 - .5*(1.25*(1 - (3.6*TURN % (2*pi))/pi)**2 - .25)**2
    curl = 1.95653*X**2*(1.27689*X - 1)**2*np.sin(lean)
    wide = lip*(X*np.sin(lean) + curl*np.cos(lean))
    high = lip*(X*np.cos(lean) - curl*np.sin(lean))
    return wide*SIZE, high*SIZE*.92 + FLOAT
# the splash never falls back. it learns to be a flower.
def bloom(t):
    fold = ss(0, 1, (t - 5.5 - 1.5*(1 - AGE))/3.2)
    w0, h0 = crown(clock(t) - HIT)
    w1, h1 = rose(.30 + .70*ss(6.0, 10.4, t) + .34*ss(12.8, 17, t))
    w0 = np.where(AGE > .42, w0*.06, w0)       # the heart waits below
    h0 = np.where(AGE > .42, WATER - .3, h0)
    return w0 + (w1 - w0)*fold, h0 + (h1 - h0)*fold
def fire(t):                   # it catches from the heart outward
    return ss(0, 1, (t - 5.0 - 3.4*(1 - AGE)**.8 - .5*(1 - X))/1.1)
def wither(t):                 # seconds since each point let go
    return t - LETGO
for frame in range(25*30):
    draw(frame/30)             # it won't last. bloom anyway.'''
exec(LISTING[: LISTING.index("for frame")])          # everything above the last two lines


# ----------------------------------------------------------------------
# CAMERA: it orbits the flower and always looks at it
# ----------------------------------------------------------------------
LENS, MIDDLE = 1.43, 0.66667
PATH = np.array([  # seconds, turn, height angle, distance, height it looks at
    (-1., 1.76, .250, 4.40, 6.40), (0.0, 1.80, .250, 4.40, 5.80), (0.5, 1.82, .250, 4.45, 5.50), (0.9, 1.84, .250, 4.85, 4.85), (1.2, 1.86, .250, 5.15, 4.24), (1.5, 1.88, .255, 5.70, 3.55),
    (1.8, 1.90, .265, 6.35, 2.85), (2.1, 1.91, .270, 7.05, 2.12), (2.3, 1.92, .265, 7.35, 1.55), (2.5, 1.92, .255, 7.60, 1.12), (2.7, 1.92, .240, 7.82, .930),
    (2.9, 1.923, .237, 7.97, .884), (3.1, 1.948, .251, 8.12, .905), (3.4, 1.988, .285, 7.985, .917), (3.7, 2.052, .317, 7.655, .927), (4.0, 2.148, .343, 7.246, .932),
    (4.3, 2.277, .365, 6.930, .935), (4.6, 2.423, .380, 6.733, .939), (4.9, 2.584, .386, 6.660, .943), (5.2, 2.741, .392, 6.680, .946), (5.5, 2.891, .401, 6.725, .952),
    (6.0, 3.083, .419, 6.80, .974), (6.5, 3.193, .453, 6.918, .990), (7.0, 3.261, .493, 7.028, 1.008), (7.5, 3.321, .534, 7.205, 1.027), (8.0, 3.380, .574, 7.427, 1.045),
    (8.5, 3.440, .619, 7.624, 1.045), (9.0, 3.500, .661, 7.82, 1.033), (9.5, 3.561, .697, 8.00, 1.015), (10.0, 3.620, .724, 8.15, 1.002), (10.5, 3.681, .737, 8.26, .998),
    (11.0, 3.743, .733, 8.37, 1.001), (11.5, 3.803, .719, 8.49, 1.006), (12.0, 3.864, .702, 8.60, 1.011), (12.5, 3.926, .676, 8.69, 1.022), (13.0, 3.986, .653, 8.75, 1.041),
    (13.5, 4.045, .634, 8.79, 1.070), (14.0, 4.105, .616, 8.80, 1.125), (14.5, 4.165, .596, 8.80, 1.215), (15.0, 4.225, .573, 8.81, 1.340), (15.5, 4.285, .550, 8.83, 1.500),
    (16.0, 4.345, .525, 8.85, 1.670), (17.0, 4.465, .465, 8.88, 1.980), (18.0, 4.585, .395, 8.90, 2.125), (19.0, 4.705, .345, 8.90, 2.180), (20.0, 4.82, .330, 8.90, 2.190), (25.0, 5.40, .330, 8.90, 2.190), (30., 5.98, .330, 8.90, 2.190)])


class Camera:
    def __init__(s, t):
        k = np.clip(np.searchsorted(PATH[:, 0], t) - 1, 1, len(PATH) - 3)          # a smooth curve through the table
        T, P = PATH[k - 1 : k + 3, 0], PATH[k - 1 : k + 3, 1:]
        u, d = (t - T[1]) / (T[2] - T[1]), T[2] - T[1]
        a, b = (P[2] - P[0]) / (T[2] - T[0]) * d, (P[3] - P[1]) / (T[3] - T[1]) * d
        s.turn, s.lift, s.far, s.aim = (2 * u**3 - 3 * u * u + 1) * P[1] + (u**3 - 2 * u * u + u) * a + (3 * u * u - 2 * u**3) * P[2] + (u**3 - u * u) * b
        s.c, s.s = math.cos(s.lift), math.sin(s.lift)

    def around(s, wide, angle):
        """Turns 'how far out, which way' into left-right and front-back for this camera."""
        return wide * np.cos(s.turn - angle), wide * np.sin(s.turn - angle)

    def see(s, x, h, z):
        k = h - s.aim
        d = s.far - (k * s.s + z * s.c)
        return 0.5 + LENS * x / d, MIDDLE - LENS * (k * s.c - z * s.s) / d, d


# ----------------------------------------------------------------------
# DRAWING: every point is stamped as a letter, far ones first
# ----------------------------------------------------------------------
def font(names, size):
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
    for n in names:
        for p in (os.path.join(here, n), n):
            try:
                return ImageFont.truetype(p, max(5, round(size)))
            except OSError:
                pass
    return ImageFont.load_default(max(5, round(size)))


MONO = ("LiberationMono-Regular.ttf", "consola.ttf", "Menlo.ttc", "cour.ttf", "DejaVuSansMono.ttf")
BOLD = ("LiberationMono-Bold.ttf", "consolab.ttf", "Menlo.ttc", "courbd.ttf", "DejaVuSansMono-Bold.ttf")
ROMAN = ("CormorantGaramond-Medium.ttf", "georgia.ttf", "Georgia.ttf", "times.ttf", "DejaVuSerif.ttf")
ITALIC = ("CormorantGaramond-MediumItalic.ttf", "georgiai.ttf", "Georgia Italic.ttf", "timesi.ttf", "DejaVuSerif-Italic.ttf")
SYMBOLS = "01x$@?#=&%+{}!/><:o^~*();"


def alphabet():
    """All symbols at eight sizes, packed into one long strip of numbers."""
    data, at, n = [], [], 0
    f = font(BOLD, 96)
    for ch in SYMBOLS:
        im = Image.new("L", (128, 128))
        ImageDraw.Draw(im).text((64, 64), ch, font=f, fill=255, anchor="mm")
        a, row = np.asarray(im).astype(np.float32) / 255, []
        while a.shape[0] >= 2:
            row.append((n, a.shape[0]))
            data.append(a.ravel())
            n += a.size
            a = cv2.resize(a, (a.shape[1] // 2, a.shape[0] // 2), interpolation=cv2.INTER_AREA)
        at.append(row)
    return np.concatenate(data), np.array(at, np.int64)


@njit(cache=True, parallel=True, fastmath=True)
def stamp(img, data, at, x, y, r, col, alpha, sym, order):
    """x, y and size r in pixels. Later stamps cover earlier ones."""
    FH, FW = img.shape[:2]
    bands = 16
    for b in prange(bands):
        Y0, Y1 = FH * b // bands, FH * (b + 1) // bands
        for q in range(order.size):
            i = order[q]
            s = r[i]
            top, left = y[i] - s * .5, x[i] - s * .5
            if top >= Y1 or top + s <= Y0 or left >= FW or left + s <= 0:
                continue
            lev, size = 0, 128 / s
            while size > 1.5 and lev < at.shape[1] - 1:
                size *= .5
                lev += 1
            o, n = at[sym[i], lev]
            k = n / s
            for py in range(max(Y0, int(math.ceil(top))), min(Y1, int(top + s) + 1)):
                v = (py - top) * k - .5
                j = int(math.floor(v)); fv = v - j
                ja = min(max(j, 0), n - 1); jb = min(max(j + 1, 0), n - 1)
                for px in range(max(0, int(math.ceil(left))), min(FW, int(left + s) + 1)):
                    u = (px - left) * k - .5
                    m = int(math.floor(u)); fu = u - m
                    ma = min(max(m, 0), n - 1); mb = min(max(m + 1, 0), n - 1)
                    a = (data[o + ja * n + ma] * (1 - fu) + data[o + ja * n + mb] * fu) * (1 - fv) + (data[o + jb * n + ma] * (1 - fu) + data[o + jb * n + mb] * fu) * fv
                    a = min(1., a * 1.25) * alpha[i]
                    if a < .004:
                        continue
                    for c in range(3):
                        img[py, px, c] = img[py, px, c] * (1 - a) + col[i, c] * a


class Cloud:
    """Collects points from every part of the scene, then draws them all in order of depth."""

    def __init__(s, cam):
        s.cam, s.parts = cam, []

    def add(s, x, h, z, size, col, alpha=1.0, sym=0):
        X, Y, d = s.cam.see(x, h, z)
        X, Y, d, size, alpha, sym = [np.asarray(a).ravel() for a in np.broadcast_arrays(X, Y, d, size, alpha, sym)]
        col = np.broadcast_to(col, (X.size, 3)) if np.ndim(col) < 2 else np.asarray(col).reshape(-1, 3)
        k = (d > .5) & (alpha > .01) & (X > -.05) & (X < 1.05) & (Y > -.05) & (Y < 1.40)
        s.parts.append([a[k] for a in (X, Y, d, size, alpha, sym, col)])

    def draw(s, img):
        X, Y, d, size, alpha, sym, col = [np.concatenate([p[i] for p in s.parts]) for i in range(7)]
        r = np.maximum(size * LENS / d * W, 2.0)
        stamp(img, *GLYPHS, X * W, Y * W, r, np.clip(col, 0, 420).astype(np.float32), alpha.astype(np.float64), sym.astype(np.int64), np.argsort(-d))


# ----------------------------------------------------------------------
# THE SCENE
# ----------------------------------------------------------------------
rng = np.random.default_rng(OPT.seed)
LIGHT = np.array([-.599, .790, .135])
LIGHT /= np.linalg.norm(LIGHT)
SHAPE = (TURN.size, X.size)
KEY = np.array([0, .5, .72, .87, .955, .978, 1.0])                   # colour of the fire from the root of a petal to its edge
FLAME = np.array([(196, 60, 2), (232, 62, 3), (255, 54, 1), (262, 66, 3), (262, 92, 8), (300, 172, 22), (330, 226, 48)])
SYM = rng.integers(0, len(SYMBOLS), SHAPE)
N = rng.standard_normal((7, *SHAPE)).astype(np.float32)
U = rng.random((4, *SHAPE)).astype(np.float32)

# When does each point let go? The wind arrives from the right, the heart goes last.
_w, _h = rose(1.2)
_side = _w * np.cos(4.25 - TURN)
LETGO = 15.35 - 1.32 * _side + .30 * np.maximum(-_side, 0) ** 1.5 + .24 * N[0] + 2.7 * ss(.84, 1, AGE) - .35 * ss(.9, 1, X)

DROP_T = np.array([0, .5, .9, 1.2, 1.5, 1.8, 2.1, 2.3, 2.5, 2.62])
DROP_TOP = np.array([.215, .272, .348, .417, .489, .547, .597, .650, .735, .782])
DROP_LOW = np.array([.838, .852, .840, .826, .806, .778, .775, .805, .857, .895])
DROP_WIDE = np.array([.300, .300, .270, .264, .226, .208, .173, .148, .139, .138]) / 2
DROP_FORM = np.array([[0, .15, .29, .42, .55, .67, .79, .89, .96, 1, .94, .72, 0], [0, .20, .38, .53, .66, .78, .89, .96, 1, .98, .87, .64, 0],
                      [0, .28, .52, .70, .84, .94, .99, 1, .96, .86, .70, .47, 0], [0, .38, .63, .81, .92, .99, 1, .98, .91, .79, .62, .38, 0]])


class Scene:
    def __init__(s):
        r = rng
        n = 34000                                                   # the water: rings of symbols, 6.5 wide
        q = np.sqrt((np.arange(n) + .5) / n)
        s.pool = dict(r=6.6 * q + r.normal(0, .02, n), a=np.arange(n) * 2.399963 + r.normal(0, .02, n), b=r.random(n) ** 2.2, p=r.uniform(0, TAU, n), k=r.integers(0, len(SYMBOLS), n))
        n = 1500
        s.star = dict(a=r.uniform(0, TAU, n), h=r.uniform(-3, 13.5, n), r=r.uniform(8, 13, n), b=r.random(n), p=r.uniform(0, TAU, n), k=r.integers(0, len(SYMBOLS), n), c=r.random(n))
        n = 2500
        s.ember = dict(a=r.uniform(0, TAU, n), r=r.random(n) ** .6, p=r.random(n), v=r.uniform(.5, 1.1, n), b=r.random(n), k=r.integers(0, len(SYMBOLS), n))
        n = 44                                                      # droplets thrown up by the splash
        s.bead = dict(a=r.uniform(0, TAU, n), v=r.uniform(.55, 1.15, n), u=r.uniform(1.25, 2.75, n), s=r.uniform(.028, .072, n), t=r.random(n))
        i = np.arange(330) + .5
        c = 1 - 2 * i / 330
        s.ball = np.stack([np.sqrt(1 - c * c) * np.cos(i * 2.399963), c, np.sqrt(1 - c * c) * np.sin(i * 2.399963)])
        n = 110000
        s.drop = dict(u=r.random(n), a=r.uniform(0, TAU, n), j=r.normal(0, 1, (2, n)), k=r.integers(0, len(SYMBOLS), n), b=r.random(n))
        s.seed = r.normal(0, 1, (3, 2600))
        s.seed /= np.linalg.norm(s.seed, axis=0)
        s.spill = r.normal(0, 1, (2, 2600))
        s.write = None if OPT.clean else Writing()
        y, x = np.mgrid[0 : 4 * 90, 0 : 270].astype(np.float32) / 270
        s.grid = x, y

    # -- the background and the water -------------------------------------------------
    def heat(s, t):
        return float(ss(5.6, 9.2, t) * (1 - ss(15.6, 19.0, t)))

    def backdrop(s, cam, t):
        x, y = s.grid
        warm, up = s.heat(t), float(ss(.9, 2.3, t))
        far = cam.see(0., 0., -6.6)[1]
        fall = np.exp(-(((x - .5) / .75) ** 2) - ((y - .82) / np.where(y < .82, .74, .50)) ** 2)
        cold = np.stack([0 * fall, 15 * fall + 2, 36 * fall + 6], -1) * up
        hot = np.stack([37 * fall + 13, 15 * fall + 4, 29 * fall + 7], -1)
        bg = cold * (1 - warm) + hot * warm
        below = ss(far - .02, far + .10, y)[..., None]
        bg = bg + below * (np.array([0, 5, 11]) * (1 - warm) + np.array([5, 3, 6]) * warm)
        return cv2.resize(bg.astype(np.float32), (W, VIEW), interpolation=cv2.INTER_LINEAR)

    def water(s, C, cam, t):
        P, warm = s.pool, s.heat(t)
        x, z = cam.around(P["r"], P["a"] + .02 * t)
        ripple = np.sin(P["r"] * 7 - t * 4.2) * ss(2.6, 3.4, t) * np.exp(-P["r"] * .35)
        low = .32 + 1.10 * P["b"] + .22 * ripple + .10 * np.sin(t * 1.6 + P["p"])
        blue, plum = np.array([1, 62, 98]) * (1 - .35 * warm) + np.array([22, 0, 18]) * warm, np.array([138, 92, 128])
        near = np.exp(-((P["r"] / 4.2) ** 2))[:, None] * warm
        col = (blue * (1 - near) + plum * near) * low[:, None]
        # the falling drop throws a rosy light on the water
        rosy = ss(1.3, 2.0, t) * (1 - ss(2.62, 2.95, t))
        col = col + (np.exp(-((P["r"] / 1.05) ** 2)) * rosy * (.4 + P["b"]))[:, None] * np.array([196, 92, 104])
        alpha = np.clip((6.6 - P["r"]) / 1.4, 0, 1) * (.34 + .60 * P["b"]) * float(.35 + .65 * ss(0, 1.6, t))
        C.add(x, .012 * ripple - .02, z, .058 + .022 * P["b"], col, alpha, P["k"])

    def stars(s, C, cam, t):
        P = s.star
        show = float(1 - ss(4.9, 7.0, t) + ss(14.2, 19.5, t))
        if show > .01:
            x, z = cam.around(P["r"], P["a"])
            z = np.where(z > 0, -z, z)
            b = P["b"][:, None] ** 3.2
            c = P["c"][:, None]
            col = np.where(c < .45, np.array([255, 176, 92]), np.where(c < .75, np.array([236, 236, 246]), np.array([110, 190, 250]))) * (.9 + 1.9 * b)
            tw = .75 + .25 * np.sin(t * 2.3 + P["p"])
            _, sy, _ = cam.see(x, P["h"], z)
            above = 1 - ss(-.10, .0, sy - cam.see(0., 0., -6.6)[1])
            C.add(x, P["h"], z, .088 + .11 * b[:, 0], col, show * tw * above * (.30 + .70 * P["b"] ** 2), P["k"])

    def embers(s, C, cam, t):
        P = s.ember
        show = float(ss(4.7, 7.5, t) * (1 - ss(14.5, 18.0, t)))
        if show > .01:
            q = (P["p"] + t * .055 * P["v"]) % 1
            x, z = cam.around(P["r"] * (1.9 + .3 * q), P["a"] + .5 * np.sin(t * .4 + P["p"] * 20))
            col = np.array([255, 190, 28]) * (.85 + 1.0 * P["b"][:, None] ** 2)
            C.add(x, .6 + 4.9 * q, z, .036 + .022 * P["b"], col, show * ss(0, .1, q) * (1 - ss(.35, 1, q)) * (.26 + .74 * P["b"] ** 2), P["k"])

    # -- the drop, its splash and its beads -------------------------------------------
    def falling(s, C, cam, t):
        P = s.drop
        f = np.interp(t, [0, .9, 1.5, 2.1], [0, 1, 2, 3])
        k = min(int(f), 2)
        form = DROP_FORM[k] * (1 - f + k) + DROP_FORM[k + 1] * (f - k)
        smooth = np.interp(np.linspace(0, 1, 400), np.linspace(0, 1, 13), form)
        smooth = cv2.GaussianBlur(smooth[None].astype(np.float32), (0, 0), 9)[0]
        u = P["u"]
        rad = np.interp(u, np.linspace(0, 1, 400), smooth)
        rad = np.minimum(rad, np.minimum(u, 1 - u) * 9)
        hold = P["b"] < np.clip(.2 + rad, 0, 1)
        m = float(ss(.7, 2.1, t))
        wide = np.interp(t, DROP_T, DROP_WIDE) * cam.far / LENS
        lift = lambda y: cam.aim + (MIDDLE - y) * cam.far / LENS / (cam.c + (MIDDLE - y) * cam.s / LENS)
        top, low = lift(np.interp(t, DROP_T, DROP_TOP)), lift(np.interp(t, DROP_T, DROP_LOW))
        nx, nz = np.cos(P["a"]), np.sin(P["a"])
        x, z, h = nx * rad * wide, nz * rad * wide, top + (low - top) * u
        sx = nx * rad
        body = ss(.28 - .22 * m, .48 - .30 * m, u) * np.clip(1 - np.abs(sx) ** 5, 0, 1) * (1 - ss(.90, 1, u)) * (1 - ss(.86, 1.0, np.abs(nx)))
        glint = np.exp(-(((sx + .30) / .25) ** 2) - ((u - .565 + .25 * m) / (.070 + .045 * m)) ** 2)
        core = np.exp(-(((sx - .02) / .36) ** 2) - ((u - .715 + .24 * m) / (.092 + .055 * m)) ** 2)
        hot = np.exp(-(((sx - .02) / .20) ** 2) - ((u - .715 + .24 * m) / (.060 + .03 * m)) ** 2)
        speck = .55 + .75 * P["b"][:, None]
        col = np.array([0, 158, 204]) * (1 - body)[:, None] + np.array([146, 92, 104]) * body[:, None]
        col = col * speck
        col = col * (1 - core[:, None] * .85) + np.array([255, 138, 58]) * core[:, None] * .85 * (speck * .3 + .7)
        col = col + hot[:, None] * np.array([40, 90, 100])
        col = col * (1 - glint[:, None]) + np.array([255, 252, 252]) * glint[:, None] * 1.08
        front = nz > -.15
        a = np.where(front & hold, 1, 0) * float(1 - ss(2.56, 2.68, t))
        C.add(x + .006 * P["j"][0] * wide, h, z, .041 * wide / .47, col, a, P["k"])

    def beads(s, C, cam, t):
        P = s.bead
        q = clock(t) - HIT
        if q < .03 or t > 13.5:
            return
        w = .95 + P["v"] * q
        h = .30 + P["u"] * q - .62 * q * q
        size = 1.05 * P["s"] * ss(0, .35, q) * (1 - .25 * float(ss(8, 11, t)))
        x, z = cam.around(w, P["a"])
        gold = ss(6.9, 8.1, t + .4 * P["t"])[:, None, None]
        bx, by, bz = s.ball
        X_, H_, Z_ = [(a[:, None] + size[:, None] * b[None]) for a, b in ((x, bx), (h, by), (z, bz))]
        ny, nzv = by * cam.c - bz * cam.s, by * cam.s + bz * cam.c
        edge = (1 - np.abs(nzv))[None, :, None]
        spark = np.exp(-(((bx + .42) ** 2 + (ny - .5) ** 2) * 9))[None, :, None] * (nzv > 0)[None, :, None]
        water = np.array([0, 118, 162]) * (.45 + 1.1 * edge) + np.array([255, 255, 255]) * spark * 1.2
        flame = np.array([236, 184, 24]) * (.75 + .35 * (nzv > 0)[None, :, None])
        col = (water * (1 - gold) + flame * gold) * np.ones((len(x), 1, 1))
        a = np.where((H_ > 0) & (nzv > -.1)[None], 1, 0) * (1 - ss(10.0, 13.2, t + 1.5 * P["t"]))[:, None]
        C.add(X_, H_, Z_, np.maximum(.030, size[:, None] * .52), col.reshape(-1, 3), a, np.arange(330)[None] % len(SYMBOLS))

    # -- the 175,000 points: water, fire, ash ------------------------------------------
    def flower(self, C, cam, t):
        w, h = bloom(t)
        x, z = cam.around(w, TURN)
        P = np.stack([x, h, z], -1)
        n = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))
        n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
        eye = np.array([0, cam.aim + cam.far * cam.s, cam.far * cam.c]) - P
        eye /= np.linalg.norm(eye, axis=-1, keepdims=True)
        face = (n * eye).sum(-1)
        n *= np.where(face < 0, -1, 1)[..., None]
        face = np.abs(face)
        lit = np.clip((n * LIGHT).sum(-1), 0, 1)
        half = eye + LIGHT
        half /= np.linalg.norm(half, axis=-1, keepdims=True)
        shine = np.clip((n * half).sum(-1), 0, 1) ** 9
        rim = ss(.980, .990, X) * np.ones(SHAPE)
        burn = fire(t)[..., None]
        speck = (.62 + .76 * U[3])[..., None]
        # water: clear blue, white where the light catches it
        glass = 1 - face
        glass3, shine = glass**3, shine[..., None]
        blue = np.stack([12 - 6 * lit - 4 * glass + 17 * glass3, 42 + 11 * lit + 136 * glass - 58 * glass3 + 20 * X, 70 + 12 * lit + 158 * glass - 72 * glass3 + 20 * X], -1)
        blue = blue * 1.10 + np.array([172, 118, 100]) * shine
        blue = blue * speck * (1 - rim)[..., None] + np.array([226, 244, 252]) * rim[..., None]
        # fire: red in the folds, orange on the petals, gold on every edge
        body = np.stack([np.interp(X, KEY, c) for c in FLAME.T], -1) * np.ones((TURN.size, 1, 1))
        top = ss(1.45, 2.0, h) * float(ss(8.8, 10.4, t)) * (1 - ss(.94, 1, AGE))
        body = body * (.70 + .30 * lit + .34 * glass) [..., None] * (1 - .42 * top * (1 - ss(.9, .97, X)))[..., None]
        gild = ss(.964, .984, X) * np.ones(SHAPE)
        flame = body * (1 + (speck - 1) * (1 + 1.1 * gild[..., None]))
        heart = ss(.935, .985, AGE) * np.ones(SHAPE)
        flame = flame + (np.array([300, 118, 8]) - flame) * (heart * .85)[..., None]
        flare = np.clip(4 * burn * (1 - burn), 0, 1)                        # pale gold in the moment it catches
        col = blue * (1 - burn) + flame * burn
        cream = np.array([226, 200, 148]) * (.52 + .42 * lit + .34 * U[1])[..., None]
        col = col * (1 - .80 * flare) + cream * .80 * flare
        # just before letting go it chars
        gone = wither(t)
        char = (ss(-2.9, -.7, gone) * float(ss(12.2, 14.2, t)))[..., None]
        soot = np.array([150, 66, 56]) * (.34 + .55 * lit + .5 * glass + .3 * U[1])[..., None] + np.array([64, 52, 40]) * gild[..., None] * U[2][..., None]
        col = col * (1 - .92 * char) + soot * .92 * char
        # shade: points that lie behind a nearer petal get less light
        sx, sy, sd = cam.see(x, h, z)
        ix, iy = np.clip((sx * 150).astype(int), 0, 149), np.clip((sy * 150).astype(int), 0, 209)
        near = np.full((210, 150), 50., np.float32)
        ok = (h > 0) & (gone < 0)
        np.minimum.at(near, (iy[ok], ix[ok]), sd[ok].astype(np.float32))
        near = cv2.erode(near, np.ones((5, 5)))
        near = cv2.GaussianBlur(np.where(near > 40, cam.far, near).astype(np.float32), (0, 0), 1.6)
        shade = ss(.03, .42, sd - near[iy, ix]) * burn[..., 0] * float(ss(8, 10, t))
        col = col * (1 - .60 * shade * (1 - heart))[..., None]
        size = .061 - .003 * burn[..., 0] + .026 * rim * (1 - burn[..., 0]) + .008 * gild * burn[..., 0]
        # nudge every point a little along its petal, so no rows show
        dt, dx = np.gradient(P, axis=0), np.gradient(P, axis=1)
        Q = P + dt * (U[0] * 1.1 - .55)[..., None] + dx * ((U[1] - .5) * (1 - np.maximum(rim, gild * burn[..., 0])))[..., None]
        wob = .003 + .011 * gild * burn[..., 0]
        x, h1, z = Q[..., 0] + wob * N[1], Q[..., 1] + wob * N[2], Q[..., 2] + wob * N[3]
        alpha = ss(-.02, .03, h) * float(ss(2.6, 2.72, t))
        halo = burn[..., 0] * gild * (U[3] > .93) * float(ss(8.8, 10.5, t))     # a few sparks sit above the edges
        h1 = h1 + halo * .16 * np.abs(N[4])
        still = gone < 0
        # reflection, broken up by the water
        if t < 18:
            k = (slice(None, None, 2), slice(None, None, 1))
            d = np.maximum(h, 0)
            sway = .03 + (.07 + .16 * burn[..., 0]) * d
            fade = (.70 - .40 * burn[..., 0]) * np.exp(-d * .28) * np.where(still, 1, 0) * alpha
            fade = fade * np.where(U[0] < 1 - .62 * burn[..., 0], 1, 0) * float(1 - .85 * ss(14.0, 16.8, t))
            rc = blue * (1 - burn) * np.array([.7, .88, 1.16]) + np.array([200, 30, 14]) * burn * (.25 + .95 * U[1])[..., None]
            rc = rc * (.40 + .75 * U[2])[..., None]
            rc = rc + (ss(.90, .97, AGE) * burn[..., 0])[..., None] * np.array([240, 84, 16]) * float(1 - .6 * ss(14, 16.5, t))
            C.add((x + sway * N[4])[k], (-h - .04 + .5 * sway * N[5])[k], (z + sway * N[6])[k], .066, rc[k].reshape(-1, 3), fade[k], SYM[k])
        q = np.where(still, alpha, 0)
        C.add(x, h1, z, size, col.reshape(-1, 3), q, SYM)
        if t > 11.5:
            self.ashes(C, cam, t, x, h, z, gone)

    def ashes(s, C, cam, t, x, h, z, gone):
        k = gone > 0
        g, x, h, z, sym = gone[k], x[k], h[k], z[k], SYM[k]
        a, b, c, d, e = N[2][k], N[3][k], N[4][k], N[5][k], U[3][k]
        up = e < .50                                                # half of it flies off as sparks ...
        q = g[up]
        wx = x[up] + .42 * q + .43 * q**2 * (1 + .15 * a[up]) + .12 * q * b[up]
        wh = h[up] + .52 * q + .37 * q**2 * (1 + .17 * c[up]) + .15 * q * d[up]
        wz = z[up] + .20 * q * a[up]
        cool = ss(.15, 1.9, q)[:, None]
        col = (np.array([330, 236, 12]) * (1 - cool) + np.array([262, 112, 12]) * cool) * (.62 + .60 * U[1][k][up])[:, None]
        C.add(wx, wh, wz, .050 + .012 * U[2][k][up], col, (1 - ss(3.0, 5.6, q)) * np.where(U[2][k][up] < .75 - .30 * cool[:, 0], .9, 0), sym[up])
        dn = ~up                                                    # ... and half settles on the water as ash
        q = g[dn]
        f = ss(0, 1.7, q)
        ang, far = U[1][k][dn] * TAU, 1.30 * U[2][k][dn] ** .80 * (1 + .10 * a[dn])
        tx, tz = far * np.cos(ang), far * np.sin(ang)
        wx = x[dn] * (1 - f) + tx * f + .05 * np.sin(q * 3 + a[dn]) * (1 - f)
        wz = z[dn] * (1 - f) + tz * f
        wh = np.maximum(h[dn] * (1 - ss(.0, 1.9, q)), 0) + .015
        warm = (1 - ss(.1, 1.3, q))[:, None]
        grey = np.array([190, 182, 206]) * (.45 + .75 * (b[dn] * .25 + .5))[:, None]
        col = grey * (1 - warm) + np.array([226, 122, 60]) * warm
        C.add(wx, wh, wz, .042, col, np.where(U[0][k][dn] < .25 + .75 * warm[:, 0], .80, 0), sym[dn])

    def ember_seed(s, C, cam, t):
        """The last spark: it hangs where the heart was, then falls into the ash."""
        show = float(ss(17.6, 19.0, t))
        if show <= 0:
            return
        fall = float(np.clip((t - 22.9) / .72, 0, 1)) ** 2
        h = 1.01 * (1 - fall) + .06 + .02 * math.sin(t * 2.2) * (1 - fall)
        x, y, z = s.seed * .062
        melt = float(ss(23.45, 24.1, t))
        r = np.hypot(*s.spill)
        out = melt * .21
        wx, wz = x + s.spill[0] * out, z + s.spill[1] * out
        col = np.array([255, 214, 120]) * (1 - melt) * 1.5 + np.array([214, 152, 50]) * melt
        C.add(wx, h + y * (1 - melt), wz, .040, col, show * (1 - .60 * melt), np.arange(len(x)) % len(SYMBOLS))

    # -- one frame ---------------------------------------------------------------------
    def frame(s, t):
        cam = Camera(t)
        img = s.backdrop(cam, t)
        C = Cloud(cam)
        s.stars(C, cam, t)
        s.water(C, cam, t)
        s.embers(C, cam, t)
        if t < 2.7:
            s.falling(C, cam, t)
        if t > 2.58:
            s.flower(C, cam, t)
            s.beads(C, cam, t)
        s.ember_seed(C, cam, t)
        C.draw(img)
        # light spreads a little, like in a camera
        k = 4 if W > 700 else 2
        small = cv2.resize(img, (W // k, VIEW // k), interpolation=cv2.INTER_AREA)
        n = small.shape[1]
        hot = np.maximum(small - 26, 0)
        glow = cv2.GaussianBlur(hot, (0, 0), n * .0042) * .20 + cv2.GaussianBlur(hot, (0, 0), n * .014) * .13 + cv2.GaussianBlur(hot, (0, 0), n * .050) * .11
        img = img * .84 + (1 + .7 * s.heat(t)) * cv2.resize(glow, (W, VIEW), interpolation=cv2.INTER_LINEAR)
        img = np.minimum(img, 200) + 55 * np.tanh(np.maximum(img - 200, 0) / 75)
        if s.seed is not None and t > 17.6:
            show = float(ss(17.6, 19.0, t) * (1 - ss(23.3, 23.7, t) * .9))
            fall = float(np.clip((t - 22.9) / .72, 0, 1)) ** 2
            _, sy, d = cam.see(0., 1.01 * (1 - fall) + .06, 0.)
            x, y = s.grid
            r = np.hypot(x - .5, y - sy)
            g = np.exp(-((r / .021) ** 2)) * 1.0 + np.exp(-r / .030) * .55
            g = cv2.resize((g * show).astype(np.float32), (W, VIEW), interpolation=cv2.INTER_LINEAR)[..., None]
            img = img + g * np.array([255, 190, 110], np.float32)
        out = np.zeros((H, W, 3), np.float32)
        edge = np.clip((VIEW - np.arange(VIEW)) / (.045 * W), 0, 1)[:, None, None]
        out[:VIEW] = img * edge
        if s.write:
            s.write.code(out, t)
            s.write.closing(out, t)
        out *= float((.35 + .65 * ss(0, .2, t)) * (1 - ss(24.4, 24.95, t)))
        return np.clip(out + .5, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------
# WRITING: the scrolling code and the closing lines
# ----------------------------------------------------------------------
class Writing:
    STEP = .02778
    SCROLL = np.array([(0, 1.436), (.5, 1.434), (1.5, 1.417), (2.4, 1.374), (3, 1.257), (4.5, 1.164), (6.5, 1.030), (8, .917), (9.5, .826), (11, .7492), (13, .650), (15, .6315), (25, .6315)])

    def __init__(s):
        lines = LISTING.split("\n")
        s.sheet = Image.new("RGB", (W, round((len(lines) + 1) * s.STEP * W)))
        d = ImageDraw.Draw(s.sheet)
        big, small = font(MONO, .02005 * W), font(MONO, .0157 * W)
        step = big.getlength("0" * 50) / 50
        for i, line in enumerate(lines):
            y = (i + .5) * s.STEP * W
            d.text((.0685 * W, y), str(i + 1), fill="#46444f", font=small, anchor="rm")
            for m in re.finditer(r"#.*|[A-Za-z_]\w*(?:\.\w+)*|\d*\.?\d+|\S", line):
                w = m[0]
                c = "#a39f86" if w[0] == "#" else "#f2719f" if w in ("def", "return", "for", "in") else "#78d6bf" if w.startswith("np.") or w == "range" else "#efb260" if re.match(r"\.?\d", w) else "#dcd9e8"
                d.text((.0926 * W + m.start() * step, y), w, fill=c, font=big, anchor="lm")
        s.sheet = np.asarray(s.sheet).astype(np.float32)
        s.lines = []
        for text, names, y, wide, size, a, b, col in ((OPT.line1, ROMAN, .2424, .552, .115, 19.1, 20.3, "#ece9f8"), (OPT.line2, ITALIC, .3636, .616, .112, 20.3, 21.5, "#ffbf70"), (OPT.line3, ROMAN, .5055, .742, .0552, 21.85, 23.1, "#f3f1fb")):
            f = font(names, size * W)
            while f.getlength(text) > .93 * W:
                size *= .97
                f = font(names, size * W)
            im = Image.new("RGBA", (W, round(size * 2 * W)))
            d, x = ImageDraw.Draw(im), (W - f.getlength(text)) / 2
            for part in re.split("(FIRE)", text):
                d.text((x, im.height / 2), part, fill="#ff7a35" if part == "FIRE" else col, font=f, anchor="lm")
                x += f.getlength(part)
            q = np.asarray(im).astype(np.float32)
            m = q[..., 3] / 255
            s.lines.append((q[..., :3], m, cv2.GaussianBlur(m, (0, 0), .016 * W), round(y * W - im.height / 2), a, b))

    def code(s, img, t):
        T, P = s.SCROLL.T
        k = np.linspace(t - .35, t + .35, 15)
        first = float(np.interp(np.clip(k, 0, 25), T, P).mean()) - s.STEP / 2
        y0 = first * W
        rows = np.arange(VIEW, H)
        a = ss(1.335, 1.415, rows / W) * (1 - ss(1.62, 1.745, rows / W)) * float(ss(0, .5, t) * (1 - .66 * ss(18.9, 20.3, t)))
        src = rows - y0
        i = np.floor(src).astype(int)
        f = (src - i)[:, None, None].astype(np.float32)
        n = len(s.sheet)
        take = lambda j: np.where(((j >= 0) & (j < n))[:, None, None], s.sheet[np.clip(j, 0, n - 1)], 0)
        img[VIEW:] += (take(i) * (1 - f) + take(i + 1) * f) * a[:, None, None]
        y, w = round(1.3407 * W), max(1, round(W / 2160))
        bar = ss(.03, .16, np.arange(W) / W) * (1 - ss(.84, .97, np.arange(W) / W))
        img[y : y + w] += bar[None, :, None] * np.array([58, 58, 52], np.float32)

    def closing(s, img, t):
        for col, m, soft, y, a, b in s.lines:
            if t <= a:
                continue
            wipe = ss(0, .35, 1.35 * (t - a) / (b - a) - np.linspace(-.05, 1, W))[None]
            R = img[y : y + len(m)]
            R *= (1 - .35 * np.clip(soft * 1.6, 0, 1) * wipe)[..., None]
            R += (soft * wipe * .20)[..., None] * col.max((0, 1))
            q = (m * wipe)[..., None]
            R[:] = R * (1 - q) + col * q


# ----------------------------------------------------------------------
# MUSIC: a low hum, a drop, stillness, then piano and strings that catch fire
# ----------------------------------------------------------------------
def make_music(path):
    SR, r = 48000, np.random.default_rng(5)
    N_ = int(SR * DUR)
    out = np.zeros((N_ + SR * 7, 2))
    hz = lambda m: 440 * 2 ** ((m - 69) / 12)

    def put(at, s, pan=0.):
        i = int(at * SR)
        s = s[: len(out) - i]
        out[i : i + len(s), 0] += s * math.cos((pan + 1) * pi / 4)
        out[i : i + len(s), 1] += s * math.sin((pan + 1) * pi / 4)

    def piano(at, m, v, pan=0.):
        t = np.arange(int(SR * 4.5)) / SR
        f = hz(m)
        s = sum(np.sin(TAU * f * k * math.sqrt(1 + .0004 * k * k) * t + k) * v ** (.35 * k) / k**1.5 * np.exp(-t * (.7 + .5 * k) * (f / 262) ** .45) for k in range(1, 8) if f * k < 14000)
        put(at, s * np.minimum(1, t / .006) * np.minimum(1, (4.5 - t) / .3) * v, pan)

    def strings(at, dur, m, v, pan=0., attack=1.):
        t = np.arange(int(SR * (dur + 1.8))) / SR
        s = 0
        for d in (-.05, .02, .06):
            p = TAU * hz(m + d) * t + .1 * np.sin(TAU * 4.4 * t + d * 40)
            s = s + sum(np.sin(k * p + d * 90) / k**1.9 for k in range(1, 6))
        put(at, s * np.minimum(1, t / attack) * np.clip((dur + 1.8 - t) / 1.8, 0, 1) ** 1.4 * v, pan)

    def bell(at, m, v, pan=0., long=2.):
        t = np.arange(int(SR * 3.2)) / SR
        put(at, (np.sin(TAU * hz(m) * t) + .35 * np.sin(TAU * hz(m) * 2.76 * t) * np.exp(-t * 4)) * np.exp(-t * 3 / long) * np.minimum(1, t / .003) * v, pan)

    # falling: a deep hum that slides down to the water
    t = np.arange(int(SR * 2.75)) / SR
    slide = np.cumsum(hz(41) * 2 ** (-(t / 2.6) ** 2 * .9)) / SR
    put(0, (np.sin(TAU * slide) + .5 * np.sin(2 * TAU * slide)) * np.minimum(1, t / .15) * np.clip((2.75 - t) / .12, 0, 1) * .16)
    for m, p in ((50, -.3), (57, .3), (69, 0)):
        strings(0, 3.0, m, .030, p, .2)
    # the hit, then ringing stillness
    t = np.arange(int(SR * 2.2)) / SR
    put(2.6, np.sin(TAU * (38 * t + 9 * (1 - np.exp(-t * 9)))) * np.exp(-t * 2.6) * .75)
    hiss = np.convolve(r.normal(size=len(t)), np.ones(6) / 6, "same")
    put(2.6, hiss * np.exp(-t * 7) * .16)
    for i, m in enumerate((74, 81, 86, 90, 93)):
        bell(2.62 + .055 * i, m, .085 - .01 * i, -.5 + .25 * i, 3.4)
    for i in range(12):
        bell(3.0 + .19 * i + r.uniform(0, .08), int(r.choice((86, 89, 93, 98))), .016, r.uniform(-.8, .8))
    Dm, Bb, Gm, F, Cc = (38, 50, 57, 62, 65), (34, 46, 53, 58, 65), (31, 43, 50, 58, 65), (41, 53, 57, 60, 65), (36, 48, 55, 60, 64)
    song = ((4.6, 2.4, Dm), (7.0, 2.0, Bb), (9.0, 1.4, Gm), (10.4, 2.0, F), (12.4, 3.6, Cc), (16.0, 2.0, Bb), (18.0, 2.0, Gm), (20.0, 4.6, Dm))
    for at, dur, ch in song:
        e = float(.22 + .78 * ss(4.5, 10.6, at + .3) - .55 * ss(14, 20.5, at))
        for j, m in enumerate(ch):
            strings(at, dur, m, .040 * e * (1.4 if j == 0 else 1), (j - 2) * .3)
            if 8 < at < 17:
                strings(at, dur, m + 12, .020 * e, (2 - j) * .35)
        piano(at, ch[0], .30 * e + .05, -.2)
        arp = (ch[1], ch[2], ch[3], ch[4], ch[3] + 12, ch[4], ch[3], ch[2])
        step = .3 if 7 <= at < 16 else .6
        for i in range(int(dur / step)):
            piano(at + i * step + r.uniform(0, .012), arp[i % 8] + 12, (.13 + .05 * (i % 4 == 0)) * (.45 + .75 * e), .4 * math.sin(i * 1.7))
    for at, m in ((5.2, 74), (6.1, 77), (7.0, 74), (7.9, 77), (8.6, 79), (9.4, 82), (10.4, 84), (11.3, 81), (12.4, 79), (13.3, 76), (14.2, 79), (15.1, 74), (16, 77), (17, 74), (18, 70), (19.2, 69), (20.3, 74), (21.9, 77), (23.7, 81)):
        piano(at, m, .17 + .22 * float(ss(5, 10.4, at) * (1 - ss(14, 19, at))), .15)
    t = np.arange(int(SR * 2.6)) / SR                                # fire catching
    fire_ = np.convolve(r.normal(size=len(t)), np.ones(22) / 22, "same")
    put(7.9, fire_ * (t / 2.6) ** 2.2 * .30)
    crackle = np.zeros(int(SR * 12))
    for i in r.integers(0, len(crackle) - 400, 260):
        crackle[i : i + 300] += r.normal(size=300) * np.exp(-np.arange(300) / 45) * r.uniform(.01, .05)
    q = np.arange(len(crackle)) / SR
    put(7.5, crackle * np.minimum(1, q / 3) * np.clip((12 - q) / 5, 0, 1), .2)
    for i in range(40):                                              # sparks blowing away
        bell(13.2 + i * .15 + r.uniform(-.05, .05), int(r.choice((81, 84, 86, 89, 91, 93, 96))), .020, min(1, -.4 + i * .035))
    bell(23.6, 93, .05, 0, 3)
    n = int(SR * 3.0)
    t = np.arange(n) / SR
    size = 1 << int(np.ceil(np.log2(len(out) + n)))
    wet = np.zeros_like(out)
    for c in range(2):
        room = np.convolve(r.normal(size=n), np.ones(12) / 12, "same") * np.exp(-t * 2.1) * np.minimum(1, t / .02)
        room /= np.sqrt((room**2).sum())
        wet[:, c] = np.fft.irfft(np.fft.rfft(out[:, c], size) * np.fft.rfft(room, size), size)[: len(out)]
    a = (out + .45 * wet)[:N_]
    t = np.arange(N_) / SR
    a *= (np.minimum(1, t / .04) * np.clip((DUR - .1 - t) / 1.2, 0, 1))[:, None]
    a = np.tanh(a / np.abs(a).max() * 1.7) * .84
    with wave.open(path, "wb") as f:
        f.setnchannels(2), f.setsampwidth(2), f.setframerate(SR)
        f.writeframes((a * 32767).astype("<i2").tobytes())


# ----------------------------------------------------------------------
GLYPHS = alphabet()


def main():
    scene = Scene()
    if OPT.still:
        for t in OPT.still:
            name = f"one_drop_{t:04.1f}s.png"
            Image.fromarray(scene.frame(min(max(t, 0), DUR - .01))).save(name)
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
    for i in range(n):                                               # for frame in range(25*30): draw(frame/30)
        pipe.stdin.write(scene.frame(i / OPT.fps).tobytes())
        if i % 30 == 29:
            print(f"{100 * (i + 1) // n}%  ({time.time() - t0:.0f} s)", flush=True)
    pipe.stdin.close()
    if pipe.wait():
        raise SystemExit("The video could not be saved.")
    os.remove(sound)
    print("done:", OPT.out)


if __name__ == "__main__":
    main()
