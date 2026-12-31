"""
THE GLOWING GARDEN  -  a film drawn entirely with Python
================================================
A golden butterfly flies through a night garden. The flowers it touches glow,
daisies bloom into an infinity sign, and then the whole garden rises and becomes
a heart (or your own portrait) made of tiny flowers. Every petal, wing, star and piano note is code.

HOW TO RUN
  1. Install Python 3.10 or newer.
  2. pip install numpy scipy numba opencv-python pillow imageio-ffmpeg
  3. Quick look (one picture):    python glowing_garden.py --still 28
     Small preview film:          python glowing_garden.py --scale 0.5
     Full HD film with music:     python glowing_garden.py

MAKE IT YOURS
  --photo me.png     use your own photo: head and shoulders, saved as a PNG with the
                     background removed (most phones and free websites can do that).
                     Without a photo the garden becomes a heart.
                     Please only use photos of people who are happy to be in it.
  --line1 "..."      first line of the message
  --line2 "..."      second line
  --no-crown         leave out the flower crown
  --out film.mp4     name of the finished video

Full HD took about 30 minutes and 3 GB of memory on a small two-core computer.
It also runs in Google Colab: upload this file, then run the same commands with a ! in front.
"""

import argparse, math, os, pickle, subprocess, sys, time
import cv2
import numpy as np
from numba import njit
from PIL import Image, ImageDraw, ImageFont, ImageOps, features
from scipy.interpolate import CubicSpline, PchipInterpolator

_a = argparse.ArgumentParser(description="The Glowing Garden: a film drawn with Python")
_a.add_argument("--photo")
_a.add_argument("--line1", default="You touched my life,")
_a.add_argument("--line2", default="and everything began to glow.")
_a.add_argument("--no-crown", action="store_true")
_a.add_argument("--scale", type=float, default=1.0, help="1 = 1080x1920, 0.5 = quick preview")
_a.add_argument("--fps", type=int, default=30)
_a.add_argument("--out", default="glowing_garden.mp4")
_a.add_argument(
    "--still", type=float, nargs="+", help="save single pictures at these seconds instead of a film"
)
_a.add_argument(
    "--workers", type=int, default=1, help="parts to draw at once (faster, needs about 3 GB of memory each)"
)
_a.add_argument("--part", type=int, nargs=2, help=argparse.SUPPRESS)
OPT = _a.parse_args()

W, H = 1080, 1920  # the film is designed at this size
SCL = OPT.scale
FW, FH = int(W * SCL) // 2 * 2, int(H * SCL) // 2 * 2
FPS, DUR = OPT.fps, 38.0  # frames per second, length in seconds
pi = np.pi
WORK = "glowing_garden_work"  # temporary files live here
os.makedirs(WORK, exist_ok=True)


def find_font(*names):
    """First font from the list that exists on this computer (Windows, Mac or Linux)."""
    for n in names:
        try:
            return ImageFont.truetype(n, 20).path
        except OSError:
            pass
    return None


SERIF_BI = find_font(
    "FreeSerifBoldItalic.ttf",
    "georgiaz.ttf",
    "Georgia Bold Italic.ttf",
    "timesbi.ttf",
    "DejaVuSerif-BoldItalic.ttf",
    "LiberationSerif-BoldItalic.ttf",
    "DejaVuSans-Bold.ttf",
)
SERIF_B = find_font(
    "FreeSerifBold.ttf",
    "georgiab.ttf",
    "Georgia Bold.ttf",
    "timesbd.ttf",
    "DejaVuSerif-Bold.ttf",
    "LiberationSerif-Bold.ttf",
)
INDIC = (
    find_font("FreeSerifBold.ttf", "NirmalaB.ttf", "Nirmala.ttc", "Kohinoor.ttc")
    if features.check("raqm")
    else None
)
CJK = find_font(
    "NotoSerifCJK-Bold.ttc", "NotoSansCJK-Bold.ttc", "YuGothB.ttc", "msgothic.ttc", "Hiragino Sans GB.ttc"
)
SCRIPT = find_font(
    "CrimsonText-Italic.ttf",
    "georgiai.ttf",
    "Georgia Italic.ttf",
    "timesi.ttf",
    "FreeSerifItalic.ttf",
    "LiberationSerif-Italic.ttf",
    "DejaVuSerif-Italic.ttf",
    "DejaVuSerif.ttf",
)
PHRASES = [
    (p, SERIF_BI)
    for p in (
        "I love you",
        "Je t'aime",
        "Te amo",
        "Ti amo",
        "Ich liebe dich",
        "Eu te amo",
        "Seni seviyorum",
        "Mahal kita",
        "Nakupenda",
        "Jag älskar dig",
    )
]
PHRASES += (
    [(p, SERIF_B) for p in ("Я тебя люблю", "Σ' αγαπώ")]
    + [(p, INDIC) for p in ("आई लव यू", "मैं तुमसे प्यार करता हूँ")]
    + [(p, CJK) for p in ("愛してる", "我爱你")]
)
PHRASES = [(p, f) for p, f in PHRASES if f] or [("I love you", None)]


def text_tile(W=4096, H=2048, row=64, seed=3):
    """A sheet of tiny writing. It becomes the texture of every petal and wing."""
    r = np.random.default_rng(seed)
    im = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(im)
    cache = {}
    for y in range(0, H, row):
        x = -int(r.integers(0, 300))
        while x < W:
            p, f = PHRASES[r.integers(len(PHRASES))]
            if f not in cache:
                cache[f] = ImageFont.truetype(f, 48) if f else ImageFont.load_default(48)
            d.text((x, y + row * 0.76), p, font=cache[f], fill=255, anchor="ls")
            x += int(d.textlength(p, font=cache[f])) + 26
    return np.asarray(im)


# ======================================================================
# SMALL HELPERS
# ======================================================================


def sm(a, b, x):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def hexc(h):
    return (np.array([int(h[i : i + 2], 16) for i in (0, 2, 4)]) / 255.0) ** 1.6


ss = lambda a, b, x: float(np.clip((x - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1)))

f32 = lambda *a: [np.asarray(q, np.float32) for q in a]


def mips(t):
    m = [t.astype(np.float32) / 255]
    while m[-1].shape[0] > 32:
        m.append(cv2.resize(m[-1], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
    return m


def mipset(L, top, low):
    a = np.stack(
        [cv2.resize(s, (top, top), interpolation=cv2.INTER_AREA) if s.shape[0] != top else s for s in L]
    ).astype(np.float32)
    out = [a]
    while out[-1].shape[1] > low:
        n = out[-1].shape[1] // 2
        out.append(
            np.stack([cv2.resize(s, (n, n), interpolation=cv2.INTER_AREA) for s in out[-1]]).astype(
                np.float32
            )
        )
    return tuple(out)


def noise(H, W, s, seed):
    q = np.random.default_rng(seed).normal(size=(H // s + 3, W // s + 3)).astype(np.float32)
    q = cv2.resize(q, (W, H), interpolation=cv2.INTER_CUBIC)
    return q


def spark(img, X, Y, s, col):
    n = int(s * 4) + 2
    x0, y0 = (int(X) - n, int(Y) - n)
    x1, y1 = (x0 + 2 * n + 1, y0 + 2 * n + 1)
    if x0 < 0 or y0 < 0 or x1 > img.shape[1] or (y1 > img.shape[0]):
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    img[y0:y1, x0:x1] += np.exp(-((xx - X) ** 2 + (yy - Y) ** 2) / (2 * s * s))[..., None] * np.asarray(col)


class Pen:
    """A very small drawing pen: smooth curves, fills and lines on a see-through picture."""

    def __init__(self, N):
        self.N, self.k, self.img = N, 1.0, np.zeros((N, N, 4), np.float32)
        self.path, self.mask, self.col, self.a, self.lw, self.grad = [], None, (1, 1, 1), 1.0, 1.0, None

    def scale(self, a, b):
        self.k = a

    def move_to(self, x, y):
        self.path = [(x, y)]

    def line_to(self, x, y):
        self.path.append((x, y))

    def close_path(self):
        self.path.append(self.path[0])

    def set_line_width(self, w):
        self.lw = w

    def set_source_rgba(self, r, g, b, a=1):
        self.col, self.a, self.grad = (r, g, b), a, None

    def set_gradient(self, stops, y0, y1):
        self.grad, self.a = (stops, y0, y1), 1.0

    def curve_to(self, a, b, c, d, e, f):
        (x, y), t = self.path[-1], np.linspace(0, 1, 26)[1:]
        X = (1 - t) ** 3 * x + 3 * (1 - t) ** 2 * t * a + 3 * (1 - t) * t * t * c + t**3 * e
        Y = (1 - t) ** 3 * y + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t * t * d + t**3 * f
        self.path += list(zip(X, Y))

    def arc(self, x, y, r, a0, a1):
        self.path = [(x + r * np.cos(q), y + r * np.sin(q)) for q in np.linspace(0, 2 * np.pi, 30)]

    def _pts(self):
        return np.int32(np.array(self.path) * self.k * 16)

    def _put(self, m):
        m = m.astype(np.float32) / 255
        if self.mask is not None:
            m = m * self.mask
        c = np.array(self.col, np.float32)
        if self.grad:
            st, y0, y1 = self.grad
            q = (np.arange(self.N) - y0) / (y1 - y0)
            c = np.stack([np.interp(q, [s[0] for s in st], [s[1][i] for s in st]) for i in range(3)], -1)[
                :, None
            ]
        m = (m * self.a)[..., None]
        self.img[..., :3] = self.img[..., :3] * (1 - m) + c * m
        self.img[..., 3:] = self.img[..., 3:] * (1 - m) + m

    def _filled(self):
        return cv2.fillPoly(np.zeros((self.N, self.N), np.uint8), [self._pts()], 255, cv2.LINE_AA, 4)

    def fill(self):
        self._put(self._filled())

    def clip(self):
        self.mask = self._filled().astype(np.float32) / 255

    clip_preserve = clip

    def stroke(self):
        w = self.lw * self.k
        m = cv2.polylines(
            np.zeros((self.N, self.N), np.uint8), [self._pts()], False, 255, max(1, round(w)), cv2.LINE_AA, 4
        )
        self._put(m * min(1.0, w) if w < 1 else m)


# ======================================================================
# FAST DRAWING (compiled by numba)
# ======================================================================


@njit(cache=True, fastmath=True)
def raster(P, C, Z, L, tex, ts):
    H, W = Z.shape
    nu, nv = P.shape[:2]
    th, tw = tex.shape
    for i in range(nu - 1):
        for j in range(nv - 1):
            for k in range(2):
                if k == 0:
                    ia, ja, ib, jb, ic, jc = (i, j, i + 1, j, i, j + 1)
                else:
                    ia, ja, ib, jb, ic, jc = (i + 1, j + 1, i, j + 1, i + 1, j)
                ax, ay = (P[ia, ja, 0], P[ia, ja, 1])
                bx, by = (P[ib, jb, 0], P[ib, jb, 1])
                cx, cy = (P[ic, jc, 0], P[ic, jc, 1])
                D = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
                if abs(D) < 1e-06:
                    continue
                x0 = max(0, int(math.floor(min(ax, bx, cx))))
                x1 = min(W - 1, int(max(ax, bx, cx)) + 1)
                y0 = max(0, int(math.floor(min(ay, by, cy))))
                y1 = min(H - 1, int(max(ay, by, cy)) + 1)
                for y in range(y0, y1 + 1):
                    for x in range(x0, x1 + 1):
                        w1 = ((x - ax) * (cy - ay) - (cx - ax) * (y - ay)) / D
                        w2 = ((bx - ax) * (y - ay) - (x - ax) * (by - ay)) / D
                        w0 = 1 - w1 - w2
                        if w0 < -0.0001 or w1 < -0.0001 or w2 < -0.0001:
                            continue
                        z = w0 * P[ia, ja, 2] + w1 * P[ib, jb, 2] + w2 * P[ic, jc, 2]
                        if z <= Z[y, x]:
                            continue
                        Z[y, x] = z
                        s = (w0 * C[ia, ja, 4] + w1 * C[ib, jb, 4] + w2 * C[ic, jc, 4]) * ts
                        t = (w0 * C[ia, ja, 5] + w1 * C[ib, jb, 5] + w2 * C[ic, jc, 5]) * ts
                        fs = math.floor(s)
                        ft = math.floor(t)
                        a = s - fs
                        b = t - ft
                        si = int(fs) % tw
                        ti = int(ft) % th
                        s2 = (si + 1) % tw
                        t2 = (ti + 1) % th
                        g = (tex[ti, si] * (1 - a) + tex[ti, s2] * a) * (1 - b) + (
                            tex[t2, si] * (1 - a) + tex[t2, s2] * a
                        ) * b
                        for c in range(4):
                            L[y, x, c] = w0 * C[ia, ja, c] + w1 * C[ib, jb, c] + w2 * C[ic, jc, c]
                        L[y, x, 4] = g


@njit(cache=True, fastmath=True)
def blit(img, mips, X, Y, S, R, FL, ID, K, G, AL, AZ):
    H, W = img.shape[:2]
    for i in range(len(X)):
        s = S[i]
        if s < 1.2 or AL[i] <= 0.004:
            continue
        lv = 0
        n = mips[0].shape[1]
        while lv < len(mips) - 1 and n > s * 1.35:
            lv += 1
            n //= 2
        m = mips[lv]
        k = n / s
        ca = math.cos(R[i]) * k
        sa = math.sin(R[i]) * k
        h = s * 0.71 + 1
        id = ID[i]
        al = AL[i]
        for y in range(max(0, int(Y[i] - h)), min(H, int(Y[i] + h) + 1)):
            for x in range(max(0, int(X[i] - h)), min(W, int(X[i] + h) + 1)):
                dx = x - X[i]
                dy = y - Y[i]
                u = n / 2 + dx * ca + dy * sa
                v = n / 2 - dx * sa + dy * ca
                if FL[i]:
                    u = n - 1 - u
                if u < 0 or v < 0 or u >= n - 1 or (v >= n - 1):
                    continue
                iu = int(u)
                iv = int(v)
                fu = u - iu
                fv = v - iv
                w0 = (1 - fu) * (1 - fv)
                w1 = fu * (1 - fv)
                w2 = (1 - fu) * fv
                w3 = fu * fv
                a = (
                    m[id, iv, iu, 3] * w0
                    + m[id, iv, iu + 1, 3] * w1
                    + m[id, iv + 1, iu, 3] * w2
                    + m[id, iv + 1, iu + 1, 3] * w3
                )
                if a <= 0.003:
                    continue
                r = (
                    m[id, iv, iu, 0] * w0
                    + m[id, iv, iu + 1, 0] * w1
                    + m[id, iv + 1, iu, 0] * w2
                    + m[id, iv + 1, iu + 1, 0] * w3
                )
                g = (
                    m[id, iv, iu, 1] * w0
                    + m[id, iv, iu + 1, 1] * w1
                    + m[id, iv + 1, iu, 1] * w2
                    + m[id, iv + 1, iu + 1, 1] * w3
                )
                b = (
                    m[id, iv, iu, 2] * w0
                    + m[id, iv, iu + 1, 2] * w1
                    + m[id, iv + 1, iu, 2] * w2
                    + m[id, iv + 1, iu + 1, 2] * w3
                )
                q = (r * 0.3 + g * 0.55 + b * 0.15) * 0.58
                kk = K[i]
                a *= al
                img[y, x, 0] = (
                    img[y, x, 0] * (1 - a) + al * ((r * 0.42 + q) * AZ[0] * (1 - kk) + r * kk) * G[i, 0]
                )
                img[y, x, 1] = (
                    img[y, x, 1] * (1 - a) + al * ((g * 0.42 + q) * AZ[1] * (1 - kk) + g * kk) * G[i, 1]
                )
                img[y, x, 2] = (
                    img[y, x, 2] * (1 - a) + al * ((b * 0.42 + q) * AZ[2] * (1 - kk) + b * kk) * G[i, 2]
                )


@njit(cache=True, fastmath=True)
def stampm(img, mips, X, Y, R, A, C, K, AL):
    H, W = img.shape[:2]
    for i in range(len(X)):
        r = R[i]
        al = AL[i]
        if (
            al <= 0.004
            or r < 0.12
            or X[i] < -r * 2
            or (Y[i] < -r * 2)
            or (X[i] > W + r * 2)
            or (Y[i] > H + r * 2)
        ):
            continue
        if r < 0.62:
            al *= (r / 0.62) ** 2
            r = 0.62
        lv = 0
        n = mips[0].shape[1]
        while lv < len(mips) - 1 and n > r * 3.2:
            lv += 1
            n //= 2
        m = mips[lv]
        h = int(r * 1.42) + 1
        ca = math.cos(A[i]) / r * n / 2
        sa = math.sin(A[i]) / r * n / 2
        k = K[i]
        for y in range(max(0, int(Y[i]) - h), min(H, int(Y[i]) + h + 2)):
            for x in range(max(0, int(X[i]) - h), min(W, int(X[i]) + h + 2)):
                dx = x - X[i]
                dy = y - Y[i]
                u = n / 2 - 0.5 + dx * ca + dy * sa
                v = n / 2 - 0.5 - dx * sa + dy * ca
                if u < 0 or v < 0 or u >= n - 1 or (v >= n - 1):
                    continue
                iu = int(u)
                iv = int(v)
                fu = u - iu
                fv = v - iv
                w0 = (1 - fu) * (1 - fv)
                w1 = fu * (1 - fv)
                w2 = (1 - fu) * fv
                w3 = fu * fv
                a = (
                    m[k, iv, iu, 1] * w0
                    + m[k, iv, iu + 1, 1] * w1
                    + m[k, iv + 1, iu, 1] * w2
                    + m[k, iv + 1, iu + 1, 1] * w3
                ) * al
                if a <= 0.003:
                    continue
                g = (
                    m[k, iv, iu, 0] * w0
                    + m[k, iv, iu + 1, 0] * w1
                    + m[k, iv + 1, iu, 0] * w2
                    + m[k, iv + 1, iu + 1, 0] * w3
                )
                c2 = (m[k, iv, iu, 2] * w0 + m[k, iv, iu + 1, 2] * w1) * al
                for c in range(3):
                    img[y, x, c] = img[y, x, c] * (1 - a) + a * C[i, c] * g + c2 * (0.55 + 0.6 * C[i, c])


AZ = np.array([0.17, 0.19, 0.33], np.float32) * 1.15


def draw(img, mips, X, Y, S, R=0, FL=0, ID=0, K=1, G=1, AL=1):
    n = len(X)
    F = lambda a: np.broadcast_to(np.asarray(a, np.float32), (n,)).copy()
    G = np.asarray(G, np.float32)
    G = np.broadcast_to(G if G.ndim == 2 else G[:, None] if G.ndim == 1 and len(G) == n else G, (n, 3)).copy()
    blit(
        img,
        mips,
        F(X) * SCL,
        F(Y) * SCL,
        F(S) * SCL,
        F(R),
        np.broadcast_to(np.asarray(FL, np.uint8), (n,)).copy(),
        np.broadcast_to(np.asarray(ID, np.int64), (n,)).copy(),
        F(K),
        G,
        F(AL),
        AZ,
    )


def glow(img, x, y, s, col):
    x, y, s = (x * SCL, y * SCL, s * SCL)
    n = int(s * 2.6)
    x0, y0, x1, y1 = (max(0, int(x) - n), max(0, int(y) - n), min(FW, int(x) + n), min(FH, int(y) + n))
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] += np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s))[..., None] * np.asarray(
        col, np.float32
    )


@njit(cache=True)
def place(order, sp, mask, H, W):
    occ = np.zeros((H, W), np.uint8)
    out = []
    for o in order:
        y = o // W
        x = o % W
        if mask[y, x] == 0 or occ[y, x]:
            continue
        out.append((x, y))
        d = sp[y, x]
        n = int(d) + 1
        for yy in range(max(0, y - n), min(H, y + n + 1)):
            for xx in range(max(0, x - n), min(W, x + n + 1)):
                if (yy - y) ** 2 + (xx - x) ** 2 < d * d:
                    occ[yy, xx] = 1
    return out


# ======================================================================
# FLOWERS: petals are curved 3D sheets, textured with 'I love you'
# ======================================================================

TILE = mips(text_tile())


class Fl:

    def __init__(s, solid=False):
        s.p = []
        s.solid = solid

    def petal(
        s,
        phi,
        L=1,
        w=0.35,
        e0=0.3,
        e1=0.0,
        cup=0.15,
        ruf=0.02,
        rk=9,
        r0=0.03,
        z0=0,
        shape=(0.55, 1.3),
        cols=("ffffff", "ffffff", "ffffff"),
        vein=0.25,
        notch=0,
        seed=0,
        nu=90,
        nv=60,
        twist=0,
        alpha=0.93,
        curl=0,
        pt=0,
    ):
        r = np.random.default_rng(seed)
        u = np.linspace(0, 1, nu)[:, None]
        v = np.linspace(-1, 1, nv)[None, :]
        a, b = shape
        prof = np.clip(u, 0, 1) ** a * np.clip(1 - u ** (b * 3), 0, 1) ** (0.5 if not pt else 0.9)
        prof = prof / prof.max()
        el = e0 + (e1 - e0) * u**1.5 - curl * sm(0.72, 1, u)
        du = 1 / (nu - 1)
        R = r0 + np.cumsum(np.cos(el), 0) * du * L
        Zz = z0 + np.cumsum(np.sin(el), 0) * du * L
        uu = np.repeat(u, nv, 1)
        vv = np.repeat(v, nu, 0)
        off = vv * prof * w * L
        n = (
            cup * vv**2 * prof * w * L * 2
            + ruf * L * np.sin(rk * vv + r.uniform(0, 6)) * np.abs(vv) ** 1.5 * uu**2
            + notch * 0
        )
        R = R - notch * L * np.exp(-((vv / 0.25) ** 2)) * sm(0.7, 1, uu)
        rr = R - np.sin(el) * n
        zz = Zz + np.cos(el) * n
        ta = off + twist * L * uu**2
        X = rr * np.cos(phi) - ta * np.sin(phi)
        Y = rr * np.sin(phi) + ta * np.cos(phi)
        s.add(np.stack([X, Y, zz], -1), uu, vv, cols, vein, L, off, alpha, seed)

    def wrap(
        s,
        phi,
        R0,
        R1,
        H0,
        H1,
        spread,
        cols,
        curl=0.1,
        L=1,
        seed=0,
        nu=70,
        nv=80,
        alpha=0.95,
        ruf=0.02,
        vein=0.1,
    ):
        r = np.random.default_rng(seed)
        u = np.linspace(0, 1, nu)[:, None]
        v = np.linspace(-1, 1, nv)[None, :]
        uu = np.repeat(u, nv, 1)
        vv = np.repeat(v, nu, 0)
        edge = 1 - 0.3 * np.abs(vv) ** 3.0
        h = uu * edge
        wd = np.sin(np.clip(uu * 1.25 + 0.18, 0, 1) * np.pi / 2) ** 0.7
        a = phi + vv * spread * wd
        R = (
            R0
            + (R1 - R0) * h**1.6
            + curl * sm(0.7, 1, h) ** 1.5
            + 0.05 * vv * (0.4 + R1)
            + ruf * np.sin(5 * vv + r.uniform(0, 6)) * h**3
        )
        Z = H0 + (H1 - H0) * np.sin(h * np.pi / 2) - curl * 0.75 * sm(0.8, 1, h) ** 2
        s.add(
            np.stack([R * np.cos(a), R * np.sin(a), Z], -1),
            h,
            vv,
            cols,
            vein,
            max(0.4, H1 - H0 + R1),
            vv * spread * R,
            alpha,
            seed,
        )

    def egg(s, phi, R, H, spread, cols, seed=0, nu=90, nv=70):
        r = np.random.default_rng(seed)
        u = np.linspace(0, 1, nu)[:, None]
        v = np.linspace(-1, 1, nv)[None, :]
        uu = np.repeat(u, nv, 1)
        vv = np.repeat(v, nu, 0)
        h = uu * (1 - 0.36 * np.abs(vv) ** 2.2)
        a = phi + vv * spread * (0.55 + 0.45 * np.sin(np.pi * np.clip(uu * 0.9 + 0.1, 0, 1)))
        Rr = (
            R * np.sin(np.pi * np.clip(0.1 + 0.72 * h, 0, 1)) ** 0.75
            + 0.1 * sm(0.78, 1, h)
            + 0.015 * np.sin(4 * vv + r.uniform(0, 6)) * h**2
        )
        s.add(
            np.stack([Rr * np.cos(a), Rr * np.sin(a), -0.55 + H * h], -1),
            h,
            vv,
            cols,
            0.3,
            H,
            vv * spread * Rr,
            0.95,
            seed,
        )

    def disc(s, R, h, cols, seed=0, k=1):
        n = int(420 * k)
        g = np.pi * (3 - 5**0.5)
        for i in range(n):
            q = np.sqrt((i + 0.5) / n)
            a = i * g
            x, y = (R * q * np.cos(a), R * q * np.sin(a))
            z = h * (1 - q * q) * 0.9 + 0.02
            s.p.append(
                (
                    "dot",
                    np.array([x, y, z]),
                    hexc(cols[0]) * (1 - q) + hexc(cols[1]) * q,
                    R * 1.15 / np.sqrt(n),
                )
            )

    def add(s, P, u, v, cols, vein, L, off, alpha, seed):
        r = np.random.default_rng(seed + 77)
        dx = np.gradient(P, axis=0)
        dy = np.gradient(P, axis=1)
        N = np.cross(dx, dy)
        N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-09
        c0, c1, c2 = map(hexc, cols)
        k1 = sm(0, 0.45, u)[..., None]
        k2 = sm(0.4, 1, u)[..., None]
        C = (c0 * (1 - k1) + c1 * k1) * (1 - k2) + c2 * k2
        vn = np.abs(np.sin(v * (5.5 + 2 * u) * np.pi + r.uniform(-0.3, 0.3))) ** 0.35
        C = C * (1 - vein * (1 - vn) * (1 - 0.4 * u))[..., None]
        s.p.append(("pet", P, N, C, u, v, off / L, alpha, r.uniform(0, 40, 2), L))


GA = np.pi * (3 - 5**0.5)


def render6(
    fl, S=1000, tilt=0.9, rot=0, zoom=0.44, ss=2, textpx=7.0, lit=1.0, text=0.75, cy=0.5, yaw=0, warm=0.38
):
    W = S * ss
    k = W * zoom
    ct, st = (np.cos(tilt), np.sin(tilt))

    def proj(P):
        x = P[..., 0] * np.cos(rot) - P[..., 1] * np.sin(rot)
        y = P[..., 0] * np.sin(rot) + P[..., 1] * np.cos(rot)
        z = P[..., 2]
        sy = y * st + z * ct
        d = -y * ct + z * st
        pr = 1 / (1 - 0.1 * d)
        return np.stack([W / 2 + k * x * pr, W * cy - k * sy * pr, d], -1)

    acc = np.zeros((W, W, 4), np.float32)
    lv = max(0, min(len(TILE) - 2, int(round(math.log2(64 / (textpx * ss))))))
    tex = TILE[lv]
    tu = 64 / 2**lv / (textpx * ss) * k
    items = []
    GZ = np.full((W, W), -1000000000.0)
    for it in fl.p:
        P = it[1]
        pp = proj(P)
        items.append((pp[..., 2].mean() if it[0] == "pet" else pp[2] + 0.02, it, pp))
    items.sort(key=lambda q: q[0])
    Lt = np.array([-0.35, 0.45, 0.82])
    for d, it, pp in items:
        if it[0] == "dot":
            _, P, c, r = it
            R = r * k
            x, y = (pp[0], pp[1])
            x0, x1, y0, y1 = (int(x - R - 1), int(x + R + 2), int(y - R - 1), int(y + R + 2))
            yy, xx = np.mgrid[y0:y1, x0:x1]
            q = np.sqrt((xx - x) ** 2 + (yy - y) ** 2) / R
            m = np.clip((1 - q) * R, 0, 1)[..., None]
            hl = np.exp(-(((xx - x) / R + 0.3) ** 2 + ((yy - y) / R + 0.3) ** 2) * 4)[..., None]
            col = c * (0.55 + 0.5 * (1 - q[..., None])) + hl * 0.6 * (c * 0.6 + 0.3)
            a = acc[y0:y1, x0:x1]
            a[..., :3] = a[..., :3] * (1 - m) + col * m
            a[..., 3:] = a[..., 3:] * (1 - m) + m
            continue
        _, P, N, C, u, v, off, al, uvo, L = it
        n = N.copy()
        nx = n[..., 0] * np.cos(rot) - n[..., 1] * np.sin(rot)
        ny = n[..., 0] * np.sin(rot) + n[..., 1] * np.cos(rot)
        nz = n[..., 2]
        dif = np.abs(nx * Lt[0] + ny * Lt[1] + nz * Lt[2])
        face = np.abs(-ny * ct + nz * st)
        fres = (1 - face) ** 2.2
        edge = np.maximum(sm(0.9, 0.985, np.abs(v)), sm(0.94, 0.995, u)) * sm(0.1, 0.4, u)
        ao = 0.7 + 0.3 * sm(0, 0.5, u)
        I = (0.42 + 0.72 * dif**1.3) * ao
        sat = C * C * 1.3
        heart = np.clip(1 - u * 1.55, 0, 1) ** 1.6
        half = nx * -0.3 + ny * 0.25 + nz * 0.92
        spec = np.abs(half) ** 26
        rgb = (
            C * (0.5 + 0.62 * dif)[..., None] * ao[..., None] * 1.12
            + C * C * (0.55 * (1 - dif))[..., None]
            + (C * 0.72 + 0.28) * (0.95 * fres * sm(0.12, 0.5, u))[..., None]
            + (C * 0.35 + 0.65) * (edge * 0.8 + 0.55 * spec * sm(0.15, 0.6, u))[..., None]
            + np.array([1.0, 0.74, 0.34]) * (warm * heart)[..., None]
        )
        if fl.solid:
            rgb = rgb * (0.34 + 0.78 * u**1.15)[..., None] * np.array([1.06, 0.93, 0.84])
        rgb = rgb * lit
        x0 = max(0, int(pp[..., 0].min()) - 2)
        y0 = max(0, int(pp[..., 1].min()) - 2)
        x1 = min(W, int(pp[..., 0].max()) + 3)
        y1 = min(W, int(pp[..., 1].max()) + 3)
        Z = GZ[y0:y1, x0:x1] if fl.solid else np.full((y1 - y0, x1 - x0), -1000000000.0)
        Lr = np.zeros((y1 - y0, x1 - x0, 5), np.float32)
        q = pp.copy()
        q[..., 0] -= x0
        q[..., 1] -= y0
        CC = np.concatenate(
            [
                rgb,
                np.full(u.shape + (1,), al) * (1 - 0.25 * u[..., None] * (1 - dif[..., None])),
                (u * L)[..., None] + uvo[0],
                (off * L)[..., None] + uvo[1],
            ],
            -1,
        )
        raster(q, CC, Z, Lr, tex, tu)
        m = (Lr[..., 3:4] > 0).astype(np.float32)
        g = Lr[..., 4:5]
        a = acc[y0:y1, x0:x1]
        if not fl.solid:
            sh = cv2.GaussianBlur(m, (0, 0), W * 0.008)[..., None]
            a[..., :3] *= 1 - 0.3 * sh * (1 - m)
        col = Lr[..., :3] * (1 - text * 0.52 + text * 1.25 * g)
        A = Lr[..., 3:4]
        a[..., :3] = a[..., :3] * (1 - A) + col * A
        a[..., 3:] = a[..., 3:] * (1 - A) + A
    if fl.solid:
        M = GZ > -100000000.0
        q = np.where(M, GZ, -0.6).astype(np.float32)
        o = 0
        for sg in (0.006, 0.02):
            o = o + np.clip((cv2.GaussianBlur(q, (0, 0), W * sg) - q) * 3.2, 0, 0.42)
        acc[..., :3] *= (1 - np.clip(o, 0, 0.65) * M)[..., None]
    return cv2.resize(acc, (S, S), interpolation=cv2.INTER_AREA)


def rose6(c=("d9601a", "ff9a2e", "ffcf86"), seed=1):
    f = Fl(True)
    r = np.random.default_rng(seed)
    n = 30
    for i in range(n):
        t = i / (n - 1)
        ph = i * GA + r.uniform(-0.15, 0.15)
        R1 = 0.045 + 0.9 * t**1.35
        H1 = 0.62 - 0.46 * t**1.6
        f.wrap(
            ph,
            0.012 + 0.09 * t,
            R1,
            -0.15,
            H1,
            2.6 - 1.62 * t**0.55,
            c,
            curl=0.004 + 0.2 * sm(0.3, 1, t),
            seed=seed * 100 + i,
            ruf=0.008 + 0.085 * t**1.3,
            vein=0.05,
        )
    return f


def daisy6(c=("ffd890", "f6ecdc", "fff8ee"), seed=2):
    f = Fl()
    r = np.random.default_rng(seed)
    for lay, (n, L, e) in enumerate([(19, 1.0, 0.06), (17, 0.92, 0.24), (11, 0.7, 0.5)]):
        for i in range(n):
            f.petal(
                2 * np.pi * (i + 0.5 * lay) / n + r.uniform(-0.06, 0.06),
                L=L * r.uniform(0.93, 1.05),
                w=0.155,
                e0=e + r.uniform(-0.06, 0.09),
                e1=e - 0.4,
                cup=0.4,
                ruf=0.02,
                r0=0.12,
                shape=(0.35, 2.2),
                cols=c,
                vein=0.16,
                seed=seed * 100 + lay * 40 + i,
                nv=36,
                z0=0.03 * lay,
            )
    f.disc(0.25, 0.13, ("ffc21f", "d97400"))
    return f


def lily6(c=("ffd27a", "ff6fae", "ffd0e4"), seed=3):
    f = Fl()
    for lay in (0, 1):
        for i in range(3):
            f.petal(
                2 * np.pi * (i + 0.5 * lay) / 3 + 0.2,
                L=1.14,
                w=0.31 - 0.05 * (1 - lay),
                e0=0.95,
                e1=-0.55,
                cup=0.34,
                ruf=0.075,
                rk=9,
                r0=0.03,
                shape=(0.75, 1.0),
                pt=1,
                cols=c,
                vein=0.22,
                seed=seed * 100 + lay * 9 + i,
                z0=0.01 * lay,
            )
    for i in range(6):
        a = i * np.pi / 3 + 0.4
        for q in np.linspace(0, 1, 40):
            f.p.append(
                (
                    "dot",
                    np.array([0.22 * q**1.4 * np.cos(a), 0.22 * q**1.4 * np.sin(a), 0.62 * q]),
                    hexc("ffe9b0"),
                    0.01,
                )
            )
        for q in np.linspace(-1, 1, 14):
            f.p.append(
                (
                    "dot",
                    np.array(
                        [
                            0.22 * np.cos(a) - 0.05 * q * np.sin(a),
                            0.22 * np.sin(a) + 0.05 * q * np.cos(a),
                            0.63,
                        ]
                    ),
                    hexc("e8790a"),
                    0.02,
                )
            )
    return f


def peony6(c=("ff9a5a", "ff2462", "ff93b4"), seed=4):
    f = Fl(True)
    r = np.random.default_rng(seed)
    n = 22
    for i in range(n):
        t = i / (n - 1)
        f.wrap(
            i * GA + r.uniform(-0.2, 0.2),
            0.02 + 0.1 * t,
            0.12 + 0.7 * t**1.1,
            -0.2,
            0.66 - 0.3 * t**1.5,
            1.7 - 0.75 * t**0.6,
            c,
            curl=-0.05 + 0.15 * t,
            seed=seed * 100 + i,
            ruf=0.03 + 0.055 * t,
            vein=0.12,
        )
    return f


def fmn6(c=("ffe58a", "2a63ff", "7fc0ff"), seed=5):
    f = Fl()
    for i in range(5):
        f.petal(
            2 * np.pi * i / 5,
            L=0.94,
            w=0.5,
            e0=0.22,
            e1=-0.22,
            cup=0.13,
            ruf=0.055,
            rk=7,
            r0=0.06,
            shape=(0.55, 2.0),
            cols=c,
            vein=0.22,
            seed=seed * 100 + i,
        )
    f.disc(0.14, 0.08, ("ffe45c", "ffb300"), k=0.3)
    return f


def cosmos6(c=("ffb84a", "a321e8", "e79bff"), seed=6):
    f = Fl()
    for lay in (0, 1):
        for i in range(7):
            f.petal(
                2 * np.pi * (i + 0.5 * lay) / 7,
                L=1.0 - 0.18 * lay,
                w=0.36,
                e0=0.22 + 0.22 * lay,
                e1=-0.25 + 0.12 * lay,
                cup=0.18,
                ruf=0.065,
                rk=10,
                r0=0.07,
                shape=(0.5, 2.6),
                cols=c,
                vein=0.24,
                seed=seed * 100 + i + 20 * lay,
                notch=0.05,
                z0=0.03 * lay,
            )
    f.disc(0.17, 0.1, ("ffe45c", "ff9a00"), k=0.45)
    return f


def tiny6():
    return fmn6(c=("fff0b8", "fffaf2", "ffffff"), seed=8)


K6 = [
    ("rose", rose6, 0.5),
    ("daisy", daisy6, 0.22),
    ("lily", lily6, 0.4),
    ("peony", peony6, 0.3),
    ("fmn", fmn6, 0.34),
    ("cosmos", cosmos6, 0.42),
]


def shot(f, S, tilt, rot=0.3, textpx=7, warm=0.38, ss=2):
    return render6(f, S=S, tilt=tilt, rot=rot, cy=0.51, textpx=textpx, text=0.22, warm=warm, ss=ss, zoom=0.42)


# ======================================================================
# BUTTERFLIES
# ======================================================================


def wing_flat(N=900, cols=("ff7a00", "ffb52e", "ffe9a8"), tx=15, dark=True):

    def ctx():
        c = Pen(N)
        c.scale(N, N)
        return (c, c)

    fore = lambda c: (
        c.move_to(0.02, 0.5),
        c.curve_to(0.1, 0.3, 0.42, 0.05, 0.8, 0.05),
        c.curve_to(0.95, 0.05, 0.95, 0.16, 0.88, 0.26),
        c.curve_to(0.82, 0.36, 0.78, 0.44, 0.62, 0.5),
        c.curve_to(0.45, 0.55, 0.2, 0.54, 0.02, 0.5),
    )
    hind = lambda c: (
        c.move_to(0.02, 0.5),
        c.curve_to(0.25, 0.5, 0.55, 0.5, 0.66, 0.6),
        c.curve_to(0.76, 0.7, 0.66, 0.86, 0.52, 0.93),
        c.curve_to(0.4, 0.98, 0.3, 0.9, 0.22, 0.78),
        c.curve_to(0.14, 0.68, 0.06, 0.6, 0.02, 0.5),
    )
    arr = lambda su: su.img[..., 3]
    out = np.zeros((N, N, 4), np.float32)
    y, x = np.mgrid[0:N, 0:N] / N
    c0, c1, c2 = map(hexc, cols)
    T = cv2.resize(TILE[0][:, :2048], None, fx=tx / 64, fy=tx / 64, interpolation=cv2.INTER_AREA)
    for path, nv, a0, a1 in ((hind, 8, 0.15, 1.25), (fore, 9, -0.95, -0.05)):
        su, c = ctx()
        path(c)
        c.close_path()
        c.set_source_rgba(1, 1, 1, 1)
        c.fill()
        M = arr(su)
        su, c = ctx()
        path(c)
        c.close_path()
        c.clip_preserve()
        c.set_source_rgba(1, 1, 1, 1)
        c.set_line_width(0.022)
        c.stroke()
        for i in range(nv):
            a = a0 + (a1 - a0) * i / (nv - 1)
            c.set_line_width(0.006)
            c.move_to(0.02, 0.5)
            c.curve_to(
                0.02 + 0.3 * np.cos(a),
                0.5 + 0.3 * np.sin(a),
                0.02 + 0.6 * np.cos(a),
                0.5 + 0.62 * np.sin(a),
                0.02 + 1.0 * np.cos(a * 1.06),
                0.5 + 1.0 * np.sin(a * 1.06),
            )
            c.stroke()
        V = arr(su)
        D = cv2.distanceTransform((M > 0.5).astype(np.uint8), cv2.DIST_L2, 5) / N
        rad = np.sqrt(x**2 + (y - 0.5) ** 2)
        C = c0 * (1 - sm(0.05, 0.6, rad))[..., None] + c1 * sm(0.05, 0.6, rad)[..., None]
        ed = np.exp(-D / 0.03)[..., None]
        C = C * (1 - ed * 0.45) + c0 * 0.25 * ed
        g = np.zeros((N, N), np.float32)
        th, tw = T.shape
        R = np.tile(T, (N // th + 2, N // tw + 2))[:N, :N]
        ang = (a0 + a1) / 2 * 57.3
        g = cv2.warpAffine(
            np.tile(T, (2 * N // th + 2, 2 * N // tw + 2))[: 2 * N, : 2 * N],
            cv2.getRotationMatrix2D((N, N), -ang, 1) + np.array([[0, 0, -N / 2], [0, 0, -N / 2]]),
            (N, N),
        )
        C = (
            C * (0.55 + 0.75 * g[..., None]) * (1.15 - 0.35 * sm(0.1, 0.8, rad))[..., None]
            + c2 * cv2.GaussianBlur(V, (0, 0), N * 0.012)[..., None] * 0.3
            + c2 * (0.55 * np.exp(-((rad / 0.22) ** 2)))[..., None]
        )
        vv = cv2.GaussianBlur(V, (0, 0), 1)[..., None]
        C = C * (1 - vv * 0.75 * dark) + c2 * vv * (0.0 if dark else 1.05)
        if dark:
            wdt = 0.02 + 0.04 * sm(0.45, 0.95, rad)
            eb = (1 - sm(wdt * 0.75, wdt * 1.15, D))[..., None] * sm(0.12, 0.35, rad)[..., None]
            C = C * (1 - eb * 0.93) + np.array([0.05, 0.012, 0.004]) * eb
            cs = cv2.findContours((D > 0.022).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
            cc = max(cs, key=len)[:, 0]
            dm = np.zeros((N, N), np.uint8)
            for q in cc[:: max(1, int(N * 0.045))]:
                if np.hypot(q[0] / N, q[1] / N - 0.5) > 0.5:
                    cv2.circle(dm, tuple((int(z) for z in q)), int(N * 0.0065), 255, -1, cv2.LINE_AA)
            C = C + (dm.astype(np.float32) / 255)[..., None] * np.array([1.0, 0.75, 0.4])
            C = C + np.exp(-D / 0.004)[..., None] * c1 * 0.8
        m = M[..., None] * 0.97
        out[..., :3] = out[..., :3] * (1 - m) + C * m
        out[..., 3:] = out[..., 3:] * (1 - m) + m
    return out


def butterfly(
    S=700,
    cols=("ff7a00", "ffb52e", "ffe9a8"),
    fl=0.7,
    fr=0.45,
    yaw=0.35,
    pitch=0.9,
    roll=-0.35,
    flat=None,
    tx=15,
):
    """fl/fr wing lift in radians; pose -> projected sprite"""
    W = flat if flat is not None else wing_flat(cols=cols, tx=tx)
    N = W.shape[0]
    ac = np.zeros((S, S, 4), np.float32)

    def Rm(a, ax):
        c, s = (np.cos(a), np.sin(a))
        return np.array(
            {
                "x": [[1, 0, 0], [0, c, -s], [0, s, c]],
                "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
                "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]],
            }[ax]
        )

    M = Rm(roll, "z") @ Rm(pitch, "x") @ Rm(yaw, "y")
    k = S * 0.46
    pr = lambda p: (
        lambda q: (S / 2 + k * q[0] / (1 - 0.25 * q[2]), S / 2 + k * q[1] / (1 - 0.25 * q[2]), q[2])
    )(M @ np.array(p))
    sides = []
    for sg, l in ((1, fr), (-1, fl)):
        P = [
            pr((sg * u * np.cos(l), (v - 0.5) * 1.0, u * np.sin(l)))
            for u, v in ((0, 0), (1, 0), (1, 1), (0, 1))
        ]
        sides.append((np.mean([p[2] for p in P]), P))
    for _, P in sorted(sides, key=lambda q: q[0]):
        H = cv2.getPerspectiveTransform(
            np.float32([[0, 0], [N, 0], [N, N], [0, N]]), np.float32([p[:2] for p in P])
        )
        sc = max(
            1,
            N
            / max(
                1,
                np.hypot(P[1][0] - P[0][0], P[1][1] - P[0][1]),
                np.hypot(P[3][0] - P[0][0], P[3][1] - P[0][1]),
            ),
        )
        L = cv2.warpPerspective(
            cv2.GaussianBlur(W, (0, 0), 0.35 * sc) if sc > 1.2 else W, H, (S, S), flags=cv2.INTER_LINEAR
        )
        ac = ac * (1 - L[..., 3:]) + L
    c = su = Pen(S)
    b2 = hexc(cols[2]) ** 0.6
    b0 = hexc(cols[0]) * 0.35
    for q in np.linspace(0, 1, 60):
        p = pr((0, -0.13 + 0.4 * q, 0.03))
        w = S * (
            0.021 * np.exp(-(((q - 0.05) / 0.07) ** 2))
            + 0.026 * np.exp(-(((q - 0.27) / 0.13) ** 2))
            + 0.017 * np.exp(-(((q - 0.62) / 0.28) ** 2))
        )
        cc = np.array([0.16, 0.06, 0.02]) * (1.0 + 0.5 * np.cos(q * 60))
        c.set_source_rgba(*cc, 1)
        c.arc(p[0], p[1], w, 0, 7)
        c.fill()
        c.set_source_rgba(*b2 * 0.8, 0.1)
        c.arc(p[0] - w * 0.25, p[1] - w * 0.25, w * 0.45, 0, 7)
        c.fill()
    c.set_source_rgba(*b2, 1)
    c.set_line_width(0.006 * S)
    for sg in (-1, 1):
        a = pr((0, -0.14, 0.03))
        m = pr((sg * 0.06, -0.32, 0.12))
        e = pr((sg * 0.17, -0.43, 0.14))
        c.move_to(*a[:2])
        c.curve_to(*m[:2], *m[:2], *e[:2])
        c.stroke()
        c.arc(*e[:2], 0.009 * S, 0, 7)
        c.fill()
    q = su.img
    return ac * (1 - q[..., 3:]) + q


def wing6(N, c0, c1, c2, tx=12):
    """neon wing: deep glassy cells, bright veins, a burning outline"""
    y, x = np.mgrid[0:N, 0:N].astype(np.float32) / N
    out = np.zeros((N, N, 4), np.float32)
    c0, c1, c2 = map(hexc, (c0, c1, c2))
    rad = np.sqrt(x**2 + (y - 0.5) ** 2)
    fore = lambda c: (
        c.move_to(0.02, 0.5),
        c.curve_to(0.08, 0.32, 0.36, 0.06, 0.74, 0.03),
        c.curve_to(0.93, 0.02, 0.98, 0.12, 0.9, 0.22),
        c.curve_to(0.86, 0.29, 0.87, 0.34, 0.79, 0.41),
        c.curve_to(0.7, 0.49, 0.4, 0.53, 0.02, 0.5),
    )
    hind = lambda c: (
        c.move_to(0.02, 0.5),
        c.curve_to(0.25, 0.5, 0.55, 0.49, 0.7, 0.58),
        c.curve_to(0.8, 0.65, 0.72, 0.72, 0.72, 0.78),
        c.curve_to(0.72, 0.86, 0.6, 0.84, 0.57, 0.92),
        c.curve_to(0.52, 1.0, 0.42, 0.95, 0.36, 0.9),
        c.curve_to(0.2, 0.76, 0.06, 0.62, 0.02, 0.5),
    )

    def al(fn):
        c = su = Pen(N)
        c.scale(N, N)
        fn(c)
        return su.img[..., 3]

    for path, nv, a0, a1 in ((hind, 8, 0.1, 1.25), (fore, 9, -1.0, -0.06)):
        M = al(lambda c: (path(c), c.close_path(), c.set_source_rgba(1, 1, 1, 1), c.fill()))

        def ve(c):
            path(c)
            c.close_path()
            c.clip()
            c.set_source_rgba(1, 1, 1, 1)
            for i in range(nv):
                a = a0 + (a1 - a0) * i / (nv - 1)
                c.set_line_width(0.007)
                c.move_to(0.02, 0.5)
                c.curve_to(
                    0.02 + 0.3 * np.cos(a),
                    0.5 + 0.3 * np.sin(a),
                    0.02 + 0.6 * np.cos(a),
                    0.5 + 0.62 * np.sin(a),
                    0.02 + 1.0 * np.cos(a * 1.06),
                    0.5 + 1.0 * np.sin(a * 1.06),
                )
                c.stroke()

        V = al(ve)
        D = cv2.distanceTransform((M > 0.5).astype(np.uint8), cv2.DIST_L2, 5) / N
        T = cv2.resize(TILE[0][: N * 4, : N * 4], (N, N), interpolation=cv2.INTER_AREA)
        ed = np.exp(-D / 0.014)[..., None]
        ed2 = np.exp(-D / 0.05)[..., None]
        g = np.exp(-((rad / 0.4) ** 2))[..., None]
        C = (
            c0 * (0.3 + 0.55 * sm(0.02, 0.12, D))[..., None] * (0.8 + 0.5 * T[..., None])
            + c1
            * (
                0.55 * g
                + 0.75 * cv2.GaussianBlur(V, (0, 0), 1)[..., None]
                + 0.55 * cv2.GaussianBlur(V, (0, 0), N * 0.012)[..., None]
            )
            + c2 * (1.7 * ed + 0.38 * ed2)
        )
        m = M[..., None] * 0.93
        out = out * (1 - m)
        out[..., :3] += C * m
        out[..., 3:] += m
    return out


BC = [
    ("0a48d8", "3fa8ff", "ffd76a"),
    ("00907c", "2ff0c4", "b8ffe8"),
    ("6a1ed8", "b56cff", "f0d0ff"),
    ("b9b4d8", "f4f0ff", "ffffff"),
    ("c01030", "ff3a5c", "ffb0b8"),
    ("d88a00", "ffd23a", "fff2b0"),
    ("d0107a", "ff46a8", "ffc2e4"),
]


def flutter6(flat, S, n=10):
    return [
        butterfly(
            S=S,
            fl=0.12 + 1.22 * (p / (n - 1)),
            fr=(0.12 + 1.22 * (p / (n - 1))) * 0.92,
            yaw=-0.1,
            pitch=0.62,
            roll=0,
            flat=flat,
        )
        for p in range(n)
    ]


# ======================================================================
# GRASS AND SMALL BLOOMS
# ======================================================================


def tuft(seed, S=700, n=34, tall=1.0):
    c = su = Pen(S)
    r = np.random.default_rng(seed)
    B = sorted(
        [(r.uniform(0.45, 1.0) * tall, r.normal(0.5, 0.15), r.normal(0, 0.13)) for _ in range(n)],
        key=lambda b: -b[0],
    )
    for L, x, b in B:
        x0, y0 = (x * S, S)
        x1 = x0 + b * S * L * 1.3 + (x - 0.5) * S * 0.35 * L
        y1 = S - L * S * 0.95
        w = S * r.uniform(0.008, 0.017)
        mx, my = (x0 + (x1 - x0) * 0.3, S - (S - y1) * 0.6)
        q = r.uniform(0.6, 1.25)
        g = [
            (0, np.array([0.006, 0.03, 0.012]) * q),
            (0.55, np.array([0.012, 0.075, 0.03]) * q),
            (1, np.array([0.03, 0.155, 0.065]) * q),
        ]
        c.set_gradient(g, S, y1)
        c.move_to(x0 - w, y0)
        c.curve_to(mx - w, my, mx - w * 0.6, my, x1, y1)
        c.curve_to(mx + w * 0.8, my, mx + w, my, x0 + w, y0)
        c.close_path()
        c.fill()
    a = su.img
    yy, xx = np.mgrid[0:S, 0:S] / S
    e = 0.1 * np.cos((xx - 0.5) * np.pi) + 0.03 * np.sin(xx * 23 + seed)
    return (a * (1 - sm(0.62 + e, 0.9 + e, yy))[..., None]).astype(np.float32)


def breath(sp, seed, S=700):
    """baby's breath: a loose cloud of tiny white blooms on thin stems"""
    r = np.random.default_rng(seed)
    im = np.zeros((S, S, 4), np.float32)
    c = su = Pen(S)
    P = []
    while len(P) < 46:
        a, q = (r.uniform(0, 6.28), r.random() ** 0.6)
        P.append(
            (S * (0.5 + 0.4 * q * np.cos(a)), S * (0.42 + 0.3 * q * np.sin(a)), r.uniform(0.09, 0.17) * S)
        )
    c.set_source_rgba(0.06, 0.16, 0.05, 1)
    c.set_line_width(S * 0.006)
    for x, y, s in P:
        c.move_to(S * 0.5, S * 0.98)
        c.curve_to(S * 0.5, S * 0.7, x, y + S * 0.2, x, y)
        c.stroke()
    im = su.img
    im = im.copy()
    for x, y, s in sorted(P, key=lambda p: p[1]):
        over4(im, sp[r.integers(len(sp))], x, y, s, r.uniform(0, 360))
    return im


def over4(im, sp, x, y, s, rot):
    n = int(s * 1.42) + 4
    k = s / sp.shape[0]
    f = max(1, int(1 / k / 1.5))
    sp = cv2.resize(sp, None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA)
    S = sp.shape[0]
    k = s / S
    M = cv2.getRotationMatrix2D((S / 2, S / 2), rot, k)
    M[:, 2] += n / 2 - S / 2
    L = cv2.warpAffine(sp, M, (n, n))
    x0, y0 = (int(x - n / 2), int(y - n / 2))
    X0, Y0, X1, Y1 = (max(0, x0), max(0, y0), min(im.shape[1], x0 + n), min(im.shape[0], y0 + n))
    if X1 > X0 and Y1 > Y0:
        L = L[Y0 - y0 : Y1 - y0, X0 - x0 : X1 - x0]
        a = im[Y0:Y1, X0:X1]
        a[:] = a * (1 - L[..., 3:]) + L


# ======================================================================
# PORTRAIT: turns any photo into thousands of tiny flowers
# ======================================================================


def ramp(t, stops):
    p = np.array([s[0] for s in stops])
    c = np.array([hexc(s[1]) for s in stops])
    return np.stack([np.interp(t, p, c[:, i]) for i in range(3)], -1)


SKA = [
    (0, "140728"),
    (0.12, "3a0d45"),
    (0.26, "8d1550"),
    (0.42, "e0326e"),
    (0.58, "ff7d74"),
    (0.74, "ffa873"),
    (0.88, "ffd3a6"),
    (1, "fff1d6"),
]

SKB = [
    (0, "140728"),
    (0.12, "300d4a"),
    (0.26, "7a1660"),
    (0.42, "cc3a68"),
    (0.58, "f2873c"),
    (0.74, "ffb03e"),
    (0.88, "ffc7b4"),
    (1, "fff1d6"),
]

LIP = [(0, "1c0626"), (0.15, "5a0a35"), (0.35, "b80f45"), (0.55, "f02a5c"), (0.75, "ff6f8a"), (1, "ffd0d4")]

HRA = [(0, "0c0630"), (0.25, "35107a"), (0.5, "7a2ad0"), (0.75, "c04be8"), (1, "f3a8ff")]

HRB = [(0, "08082e"), (0.25, "14247e"), (0.5, "2f55e0"), (0.75, "4f8dff"), (1, "b8dcff")]

HRC = [(0, "160428"), (0.25, "5a0f58"), (0.5, "c8246e"), (0.75, "ff5d8f"), (1, "ffc0cf")]


def heart():
    """The picture used when no photo is given."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    u, v = (x - 540) / 400, (700 - y) / 400
    f = (u * u + v * v - 1) ** 3 - u * u * v**3
    mask = (f < 0).astype(np.uint8)
    e = np.clip(cv2.distanceTransform(mask, cv2.DIST_L2, 5) / 190, 0, 1)
    g = np.clip(0.18 + 0.62 * e + 0.30 * np.exp(-(((x - 390) / 120) ** 2) - ((y - 560) / 120) ** 2), 0, 1)
    T = ramp(
        g.ravel(), [(0, "3a0a5a"), (0.3, "b0186a"), (0.55, "ff3f7e"), (0.8, "ff9a6a"), (1, "ffe2b8")]
    ).reshape(H, W, 3)
    return T.astype(np.float32), np.full((H, W), 2, np.uint8), mask, np.zeros((H, W), bool)


def from_photo(path):
    """Sorts the picture into skin, hair and everything else."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGBA")
    im.thumbnail((1400, 1400))
    a = np.asarray(im)
    rgb, al = a[..., :3].copy(), a[..., 3]
    if al.min() > 200:
        sys.exit(
            "Please remove the background from the photo first and save it as a PNG (most phones can do this)."
        )
    mask = (al > 128).astype(np.uint8)
    ys, xs = np.where(mask > 0)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    y1 = min(y1, y0 + int((x1 - x0) * 1.45))  # keep head and shoulders
    k = min(900 / (x1 - x0), 1110 / (y1 - y0))
    M = np.float32([[k, 0, 540 - k * (x0 + x1) / 2], [0, k, 1255 - k * y1]])
    T = (
        np.maximum(
            cv2.warpAffine(rgb, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(
                np.float32
            )
            / 255,
            0,
        )
        ** 1.6
    )
    mask = cv2.warpAffine(mask, M, (W, H), flags=cv2.INTER_NEAREST)
    mask[1255:] = 0
    q = cv2.cvtColor(
        cv2.GaussianBlur((T ** (1 / 1.6) * 255).astype(np.uint8), (0, 0), 3), cv2.COLOR_RGB2YCrCb
    )
    skin = (
        (q[..., 1] > 137)
        & (q[..., 1] < 182)
        & (q[..., 2] > 80)
        & (q[..., 2] < 128)
        & (q[..., 0] > 62)
        & (mask > 0)
    )
    skin = cv2.morphologyEx(
        skin.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
    )
    n, lab, st, _ = cv2.connectedComponentsWithStats(skin)
    for i in range(1, n):
        if st[i, 4] < 6000:
            skin[lab == i] = 0
    skin = skin > 0
    hsv = q[..., 0]
    zone = np.where(skin, 0, np.where(hsv < 78, 1, 2)).astype(np.uint8)
    lum = T @ np.array([0.35, 0.5, 0.15], np.float32)
    g = np.sqrt(np.maximum(cv2.GaussianBlur(lum, (0, 0), 1.2), 0))
    if skin.sum() > 4000:  # stretch the light on the face so the likeness survives the flowers
        lo, hi = np.percentile(g[skin], [1.5, 98.5])
        b1, b2 = cv2.GaussianBlur(g, (0, 0), 4), cv2.GaussianBlur(g, (0, 0), 18)
        n = np.clip((g + 0.8 * (g - b1) + 0.35 * (b1 - b2) - lo) / (hi - lo), 0, 1)
        n = 0.07 + 0.85 * n**0.95
        T[skin] = (T / (lum[..., None] + 1e-4) * (n**2)[..., None])[skin]
    hair = zone == 1  # hair keeps its strands but is lifted into colour
    st = g - cv2.GaussianBlur(g, (0, 0), 9)
    dt = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    T[hair] = (np.clip(0.24 + 0.7 * g + 2.0 * st + 0.20 * np.exp(-dt / 45), 0.05, 0.8) ** 2)[hair][:, None]
    oth = zone == 2
    c = lum[..., None]
    T[oth] = (np.maximum(c + (T - c) * 1.3, 0) * 1.35 + 0.01)[oth]
    return T.astype(np.float32), zone, mask, skin


def portrait(A):
    """Cuts the picture into thousands of tiny flowers and decides where the crown sits."""
    T, zone, mask, skin = from_photo(OPT.photo) if OPT.photo else heart()
    G = np.sqrt(np.maximum(T @ np.array([0.35, 0.5, 0.15], np.float32), 0))
    det = np.abs(G - cv2.GaussianBlur(G, (0, 0), 7))
    det = cv2.GaussianBlur(
        cv2.dilate(cv2.GaussianBlur(det.astype(np.float32), (0, 0), 1.5), np.ones((5, 5))), (0, 0), 2
    )
    sp = np.where(
        skin, np.clip(5.2 - det * 45, 1.9, 5.2), np.where(zone == 1, 7.2, np.clip(6.4 - det * 14, 4.2, 6.4))
    )
    sp = cv2.GaussianBlur(sp.astype(np.float32), (0, 0), 1.2)
    m = np.clip((cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 10) - 0.10) * 1.35, 0, 1)
    m = m * (1 - sm(1150, 1262, np.arange(H)[:, None] + 26 * noise(H, W, 50, 6))) if OPT.photo else m
    m = np.where(m > 0.93, 1, 0.05 * m**2).astype(np.float32)
    r = np.random.default_rng(1)
    big = lambda a: cv2.resize(a, (W * 2, H * 2), interpolation=cv2.INTER_LINEAR)
    P = (
        np.array(
            place(
                r.permutation(H * W * 4),
                big(sp) * 2,
                (big(m) > r.random((H * 2, W * 2))).astype(np.uint8),
                H * 2,
                W * 2,
            ),
            np.float32,
        )
        / 2
    )
    xi, yi, n = P[:, 0].astype(int), P[:, 1].astype(int), len(P)
    j, pick, e1, e2 = r.normal(0, 1, n), r.random(n), r.normal(0, 0.55, n), r.normal(0, 0.5, n)
    t, z = cv2.GaussianBlur(T, (0, 0), 1.0)[yi, xi], zone[yi, xi]
    L, C = np.sqrt(np.maximum(t @ np.array([0.35, 0.5, 0.15], np.float32), 0)), t.copy()
    q = np.clip(L + j * 0.06 * np.clip((sp[yi, xi] - 1.6) / 3.4, 0.25, 1), 0, 1)
    k = z == 0
    C[k] = (np.where(pick[:, None] < 0.56, ramp(q, SKA), ramp(q, SKB)) * 0.90 + t * 0.16)[k]
    h, a, b = np.clip(L + j * 0.1, 0, 1), noise(H, W, 110, 5)[yi, xi] + e1, noise(H, W, 150, 9)[yi, xi] + e2
    hc = np.where(
        (a > 0.55)[:, None], ramp(h, HRB), np.where((b > 0.75)[:, None], ramp(h, HRC), ramp(h, HRA))
    )
    C[z == 1] = hc[z == 1]
    C[z == 2] = (t * (1 + j * 0.1)[:, None])[z == 2]
    u = cv2.GaussianBlur((m > 0.9).astype(np.float32), (0, 0), 7)[..., None]
    under = np.dstack([T * np.where(zone == 1, 0.25, 0.55)[..., None] * u, u * 0.85]).astype(np.float32)
    A["Q"] = dict(
        P=P,
        C=np.maximum(C, 0).astype(np.float32),
        R=sp[yi, xi] * 0.92 * r.uniform(0.85, 1.2, n),
        K=r.integers(0, 6, n),
        A=r.uniform(0, 6.28, n),
        rnd=r.random(n),
        pick=pick,
        U=under,
    )
    # the crown follows the top of the head
    cols = np.where(mask[:900].any(0))[0]
    top = np.argmax(mask, 0)
    peak = int(cols[np.argmin(top[cols])])
    A["crown"] = []
    if OPT.photo and not OPT.no_crown:
        y0 = top[peak]
        band = [x for x in cols if top[x] < y0 + 190 and abs(x - peak) < 330]
        for x, kd in zip(
            np.linspace(min(band) + 20, max(band) - 20, 6),
            ("cosmos", "lily", "fmn", "daisy", "rose", "tulip"),
        ):
            A["crown"].append((x / 1.5, (top[int(x)] + 34) / 1.5, kd, 158))
    A["perch"] = (
        np.array([float(peak), float(top[peak]) - (45 if A["crown"] else 10)])
        if OPT.photo
        else np.array([540.0, 590.0])
    )
    print("portrait made of", n, "tiny flowers", flush=True)


# ======================================================================
# FINISHING: glow, film colour, golden butterfly
# ======================================================================


def bloomS(img, amt, sig, thr):
    h, w = img.shape[:2]
    f = max(1, int(round(2 * SCL)))
    f = max(f, 2)
    q = np.maximum(cv2.resize(img, (w // f, h // f), interpolation=cv2.INTER_AREA) - thr, 0)
    acc = 0
    for a, s_ in zip(amt, sig):
        acc = acc + a * cv2.GaussianBlur(q, (0, 0), max(s_ * SCL / f, 0.5)) * (
            np.array([1.06, 0.98, 0.95], np.float32) if s_ > 30 else 1
        )
    return cv2.add(
        img.astype(np.float32), cv2.resize(acc.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    )


def curve(pts):
    from scipy.interpolate import PchipInterpolator as Pc

    x = np.linspace(0, 1.6, 1601)
    return Pc([p[0] for p in pts], [p[1] for p in pts], extrapolate=True)(np.minimum(x, pts[-1][0])).astype(
        np.float32
    )


GR = np.stack(
    [
        curve([(0, 0.016), (0.1, 0.092), (0.3, 0.33), (0.55, 0.625), (0.85, 0.865), (1.6, 1.0)]),
        curve([(0, 0.013), (0.1, 0.084), (0.3, 0.3), (0.55, 0.58), (0.85, 0.825), (1.6, 0.985)]),
        curve([(0, 0.036), (0.1, 0.122), (0.3, 0.328), (0.55, 0.56), (0.85, 0.78), (1.6, 0.945)]),
    ]
)

NS = [np.random.default_rng(90 + q).random((512, 512)).astype(np.float32) for q in range(6)]


@njit(cache=True, fastmath=True)
def grade(img, GR, vig, noise_, fade, out):
    H, W = img.shape[:2]
    nn = noise_.shape[0]
    for y in range(H):
        v = (y / H - 0.5) * 1.0
        for x in range(W):
            h = (x / W - 0.5) * 0.72
            vg = 1 - vig * min(1.0, (v * v + h * h) * 2.1) ** 1.3
            r = img[y, x, 0] * vg
            g = img[y, x, 1] * vg
            b = img[y, x, 2] * vg
            l = 0.3 * r + 0.56 * g + 0.14 * b
            sat = 1.1 - 0.16 * min(1.0, max(0.0, l - 0.55))
            r = l + (r - l) * sat
            g = l + (g - l) * sat
            b = l + (b - l) * sat
            n = noise_[y % nn, (x + y // nn * 37) % nn]
            gr = (n - 0.5) * (2.6 if l < 0.5 else 1.8)
            for c in range(3):
                q = r if c == 0 else g if c == 1 else b
                q = min(max(q, 0.0), 1.599) * 1000
                i = int(q)
                f = q - i
                z = (GR[c, i] * (1 - f) + GR[c, i + 1] * f) * fade * 255 + gr * fade + 0.5 * n + 0.25
                out[y, x, c] = 0 if z < 0 else 255 if z > 255 else int(z)


def dust(A, img, fn, t, t0, t1, seed=5, n=54, life=1.9, sp=14):
    r = np.random.default_rng(seed)
    o = r.normal(0, sp, (n, 2))
    v = r.uniform(0.5, 1.0, n)
    for q in range(n):
        T = life * v[q]
        k = math.floor((t + q * 0.137) / T)
        born = k * T - q * 0.137
        age = t - born
        if born < t0 or born > t1:
            continue
        p = fn(born)
        a = 1 - age / T
        glow(
            img,
            p[0] + o[q, 0] * (1 + age),
            p[1] + o[q, 1] * (1 + age) + 26 * age * age,
            2.6,
            np.array([1.1, 0.68, 0.24]) * a * (0.55 + 0.45 * np.sin(t * 17 + q)),
        )


def goldfly(A, img, x, y, size, rot, t, rate=3.6, al=1.0, rest=False):
    ph = 0.5 - 0.5 * np.cos(t * 2 * np.pi * (rate if not rest else 0.5))
    ph = ph if not rest else 0.22 + 0.38 * ph
    X_, Y_, S_ = (x * SCL, (y + size * 0.1) * SCL, size * 0.3 * SCL)
    n = int(S_ * 2.6)
    x0, y0, x1, y1 = (max(0, int(X_) - n), max(0, int(Y_) - n), min(FW, int(X_) + n), min(FH, int(Y_) + n))
    if x1 > x0 and y1 > y0:
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        img[y0:y1, x0:x1] *= (1 - 0.62 * al * np.exp(-((xx - X_) ** 2 + (yy - Y_) ** 2) / (2 * S_ * S_)))[
            ..., None
        ]
    glow(img, x, y, size * 0.42, np.array([0.24, 0.11, 0.02]) * al)
    draw(img, A["gold"], [x], [y], [size], R=[rot], ID=[int(round(ph * 11))], G=1.45, AL=[al])


CFX = 1050.0
IA = 4.6
KN6 = [k[0] for k in K6] + ["tiny"]
TA = np.array([0.45, 0.72, 0.98, 1.25, 1.5])


# ======================================================================
# CAMERA: one smooth flight that ends where it begins
# ======================================================================


def lem6(th):
    d = 1 + np.sin(th) ** 2
    return (IA * np.cos(th) / d, IA * 1.28 * np.sin(th) * np.cos(th) / d)


def spiral(t):
    u = np.clip(t / 4.7, 0, 1)
    yaw = -1.72 * pi * (1 - u) ** 1.35
    h = 1.25 + 19.5 * (1 - u) ** 1.75
    r = 5.2 * np.sin(pi * min(1, 0.18 + 0.82 * u) * 0.5) + 0.8
    pit = 0.2 + 1.1 * (1 - u) ** 0.95
    return (-r * np.sin(yaw) * (1 - 0.0 * u), h, -25.5 - r * np.cos(yaw) + 5.8 * u**2.2, pit, yaw)


KEY = [(t,) + tuple(spiral(t)) for t in np.linspace(0, 4.4, 12)] + [
    (5.4, -0.35, 1.12, -22.6, 0.17, 0.16),
    (6.5, 0.55, 1.1, -19.4, 0.16, -0.1),
    (7.6, -0.45, 1.1, -16.1, 0.16, 0.13),
    (8.7, 0.4, 1.16, -12.9, 0.17, -0.06),
    (9.7, 0.1, 2.6, -10.6, 0.36, -0.02),
    (11.2, 0, 11.6, -7.0, 1.02, 0),
    (12.6, 0, 14.4, -2.7, 1.33, 0.1),
    (13.9, 0, 13.4, -3.2, 1.27, 0.05),
    (15.4, 0, 3.4, -8.6, 0.42, 0),
    (16.7, 0, 1.55, -10.4, 0.05, 0),
    (18.4, 0, 1.52, -10.9, -0.27, 0),
    (20.5, 0, 1.52, -11.1, -0.37, 0),
    (26.0, 0, 1.52, -11.4, -0.385, 0),
    (32.6, 0, 1.55, -11.7, -0.385, 0),
    (34.0, 0, 3.4, -13.6, -0.18, 0.1),
    (36.0, 0, 12.5, -20.0, 0.62, 0.2 * pi),
]

e_ = spiral(0.0)

KEY += [(38.0,) + (e_[0], e_[1], e_[2], e_[3], e_[4] + 2 * pi)]

KA = np.array(KEY)

_T = KA[:, 0]

_v0 = (np.array(spiral(0.02)) - np.array(spiral(0.0))) / 0.02

CS = PchipInterpolator(_T, KA[:, 1:])


def _sm(t, w=0.3, n=9):
    o = 0
    W_ = 0
    for q in np.linspace(-2, 2, n):
        s = t + q * w
        g = math.exp(-q * q / 2)
        a = np.zeros(5)
        if s < 0:
            s += DUR
            a[4] = -2 * pi
        elif s > DUR:
            s -= DUR
            a[4] = 2 * pi
        o = o + g * (CS(s) + a)
        W_ += g
    return o / W_


def cam6(t):
    p = _sm(t)
    p[0] += 0.04 * np.sin(t * 2 * pi * 5 / DUR)
    p[1] += 0.025 * np.sin(t * 2 * pi * 7 / DUR)
    return p


def pj(c, X, Y, Z):
    dx, dy, dz = (X - c[0], Y - c[1], Z - c[2])
    cy, sy = (math.cos(c[4]), math.sin(c[4]))
    a = dx * cy - dz * sy
    f = dx * sy + dz * cy
    cp, sp = (math.cos(c[3]), math.sin(c[3]))
    zf = f * cp - dy * sp
    up = dy * cp + f * sp
    zz = np.maximum(zf, 0.001)
    return (540 + CFX * a / zz, 864 - CFX * up / zz, zf)


def hor(c):
    return 864 - CFX * math.tan(c[3])


CF0 = np.array(CS(26.0))

DF = 9.0

ZP = 0.86

OC = np.array([540.0, 742.0])

OS = np.array([534.0, 676.0])


def unproj(X, Y, D):
    a = (X - 540) * D / CFX
    up = (864 - Y) * D / CFX
    cp, sp = (math.cos(CF0[3]), math.sin(CF0[3]))
    return np.stack([CF0[0] + a, CF0[1] + up * cp - D * sp + 0 * a, CF0[2] + D * cp + up * sp], -1)


def facew(q, D=DF):
    s = (np.asarray(q, float) - OC) * ZP + OS
    return unproj(s[..., 0], s[..., 1], D)


FC = facew(np.array([600.0, 740.0]))


# ======================================================================
# THE GOLDEN BUTTERFLY'S ROUTE
# ======================================================================

HIT = [
    ("rose", -0.62, -20.55, 5.55),
    ("lily", 0.62, -17.6, 6.55),
    ("fmn", -0.52, -14.5, 7.55),
    ("cosmos", 0.45, -11.3, 8.55),
]

_g = [
    (0, 0.2, 16.8, -24.6),
    (1.2, 0.9, 11.0, -23.6),
    (2.4, -0.6, 6.2, -23.9),
    (3.5, 0.3, 2.6, -23.6),
    (4.6, 0.45, 1.5, -22.6),
]

for i, (k, x, z, t) in enumerate(HIT):
    _g += [(t, x + 0.03, 0.93, z - 0.12)] + (
        [(t + 0.5, (x + HIT[i + 1][1]) / 2, 1.32, (z + HIT[i + 1][2]) / 2)] if i < 3 else []
    )

_g += [(9.5, 0.2, 1.8, -8.2), (10.5, 0.35, 1.5, -3.0)]

TI0, TI1 = (11.0, 13.5)

for q in np.linspace(0, 1, 15):
    x, z = lem6(1.5 * pi + 2 * pi * q)
    _g.append((TI0 + (TI1 - TI0) * q, x, 1.0, z))

_g += [(14.3, -0.6, 2.0, -1.4), (15.4, 0.5, 2.2, -3.2), (16.6, 0.9, 2.7, -3.6)]

_g = np.array(_g)

GB = CubicSpline(_g[:, 0], _g[:, 1:])


# ======================================================================
# THE GARDEN
# ======================================================================


def ns(seed, s):
    from scipy.ndimage import map_coordinates

    a = np.random.default_rng(seed).random((64, 64))
    return lambda x, z: map_coordinates(
        a, [np.asarray(z) / s % 64, np.asarray(x) / s % 64], order=3, mode="grid-wrap"
    )


def world6():
    r = np.random.default_rng(31)
    n1, n2 = (ns(3, 3.1), ns(8, 1.25))
    N = 80000
    x = r.uniform(-34, 34, N)
    z = r.uniform(-52, 40, N)
    m = (
        n1(x, z) * 0.62
        + n2(x, z) * 0.38
        + 0.085 * np.exp(-(((z + 7.2) / 3.0) ** 4)) * np.exp(-((x / 6.5) ** 4))
    )
    far = np.maximum(np.abs(x) - 16, 0) / 18
    rt = np.array([[q[1], q[2]] for q in HIT])
    keep = m > 0.415 - 0.02 * far
    x, z, m = (x[keep], z[keep], m[keep])
    mound = np.clip((m - 0.415) / 0.24, 0, 1)
    s = np.clip(r.lognormal(-0.8, 0.3, len(x)), 0.24, 0.74) * (0.82 + 0.3 * mound)
    kn = [ns(40 + i, 2.6) for i in range(7)]
    w = np.stack([kn[i](x, z) * [1.0, 0.82, 1.0, 1.02, 1.0, 1.02, 0.86][i] for i in range(7)], 1) + r.gumbel(
        0, 0.24, (len(x), 7)
    )
    k = w.argmax(1)
    s = np.where(k == 1, s * 1.05, np.where(k == 6, s * 1.0, s))
    cell = {}
    ok = np.zeros(len(x), bool)
    for i in np.argsort(-s):
        cx, cz = (int(math.floor(x[i])), int(math.floor(z[i])))
        a, b, c = (x[i], z[i], s[i])
        good = True
        if any(
            (
                (a - h[1]) ** 2 + (b - h[2]) ** 2 < 0.44**2 or (abs(a - h[1]) < 0.34 and 0 < h[2] - b < 0.75)
                for h in HIT
            )
        ):
            continue
        for p in range(cx - 1, cx + 2):
            for q in range(cz - 1, cz + 2):
                for u, v, d in cell.get((p, q), ()):
                    if (a - u) ** 2 + (b - v) ** 2 < ((c + d) * 0.37) ** 2:
                        good = False
                        break
                if not good:
                    break
            if not good:
                break
        if good:
            ok[i] = True
            cell.setdefault((cx, cz), []).append((a, b, c))
    x, z, s, k, mound = (x[ok], z[ok], s[ok], k[ok], mound[ok])
    n = len(x)
    h = 0.2 + 0.5 * mound + r.uniform(-0.1, 0.13, n)
    h = np.maximum(h, 0.16)
    th = np.linspace(0, 2 * pi, 196, endpoint=False)
    lx, lz = lem6(th)
    dl = np.full(n, 99.0)
    for a, b in zip(lx, lz):
        dl = np.minimum(dl, np.hypot(x - a, z - b))
    L = []
    for t in th:
        a, b = lem6(t)
        for o in (-0.36, -0.12, 0.12, 0.36):
            L.append(
                (
                    a + o * 0.9 * np.cos(t * 2 + 1) + r.normal(0, 0.05),
                    b + o + r.normal(0, 0.05),
                    r.uniform(0.34, 0.52),
                    1 if r.random() < 0.74 else 6,
                    r.uniform(0.44, 0.6),
                    t,
                )
            )
    L = np.array(L)
    X = np.r_[x, L[:, 0]]
    Z = np.r_[z, L[:, 1]]
    S = np.r_[s, L[:, 2]]
    K = np.r_[k, L[:, 3]].astype(int)
    Hh = np.r_[h, L[:, 4]]
    TH = np.r_[np.full(n, -1.0), L[:, 5]]
    n = len(X)
    ab = np.r_[dl, np.zeros(len(L))]
    rr = r.random(n)
    g = np.stack([r.uniform(-8, 8, 15000), r.uniform(-8, 8, 15000)], 1)
    b = 300
    bz = np.r_[r.uniform(-30, -8, 150), r.uniform(-9, 9, 150)]
    bf = dict(
        x=r.uniform(-7, 7, b),
        y=1.15 + 2.6 * r.random(b) ** 1.3,
        z=bz,
        a=r.uniform(0.5, 1.6, (b, 3)),
        f=r.uniform(0.35, 0.9, (b, 3)),
        p=r.uniform(0, 6.28, (b, 3)),
        c=r.choice([0, 0, 1, 1, 2, 2, 3, 4, 5, 6], b),
        s=r.uniform(0.3, 0.55, b),
        fr=r.uniform(2.6, 4.4, b),
        q=r.random(b),
    )
    return dict(
        x=X,
        z=Z,
        s=S,
        k=K,
        h=Hh,
        th=TH,
        near=ab,
        rn=rr,
        r2=r.random(n),
        mound=np.r_[mound, np.ones(len(L))],
        rot=r.uniform(-0.35, 0.35, n),
        flip=r.integers(0, 2, n),
        g=g,
        gs=r.uniform(0.34, 0.66, 15000),
        gi=r.integers(0, 5, 15000),
        gp=r.uniform(0, 6.28, 15000),
        bf=bf,
        tree=r.random(8000),
        st=r.random((900, 4)),
        pt=r.random((170, 7)),
    )


gust = lambda x, z, t: np.clip(
    0.5 + 0.5 * np.sin(0.62 * x + 0.3 * z - 2.05 * t) * np.cos(0.21 * x - 0.17 * z - 0.55 * t + 1.3), 0, 1
)

FLK = lambda t, s: 0.84 + 0.2 * np.sin(t * (3.1 + 3.4 * s) + s * 50)

T0 = 15.1


def lift_t(x, z):
    return T0 + 0.115 * np.hypot(x - 0.3, (z + 2.6) * 0.85)


def bg6(A, c, t, img):
    hy = hor(c)
    y = np.arange(FH)[:, None, None] / SCL
    hp = int(hy * SCL)
    if hp > 0:
        S = A["sky6"]
        h = min(hp, FH)
        u = ((np.arange(FW) / SCL + CFX * c[4]) * SCL).astype(int) % S.shape[1]
        y0 = S.shape[0] - hp
        rows = np.clip(np.arange(h) + y0, 0, S.shape[0] - 1)
        img[:h] = S[rows][:, u]
        q = 6
        hq, wq = (FH // q + 1, FW // q + 1)
        k = q / SCL
        yy, xx = np.mgrid[0:hq, 0:wq].astype(np.float32) * k
        mx = 905 - CFX * np.tan(np.clip((c[4] + pi) % (2 * pi) - pi, -1.2, 1.2))
        my = hy - 1065
        d = np.hypot(xx - mx, yy - my)
        C = A["cloud"]
        ch, cw = C.shape
        el = np.clip((hy - yy) / 1500, 0, 1)
        X_ = xx + CFX * c[4]
        cl = lambda a, b, v, o: cv2.remap(
            C,
            ((X_ * a + v * t + o) % (cw - 2)).astype(np.float32),
            (((yy - hy) * b + o * 0.7) % (ch - 2)).astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_WRAP,
        )
        cc = (
            np.clip(cl(0.42, 0.95, 6, 40) * 0.65 + cl(0.9, 2.1, 10, 300) * 0.35 - 0.47, 0, 1)
            * 2.5
            * (0.35 + 0.65 * np.exp(-(((el - 0.33) / 0.3) ** 2)))
        )
        cc = np.clip(cc, 0, 0.58)
        lit = (
            np.exp(-d / 330)[..., None] * np.array([0.52, 0.52, 0.68], np.float32)
            + np.array([0.062, 0.056, 0.15], np.float32)
            + np.exp(-el / 0.13)[..., None] * np.array([0.15, 0.06, 0.12], np.float32)
        )
        halo = np.exp(-d / 125)[..., None] * np.array([0.42, 0.45, 0.58], np.float32) + np.exp(-d / 420)[
            ..., None
        ] * np.array([0.085, 0.085, 0.18], np.float32)
        up = lambda z_: cv2.resize(z_.astype(np.float32), (FW, FH))[:h]
        a = up(cc)[..., None]
        img[:h] = img[:h] * (1 - a) + up(lit * cc[..., None]) + up(halo)
        X, Y, R = (mx * SCL, my * SCL, 54 * SCL)
        n = int(R) + 3
        ax, bx, ay, by = (max(0, int(X) - n), min(FW, int(X) + n), max(0, int(Y) - n), min(h, int(Y) + n))
        if bx > ax and by > ay:
            yy, xx = np.mgrid[ay:by, ax:bx].astype(np.float32)
            a_ = np.clip(R - np.hypot(xx - X, yy - Y), 0, 1)[..., None]
            img[ay:by, ax:bx] = img[ay:by, ax:bx] * (1 - a_) + a_ * np.array([1.18, 1.14, 1.05], np.float32)
    if hp < FH:
        up_ = (864 - y) / CFX
        cp, sp = (math.cos(c[3]), math.sin(c[3]))
        wy = np.minimum(up_ * cp - sp, -0.0001)
        ds = c[1] * (up_ * sp + cp) / -wy
        hz = 1 - np.exp(-np.maximum(ds - 20 - 1.3 * c[1], 0) / 40)
        g = np.array([0.007, 0.034, 0.014]) * (1 - hz) + np.array([0.07, 0.04, 0.095]) * hz
        i = max(hp, 0)
        img[i:] = np.repeat(g, FW, 1)[i:]
    if -60 < hy < 2000:
        xs = np.arange(FW) / SCL + CFX * c[4]
        T = A["tree"]
        n1 = lambda s, o: np.interp((xs / s + o) % 7999, np.arange(8000), T)
        hg = 18 + 30 * n1(95, 40) + 15 * n1(31, 300) + 7 * n1(9, 900)
        a = (
            np.clip((y[..., 0] - (hy - hg[None, :])) * SCL * 0.8, 0, 1)
            * np.clip((hy + 34 - y[..., 0]) / 34, 0, 1) ** 0.8
        )
        a = a[..., None] * 0.92
        img[:] = (
            img * (1 - a)
            + np.array([0.012, 0.013, 0.04]) * a
            + np.exp(-(((y - hy - 8) / 42) ** 2)) * np.array([0.055, 0.036, 0.08])
        )
    return hy


def flowers6(A, Wd, t, c, img):
    x, z, s, k, h = (Wd["x"], Wd["z"], Wd["s"], Wd["k"], Wd["h"])
    th = Wd["th"]
    isI = th >= 0
    t_ = t if t < 34.5 else t - DUR
    end = ss(33.2, 35.4, t)
    gu = gust(x, z, t)
    lean = 0.05 + 0.2 * gu**1.6 + 0.03 * np.sin(t * 2.7 + x * 3 + z)
    ti = TI0 + (th - 1.5 * pi) % (2 * pi) / (2 * pi) * (TI1 - TI0)
    bl = np.clip((t - ti + 0.05) / 0.55, 0, 1)
    bl = np.where(isI, bl, 0)
    pop = 1 + 2.2 * (bl - 1) ** 3 + 1.2 * (bl - 1) ** 2
    pop = np.where(bl > 0, pop, 0)
    c0 = np.zeros(len(x))
    q = (Wd["near"] < 0.62) & ~isI
    if t > TI0 - 0.3 and t < 36:
        if "nti" not in Wd:
            I = np.where(isI)[0]
            J = np.where(q)[0]
            Wd["nti"] = np.array([ti[I[np.argmin((x[I] - x[j]) ** 2 + (z[I] - z[j]) ** 2)]] for j in J])
        c0[q] = np.clip((t - Wd["nti"] + 0.25) / 0.5, 0, 1)
    back = ss(33.4, 35.6, t)
    size = np.where(isI, s * pop * (1 - back), s * (1 - c0 * (1 - back)))
    lt = lift_t(x, z) + 0.5 * Wd["r2"]
    go = (Wd["rn"] < np.where(isI, 0.94, np.where((z > -10.6) & (z < -4.8), 0.34, 0.52))) & (
        np.hypot(x, z + 3) < 15
    )
    u = np.where(go, np.maximum(t - lt, 0), 0) if t < 34 else 0 * x
    ga = np.clip(u / 1.5, 0, 1)
    up = 0.35 * u + 1.15 * u**2.0
    sw = 0.55 * u**1.5
    cx, cz = (FC[0], FC[2])
    ax, az = (x - cx, z - cz)
    ca, sa = (np.cos(sw * 0.55), np.sin(sw * 0.55))
    wx = cx + (ax * ca - az * sa) * (1 - 0.1 * np.minimum(u, 3))
    wz = cz + (ax * sa + az * ca) * (1 - 0.1 * np.minimum(u, 3))
    size = size * np.clip(1.25 - u / 2.3, 0, 1) * (u < 2.8)
    if t >= 33.4:
        g_ = np.clip((t - 33.6 - 1.2 * Wd["r2"]) / 1.0, 0, 1)
        size = np.where(go, size * 0 + s * np.where(isI, 0, 1) * g_ * (2 - g_), size)
    X, Y, D = pj(c, wx + h * lean, h * (1 - 0.35 * lean**2) + up, wz)
    cd = np.maximum(D, 0.2)
    ok = (
        (D > 0.2)
        & (size > 0.02)
        & (X > -320 - 320 / cd)
        & (X < 1400 + 320 / cd)
        & (Y > -300 - 300 / cd)
        & (Y < 2250 + 300 / cd)
    )
    nf = np.clip((D - 0.25) / 0.45, 0, 1)
    S = CFX * size * 1.18 / cd
    ok &= S > 2.2
    lit = np.clip(0.62 + 0.38 * Wd["mound"] + 0.25 * (Wd["r2"] - 0.5), 0, 1)
    shade = np.clip(0.22 * np.exp(-(((z + 7.5) / 3) ** 4)) + 0.3 + 1.05 * (h - 0.16) / 0.55, 0.3, 1.0)
    gain = shade * FLK(t, Wd["r2"]) * (0.8 + 0.3 * Wd["r2"])
    for kd, hx, hz_, ht in HIT:
        r = np.hypot(x - hx, z - hz_)
        dt = t - ht
        if 0 < dt < 3:
            gain = gain + 0.45 * np.exp(-(((r - 3.6 * dt) / 0.55) ** 2)) * math.exp(-dt * 0.9)
    dt = t - T0 + 0.3
    if 0 < dt < 3:
        r = np.hypot(x - 0.3, z + 2.6)
        gain = gain + 0.7 * np.exp(-(((r - 7 * dt) / 1.0) ** 2)) * math.exp(-dt * 0.5)
    gain = (
        gain * np.where(k == 1, 0.8 + 0.1 * np.clip((D - 1.5) / 4, 0, 1), 1.0) * np.where(k == 0, 0.94, 1.0)
    )
    gain = np.where(
        isI,
        0.72 + 0.1 * np.sin(t * 3 + th * 4) + 0.5 * np.exp(-np.maximum(t - ti, 0) / 0.35) * (t > ti),
        gain,
    )
    calm = ss(17.5, 20.5, t) * (1 - ss(33, 34.6, t))
    gain = gain * (1 - 0.3 * calm)
    el = np.arctan2(c[1] - h - up, np.hypot(x - c[0], z - c[2]))
    vt = np.clip(el + 0.48 + 0.25 * np.minimum(u, 1), TA[0], TA[-1] - 0.001)
    vi = np.clip(np.searchsorted(TA, vt) - 1, 0, 3)
    vw = np.clip(((vt - TA[vi]) / (TA[vi + 1] - TA[vi]) - 0.5) * 3 + 0.5, 0, 1)
    fog = np.exp(-np.maximum(D - 9 - 1.4 * c[1], 0) / 34)
    g = Wd["g"]
    lawn = c[1] < 7.5
    if lawn:
        fx, fz = (c[0] + 5.5 * math.sin(c[4]), c[2] + 5.5 * math.cos(c[4]))
        gx = fx + (g[:, 0] - fx + 8) % 16 - 8
        gz = fz + (g[:, 1] - fz + 8) % 16 - 8
        gh = gust(gx, gz, t)
        GX, GY, GD = pj(c, gx, 0 * gx, gz)
        gs = CFX * Wd["gs"] * 1.2 / np.maximum(GD, 0.3) * (0.35 + 0.65 * math.cos(c[3]))
        edge = np.clip((8 - np.maximum(np.abs(gx - fx), np.abs(gz - fz))) / 1.6, 0, 1) * np.clip(
            (7.5 - c[1]) / 3, 0, 1
        )
        gok = (GD > 0.45) & (GX > -260) & (GX < 1340) & (GY > -100) & (GY < 2600) & (gs > 5) & (edge > 0)
        sway = 0.06 + 0.34 * gh**1.5 + 0.05 * np.sin(t * 2.3 + Wd["gp"] + gx)
    hero = []
    for i, (kd, hx, hz_, ht) in enumerate(HIT):
        gg = float(gust(hx, hz_, t))
        le = 0.05 + 0.1 * gg
        dt = t - ht
        dip = 0.09 * math.exp(-max(dt, 0) * 3) * math.sin(min(max(dt, 0) * 9, 30)) if dt > 0 else 0
        hh = 0.62 - dip
        hero.append((pj(c, np.array([hx + hh * le]), np.array([hh]), np.array([hz_])), i, le, dt))
    cuts = [float(q[0][2][0]) for q in hero if q[0][2][0] > 0.2]
    ed = sorted(set([1000000000.0] + list(np.geomspace(90, 0.2, 34)) + cuts + [0.0]), reverse=True)
    order = np.where(ok)[0]
    order = order[np.argsort(-D[order])]
    Do = -D[order]
    if lawn:
        go_ = np.where(gok)[0]
        go_ = go_[np.argsort(-GD[go_])]
        Go = -GD[go_]
    for hi, lo in zip(ed[:-1], ed[1:]):
        if lawn:
            i = go_[np.searchsorted(Go, -hi, "left") : np.searchsorted(Go, -lo, "left")]
            if len(i):
                draw(
                    img,
                    A["tuft"],
                    GX[i] + np.sin(sway[i]) * gs[i] * 0.36,
                    GY[i] - gs[i] * 0.36 * np.cos(sway[i]),
                    gs[i],
                    R=sway[i],
                    ID=Wd["gi"][i],
                    G=(0.55 + 0.45 * np.exp(-GD[i] / 9))[:, None] * np.array([1.0, 1.12, 0.95]),
                    AL=edge[i] * np.clip((gs[i] - 5) / 8, 0, 1),
                )
        i = order[np.searchsorted(Do, -hi, "left") : np.searchsorted(Do, -lo, "left")]
        if len(i):
            J = np.repeat(i, 2)
            ww = np.stack([1 - np.clip(vw[i] * 2 - 1, 0, 1), np.clip(vw[i] * 2, 0, 1)], 1).ravel()
            draw(
                img,
                A["fl6"],
                X[J],
                Y[J],
                S[J],
                R=np.repeat(Wd["rot"][i] + lean[i] * 0.6 + u[i] * (Wd["r2"][i] - 0.5) * 2.2, 2),
                FL=np.repeat(Wd["flip"][i], 2),
                ID=np.stack([k[i] * 5 + vi[i], k[i] * 5 + vi[i] + 1], 1).ravel(),
                K=np.repeat(lit[i], 2),
                G=(gain * fog)[J],
                AL=ww * nf[J],
            )
        for (hX, hY, hD), n, le, dt in hero:
            d = float(hD[0])
            if d > 0.2 and abs(d - lo) < 1e-06:
                sz = CFX * 1.3 / d
                e = math.atan2(c[1] - 0.6, math.hypot(HIT[n][1] - c[0], HIT[n][2] - c[2]))
                v = min(max(e + 0.5, TA[0]), TA[-1] - 0.001)
                j = min(3, int(np.searchsorted(TA, v) - 1))
                w = float(np.clip(((v - TA[j]) / (TA[j + 1] - TA[j]) - 0.5) * 3 + 0.5, 0, 1))
                fl = 1 + 0.22 * math.exp(-max(dt, 0) / 0.6) * min(1, dt * 5) if dt > 0 else 1.0
                nh = float(np.clip((d - 0.25) / 0.4, 0, 1))
                ki = KN6.index(HIT[n][0]) * 5
                if d < 14:
                    draw(
                        img,
                        A["fl6"] if SCL < 0.8 else A["hero6"],
                        np.repeat(hX, 2),
                        np.repeat(hY, 2),
                        [sz] * 2,
                        R=[le * 0.6] * 2,
                        ID=[ki + j, ki + j + 1],
                        K=1,
                        G=0.98 * fl,
                        AL=[nh * (1 - np.clip(2 * w - 1, 0, 1)), nh * np.clip(2 * w, 0, 1)],
                    )
                if dt > 0 and d < 10:
                    glow(
                        img,
                        float(hX[0]),
                        float(hY[0]),
                        min(sz * 0.45, 420),
                        nh
                        * np.array(
                            [(0.4, 0.22, 0.05), (0.36, 0.1, 0.2), (0.06, 0.16, 0.42), (0.28, 0.08, 0.38)][n]
                        )
                        * math.exp(-dt / 0.7)
                        * 0.55
                        * min(1, dt * 5),
                    )
    st = Wd["st"]
    if c[1] < 9:
        sx = c[0] + (st[:, 0] * 14 - c[0] + 7) % 14 - 7
        sz_ = c[2] + 4 + (st[:, 1] * 14 - c[2] - 4 + 7) % 14 - 7
        PX, PY, PD = pj(c, sx, 0.25 + 1.3 * st[:, 2] ** 1.5, sz_)
        tw = np.clip(np.sin(t * (2 + 4 * st[:, 3]) + st[:, 2] * 40), 0, 1) ** 3
        for i in np.where((PD > 0.8) & (tw > 0.1) & (PX > 0) & (PX < 1080) & (PY > 0) & (PY < 1920))[0][:130]:
            glow(img, PX[i], PY[i], max(1.5, CFX * 0.0055 / PD[i]), np.array([1.1, 0.9, 0.55]) * tw[i])


# ======================================================================
# NEON BUTTERFLIES
# ======================================================================


def flap(t, f, q):
    return np.round((0.5 - 0.5 * np.cos(t * 2 * pi * f + q * 30)) * 9).astype(int)


def roam(Wd, t):
    b = Wd["bf"]
    w = lambda i: b["a"][:, i] * np.sin(t * b["f"][:, i] * 1.7 + b["p"][:, i])
    return (b["x"] + 1.3 * w(0), b["y"] + 0.35 * w(1), b["z"] + 1.3 * w(2))


def orbit(A, t):
    """a wide wreath of wings circles the picture, crossed by two slanted streams that pass in front and behind"""
    o = A["orb"]
    a = o["p"] + o["w"] * (t - 22)
    g = o["ring"]
    ca, sa = (np.cos(a), np.sin(a))
    wob = 1 + 0.045 * np.sin(t * 1.1 + o["q"] * 9)
    X0 = 534 + o["r"] * wob * 478 * ca
    Y0 = 682 + o["r"] * wob * 612 * sa
    d0 = 0.45 * np.sin(a * 2 + o["q"] * 6)
    sl = np.where(g == 1, 1.0, -1.0)
    X1 = 534 + o["r"] * 600 * ca
    Y1 = np.where(g == 1, 730, 840) + sl * 300 * ca + sa * 150 + 20 * np.sin(t * 2 + o["q"] * 20)
    d1 = sa
    r0 = g == 0
    X = np.where(r0, X0, X1)
    Y = np.where(r0, Y0, Y1)
    dep = np.where(r0, d0, d1)
    D = DF - np.where(r0, 1.2 * d0, 2.6 * d1)
    return (X, Y, D, dep, -sa * np.where(r0, 1, 1))


def flyers(A, Wd, img, t, c, front):
    b = Wd["bf"]
    o = A["orb"]
    n = len(o["p"])
    x, y, z = roam(Wd, t)
    join = (
        np.clip((t - o["t0"]) / 3.0, 0, 1) if t < 33 else 1 - np.clip((t - 33.1 - 0.8 * o["q"]) / 2.2, 0, 1)
    )
    e = join * join * (3 - 2 * join)
    m = np.arange(len(x)) < n
    ex = np.zeros(len(x))
    ex[:n] = e
    OX, OY, OD, dep, vx = orbit(A, t)
    P = unproj(OX, OY, OD)
    w = e[:, None]
    pw = np.stack([x, y, z], 1)
    q = pw[:n] * (1 - w) + P * w
    q[:, 0] += 1.6 * np.sin(pi * e) * np.cos(o["q"] * 20)
    q[:, 1] += 1.2 * np.sin(pi * e)
    pw[:n] = q
    X, Y, D = pj(c, pw[:, 0], pw[:, 1], pw[:, 2])
    s = b["s"].copy()
    s[:n] = s[:n] * (1 - e) + o["s"] * e
    isf = np.zeros(len(x), bool)
    isf[:n] = (e > 0.55) & ((dep > -0.02) | (o["ring"] == 0))
    sel = (isf if front else ~isf) if t > 16.5 else np.ones(len(x), bool) if front else np.zeros(len(x), bool)
    away = 1 - ss(16.5, 19, t) * (1 - ss(33, 35, t))
    al = np.where(ex > 0, 1.0, 1.0) * np.clip((D - 0.5) / 0.6, 0, 1)
    far = ~m
    al = np.where(far & (np.abs(X - 540) < 430) & (Y < 1230), al * away, al)
    S = CFX * s / np.maximum(D, 0.4)
    ok = sel & (D > 0.5) & (S < 420) & (X > -250) & (X < 1330) & (Y > -250) & (Y < 2100)
    i = np.where(ok)[0]
    i = i[np.argsort(-D[i])]
    if len(i) == 0:
        return
    ro = 0.55 * np.sin(t * 1.3 + b["q"] * 30)
    ro[:n] = ro[:n] * (1 - e) + e * (0.55 * vx * -1 + 0.15 * np.sin(t * 3 + o["q"] * 9))
    dim = np.ones(len(x))
    dim[:n] = 1 - 0.3 * e * ((dep < 0) & (o["ring"] > 0))
    draw(
        img,
        A["bf6"],
        X[i],
        Y[i],
        S[i],
        R=ro[i],
        ID=b["c"][i] * 10 + flap(t, b["fr"], b["q"])[i],
        G=1.18 * dim[i],
        AL=al[i],
    )
    for j in i[S[i] > 60][:26]:
        glow(img, X[j], Y[j], S[j] * 0.36, np.array(BGL[b["c"][j]]) * 0.2 * al[j])


BGL = [
    (0.1, 0.35, 1.0),
    (0.05, 0.9, 0.65),
    (0.5, 0.2, 1.0),
    (0.8, 0.8, 1.0),
    (1.0, 0.12, 0.2),
    (1.0, 0.7, 0.12),
    (1.0, 0.15, 0.55),
]


# ======================================================================
# THE REVEAL: the garden rises and becomes the picture
# ======================================================================


def reveal(A, img, t, c):
    if t < T0 or t > 36.2:
        return
    Q = A["Q"]
    h = A["hs"]
    u = np.clip((t - h["t0"]) / h["du"], 0, 1)
    on = t > h["t0"]
    e = u * u * u * (u * (6 * u - 15) + 10)
    S0, P1 = (h["S0"], h["P1"])
    cx, cz = (FC[0], FC[2])
    a0 = np.arctan2(S0[:, 2] - cz, S0[:, 0] - cx)
    r0 = np.hypot(S0[:, 0] - cx, S0[:, 2] - cz)
    a1 = np.arctan2(P1[:, 2] - cz, P1[:, 0] - cx)
    r1 = np.hypot(P1[:, 0] - cx, P1[:, 2] - cz)
    da = (a1 - a0 + pi) % (2 * pi) - pi + 2 * pi * h["tn"]
    a = a0 + da * e
    r = r0 * (1 - e) + r1 * e + h["bu"] * np.maximum(np.sin(pi * e), 0) ** 1.3
    ey = np.clip(u * 1.18, 0, 1)
    ey = ey * ey * (3 - 2 * ey)
    yy = S0[:, 1] * (1 - ey) + P1[:, 1] * ey + h["by"] * np.sin(pi * e)
    W3 = np.stack([cx + r * np.cos(a), yy, cz + r * np.sin(a)], 1)
    fl = np.sin(pi * np.clip(u, 0, 1))
    done = e
    w = ss(19.8, 22.4, t)
    p = Q["P"]
    gw = gust(p[:, 0] / 160.0, p[:, 1] / 160.0, t)
    rip = 0
    for lt, lx, ly in LAND:
        d = t - lt
        if 0 < d < 2.2:
            rr = np.hypot(p[:, 0] - lx, p[:, 1] - ly)
            rip = rip + np.exp(-(((rr - 330 * d) / 55) ** 2)) * math.exp(-d * 1.3)
    W3[:, 2] += done * (
        0.1 * np.sin(p[:, 0] * 0.01 - t * 1.5) + 0.07 * np.sin(p[:, 1] * 0.013 + t * 1.1) - 0.22 * rip
    )
    W3[:, 0] += done * 0.018 * gw**2
    W3[:, 1] += done * 0.012 * np.sin(t * 1.2 + p[:, 0] * 0.02)
    out = np.zeros(len(p))
    al = np.clip((t - h["t0"]) / 0.25, 0, 1) * on
    if t > 32.6:
        s_ = np.maximum(t - (32.7 + 0.9 * p[:, 0] / 1080 + 0.6 * Q["rnd"]), 0)
        f = 0.6 + 0.8 * Q["pick"]
        W3 = W3 + np.stack(
            [
                f * (0.45 * s_ + 1.0 * s_**2),
                0.25 * f * s_ - 0.75 * s_**2 + 0.25 * np.sin(s_ * 3 + p[:, 0] * 0.02) * np.minimum(s_, 1),
                -0.3 * s_ * f,
            ],
            1,
        )
        out = s_
        al = al * np.clip(2.0 - s_ / 1.15, 0, 1) * (W3[:, 1] > 0.1)
    X, Y, D = pj(c, W3[:, 0], W3[:, 1], W3[:, 2])
    cd = np.maximum(D, 0.3)
    k1 = Q["R"] * ZP * DF / CFX
    R = CFX * (k1 * done + h["sz"] * (1 - done) * (0.55 + 0.45 * fl)) / cd
    R = np.where(t < h["t0"] + 0.4, R, R) * np.clip((t - h["t0"]) / 1.1, 0, 1)
    L = ss(21.5, 24.0, t)
    C = h["C"] * (1 - e**1.6)[:, None] + Q["C"] * (e**1.6)[:, None]
    C = (
        C
        * (1 + 0.55 * (1 - w) * fl + 0.09 * np.sin(t * 3 + Q["rnd"] * 40) + 0.35 * rip + 0.22 * gw**3 * w)[
            :, None
        ]
        * (0.86 + 0.16 * L)
    )
    um = ss(20.6, 22.3, t) * (1 - ss(32.7, 33.6, t))
    if um > 0:
        q = [facew(np.array(v, float)) for v in ((0, 0), (1080, 0), (0, 1920))]
        s = [pj(c, *v)[:2] for v in q]
        M = cv2.getAffineTransform(
            np.float32([[0, 0], [1080 * USC, 0], [0, 1920 * USC]]),
            np.float32([[a_ * SCL, b_ * SCL] for a_, b_ in s]),
        )
        U = cv2.warpAffine(A["Qu"], M, (FW, FH)) * um
        img[:] = img * (1 - U[..., 3:]) + U[..., :3] * (0.8 + 0.2 * L)
    o = np.argsort(-D * (done < 0.98) + 0) if t < 22.5 or t > 32.6 else np.arange(len(D))
    ok = on & (D > 0.35) & (al > 0)
    o = o[ok[o]]
    stampm(
        img,
        A["mini"],
        *f32(
            X[o] * SCL,
            Y[o] * SCL,
            np.minimum(R[o], 60) * SCL,
            (Q["A"] + 0.14 * gw + (1 - e) * 5 * h["tn"] + out * 2 * (Q["rnd"] - 0.5) * 3)[o],
        ),
        C[o].astype(np.float32),
        Q["K"][o],
        al[o].astype(np.float32),
    )
    gl = ss(17.0, 19.4, t) * (1 - ss(20.6, 23.2, t))
    if gl > 0:
        gx, gy, _ = pj(c, *FC)
        glow(img, float(gx), float(gy) - 60, 330, np.array([0.42, 0.2, 0.26]) * gl)
        glow(img, float(gx), float(gy) - 60, 150, np.array([0.26, 0.15, 0.16]) * gl)
    for i, (a, b, kd, s) in enumerate(A["crown"]):
        v = np.clip((t - 22.2 - 0.17 * i) / 0.6, 0, 1)
        sc = max(0, 1 + 2.2 * (v - 1) ** 3 + 1.2 * (v - 1) ** 2) if v > 0 else 0
        if sc <= 0:
            continue
        P = facew(np.array([a * 1.5, b * 1.5]), DF - 0.05) + np.array([0, 0.012 * np.sin(t * 1.4 + i), 0])
        s_ = max(0, t - 32.9 - 0.12 * i)
        P = P + np.array([0.6 * s_ + 0.9 * s_**2, 0.2 * s_ - 0.8 * s_**2, -0.2 * s_])
        X_, Y_, D_ = pj(c, *P)
        if P[1] > 0.1:
            draw(
                img,
                A["crown6"],
                [float(X_)],
                [float(Y_)],
                [s * 1.22 * ZP * sc * DF / max(float(D_), 0.5)],
                R=[np.deg2rad(25 - i * 9) + 0.05 * np.sin(t * 1.5 + i) + s_ * 0.8],
                ID=[i],
                K=1,
                G=0.96 + 0.05 * np.sin(t * 2 + i),
                AL=[1 - ss(1.4, 2.2, s_)],
            )


LAND = [(23.6, 300, 690), (25.4, 905, 560), (27.5, 420, 1060), (29.4, 860, 860), (31.0, 330, 380)]

USC = 0.5


# ======================================================================
# ONE FRAME
# ======================================================================


def gold6(A, Wd, t):
    """position in the world, size, roll, resting"""
    if t < 16.6:
        p = GB(t)
        v = GB(t, 1)
        r = False
    o = GB(16.6)
    ov = GB(16.6, 1)
    cr = facew(A["perch"], DF - 0.25) + np.array([0, 0.1, 0])
    if t >= 16.6:
        u = np.clip((t - 16.6) / 8.8, 0, 1)
        a = -0.9 + u * 2 * pi * 1.62
        R = 1.05 - 0.1 * u
        X = 536 + R * 590 * np.cos(a - 0.5 * pi + 0.9)
        dep = np.sin(a - 0.5 * pi + 0.9 + pi * 0)
        Y = 1080 - 640 * u + 120 * dep
        ring = unproj(X, Y, DF - 2.7 * dep)
        w = ss(16.6, 18.6, t)
        st = o + ov * (t - 16.6) * (1 - w)
        p = st * (1 - w) + ring * w
        z_ = ss(24.0, 25.6, t)
        p = p * (1 - z_) + cr * z_
        if t > 25.6:
            p = cr + 0 * p
        r = t > 25.6
        if t > 32.6:
            v = ss(32.6, 38.0, t)
            g0 = GB(0.0)
            tt = t - DUR
            gg = GB(max(tt, 0.0))
            mid = cr * (1 - ss(32.6, 34.8, t)) + np.array([0.8, 3.2, -6.2]) * ss(32.6, 34.8, t)
            cm = cam6(t)
            c0 = cam6(0.0)
            rel = g0 - c0[:3]
            yw = cm[4] - c0[4]
            cy, sy = (math.cos(yw), math.sin(yw))
            g1 = cm[:3] + np.array([rel[0] * cy + rel[2] * sy, rel[1], -rel[0] * sy + rel[2] * cy])
            w = ss(33.6, 37.4, t)
            p = (
                mid * (1 - w)
                + g1 * w
                + np.array([0.25 * np.sin(t * 2.6), 0.18 * np.sin(t * 3.1), 0]) * (w * (1 - w) * 4)
            )
            r = False
    return (np.asarray(p, float), r)


def rotM(c):
    cy, sy, cp, sp = (math.cos(c[4]), math.sin(c[4]), math.cos(c[3]), math.sin(c[3]))
    return np.array([[cy, 0, -sy], [sy * sp, cp, cy * sp], [sy * cp, -sp, cy * cp]])


def shutter(img, t, n=7, open_=0.6):
    """a half-open film shutter: smear each frame along the camera's own turn, so fast spins read as smooth"""
    a, b = (cam6(max(t - 0.5 / 30, 0)), cam6(min(t + 0.5 / 30, DUR)))
    dy = (b[4] - a[4] + pi) % (2 * pi) - pi
    dp = b[3] - a[3]
    if math.hypot(dy, dp) * CFX * SCL * open_ < 1.2:
        return img
    K = np.array([[CFX * SCL, 0, 540 * SCL], [0, -CFX * SCL, 864 * SCL], [0, 0, 1.0]])
    c = cam6(t)
    M0 = rotM(c)
    Ki = np.linalg.inv(K)
    out = np.zeros_like(img)
    for q in np.linspace(-0.5, 0.5, n):
        d = c.copy()
        d[4] += dy * q * open_
        d[3] += dp * q * open_
        out += cv2.warpPerspective(
            img, K @ rotM(d) @ M0.T @ Ki, (FW, FH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
    return out / n


def frame6(A, Wd, t):
    c = cam6(t)
    img = np.zeros((FH, FW, 3), np.float32)
    hy = bg6(A, c, t, img)
    flowers6(A, Wd, t, c, img)
    k = ss(18.2, 21.5, t) * (1 - ss(32.8, 34.2, t))
    if k > 0:
        q = 4
        b = cv2.resize(
            cv2.GaussianBlur(
                cv2.resize(img, (FW // q, FH // q), interpolation=cv2.INTER_AREA),
                (0, 0),
                5.5 * SCL * 2 / q * 0.5 + 0.3,
            ),
            (FW, FH),
        )
        y = np.arange(FH)[:, None, None] / SCL
        g = (np.clip((y - hy + 50) / 110, 0, 1) * k).astype(np.float32)
        img += (b - img) * g * 0.8
        img *= (1 - 0.1 * g).astype(np.float32)
    flyers(A, Wd, img, t, c, False)
    reveal(A, img, t, c)
    flyers(A, Wd, img, t, c, True)
    img = shutter(img.astype(np.float32), t)
    q = Wd["pt"]
    n = len(q)
    z = 0.9 + 7 * q[:, 0] ** 1.3
    W_ = 1.25 * z + 1.2
    x = (q[:, 2] * 2 * W_ + (1.0 + 1.1 * q[:, 1]) * t + 0.35 * np.sin(t * 0.8 + q[:, 3] * 6)) % (2 * W_) - W_
    y = 0.1 + 2.6 * q[:, 4] + 0.22 * np.sin(t * 1.4 + q[:, 5] * 6)
    X, Y, D = pj(np.array([0, 1.3, 0, np.clip(c[3], -0.4, 0.35), 0]), x, y, z)
    C = np.array([[1.0, 0.45, 0.62], [1.0, 0.74, 0.4], [0.74, 0.45, 1.0], [1.0, 0.93, 0.86]], np.float32)[
        (q[:, 5] * 4).astype(int)
    ] * (0.7 + 0.5 * q[:, 4:5])
    a = 0.9 * np.clip((9 - c[1]) / 4, 0, 1)
    i = np.where((D > 0.5) & (q[:, 6] < 0.4))[0]
    if a > 0:
        stampm(
            img,
            A["petal"],
            *f32(
                X[i] * SCL,
                Y[i] * SCL,
                np.clip(CFX * (0.018 + 0.016 * q[i, 3]) / D[i], 2, 32) * SCL,
                t * (1.1 + 2.4 * q[i, 1]) + q[i, 2] * 6,
            ),
            C[i].astype(np.float32),
            ((q[i, 4] * 5 + t * (1.2 + 1.5 * q[i, 3])) % 4).astype(np.int64),
            np.full(len(i), a, np.float32),
        )
    p, rest = gold6(A, Wd, t)
    X, Y, D = [float(v) for v in pj(c, *p)]
    e = 0.05
    p2, _ = gold6(A, Wd, min(t + e, DUR - 0.001))
    X2 = float(pj(c, *p2)[0])
    sz = float(np.clip(CFX * 0.62 / max(D, 0.5), 92, 330))
    sz = sz if t > 5 and t < 33 else max(sz, 150)
    dust(
        A,
        img,
        lambda q_: [float(v) for v in pj(c, *gold6(A, Wd, float(np.clip(q_, 0, DUR - 0.001)))[0])[:2]],
        t,
        0.0,
        DUR,
        n=46,
    )
    goldfly(
        A,
        img,
        X,
        Y,
        sz,
        float(np.clip((X2 - X) / e / 900, -0.6, 0.6)) + (0.2 if rest else 0.06 * np.sin(t * 3)),
        t,
        3.6,
        rest=rest,
    )
    o_ = 1 - ss(32.0, 32.8, t)
    a1, a2 = (ss(26.2, 27.2, t) * o_, ss(27.0, 28.2, t) * o_)
    for a, l in ((a1, TXT[0]), (a2, TXT[1])):
        if a > 0:
            q = cv2.GaussianBlur(
                cv2.resize(l, (FW // 4, FH // 4), interpolation=cv2.INTER_AREA), (0, 0), 9 * SCL
            )
            img *= (1 - 0.74 * a * np.clip(cv2.resize(q, (FW, FH)) * 5, 0, 1))[..., None]
            img[:] = img * (1 - l[..., None] * a * 0.95) + l[..., None] * a * np.array(
                [1.0, 0.93, 0.8], np.float32
            )
    return bloomS(img, (0.3, 0.3, 0.34), (3, 14, 58), 0.5)


# ======================================================================
# MUSIC: piano, strings and bells, all synthesised
# ======================================================================


def make_music(path):
    """Composes the soundtrack from sine waves and saves it as a .wav file."""
    import scipy.signal as sg, wave

    SR = 48000
    D = DUR
    N = int(SR * (D + 7))
    L = np.zeros(N)
    R = np.zeros(N)
    r = np.random.default_rng(1)
    f = lambda m: 440 * 2 ** ((m - 69) / 12)

    def add(x, t, pan=0, g=1):
        i = int(t * SR)
        n = min(len(x), N - i)
        if n > 0:
            L[i : i + n] += x[:n] * g * np.cos((pan + 1) * np.pi / 4)
            R[i : i + n] += x[:n] * g * np.sin((pan + 1) * np.pi / 4)

    def piano(m, v=0.5, d=4.5):
        t = np.arange(int(d * SR)) / SR
        F = f(m)
        x = 0
        for k in range(1, 11):
            fk = F * k * np.sqrt(1 + 0.00035 * k * k)
            if fk > 9000:
                break
            x = x + np.exp(-t * (0.55 + 0.3 * k + F / 900)) * np.sin(2 * np.pi * fk * t + r.uniform(0, 6)) * (
                1 / k**1.45
            ) * (0.55 + 0.45 * v) ** (k - 1) * (1 + 0.25 * np.sin(2 * np.pi * 0.7 * t * k / 5))
        h = sg.lfilter([1], [1, -0.93], r.normal(0, 1, len(t))) * np.exp(-t * 70) * 0.02
        a = np.minimum(t / 0.006, 1)
        e = np.minimum((d - t) / 0.6, 1)
        return (x + h) * a * e * v * 0.5

    def strings(m, d, v=0.3, att=1.6, rel=2.0):
        n = int((d + rel) * SR)
        t = np.arange(n) / SR
        F = f(m)
        x = 0
        for q in range(5):
            de = 1 + (q - 2) * 0.0016
            vib = 1 + 0.0032 * np.sin(2 * np.pi * (4.7 + 0.25 * q) * t + q) * np.minimum(t / 1.5, 1)
            ph = 2 * np.pi * np.cumsum(F * de * vib) / SR + r.uniform(0, 6)
            for k in range(1, 9):
                if F * k < 7000:
                    x = x + np.sin(ph * k) / k**1.55
        e = np.minimum(t / att, 1) ** 1.5 * np.minimum((d + rel - t) / rel, 1).clip(0) ** 1.3
        return sg.sosfilt(sg.butter(2, 2600, "low", fs=SR, output="sos"), x) * e * v * 0.09

    def bell(m, v=0.2):
        t = np.arange(int(3 * SR)) / SR
        F = f(m)
        return (
            (
                np.sin(2 * np.pi * F * t) * np.exp(-t * 1.8)
                + 0.35 * np.sin(2 * np.pi * F * 2.76 * t) * np.exp(-t * 4)
                + 0.15 * np.sin(2 * np.pi * F * 5.4 * t) * np.exp(-t * 7)
            )
            * v
            * 0.4
            * np.minimum(t / 0.003, 1)
        )

    C = [
        (0, [38, 57, 62, 66]),
        (1.6, [43, 59, 62, 67]),
        (3.2, [45, 57, 61, 64]),
        (4.8, [47, 57, 62, 66]),
        (6.4, [43, 59, 62, 67]),
        (8.0, [42, 57, 62, 66]),
        (9.6, [45, 57, 61, 64]),
        (11.0, [43, 59, 62, 66]),
        (12.6, [38, 57, 62, 69]),
        (14.2, [45, 57, 61, 64]),
        (15.6, [47, 57, 62, 66]),
        (17.2, [43, 59, 62, 67]),
        (18.8, [42, 57, 62, 69]),
        (20.2, [45, 61, 64, 69]),
        (22.0, [38, 57, 62, 66]),
        (24.0, [47, 57, 62, 66]),
        (26.0, [43, 59, 62, 67]),
        (28.0, [38, 57, 62, 69]),
        (30.0, [43, 59, 62, 71]),
        (31.6, [45, 57, 61, 64]),
        (33.2, [47, 54, 59, 62]),
        (34.8, [43, 59, 62, 66]),
        (36.4, [45, 57, 61, 64]),
        (38.0, []),
    ]
    lv = lambda t: np.interp(
        t,
        [0, 4.5, 9.5, 13, 15, 18, 22, 26, 31, 34, 38],
        [0.42, 0.52, 0.58, 0.78, 0.5, 0.78, 1.0, 0.92, 0.75, 0.5, 0.42],
    )
    for (t0, c), (t1, _) in zip(C[:-1], C[1:]):
        v = lv(t0)
        d = t1 - t0
        add(piano(c[0], 0.42 * v + 0.12, 6), t0, -0.25)
        add(piano(c[0] + 12, 0.25 * v + 0.08, 5), t0 + 0.02, -0.2)
        pat = [1, 2, 3, 2, 1, 3]
        stp = d / len(pat)
        for i, p in enumerate(pat):
            if 0:
                continue
            add(
                piano(
                    c[p],
                    (0.26 + 0.24 * lv(t0 + i * stp)) * (1.1 if i == 0 else 0.85) + r.uniform(-0.02, 0.02),
                    4,
                ),
                t0 + i * stp + r.uniform(0, 0.012),
                0.05 + 0.1 * p,
            )
        if t0 >= 9:
            for j, m in enumerate(c[1:]):
                add(strings(m, d, v * 0.75, 1.1), t0, (-0.5, 0, 0.5)[j])
            add(strings(c[0], d, v * 0.7, 1.2), t0, 0.2)
            if 15 <= t0 < 33:
                add(strings(c[-1] + 12, d, v**1.6 * 0.55, 1.4), t0, -0.3)
    MEL = [
        (0.4, 81),
        (1.2, 83),
        (2.0, 81),
        (2.8, 78),
        (3.6, 76),
        (4.4, 78),
        (5.5, 81),
        (6.5, 86),
        (7.5, 83),
        (8.5, 85),
        (9.4, 81),
        (10.2, 78),
        (11.0, 83),
        (11.8, 86),
        (12.6, 90),
        (13.5, 88),
        (14.4, 85),
        (15.6, 86),
        (16.4, 83),
        (17.2, 86),
        (18.0, 88),
        (18.8, 90),
        (19.6, 91),
        (20.2, 93),
        (21.2, 88),
        (22.0, 90),
        (23.0, 86),
        (24.0, 83),
        (25.0, 85),
        (26.0, 86),
        (27.0, 83),
        (28.0, 81),
        (29.0, 86),
        (30.0, 83),
        (30.8, 79),
        (31.6, 76),
        (32.5, 78),
        (33.2, 78),
        (34.0, 74),
        (34.8, 79),
        (35.6, 78),
        (36.4, 76),
        (37.3, 73),
    ]
    for t, m in MEL:
        v = 0.34 + 0.36 * lv(t)
        add(piano(m, v, 5), t, 0.15)
        16 <= t < 33 and add(piano(m - 12, v * 0.55, 5), t, -0.1)
    for t, m in ((5.55, 86), (6.55, 90), (7.55, 88), (8.55, 93), (22.2, 98)):
        [add(bell(m + q, 0.2 - 0.03 * i), t + 0.09 * i, 0.3 - 0.2 * i) for i, q in enumerate((0, 5, 12))]
    for i, m in enumerate((74, 78, 81, 86, 90, 93)):
        add(bell(m, 0.12), 11.0 + i * 0.42, -0.5 + 0.2 * i)
    n = int(3.6 * SR)
    t = np.arange(n) / SR
    w = (
        sg.sosfilt(sg.butter(2, [350, 1800], "band", fs=SR, output="sos"), r.normal(0, 1, n))
        * np.sin(np.pi * t / 3.6) ** 2
        * 0.05
    )
    [add(w * g, q, p) for q, g, p in ((1.2, 0.6, -0.2), (9.0, 0.4, 0.3), (14.9, 1.1, 0), (32.6, 0.9, 0.1))]

    def verb(x, seed):
        q = np.random.default_rng(seed)
        m = int(3.2 * SR)
        t = np.arange(m) / SR
        ir = q.normal(0, 1, m) * np.exp(-t * 2.0) * np.minimum(t / 0.02, 1)
        ir = sg.sosfilt(sg.butter(1, [180, 4200], "band", fs=SR, output="sos"), ir)
        ir /= np.sqrt((ir**2).sum())
        return sg.fftconvolve(x, ir)[:N]

    s = np.stack([L + 0.3 * verb(L, 5) + 0.08 * verb(R, 6), R + 0.3 * verb(R, 7) + 0.08 * verb(L, 8)], 1)
    s = sg.sosfilt(sg.butter(2, 32, "high", fs=SR, output="sos"), s, axis=0)
    n = int(D * SR)
    tail = s[n:]
    s = s[:n].copy()
    s[: len(tail)] += tail
    s = np.tanh(s / np.abs(s).max() * 1.25) / np.tanh(1.25) * 0.86
    w = wave.open(path, "wb")
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes((s * 32767).astype("<i2").tobytes())
    w.close()


# ======================================================================
# SET-UP AND RENDERING
# ======================================================================


def cached(name, make):
    """Drawing the flowers takes a minute, so keep them for the next run."""
    f = os.path.join(WORK, f"{name}_{SCL}.pkl")
    if not os.path.exists(f):
        with open(f + f".{os.getpid()}", "wb") as h:
            pickle.dump(make(), h, 4)
        os.replace(f + f".{os.getpid()}", f)
    with open(f, "rb") as h:
        return pickle.load(h)


def make_sprites():
    """Every flower, wing and blade of grass, drawn once at several sizes and angles."""
    print("drawing the flowers ...", flush=True)
    hi, B = SCL > 0.8, {}
    top = 512 if hi else 256
    fl = [(k, f(), w) for k, f, w in K6]
    L = [shot(f, top, q, textpx=6, warm=w) for _, f, w in fl for q in TA]
    ws = [shot(tiny6(), 200, q, rot=a, textpx=5, warm=0.3) for q, a in ((1.2, 0), (0.9, 1), (0.7, 2))]
    br = [breath(ws, s, S=top) for s in (1, 2)]
    B["fl6"] = mipset(L + [br[0], br[1], br[0], br[1], br[0]], top, 8)
    B["hero6"] = (
        mipset([shot(f, 1024, q, textpx=9, warm=w) for _, f, w in fl for q in TA], 1024, 16)
        if hi
        else B["fl6"]
    )
    s = 384 if hi else 192
    B["bf6"] = mipset([b for c in BC for b in flutter6(wing6(520, *c), s)], s, 6)
    order, c = dict(cosmos=5, lily=2, fmn=4, daisy=1, rose=0, tulip=3), 768 if hi else 384
    B["crown6"] = mipset(
        [shot(fl[k][1], c, 1.18, rot=i, textpx=8, warm=fl[k][2]) for i, k in enumerate(order.values())], c, 12
    )
    B["tuft"] = mipset([tuft(i, S=512, tall=0.8 + 0.05 * i) for i in range(5)], 512, 8)
    g = wing_flat(N=900, tx=24)
    lift = [0.12 + 1.22 * (p / 11) for p in range(12)]
    B["gold"] = mipset(
        [butterfly(S=512, fl=l, fr=l * 0.9, yaw=-0.12, pitch=0.62, roll=0, flat=g) for l in lift], 512, 16
    )
    tiny = []
    for i, k in enumerate((0, 4, 5, 1, 0, 3)):  # colourless stamps used for the portrait
        im = cv2.resize(
            shot(fl[k][1], 640, 1.35, rot=i, warm=0.0, ss=1), (128, 128), interpolation=cv2.INTER_AREA
        )
        a = im[..., 3]
        l = im[..., :3].max(-1) / np.maximum(a, 0.05)
        l = l / np.percentile(l[a > 0.5], 72)
        tiny.append(
            np.stack(
                [
                    np.clip(l, 0.25, 1.35) ** 1.5 * a / np.maximum(a, 0.3),
                    a,
                    np.clip(l - 1.05, 0, 1) * 0.5 * a,
                ],
                -1,
            )
        )
    B["mini"] = mipset(tiny, 128, 4)
    yy, xx = (np.mgrid[0:64, 0:64] - 31.5) / 31.5
    loose = []
    for sq in (0.52, 0.36, 0.17, 0.33):  # one loose petal at four moments of its tumble
        v = (yy + 1) / 2
        wd = sq * np.sin(pi * np.clip(v, 0, 1) ** 0.8) ** 0.75 * (1 - 0.12 * (v > 0.93))
        m = np.clip((wd - np.abs(xx + 0.18 * (yy**2 - 0.4))) * 14, 0, 1) * (np.abs(yy) < 0.96)
        sh = 0.55 + 0.55 * v + 0.22 * np.cos(xx / np.maximum(wd, 0.05) * 2.2)
        loose.append(
            np.stack(
                [
                    sh * (m > 0),
                    m * 0.95,
                    0.25 * m * np.clip(1 - np.abs(xx) / np.maximum(wd * 0.3, 0.02), 0, 1) * v,
                ],
                -1,
            )
        )
    B["petal"] = mipset(loose, 64, 4)
    return B


def make_sky(A):
    """A star field that wraps all the way round, and soft noise for the clouds."""
    r = np.random.default_rng(11)
    f = lambda n, sd: cv2.resize(
        np.random.default_rng(sd).random((n, n)).astype(np.float32),
        (1024, 1024),
        interpolation=cv2.INTER_CUBIC,
    )
    C = sum(f(4 * 2**i, 60 + i) * 0.5**i for i in range(6))
    C = (C - C.min()) / (C.max() - C.min())
    w = np.clip(np.minimum(np.arange(1024), np.arange(1024)[::-1]) / 160, 0, 1).astype(np.float32)
    C = C * w + np.roll(C, 512, 1) * (1 - w)
    C = C * w[:, None] + np.roll(C, 512, 0) * (1 - w[:, None])
    A["cloud"] = np.clip((C - 0.5) * 1.25 + 0.5, 0, 1).astype(np.float32)
    wide, tall = int(2 * pi * CFX * SCL), int(2100 * SCL)
    e = np.arange(tall)[::-1] / tall
    stops = [
        (0, (0.105, 0.046, 0.115)),
        (0.05, (0.072, 0.042, 0.145)),
        (0.16, (0.032, 0.030, 0.130)),
        (0.40, (0.011, 0.015, 0.078)),
        (1, (0.004, 0.006, 0.034)),
    ]
    S = np.stack([np.interp(e, [s[0] for s in stops], [s[1][c] for s in stops]) for c in range(3)], -1)[
        :, None
    ]
    S = np.repeat(S, wide, 1).astype(np.float32)
    for _ in range(5200):
        b = r.uniform(0.12, 0.95) ** 2.4 * 1.5
        X, Y = r.uniform(8, wide - 8), min(tall * r.uniform(0, 1) ** 1.12, tall - 6)
        col = (
            np.array([[1.0, 0.92, 0.80], [0.86, 0.92, 1.2], [1.0, 1.0, 1.1]][r.integers(3)])
            * b
            * min(1, (tall - Y) / (240 * SCL))
        )
        if Y > 8 * SCL:
            spark(S, X, Y, max((0.55 + 0.75 * b) * SCL, 0.55), col)
    A["sky6"] = S


def make_flight(A, Wd):
    """Gives every petal of the portrait a flower in the garden to start from."""
    Q = A["Q"]
    p, n, r = Q["P"], len(Q["P"]), np.random.default_rng(5)
    A["Qn"] = np.clip(noise(H, W, 70, 31)[p[:, 1].astype(int), p[:, 0].astype(int)], -1.6, 1.6)
    cand = np.where((np.hypot(Wd["x"], Wd["z"] + 3) < 14) & (Wd["rn"] < 0.52))[0]
    j = r.choice(cand, n)
    S0 = np.stack([Wd["x"][j] + r.normal(0, 0.12, n), Wd["h"][j], Wd["z"][j] + r.normal(0, 0.12, n)], 1)
    t0 = lift_t(S0[:, 0], S0[:, 2]) + 0.5 * Wd["r2"][j] + 0.25 + r.exponential(0.45, n)
    land = 19.7 + 1.6 * np.clip(np.hypot(p[:, 0] - 600, p[:, 1] - 765) / 640, 0, 1) + 0.9 * Q["rnd"]
    pal = np.array([hexc(q) for q in ("ff3f8e", "ff8fb4", "ffa24a", "ffc89a", "b05cff", "5f8cff", "ff5f7a")])
    C = pal[r.choice(7, n, p=[0.24, 0.22, 0.17, 0.14, 0.10, 0.06, 0.07])] * r.uniform(0.75, 1.25, (n, 1))
    A["hs"] = dict(
        S0=S0,
        P1=facew(p),
        t0=t0,
        du=np.maximum(land - t0, 2.4),
        tn=r.choice([-1, -1, 0], n) * 1.0,
        bu=r.normal(0, 1.5, n) - 0.2,
        by=r.normal(0.5, 1.0, n),
        sz=r.uniform(0.022, 0.062, n),
        C=C.astype(np.float32),
    )
    m, g = 185, np.random.default_rng(9)  # the butterflies that will circle the portrait
    ring = np.r_[np.zeros(105, int), np.ones(44, int), np.full(36, 2)]
    A["orb"] = dict(
        ring=ring,
        p=g.uniform(0, 2 * pi, m) + 0.35 * np.sin(g.uniform(0, 2 * pi, m) * 3),
        w=np.array([0.62, 0.92, -0.85])[ring] * g.uniform(0.94, 1.06, m),
        r=np.where(ring == 0, g.normal(1.03, 0.065, m), g.uniform(0.95, 1.12, m)),
        q=g.random(m),
        s=np.where(ring == 0, g.uniform(0.38, 0.80, m), g.uniform(0.30, 0.55, m)),
        t0=g.uniform(16.6, 20.2, m),
    )
    b = Wd["bf"]
    o = np.argsort(-(b["z"] > -9).astype(int), kind="stable")
    for k in b:
        b[k] = b[k][o]


def message():
    """The two closing lines, shrunk to fit if they are long."""
    out = []
    for s, y in ((OPT.line1, 1545), (OPT.line2, 1625)):
        size = 72
        font = lambda n: (
            ImageFont.truetype(SCRIPT, max(6, int(n * SCL)))
            if SCRIPT
            else ImageFont.load_default(max(6, int(n * SCL)))
        )
        while size > 24 and font(size).getlength(s) > 940 * SCL:
            size -= 2
        im = Image.new("L", (FW, FH))
        ImageDraw.Draw(im).text((FW / 2, y * SCL), s, font=font(size), fill=255, anchor="mm")
        out.append(np.asarray(im).astype(np.float32) / 255)
    return out


def prepare():
    global TXT, USC
    A = dict(cached("sprites", make_sprites))
    TXT = message()
    Wd = world6()
    A["tree"] = Wd["tree"]
    make_sky(A)
    portrait(A)
    USC = min(1.0, SCL)
    A["Qu"] = cv2.resize(A["Q"]["U"], (int(1080 * USC), int(1920 * USC)), interpolation=cv2.INTER_AREA)
    make_flight(A, Wd)
    return A, Wd


def picture(A, Wd, t, i=0):
    out = np.empty((FH, FW, 3), np.uint8)
    grade(frame6(A, Wd, t).astype(np.float32), GR, 0.36, NS[i % 6], 1.0, out)
    return out


def main():
    import imageio_ffmpeg

    ff = imageio_ffmpeg.get_ffmpeg_exe()
    if OPT.still:
        A, Wd = prepare()
        for t in OPT.still:
            name = f"glowing_garden_{t:04.1f}s.png"
            Image.fromarray(picture(A, Wd, min(t, DUR - 0.01))).save(name)
            print("saved", name)
        return
    total = int(DUR * FPS)
    if OPT.part:  # draw one part of the film
        k, n = OPT.part
        a, b = total * k // n, total * (k + 1) // n
        A, Wd = prepare()
        cmd = [
            ff,
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{FW}x{FH}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            f"{WORK}/part{k}.mp4",
        ]
        pipe = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        t0 = time.time()
        for i in range(a, b):
            pipe.stdin.write(picture(A, Wd, i / FPS, i).tobytes())
            if (i - a) % 30 == 29:
                print(
                    f"part {k + 1} of {n}: {100 * (i - a + 1) // (b - a)}%  ({time.time() - t0:.0f} s)",
                    flush=True,
                )
        pipe.stdin.close()
        sys.exit(pipe.wait())
    n = max(1, OPT.workers)
    cached("sprites", make_sprites)
    jobs = [
        subprocess.Popen([sys.executable, os.path.abspath(__file__), *sys.argv[1:], "--part", str(k), str(n)])
        for k in range(n)
    ]
    if any([j.wait() for j in jobs]):
        sys.exit("One part failed. Try again with --workers 1")
    print("composing the music ...", flush=True)
    make_music(f"{WORK}/music.wav")
    with open(f"{WORK}/parts.txt", "w") as h:
        h.write("".join(f"file 'part{k}.mp4'\n" for k in range(n)))
    subprocess.run(
        [
            ff,
            "-v",
            "error",
            "-y",
            "-f",
            "concat",
            "-i",
            f"{WORK}/parts.txt",
            "-i",
            f"{WORK}/music.wav",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "224k",
            "-movflags",
            "+faststart",
            OPT.out,
        ],
        check=True,
    )
    print("done:", OPT.out)


if __name__ == "__main__":
    main()
