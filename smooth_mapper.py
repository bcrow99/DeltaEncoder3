"""
smooth_mapper.py -- SmoothMapper.java: smoothing before quantizing (the
writers' Quantization > Smoothing): edge-preserving noise reduction of three
channels, G, G - R and G - B, each through a bilateral filter and then
anisotropic diffusion, each at the channel's own level for it (0, not used,
to MAX_LEVEL); then red and blue are rebuilt from the smoothed G and
differences. The file format doesn't
change: the smoothed image is what's quantized and coded.

Everything is in integers (the weights rounded once into tables, the sums
int64), so this, the Java (SmoothMapper.java in NativeEncoder and
DeltaEncoder) and the C (DeltaMapper_smooth in NativeEncoder's
native/DeltaMapper.c) give the same image to the bit. (The tables come from
exp; no entry is within 3e-5 of a rounding boundary, so an ulp's difference
between libraries doesn't matter.)

- The bilateral filter: a 5 x 5 window, spatial sigma 1.5, range sigma level squared;
  each pixel the weighted mean of its window (weights out of 4096), rounded
  to the nearest, halves up.
- Anisotropic diffusion: Perona-Malik, level passes, lambda 0.2,
  K = 3 level + 5, the values kept in 256ths between passes.

Deep images (more than 8 bits a value: generic_writer.py's 16-bit PNGs, such
as arw_demosaic.py's linear camera colours) are smoothed in a square-root
domain: each value v (0 to top = 2^depth - 1) becomes t = round(S sqrt(v /
top)), S = 255 unit, unit = 2^(depth - 7) (128 at 14 bits), where the
sensor's noise is about the same size at every brightness, as in the
gamma-encoded 8-bit images the levels were tuned on. There the filters work
as on 8-bit values scaled by unit (the range sigma, the diffusion's K and the
tables' span all times unit), so a level does about what it does to an 8-bit
image; then t goes back to v = round(top t^2 / S^2), in integers. 8-bit
images are smoothed exactly as before.

Numba-compiled kernels over ranges of rows, run on the shared thread pool.
"""

import math
import os

import numpy as np

import viewer_support as vs
from numba_support import njit

CHANNEL_NAMES = ("G", "G-R", "G-B")   # the channels smoothed, each with its own levels

FILTER_NAMES = ("Bilateral", "Anisotropic")   # the filters, in the order they're applied (the sliders' names)

MAX_LEVEL = 10  # the strongest level (0: no smoothing)

# Levels for deep images (the 16-bit path: camera colours at their own
# precision, smoothed in the square-root domain), by camera and ISO, measured
# on ISO ladders (SmoothMapper.LEVELS_BY_ISO): for each camera, its model, an
# f-number to tell a phone's cameras apart (0 for any), and rows of (the
# highest ISO the row is for, G's bilateral and anisotropic levels, then G -
# R's and G - B's). The A7 IV's: its IsoLadder and IsoLadder3 ladders. The
# Galaxy S24 Ultra's main camera (f/1.7) in MotionCam's DNGs (SM-S928U): its
# IsoLadder4 ladder (three frames an ISO, under fluorescent light); its 5x
# telephoto (f/3.4), from its IsoLadder5 ladder.
LEVELS_BY_ISO = (
    ("ILCE-7M4", 0.0, ((141, 0, 1, 1, 0),
                       (283, 1, 1, 2, 0),
                       (566, 1, 1, 2, 1),
                       (1131, 1, 2, 2, 3),
                       (2263, 2, 2, 2, 6),
                       (4525, 2, 3, 2, 10),
                       (None, 2, 4, 3, 10))),
    ("SM-S928U", 1.7, ((70, 1, 1, 2, 6),
                       (141, 1, 2, 2, 8),
                       (281, 1, 2, 3, 9),
                       (562, 2, 2, 3, 10),
                       (1125, 4, 2, 4, 10),
                       (2251, 4, 4, 4, 10),
                       (None, 4, 5, 4, 10))),
    ("SM-S928U", 3.4, ((70, 1, 1, 2, 5),
                       (141, 1, 2, 2, 10),
                       (281, 2, 2, 4, 10),
                       (562, 2, 4, 4, 10),
                       (1127, 4, 4, 6, 10),
                       (2253, 4, 7, 6, 10),
                       (None, 4, 10, 6, 10))),
)


def levels_for(model, f_number, iso):
    """The levels for a deep image from a camera at an ISO (LEVELS_BY_ISO):
    ([bilateral levels], [anisotropic levels]), each for G, G - R and G - B;
    or None if there are none for that camera."""
    if not model or iso <= 0:
        return None
    for name, f, rows in LEVELS_BY_ISO:
        if name != model.strip() or (f != 0 and abs(f - f_number) > 0.05):
            continue
        for top, gb, ga, cb, ca in rows:
            if top is None or iso <= top:
                return [gb, cb, cb], [ga, ca, ca]
    return None
RADIUS = 2      # the bilateral window's radius (5 x 5)
ONE = 4096      # the weights' scale
SPAN = 510      # the largest difference between two values (G - R, G - B: -255 to 255)


def spatial_weights():
    """The bilateral filter's spatial weights, row by row (25)."""
    size = 2 * RADIUS + 1
    w = np.zeros(size * size, dtype=np.int64)
    for dy in range(-RADIUS, RADIUS + 1):
        for dx in range(-RADIUS, RADIUS + 1):
            w[(dy + RADIUS) * size + dx + RADIUS] = math.floor(ONE * math.exp(-float(dx * dx + dy * dy) / 4.5) + 0.5)
    return w


def range_weights(level, unit=1):
    """The bilateral filter's range weights at a level (sigma level squared
    times unit), for differences 0 to SPAN unit (unit 1 for 8-bit values; a
    deep image's scale)."""
    sigma = float(level * level * unit)
    r2 = 2.0 * sigma * sigma
    d = np.arange(SPAN * unit + 1, dtype=np.float64)
    return np.floor(ONE * _exp(-(d * d) / r2) + 0.5).astype(np.int64)


def step_weights(level, unit=1):
    """Anisotropic diffusion's step weights at a level (lambda 0.2, K = (3
    level + 5) unit), for differences 0 to SPAN unit."""
    k = (3 * level + 5) * unit
    k2 = float(k) * k
    d = np.arange(SPAN * unit + 1, dtype=np.float64)
    return np.floor(ONE * _exp(-(d * d) / k2) / 5.0 + 0.5).astype(np.int64)


def _exp(x):
    """exp of each value, by math.exp (the C library's, as the single values
    were before), not numpy's own."""
    return np.array([math.exp(v) for v in x.tolist()], dtype=np.float64)


@njit
def _bilateral_rows(src, dst, xdim, ydim, y0, y1, ws, wr):
    size = 2 * RADIUS + 1
    for y in range(y0, y1):
        ylo = max(0, y - RADIUS)
        yhi = min(ydim - 1, y + RADIUS)
        for x in range(xdim):
            xlo = max(0, x - RADIUS)
            xhi = min(xdim - 1, x + RADIUS)
            centre = src[y * xdim + x]
            sum_w = 0
            sum_v = 0
            for ny in range(ylo, yhi + 1):
                row = (ny - y + RADIUS) * size - x + RADIUS
                for nx in range(xlo, xhi + 1):
                    v = src[ny * xdim + nx]
                    w = ws[row + nx] * wr[abs(v - centre)]
                    sum_w += w
                    sum_v += w * v
            dst[y * xdim + x] = (2 * sum_v + sum_w) // (2 * sum_w)     # (floors, as Math.floorDiv)


@njit
def _anisotropic_rows(a, b, xdim, ydim, y0, y1, step):
    end = len(step) - 1   # (the largest difference the table has: SPAN times the unit)
    for y in range(y0, y1):
        for x in range(xdim):
            k = y * xdim + x
            v = a[k]
            total = 0
            if y > 0:
                d = a[k - xdim] - v
                total += step[min(end, (abs(d) + 128) >> 8)] * d
            if y < ydim - 1:
                d = a[k + xdim] - v
                total += step[min(end, (abs(d) + 128) >> 8)] * d
            if x > 0:
                d = a[k - 1] - v
                total += step[min(end, (abs(d) + 128) >> 8)] * d
            if x < xdim - 1:
                d = a[k + 1] - v
                total += step[min(end, (abs(d) + 128) >> 8)] * d
            b[k] = v + ((total + ONE // 2) >> 12)


def _rows(ydim, threads, body):
    """body(y0, y1) for threads ranges of rows, at the same time."""
    parts = max(1, min(threads, ydim))
    vs.parallel(parts, lambda p: body(ydim * p // parts, ydim * (p + 1) // parts))


def bilateral(src, xdim, ydim, level, threads, unit=1):
    """The bilateral filter on one channel (int64 array)."""
    ws, wr = spatial_weights(), range_weights(level, unit)
    src = np.ascontiguousarray(src, dtype=np.int64)
    dst = np.empty_like(src)
    _rows(ydim, threads, lambda y0, y1: _bilateral_rows(src, dst, xdim, ydim, y0, y1, ws, wr))
    return dst


def anisotropic(src, xdim, ydim, level, lo, hi, threads, unit=1):
    """Anisotropic diffusion on one channel (int64 array): level passes, in
    256ths, then rounded and kept from lo to hi."""
    step = step_weights(level, unit)
    u = [np.asarray(src, dtype=np.int64) * 256, np.empty(len(src), dtype=np.int64)]
    for p in range(level):
        a, b = u[p & 1], u[(p + 1) & 1]
        _rows(ydim, threads, lambda y0, y1, a=a, b=b: _anisotropic_rows(a, b, xdim, ydim, y0, y1, step))
    return np.clip((u[level & 1] + 128) >> 8, lo, hi)


def smooth(rgb, xdim, ydim, bilateral_levels, anisotropic_levels, threads=None, depth=8):
    """Red, green and blue (three flat int64 arrays, 0 to 255), smoothed
    (SmoothMapper.smooth): G, G - R and G - B, each through the bilateral
    filter at its bilateral level, then anisotropic diffusion at its
    anisotropic level (0: that one not used), then red and blue rebuilt from
    them, kept to 0 to 255. rgb itself if every level is 0. Deeper values
    (depth 9 to 16; 0 to 2^depth - 1) are smoothed in the square-root
    domain (smooth_deep)."""
    if max(bilateral_levels) <= 0 and max(anisotropic_levels) <= 0:
        return rgb
    threads = threads or os.cpu_count() or 1
    if depth > 8:
        return smooth_deep(rgb, xdim, ydim, bilateral_levels, anisotropic_levels, threads, depth)
    g = np.asarray(rgb[1], dtype=np.int64)
    ch = [g, g - np.asarray(rgb[0], dtype=np.int64), g - np.asarray(rgb[2], dtype=np.int64)]
    for c in range(3):
        lo = 0 if c == 0 else -255
        if bilateral_levels[c] > 0:
            ch[c] = bilateral(ch[c], xdim, ydim, min(bilateral_levels[c], MAX_LEVEL), threads)
        if anisotropic_levels[c] > 0:
            ch[c] = anisotropic(ch[c], xdim, ydim, min(anisotropic_levels[c], MAX_LEVEL), lo, 255, threads)
    return [np.clip(ch[0] - ch[1], 0, 255), ch[0].copy(), np.clip(ch[0] - ch[2], 0, 255)]


def smooth_deep(rgb, xdim, ydim, bilateral_levels, anisotropic_levels, threads, depth):
    """smooth for a deep image (SmoothMapper.smoothDeep): into the
    square-root domain, G, G - R and G - B smoothed there as 8-bit values
    scaled by unit, red and blue rebuilt (kept to 0 to S), and back."""
    top, unit = (1 << depth) - 1, 1 << (depth - 7)
    span = 255 * unit
    root = root_table(depth)
    t = [root[np.clip(np.asarray(v, dtype=np.int64), 0, top)] for v in rgb]
    ch = [t[1], t[1] - t[0], t[1] - t[2]]
    for c in range(3):
        lo = 0 if c == 0 else -span
        if bilateral_levels[c] > 0:
            ch[c] = bilateral(ch[c], xdim, ydim, min(bilateral_levels[c], MAX_LEVEL), threads, unit)
        if anisotropic_levels[c] > 0:
            ch[c] = anisotropic(ch[c], xdim, ydim, min(anisotropic_levels[c], MAX_LEVEL), lo, span, threads, unit)
    return [square(np.clip(ch[0] - ch[1], 0, span), top, span), square(ch[0], top, span),
            square(np.clip(ch[0] - ch[2], 0, span), top, span)]


def root_table(depth):
    """Into the square-root domain: for each value v, 0 to top = 2^depth - 1,
    round(S sqrt(v / top)), S = 255 unit."""
    top, span = (1 << depth) - 1, 255 << (depth - 7)
    v = np.arange(top + 1, dtype=np.float64)
    return np.floor(span * np.sqrt(v / top) + 0.5).astype(np.int64)   # (sqrt and / are IEEE, the same everywhere)


def square(t, top, span):
    """Out of the square-root domain: round(top t^2 / S^2), in integers (halves up)."""
    t = np.asarray(t, dtype=np.int64)
    s2 = span * span
    return (2 * top * t * t + s2) // (2 * s2)
