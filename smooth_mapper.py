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


def range_weights(level):
    """The bilateral filter's range weights at a level, for differences 0 to SPAN."""
    sigma = float(level * level)
    r2 = 2.0 * sigma * sigma
    return np.array([math.floor(ONE * math.exp(-float(d * d) / r2) + 0.5) for d in range(SPAN + 1)], dtype=np.int64)


def step_weights(level):
    """Anisotropic diffusion's step weights at a level (lambda 0.2), for
    differences 0 to SPAN."""
    k = 3 * level + 5
    k2 = float(k * k)
    return np.array([math.floor(ONE * math.exp(-float(d * d) / k2) / 5.0 + 0.5) for d in range(SPAN + 1)], dtype=np.int64)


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
    for y in range(y0, y1):
        for x in range(xdim):
            k = y * xdim + x
            v = a[k]
            total = 0
            if y > 0:
                d = a[k - xdim] - v
                total += step[min(SPAN, (abs(d) + 128) >> 8)] * d
            if y < ydim - 1:
                d = a[k + xdim] - v
                total += step[min(SPAN, (abs(d) + 128) >> 8)] * d
            if x > 0:
                d = a[k - 1] - v
                total += step[min(SPAN, (abs(d) + 128) >> 8)] * d
            if x < xdim - 1:
                d = a[k + 1] - v
                total += step[min(SPAN, (abs(d) + 128) >> 8)] * d
            b[k] = v + ((total + ONE // 2) >> 12)


def _rows(ydim, threads, body):
    """body(y0, y1) for threads ranges of rows, at the same time."""
    parts = max(1, min(threads, ydim))
    vs.parallel(parts, lambda p: body(ydim * p // parts, ydim * (p + 1) // parts))


def bilateral(src, xdim, ydim, level, threads):
    """The bilateral filter on one channel (int64 array)."""
    ws, wr = spatial_weights(), range_weights(level)
    src = np.ascontiguousarray(src, dtype=np.int64)
    dst = np.empty_like(src)
    _rows(ydim, threads, lambda y0, y1: _bilateral_rows(src, dst, xdim, ydim, y0, y1, ws, wr))
    return dst


def anisotropic(src, xdim, ydim, level, lo, hi, threads):
    """Anisotropic diffusion on one channel (int64 array): level passes, in
    256ths, then rounded and kept from lo to hi."""
    step = step_weights(level)
    u = [np.asarray(src, dtype=np.int64) * 256, np.empty(len(src), dtype=np.int64)]
    for p in range(level):
        a, b = u[p & 1], u[(p + 1) & 1]
        _rows(ydim, threads, lambda y0, y1, a=a, b=b: _anisotropic_rows(a, b, xdim, ydim, y0, y1, step))
    return np.clip((u[level & 1] + 128) >> 8, lo, hi)


def smooth(rgb, xdim, ydim, bilateral_levels, anisotropic_levels, threads=None):
    """Red, green and blue (three flat int64 arrays, 0 to 255), smoothed
    (SmoothMapper.smooth): G, G - R and G - B, each through the bilateral
    filter at its bilateral level, then anisotropic diffusion at its
    anisotropic level (0: that one not used), then red and blue rebuilt from
    them, kept to 0 to 255. rgb itself if every level is 0."""
    if max(bilateral_levels) <= 0 and max(anisotropic_levels) <= 0:
        return rgb
    threads = threads or os.cpu_count() or 1
    g = np.asarray(rgb[1], dtype=np.int64)
    ch = [g, g - np.asarray(rgb[0], dtype=np.int64), g - np.asarray(rgb[2], dtype=np.int64)]
    for c in range(3):
        lo = 0 if c == 0 else -255
        if bilateral_levels[c] > 0:
            ch[c] = bilateral(ch[c], xdim, ydim, min(bilateral_levels[c], MAX_LEVEL), threads)
        if anisotropic_levels[c] > 0:
            ch[c] = anisotropic(ch[c], xdim, ydim, min(anisotropic_levels[c], MAX_LEVEL), lo, 255, threads)
    return [np.clip(ch[0] - ch[1], 0, 255), ch[0].copy(), np.clip(ch[0] - ch[2], 0, 255)]
