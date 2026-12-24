"""
arw_demosaic.py version 1.0 -- ArwDemosaic.java for Python.

Turns an ARW's raw sensor values (arw_reader.py) into red, green and blue
images, keeping the sensor's precision, and writes them as a 16-bit PNG:
the same file, byte for byte, as the Java version writes (given the same
zlib; the pixels are the same whatever the zlib).

The steps: take off the black level, optionally apply the camera's white
balance, clip at the full-well value, and fill in each well's two missing
colours by Malvar, He and Cutler's gradient-corrected interpolation (2004):
the neighbours of the colour wanted, corrected by how the well's own colour
changes around it, with fixed 5 x 5 weights. The result of demosaic() is
the camera's own linear colours, over the camera's crop, as three arrays
holding 0 to white_level - black_level (15871 on the A7 IV, so about 14
bits).

By default nothing else is done to the values: no white balance, no colour
matrix, no curve, which is also what compresses best (white balance alone
stretches red and blue by about 2). What's needed to show them right goes
into the PNG instead (write_png): an ICC colour profile (the camera's colour
matrix, with the white balance folded in, and a linear curve), which
colour-managed programs such as Photoshop use to display the image
correctly, and text entries with the camera model, levels, white balance and
matrices for other programs.

to_srgb(), or demosaic() given a matrix, instead turns them into standard
sRGB: the camera's colour matrix and the sRGB curve, as 16-bit values (0 to
65535). Sixteen bits keep every step of the 14-bit data: the curve stretches
the shadows (one raw step there is about 50 output steps) and compresses the
highlights (about 2).

    python3 arw_demosaic.py file.ARW out.png [--white-balance | --srgb | --srgb8]

By default the camera's own linear colours, with only the black level taken
off (values times 4), plus an ICC profile and text entries saying how to
show them; --white-balance also applies the camera's white balance; --srgb
gives standard sRGB (white balance, colour matrix and sRGB curve).
"""

import math
import os
import struct
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, ROUND_HALF_UP

import numpy as np

import arw_reader
from arw_reader import RED, GREEN, BLUE
from numba_support import njit

THREADS = os.cpu_count() or 1


def jround(v):
    """Java's Math.round: the nearest whole number, halves up."""
    return math.floor(v + 0.5)


def java_f6(v):
    """Java's String.format("%.6f", v) (Locale.ROOT): the shortest digits of v, rounded half up."""
    return str(Decimal(repr(float(v))).quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP))


def row_ranges(n, threads=THREADS):
    """0 .. n split into about 4 pieces per thread, as (first, last) pairs."""
    pieces = max(1, min(n, 4 * threads))
    bounds = [n * k // pieces for k in range(pieces + 1)]
    return list(zip(bounds[:-1], bounds[1:]))


# ------------------------------------------------------------------ demosaic

def demosaic(arw, white_balance=None, srgb_from_camera=None):
    """
    Demosaics an ARW's raw values, and if given a colour matrix (from
    srgb_from_camera()) turns them into sRGB in the same pass.

    white_balance is (red, green, blue) multipliers, green 1, or None for
    none; arw.white_balance is the camera's. Returns (red, green, blue),
    uint16 arrays of arw.crop_height x arw.crop_width: linear 0 to
    arw.white_level - arw.black_level, or sRGB 0 to 65535.
    """
    top = arw.white_level - arw.black_level
    mosaic = balanced_mosaic(arw, white_balance)
    converting = srgb_from_camera is not None
    matrix, curve = srgb_converter(srgb_from_camera, top) if converting else (
        np.zeros((3, 3), np.int64), np.zeros(1, np.int64))

    # How to get each colour at each of the four positions of the 2 x 2 pattern.
    kernels = np.zeros((4, 3), dtype=np.int64)
    for p in range(4):
        x, y = p & 1, p >> 1
        for want in (RED, GREEN, BLUE):
            kernels[p, want] = kernel(arw, x, y, want)

    out = np.zeros((3, arw.crop_height, arw.crop_width), dtype=np.uint16)
    with ThreadPoolExecutor(THREADS) as pool:
        list(pool.map(lambda rows: demosaic_rows(mosaic, kernels, arw.crop_left, arw.crop_top, top,
                                                 converting, matrix, curve, out, rows[0], rows[1]),
                      row_ranges(arw.crop_height)))
    return out[0], out[1], out[2]


def balanced_mosaic(arw, white_balance):
    """Black level off, white balance on (in fixed point), clipped: the mosaic the interpolation works on."""
    top = arw.white_level - arw.black_level
    multiplier = np.zeros(4, dtype=np.int64)   # times 4096, for each position of the 2 x 2 pattern
    for p in range(4):
        m = white_balance[arw.color_at(p & 1, p >> 1)] if white_balance is not None else 1
        multiplier[p] = jround(m * 4096)
    mosaic = np.zeros((arw.height, arw.width), dtype=np.int32)
    with ThreadPoolExecutor(THREADS) as pool:
        list(pool.map(lambda rows: balance_rows(arw.data, arw.black_level, top, multiplier, mosaic,
                                                rows[0], rows[1]),
                      row_ranges(arw.height)))
    return mosaic


@njit
def balance_rows(data, black, top, multiplier, mosaic, first, last):
    width = data.shape[1]
    for y in range(first, last):
        m0 = multiplier[(y & 1) * 2]
        m1 = multiplier[(y & 1) * 2 + 1]
        for x in range(width):
            v = ((np.int64(data[y, x]) - black) * (m0 if (x & 1) == 0 else m1) + 2048) >> 12
            mosaic[y, x] = 0 if v < 0 else top if v > top else v


# The interpolations: Malvar-He-Cutler weights, times 16 (so the halves are whole numbers).
OWN = 0            # the well's own colour
GREEN_AT_RB = 1    # green at a red or blue well
SIDEWAYS = 2       # red or blue at a green well, from its left and right
UPDOWN = 3         # red or blue at a green well, from above and below
DIAGONAL = 4       # red at a blue well, or blue at a red one

# The same weights as (dx, dy, weight), for wells near the sensor's edge:
# WEIGHTS[kernel, i], WEIGHT_COUNTS[kernel] of them.
_WEIGHT_LISTS = [
    [(0, 0, 16)],
    [(0, 0, 8), (-1, 0, 4), (1, 0, 4), (0, -1, 4), (0, 1, 4),
     (-2, 0, -2), (2, 0, -2), (0, -2, -2), (0, 2, -2)],
    [(0, 0, 10), (-1, 0, 8), (1, 0, 8),
     (-2, 0, -2), (2, 0, -2), (-1, -1, -2), (1, -1, -2), (-1, 1, -2), (1, 1, -2),
     (0, -2, 1), (0, 2, 1)],
    [(0, 0, 10), (0, -1, 8), (0, 1, 8),
     (0, -2, -2), (0, 2, -2), (-1, -1, -2), (1, -1, -2), (-1, 1, -2), (1, 1, -2),
     (-2, 0, 1), (2, 0, 1)],
    [(0, 0, 12), (-1, -1, 4), (1, -1, 4), (-1, 1, 4), (1, 1, 4),
     (-2, 0, -3), (2, 0, -3), (0, -2, -3), (0, 2, -3)]]
WEIGHTS = np.zeros((5, 11, 3), dtype=np.int64)
WEIGHT_COUNTS = np.array([len(w) for w in _WEIGHT_LISTS], dtype=np.int64)
for _k, _list in enumerate(_WEIGHT_LISTS):
    WEIGHTS[_k, :len(_list)] = _list


def kernel(arw, x, y, want):
    """Which interpolation gives colour `want` at a well at (x, y)."""
    own = arw.color_at(x, y)
    if own == want:
        return OWN
    if want == GREEN:
        return GREEN_AT_RB
    if own != GREEN:
        return DIAGONAL
    return SIDEWAYS if arw.color_at(x + 1, y) == want else UPDOWN


@njit
def weighted(m, y, x, kernel):
    """An interpolation at (x, y), at least 2 wells from every edge (the weights written out)."""
    c = m[y, x]
    if kernel == OWN:
        return c
    if kernel == GREEN_AT_RB:
        return (8 * c + 4 * (m[y, x - 1] + m[y, x + 1] + m[y - 1, x] + m[y + 1, x])
                - 2 * (m[y, x - 2] + m[y, x + 2] + m[y - 2, x] + m[y + 2, x]) + 8) >> 4
    if kernel == SIDEWAYS:
        return (10 * c + 8 * (m[y, x - 1] + m[y, x + 1]) - 2 * (m[y, x - 2] + m[y, x + 2])
                - 2 * (m[y - 1, x - 1] + m[y - 1, x + 1] + m[y + 1, x - 1] + m[y + 1, x + 1])
                + m[y - 2, x] + m[y + 2, x] + 8) >> 4
    if kernel == UPDOWN:
        return (10 * c + 8 * (m[y - 1, x] + m[y + 1, x]) - 2 * (m[y - 2, x] + m[y + 2, x])
                - 2 * (m[y - 1, x - 1] + m[y - 1, x + 1] + m[y + 1, x - 1] + m[y + 1, x + 1])
                + m[y, x - 2] + m[y, x + 2] + 8) >> 4
    # DIAGONAL
    return (12 * c + 4 * (m[y - 1, x - 1] + m[y - 1, x + 1] + m[y + 1, x - 1] + m[y + 1, x + 1])
            - 3 * (m[y, x - 2] + m[y, x + 2] + m[y - 2, x] + m[y + 2, x]) + 8) >> 4


@njit
def mirror(i, size):
    """A coordinate reflected back inside 0 .. size - 1, keeping the colour pattern (steps of 2)."""
    if i < 0:
        return i + 2 * ((1 - i) // 2)
    if i >= size:
        return i - 2 * ((i - size + 2) // 2)
    return i


@njit
def weighted_at_edge(m, y, x, kernel, weights, counts):
    """The same, for a well near the edge: neighbours outside are reflected back in."""
    height, width = m.shape
    total = 0
    for k in range(counts[kernel]):
        total += weights[kernel, k, 2] * m[mirror(y + weights[kernel, k, 1], height),
                                           mirror(x + weights[kernel, k, 0], width)]
    return (total + 8) >> 4


@njit
def demosaic_rows(mosaic, kernels, crop_left, crop_top, top, converting, matrix, curve, out, first, last):
    height, width = mosaic.shape
    out_width = out.shape[2]
    rgb = np.zeros(3, dtype=np.int64)
    for row in range(first, last):
        y = crop_top + row
        row_inside = y >= 2 and y < height - 2
        for col in range(out_width):
            x = crop_left + col
            p = (y & 1) * 2 + (x & 1)
            for c in range(3):
                if row_inside and x >= 2 and x < width - 2:
                    v = weighted(mosaic, y, x, kernels[p, c])
                else:
                    v = weighted_at_edge(mosaic, y, x, kernels[p, c], WEIGHTS, WEIGHT_COUNTS)
                rgb[c] = 0 if v < 0 else top if v > top else v
            if converting:
                convert_pixel(rgb[0], rgb[1], rgb[2], matrix, curve, out, row, col)
            else:
                for c in range(3):
                    out[c, row, col] = rgb[c]


# --------------------------------------------------------------------- colour

# Camera colour matrices by model: XYZ (D65) to the camera's colours, times
# 10000, as Adobe's DNG Converter has them; Sony's cameras, from LibRaw's
# table (src/tables/colordata.cpp), in its order. As in LibRaw, a model takes
# the first entry its name starts with, so "DSC-RX100M" covers the RX100 II
# to V, and the RX100 VI's own entry comes before it. (The DSC-F828, with four
# colours, is left out.)
CAMERA_FROM_XYZ = (
    ("DSC-R1", (8512, -2641, -694, -8042, 15670, 2526, -1821, 2117, 7414)),
    ("DSC-V3", (7511, -2571, -692, -7894, 15088, 3060, -948, 1111, 8128)),
    ("DSC-HX9", (13076, -5686, -1481, -4027, 12851, 1251, -167, 725, 4937)),
    ("ZV-1", (8280, -2987, -703, -3531, 11645, 2133, -550, 1542, 5312)),
    ("ZV-E10M2", (6972, -2408, -600, -4330, 12101, 2515, -388, 1277, 5847)),
    ("ZV-E10", (6355, -2067, -490, -3653, 11542, 2400, -406, 1258, 5506)),
    ("ZV-E1", (6912, -2127, -469, -4470, 12175, 2587, -398, 1478, 6492)),
    ("DSC-RX100M7", (10315, -4390, -937, -4859, 12734, 2365, -734, 1537, 5997)),
    ("DSC-RX100M6", (7325, -2321, -596, -3494, 11674, 2055, -668, 1562, 5031)),
    ("DSC-RX100M5A", (11176, -4700, -965, -4004, 12184, 2032, -763, 1726, 5876)),
    ("DSC-RX100M", (6596, -2079, -562, -4782, 13016, 1933, -970, 1581, 5181)),
    ("DSC-RX100", (8651, -2754, -1057, -3464, 12207, 1373, -568, 1398, 4434)),
    ("DSC-RX10M4", (7699, -2566, -629, -2967, 11270, 1928, -378, 1286, 4807)),
    ("DSC-RX10", (6679, -1825, -745, -5047, 13256, 1953, -1580, 2422, 5183)),
    ("DSC-RX1RM3", (9034, -3490, -777, -4004, 11841, 2448, -484, 1352, 5552)),
    ("DSC-RX1RM2", (6629, -1900, -483, -4618, 12349, 2550, -622, 1381, 6514)),
    ("DSC-RX1R", (6344, -1612, -462, -4863, 12477, 2681, -865, 1786, 6899)),
    ("DSC-RX1", (6344, -1612, -462, -4863, 12477, 2681, -865, 1786, 6899)),
    ("DSC-RX0", (9396, -3507, -843, -2497, 11111, 1572, -343, 1355, 5089)),
    ("DSLR-A290", (6038, -1484, -579, -9145, 16746, 2512, -875, 746, 7218)),
    ("DSLR-A2", (9847, -3091, -928, -8485, 16345, 2225, -715, 595, 7103)),
    ("DSLR-A300", (9847, -3091, -928, -8485, 16345, 2225, -715, 595, 7103)),
    ("DSLR-A330", (9847, -3091, -929, -8485, 16346, 2225, -714, 595, 7103)),
    ("DSLR-A3", (6038, -1484, -579, -9145, 16746, 2512, -875, 746, 7218)),
    ("DSLR-A450", (4950, -580, -103, -5228, 12542, 3029, -709, 1435, 7371)),
    ("DSLR-A580", (5932, -1492, -411, -4813, 12285, 2856, -741, 1524, 6739)),
    ("DSLR-A500", (6046, -1127, -278, -5574, 13076, 2786, -691, 1419, 7625)),
    ("DSLR-A5", (4950, -580, -103, -5228, 12542, 3029, -709, 1435, 7371)),
    ("DSLR-A700", (5775, -805, -359, -8574, 16295, 2391, -1943, 2341, 7249)),
    ("DSLR-A850", (5413, -1162, -365, -5665, 13098, 2866, -608, 1179, 8440)),
    ("DSLR-A900", (5209, -1072, -397, -8845, 16120, 2919, -1618, 1803, 8654)),
    ("DSLR-A", (5209, -1072, -397, -8845, 16120, 2919, -1618, 1803, 8654)),
    ("ILCA-68", (6435, -1903, -536, -4722, 12449, 2550, -663, 1363, 6517)),
    ("ILCA-77M2", (5991, -1732, -443, -4100, 11989, 2381, -704, 1467, 5992)),
    ("ILCA-99M2", (6660, -1918, -471, -4613, 12398, 2485, -649, 1433, 6447)),
    ("ILCE-1M2", (10058, -4074, -932, -4777, 12731, 2274, -544, 1282, 6102)),
    ("ILCE-1", (8161, -2947, -739, -4811, 12668, 2389, -437, 1229, 6524)),
    ("ILCE-7RM6", (11765, -5595, -1192, -3689, 11507, 2485, 51, 681, 5731)),
    ("ILCE-7RM5", (8200, -2976, -719, -4296, 12053, 2532, -429, 1282, 5774)),
    ("ILCE-7RM4", (7662, -2686, -660, -5240, 12965, 2530, -796, 1508, 6167)),
    ("ILCE-7RM3", (6640, -1847, -503, -5238, 13010, 2474, -993, 1673, 6527)),
    ("ILCE-7RM2", (6629, -1900, -483, -4618, 12349, 2550, -622, 1381, 6514)),
    ("ILCE-7R", (4913, -541, -202, -6130, 13513, 2906, -1564, 2151, 7183)),
    ("ILCE-7SM3", (6912, -2127, -469, -4470, 12175, 2587, -398, 1478, 6492)),
    ("ILCE-7S", (5838, -1430, -246, -3497, 11477, 2297, -748, 1885, 5778)),
    ("ILCE-7CR", (8200, -2976, -719, -4296, 12053, 2532, -429, 1282, 5774)),
    ("ILCE-7CM2", (7460, -2365, -588, -5687, 13442, 2474, -624, 1156, 6584)),
    ("ILCE-7C", (7374, -2389, -551, -5435, 13162, 2519, -1006, 1795, 6552)),
    ("ILCE-7M5", (9089, -3577, -787, -3563, 11326, 2557, -114, 928, 5904)),
    ("ILCE-7M4", (7460, -2365, -588, -5687, 13442, 2474, -624, 1156, 6584)),
    ("ILCE-7M3", (7374, -2389, -551, -5435, 13162, 2519, -1006, 1795, 6552)),
    ("ILCE-7", (5271, -712, -347, -6153, 13653, 2763, -1601, 2366, 7242)),
    ("ILCE-9M3", (9811, -3908, -752, -3704, 11577, 2417, -73, 950, 5980)),
    ("ILCE-9", (6389, -1703, -378, -4562, 12265, 2587, -670, 1489, 6550)),
    ("ILCE-6100", (7657, -2847, -607, -4083, 11966, 2389, -684, 1418, 5844)),
    ("ILCE-6300", (5973, -1695, -419, -3826, 11797, 2293, -639, 1398, 5789)),
    ("ILCE-6400", (7657, -2847, -607, -4083, 11966, 2389, -684, 1418, 5844)),
    ("ILCE-6500", (5973, -1695, -419, -3826, 11797, 2293, -639, 1398, 5789)),
    ("ILCE-6600", (7657, -2847, -607, -4083, 11966, 2389, -684, 1418, 5844)),
    ("ILCE-6700", (6972, -2408, -600, -4330, 12101, 2515, -388, 1277, 5847)),
    ("ILCE-", (5991, -1456, -455, -4764, 12135, 2980, -707, 1425, 6701)),
    ("ILME-FX2", (7460, -2365, -588, -5687, 13442, 2474, -624, 1156, 6584)),
    ("ILME-FX30", (6972, -2408, -600, -4330, 12101, 2515, -388, 1277, 5847)),
    ("ILME-FX3", (6912, -2127, -469, -4470, 12175, 2587, -398, 1478, 6492)),
    ("ILX-LR1", (8200, -2976, -719, -4296, 12053, 2532, -429, 1282, 5774)),
    ("NEX-5N", (5991, -1456, -455, -4764, 12135, 2980, -707, 1425, 6701)),
    ("NEX-5R", (6129, -1545, -418, -4930, 12490, 2743, -977, 1693, 6615)),
    ("NEX-5T", (6129, -1545, -418, -4930, 12490, 2743, -977, 1693, 6615)),
    ("NEX-5", (6549, -1550, -436, -4880, 12435, 2753, -854, 1868, 6976)),
    ("NEX-3N", (6129, -1545, -418, -4930, 12490, 2743, -977, 1693, 6615)),
    ("NEX-3", (6549, -1550, -436, -4880, 12435, 2753, -854, 1868, 6976)),
    ("NEX-6", (6129, -1545, -418, -4930, 12490, 2743, -977, 1693, 6615)),
    ("NEX-7", (5491, -1192, -363, -4951, 12342, 2948, -911, 1722, 7192)),
    ("NEX-VG30", (6129, -1545, -418, -4930, 12490, 2743, -977, 1693, 6615)),
    ("NEX-VG900", (6344, -1612, -462, -4863, 12477, 2681, -865, 1786, 6899)),
    ("NEX-", (5991, -1456, -455, -4764, 12135, 2980, -707, 1425, 6701)),
    ("SLT-A33", (6069, -1221, -366, -5221, 12779, 2734, -1024, 2066, 6834)),
    ("SLT-A35", (5986, -1618, -415, -4557, 11820, 3120, -681, 1404, 6971)),
    ("SLT-A37", (5991, -1456, -455, -4764, 12135, 2980, -707, 1425, 6701)),
    ("SLT-A55", (5932, -1492, -411, -4813, 12285, 2856, -741, 1524, 6739)),
    ("SLT-A5", (5991, -1456, -455, -4764, 12135, 2980, -707, 1425, 6701)),
    ("SLT-A65", (5491, -1192, -363, -4951, 12342, 2948, -911, 1722, 7192)),
    ("SLT-A77", (5491, -1192, -363, -4951, 12342, 2948, -911, 1722, 7192)),
    ("SLT-A99", (6344, -1612, -462, -4863, 12477, 2681, -865, 1786, 6899)),
    ("SLT-A", (5986, -1618, -415, -4557, 11820, 3120, -681, 1404, 6971)),
    ("MODEL-NAME", (5491, -1192, -363, -4951, 12342, 2948, -911, 1722, 7192)),
)


def table_entry(model):
    """The table's matrix for a model: the first entry the name starts with; None if none."""
    for name, coefficients in CAMERA_FROM_XYZ:
        if model and model.startswith(name):
            return coefficients
    return None

# sRGB's (and BT.709's) red, green and blue in XYZ, D65 white.
XYZ_FROM_SRGB = ((0.412453, 0.357580, 0.180423),
                 (0.212671, 0.715160, 0.072169),
                 (0.019334, 0.119193, 0.950227))

# Bradford adaptation from D65 to D50, the white of ICC profiles.
D50_FROM_D65 = ((1.0478112, 0.0228866, -0.0501270),
                (0.0295424, 0.9904844, -0.0170491),
                (-0.0092345, 0.0150436, 0.7521316))


def srgb_from_camera(model):
    """
    The matrix taking a camera's white-balanced colours to linear sRGB: the
    inverse of sRGB-to-camera, each row of that scaled so white stays white
    (as dcraw and LibRaw do). None for a camera not in the table.
    """
    coefficients = table_entry(model)
    if coefficients is None:
        return None
    return srgb_from_camera_matrix([c / 10000.0 for c in coefficients])


def srgb_from_camera_matrix(camera_from_xyz_matrix):
    """
    The same, from a camera colour matrix itself (XYZ, D65, to the camera's
    colours, row by row, 9 numbers; such as a DNG's ColorMatrix).
    """
    camera_from_srgb = [[0.0] * 3 for _ in range(3)]
    for i in range(3):
        row_sum = 0.0
        for j in range(3):
            for k in range(3):
                camera_from_srgb[i][j] += camera_from_xyz_matrix[3 * i + k] * XYZ_FROM_SRGB[k][j]
            row_sum += camera_from_srgb[i][j]
        for j in range(3):
            camera_from_srgb[i][j] /= row_sum
    return invert(camera_from_srgb)


def invert(m):
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    return [[(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
            [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
            [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det]]


def multiply(a, b):
    c = [[0.0] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            for k in range(3):
                c[i][j] += a[i][k] * b[k][j]
    return c


def camera_from_xyz(model):
    """The camera's colour matrix as the table has it (XYZ D65 to camera, times 10000), or None."""
    coefficients = table_entry(model)
    return list(coefficients) if coefficients is not None else None


def icc_profile(srgb_from_camera_matrix, white_balance, full_scale, description):
    """
    An ICC colour profile (version 2.1, matrix and linear curves) for the
    values as written: what a PNG value of 0 to 65535 in each channel means
    in colour. white_balance is the white balance still to be applied to the
    values (red, green, blue), or None if it has been; full_scale is the PNG
    value of the camera's full scale (top * scale).
    """
    # PNG value v (0 to 1) -> balanced camera value -> linear sRGB -> XYZ D65 -> XYZ D50.
    balance = white_balance if white_balance is not None else (1, 1, 1)
    to_camera = 65535.0 / full_scale
    xyz = multiply(D50_FROM_D65, multiply(XYZ_FROM_SRGB, srgb_from_camera_matrix))
    columns = [[xyz[k][c] * balance[c] * to_camera for k in range(3)] for c in range(3)]

    tags = ("desc", "cprt", "wtpt", "rXYZ", "gXYZ", "bXYZ", "rTRC", "gTRC", "bTRC")
    table_at = 128
    data = bytearray()   # what follows the tag table
    data_at = table_at + 4 + 12 * len(tags)
    where = []

    def align():
        while (data_at + len(data)) % 4 != 0:
            data.append(0)

    # desc: textDescriptionType (ASCII name, empty Unicode and ScriptCode parts)
    name = (description + "\0").encode("ascii")
    start = len(data)
    data.extend(b"desc" + struct.pack(">II", 0, len(name)) + name)
    data.extend(struct.pack(">IIHB", 0, 0, 0, 0) + bytes(67))
    where.append((data_at + start, len(data) - start))
    align()
    # cprt: textType
    start = len(data)
    data.extend(b"text" + struct.pack(">I", 0) + b"No copyright, use freely\0")
    where.append((data_at + start, len(data) - start))
    align()
    # wtpt and the three columns: XYZType
    for values in ((0.9642, 1.0, 0.8249), columns[0], columns[1], columns[2]):
        where.append((data_at + len(data), 20))
        data.extend(b"XYZ " + struct.pack(">I", 0))
        data.extend(struct.pack(">3i", *(jround(v * 65536) for v in values)))
    # one linear curve (curveType with no points), shared by all three channels
    curve_at = data_at + len(data)
    data.extend(b"curv" + struct.pack(">II", 0, 0))
    where.extend([(curve_at, 12)] * 3)
    size = data_at + len(data)

    header = bytearray(128)
    struct.pack_into(">I", header, 0, size)
    struct.pack_into(">I", header, 8, 0x02100000)   # version 2.1
    header[12:24] = b"mntrRGB XYZ "                  # display class, RGB data, XYZ connection space
    struct.pack_into(">HHH", header, 24, 2026, 1, 1)
    header[36:40] = b"acsp"
    struct.pack_into(">iii", header, 68, jround(0.9642 * 65536), 65536, jround(0.8249 * 65536))
    table = struct.pack(">I", len(tags)) + b"".join(
        tag.encode("ascii") + struct.pack(">II", at, length) for tag, (at, length) in zip(tags, where))
    return bytes(header) + table + bytes(data)


def srgb_curve(v):
    """The sRGB curve: a linear value 0 to 1 encoded, 0 to 1."""
    return 12.92 * v if v <= 0.0031308 else 1.055 * math.pow(v, 1 / 2.4) - 0.055


# The colour matrix and sRGB curve in integer arithmetic: the matrix in fixed
# point (a linear value of 1 is 2^40), the curve a table of 65537 points,
# output times 256, interpolated between them (within 0.01 of an output step
# of the curve itself).
ONE = 1 << 40
STEPS = 1 << 16


def srgb_converter(matrix, top):
    """The fixed-point matrix and the curve table, for convert_pixel."""
    fixed = np.array([[jround(matrix[c][k] * float(ONE) / top) for k in range(3)] for c in range(3)],
                     dtype=np.int64)
    curve = np.array([jround(65535.0 * 256 * srgb_curve(i / STEPS)) for i in range(STEPS + 1)],
                     dtype=np.int64)
    return fixed, curve


@njit
def convert_pixel(r, g, b, matrix, curve, out, row, col):
    """Converts one pixel's camera colours (0 to top) into out[0..2, row, col]."""
    for c in range(3):
        v = matrix[c, 0] * r + matrix[c, 1] * g + matrix[c, 2] * b   # linear, ONE = full scale
        if v <= 0:
            encoded = 0
        elif v >= ONE:
            encoded = 65535
        else:
            i = v >> 24             # table point below (2^40 / 2^16 = 2^24 per point)
            f = (v >> 12) & 4095    # and how far towards the next, in 4096ths
            t = curve[i] * (4096 - f) + curve[i + 1] * f
            encoded = (t + (1 << 19)) >> 20   # / 4096 / 256, rounded
        out[c, row, col] = encoded


@njit
def convert_rows(camera, matrix, curve, out, first, last):
    for row in range(first, last):
        for col in range(camera.shape[2]):
            convert_pixel(np.int64(camera[0, row, col]), np.int64(camera[1, row, col]),
                          np.int64(camera[2, row, col]), matrix, curve, out, row, col)


def to_srgb(camera, top, srgb_from_camera_matrix):
    """
    Turns the camera's linear colours (from demosaic) into sRGB: the colour
    matrix, values outside 0 to 1 clipped, then the sRGB curve, as 16-bit
    values. camera is (red, green, blue); top is their full scale.
    """
    camera = np.stack(camera)
    matrix, curve = srgb_converter(srgb_from_camera_matrix, top)
    out = np.zeros(camera.shape, dtype=np.uint16)
    with ThreadPoolExecutor(THREADS) as pool:
        list(pool.map(lambda rows: convert_rows(camera, matrix, curve, out, rows[0], rows[1]),
                      row_ranges(camera.shape[1])))
    return out[0], out[1], out[2]


# ------------------------------------------------------------------------ PNG

@njit
def filtered_band(r, g, b, scale, first, last, raw, sample_bytes):
    """Rows first .. last - 1 as PNG lines with filter "up" (each byte minus the one above it), 1 or 2 bytes a sample."""
    width = r.shape[1]
    line_bytes = 1 + width * 3 * sample_bytes
    for y in range(first, last):
        at = (y - first) * line_bytes
        raw[at] = 2
        for x in range(width):
            for c in range(3):
                plane = r if c == 0 else g if c == 1 else b
                v = np.int64(plane[y, x]) * scale
                above = np.int64(plane[y - 1, x]) * scale if y > 0 else 0
                if sample_bytes == 1:
                    raw[at + 1 + x * 3 + c] = (v - above) & 0xff
                else:
                    raw[at + 1 + x * 6 + c * 2] = ((v >> 8) - (above >> 8)) & 0xff
                    raw[at + 2 + x * 6 + c * 2] = (v - above) & 0xff


def to_eight_bits(rgb):
    """sRGB's 16-bit values rounded to 8 bits (0 to 65535 to 0 to 255), for SRGB8."""
    return tuple(((p.astype(np.int64) * 255 + 32767) // 65535).astype(np.uint16) for p in rgb)


def adler32_combine(adler1, adler2, length2):
    """The Adler-32 of two pieces of data joined, from theirs (as zlib's adler32_combine)."""
    base = 65521
    remainder = length2 % base
    sum1 = adler1 & 0xffff
    sum2 = remainder * sum1 % base
    sum1 += (adler2 & 0xffff) + base - 1
    sum2 += ((adler1 >> 16) & 0xffff) + ((adler2 >> 16) & 0xffff) + base - remainder
    if sum1 >= base:
        sum1 -= base
    if sum1 >= base:
        sum1 -= base
    if sum2 >= base << 1:
        sum2 -= base << 1
    if sum2 >= base:
        sum2 -= base
    return sum1 | sum2 << 16


def chunk(out, kind, data):
    name = kind.encode("ascii")
    out.write(struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data)))


def write_png(path, rgb, width, height, scale, srgb, icc=None, text=None, bits=16):
    """
    Writes (red, green, blue) arrays of height x width as an RGB PNG of
    `bits` (8 or 16) a channel, each value multiplied by `scale` (the result
    must fit in those bits): 1 for
    sRGB values (srgb True: marked sRGB, and no profile is written), 4 for
    linear values (marked gamma 1). icc is a colour profile for the values
    (from icc_profile), or None; text a dict of keyword: text for tEXt
    entries (Latin-1, keywords up to 79 characters), or None.
    """
    # The pixel data is one zlib stream, deflated in parallel: bands of rows deflated on their own,
    # each ending on a byte boundary (a sync flush), then joined, with the Adler-32 checksums combined.
    r, g, b = rgb
    band_rows = 64
    bands = (height + band_rows - 1) // band_rows

    def deflate(k):
        first, last = k * band_rows, min(height, (k + 1) * band_rows)
        raw = np.zeros((last - first) * (1 + width * 3 * (bits // 8)), dtype=np.uint8)
        filtered_band(r, g, b, scale, first, last, raw, bits // 8)
        deflater = zlib.compressobj(6, zlib.DEFLATED, -15)   # raw deflate: the zlib wrapper is added once
        data = deflater.compress(raw)
        data += deflater.flush(zlib.Z_FINISH if k == bands - 1 else zlib.Z_SYNC_FLUSH)
        return data, zlib.adler32(raw), raw.size

    with ThreadPoolExecutor(THREADS) as pool:
        results = list(pool.map(deflate, range(bands)))
    checksum = results[0][1]
    for _, adler, length in results[1:]:
        checksum = adler32_combine(checksum, adler, length)

    with open(path, "wb") as out:
        out.write(b"\x89PNG\r\n\x1a\n")
        # 8 or 16 bits per channel, RGB, deflate, adaptive filtering (per line), not interlaced
        chunk(out, "IHDR", struct.pack(">IIBBBBB", width, height, bits, 2, 0, 0, 0))
        if srgb:
            chunk(out, "sRGB", bytes([0]))                      # perceptual rendering intent
            chunk(out, "gAMA", bytes([0, 0, 0xb1, 0x8f]))       # 45455, for readers without sRGB
        else:
            chunk(out, "gAMA", bytes([0, 1, 0x86, 0xa0]))       # 100000: gamma 1, linear
            if icc is not None:
                chunk(out, "iCCP", b"Camera RGB\0\0" + zlib.compress(icc))
        for key, value in (text or {}).items():
            chunk(out, "tEXt", key.encode("latin-1") + b"\0" + value.encode("latin-1"))
        # One IDAT chunk per band (the zlib header in the first, the checksum in the last).
        for k, (data, _, _) in enumerate(results):
            if k == 0:
                data = b"\x78\x9c" + data   # zlib: deflate, 32K window, default compression
            if k == bands - 1:
                data += struct.pack(">I", checksum)
            chunk(out, "IDAT", data)
        chunk(out, "IEND", b"")


# -------------------------------------------------------------------- convert

# What convert() writes.
CAMERA = 0           # the camera's colours as they are
WHITE_BALANCED = 1   # the camera's colours, white-balanced
SRGB = 2             # standard sRGB
SRGB8 = 3            # standard sRGB in 8 bits (SRGB's values, rounded), as a JPEG holds
OUTPUT_NAMES = ("Camera colours, linear (nothing applied)", "Camera colours, linear, white-balanced",
                "sRGB (white balance, colour matrix, sRGB curve)", "sRGB in 8 bits (as a JPEG holds)")


def convert(arw, path, output, upright=False):
    """
    Demosaics an ARW (already read) into a 16-bit PNG, with an ICC profile
    and text entries saying what its values are. output is CAMERA,
    WHITE_BALANCED, SRGB or SRGB8; upright True turns the image as the camera
    says it was held (the file's Orientation tag). Returns what was written,
    in words; raises IOError if the file lacks what the output needs (a
    colour matrix for SRGB and SRGB8, a white balance for all but CAMERA).
    """
    srgb, balance, eight = output in (SRGB, SRGB8), output == WHITE_BALANCED, output == SRGB8
    matrix = srgb_from_camera(arw.model)
    if srgb and matrix is None:
        raise IOError("no colour matrix for " + arw.model + "; the camera's own colours can still be written")
    if (srgb or balance) and arw.white_balance is None:
        raise IOError("the file has no white balance to apply")
    rgb = demosaic(arw, arw.white_balance if srgb or balance else None, matrix if srgb else None)

    top = arw.white_level - arw.black_level
    scale = 1 if srgb else 4
    text = {
        "Source": arw.model,
        "Software": "ArwDemosaic (DeltaEncoder)",
    }
    arw.exif.put_text(text)
    text.update({
        "Description": "sRGB, 8-bit: camera white balance, colour matrix and sRGB curve applied; the 16-bit values rounded"
        if eight else "sRGB, 16-bit: camera white balance, colour matrix and sRGB curve applied" if srgb
        else "Camera RGB, linear, demosaiced; black level subtracted"
             + (", camera white balance applied" if balance else ", no white balance applied")
             + "; PNG value = camera value x %d" % scale,
        "PNG value per camera value": str(scale),
        "White balance applied": "yes" if srgb or balance else "no",
        "Raw black level": str(arw.black_level),
        "Raw white level": str(arw.white_level),
    })
    if arw.white_balance is not None:
        text["Camera white balance"] = " ".join(java_f6(v) for v in arw.white_balance)
    coefficients = camera_from_xyz(arw.model)
    if coefficients is not None:
        text["Camera from XYZ (D65) x 10000"] = " ".join(str(v) for v in coefficients)
        text["Linear sRGB from white-balanced camera RGB"] = " ".join(java_f6(v) for row in matrix for v in row)
    profile = None
    if not srgb and matrix is not None:
        profile = icc_profile(matrix, None if balance else arw.white_balance, top * scale,
                              arw.model + " camera RGB, linear" + (", white-balanced" if balance else ""))
    width, height = arw.crop_width, arw.crop_height
    if upright and arw.orientation != 1:
        rgb = orient(rgb, arw.orientation)
        text["Orientation"] = "turned upright (the file's Orientation %d)" % arw.orientation
        if turns_sideways(arw.orientation):
            width, height = height, width
    if eight:
        rgb = to_eight_bits(rgb)
    write_png(path, rgb, width, height, scale, srgb, profile, text, 8 if eight else 16)
    return "%s: %d x %d, %s" % (path, width, height,
                                "sRGB, 8 bits" if eight else "sRGB" if srgb
                                else "camera colours, linear, white-balanced" if balance else "camera colours, linear")


def turns_sideways(orientation):
    """Whether an orientation (EXIF's, 1 to 8) swaps width and height: 5 to 8."""
    return 5 <= orientation <= 8


def orient(rgb, orientation):
    """
    Turns an image as an Orientation tag (EXIF's) says, so it's upright: 2
    mirrored left to right, 3 turned half, 4 mirrored top to bottom, 5
    transposed, 6 turned a quarter clockwise, 7 transposed the other way, 8
    turned a quarter anticlockwise; 1 (or anything else) as it is. rgb is
    (red, green, blue), each height x width; returns new arrays (width x
    height for 5 to 8), or rgb itself for 1.
    """
    if orientation < 2 or orientation > 8:
        return rgb

    def turn(p):
        if orientation == 2:
            p = p[:, ::-1]
        elif orientation == 3:
            p = p[::-1, ::-1]
        elif orientation == 4:
            p = p[::-1, :]
        elif orientation == 5:
            p = p.T
        elif orientation == 6:
            p = p.T[:, ::-1]      # upright (x, y) is stored (y, height - 1 - x)
        elif orientation == 7:
            p = p.T[::-1, ::-1]   # stored (width - 1 - y, height - 1 - x)
        else:
            p = p.T[::-1, :]      # 8: stored (width - 1 - y, x)
        return np.ascontiguousarray(p)

    return tuple(turn(p) for p in rgb)


def main():
    if len(sys.argv) < 3:
        print("Usage: python3 arw_demosaic.py file.ARW out.png [--white-balance | --srgb | --srgb8]")
        return
    output = CAMERA
    for option in sys.argv[3:]:
        if option == "--white-balance":
            output = WHITE_BALANCED
        elif option == "--srgb":
            output = SRGB
        elif option == "--srgb8":
            output = SRGB8
        else:
            print("Unknown option " + option)
            return
    start = time.perf_counter()
    arw = arw_reader.read(sys.argv[1])
    read = time.perf_counter()
    try:
        done = convert(arw, sys.argv[2], output)
        print("%s; read %.2f s, demosaic and png %.2f s" % (done, read - start, time.perf_counter() - read))
    except IOError as e:
        print(sys.argv[1] + ": " + str(e))


if __name__ == "__main__":
    main()
