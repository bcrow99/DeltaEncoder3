"""
dng_reader.py version 1.0 -- DngReader.java for Python.

Reads the raw sensor values from a DNG file (Adobe's Digital Negative, as
phones, many cameras and Adobe's DNG Converter write), with no raw library,
and puts them in the form arw_demosaic.py works on. The values are
DngReader.java's, exactly.

Two kinds of DNG are read:
  - a colour mosaic (PhotometricInterpretation CFA, a 2 x 2 red, green and
    blue pattern), such as MotionCam's or a camera's: data, one value per
    well, which dng_demosaic.py demosaics as arw_demosaic.py does an ARW;
  - linear raw (PhotometricInterpretation LinearRaw), already demosaiced by
    the camera, such as a Samsung phone's Pro mode: planes, red, green and
    blue at every pixel.
The values can be stored uncompressed (8, 16 or any packed number of bits)
or as lossless JPEG (ITU T.81 process 14, any predictor, in strips or
tiles). Lossy JPEG and JPEG XL DNGs are refused.

The values are put in a standard form, as the DNG specification says to
read them: through the LinearizationTable if there is one, the black level
(BlackLevel with its repeat pattern, BlackLevelDeltaH and DeltaV) taken
off, and the GainMap opcodes of OpcodeList2 applied (the lens shading
correction phones put there for their dark corners); then scaled by 2 to
the shift, the largest power of 2 that keeps the full scale within 14 bits
(as an ARW's), so the gains add no rounding; and clipped to 0 to
white_level. So the black level of what's read is 0. Only the active area
(ActiveArea) is kept; the crop is the DefaultCrop within it. Without gain
maps (or with gains of 1) the values are the file's, exactly, times 2 to
the shift.

What the file says about colour comes with them: the white balance
(AsShotNeutral) and the camera's colour matrix (the ColorMatrix for D65 if
there's one, else the first; with CameraCalibration and AnalogBalance, as
the specification combines them), so no table of cameras is needed.

    python3 dng_reader.py file.dng

prints what was read.

The strips or tiles and the rows of the standard form are worked on by
Numba-compiled code in threads; without Numba it works the same, very
slowly.
"""

import os
import struct
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import exif as exif_module
from arw_reader import RED, GREEN, BLUE, COLOR_NAMES
from numba_support import njit

THREADS = os.cpu_count() or 1


class DngReader:
    """
    A DNG's values in standard form and what goes with them:

      width, height     the active area, in wells (or pixels, for linear raw)
      data              a mosaic's values, a uint16 array of height x width,
                        0 to white_level (black level off); None for linear raw
      planes            linear raw's (red, green, blue), each height x width;
                        None for a mosaic
      white_level       the full scale of what's read: the file's white less
                        black, times 2 to the shift
      black_level       0 (the black level is taken off)
      shift             how many bits the values were scaled up by
      file_black_levels the file's black levels (every value of BlackLevel)
      file_white_level  the file's white level (the first sample's)
      crop_left, crop_top, crop_width, crop_height
                        the camera's crop within the active area (DefaultCrop)
      white_balance     (red, green, blue) multipliers from AsShotNeutral,
                        green 1, or None
      camera_from_xyz   the camera's colour matrix, XYZ (D65) to the
                        camera's colours, row by row (9 numbers), or None
      matrix_illuminant the illuminant of the colour matrix (21 D65,
                        17 standard light A), 0 if none
      model, make       the Model and Make tags, or ""
      gain_maps         how many GainMap opcodes were applied
      storage           how the values were stored, in words
      orientation       how the image is turned (EXIF's 1 to 8), 1 if unsaid
      exif              how the shot was taken (exif.Exif); for a phone camera
                        in LENSES, the focal lengths put right (MotionCam
                        writes the 35 mm figure as the focal length, and no
                        35 mm figure; here they are the lens's own and in 35
                        mm terms, as the phone's own camera app writes them)
      focal_length_written
                        the focal length the file gives, when it was the 35
                        mm figure and exif has the lens's own (0 otherwise)
    """

    def __init__(self):
        self.width = self.height = 0
        self.data = None
        self.planes = None
        self.white_level = 0
        self.black_level = 0
        self.shift = 0
        self.file_black_levels = [0.0]
        self.file_white_level = 0
        self.crop_left = self.crop_top = self.crop_width = self.crop_height = 0
        self.white_balance = None
        self.camera_from_xyz = None
        self.matrix_illuminant = 0
        self.model = ""
        self.make = ""
        self.gain_maps = 0
        self.storage = ""
        self.orientation = 1
        self.exif = exif_module.NONE
        self.focal_length_written = 0.0
        self.pattern = None   # pattern[(y & 1) * 2 + (x & 1)]: RED, GREEN or BLUE (a mosaic's)

    def is_mosaic(self):
        """Whether the DNG is a colour mosaic (to be demosaiced), not linear raw."""
        return self.data is not None

    def color_at(self, x, y):
        """The colour of the filter over the well at (x, y) (a mosaic's): RED, GREEN or BLUE."""
        return self.pattern[(y & 1) * 2 + (x & 1)]


def read(path):
    """Reads a DNG file; raises IOError if it isn't a DNG this module handles."""
    with open(path, "rb") as f:
        file = f.read()
    if len(file) < 8:
        raise IOError(path + ": not a DNG")
    if file[:2] == b"II":
        order = "<"
    elif file[:2] == b"MM":
        order = ">"
    else:
        raise IOError(path + ": not a DNG (not a TIFF file)")
    tiff = Tiff(file, order)
    ifd0 = Ifd(tiff, tiff.int(4))
    if ifd0.values(50706) is None:
        raise IOError(path + ": not a DNG (no DNGVersion)")
    raw = find_raw_ifd(tiff, ifd0)
    if raw is None:
        raise IOError(path + ": no raw image found")

    b = DngReader()
    b.model = ifd0.text(272)
    b.make = ifd0.text(271)
    orientation = int(ifd0.value(274, 1))
    b.orientation = orientation if 1 <= orientation <= 8 else 1
    b.exif, b.focal_length_written = read_exif(tiff, ifd0, b.model)
    photometric = int(raw.value(262, 0))
    mosaic = photometric == 32803
    samples = int(raw.value(277, 1))
    if (samples != 1) if mosaic else (samples != 3):
        raise IOError(path + ": %d samples a pixel not handled" % samples)
    full_width, full_height = int(raw.value(256, 0)), int(raw.value(257, 0))
    if full_width <= 0 or full_height <= 0 or full_width * full_height * samples > 400000000:
        raise IOError(path + ": a size of %d x %d not handled" % (full_width, full_height))

    if mosaic:
        repeat, cfa = raw.values(33421), raw.values(33422)
        if repeat is None or cfa is None or repeat[0] != 2 or repeat[1] != 2 or len(cfa) != 4:
            raise IOError(path + ": not a 2 x 2 colour mosaic")
        plane_color = raw.values(50710)
        pattern = []
        for i in range(4):
            c = int(cfa[i])
            if plane_color is not None and c < len(plane_color):
                c = int(plane_color[c])   # (CFAPlaneColor: which colour each plane number is)
            if c < 0 or c > 2:
                raise IOError(path + ": not a red, green and blue mosaic")
            pattern.append((RED, GREEN, BLUE)[c])
        b.pattern = tuple(pattern)

    # The stored values, every sample, row by row.
    values = np.zeros(full_width * full_height * samples, dtype=np.int32)
    b.storage = read_values(raw, tiff, full_width, full_height, samples, values, path)

    # Linearization, through the table if there is one.
    table = raw.values(50712)
    if table is not None and len(table) > 0:
        lookup = np.array([int(v) for v in table], dtype=np.int32)
        values = lookup[np.minimum(values, len(table) - 1)]

    # The active area, and the camera's crop within it.
    area = raw.values(50829)   # top, left, bottom, right
    top, left, bottom, right = 0, 0, full_height, full_width
    if area is not None and len(area) == 4:
        top, left, bottom, right = (int(v) for v in area)
    if top < 0 or left < 0 or bottom > full_height or right > full_width or bottom - top < 8 or right - left < 8:
        raise IOError(path + ": an active area not handled")
    width, height = right - left, bottom - top
    b.width, b.height = width, height
    crop_origin, crop_size = raw.values(50719), raw.values(50720)
    crop = [0, 0, width, height]
    if crop_origin is not None and crop_size is not None and len(crop_origin) == 2 and len(crop_size) == 2:
        crop = [java_round(crop_origin[0]), java_round(crop_origin[1]), java_round(crop_size[0]), java_round(crop_size[1])]
        if mosaic:
            # (keep the crop on the colour pattern: an even origin)
            crop[0] &= ~1
            crop[1] &= ~1
        if (crop[0] < 0 or crop[1] < 0 or crop[2] <= 0 or crop[3] <= 0
                or crop[0] + crop[2] > width or crop[1] + crop[3] > height):
            crop = [0, 0, width, height]
    b.crop_left, b.crop_top, b.crop_width, b.crop_height = crop
    if mosaic and ((left | top) & 1) != 0:
        # The pattern is the stored image's: move it to the active area's origin.
        b.pattern = tuple(b.pattern[((((p >> 1) + top) & 1) * 2) + (((p & 1) + left) & 1)] for p in range(4))

    # The levels.
    repeat_dim = raw.values(50713)
    repeat_rows = int(repeat_dim[0]) if repeat_dim is not None and len(repeat_dim) == 2 else 1
    repeat_cols = int(repeat_dim[1]) if repeat_dim is not None and len(repeat_dim) == 2 else 1
    black = raw.values(50714)
    if black is None:
        black = [0.0]
    if len(black) != repeat_rows * repeat_cols * samples:
        if len(black) == 1 or len(black) == samples:
            repeat_rows = repeat_cols = 1
        else:
            raise IOError(path + ": BlackLevel doesn't fit its repeat pattern")
    delta_h, delta_v = raw.values(50715), raw.values(50716)
    white = raw.values(50717)
    b.file_black_levels = black
    b.file_white_level = int(white[0]) if white is not None else (1 << int(raw.value(258, 16))) - 1
    whites = [white[min(s, len(white) - 1)] if white is not None else float(b.file_white_level)
              for s in range(samples)]
    black_least = min(black)
    white_most = max([0.0] + list(whites))
    full_range = java_round(white_most - black_least)   # the file's full scale
    if full_range < 1 or full_range > 65535:
        raise IOError(path + ": levels not handled (black %s, white %s)" % (java_double(black_least), java_double(white_most)))
    shift = 0
    while (full_range << (shift + 1)) <= 16383:
        shift += 1
    b.shift = shift
    b.white_level = full_range << shift

    # The gain maps (lens shading), from OpcodeList2.
    maps = read_gain_maps(raw.bytes(51009))
    b.gain_maps = len(maps)

    # Into standard form: (value - black) / (white - black) * gain, at the full scale white_level.
    black_array = np.array(black, dtype=np.float64)
    dh = np.array(delta_h if delta_h is not None else [], dtype=np.float64)
    dv = np.array(delta_v if delta_v is not None else [], dtype=np.float64)
    whites_array = np.array(whites, dtype=np.float64)
    map_ints, map_doubles, map_gains, map_starts = pack_gain_maps(maps)
    out = np.zeros((samples, height, width), dtype=np.uint16)
    bands = [(height * k // (4 * THREADS), height * (k + 1) // (4 * THREADS)) for k in range(4 * THREADS)]
    with ThreadPoolExecutor(THREADS) as pool:
        list(pool.map(lambda band: standard_rows(values, full_width, samples, left, top, black_array,
                                                 repeat_rows, repeat_cols, dh, dv, whites_array, b.white_level,
                                                 map_ints, map_doubles, map_gains, map_starts, out,
                                                 band[0], band[1]), bands))
    if mosaic:
        b.data = out[0]
    else:
        b.planes = (out[0], out[1], out[2])

    # Colour: the white balance and the colour matrix.
    neutral = raw.values(50728)
    if neutral is None:
        neutral = ifd0.values(50728)
    if neutral is not None and len(neutral) == 3 and neutral[0] > 0 and neutral[1] > 0 and neutral[2] > 0:
        b.white_balance = (neutral[1] / neutral[0], 1.0, neutral[1] / neutral[2])
    colour = raw if raw.values(50721) is not None else ifd0
    matrix1, matrix2 = colour.values(50721), colour.values(50722)
    illuminant1, illuminant2 = int(colour.value(50778, 0)), int(colour.value(50779, 0))
    matrix, illuminant, second = matrix1, illuminant1, False
    if matrix2 is not None and len(matrix2) == 9 and illuminant2 == 21 and illuminant1 != 21:
        matrix, illuminant, second = matrix2, illuminant2, True   # the one for D65
    if matrix is not None and len(matrix) == 9:
        # XYZ to camera = AnalogBalance x CameraCalibration x ColorMatrix.
        calibration = colour.values(50724 if second else 50723)
        analog = colour.values(50727)
        m = to_matrix(matrix)
        if calibration is not None and len(calibration) == 9:
            m = multiply(to_matrix(calibration), m)
        if analog is not None and len(analog) == 3:
            m = multiply([[analog[0], 0.0, 0.0], [0.0, analog[1], 0.0], [0.0, 0.0, analog[2]]], m)
        b.camera_from_xyz = [m[i // 3][i % 3] for i in range(9)]
        b.matrix_illuminant = illuminant
    return b


def java_round(v):
    """Java's Math.round: the nearest whole number, halves up."""
    return int(np.floor(v + 0.5))


def java_double(v):
    """A double as Java's Double.toString writes it (enough for the messages here)."""
    return repr(float(v)) if v != int(v) or abs(v) >= 1e7 else "%.1f" % v


# Phone cameras' focal lengths, as the phones' own camera apps write them:
# the model (or the start of its model numbers), the f-number, the focal
# length (mm), and in 35 mm film terms (mm). On these phones each camera has
# an f-number of its own.
LENSES = [
    # Galaxy S24 Ultra: ultra-wide, main, 3x and 5x telephoto
    ("SM-S928", 2.2, 2.2, 13), ("SM-S928", 1.7, 6.3, 23), ("SM-S928", 2.4, 7.9, 69), ("SM-S928", 3.4, 18.6, 115),
    ("Galaxy S24 Ultra", 2.2, 2.2, 13), ("Galaxy S24 Ultra", 1.7, 6.3, 23), ("Galaxy S24 Ultra", 2.4, 7.9, 69),
    ("Galaxy S24 Ultra", 3.4, 18.6, 115),
]


def read_exif(tiff, ifd0, model):
    """
    How the shot was taken: the EXIF tags, from IFD0 or else the EXIF
    directory (phones write either), with a phone camera's focal lengths put
    right (LENSES). Returns (exif.Exif, the focal length written when it was
    the 35 mm figure, else 0).
    """
    at = int(ifd0.value(34665, 0))
    exif = Ifd(tiff, at) if 0 < at and at + 2 <= len(tiff.file) else None
    iso = ifd0.value(34855, exif.value(34855, 0) if exif is not None else 0)
    exposure = ifd0.rational(33434)
    if exposure is None and exif is not None:
        exposure = exif.rational(33434)
    f = ifd0.value(33437, exif.value(33437, 0) if exif is not None else 0)
    focal = ifd0.value(37386, exif.value(37386, 0) if exif is not None else 0)
    focal35 = ifd0.value(41989, exif.value(41989, 0) if exif is not None else 0)
    written = 0.0
    if focal35 <= 0 and focal > 0:
        for name, lens_f, lens_focal, lens_35 in LENSES:
            if not model.startswith(name) or abs(f - lens_f) > 0.05:
                continue
            if abs(focal - lens_35) <= 0.05 * lens_35:
                # The 35 mm figure, written as the focal length.
                written = focal
                focal = lens_focal
                focal35 = lens_35
            elif abs(focal - lens_focal) <= 0.05 * lens_focal:
                focal35 = lens_35
            break
    return exif_module.Exif(int(iso), exposure, float(f), float(focal), int(focal35)), written


def to_matrix(v):
    return [[v[0], v[1], v[2]], [v[3], v[4], v[5]], [v[6], v[7], v[8]]]


def multiply(a, b):
    c = [[0.0] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            for k in range(3):
                c[i][j] += a[i][k] * b[k][j]
    return c


# ---------------------------------------------------------------- standard form

@njit
def standard_rows(values, full_width, samples, left, top, black, repeat_rows, repeat_cols, dh, dv, whites, full,
                  map_ints, map_doubles, map_gains, map_starts, out, first, last):
    """Rows first .. last - 1 of the standard form: (value - black) / (white - black) * gain, at full scale `full`."""
    height, width = out.shape[1], out.shape[2]
    gain = np.empty(width, dtype=np.float64)
    for y in range(first, last):
        for s in range(samples):
            for x in range(width):
                gain[x] = 1.0
            for m in range(map_ints.shape[0]):
                apply_gain_map(map_ints[m], map_doubles[m], map_gains, map_starts[m], gain, y, s, width, height)
            for x in range(width):
                stored = values[((y + top) * full_width + x + left) * samples + s]
                level = black[((y % repeat_rows) * repeat_cols + (x % repeat_cols)) * samples + s]
                if x < dh.shape[0]:
                    level += dh[x]
                if y < dv.shape[0]:
                    level += dv[y]
                scale = full / (whites[s] - level)
                v = (stored - level) * gain[x] * scale
                r = np.int64(np.floor(v + 0.5))
                out[s, y, x] = 0 if r < 0 else full if r > full else r


# ------------------------------------------------------------------ gain maps

def read_gain_maps(opcodes):
    """
    The GainMap opcodes (DNG 1.3) of an opcode list (always big-endian), [] if
    none or every gain is 1. Each is (ints, doubles, gains): top, left,
    bottom, right, plane, planes, row pitch, column pitch, points down,
    points across, map planes; spacing and origin, down and across; the
    gains (float32), points down x points across x map planes.
    """
    maps = []
    if opcodes is None or len(opcodes) < 4:
        return maps
    count = struct.unpack_from(">i", opcodes, 0)[0]
    at = 4
    anything = False
    i = 0
    while i < count and at + 16 <= len(opcodes):
        ident, size = struct.unpack_from(">i", opcodes, at)[0], struct.unpack_from(">i", opcodes, at + 12)[0]
        body = at + 16
        at = body + size
        i += 1
        if ident != 9 or body + 76 > len(opcodes):
            continue
        top, left, bottom, right, plane, planes, row_pitch, col_pitch, points_v, points_h = \
            struct.unpack_from(">10i", opcodes, body)
        spacing_v, spacing_h, origin_v, origin_h = struct.unpack_from(">4d", opcodes, body + 40)
        map_planes = max(1, struct.unpack_from(">i", opcodes, body + 72)[0])
        n = points_v * points_h * map_planes
        if points_v < 1 or points_h < 1 or body + 76 + 4 * n > len(opcodes):
            continue
        gains = np.frombuffer(opcodes, dtype=">f4", count=n, offset=body + 76).astype(np.float64)
        anything = anything or bool(np.any(gains != 1.0))
        maps.append(((top, left, bottom, right, plane, planes, max(1, row_pitch), max(1, col_pitch),
                      points_v, points_h, map_planes), (spacing_v, spacing_h, origin_v, origin_h), gains))
    return maps if anything else []


def pack_gain_maps(maps):
    """The gain maps as arrays, for standard_rows."""
    ints = np.zeros((len(maps), 11), dtype=np.int64)
    doubles = np.zeros((len(maps), 4), dtype=np.float64)
    starts = np.zeros(len(maps), dtype=np.int64)
    gains = []
    at = 0
    for m, (i, d, g) in enumerate(maps):
        ints[m] = i
        doubles[m] = d
        starts[m] = at
        gains.append(g)
        at += len(g)
    return ints, doubles, (np.concatenate(gains) if gains else np.zeros(1, dtype=np.float64)), starts


@njit
def clamp(v, most):
    return 0.0 if v < 0 else float(most) if v > most else v


@njit
def apply_gain_map(ints, doubles, gains, start, gain, y, s, width, height):
    """
    Multiplies row y's gains (for sample s) by one map's, where it applies:
    its area, rows and columns at its pitch, its planes. The map's positions
    are relative, 0 to 1 over the image.
    """
    top, left, bottom, right = ints[0], ints[1], ints[2], ints[3]
    plane, planes, row_pitch, col_pitch = ints[4], ints[5], ints[6], ints[7]
    points_v, points_h, map_planes = ints[8], ints[9], ints[10]
    spacing_v, spacing_h, origin_v, origin_h = doubles[0], doubles[1], doubles[2], doubles[3]
    if y < top or y >= bottom or (y - top) % row_pitch != 0 or s < plane or s >= plane + planes:
        return
    map_plane = min(s - plane, map_planes - 1)
    v = clamp(((y + 0.5) / height - origin_v) / spacing_v, points_v - 1)
    v0 = min(int(v), max(points_v - 2, 0))
    v1 = min(v0 + 1, points_v - 1)
    fv = v - v0
    x = left
    while x < right and x < width:
        h = clamp(((x + 0.5) / width - origin_h) / spacing_h, points_h - 1)
        h0 = min(int(h), max(points_h - 2, 0))
        h1 = min(h0 + 1, points_h - 1)
        fh = h - h0
        g = (gains[start + (v0 * points_h + h0) * map_planes + map_plane] * (1 - fv) * (1 - fh)
             + gains[start + (v1 * points_h + h0) * map_planes + map_plane] * fv * (1 - fh)
             + gains[start + (v0 * points_h + h1) * map_planes + map_plane] * (1 - fv) * fh
             + gains[start + (v1 * points_h + h1) * map_planes + map_plane] * fv * fh)
        gain[x] *= g
        x += col_pitch


# ---------------------------------------------------------------- values

def read_values(raw, tiff, full_width, full_height, samples, values, path):
    """
    Reads the raw IFD's stored values (strips or tiles; uncompressed or
    lossless JPEG) into values, every sample, row by row. Returns how they
    were stored, in words.
    """
    compression = int(raw.value(259, 1))
    bits = int(raw.value(258, 16))
    if compression == 34892:
        raise IOError(path + ": a lossy JPEG DNG (not raw values) is not handled")
    if compression == 52546:
        raise IOError(path + ": a JPEG XL DNG is not handled")
    if compression != 1 and compression != 7:
        raise IOError(path + ": compression %d not handled" % compression)
    if compression == 1 and (bits < 1 or bits > 16):
        raise IOError(path + ": %d bits a sample not handled" % bits)
    if int(raw.value(284, 1)) != 1:
        raise IOError(path + ": separate planes not handled")

    # The pieces: tiles, or strips (each a tile the full width).
    tiled = raw.values(322) is not None
    if tiled:
        piece_width, piece_height = int(raw.value(322, 0)), int(raw.value(323, 0))
        offsets, counts = raw.values(324), raw.values(325)
    else:
        piece_width = full_width
        piece_height = int(min(raw.value(278, full_height), full_height))
        offsets, counts = raw.values(273), raw.values(279)
    if offsets is None or counts is None or len(offsets) != len(counts) or piece_width <= 0 or piece_height <= 0:
        raise IOError(path + ": the image's strips or tiles are missing")
    across = (full_width + piece_width - 1) // piece_width
    down = (full_height + piece_height - 1) // piece_height
    if len(offsets) < across * down:
        raise IOError(path + ": too few strips or tiles")
    file = tiff.file
    file_array = np.frombuffer(file, dtype=np.uint8)
    little = tiff.order == "<"
    grid = values.reshape(full_height, full_width * samples)

    def piece(t):
        start = int(offsets[t])
        end = start + int(counts[t])
        if start < 0 or end > len(file):
            raise IOError("a strip or tile is outside the file")
        x0, y0 = (t % across) * piece_width, (t // across) * piece_height
        out = np.zeros(piece_width * piece_height * samples, dtype=np.int32)
        if compression == 7:
            decode_lossless_jpeg(file, file_array, start, end, out, piece_width * samples, piece_height)
        else:
            unpack(file_array, start, end, out, piece_width * samples, piece_height, bits, little)
        rows = min(piece_height, full_height - y0)
        n = min(piece_width, full_width - x0) * samples
        grid[y0:y0 + rows, x0 * samples:x0 * samples + n] = \
            out.reshape(piece_height, piece_width * samples)[:rows, :n]

    try:
        with ThreadPoolExecutor(THREADS) as pool:
            list(pool.map(piece, range(across * down)))
    except (IOError, ValueError, IndexError) as e:
        raise IOError(path + ": " + str(e))
    pieces = across * down
    words = ("%d tiles" % pieces) if tiled else ("%d strip" % pieces if pieces == 1 else "%d strips" % pieces)
    return "%s, %d bits, %s" % ("lossless JPEG" if compression == 7 else "uncompressed", bits, words)


@njit
def unpack(file, start, end, out, row_values, rows, bits, little):
    """
    Uncompressed values: 8 or 16 bits (16 in the file's byte order), or any
    other number packed big-endian, each row starting on a byte.
    """
    n = out.shape[0]
    if bits == 8:
        i = 0
        while i < n and start + i < end:
            out[i] = file[start + i]
            i += 1
        return
    if bits == 16:
        i = 0
        at = start
        while i < n and at + 1 < end:
            if little:
                out[i] = np.int32(file[at]) | np.int32(file[at + 1]) << 8
            else:
                out[i] = np.int32(file[at]) << 8 | np.int32(file[at + 1])
            i += 1
            at += 2
        return
    row_bytes = (row_values * bits + 7) // 8
    mask = (1 << bits) - 1
    for y in range(rows):
        buffer = np.int64(0)
        count = 0
        at = start + y * row_bytes
        for x in range(row_values):
            while count < bits:
                buffer = (buffer << 8) | (np.int64(file[at]) if at < end else 0)
                at += 1
                count += 8
            count -= bits
            out[y * row_values + x] = np.int32((buffer >> count) & mask)


# -------------------------------------------------------------- lossless JPEG

def decode_lossless_jpeg(file, file_array, start, end, out, row_values, rows):
    """
    Lossless JPEG (ITU T.81, process 14): any components, predictor and
    restart interval. Decodes one JPEG into out: its lines of samples x
    components values each, in order (for a DNG, the strip's or tile's
    values, row by row).
    """
    precision = lines = samples = components = predictor = transform = restart = 0
    tables = [None] * 4
    component_table = [0] * 4
    component_id = [0] * 4
    if file[start] != 0xff or file[start + 1] != 0xd8:
        raise IOError("a tile is not a JPEG")
    at = start + 2
    scan = False
    while at + 4 <= end:
        marker = file[at] << 8 | file[at + 1]
        length = file[at + 2] << 8 | file[at + 3]
        if marker == 0xffc3:   # SOF3: lossless, Huffman
            precision = file[at + 4]
            lines = file[at + 5] << 8 | file[at + 6]
            samples = file[at + 7] << 8 | file[at + 8]
            components = file[at + 9]
            if components < 1 or components > 4:
                raise IOError("%d JPEG components not handled" % components)
            for c in range(components):
                component_id[c] = file[at + 10 + 3 * c]
        elif marker == 0xffc4:   # DHT: one or more Huffman tables
            p = at + 4
            while p < at + 2 + length:
                ident = file[p] & 0x0f
                counts = [0] + [file[p + i] for i in range(1, 17)]
                total = sum(counts)
                if ident < 4:
                    tables[ident] = huffman_lookup(counts, file, p + 17)
                p += 17 + total
        elif marker == 0xffdd:   # DRI: the restart interval
            restart = file[at + 4] << 8 | file[at + 5]
        elif marker == 0xffda:   # SOS: the scan starts after this
            n = file[at + 4]
            for i in range(n):
                ident, table = file[at + 5 + 2 * i], file[at + 6 + 2 * i] >> 4
                for c in range(components):
                    if component_id[c] == ident:
                        component_table[c] = table
            predictor = file[at + 5 + 2 * n]
            transform = file[at + 7 + 2 * n] & 0x0f
            at += 2 + length
            scan = True
            break
        elif marker == 0xffd9:
            break
        at += 2 + length
    if not scan or precision == 0:
        raise IOError("a JPEG without a lossless scan")
    if lines * samples * components != row_values * rows:
        raise IOError("a JPEG of %d x %d x %d doesn't fit its tile" % (samples, lines, components))
    if predictor < 1 or predictor > 7:
        raise IOError("JPEG predictor %d not handled" % predictor)
    lookups = np.zeros((components, 1 << 16), dtype=np.int32)
    for c in range(components):
        if tables[component_table[c]] is None:
            raise IOError("a JPEG Huffman table is missing")
        lookups[c] = tables[component_table[c]]
    decode_scan(file_array, at, end, lookups, out, lines, samples, components, predictor, transform, restart,
                1 << (precision - transform - 1), (1 << precision) - 1)


def huffman_lookup(counts, file, symbols):
    """A Huffman table as a lookup on the next 16 bits: symbol << 8 | code length."""
    lookup = np.zeros(1 << 16, dtype=np.int32)
    code = k = 0
    for length in range(1, 17):
        for _ in range(counts[length]):
            first = code << (16 - length)
            last = min(first + (1 << (16 - length)), 1 << 16)
            if first < last:
                lookup[first:last] = file[symbols + k] << 8 | length
            k += 1
            code += 1
        code <<= 1
    return lookup


@njit
def decode_scan(file, at, end, lookups, out, lines, samples, components, predictor, transform, restart,
                initial, mask):
    """
    The scan: each value predicted (the first of the image or of a restart
    interval from `initial`, the rest of the first line from the left, a
    line's first from above, the others by the predictor), plus a
    Huffman-coded difference. The bits are read through a 64-bit buffer,
    the 0x00 stuffed after each 0xff removed; past the scan's end come zeros.
    """
    buffer = np.uint64(0)   # the next bits, from the top
    count = 0               # how many of them are real
    width = samples * components
    since_restart = 0
    fresh = True    # in the first line of the image or of a restart interval: predicted from the left
    first = True    # the first sample of the image or of a restart interval: from initial
    for line in range(lines):
        row = line * width
        for s in range(samples):
            if restart > 0 and since_restart == restart:
                # What's left in the buffer dropped, the RSTn marker skipped.
                buffer = np.uint64(0)
                count = 0
                while at + 1 < end and not (file[at] == 0xff and 0xd0 <= file[at + 1] <= 0xd7):
                    at += 1
                at += 2
                since_restart = 0
                fresh = True
                first = True
            for c in range(components):
                i = row + s * components + c
                if first:
                    predicted = initial
                elif fresh:
                    predicted = out[i - components]   # the first line: from the left
                elif s == 0:
                    predicted = out[i - width]        # a line's first: from above
                else:
                    ra, rb, rc = out[i - components], out[i - width], out[i - width - components]
                    if predictor == 1:
                        predicted = ra
                    elif predictor == 2:
                        predicted = rb
                    elif predictor == 3:
                        predicted = rc
                    elif predictor == 4:
                        predicted = ra + rb - rc
                    elif predictor == 5:
                        predicted = ra + ((rb - rc) >> 1)
                    elif predictor == 6:
                        predicted = rb + ((ra - rc) >> 1)
                    else:
                        predicted = (ra + rb) >> 1
                # The next difference: a Huffman-coded size, then that many bits, sign-extended.
                if count < 32:
                    while count <= 56:
                        byte = 0
                        if at < end:
                            byte = file[at]
                            if byte == 0xff:
                                following = file[at + 1] if at + 1 < end else 0
                                if following == 0:
                                    at += 2      # stuffed zero
                                else:
                                    byte = 0     # a marker: the data has ended (or a restart comes)
                            else:
                                at += 1
                        buffer |= np.uint64(byte) << np.uint64(56 - count)
                        count += 8
                entry = lookups[c, np.int64(buffer >> np.uint64(48))]
                length = entry & 0xff
                buffer = buffer << np.uint64(length)
                count -= length
                size = entry >> 8
                if size == 0:
                    difference = 0
                elif size == 16:
                    difference = 32768
                else:
                    v = np.int64(buffer >> np.uint64(64 - size))
                    buffer = buffer << np.uint64(size)
                    count -= size
                    difference = v - (1 << size) + 1 if v < (1 << (size - 1)) else v
                out[i] = (predicted + difference) & mask
            since_restart += 1
            first = False
        fresh = False   # (a restart interval that began within a line: its first line is the rest of that line)
    if transform != 0:
        for i in range(out.shape[0]):
            out[i] <<= transform


# ---------------------------------------------------------------------- TIFF

class Tiff:
    """A TIFF file's bytes and byte order."""

    def __init__(self, file, order):
        self.file = file
        self.order = order

    def int(self, at):
        return struct.unpack_from(self.order + "i", self.file, at)[0]

    def ushort(self, at):
        return struct.unpack_from(self.order + "H", self.file, at)[0]


# The sizes of the TIFF types, and their struct codes.
TYPE_SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4}
TYPE_CODES = {1: "B", 2: "B", 3: "H", 4: "I", 6: "b", 7: "B", 8: "h", 9: "i", 11: "f", 12: "d", 13: "I"}


class Ifd:
    """One TIFF directory: its entries, read on demand."""

    def __init__(self, tiff, offset):
        self.tiff = tiff
        self.offset = offset
        self.count = tiff.ushort(offset) if 0 < offset and offset + 2 <= len(tiff.file) else 0

    def entry(self, tag):
        """Where a tag's entry is, or -1."""
        t = self.tiff
        for i in range(self.count):
            e = self.offset + 2 + 12 * i
            if e + 12 > len(t.file):
                return -1
            if t.ushort(e) == tag:
                return e
        return -1

    def values(self, tag):
        """A tag's values as numbers (any numeric type; rationals divided out), or None if it's absent."""
        e = self.entry(tag)
        if e < 0:
            return None
        t = self.tiff
        kind = t.ushort(e + 2)
        n = struct.unpack_from(t.order + "I", t.file, e + 4)[0]
        size = TYPE_SIZES.get(kind, 1)
        if n > 10000000 or n * size > len(t.file):
            return None
        at = e + 8 if n * size <= 4 else t.int(e + 8)
        if at < 0 or at + n * size > len(t.file):
            return None
        if kind in (5, 10):
            parts = struct.unpack_from(t.order + "%d%s" % (2 * n, "I" if kind == 5 else "i"), t.file, at)
            return [0.0 if parts[2 * k + 1] == 0 else parts[2 * k] / parts[2 * k + 1] for k in range(n)]
        code = TYPE_CODES.get(kind, "B")
        return [float(v) for v in struct.unpack_from(t.order + "%d%s" % (n, code), t.file, at)]

    def rational(self, tag):
        """A tag's first value as a fraction (numerator, denominator) (RATIONAL or SRATIONAL), or None."""
        e = self.entry(tag)
        if e < 0:
            return None
        t = self.tiff
        kind = t.ushort(e + 2)
        if kind not in (5, 10) or t.int(e + 4) == 0:
            return None
        at = t.int(e + 8)
        if at < 0 or at + 8 > len(t.file):
            return None
        n, d = struct.unpack_from(t.order + ("II" if kind == 5 else "ii"), t.file, at)
        return None if d == 0 else (n, d)

    def bytes(self, tag):
        """A tag's raw bytes (such as an opcode list), or None."""
        e = self.entry(tag)
        if e < 0:
            return None
        t = self.tiff
        n = struct.unpack_from(t.order + "I", t.file, e + 4)[0]
        kind = t.ushort(e + 2)
        if kind not in (1, 7, 2):
            return None
        at = e + 8 if n <= 4 else t.int(e + 8)
        if n > len(t.file) or at < 0 or at + n > len(t.file):
            return None
        return t.file[at:at + n]

    def value(self, tag, otherwise):
        """The first value of a tag, or a default."""
        v = self.values(tag)
        return v[0] if v else otherwise

    def text(self, tag):
        """A text tag, without its ending zero and outer spaces, or ""."""
        b = self.bytes(tag)
        if b is None:
            return ""
        end = b.find(b"\0")
        return (b if end < 0 else b[:end]).decode("latin-1").strip()

    def next(self):
        at = self.offset + 2 + 12 * self.count
        return self.tiff.int(at) if at + 4 <= len(self.tiff.file) else 0


def find_raw_ifd(tiff, ifd0):
    """Finds the raw image: the full-size (NewSubfileType 0) CFA or LinearRaw IFD, in IFD0 or its sub-IFDs."""
    todo = deque([ifd0.offset])
    seen = set()
    while todo:
        offset = todo.popleft()
        if offset <= 0 or offset + 2 > len(tiff.file) or offset in seen:
            continue
        seen.add(offset)
        ifd = Ifd(tiff, offset)
        photometric = int(ifd.value(262, 0))
        if (photometric == 32803 or photometric == 34892) and ifd.value(254, 0) == 0:
            return ifd
        for s in ifd.values(330) or []:
            todo.append(int(s))
        todo.append(ifd.next())
    return None


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 dng_reader.py file.dng")
        return
    start = time.perf_counter()
    dng = read(sys.argv[1])
    print("%s: %s %s, %s, %d x %d %s, read in %.2f s" % (sys.argv[1], dng.make, dng.model, dng.storage, dng.width,
                                                       dng.height, "mosaic" if dng.is_mosaic() else "linear raw",
                                                       time.perf_counter() - start))
    print("levels: black %s, white %d; read at full scale %d (times %d)"
          % (dng.file_black_levels, dng.file_white_level, dng.white_level, 1 << dng.shift))
    print("crop %d,%d %d x %d; gain maps applied: %d"
          % (dng.crop_left, dng.crop_top, dng.crop_width, dng.crop_height, dng.gain_maps))
    if dng.is_mosaic():
        print("pattern: %s %s / %s %s" % tuple(COLOR_NAMES[dng.color_at(x, y)] for y in (0, 1) for x in (0, 1)))
    if dng.white_balance is not None:
        print("white balance: red %.4f, green 1, blue %.4f" % (dng.white_balance[0], dng.white_balance[2]))
    print("orientation: %d" % dng.orientation)
    shot = {}
    dng.exif.put_text(shot)
    print("shot: %s" % shot)
    if dng.camera_from_xyz is not None:
        print("colour matrix (illuminant %d): %s" % (dng.matrix_illuminant, dng.camera_from_xyz))


if __name__ == "__main__":
    main()
