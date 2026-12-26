"""
deep_image.py version 1.1 -- DeepImage.java for Python.

A deep image: a 16-bit-per-channel PNG whose values have more than 8 bits of
precision, such as arw_demosaic.py's (14-bit camera values, times 4), and
what generic_writer.py and generic_reader.py need to code it.

The precision is found from the values: a PNG whose values are all multiples
of 4 has 14 bits, and so on. The PNG's ICC profile, gamma and text entries
come with it, are carried through the coded file (in a prefix ahead of the
usual format, DeepImage.write_prefix), and go back into the PNG the reader
writes. For the 8-bit preview, display_pixels uses them: camera colours
(arw_demosaic.py's text entries) get the white balance, colour matrix and
sRGB curve; other linear values the sRGB curve; the rest are just cut to 8
bits. The prefix, the coded files and the PNGs written are DeepImage.java's,
byte for byte.
"""

import math
import struct
import zlib

import numpy as np

import viewer_support as vs
from numba_support import njit

PREFIX_ID = ord('D')   # the prefix's first byte, ahead of the usual coded format
# The prefix's version: 2, the coding's contexts see the deltas and values
# shifted right by DeepImage.context_shift (about 10-bit sizes: 2-10% smaller
# files than 1's); 1 (still read), as they are.
PREFIX_VERSION = 2
# The size, in bits, a deep image's contexts see its values at
# (context_shift): the coding's context tables are made for 8-bit images'
# deltas, and a 14-bit image's lossless deltas code smallest seen at about 10
# bits (measured on A7 IV files: 8, 9, 10, 11 and 12 bits tried).
CONTEXT_BITS = 10


def is_deep_png(path):
    """Whether a file is a PNG with 16 bits a channel."""
    with open(path, "rb") as f:
        head = f.read(26)
    return (len(head) == 26 and head[:4] == b"\x89PNG" and head[12:16] == b"IHDR" and head[24] == 16)


def read(path):
    """Reads a 16-bit PNG: its values (at their precision) and its profile,
    gamma and text entries. Raises IOError if it can't be read, or isn't a
    16-bit RGB PNG."""
    import cv2
    try:
        file = np.fromfile(path, dtype=np.uint8)   # (works with any path on Windows too)
    except OSError as e:
        raise IOError("Can't read %s: %s" % (path, e))
    data = file.tobytes()
    text = {}
    icc = None
    linear = False
    # The chunks before the pixels: text entries, the profile, the gamma.
    at = 8
    while at + 8 <= len(data):
        length = struct.unpack_from(">i", data, at)[0]
        kind = data[at + 4:at + 8]
        start = at + 8
        if length < 0 or start + length > len(data):
            raise IOError(path + " is a damaged PNG.")
        chunk = data[start:start + length]
        if kind == b"tEXt":
            zero = chunk.index(0)
            text[chunk[:zero].decode("latin-1")] = chunk[zero + 1:].decode("latin-1")
        elif kind == b"iCCP":
            zero = chunk.index(0)
            try:
                icc = zlib.decompress(chunk[zero + 2:])
            except zlib.error:
                raise IOError(path + ": a damaged ICC profile")
        elif kind == b"gAMA":
            linear = struct.unpack(">i", chunk[:4])[0] == 100000
        elif kind == b"IEND":
            break
        at = start + length + 4

    image = cv2.imdecode(file, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise IOError(path + " is not a PNG this program can read.")
    if image.ndim != 3 or image.shape[2] < 3 or image.dtype != np.uint16:
        raise IOError(path + ": only 16-bit RGB PNGs are read as deep images.")
    h, w = image.shape[:2]
    rgb = np.ascontiguousarray(image[:, :, 2::-1])   # (OpenCV's order is blue, green, red)

    # The precision: 16 less the low bits that are zero in every value.
    every = int(np.bitwise_or.reduce(rgb, axis=None))
    unused = 0 if every == 0 else min(8, (every & -every).bit_length() - 1)
    if unused > 0:
        rgb >>= unused
    return DeepImage(w, h, 16 - unused, rgb, text, icc, linear, PREFIX_VERSION)


class DeepImage:
    """A deep image's description, and its values when read from a PNG:

      width, height  the image's size
      depth          the bits of precision of each value, 9 to 16
      rgb            red, green and blue, 0 to 2^depth - 1, a (height,
                     width, 3) uint16 array; None when only the description
                     was read (or once the values have been handed over)
      text           the PNG's text entries, in order
      icc_profile    the PNG's ICC profile (bytes), or None
      linear         the PNG says its values are linear (gamma 1)
      version        the prefix version of the file it was read from
                     (PREFIX_VERSION for one read from a PNG)
    """

    def __init__(self, width, height, depth, rgb, text, icc_profile, linear, version=PREFIX_VERSION):
        self.width = width
        self.height = height
        self.depth = depth
        self.rgb = rgb
        self.text = text
        self.icc_profile = icc_profile
        self.linear = linear
        self.version = version

    def context_shift(self, colour_shift):
        """The shift the coding's contexts see the values and deltas with
        (prefix version 2; DeepImage.contextShift): the bits above
        CONTEXT_BITS left after the Color Resolution drops colour_shift, 0 if
        none (or for a version 1 file)."""
        if self.version < 2:
            return 0
        return max(0, self.depth - colour_shift - CONTEXT_BITS)

    # ------------------------------------------------------------ preview

    def display_pixels(self, red, green, blue):
        """An 8-bit preview of deep values (DeepImage.displayPixels): camera
        colours shown with their white balance, colour matrix and the sRGB
        curve; other linear values with the sRGB curve; the rest cut to 8
        bits. red, green and blue are flat arrays, 0 to 2^depth - 1 (larger
        values are clipped). Returns an (n, 3) uint8 array, R, G, B."""
        red, green, blue = (np.ascontiguousarray(v, dtype=np.int64).reshape(-1) for v in (red, green, blue))
        n, top = len(red), (1 << self.depth) - 1
        out = np.empty((n, 3), dtype=np.uint8)
        matrix = self._numbers("Linear sRGB from white-balanced camera RGB", 9)
        balance = self._numbers("Camera white balance", 3)
        scale = self._numbers("PNG value per camera value", 1)
        black, white = self._numbers("Raw black level", 1), self._numbers("Raw white level", 1)
        balanced = self.text.get("White balance applied") == "yes"
        pieces = 16
        if self.linear and None not in (matrix, balance, scale, black, white):
            # Camera colours: value (at depth) -> PNG value -> camera value -> balanced -> linear sRGB.
            to_camera = float(1 << (16 - self.depth)) / scale[0] / (white[0] - black[0])
            m = np.array([matrix[3 * c + k] * (1 if balanced else balance[k]) * to_camera
                          for c in range(3) for k in range(3)], dtype=np.float64)
            curve = _srgb_table()
            vs.parallel(pieces, lambda p: _camera_pixels(red, green, blue, top, m, curve, out,
                                                         p * n // pieces, (p + 1) * n // pieces))
        elif self.linear:
            curve = _srgb_table()
            vs.parallel(pieces, lambda p: _linear_pixels(red, green, blue, top, curve, out,
                                                         p * n // pieces, (p + 1) * n // pieces))
        else:
            down = self.depth - 8
            for c, v in enumerate((red, green, blue)):
                out[:, c] = np.minimum(255, v >> down)
        return out

    def _numbers(self, key, count):
        """A text entry's numbers, or None if it's missing or has another count."""
        s = self.text.get(key)
        if s is None:
            return None
        parts = s.split()
        if len(parts) != count:
            return None
        try:
            return [float(p) for p in parts]
        except ValueError:
            return None

    # --------------------------------------------------------- the prefix

    def write_prefix(self, out):
        """Writes the prefix that goes ahead of the usual coded format
        (java_io.DataOutput): PREFIX_ID, PREFIX_VERSION, the depth, then the
        PNG's description (gamma, text entries, ICC profile)."""
        out.write_byte(PREFIX_ID)
        out.write_byte(PREFIX_VERSION)
        out.write_byte(self.depth)
        out.write_boolean(self.linear)
        out.write_short(len(self.text))
        for key, value in self.text.items():
            out.write_utf(key)
            out.write_utf(value)
        out.write_int(0 if self.icc_profile is None else len(self.icc_profile))
        if self.icc_profile is not None:
            out.write(self.icc_profile)

    def prefix(self):
        """The prefix's bytes."""
        from java_io import DataOutput
        out = DataOutput()
        self.write_prefix(out)
        return out.to_bytes()

    # --------------------------------------------------------- the output

    def write_png(self, path, red, green, blue, w, h):
        """Writes deep values (flat arrays, 0 to 2^depth - 1) as a 16-bit PNG,
        with this image's profile, gamma and text entries."""
        import arw_demosaic
        top = (1 << self.depth) - 1
        planes = tuple(np.clip(np.asarray(v, dtype=np.int64).reshape(h, w), 0, top).astype(np.uint16)
                       for v in (red, green, blue))
        srgb = not self.linear and self.icc_profile is None
        arw_demosaic.write_png(path, planes, w, h, 1 << (16 - self.depth), srgb,
                               self.icc_profile if self.linear else None, self.text)


def read_prefix(inp, width, height, name):
    """Reads the prefix (java_io.DataInput), after its first byte (PREFIX_ID).
    Returns the description (no values)."""
    version = inp.read_unsigned_byte()
    if version < 1 or version > PREFIX_VERSION:
        raise IOError("%s has deep-image prefix version %d; this reader reads versions 1 to %d." % (name, version, PREFIX_VERSION))
    depth = inp.read_unsigned_byte()
    if depth < 9 or depth > 16:
        raise IOError("%s: a depth of %d bits." % (name, depth))
    linear = inp.read_boolean()
    text = {}
    for _ in range(inp.read_unsigned_short()):
        key = inp.read_utf()
        text[key] = inp.read_utf()
    length = inp.read_int()
    icc = inp.read_fully(length) if length > 0 else None
    return DeepImage(width, height, depth, None, text, icc, linear, version)


# ------------------------------------------------------------ the curve

TABLE = 1 << 14


def _srgb_table():
    """The sRGB curve, 0 to 1 in TABLE steps, to 8 bits."""
    t = np.empty(TABLE + 1, dtype=np.int64)
    for i in range(TABLE + 1):
        v = i / TABLE
        e = 12.92 * v if v <= 0.0031308 else 1.055 * math.pow(v, 1 / 2.4) - 0.055
        t[i] = math.floor(255 * e + 0.5)   # (Java's Math.round)
    return t


@njit
def _encode(curve, v):
    if v <= 0:
        return curve[0]
    if v >= 1:
        return curve[TABLE]
    return curve[int(v * TABLE + 0.5)]


@njit
def _camera_pixels(red, green, blue, top, m, curve, out, first, last):
    for i in range(first, last):
        r = float(min(red[i], top))
        g = float(min(green[i], top))
        b = float(min(blue[i], top))
        out[i, 0] = _encode(curve, m[0] * r + m[1] * g + m[2] * b)
        out[i, 1] = _encode(curve, m[3] * r + m[4] * g + m[5] * b)
        out[i, 2] = _encode(curve, m[6] * r + m[7] * g + m[8] * b)


@njit
def _linear_pixels(red, green, blue, top, curve, out, first, last):
    for i in range(first, last):
        out[i, 0] = _encode(curve, red[i] / top)
        out[i, 1] = _encode(curve, green[i] / top)
        out[i, 2] = _encode(curve, blue[i] / top)
