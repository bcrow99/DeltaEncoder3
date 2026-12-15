"""
arw_reader.py version 1.0 -- ArwReader.java for Python.

Reads the raw sensor values from a Sony ARW file, with no raw library.

The values come out as one array of 16-bit numbers, one per pixel well of
the sensor, row by row, exactly as the camera recorded them: 14-bit numbers
(0 to 16383) that still include the black level (512 on the A7 IV). Each
well sits under one colour filter of the Bayer mosaic; color_at() says
which. The camera's white balance for the shot comes with them.
arw_demosaic.py turns them into red, green and blue images.

Handles the ARW the A7 IV writes with RAW File Type "Lossless Comp (L)":
the mosaic in 512 x 512 tiles, each tile a lossless JPEG (ITU T.81,
process 14) whose four components are the four positions of each 2 x 2
block of wells. Other ARW types (uncompressed, the older lossy compressed
format, and the M and S sizes, which are not mosaics) are refused.

    python3 arw_reader.py file.ARW [out.raw]

prints what was read; with out.raw, also writes the values as little-endian
16-bit words, row by row (the same file as the Java version writes).

The tiles are decoded by Numba-compiled code in threads, one tile at a time
each; without Numba it works the same, very slowly.
"""

import os
import struct
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import exif as exif_module
from numba_support import njit

RED, GREEN, BLUE = 0, 1, 2
COLOR_NAMES = ("RED", "GREEN", "BLUE")


class ArwReader:
    """
    An ARW's raw values and what goes with them:

      width, height   the sensor area the camera recorded, in wells
      data            the raw values, a uint16 array of height x width
      black_level     the value a well reads in the dark
      white_level     the value of a full well
      crop_left, crop_top, crop_width, crop_height
                      the camera's own crop (what JPEGs and converters show)
      white_balance   (red, green, blue) multipliers, green 1, or None
      model           the camera model (such as ILCE-7M4), or ""
      orientation     how the image is turned (the Orientation tag, as in
                      EXIF: 1 as stored, 6 a quarter clockwise to be
                      upright, 3 half, 8 a quarter anticlockwise; 2, 4, 5
                      and 7 mirrored); 1 if the file doesn't say
      exif            how the shot was taken (exif.Exif: ISO, exposure
                      time, f-number, focal length)
    """

    def __init__(self, width, height, data, black_level, white_level, crop, pattern, white_balance, model,
                 orientation=1, exif=None):
        self.width = width
        self.height = height
        self.data = data
        self.black_level = black_level
        self.white_level = white_level
        self.crop_left, self.crop_top, self.crop_width, self.crop_height = crop
        self.pattern = pattern   # pattern[(y & 1) * 2 + (x & 1)]: RED, GREEN or BLUE
        self.white_balance = white_balance
        self.model = model
        self.orientation = orientation if 1 <= orientation <= 8 else 1
        self.exif = exif if exif is not None else exif_module.NONE

    def color_at(self, x, y):
        """The colour of the filter over the well at (x, y): RED, GREEN or BLUE."""
        return self.pattern[(y & 1) * 2 + (x & 1)]

    def value_at(self, x, y):
        """The raw value of the well at (x, y), black level included."""
        return int(self.data[y, x])


def read(path):
    """Reads an ARW file; raises IOError if it isn't an ARW this module handles."""
    with open(path, "rb") as f:
        file = f.read()
    if file[:2] == b"II":
        order = "<"
    elif file[:2] == b"MM":
        order = ">"
    else:
        raise IOError(path + ": not a TIFF-based raw file")
    tiff = Tiff(file, order)

    first = tiff.int(4)
    raw = find_raw_ifd(tiff, first)
    if raw is None:
        raise IOError(path + ": no raw mosaic found")
    compression = raw.value(259, 0)
    if compression != 7:
        raise IOError(path + ": compression %d not handled (only Lossless Comp L, 7)" % compression)
    if raw.value(258, 0) not in (14, 12):
        raise IOError(path + ": %d bits per sample not handled" % raw.value(258, 0))

    stored_width = raw.value(256, 0)
    stored_height = raw.value(257, 0)
    sensor_size = raw.values(0x7038)   # SonyRawImageSize: the wells actually recorded
    width = sensor_size[0] if sensor_size is not None else stored_width
    height = sensor_size[1] if sensor_size is not None else stored_height

    black = raw.values(0x7310)
    black_level = black[0] if black is not None else 0
    white_level = raw.value(0xc61d, (1 << raw.value(258, 14)) - 1)
    crop_origin = raw.values(0x74c7)
    crop_size = raw.values(0x74c8)
    if crop_origin is not None and crop_size is not None:
        crop = (crop_origin[0], crop_origin[1], crop_size[0], crop_size[1])
    else:
        crop = (0, 0, width, height)

    repeat = raw.values(0x828d)
    cfa = raw.values(0x828e)
    if repeat is None or cfa is None or repeat[0] != 2 or repeat[1] != 2:
        raise IOError(path + ": not a 2 x 2 colour mosaic")
    pattern = tuple((RED, GREEN, BLUE)[cfa[i]] for i in range(4))

    tile_width = raw.value(322, 0)
    tile_height = raw.value(323, 0)
    tile_offsets = raw.values(324)
    tile_sizes = raw.values(325)
    if tile_width == 0 or tile_offsets is None or tile_sizes is None:
        raise IOError(path + ": the mosaic is not in tiles")
    tiles_across = (stored_width + tile_width - 1) // tile_width

    data = np.zeros((height, width), dtype=np.uint16)
    file_array = np.frombuffer(file, dtype=np.uint8)

    def decode(t):
        left = (t % tiles_across) * tile_width
        top = (t // tiles_across) * tile_height
        if left >= width or top >= height:
            return   # a tile of padding only
        decode_tile(file, file_array, tile_offsets[t], tile_offsets[t] + tile_sizes[t], data,
                    left, top, tile_width, tile_height)

    with ThreadPoolExecutor(os.cpu_count() or 1) as pool:
        list(pool.map(decode, range(len(tile_offsets))))
    ifd0 = Ifd(tiff, first)
    return ArwReader(width, height, data, black_level, white_level, crop, pattern,
                     white_balance(tiff), ifd0.text(272), ifd0.value(274, 1), read_exif(tiff, ifd0))


def read_exif(tiff, ifd0):
    """How the shot was taken: the EXIF directory's ISO, exposure time, f-number and focal lengths."""
    at = ifd0.value(34665, 0)   # ExifIFD
    if at <= 0 or at + 2 > len(tiff.file):
        return exif_module.NONE
    exif = Ifd(tiff, at)
    f, focal = exif.rational(33437), exif.rational(37386)
    return exif_module.Exif(exif.value(34855, 0), exif.rational(33434),
                            f[0] / f[1] if f else 0.0, focal[0] / focal[1] if focal else 0.0, exif.value(41989, 0))


# ------------------------------------------------------------ white balance

def white_balance(tiff):
    """
    The camera's white balance (red, green, blue multipliers, green 1), from
    Sony's private SR2 directory, which is encrypted; None if it isn't there.
    """
    file = tiff.file
    ifd0 = Ifd(tiff, tiff.int(4))
    sr2_private = ifd0.number(0xc634)   # DNGPrivateData: where the SR2Private directory is
    if sr2_private <= 0 or sr2_private >= len(file):
        return None
    sr2 = Ifd(tiff, sr2_private)
    offset = sr2.number(0x7200)
    length = sr2.number(0x7201)
    key = sr2.number(0x7221)
    if offset <= 0 or length <= 0 or offset + length > len(file):
        return None

    # Decrypt a copy of the SR2 directory (its offsets are the file's, so it's read with that base).
    m = 0xffffffff
    block = bytearray(file[offset:offset + length])
    pad = [0] * 128
    key &= m
    for p in range(4):
        key = (key * 48828125 + 1) & m
        pad[p] = key
    pad[3] = ((pad[3] << 1) | ((pad[0] ^ pad[2]) >> 31)) & m
    for p in range(4, 127):
        pad[p] = (((pad[p - 4] ^ pad[p - 2]) << 1) | ((pad[p - 3] ^ pad[p - 1]) >> 31)) & m
    p = 127
    for i in range(length // 4):
        p += 1
        pad[(p - 1) & 127] = pad[p & 127] ^ pad[(p + 64) & 127]
        at = 4 * i
        word = struct.unpack_from(">I", block, at)[0] ^ pad[(p - 1) & 127]
        struct.pack_into(">I", block, at, word)

    sr2_sub = Ifd(Tiff(bytes(block), tiff.order), 0, offset)
    rggb = sr2_sub.values(0x7313)   # WB_RGGBLevels
    if rggb is not None and len(rggb) == 4:
        red, green, blue = rggb[0], rggb[1], rggb[3]
    else:
        grbg = sr2_sub.values(0x7303)   # WB_GRBGLevels, on older cameras
        if grbg is None or len(grbg) != 4:
            return None
        green, red, blue = grbg[0], grbg[1], grbg[2]
    if red <= 0 or green <= 0 or blue <= 0:
        return None
    return (red / green, 1.0, blue / green)


# --------------------------------------------------------------------- TIFF

class Tiff:
    """A TIFF file's bytes and byte order, with Java's signed int reads."""

    def __init__(self, file, order):
        self.file = file
        self.order = order

    def int(self, at):
        return struct.unpack_from(self.order + "i", self.file, at)[0]

    def ushort(self, at):
        return struct.unpack_from(self.order + "H", self.file, at)[0]


class Ifd:
    """One TIFF directory: its entries, read on demand."""

    def __init__(self, tiff, offset, base=0):
        self.tiff = tiff
        self.offset = offset
        self.base = base   # where the bytes start in the file (offsets in entries are the file's)
        self.count = tiff.ushort(offset)

    def values(self, tag):
        """The values of a tag (BYTE, SHORT or LONG), or None if it's absent."""
        t = self.tiff
        for i in range(self.count):
            entry = self.offset + 2 + 12 * i
            if t.ushort(entry) != tag:
                continue
            kind = t.ushort(entry + 2)
            n = t.int(entry + 4)
            size = 2 if kind in (3, 8) else 4 if kind in (4, 9, 13) else 1
            at = entry + 8 if size * n <= 4 else t.int(entry + 8) - self.base
            if size == 2:
                return list(struct.unpack_from(t.order + "%dH" % n, t.file, at))
            if size == 4:
                return list(struct.unpack_from(t.order + "%di" % n, t.file, at))
            return list(t.file[at:at + n])
        return None

    def number(self, tag):
        """
        A tag that holds one 32-bit number, whether written as a LONG or as
        four bytes (as Sony writes some), or 0 if it's absent.
        """
        v = self.values(tag)
        if not v:
            return 0
        if len(v) != 4:
            return v[0]
        word = struct.unpack(self.tiff.order + "i", bytes(v))[0]
        return word

    def text(self, tag):
        """A text tag (ASCII), without its ending zero, or "" if it's absent."""
        out = []
        for c in self.values(tag) or []:
            if c == 0:
                break
            out.append(chr(c))
        return "".join(out).strip()

    def rational(self, tag):
        """A tag's first value as a fraction (RATIONAL or SRATIONAL),
        (numerator, denominator), or None if it's absent, of another type,
        or has a zero denominator."""
        t = self.tiff
        for i in range(self.count):
            entry = self.offset + 2 + 12 * i
            if t.ushort(entry) != tag:
                continue
            kind = t.ushort(entry + 2)
            if kind not in (5, 10) or t.int(entry + 4) < 1:
                return None
            at = t.int(entry + 8) - self.base
            if at < 0 or at + 8 > len(t.file):
                return None
            n, d = struct.unpack_from(t.order + ("II" if kind == 5 else "ii"), t.file, at)
            return (n, d) if d != 0 else None
        return None

    def value(self, tag, otherwise):
        """The first value of a tag, or a default if it's absent."""
        v = self.values(tag)
        return v[0] if v else otherwise

    def next(self):
        return self.tiff.int(self.offset + 2 + 12 * self.count)


def find_raw_ifd(tiff, first):
    """Searches IFD0, its sub-IFDs and the IFDs after it for the colour mosaic."""
    todo = deque([first])
    seen = set()
    while todo:
        offset = todo.popleft()
        if offset <= 0 or offset + 2 > len(tiff.file) or offset in seen:
            continue
        seen.add(offset)
        ifd = Ifd(tiff, offset)
        if ifd.value(262, 0) == 32803:   # PhotometricInterpretation: CFA
            return ifd
        sub_ifds = ifd.values(330)
        if sub_ifds is not None:
            todo.extend(sub_ifds)
        todo.append(ifd.next())
    return None


# ------------------------------------------------------------ lossless JPEG

def decode_tile(file, file_array, start, end, data, left, top, tile_width, tile_height):
    """
    Decodes one tile: a lossless JPEG of tile_height / 2 lines of
    tile_width / 2 samples, each sample four components, the wells at
    (0, 0), (1, 0), (0, 1) and (1, 1) of a 2 x 2 block. Writes the wells
    that fall inside the sensor area.
    """
    precision = lines = samples = components = predictor = transform = 0
    tables = [None] * 4
    component_table = [0] * 4
    component_id = [0] * 4

    # The markers up to the start of the scan.
    at = start + 2   # after SOI
    while True:
        marker, length = struct.unpack_from(">HH", file, at)
        if marker == 0xffc3:   # SOF3: lossless, Huffman
            precision, lines, samples, components = struct.unpack_from(">BHHB", file, at + 4)
            for c in range(components):
                component_id[c] = file[at + 10 + 3 * c]
        elif marker == 0xffc4:   # DHT: one or more Huffman tables
            p = at + 4
            while p < at + 2 + length:
                table_id = file[p] & 0x0f
                counts = [0] + list(file[p + 1:p + 17])
                total = sum(counts)
                symbols = list(file[p + 17:p + 17 + total])
                tables[table_id] = huffman_lookup(counts, symbols)
                p += 17 + total
        elif marker == 0xffda:   # SOS: the scan starts after this
            n = file[at + 4]
            for i in range(n):
                cid = file[at + 5 + 2 * i]
                table = file[at + 6 + 2 * i] >> 4
                for c in range(components):
                    if component_id[c] == cid:
                        component_table[c] = table
            predictor = file[at + 5 + 2 * n]
            transform = file[at + 7 + 2 * n] & 0x0f
            at += 2 + length
            break
        at += 2 + length
    if components != 4 or predictor != 1 or 2 * samples != tile_width or 2 * lines != tile_height:
        raise IOError("tile layout not handled: %d components, predictor %d, %d x %d"
                      % (components, predictor, samples, lines))

    lookups = np.stack([tables[component_table[c]] for c in range(4)])
    decode_scan(file_array, at, end, lookups, data, left, top, samples, lines,
                1 << (precision - transform - 1))


def huffman_lookup(counts, symbols):
    """
    A Huffman table as a lookup on the next 16 bits: entry = symbol << 8 | code length.
    Codes are assigned in the canonical JPEG order.
    """
    lookup = np.zeros(1 << 16, dtype=np.int32)
    code = k = 0
    for length in range(1, 17):
        for _ in range(counts[length]):
            first = code << (16 - length)
            lookup[first:first + (1 << (16 - length))] = symbols[k] << 8 | length
            code += 1
            k += 1
        code <<= 1
    return lookup


@njit
def decode_scan(file, at, end, lookups, data, left, top, samples, lines, start0):
    """
    The scan of one tile, predictor 1: each sample from the one to its left,
    a line's first from the one above (the first line's from start0). The
    bits are read through a 64-bit buffer, the 0x00 stuffed after each 0xff
    removed; past the scan's end come zeros.
    """
    height, width = data.shape
    buffer = np.uint64(0)   # the next bits, from the top
    count = 0               # how many of them are real
    above = np.full(4, start0, dtype=np.int64)
    v = np.zeros(4, dtype=np.int64)
    for line in range(lines):
        # Component c of sample s is the well at (2s + (c & 1), 2 line + (c >> 1)) of the tile.
        y0 = top + 2 * line
        y1 = y0 + 1
        for c in range(4):
            v[c] = above[c]
        for s in range(samples):
            for c in range(4):
                # The next difference: a Huffman-coded size, then that many bits, sign-extended.
                if count < 32:   # a code (up to 16 bits) and its value (up to 15)
                    while count <= 56:
                        b = 0
                        if at < end:
                            b = np.int64(file[at])
                            if b == 0xff:
                                following = np.int64(file[at + 1]) if at + 1 < end else 0
                                if following == 0:
                                    at += 2    # stuffed zero
                                else:
                                    b = 0      # a marker: the scan's data has ended
                            else:
                                at += 1
                        buffer |= np.uint64(b) << np.uint64(56 - count)
                        count += 8
                entry = lookups[c, np.int64(buffer >> np.uint64(48))]
                length = entry & 0xff
                buffer <<= np.uint64(length)
                count -= length
                size = entry >> 8
                if size == 0:
                    diff = 0
                elif size == 16:
                    diff = 32768
                else:
                    bits = np.int64(buffer >> np.uint64(64 - size))
                    buffer <<= np.uint64(size)
                    count -= size
                    diff = bits - (1 << size) + 1 if bits < (1 << (size - 1)) else bits
                v[c] = (v[c] + diff) & 0xffff
            if s == 0:
                for c in range(4):
                    above[c] = v[c]
            x = left + 2 * s
            if x < width:
                if y0 < height:
                    data[y0, x] = v[0]
                if y1 < height:
                    data[y1, x] = v[2]
            if x + 1 < width:
                if y0 < height:
                    data[y0, x + 1] = v[1]
                if y1 < height:
                    data[y1, x + 1] = v[3]


# ---------------------------------------------------------------------- test

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 arw_reader.py file.ARW [out.raw]")
        return
    start = time.perf_counter()
    arw = read(sys.argv[1])
    seconds = time.perf_counter() - start
    print("%s: %d x %d wells, black %d, white %d, crop %d,%d %d x %d, read in %.2f s"
          % (sys.argv[1], arw.width, arw.height, arw.black_level, arw.white_level,
             arw.crop_left, arw.crop_top, arw.crop_width, arw.crop_height, seconds))
    print("pattern: %s %s / %s %s" % tuple(COLOR_NAMES[arw.color_at(x, y)] for y in (0, 1) for x in (0, 1)))
    print("model: " + arw.model)
    print("orientation: %d" % arw.orientation)
    shot = {}
    arw.exif.put_text(shot)
    print("shot: %s" % shot)
    if arw.white_balance is not None:
        print("white balance: red %.4f, green 1, blue %.4f" % (arw.white_balance[0], arw.white_balance[2]))
    if len(sys.argv) > 2:
        arw.data.astype("<u2").tofile(sys.argv[2])


if __name__ == "__main__":
    main()
