"""
generic_writer2.py version 1.1 -- GenericWriter2.java for Python (writes the
Generic 2 format, version 2: the same files, byte for byte).

GenericWriter's coding with LS_Writer2's switches, on its own: the
least-squares fit from the rows above (delta_mapper's RowFit) and the context
aware coding with the second opinions, as generic_writer.py's LS deltas,
context aware; no other deltas or codings. (generic_writer.py's files are
GenericWriter's and NativeWriter's, byte for byte; these are GenericWriter2's
and NativeWriter2's.)

Quantization:
  Pixel Resolution: the image made smaller (resize_mapper.resize2, centred).
  Pixel Error: each value the coder is given (after the Smoothing and the
       Pixel and Color Resolutions) comes back within Pixel Error of it, in
       that value's levels (JPEG-LS's near-lossless, its NEAR: in the code,
       near). The error is quantized in the coding's loop, rounded to a
       multiple of 2 Pixel Error + 1, and the value rebuilt at once, so the
       fit and the contexts use what the reader will have. With a Chroma
       Resolution it's Y's; without one, G is coded, then B-G and R-G from G
       as rebuilt (each less its band's smallest), so each of red, green and
       blue is within Pixel Error.
  Color Resolution: bits dropped from each value.
  Chroma (a submenu, 8-bit images):
    Chroma Resolution: red, green and blue become Y, Co and Cg (YCoCg-R,
       exact), and Co and Cg are made smaller than Y by the same scale as the
       Pixel Resolution (10: half each way, as JPEG's 4:2:0).
    Chroma Color Resolution: bits dropped from Co and Cg.
    Chroma Error: Pixel Error for Co and Cg (in the code, chroma_near).
  Smoothing: as generic_writer.py's (smooth_mapper: G, G-R and G-B, each with
       its own Bilateral and Anisotropic levels), before the rest.
  Error Correction: the preview blended back toward the original (preview
       only).
With them all 0 the image is coded losslessly. Co and Cg's fits use Y as
rebuilt (made their size) in place of the channel before, and the fits'
windows grow with the errors (luma_radius, chroma_radius). The first channel
of each part (G, Y or Co) mixes in the error signs' model (opinions 2:
delta_mapper._extra_context). Apply codes the image, so the preview is the
image generic_reader2.py will decode; Save writes what Apply coded (and with
File > Decode Check, decodes it back to check).

Window: a slider being dragged codes when it's let go (the arrow keys at each
step; Error Correction just redraws, live), and Reset codes once. The title
shows the file's size and compression rate after each Apply. View > Decoded,
Original and Error (each colour's error around mid grey, scaled so the top 1%
reach full brightness) choose what's shown; Ctrl+T switches between decoded
and original.

Bands: up to MAX_BANDS bands of rows, each coded as an image of its own,
coded and decoded at the same time.

Deep images: a 16-bit PNG whose values have more than 8 bits (such as
arw_demosaic.py's camera colours) is coded at its own precision (deep_image),
as generic_writer.py codes it; Pixel Error is in its values' levels (the
slider goes as far, in 8-bit levels, as an 8-bit image's), there is no Chroma
Resolution, and the contexts see the values shifted to about 10 bits
(DeepImage.context_shift). The file starts with deep_image's prefix.

Files are read by generic_reader2.py (and GenericReader2, NativeReader2).
See write_file for the layout.

  python generic_writer2.py image.png [out]
"""

import os
import sys
import time

import numpy as np

import delta_mapper as dm
import resize_mapper as rm
import smooth_mapper as sm
import exif
import viewer_support as vs
from java_io import DataInput, DataOutput
from numba_support import njit
from simple_writer import band_start
from generic_writer import GenericCoder

FORMAT_ID = ord('G')       # the file's first byte: the Generic 2 format
FORMAT_VERSION = 2         # 2: Pixel Error and Chroma Error unsigned shorts, B-G and R-G less each band's smallest; 1 (still read): bytes, plus the largest value
RADIUS = 10                # the least-squares window radius with no Pixel Error (luma_radius makes it bigger with one)
EVERY = 4                  # how often along a row the fit is solved
MAX_NEAR = 16              # the largest Pixel Error the Quantization menu offers (an 8-bit image's)
MAX_CHROMA_NEAR = 40       # and Chroma Error's
MAX_BANDS = 64             # the most bands Save offers (the file holds the number in a byte)
BAND_MIN_ROWS = 64         # the fewest rows (of the quantized image) a band may have
MAX_ERROR_SCALE = 64       # the Error view's largest scale
SHOW_DECODED, SHOW_ORIGINAL, SHOW_ERROR = 0, 1, 2   # what the window shows (View menu)


def luma_radius(near, top):
    """The fit's window radius for Y (or G, B-G and R-G) at a Pixel Error
    (GenericWriter2.lumaRadius): with it on an 8-bit scale (near8 = near 255 /
    top), RADIUS up to near8 2, then 3 near8 + 2, at most 64."""
    near8 = near * 255 // top
    return min(64, max(RADIUS, 3 * near8 + 2))


def chroma_radius(chroma_near, top):
    """The fit's window radius for Co and Cg at a Chroma Error
    (GenericWriter2.chromaRadius): 28 + Chroma Error (on Co and Cg's full
    scale: chroma_near 510 / top), at most 64."""
    near_full = chroma_near * 510 // top
    return min(64, 28 + near_full)


# =============================================================================
# The coding of a band
# =============================================================================

@njit(inline="always")
def _prediction(v, ref, has_ref, xdim, nf, k, x, y, every, coef, valid, z, top, near):
    """A pixel's prediction (GenericWriter2.prediction): the first pixel its
    own value, the top row's from the left, the first column's from above,
    the last column's from the left, the rest RowFit's; with a Pixel Error,
    kept to 0 to top."""
    if k == 0:
        p = v[0]
    elif y == 0:
        p = v[k - 1]
    elif x == 0:
        p = v[k - xdim]
    elif x == xdim - 1:
        p = v[k - 1]
    else:
        p = dm._rf_predict(v, ref, has_ref, xdim, nf, y, x, every, coef, valid, z)
    if near > 0:
        p = max(0, min(top, p))
    return p


@njit(inline="always")
def _rebuilt(p, s, top, near):
    """The value rebuilt from a prediction and an error's multiple
    (GenericWriter2.rebuiltValue): with a Pixel Error, kept to 0 to top."""
    if near == 0:
        return p + s
    return max(0, min(top, p + s * (2 * near + 1)))


@njit
def _near_channel(v, ref, has_ref, xdim, ydim, top, near, radius, every, symbol, e, fit):
    """A channel's errors quantized in the loop (GenericWriter2.codeBand's
    per channel): v is rebuilt as it goes (in place); symbol gets each
    error's multiple, e the error as rebuilt (the contexts'); fit is the
    RowFit's state (delta_mapper._rf_state)."""
    nf = dm.RF_SPATIAL + 3 if has_ref else dm.RF_SPATIAL
    col, coef, valid, z, _, win, a, b, dg, za, zd, points = fit
    step = 2 * near + 1
    for y in range(ydim):
        if y >= 1:
            if y >= 2:
                dm._rf_advance(v, ref, has_ref, xdim, y, radius, col, 1, xdim - 1, za, zd)
            dm._rf_solve(col, xdim, radius, nf, every, 0, points, coef, valid, win, a, b, dg)
        for x in range(xdim):
            k = y * xdim + x
            p = _prediction(v, ref, has_ref, xdim, nf, k, x, y, every, coef, valid, z, top, near)
            d = v[k] - p
            if near == 0:
                s = d
            elif d >= 0:
                s = (d + near) // step
            else:
                s = -((near - d) // step)
            v[k] = _rebuilt(p, s, top, near)
            symbol[k] = s
            e[k] = v[k] - p


@njit
def _near_decode_channel(v, ref, has_ref, xdim, ydim, top, near, radius, every, state, coded, value, e, cb, fwd, c9b, m, opinions, shift, fit):
    """A channel decoded (GenericWriter2.decodeBand's per channel): v (its
    first value set) rebuilt as it goes, e the errors as rebuilt; fit is the
    RowFit's state (delta_mapper._rf_state)."""
    nf = dm.RF_SPATIAL + 3 if has_ref else dm.RF_SPATIAL
    col, coef, valid, z, _, win, a, b, dg, za, zd, points = fit
    for y in range(ydim):
        if y >= 1:
            if y >= 2:
                dm._rf_advance(v, ref, has_ref, xdim, y, radius, col, 1, xdim - 1, za, zd)
            dm._rf_solve(col, xdim, radius, nf, every, 0, points, coef, valid, win, a, b, dg)
        for x in range(xdim):
            k = y * xdim + x
            p = _prediction(v, ref, has_ref, xdim, nf, k, x, y, every, coef, valid, z, top, near)
            dm._mix_decode_one(state, coded, k, e, v, value, xdim, cb, fwd, c9b, m, dm.MIX_ACTIVITY_TABLE, opinions, p, shift)
            v[k] = _rebuilt(p, e[k], top, near)      # (e[k]: the multiple)
            e[k] = v[k] - p                          # the error as rebuilt, for the contexts


def _models(previous, xdim, n, shift):
    """(cb, fwd, c9b, m, opinions, contexts) for a channel: the first of a
    part (no earlier channels) mixes in the error signs' model (opinions 2,
    three models); the rest have the earlier channels' errors."""
    if not previous:
        _, cb, fwd, c9b = dm._mix_terms(n)
        return cb, fwd, c9b, 3, 2, max(dm._mix_contexts_count(True), dm.EXTRA_CONTEXTS)
    cb, fwd, c9b, m = dm._mix_setup(previous, xdim, n, shift)
    return cb, fwd, c9b, m, 1, dm._mix_contexts_count(True)


def code_band(value, given, top, xdim, ydim, near, radius, differences, shift):
    """Codes one band (an image of its own) with Pixel Error near
    (GenericWriter2.codeBand; see there for the layout). Returns (the coded
    bytes, the channels as rebuilt: with differences, those after the first
    plus top[0])."""
    count, n = len(value), xdim * ydim
    rebuilt = [None] * count
    error = []
    offset = [0] * count
    out = DataOutput()
    for c in range(count):
        v = np.array(value[c], dtype=np.int64)          # rebuilt as the coding goes
        if differences and c > 0:
            v = v - rebuilt[0]
            offset[c] = int(v.min())
            v = v - offset[c]
            out.write_int(offset[c])
        ref = given if given is not None else (rebuilt[c - 1] if c > 0 else None)
        has_ref = ref is not None
        r = np.asarray(ref, dtype=np.int64) if has_ref else np.zeros(1, dtype=np.int64)
        symbol = np.zeros(n, dtype=np.int64)
        e = np.zeros(n, dtype=np.int64)
        _near_channel(v, r, has_ref, xdim, ydim, int(top[c]), int(near), int(radius), EVERY, symbol, e, dm._rf_state(xdim, has_ref, EVERY))
        rebuilt[c] = v
        ranks, lo, rank = dm._rank_symbols(symbol)
        cb, fwd, c9b, m, opinions, contexts = _models(error, xdim, n, shift)
        coded = dm._mix_encode(ranks, e, v, xdim, len(rank), cb, fwd, c9b, m, dm.MIX_ACTIVITY_TABLE, contexts, opinions, shift)
        error.append(e)
        out.write_int(int(v[0]))
        out.write_int(lo)
        dm.write_table(out, rank)
        out.write_int(len(coded))
        out.write(coded.tobytes())
    for c in range(1, count):
        if differences:
            rebuilt[c] = rebuilt[c] + offset[c] + int(top[0])
    return out.to_bytes(), rebuilt


def decode_band(data, count, given, top, xdim, ydim, near, radius, differences, shift):
    """Decodes a band code_band coded (GenericWriter2.decodeBand). Returns
    the channels (with differences, those after the first plus top[0])."""
    inp = DataInput(data)
    n = xdim * ydim
    rebuilt = [None] * count
    error = []
    offset = [0] * count
    for c in range(count):
        if differences and c > 0:
            offset[c] = inp.read_int()
        init = inp.read_int()
        value, coded = dm.read_mixed_deltas(inp)
        v = np.zeros(n, dtype=np.int64)
        v[0] = init
        e = np.zeros(n, dtype=np.int64)
        ref = given if given is not None else (rebuilt[c - 1] if c > 0 else None)
        has_ref = ref is not None
        r = np.asarray(ref, dtype=np.int64) if has_ref else np.zeros(1, dtype=np.int64)
        cb, fwd, c9b, m, opinions, contexts = _models(error, xdim, n, shift)
        state = dm._mix_state(coded, m, len(value), contexts)
        _near_decode_channel(v, r, has_ref, xdim, ydim, int(top[c]), int(near), int(radius), EVERY, state, coded, value, e,
                             cb, fwd, c9b, m, opinions, shift, dm._rf_state(xdim, has_ref, EVERY))
        rebuilt[c] = v
        error.append(e)
    for c in range(1, count):
        if differences:
            rebuilt[c] = rebuilt[c] + offset[c] + int(top[0])
    return rebuilt


class Part:
    """One image of channels coded in bands (GenericWriter2.Part): G, B-G and
    R-G; Y; or Co and Cg."""
    __slots__ = ("xdim", "ydim", "near", "radius", "shift", "differences", "top", "band", "rebuilt")


def code_part(value, given, top, xdim, ydim, near, radius, n, differences, shift):
    """Codes channels in n bands (code_band), the bands at the same time
    (GenericWriter2.codePart). Returns the Part, with the channels as rebuilt."""
    part = Part()
    part.xdim, part.ydim, part.near, part.radius, part.shift, part.differences, part.top = xdim, ydim, near, radius, shift, differences, top
    part.band = [None] * n
    part.rebuilt = [np.zeros(xdim * ydim, dtype=np.int64) for _ in value]

    def one(b):
        y0, y1 = band_start(b, n, ydim), band_start(b + 1, n, ydim)
        band = [np.asarray(v[y0 * xdim:y1 * xdim], dtype=np.int64) for v in value]
        ref = None if given is None else np.asarray(given[y0 * xdim:y1 * xdim], dtype=np.int64)
        part.band[b], back = code_band(band, ref, top, xdim, y1 - y0, near, radius, differences, shift)
        for c in range(len(value)):
            part.rebuilt[c][y0 * xdim:y1 * xdim] = back[c]
    vs.parallel(n, one)
    return part


def decode_part(band, count, given, top, xdim, ydim, near, radius, differences, shift):
    """Decodes a part's bands (decode_band), the bands at the same time
    (GenericWriter2.decodePart). Returns the channels."""
    n = len(band)
    channel = [np.zeros(xdim * ydim, dtype=np.int64) for _ in range(count)]

    def one(b):
        y0, y1 = band_start(b, n, ydim), band_start(b + 1, n, ydim)
        ref = None if given is None else np.asarray(given[y0 * xdim:y1 * xdim], dtype=np.int64)
        v = decode_band(band[b], count, ref, top, xdim, y1 - y0, near, radius, differences, shift)
        for c in range(count):
            channel[c][y0 * xdim:y1 * xdim] = v[c]
    vs.parallel(n, one)
    return channel


def from_ycocg(y, co, cg):
    """YCoCg-R undone: red, green and blue from Y, and Co and Cg (each plus
    255), kept to 0 to 255 (GenericWriter2.fromYCoCg)."""
    o = np.asarray(co, dtype=np.int64) - 255
    e = np.asarray(cg, dtype=np.int64) - 255
    t = np.asarray(y, dtype=np.int64) - (e >> 1)
    g = e + t
    b = t - (o >> 1)
    r = b + o
    return [np.clip(r, 0, 255), np.clip(g, 0, 255), np.clip(b, 0, 255)]


def colours(coded, top):
    """The colours, in source's order (red, green, blue), from G, and B - G
    and R - G as coded (each plus top), kept to 0 to top (GenericWriter2.colours)."""
    g = coded[0]
    return [np.clip(coded[1] - top + g, 0, top), g.copy(), np.clip(coded[2] - top + g, 0, top)]


def full_size(v, from_width, xdim, ydim, shift):
    """A channel made full size again (resize_mapper.resize2), then its bits
    shifted back (GenericWriter2.rebuiltFull)."""
    if from_width != xdim:
        v = rm.resize2(v, from_width, xdim, ydim)
    if shift != 0:
        v = dm.shift(v, shift)
    return np.asarray(v, dtype=np.int64)


def write_file(out, parts, image_xdim, image_ydim, pixel_shift, pixel_quant, chroma, chroma_shift, near, chroma_near):
    """Writes the Generic 2 format (GenericWriter2.writeFile): FORMAT_ID,
    FORMAT_VERSION, width and height (unsigned shorts), the Color
    Resolution, the Pixel Resolution, the Chroma Resolution and the Chroma
    Color Resolution (bytes), Pixel Error and Chroma Error (unsigned shorts);
    each part's fit radius (a byte each); the number of bands n (a byte);
    per part its n band lengths (ints); then the parts' bands (code_band's
    layout)."""
    out.write_byte(FORMAT_ID)
    out.write_byte(FORMAT_VERSION)
    out.write_short(image_xdim)
    out.write_short(image_ydim)
    out.write_byte(pixel_shift)
    out.write_byte(pixel_quant)
    out.write_byte(chroma)
    out.write_byte(chroma_shift)
    out.write_short(near)
    out.write_short(chroma_near)
    for p in parts:
        out.write_byte(p.radius)
    n = len(parts[0].band)
    out.write_byte(n)
    for p in parts:
        for b in range(n):
            out.write_int(len(p.band[b]))
    for p in parts:
        for b in range(n):
            out.write(p.band[b])


# =============================================================================
# The coding, without the window
# =============================================================================

class GenericCoder2(GenericCoder):
    """generic_writer.py's image, smoothing and preview, with this module's
    coding: apply() codes the image (so the preview is the image as decoded),
    save() writes what apply coded."""

    def __init__(self, rgb, file_length=0, deep=None):
        super().__init__(rgb, file_length, deep)
        self.pixel_quant = 0
        self.pixel_shift = 0
        # Chroma 10, Pixel Error 2, Chroma Error 8: on the backyard2 crops the
        # setting closest to JPEG's size at the same quality. A deep image
        # has no Chroma, and its Pixel Error starts at 2 8-bit levels' worth.
        self.chroma = 10
        self.chroma_shift = 0
        self.near = 2
        self.chroma_near = 8
        if deep is not None:
            self.near = 2 << (self.depth - 8)
        self.parts = None
        self.coded_chroma = 0
        self.rebuilt = None
        self.code_time = 0.0
        self.applied_settings = None

    def settings_key(self):
        """The settings apply codes with (GenericWriter2.settingsKey)."""
        return (self.pixel_quant, self.pixel_shift, self.chroma, self.chroma_shift, self.near, self.chroma_near, self.bands_used(),
                tuple(self.smooth_bilateral), tuple(self.smooth_anisotropic))

    def code(self):
        """Quantizes as LS_Writer2 does, codes the parts (code_part) and
        keeps them, and the image as rebuilt, full size, in rebuilt
        (GenericWriter2.applyImpl). Without a Chroma Resolution the parts
        are G, B-G and R-G; with one, Y at the Pixel Resolution, and Co and Cg
        (YCoCg-R, each plus 255) smaller again by the Chroma Resolution."""
        start = time.perf_counter()
        self.applied = False
        w, h = dm.get_quantized_size(self.image_xdim, self.image_ydim, self.pixel_quant)
        n = self.bands_used()
        if self.chroma == 0 or self.deep is not None:
            q = self.quantized_channels((w, h))
            top = ((1 << self.depth) - 1) >> self.pixel_shift
            v = [q[1], q[0], q[2]]
            part = code_part(v, None, [top, 2 * top, 2 * top], w, h, self.near, luma_radius(self.near, top), n, True, self.context_shift())
            self.parts = [part]
            self.coded_chroma = 0
            rgb = colours(part.rebuilt, top)
            self.rebuilt = [full_size(c, w, self.image_xdim, self.image_ydim, self.pixel_shift) for c in rgb]
        else:
            src = self.coding_source()
            r, g, b = (np.asarray(c, dtype=np.int64) for c in src)
            o = r - b
            t = b + (o >> 1)
            e = g - t
            y = t + (e >> 1)
            co = o + 255
            cg = e + 255
            cw, ch = dm.get_quantized_size(w, h, self.chroma)
            yq = y
            if self.pixel_quant != 0:
                yq = rm.resize2(yq, self.image_xdim, w, h)
            yq = np.asarray(dm.quantize_channel(yq, self.pixel_shift, 255), dtype=np.int64)
            cq = [np.asarray(dm.quantize_channel(rm.resize2(c, self.image_xdim, cw, ch), self.chroma_shift, 510), dtype=np.int64)
                  for c in (co, cg)]
            # Y first: Co and Cg's fits use it as rebuilt, made their size.
            p0 = code_part([yq], None, [255 >> self.pixel_shift], w, h, self.near, luma_radius(self.near, 255 >> self.pixel_shift), n, False, 0)
            y_small = rm.resize2(p0.rebuilt[0], w, cw, ch)
            ctop = 510 >> self.chroma_shift
            p1 = code_part(cq, y_small, [ctop, ctop], cw, ch, self.chroma_near, chroma_radius(self.chroma_near, ctop), n, False, 0)
            self.parts = [p0, p1]
            self.coded_chroma = self.chroma
            yy = full_size(p0.rebuilt[0], w, self.image_xdim, self.image_ydim, self.pixel_shift)
            oo = full_size(p1.rebuilt[0], cw, self.image_xdim, self.image_ydim, self.chroma_shift)
            ee = full_size(p1.rebuilt[1], cw, self.image_xdim, self.image_ydim, self.chroma_shift)
            self.rebuilt = from_ycocg(yy, oo, ee)
        self.code_time = time.perf_counter() - start
        self.applied = True
        self.applied_settings = self.settings_key()

    def file_bytes(self):
        """The file save writes: a deep image's prefix, then write_file's."""
        out = DataOutput()
        write_file(out, self.parts, self.image_xdim, self.image_ydim, self.pixel_shift, self.pixel_quant, self.coded_chroma,
                   self.chroma_shift, self.near, self.chroma_near)
        data = out.to_bytes()
        if self.deep is not None:
            data = self.deep.prefix() + data
        return data

    def preview_pixels(self):
        """The image as rebuilt, as shown (with the Error Correction, preview
        only): an (ydim, xdim, 3) uint8 array."""
        bgr = self.rebuilt
        if self.correction != 0:
            f = self.correction / 10.0
            bgr = [v + ((self.source[c] - v) * f).astype(np.int64) for c, v in enumerate(bgr)]
        return self.preview(bgr)

    def apply(self):
        """Codes the image if the settings have changed since the last time
        (code), and returns the preview (preview_pixels)."""
        if not (self.applied and self.applied_settings == self.settings_key()):
            self.code()
        return self.preview_pixels()

    def save(self, filename="foo"):
        """Writes what the last Apply coded (Apply again first if the Bands
        have changed since), and with the Decode Check on, decodes it back
        and compares it with what Apply rebuilt (GenericWriter2.save).
        Returns the file size."""
        if len(self.parts[0].band) != self.bands_used():
            self.code()
        data = self.file_bytes()
        with open(filename, "wb") as f:
            f.write(data)
        check = "off"
        if self.decode_check:
            start = time.perf_counter()
            if not self.check():
                print("WARNING: the coding does not decode back to the image Apply rebuilt.")
            check = vs.format_duration(time.perf_counter() - start)
        first = self.parts[0]
        print("Saved %s: %s bytes" % (os.path.basename(filename), format(len(data), ",")))
        if self.coded_chroma > 0:
            second = self.parts[1]
            print("Coded Y %d x %d, Pixel Error %d; Co and Cg %d x %d, Chroma Error %d, %d bits dropped; LS deltas, context aware" % (
                first.xdim, first.ydim, self.near, second.xdim, second.ydim, self.chroma_near, self.chroma_shift))
        else:
            print("Coded %d x %d, Pixel Error %d; LS deltas, context aware" % (first.xdim, first.ydim, self.near))
        print("Compression rate %.4f; coded in %s (Apply), decode check %s" % (len(data) / self.raw_size(), vs.format_duration(self.code_time), check))
        return len(data)

    def check(self):
        """Decodes the parts back and compares them with the values code
        rebuilt (File > Decode Check). Returns whether they're the same."""
        same = True
        for i, p in enumerate(self.parts):
            given = None
            if i == 1:
                given = rm.resize2(self.parts[0].rebuilt[0], self.parts[0].xdim, p.xdim, p.ydim)
            back = decode_part(p.band, len(p.rebuilt), given, p.top, p.xdim, p.ydim, p.near, p.radius, p.differences, p.shift)
            for c in range(len(back)):
                if not np.array_equal(back[c], p.rebuilt[c]):
                    same = False
        return same


def error_pixels(decoded, original):
    """The Error view (GenericWriter2.errorPixels): each colour's error,
    decoded less original as shown, drawn as 128 plus the error times a
    scale (mid grey where there's none, brighter where the decoded value is
    too high, darker where too low), the scale making the top 1% of errors
    full brightness, 1 to MAX_ERROR_SCALE (0 with no error at all). Returns
    (the pixels, the scale)."""
    d = decoded.astype(np.int64) - original.astype(np.int64)
    count = np.bincount(np.abs(d).ravel(), minlength=256)
    so_far = np.cumsum(count)
    top = int(np.argmax(so_far >= d.size * 99 // 100))
    largest = int(np.nonzero(count)[0].max())
    if top == 0:
        top = largest
    if largest == 0:
        scale = 0
    else:
        scale = max(1, min(MAX_ERROR_SCALE, 127 // top))
    return np.clip(128 + d * scale, 0, 255).astype(np.uint8), scale


# =============================================================================
# The window
# =============================================================================

def open_image(parent=None):
    from PySide6.QtWidgets import QFileDialog
    path, _ = QFileDialog.getOpenFileName(parent, "Open Image", "",
                                          "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp *.pgm *.ppm);;All files (*)")
    if path:
        GenericWriter2(path)


_open_writers = []


class GenericWriter2:
    """GenericWriter2's window: File (Open, Reset, Save, Decode Check), View
    (the zooms; Decoded, Original, Error; Switch), Quantization (Pixel
    Resolution, Pixel Error, Color Resolution, the Chroma submenu, the
    Smoothing submenu, Error Correction) and Bands."""

    def __init__(self, filename, output_file=vs.DEFAULT_OUTPUT):
        from PySide6.QtCore import QTimer
        from PySide6.QtGui import QAction, QActionGroup, QKeySequence

        self.filename = filename
        self.output_file = output_file   # the file Save writes
        try:
            self.coder = c = GenericCoder2.for_file(filename)
        except IOError as e:
            vs.show_error(None, str(e))
            return
        self.updating = False            # the sliders being set together (Reset, the camera's levels): one apply at the end
        self.showing = SHOW_DECODED      # what the window shows (View menu)
        self.error_scale = 0             # the Error view's scale
        self.coded_status = None         # the last Apply's size and rate
        bits = ""
        if c.deep is not None:
            bits = ", %d bits" % c.depth
        print("Loaded %s, %d x %d (%s pixels)%s" % (filename, c.image_xdim, c.image_ydim, format(c.image_xdim * c.image_ydim, ","), bits))
        self.original = c.original_preview()

        self.view = view = vs.ImageWindow("Generic Writer 2  " + filename, c.image_xdim, c.image_ydim)
        bar = view.menuBar()
        _open_writers.append(self)
        view.destroyed.connect(lambda *_: _open_writers.remove(self) if self in _open_writers else None)

        file_menu = bar.addMenu("File")
        a = QAction("Open...", view, shortcut=QKeySequence("Ctrl+O"))
        a.triggered.connect(lambda: open_image(view))
        file_menu.addAction(a)
        file_menu.addSeparator()
        a = QAction("Reset", view)
        a.triggered.connect(self.reset)
        file_menu.addAction(a)
        a = QAction("Save", view)
        a.triggered.connect(self.save)
        file_menu.addAction(a)
        a = QAction("Decode Check", view, checkable=True)
        a.setChecked(c.decode_check)
        a.toggled.connect(lambda on: setattr(c, "decode_check", on))
        file_menu.addAction(a)

        # View menu: the zooms, then what's shown: the image as decoded (with
        # the Error Correction), the original, or the error (redraw). Ctrl+T
        # switches between decoded and original, to compare them in place.
        view_menu = view.make_view_menu()
        view_menu.addSeparator()
        group = QActionGroup(view)
        group.setExclusive(True)
        self.show_action = {}
        for what, name, keys in ((SHOW_DECODED, "Decoded", "Ctrl+D"), (SHOW_ORIGINAL, "Original", "Ctrl+G"), (SHOW_ERROR, "Error", "Ctrl+E")):
            a = QAction(name, view, checkable=True, shortcut=QKeySequence(keys))
            a.setChecked(what == SHOW_DECODED)
            a.triggered.connect(lambda _=False, what=what: self.show(what))
            group.addAction(a)
            view_menu.addAction(a)
            self.show_action[what] = a
        a = QAction("Switch Decoded and Original", view, shortcut=QKeySequence("Ctrl+T"))
        a.triggered.connect(self.switch)
        view_menu.addAction(a)

        # Quantization: Pixel Resolution and Pixel Error, then the Color
        # Resolution. A slider being dragged codes when it's let go, the
        # arrow keys at each step. (A deep image's Pixel Error is in its own
        # values' levels: the slider goes as far, in 8-bit levels, as an
        # 8-bit image's.)
        quant = bar.addMenu("Quantization")
        self.sliders = {}
        near_top = MAX_NEAR
        if c.deep is not None:
            near_top = MAX_NEAR << (c.depth - 8)
        for key, title, lo, hi in (("pixel_quant", "Pixel Resolution", 0, 10), ("near", "Pixel Error", 0, near_top),
                                   ("pixel_shift", "Color Resolution", 0, c.depth - 1)):
            quant.addAction(self._slider(key, title, lo, hi))
        # Chroma (a submenu, 8-bit images): Y, Co and Cg, Co and Cg smaller
        # (Chroma Resolution), with their own Color Resolution and Pixel
        # Error (Chroma Error). The last two only do something with a Chroma
        # Resolution: greyed out while it's 0 (update_chroma_controls).
        chroma_menu = quant.addMenu("Chroma")
        chroma_menu.setToolTipsVisible(True)
        self.chroma_actions = []
        for key, title, hi in (("chroma", "Chroma Resolution", 10), ("chroma_shift", "Chroma Color Resolution", 8),
                               ("chroma_near", "Chroma Error", MAX_CHROMA_NEAR)):
            act = self._slider(key, title, 0, hi)
            chroma_menu.addAction(act)
            self.chroma_actions.append(act)
        if c.deep is not None:
            chroma_menu.setEnabled(False)
            chroma_menu.menuAction().setToolTip("For 8-bit images")
        self.update_chroma_controls()
        # Smoothing (a submenu): G, G-R and G-B, each opening its two sliders.
        smooth_menu = quant.addMenu("Smoothing")
        self.smooth_sliders = []
        for ch, channel in enumerate(sm.CHANNEL_NAMES):
            act, sliders = vs.make_sliders_dialog(view, channel, sm.FILTER_NAMES, 0, sm.MAX_LEVEL,
                                                  (c.smooth_bilateral[ch], c.smooth_anisotropic[ch]),
                                                  (lambda v, ch=ch: self._set_smoothing("smooth_bilateral", ch, 2 * ch, v),
                                                   lambda v, ch=ch: self._set_smoothing("smooth_anisotropic", ch, 2 * ch + 1, v)))
            for slider in sliders:
                slider.sliderReleased.connect(self.apply)
            smooth_menu.addAction(act)
            self.smooth_sliders += sliders
        # The levels measured for the camera at the shot's ISO (smooth_mapper.levels_for).
        smooth_menu.addSeparator()
        text = {}
        levels = None
        if c.deep is not None:
            text = c.deep.text
            levels = sm.levels_for(text.get("Source"), exif.f_number_of(text), exif.iso_of(text))
        if levels:
            iso_act = QAction("Levels for %s at ISO %d" % (text.get("Source"), exif.iso_of(text)), view)
            iso_act.triggered.connect(lambda _=False: self._set_levels(levels))
        else:
            iso_act = QAction("Levels for the Camera and ISO", view)
            iso_act.setEnabled(False)
            if c.deep is None:
                iso_act.setToolTip("For 16-bit camera PNGs (arw_demosaic.py's)")
            else:
                iso_act.setToolTip("No levels measured for this camera (or the PNG doesn't give its ISO)")
            smooth_menu.setToolTipsVisible(True)
        smooth_menu.addAction(iso_act)
        # Error Correction: blends the preview back toward the original by
        # correction/10. Preview only: nothing is coded again (redraw).
        quant.addSeparator()
        act, self.sliders["correction"] = vs.make_slider_dialog(view, "Error Correction", 0, 10, c.correction, self._set_correction)
        quant.addAction(act)

        # Bands menu: Save codes the image as this many bands of rows, each
        # decodable on its own, for a small cost per band boundary.
        bands_menu = bar.addMenu("Bands")
        act, self.bands_slider = vs.make_slider_dialog(view, "Number of Bands", 1, MAX_BANDS, c.bands, self._set_bands)
        bands_menu.addAction(act)

        view.set_image(self.original)
        view.show_window()
        QTimer.singleShot(0, self.apply)

    def _slider(self, key, title, lo, hi):
        """A Quantization slider for the coder's setting key: codes again
        when it's let go, or at each step of the arrow keys."""
        def changed(v):
            setattr(self.coder, key, v)
            if key == "chroma":
                self.update_chroma_controls()
            if self.settled(self.sliders[key]):
                self.apply()
        act, slider = vs.make_slider_dialog(self.view, title, lo, hi, getattr(self.coder, key), changed)
        slider.sliderReleased.connect(self.apply)
        self.sliders[key] = slider
        return act

    def settled(self, slider):
        """Whether a slider's change should code: not while it's dragged, nor
        while the sliders are set together."""
        return not self.updating and not slider.isSliderDown()

    def update_chroma_controls(self):
        """Enables the Chroma Color Resolution and Chroma Error (their menu
        items and sliders) only when they do something: with a Chroma
        Resolution above 0, on an 8-bit image; greyed out, their tool tips
        say why (GenericWriter2.updateChromaControls)."""
        c = self.coder
        has_chroma = c.chroma > 0 and c.deep is None
        why = ""
        if c.deep is not None:
            why = "For 8-bit images"
        elif not has_chroma:
            why = "Set the Chroma Resolution above 0 first"
        for act, key in zip(self.chroma_actions[1:], ("chroma_shift", "chroma_near")):
            act.setEnabled(has_chroma)
            act.setToolTip(why)
            self.sliders[key].setEnabled(has_chroma)
            self.sliders[key].setToolTip(why)
        if c.deep is not None:
            self.sliders["chroma"].setEnabled(False)

    def _set_smoothing(self, key, ch, i, v):
        """A Smoothing slider: channel ch's bilateral or anisotropic level (key)."""
        getattr(self.coder, key)[ch] = v
        if self.settled(self.smooth_sliders[i]):
            self.apply()

    def _set_levels(self, levels):
        """Smoothing's levels all at once (a camera's for an ISO): the sliders set, one apply."""
        c = self.coder
        self.updating = True
        for ch in range(3):
            c.smooth_bilateral[ch], c.smooth_anisotropic[ch] = levels[0][ch], levels[1][ch]
            self.smooth_sliders[2 * ch].setValue(levels[0][ch])
            self.smooth_sliders[2 * ch + 1].setValue(levels[1][ch])
        self.updating = False
        print("Smoothing: %s bilateral, %s anisotropic" % (list(levels[0]), list(levels[1])))
        self.apply()

    def _set_correction(self, v):
        self.coder.correction = v
        if not self.updating:
            self.redraw()

    def _set_bands(self, v):
        self.coder.bands = v
        self.view.set_status(self.status_text())

    def reset(self):
        """Everything to 0 (lossless), coded once at the end."""
        c = self.coder
        c.pixel_quant = c.pixel_shift = c.correction = 0
        c.chroma = c.chroma_shift = c.near = c.chroma_near = 0
        c.smooth_bilateral = [0] * 3
        c.smooth_anisotropic = [0] * 3
        self.updating = True
        for key, slider in self.sliders.items():
            slider.setValue(getattr(c, key))
        for slider in self.smooth_sliders:
            slider.setValue(0)
        self.updating = False
        self.update_chroma_controls()
        self.apply()

    def apply(self):
        """Codes the image (if the settings changed) and redraws."""
        c = self.coder
        if c.applied and c.applied_settings == c.settings_key():
            return
        try:
            c.code()
            size = len(c.file_bytes())
            rate = size / c.raw_size()
            self.coded_status = "%s bytes, compression rate %.4f" % (format(size, ","), rate)
            print("Apply coded the image in %s: %s bytes, compression rate %.4f" % (vs.format_duration(c.code_time), format(size, ","), rate))
        except Exception as e:
            import traceback
            traceback.print_exc()
            print("Apply: %r" % e)
        self.redraw()

    def status_text(self):
        """The title's text in place of the zoom: the last Apply's size and
        rate, what's shown if it isn't the decoded image, and the bands."""
        text = "coding..."
        if self.coded_status is not None:
            text = self.coded_status
        if self.showing == SHOW_ORIGINAL:
            text += "  |  showing the original"
        elif self.showing == SHOW_ERROR and self.error_scale == 0:
            text += "  |  showing the error: none"
        elif self.showing == SHOW_ERROR:
            text += "  |  showing the error x%d, grey = none" % self.error_scale
        if self.coder.bands_used() > 1:
            text += "  |  " + self.coder.band_text()
        return text

    def show(self, what):
        """Shows the decoded image, the original or the error (View menu)."""
        self.showing = what
        self.redraw()

    def switch(self):
        """Switches between the decoded image and the original (Ctrl+T)."""
        if self.showing == SHOW_ORIGINAL:
            what = SHOW_DECODED
        else:
            what = SHOW_ORIGINAL
        self.show_action[what].setChecked(True)
        self.show(what)

    def redraw(self):
        """Draws what the View menu chose from the last Apply's image,
        without coding again (GenericWriter2.redraw), and the title."""
        if self.coder.rebuilt is None:
            return
        if self.showing == SHOW_ORIGINAL:
            self.view.set_image(self.original)
        else:
            shown = self.coder.preview_pixels()
            if self.showing == SHOW_ERROR:
                shown, self.error_scale = error_pixels(shown, self.original)
            self.view.set_image(shown)
        self.view.set_status(self.status_text())

    def save(self):
        c = self.coder
        if not c.applied:
            self.apply()
        if not c.applied:
            vs.show_error(self.view, "Nothing saved: the last Apply failed.")
            return
        try:
            c.save(self.output_file)
        except Exception as e:
            import traceback
            traceback.print_exc()
            if os.path.exists(self.output_file):
                os.remove(self.output_file)
            vs.show_error(self.view, "Save failed: %r" % e)


def main():
    from PySide6.QtWidgets import QApplication
    app = QApplication(sys.argv)
    if len(sys.argv) > 1:
        # The image, and the file Save writes ("foo" if none is given).
        GenericWriter2(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else vs.DEFAULT_OUTPUT)
    else:
        open_image()
    if not _open_writers:
        return
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
