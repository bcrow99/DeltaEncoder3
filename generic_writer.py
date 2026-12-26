#!/usr/bin/env python3
"""
generic_writer.py version 1.4 -- GenericWriter.java for Python (PySide6).

simple_writer2.py and huffman_writer.py in one, with a choice of deltas: the
same image, the same Apply and the same channels (green, blue-green and
red-green, SET_ID), with the deltas chosen by the Delta menu and the coding by
the Entropy menu. Nothing is coded until Save. Pixel Resolution resizes with
resize_mapper.resize2 (centred). The Bands menu splits the image into up to
MAX_BANDS bands of rows that a reader can decode at the same time, for a small
cost per band boundary.

Quantization > Smoothing smooths the image before it's quantized
(smooth_mapper: G, G-R and G-B, each with its own Bilateral and Anisotropic
levels, 0, not used, to 10, the bilateral filter first): edge-preserving
noise reduction, which costs a little detail and saves bits. The files are the same
format (a reader decodes the smoothed image); the smoothing is the same, to
the bit, as GenericWriter.java's and NativeWriter's.

Deep images: a 16-bit PNG whose values have more than 8 bits (such as
arw_demosaic.py's camera colours, 14 bits) is coded at its own precision
(deep_image.py): Color Resolution then drops up to depth - 1 bits, Smoothing
works in a square-root domain where the noise is even (smooth_mapper's deep
images), and the preview shows the values as
DeepImage.display_pixels makes them (camera colours with their white
balance, colour matrix and sRGB curve). The file starts with DeepImage's
prefix (deep_image.PREFIX_ID, the depth and the PNG's description: profile,
gamma, text entries), then is the usual format; 8-bit images' files are
unchanged. The same files as GenericWriter.java's, byte for byte.

The Delta menu chooses the deltas:
  LS:  every interior pixel predicted by the least-squares fit from the rows
       above (delta_mapper's _rf_*, DeltaMapper.RowFit: the window is the
       RADIUS rows above, solved at every EVERY-th pixel along a row; a
       channel's fit uses the channel before it). The default.
  Avg: the classic average filter (delta_mapper.get_deltas' type 2: each
       pixel from (left + above) / 2), no fit.

The Entropy menu chooses the coding:
  Context aware: the deltas context-aware coded with the second opinions
       (delta_mapper.pack_mixed_deltas; a channel's contexts use the deltas
       of the channels before it). Simple 2 format 'F': version 2 with LS,
       the same files as simple_writer2.py; 3 with Avg (the delta type after
       the Pixel Resolution). The default.
  Context tables: fixed tables chosen by each delta's context (its
       neighbours' activity and its second opinion, the channel's own): each
       channel's deltas counted by context, the counts written as tables,
       the deltas rANS coded with them (context_tables.code); a channel's
       coding uses no other channel. Context tables format 'T' 2, always
       with the delta type (1, the context aware coding's contexts: read,
       not written). A little bigger than context aware, several times
       faster to decode.
  Huffman: each channel's deltas as huffman_writer.py codes them
       (huffman_writer.huffman_code); no contexts, so a channel's coding uses
       no other channel. Huffman format 'H': version 3 with LS, the same files
       as huffman_writer.py; 4 with Avg (1 and 2 had the code lengths
       Deflated: read, not written). Bigger files, faster to decode.
  Huffman tables (neighbour Huffman): each channel's deltas Huffman coded
       with tables chosen from the neighbours and a second opinion, a run
       mode and pairs in the quiet parts (neighbour_mapper.neighbour_code);
       no contexts across channels. Neighbour Huffman format 'N' 3 (the
       delta type always after the Pixel Resolution; 2 and 1 are read), the
       same files as HuffmanWriter2.java.

The files are GenericWriter.java's (and NativeEncoder's NativeWriter's),
byte for byte, read by generic_reader.py and GenericReader.java (versions 2
and 1 by simple_reader2.py and huffman_reader.py too). Saves to the output
file given, or "foo", as the Java version does.

    python3 generic_writer.py [image [output]]

The coding (class GenericCoder) is separate from the window:

    coder = GenericCoder(viewer_support.read_image("photo.png"))
    coder.delta_type = DELTA_AVERAGE; coder.apply(); coder.save("photo.gen")

    coder = GenericCoder.for_file("camera.png")   # 8-bit or deep, as the file is
"""

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import delta_mapper as dm
import resize_mapper as rm
import huffman_writer as hw
import neighbour_mapper as nm
import context_tables as ct
import deep_image
import exif
import smooth_mapper as sm
import viewer_support as vs
from java_io import DataInput, DataOutput
from simple_writer import band_start
from simple_writer2 import SET_ID, CHANNELS, RADIUS, EVERY, SimpleCoder2  # noqa: F401  (SET_ID and CHANNELS: generic_reader reads them from here)

SIMPLE_ID = ord('F')
SIMPLE_VERSION = 2              # the Simple 2 format with the LS deltas: simple_writer2.py's
SIMPLE_VERSION_DELTA_TYPE = 3   # version 2 with a byte, the delta type, after the Pixel Resolution: written for the average deltas
HUFFMAN_ID = ord('H')
HUFFMAN_VERSION = 3             # the Huffman format with the LS deltas: huffman_writer.py's (the code lengths coded compactly, no Deflate)
HUFFMAN_VERSION_DELTA_TYPE = 4  # version 3 with the delta type, as above
HUFFMAN_VERSION_DEFLATE, HUFFMAN_VERSION_DEFLATE_DELTA_TYPE = 1, 2   # the versions before, the code lengths Deflated: read, not written
ENTROPY_MIXED, ENTROPY_HUFFMAN, ENTROPY_NEIGHBOUR, ENTROPY_TABLES = 0, 1, 2, 3
ENTROPY_NAMES = ("Context aware", "Huffman", "Huffman tables", "Context tables")   # the Entropy menu (neighbour Huffman: its tables chosen by the neighbours)
ENTROPY_MENU = (ENTROPY_MIXED, ENTROPY_TABLES, ENTROPY_HUFFMAN, ENTROPY_NEIGHBOUR)   # the Entropy menu's order: each context coding before the Huffman one like it
FORMAT_IDS = (0, 0, ord('N'), ord('T'))   # the formats after Huffman, by entropy type: Neighbour Huffman's (HuffmanWriter2.java's), Context tables'
TABLES_VERSION = ct.VERSION     # the Context tables format's version, its coding's
FORMAT_VERSION = nm.VERSION     # their version, with the delta type always there: the coding's (3, with the second opinions)
FORMAT_VERSION_FLIPPED = nm.VERSION_FLIPPED       # the versions before (2, the signs flipped; 1, not): read, not written
FORMAT_VERSION_UNFLIPPED = nm.VERSION_UNFLIPPED
DELTA_LS, DELTA_AVERAGE = 0, 1
DELTA_NAMES = ("LS", "Avg")
MAX_BANDS = 64                  # the most bands Save offers (GenericWriter.MAX_BANDS)


def encode(value, mins, xdim, image_xdim, image_ydim, pixel_shift, pixel_quant, n, delta_type, entropy_type, check=False, shift=0):
    """Codes the channels (as quantized, in coding order, difference
    channels less their minimums mins) and returns (the file's bytes, the
    seconds the decode check took) (GenericWriter.encode). Header: the
    format's id and version (SIMPLE_ID or HUFFMAN_ID: the version for LS, or
    the one with the delta type; or FORMAT_IDS[entropy_type] and
    FORMAT_VERSION or TABLES_VERSION), width, height (unsigned shorts), pixel_shift,
    pixel_quant, the delta type (an unsigned byte, only in the versions with
    it); per channel (coding order) int min; the number of
    bands n (an unsigned byte), n int lengths, and the n bands. Band b is rows
    band_start(b) to band_start(b + 1) of the quantized image, coded as an
    image of its own (the fit and the contexts start again at its top): per
    channel, int init, then its deltas coded: context aware
    (pack_mixed_deltas, with the second opinions), Context tables
    (context_tables.code), Huffman
    (huffman_writer.huffman_code) or neighbour Huffman
    (neighbour_mapper.neighbour_code); Context tables and neighbour Huffman
    use the values too (their second opinions).

    With LS, each channel is fitted once over the whole image; the bands'
    deltas come from it, with only each band's first rows fitted again
    (delta_mapper.get_row_fit_band_deltas). The average deltas are found a
    band at a time. A channel's coding needs only the deltas of the channels
    before it (context aware) or its own (the others), so its bands are coded
    while the next channel's deltas are found. Once everything is coded, if
    check is set, each band's channels are checked by decoding them back, at
    the same time; the time that took is returned (0 without it), so the
    coding can be timed without it. shift: the contexts' (a deep image's,
    deep_image.DeepImage.context_shift; 0 for 8-bit images): the context
    aware coding and Context tables see the deltas and values shifted right
    by it (neighbour Huffman sees them as they are)."""
    alone = entropy_type != ENTROPY_MIXED   # each channel coded on its own
    value = [np.asarray(v, dtype=np.int64) for v in value]
    rows = len(value[0]) // xdim
    d = [[None] * 3 for _ in range(n)]          # [band][channel]
    coded = [[None] * 3 for _ in range(n)]

    def band(b, i):
        y0, y1 = band_start(b, n, rows), band_start(b + 1, n, rows)
        return value[i][y0 * xdim:y1 * xdim]

    def code(b, i):
        if entropy_type == ENTROPY_HUFFMAN:
            coded[b][i] = hw.huffman_code(d[b][i])
        elif entropy_type == ENTROPY_NEIGHBOUR:
            coded[b][i] = nm.neighbour_code(d[b][i], value[i], band_start(b, n, rows) * xdim, xdim)
        elif entropy_type == ENTROPY_TABLES:
            coded[b][i] = ct.code(d[b][i], value[i], band_start(b, n, rows) * xdim, xdim, shift)
        else:
            coded[b][i] = dm.pack_mixed_deltas(d[b][i], band(b, i), d[b][:i], xdim, True, shift)

    def check_band(b, i):
        dd = np.asarray(d[b][i], dtype=np.int64)
        if alone:
            if entropy_type == ENTROPY_HUFFMAN:
                back = hw.huffman_decode(DataInput(coded[b][i]), len(dd))
            elif entropy_type == ENTROPY_TABLES:
                h = ct.read(DataInput(coded[b][i]))
                h.shift = shift
                back = ct.decode_known(h, value[i], band_start(b, n, rows) * xdim, dd, xdim)
            else:
                back = nm.neighbour_decode_known(nm.neighbour_read(DataInput(coded[b][i])), value[i], band_start(b, n, rows) * xdim, dd, xdim)
            # (Delta 0 isn't coded: the band's first value, init, is written instead.)
            same = len(back) == len(dd) and np.array_equal(back[1:], dd[1:])
        else:
            ch = band(b, i)
            back = dm.unpack_mixed_deltas(coded[b][i], ch, d[b][:i], xdim, ch - dd, shift)
            same = np.array_equal(back, dd)
        if not same:
            print("WARNING: band %d channel %d deltas do not decode back." % (b, i))

    jobs = []
    with ThreadPoolExecutor(max(1, min(3 * n, os.cpu_count() or 1))) as coder:
        try:
            for i in range(3):
                if delta_type == DELTA_LS:
                    ref = value[i - 1] if i > 0 else None
                    whole = dm.get_row_fit_deltas(value[i], ref, xdim, rows, RADIUS, EVERY)
                    for b in range(n):
                        y0, y1 = band_start(b, n, rows), band_start(b + 1, n, rows)
                        d[b][i] = whole if n == 1 else dm.get_row_fit_band_deltas(whole, value[i], ref, xdim, y0, y1, RADIUS, EVERY)
                else:
                    for b in range(n):
                        y0, y1 = band_start(b, n, rows), band_start(b + 1, n, rows)
                        d[b][i] = dm.get_deltas(band(b, i), xdim, y1 - y0, 2)[0]
                jobs += [coder.submit(code, b, i) for b in range(n)]
        finally:
            for j in jobs:
                j.result()
        # The check (if asked for), once everything is coded (so its time can
        # be told apart).
        check_time = 0.0
        if check:
            start = time.perf_counter()
            for j in [coder.submit(check_band, b, i) for b in range(n) for i in range(3)]:
                j.result()
            check_time = time.perf_counter() - start

    out = DataOutput()
    with_type = delta_type != DELTA_LS
    if entropy_type == ENTROPY_HUFFMAN:
        out.write_byte(HUFFMAN_ID); out.write_byte(HUFFMAN_VERSION_DELTA_TYPE if with_type else HUFFMAN_VERSION)
    elif entropy_type == ENTROPY_MIXED:
        out.write_byte(SIMPLE_ID); out.write_byte(SIMPLE_VERSION_DELTA_TYPE if with_type else SIMPLE_VERSION)
    else:
        out.write_byte(FORMAT_IDS[entropy_type]); out.write_byte(TABLES_VERSION if entropy_type == ENTROPY_TABLES else FORMAT_VERSION)
        with_type = True
    out.write_short(image_xdim); out.write_short(image_ydim)
    out.write_byte(pixel_shift); out.write_byte(pixel_quant)
    if with_type:
        out.write_byte(delta_type)
    for i in range(3):
        out.write_int(int(mins[i]))
    out.write_byte(n)
    bands = []
    for b in range(n):
        y0 = band_start(b, n, rows)
        bo = DataOutput()
        for i in range(3):
            bo.write_int(int(value[i][y0 * xdim]))
            bo.write(coded[b][i])
        bands.append(bo.to_bytes())
    for bb in bands:
        out.write_int(len(bb))
    for bb in bands:
        out.write(bb)
    return out.to_bytes(), check_time


# =============================================================================
# The coding, without the window
# =============================================================================

class GenericCoder(SimpleCoder2):
    """SimpleCoder2 with a choice of deltas and coding: apply() quantizes the
    channels (and makes the preview), as SimpleCoder2's does; save() codes
    (this module's encode) and writes the file."""

    def __init__(self, rgb, file_length=0, deep=None):
        """rgb: an (ydim, xdim, 3) array, R, G, B: 8-bit values, or a deep
        image's (deep: its deep_image.DeepImage, whose rgb this is)."""
        super().__init__(rgb, file_length)
        self.deep = deep                    # a deep image's description (None for an 8-bit image)
        self.depth = deep.depth if deep is not None else 8   # the bits of each value
        if self.pixel_shift > self.depth - 1:
            self.pixel_shift = self.depth - 1
        self.delta_type = DELTA_LS          # the Delta menu
        self.entropy_type = ENTROPY_MIXED   # the Entropy menu
        self.smooth_bilateral = [0] * 3     # Quantization > Smoothing: G, G-R and G-B's bilateral levels
        self.smooth_anisotropic = [0] * 3   # and anisotropic levels (0: not used)
        self._smoothed = None               # (the smoothed image, and the smoothing it was made with)
        self._smoothed_with = None

    @classmethod
    def for_file(cls, filename):
        """A coder for an image file: a deep image (a 16-bit PNG with more
        than 8 bits a value) at its precision, any other image as 8-bit
        values. Raises IOError with a message for the user if it can't be
        used."""
        deep = None
        if deep_image.is_deep_png(filename):
            deep = deep_image.read(filename)
            if deep.depth <= 8:
                deep = None   # 16-bit, but only 8 bits used: an ordinary image
        if deep is None:
            return cls(vs.read_image(filename), os.path.getsize(filename))
        if min(deep.width, deep.height) < vs.MIN_DIM or max(deep.width, deep.height) > vs.MAX_DIM:
            raise IOError("%s is %d x %d; images must be %d to %d pixels on a side." % (filename, deep.width, deep.height, vs.MIN_DIM, vs.MAX_DIM))
        coder = cls(deep.rgb, os.path.getsize(filename), deep)
        deep.rgb = None   # (the coder has the values now)
        return coder

    def coding_source(self):
        """The image to quantize: the original, or, with any of Smoothing's
        levels above 0, the original smoothed (smooth_mapper.smooth), kept
        until the smoothing changes (a deep image's at its depth)."""
        with_ = (tuple(self.smooth_bilateral), tuple(self.smooth_anisotropic))
        if max(with_[0]) == 0 and max(with_[1]) == 0:
            return self.source
        if self._smoothed is None or self._smoothed_with != with_:
            self._smoothed = sm.smooth(self.source, self.image_xdim, self.image_ydim, self.smooth_bilateral, self.smooth_anisotropic,
                                       depth=self.depth)
            self._smoothed_with = with_
        return self._smoothed

    def quantized_channels(self, size):
        """As SimpleCoder2's, a deep image's values rounded at its depth."""
        q = [None] * 3
        src = self.coding_source()
        top = (1 << self.depth) - 1

        def one(i):
            ch = src[i]
            if self.pixel_quant != 0:
                ch = rm.resize2(ch, self.image_xdim, size[0], size[1])
            q[i] = np.asarray(dm.quantize_channel(ch, self.pixel_shift, top), dtype=np.int64)
        vs.parallel(3, one)
        return q

    def preview(self, bgr):
        """A deep image's preview: its rebuilt values as DeepImage.display_pixels shows them."""
        if self.deep is None:
            return super().preview(bgr)
        return self.deep.display_pixels(bgr[0], bgr[1], bgr[2]).reshape(self.image_ydim, self.image_xdim, 3)

    def original_preview(self):
        """The original as the window first shows it: an (ydim, xdim, 3) uint8 array."""
        return self.preview(self.source)

    def raw_size(self):
        """The image's size uncoded: a byte a value, or two for a deep image."""
        return super().raw_size() * (2 if self.deep is not None else 1)

    def context_shift(self):
        """The contexts' shift save codes with: a deep image's
        (DeepImage.context_shift, at the Color Resolution), 0 for an 8-bit
        image."""
        if self.deep is None:
            return 0
        return self.deep.context_shift(self.pixel_shift)

    def encode(self):
        """(The file's bytes, the seconds the decode check took) (encode),
        a deep image's prefix first."""
        data, check = encode(self.value_list, self.channel_min, self.delta_xdim, self.image_xdim, self.image_ydim, self.pixel_shift, self.pixel_quant,
                             self.bands_used(), self.delta_type, self.entropy_type, self.decode_check,
                             self.context_shift())
        if self.deep is not None:
            data = self.deep.prefix() + data   # ahead of the usual format
        return data, check

    def timing_key(self):
        """The coding's name, for print_run_times: each choice of deltas and
        coding is code of its own, compiled the first time it runs."""
        return "GenericCoder %s %s" % (DELTA_NAMES[self.delta_type], ENTROPY_NAMES[self.entropy_type])

    def save(self, filename="foo"):
        """As SimpleCoder2.save, saying the deltas and coding first."""
        print("%s deltas, %s" % (DELTA_NAMES[self.delta_type], ENTROPY_NAMES[self.entropy_type]))
        return super().save(filename)


# =============================================================================
# The window
# =============================================================================

def open_image(parent=None):
    from PySide6.QtWidgets import QFileDialog
    path, _ = QFileDialog.getOpenFileName(parent, "Open Image", "",
                                          "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp *.pgm *.ppm);;All files (*)")
    if path:
        GenericWriter(path)


_open_writers = []


class GenericWriter:
    def __init__(self, filename, output_file=vs.DEFAULT_OUTPUT):
        from PySide6.QtCore import QTimer
        from PySide6.QtGui import QAction, QActionGroup, QKeySequence

        self.filename = filename
        self.output_file = output_file   # the file Save writes
        try:
            self.coder = c = GenericCoder.for_file(filename)
        except IOError as e:
            vs.show_error(None, str(e))
            return
        self.updating = False
        print("Loaded %s, %d x %d (%s pixels)%s" % (filename, c.image_xdim, c.image_ydim, format(c.image_xdim * c.image_ydim, ","),
                                                  ", %d bits" % c.depth if c.deep is not None else ""))

        self.view = view = vs.ImageWindow("Generic Writer  " + filename, c.image_xdim, c.image_ydim)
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
        # Decode Check: Save also decodes what it coded and says whether it
        # comes back the same (off unless switched on: Save is faster without
        # it; if a file doesn't decode right, it tells whether the writer or
        # the reader is at fault).
        a = QAction("Decode Check", view, checkable=True)
        a.setChecked(c.decode_check)
        a.toggled.connect(lambda on: setattr(c, "decode_check", on))
        file_menu.addAction(a)

        view.make_view_menu()

        quant = bar.addMenu("Quantization")
        self.sliders = {}
        for key, title, lo, hi in (("pixel_quant", "Pixel Resolution", 0, 10), ("pixel_shift", "Color Resolution", 0, c.depth - 1)):
            act, self.sliders[key] = vs.make_slider_dialog(view, title, lo, hi, getattr(c, key), self._setter(key))
            quant.addAction(act)
        # Error Correction blends the preview back toward the original by
        # correction/10. Preview only; the saved file is unaffected.
        # Smoothing (a submenu): the image smoothed before it's quantized
        # (smooth_mapper): G, G-R and G-B, each opening its two sliders, the
        # bilateral level and the anisotropic (0: not used).
        smooth_menu = quant.addMenu("Smoothing")
        self.smooth_sliders = []
        for ch, channel in enumerate(sm.CHANNEL_NAMES):
            act, sliders = vs.make_sliders_dialog(view, channel, sm.FILTER_NAMES, 0, sm.MAX_LEVEL,
                                                  (c.smooth_bilateral[ch], c.smooth_anisotropic[ch]),
                                                  (lambda v, ch=ch: self._set_smoothing("smooth_bilateral", ch, v),
                                                   lambda v, ch=ch: self._set_smoothing("smooth_anisotropic", ch, v)))
            smooth_menu.addAction(act)
            self.smooth_sliders += sliders
        # The levels measured for the camera at the shot's ISO (smooth_mapper.levels_for),
        # for a deep image whose PNG says which camera and ISO (arw_demosaic.py's).
        smooth_menu.addSeparator()
        text = c.deep.text if c.deep is not None else {}
        levels = sm.levels_for(text.get("Source"), exif.f_number_of(text), exif.iso_of(text)) if c.deep is not None else None
        iso_act = QAction("Levels for %s at ISO %d" % (text.get("Source"), exif.iso_of(text)) if levels
                          else "Levels for the Camera and ISO", view)
        if levels is None:
            iso_act.setEnabled(False)
            iso_act.setToolTip("For 16-bit camera PNGs (arw_demosaic.py's)" if c.deep is None
                               else "No levels measured for this camera (or the PNG doesn't give its ISO)")
            smooth_menu.setToolTipsVisible(True)
        else:
            iso_act.triggered.connect(lambda _=False: self._set_levels(levels))
        smooth_menu.addAction(iso_act)
        quant.addSeparator()
        act, self.sliders["correction"] = vs.make_slider_dialog(view, "Error Correction", 0, 10, c.correction, self._setter("correction"))
        quant.addAction(act)

        # Delta and Entropy menus: the deltas and the coding. Like Save itself,
        # they never change the preview.
        for title, names, order, key in (("Delta", DELTA_NAMES, range(len(DELTA_NAMES)), "delta_type"),
                                         ("Entropy", ENTROPY_NAMES, ENTROPY_MENU, "entropy_type")):
            menu = bar.addMenu(title)
            group = QActionGroup(view)
            group.setExclusive(True)
            for t in order:
                a = QAction(names[t], view, checkable=True)
                a.setChecked(t == getattr(c, key))
                a.triggered.connect(lambda _=False, key=key, t=t: setattr(c, key, t))
                group.addAction(a)
                menu.addAction(a)

        # Bands menu: Save codes the image as this many bands of rows, each
        # decodable on its own (so a reader can decode them at the same time),
        # for a small cost per band boundary. Like Save itself, it never
        # changes the preview.
        bands_menu = bar.addMenu("Bands")
        act, self.bands_slider = vs.make_slider_dialog(view, "Number of Bands", 1, MAX_BANDS, c.bands, self._set_bands)
        bands_menu.addAction(act)

        view.set_image(c.original_preview())
        view.show_window()
        QTimer.singleShot(0, self.apply)

    def _setter(self, key):
        """A Quantization slider's change: applies again."""
        def set_value(v):
            setattr(self.coder, key, v)
            if not self.updating:
                self.apply()
        return set_value

    def _set_smoothing(self, key, ch, v):
        """A Smoothing slider: channel ch's bilateral or anisotropic level
        (key); applies again."""
        getattr(self.coder, key)[ch] = v
        if not self.updating:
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

    def _set_bands(self, v):
        self.coder.bands = v
        self.view.set_status(self.coder.band_text())

    def reset(self):
        c = self.coder
        c.pixel_quant = c.pixel_shift = c.correction = 0
        c.smooth_bilateral = [0] * 3
        c.smooth_anisotropic = [0] * 3
        self.updating = True
        for key, slider in self.sliders.items():
            slider.setValue(getattr(c, key))
        for slider in self.smooth_sliders:
            slider.setValue(0)
        self.updating = False
        self.apply()

    def apply(self):
        try:
            self.view.set_image(self.coder.apply())
        except Exception as e:
            import traceback
            traceback.print_exc()
            print("Apply: %r" % e)

    def save(self):
        if not self.coder.applied:
            self.apply()
        if not self.coder.applied:
            vs.show_error(self.view, "Nothing saved: the last Apply failed.")
            return
        try:
            self.coder.save(self.output_file)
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
        GenericWriter(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else vs.DEFAULT_OUTPUT)
    else:
        open_image()
    if not _open_writers:
        return
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
