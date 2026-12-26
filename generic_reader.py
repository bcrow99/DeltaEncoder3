#!/usr/bin/env python3
"""
generic_reader.py version 1.5 -- GenericReader.java for Python (PySide6).

Reads generic_writer.py's files (and GenericWriter.java's and NativeEncoder's
NativeWriter's, the same files, and simple_writer2.py's and huffman_writer.py's:
Simple 2 format 2 and Huffman formats 3 and 1): the channels green, blue-green and
red-green (generic_writer.SET_ID), in bands of rows decoded at the same time
(with LS deltas, viewer_support.ls_bands_at_once at a time), resized back with
resize_mapper.resize2 (centred). The file's first byte says how its deltas
were coded:

  Simple 2 ('F', context aware): the file is read in stages: each band's
  channels start decoding as soon as the start of them has been read, and
  decode their coded bytes as they arrive, while the rest of the file is
  read; a band's channels are decoded at the same time, each a few rows
  behind the one before (its contexts use their deltas).

  Context tables ('T'): the file is read, then each band's channels are
  decoded as they're rebuilt (context_tables.tables_bands). Version 2: each
  channel on its own with Avg (its contexts are its own); with LS a row
  behind the one before (its fit uses it). Version 1 (the context aware
  coding's contexts): a few rows behind the one before (its contexts use
  their deltas). The bands at the same time (LS: ls_bands_at_once).

  Huffman ('H'): the file is read, then every band's channels' deltas are
  decoded (huffman_writer.huffman_decode) and the channels rebuilt from them.

  Neighbour Huffman ('N'): as Huffman, with neighbour_mapper.neighbour_bands.

The deltas: LS, every interior pixel predicted by the least-squares fit from
the rows above (window radius generic_writer.RADIUS, solved at every
generic_writer.EVERY-th pixel along a row), or, when the version says so, the
delta type in the header: Avg, each pixel predicted from (left + above) / 2.
Then blue, green and red are rebuilt, resized back and packed. See
generic_writer.encode for the layout.

A deep image's file (generic_writer.py: a 16-bit PNG with more than 8 bits a
value) starts with deep_image.py's prefix: the depth and the PNG's
description. Its values are rebuilt at that precision and shown as
DeepImage.display_pixels makes them. With an output file named, the decoded
image is written there: a deep image as a 16-bit PNG with its description
(profile, gamma, text entries; the same file as GenericReader.java writes),
an 8-bit one as an ordinary PNG.

    python3 generic_reader.py file [output.png]

The decoding (class GenericDecoder) is separate from the window:

    rgb = GenericDecoder("foo").decode()      # (ydim, xdim, 3) uint8, R, G, B
                                              # (a deep image's values: deep_values)
"""

import sys
import time
from concurrent.futures import Future

import numpy as np

import delta_mapper as dm
import generic_writer as gw
import huffman_writer as hw
import neighbour_mapper as nm
import context_tables as ct
import deep_image
import resize_mapper as rm
import simple_writer as sw
import viewer_support as vs
from java_io import DataInput
from numba_support import njit

CHUNK = 1 << 16   # how many coded bytes are read at a time, saying each time that they have arrived (GenericReader.CHUNK)


# Big images are a lot of memory each step (scrubjay's channels are 76 MB
# each), and fresh memory is slow to touch for the first time, more so on
# Windows; so the decoding writes into memory it already has where it can:
# the average deltas' values straight into the channel (delta_mapper.average_into), and,
# the minimums, blue, green and red, the resizing (if any) and the packing in
# one pass into the image (_pack_set7, or _resize_set7), not an array for
# each.

@njit
def _pack_set7(c0, c1, c2, add1, add2, amount, out, k0, k1):
    """Pixels k0 to k1 of the image from channel set 7 (green, blue - green,
    red - green; add1 and add2 the differences' minimums), shifted by amount
    and clamped as delta_mapper.pack_image does: the same as
    get_blue_green_red, then pack_image."""
    for k in range(k0, k1):
        g = c0[k]
        for c in range(3):
            v = g + c1[k] + add1 if c == 0 else (g if c == 1 else g + c2[k] + add2)
            v = v >> -amount if amount < 0 else v << amount
            out[k, c] = 0 if v < 0 else (255 if v > 255 else v)


@njit
def _resize_set7(c0, c1, c2, add1, add2, amount, w, xdim, ca, cb, ra, rb, out, i0, i1):
    """Rows i0 to i1 of the image from channel set 7 (as _pack_set7) w wide,
    resized to xdim wide: the same as get_blue_green_red, resize_mapper.resize2
    (ca, cb, ra and rb its centred maps: each new pixel the average of four
    source pixels, truncated toward zero) and pack_image, in one pass."""
    for i in range(i0, i1):
        ya = ra[i] * w
        yb = rb[i] * w
        o = i * xdim
        for j in range(xdim):
            k0 = ya + ca[j]
            k1 = ya + cb[j]
            k2 = yb + ca[j]
            k3 = yb + cb[j]
            g = c0[k0] + c0[k1] + c0[k2] + c0[k3]
            sums = (g + c1[k0] + c1[k1] + c1[k2] + c1[k3] + 4 * add1,
                    g,
                    g + c2[k0] + c2[k1] + c2[k2] + c2[k3] + 4 * add2)
            for c in range(3):
                s = sums[c]
                v = s // 4 if s >= 0 else -((-s) // 4)
                v = v >> -amount if amount < 0 else v << amount
                out[o + j, c] = 0 if v < 0 else (255 if v > 255 else v)


class GenericDecoder:
    """Reads a Simple 2, Huffman or Neighbour Huffman file's header; decode()
    reads the rest and decodes it (GenericReader.decodeFile)."""

    def __init__(self, filename):
        self.filename = filename
        with open(filename, "rb") as f:
            self._read_header(DataInput(f))
        w, h = self.size
        print("Image:        %d x %d%s" % (self.xdim, self.ydim, ", %d bits" % self.deep.depth if self.deep is not None else ""))
        print("Deltas:       " + gw.DELTA_NAMES[self.delta_type])
        print("Entropy:      " + gw.ENTROPY_NAMES[self.entropy_type])
        if self.bands > 1:
            print(sw.describe_bands(self.bands, h))
        print()

    def _read_header(self, inp):
        """The format (so the coding), the image's size, the quantization,
        the delta type, the channels' minimums, the number of bands and their
        lengths (GenericReader.readHeader). A deep image's prefix first
        (deep_image), then the usual header."""
        ident = inp.read_unsigned_byte()
        self.deep = None   # a deep image's description
        if ident == deep_image.PREFIX_ID:
            self.deep = deep_image.read_prefix(inp, 0, 0, self.filename)
            ident = inp.read_unsigned_byte()
        version = inp.read_unsigned_byte()
        if ident == gw.SIMPLE_ID:
            self.entropy_type, ls_version, type_version, fmt = gw.ENTROPY_MIXED, gw.SIMPLE_VERSION, gw.SIMPLE_VERSION_DELTA_TYPE, "Simple 2"
        elif ident == gw.HUFFMAN_ID:
            self.entropy_type, ls_version, type_version, fmt = gw.ENTROPY_HUFFMAN, gw.HUFFMAN_VERSION, gw.HUFFMAN_VERSION_DELTA_TYPE, "Huffman"
            # The versions before, with the code lengths Deflated, are read
            # too: as the ones they came before.
            self.huffman_deflated = version in (gw.HUFFMAN_VERSION_DEFLATE, gw.HUFFMAN_VERSION_DEFLATE_DELTA_TYPE)
            if self.huffman_deflated:
                version += gw.HUFFMAN_VERSION - gw.HUFFMAN_VERSION_DEFLATE
        elif ident in gw.FORMAT_IDS[2:]:
            # Context tables and Neighbour Huffman: the delta type always
            # there. Neighbour Huffman's versions before (without the second
            # opinions; nor the signs flipped) are read too, as this one.
            self.entropy_type = gw.FORMAT_IDS.index(ident)
            fmt = gw.ENTROPY_NAMES[self.entropy_type]
            if self.entropy_type == gw.ENTROPY_TABLES:
                ls_version, type_version = -1, gw.TABLES_VERSION
                if version == ct.VERSION_MIXED:
                    version = type_version    # (each channel's coding says which)
            else:
                ls_version, type_version = -1, gw.FORMAT_VERSION
                self.neighbour_version = version
                if version in (gw.FORMAT_VERSION_FLIPPED, gw.FORMAT_VERSION_UNFLIPPED):
                    version = gw.FORMAT_VERSION
        else:
            raise IOError(self.filename + " is not a file generic_writer.py writes.")
        if version != ls_version and version != type_version:
            if ls_version < 0:
                raise IOError("%s is %s format version %d; this reader reads version %d only." % (self.filename, fmt, version, type_version))
            raise IOError("%s is %s format version %d; this reader reads versions %d and %d only." % (self.filename, fmt, version, ls_version, type_version))
        self.xdim = inp.read_unsigned_short()
        self.ydim = inp.read_unsigned_short()
        self.pixel_shift, self.pixel_quant = inp.read_byte(), inp.read_byte()
        self.delta_type = gw.DELTA_LS if version == ls_version else inp.read_unsigned_byte()
        if self.delta_type not in (gw.DELTA_LS, gw.DELTA_AVERAGE):
            raise IOError("%s: unknown delta type %d." % (self.filename, self.delta_type))
        self.min = [inp.read_int() for _ in range(3)]
        self.size = dm.get_quantized_size(self.xdim, self.ydim, self.pixel_quant)
        w, h = self.size
        n = self.bands = inp.read_unsigned_byte()
        if n < 1 or h // n < 2:
            raise IOError("%s: %d bands of a %d-row image." % (self.filename, n, h))
        self.length = [inp.read_int() for _ in range(n)]

    def context_shift(self):
        """The contexts' shift the file was coded with: a deep image's
        (DeepImage.context_shift: 0 for a prefix of version 1), 0 for an
        8-bit image (GenericReader.contextShift)."""
        if self.deep is None:
            return 0
        return self.deep.context_shift(self.pixel_shift)

    def _check_header(self, inp):
        """Reads the header again, checking it's the one the constructor read."""
        before = (self.xdim, self.ydim, self.bands, self.delta_type, self.entropy_type, list(self.length), self.deep is not None)
        deep = self.deep
        self._read_header(inp)
        if (self.xdim, self.ydim, self.bands, self.delta_type, self.entropy_type, list(self.length), self.deep is not None) != before:
            raise IOError(self.filename + " changed while it was read.")
        if deep is not None:
            self.deep = deep   # (the same description: keep the first)

    def decode(self):
        """The image as an (ydim, xdim, 3) uint8 array, R, G, B
        (GenericReader.decodeFile): the channels decoded (_decode_mixed, or
        _decode_huffman for Context tables, Huffman and Neighbour Huffman, by the format), then blue, green and red rebuilt,
        resized and shifted. Its time (seconds) is left in took, and the
        reading's in read_time. A deep image's values (red, green and blue,
        flat, at its precision) are left in deep_values, and the image
        returned is its preview."""
        start = time.perf_counter()
        w, h = self.size
        raw = [np.empty(w * h, dtype=np.int64) for _ in range(3)]   # (every value is written)
        if self.entropy_type == gw.ENTROPY_MIXED:
            self._decode_mixed(w, h, raw)
        else:
            self._decode_huffman(w, h, raw)
        if self.deep is not None:
            # A deep image: its values at their precision, the preview made from them.
            channel = [raw[i] + self.min[i] if gw.CHANNELS[i] > 2 else raw[i] for i in range(3)]
            bgr = dm.get_blue_green_red(gw.SET_ID, *channel)

            def restore(c):
                v = bgr[c]
                if self.pixel_quant != 0:
                    v = rm.resize2(v, w, self.xdim, self.ydim)
                if self.pixel_shift != 0:
                    v = dm.shift(v, self.pixel_shift)
                bgr[c] = v
            vs.parallel(3, restore)
            self.deep_values = bgr
            rgb = self.deep.display_pixels(bgr[0], bgr[1], bgr[2]).reshape(self.ydim, self.xdim, 3)
        elif gw.SET_ID == 7:
            # The minimums, blue, green and red, the resizing (if any) and
            # the packing in one pass, in pieces at the same time.
            add = [self.min[i] if gw.CHANNELS[i] > 2 else 0 for i in range(3)]
            out = np.empty((self.xdim * self.ydim, 3), dtype=np.uint8)
            pieces = 16
            if self.pixel_quant == 0:
                def pack(p):
                    _pack_set7(raw[0], raw[1], raw[2], add[1], add[2], self.pixel_shift, out, p * len(out) // pieces, (p + 1) * len(out) // pieces)
            else:
                ca, cb = rm._centred_map(w, self.xdim)
                ra, rb = rm._centred_map(h, self.ydim)
                def pack(p):
                    _resize_set7(raw[0], raw[1], raw[2], add[1], add[2], self.pixel_shift, w, self.xdim, ca, cb, ra, rb, out,
                                 p * self.ydim // pieces, (p + 1) * self.ydim // pieces)
            vs.parallel(pieces, pack)
            rgb = out.reshape(self.ydim, self.xdim, 3)
        else:
            channel = [raw[i] + self.min[i] if gw.CHANNELS[i] > 2 else raw[i] for i in range(3)]
            bgr = dm.get_blue_green_red(gw.SET_ID, *channel)
            if self.pixel_quant != 0:
                def resize(c):
                    bgr[c] = rm.resize2(bgr[c], w, self.xdim, self.ydim)
                vs.parallel(3, resize)
            rgb = dm.pack_image(bgr, self.xdim, self.ydim, self.pixel_shift)
        self.took = time.perf_counter() - start
        return rgb

    def _decode_mixed(self, w, h, raw):
        """A Simple 2 file, read and decoded in stages
        (GenericReader.decodeMixed): the bands decode in order, in threads of
        their own (all at once with the average deltas,
        viewer_support.ls_bands_at_once at a time with LS; each band's
        channels in threads of their own, each a few rows behind the one
        before), and each channel starts as soon as this thread has read the
        start of it, decoding its coded bytes as they arrive while the rest
        are read (delta_mapper.Arriving)."""
        n = self.bands
        radius = [gw.RADIUS] * 3
        init = [[0] * 3 for _ in range(n)]
        coded = [[Future() for _ in range(3)] for _ in range(n)]
        failed = []

        def one(b):
            try:
                y0, y1 = sw.band_start(b, n, h), sw.band_start(b + 1, n, h)
                if self.delta_type == gw.DELTA_AVERAGE:
                    v = dm.get_values_from_average_channels(coded[b], w, y1 - y0, init[b], self.context_shift())[1]
                else:
                    v = dm.get_values_from_row_fit_channels(coded[b], w, y1 - y0, init[b], radius, gw.EVERY, self.context_shift())[1]
                for i in range(3):
                    raw[i][y0 * w:y1 * w] = v[i]
            except BaseException as e:
                failed.append(e)

        at_once = vs.ls_bands_at_once(n) if self.delta_type == gw.DELTA_LS else n
        threads = vs.start_band_threads(n, at_once, one)
        read = time.perf_counter()
        arriving = []
        try:
            with open(self.filename, "rb") as f:
                inp = DataInput(f)
                self._check_header(inp)
                for b in range(n):
                    end = f.tell() + self.length[b]
                    for i in range(3):
                        init[b][i] = inp.read_int()
                        value, arr = dm.read_arriving_mixed_deltas(inp)
                        arriving.append(arr)
                        coded[b][i].set_result((value, arr))
                        buf = memoryview(arr.data)
                        got = 0
                        while got < len(buf):
                            k = f.readinto(buf[got:got + min(CHUNK, len(buf) - got)])
                            if not k:
                                raise EOFError("%s ends in band %d, channel %d." % (self.filename, b, i))
                            got += k
                            arr.arrived(got)
                    if f.tell() != end:
                        raise IOError("%s: band %d is not the length its header says." % (self.filename, b))
        except BaseException as e:
            for row in coded:
                for c in row:
                    if not c.done():
                        c.set_exception(e)
            for arr in arriving:
                arr.fail(e)
            for t in threads:
                t.join()
            raise
        self.read_time = time.perf_counter() - read
        for t in threads:
            t.join()
        if failed:
            raise failed[0]

    def _decode_huffman(self, w, h, raw):
        """A Context tables, Huffman or Neighbour Huffman file
        (GenericReader.decodeHuffman and decodeAlone): read whole, then
        (Huffman) every band's channels' deltas decoded at the same time,
        then the channels rebuilt: with the average deltas each on its own,
        all at once; with LS, viewer_support.ls_bands_at_once bands at a
        time; or (Context tables) context_tables.tables_bands; or (Neighbour
        Huffman) neighbour_mapper.neighbour_bands."""
        n = self.bands
        radius = [gw.RADIUS] * 3
        init = [[0] * 3 for _ in range(n)]
        coded = [[None] * 3 for _ in range(n)]
        read = time.perf_counter()
        with open(self.filename, "rb") as f:
            inp = DataInput(f)
            self._check_header(inp)
            for b in range(n):
                band = inp.read_fully(self.length[b])
                bi = DataInput(band)
                # Each channel: init, then its coding's bytes.
                for i in range(3):
                    init[b][i] = bi.read_int()
                    if self.entropy_type == gw.ENTROPY_HUFFMAN:
                        coded[b][i] = hw.huffman_read(bi, self.huffman_deflated)
                    elif self.entropy_type == gw.ENTROPY_TABLES:
                        coded[b][i] = ct.read(bi)
                        coded[b][i].shift = self.context_shift()
                    else:
                        coded[b][i] = nm.neighbour_read(bi, self.neighbour_version)
                if bi.f.tell() != len(band):
                    raise IOError("%s: band %d is not the length its header says." % (self.filename, b))
        self.read_time = time.perf_counter() - read

        if self.entropy_type == gw.ENTROPY_NEIGHBOUR:
            nm.neighbour_bands(coded, init, w, h, self.delta_type == gw.DELTA_AVERAGE, radius, gw.EVERY, raw)
            return
        if self.entropy_type == gw.ENTROPY_TABLES:
            ct.tables_bands(coded, init, w, h, self.delta_type == gw.DELTA_AVERAGE, radius, gw.EVERY, raw)
            return

        delta = [[None] * 3 for _ in range(n)]

        def decode_one(j):
            b, i = j // 3, j % 3
            y0, y1 = sw.band_start(b, n, h), sw.band_start(b + 1, n, h)
            delta[b][i] = hw.huffman_decode(coded[b][i], w * (y1 - y0))
            if self.delta_type == gw.DELTA_AVERAGE:
                dm.average_into(delta[b][i], w, y1 - y0, init[b][i], raw[i][y0 * w:y1 * w])   # (straight into the channel)
                delta[b][i] = None
        vs.parallel(3 * n, decode_one)

        def rebuild(b):
            y0, y1 = sw.band_start(b, n, h), sw.band_start(b + 1, n, h)
            v = dm.get_values_from_row_fit_deltas(delta[b], w, y1 - y0, init[b], radius, gw.EVERY)
            for i in range(3):
                raw[i][y0 * w:y1 * w] = v[i]
        if self.delta_type == gw.DELTA_LS:
            vs.for_bands(n, vs.ls_bands_at_once(n), rebuild)


def write_output(decoder, rgb, output):
    """Writes the decoded image to output: a deep image as a 16-bit PNG with
    its description (DeepImage.write_png), an 8-bit one as an ordinary PNG."""
    d = decoder
    if d.deep is not None:
        d.deep.write_png(output, d.deep_values[0], d.deep_values[1], d.deep_values[2], d.xdim, d.ydim)
    else:
        import cv2
        ok, png = cv2.imencode(".png", np.ascontiguousarray(rgb[:, :, ::-1]))
        if not ok:
            raise IOError("Can't make a PNG of the image.")
        png.tofile(output)   # (works with any path on Windows too)
    print("Wrote %s%s" % (output, " (16-bit PNG, %d bits a value)" % d.deep.depth if d.deep is not None else ""))


class GenericReader:
    def __init__(self, filename, output=None):
        self.output = output   # the PNG to write the decoded image to, or None
        try:
            self.decoder = GenericDecoder(filename)
        except Exception as e:
            message = str(e) if isinstance(e, (IOError, EOFError)) and str(e) else "Can't decode %s: %r" % (filename, e)
            vs.show_error(None, message)
            self.view = None
            return
        d = self.decoder
        self.view = vs.ImageWindow("Generic Reader  " + filename, d.xdim, d.ydim)
        self.view.make_view_menu()
        self.view.set_status("decoding…")
        self.view.show_window()
        # Decoded twice (viewer_support.print_run_times: the first decoding in
        # this process includes compiling the code, so the times are printed
        # apart, the second as the run time). The image shows after the first.
        vs.run_in_background(d.decode, self.done)

    def done(self, rgb, error):
        if error is not None:
            self.view.set_status("decode failed")
            vs.show_error(self.view, "Can't decode %s: %r" % (self.decoder.filename, error))
            return
        self.first, self.first_time, self.first_read = rgb, self.decoder.took, self.decoder.read_time
        self.view.set_image(rgb)
        self.view.set_status(None)
        self.view.fit_and_shrink()
        vs.run_in_background(self.decoder.decode, self.done_again)

    def done_again(self, rgb, error):
        if error is not None:
            print("Second decoding failed: %r" % error)
            return
        if not np.array_equal(rgb, self.first):
            print("WARNING: the second decoding differs from the first.")
        d = self.decoder
        if self.output is not None:
            try:
                write_output(d, rgb, self.output)
            except Exception as e:
                vs.show_error(self.view, "Can't write %s: %r" % (self.output, e))
        how = ", while decoding." if d.entropy_type == gw.ENTROPY_MIXED else "."
        print("Image rebuilt (%d x %d); the file read in %s, then %s%s" % (
            d.xdim, d.ydim, vs.format_duration(self.first_read), vs.format_duration(d.read_time), how))
        # (The image is shown between the two decodings, so they aren't timed
        # together: their sum stands in for it. A reader decodes one file, so
        # its first decoding is always the first in the process anyway.)
        vs.print_run_times("GenericDecoder %s %s" % (gw.DELTA_NAMES[d.delta_type], gw.ENTROPY_NAMES[d.entropy_type]), self.first_time, d.took, self.first_time + d.took)


def main():
    if len(sys.argv) not in (2, 3):
        print("Usage: python3 generic_reader.py <filename> [<output png>]")
        sys.exit(0)
    from PySide6.QtWidgets import QApplication
    app = QApplication(sys.argv)
    reader = GenericReader(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    if reader.view is None:
        sys.exit(1)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
