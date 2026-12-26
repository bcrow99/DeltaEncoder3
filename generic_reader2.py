#!/usr/bin/env python3
"""
generic_reader2.py version 1.1 -- GenericReader2.java for Python (PySide6;
reads the Generic 2 format, versions 1 and 2).

Reads generic_writer2.py's files (and GenericWriter2's and NativeWriter2's,
the same files): the parts' bands are read, then each part's bands decoded at
the same time (generic_writer2.decode_part: the least-squares fit from the
rows above and the context aware coding, each value rebuilt from its
prediction and its error's multiple of 2 Pixel Error + 1). Without a Chroma
Resolution the part is G, B-G and R-G, and the colours come from G
(generic_writer2.colours); with one, Y, then Co and Cg (their fits use Y,
made their size), each made full size and its bits shifted back, and YCoCg-R
undone. The image is made full size again (resize_mapper.resize2, centred)
and its bits shifted back. See generic_writer2.write_file for the layout.

A deep image's file starts with deep_image.py's prefix: the depth and the
PNG's description. Its values are rebuilt at that precision and shown as
DeepImage.display_pixels makes them. With an output file named, the decoded
image is written there: a deep image as a 16-bit PNG with its description, an
8-bit one as an ordinary PNG.

    python3 generic_reader2.py file [output.png]

The decoding (class GenericDecoder2) is separate from the window:

    rgb = GenericDecoder2("foo").decode()     # (ydim, xdim, 3) uint8
                                              # (a deep image's values: deep_values)
"""

import sys
import time

import numpy as np

import delta_mapper as dm
import deep_image
import generic_writer2 as g2
import resize_mapper as rm
import simple_writer as sw
import viewer_support as vs
from generic_reader import write_output
from java_io import DataInput


class GenericDecoder2:
    """Reads a Generic 2 file's header; decode() reads the rest and decodes
    it (GenericReader2.decodeFile)."""

    def __init__(self, filename):
        self.filename = filename
        with open(filename, "rb") as f:
            self._read_header(DataInput(f))
        bits = ""
        if self.deep is not None:
            bits = ", %d bits" % self.deep.depth
        print("Image:        %d x %d%s" % (self.xdim, self.ydim, bits))
        if self.chroma > 0:
            print("Chroma:       Resolution %d, %d bits dropped; Pixel Error %d, Chroma Error %d" % (self.chroma, self.chroma_shift, self.near, self.chroma_near))
        else:
            print("Pixel Error:  %d" % self.near)
        if self.bands > 1:
            print(sw.describe_bands(self.bands, dm.get_quantized_size(self.xdim, self.ydim, self.pixel_quant)[1]))
        print()

    def _read_header(self, inp):
        """The header (GenericReader2.readHeader): a deep image's prefix if
        there is one, the format and version, the image's size, the
        resolutions, Pixel Error and Chroma Error, the parts' radii, the
        number of bands and their lengths."""
        ident = inp.read_unsigned_byte()
        self.deep = None
        if ident == deep_image.PREFIX_ID:
            self.deep = deep_image.read_prefix(inp, 0, 0, self.filename)
            ident = inp.read_unsigned_byte()
        if ident != g2.FORMAT_ID:
            raise IOError(self.filename + " is not a file generic_writer2.py writes.")
        self.version = inp.read_unsigned_byte()
        if self.version < 1 or self.version > g2.FORMAT_VERSION:
            raise IOError("%s is Generic 2 format version %d; this reader reads versions 1 to %d." % (self.filename, self.version, g2.FORMAT_VERSION))
        self.xdim = inp.read_unsigned_short()
        self.ydim = inp.read_unsigned_short()
        self.pixel_shift = inp.read_byte()
        self.pixel_quant = inp.read_byte()
        self.chroma = inp.read_byte()
        self.chroma_shift = inp.read_byte()
        if self.version >= 2:
            self.near = inp.read_unsigned_short()
            self.chroma_near = inp.read_unsigned_short()
        else:
            self.near = inp.read_byte()
            self.chroma_near = inp.read_byte()
        parts = 1
        if self.chroma > 0:
            parts = 2
        self.radius = [inp.read_unsigned_byte() for _ in range(parts)]
        h = dm.get_quantized_size(self.xdim, self.ydim, self.pixel_quant)[1]
        self.bands = inp.read_unsigned_byte()
        if self.bands < 1 or h // self.bands < 2:
            raise IOError("%s: %d bands of a %d-row image." % (self.filename, self.bands, h))
        self.length = [inp.read_int() for _ in range(parts * self.bands)]

    def _check_header(self, inp):
        """Reads the header again, checking it's the one the constructor read."""
        before = (self.xdim, self.ydim, self.bands, self.version, list(self.length))
        deep = self.deep
        self._read_header(inp)
        if (self.xdim, self.ydim, self.bands, self.version, list(self.length)) != before:
            raise IOError(self.filename + " changed while it was read.")
        if deep is not None:
            self.deep = deep   # (the same description: keep the first)

    def _full(self, v, from_width, shift):
        """A channel made full size again (resize_mapper.resize2), then its
        bits shifted back."""
        return g2.full_size(v, from_width, self.xdim, self.ydim, shift)

    def decode(self):
        """The image as an (ydim, xdim, 3) uint8 array (GenericReader2.decode):
        the bands read, each part's bands decoded at the same time, the
        colours rebuilt, made full size and their bits shifted back. Its
        time (seconds) is left in took, the reading's in read_time, and a
        deep image's values in deep_values."""
        start = time.perf_counter()
        with open(self.filename, "rb") as f:
            inp = DataInput(f)
            self._check_header(inp)
            band = [inp.read_fully(n) for n in self.length]
        self.read_time = time.perf_counter() - start
        w, h = dm.get_quantized_size(self.xdim, self.ydim, self.pixel_quant)
        first = band[:self.bands]
        if self.chroma > 0:
            # Y first: Co and Cg's fits use it, made their size.
            second = band[self.bands:]
            cw, ch = dm.get_quantized_size(w, h, self.chroma)
            luma = g2.decode_part(first, 1, None, [255 >> self.pixel_shift], w, h, self.near, self.radius[0], False, 0)
            y_small = rm.resize2(luma[0], w, cw, ch)
            ctop = 510 >> self.chroma_shift
            colour = g2.decode_part(second, 2, y_small, [ctop, ctop], cw, ch, self.chroma_near, self.radius[1], False, 0)
            y = self._full(luma[0], w, self.pixel_shift)
            co = self._full(colour[0], cw, self.chroma_shift)
            cg = self._full(colour[1], cw, self.chroma_shift)
            rgb = dm.pack_image(g2.from_ycocg(y, co, cg), self.xdim, self.ydim, 0)
            self.took = time.perf_counter() - start
            return rgb

        # G, B-G and R-G, then the colours from G, full size, the bits back.
        depth = 8
        shift = 0
        if self.deep is not None:
            depth = self.deep.depth
            shift = self.deep.context_shift(self.pixel_shift)
        top = ((1 << depth) - 1) >> self.pixel_shift
        coded = g2.decode_part(first, 3, None, [top, 2 * top, 2 * top], w, h, self.near, self.radius[0], self.version >= 2, shift)
        colour = g2.colours(coded, top)

        def full(c):
            colour[c] = self._full(colour[c], w, self.pixel_shift)
        vs.parallel(3, full)
        if self.deep is not None:
            self.deep_values = colour
            rgb = self.deep.display_pixels(colour[0], colour[1], colour[2]).reshape(self.ydim, self.xdim, 3)
        else:
            rgb = dm.pack_image(colour, self.xdim, self.ydim, 0)
        self.took = time.perf_counter() - start
        return rgb


class GenericReader2:
    def __init__(self, filename, output=None):
        self.output = output   # the PNG to write the decoded image to, or None
        try:
            self.decoder = GenericDecoder2(filename)
        except Exception as e:
            if isinstance(e, (IOError, EOFError)) and str(e):
                message = str(e)
            else:
                message = "Can't decode %s: %r" % (filename, e)
            vs.show_error(None, message)
            self.view = None
            return
        d = self.decoder
        self.view = vs.ImageWindow("Generic Reader 2  " + filename, d.xdim, d.ydim)
        self.view.make_view_menu()
        self.view.set_status("decoding…")
        self.view.show_window()
        # Decoded twice (viewer_support.print_run_times: the first decoding
        # includes compiling the code). The image shows after the first.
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
        print("Image rebuilt (%d x %d); the file read in %s, then %s." % (
            d.xdim, d.ydim, vs.format_duration(self.first_read), vs.format_duration(d.read_time)))
        vs.print_run_times("GenericDecoder2", self.first_time, d.took, self.first_time + d.took)


def main():
    if len(sys.argv) not in (2, 3):
        print("Usage: python3 generic_reader2.py <filename> [<output png>]")
        sys.exit(0)
    from PySide6.QtWidgets import QApplication
    app = QApplication(sys.argv)
    reader = GenericReader2(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    if reader.view is None:
        sys.exit(1)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
