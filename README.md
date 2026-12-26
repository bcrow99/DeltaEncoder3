# Delta Writer / Delta Reader (Python)

Python (PySide6) versions of DeltaWriter.java and DeltaReader.java, version 1.0.
They quantize an image, code it as deltas, and save and read Delta format 'D'
version 1 — the same file format as the Java programs. A file from either
writer opens in either reader.

```
python3 delta_writer.py [image]      # saves to the file "foo", like the Java version
python3 delta_reader.py foo
```

The other writer/reader pairs are ported the same way, with the same file
formats as their Java versions, and also save to "foo":

```
python3 delta_writer2.py [image]     # Delta format, read by delta_reader.py
python3 simple_writer.py [image]     # Simple format 'S' version 8
python3 simple_reader.py foo
python3 simple_writer2.py [image]    # Simple 2 format 'F' version 2
python3 simple_reader2.py foo
python3 huffman_writer.py [image]    # Huffman format 'H' version 3 (the reader reads 1 too)
python3 huffman_reader.py foo
python3 generic_writer.py [image]    # Simple 2 'F' versions 2 and 3, Context tables 'T' version 2 (the reader reads 1 too), Huffman 'H' versions 3 and 4 (the reader reads 1 and 2 too), Neighbour Huffman 'N' version 3 (the reader reads 1 and 2 too)
python3 generic_reader.py foo [out.png]   # with out.png, the decoded image written there too
python3 generic_writer2.py [image]   # Generic 2 'G' version 2 (the reader reads 1 too)
python3 generic_reader2.py foo [out.png]
python3 block_writer.py [image]      # Block format 'B'
python3 block_reader.py foo
python3 packet_writer.py [image]     # Packet format 'P' version 1
python3 packet_reader.py foo
python3 pixel_writer.py [image]      # Pixel format 'X' version 5 (the reader reads 1-5)
python3 pixel_reader.py foo
```

simple_writer.py, simple_writer2.py, huffman_writer.py, generic_writer.py and
pixel_writer.py have **File > Decode Check**, as in Java (off unless switched
on): Save also decodes what it coded and says whether it comes back the same.
Save is faster without it; if a file doesn't decode right in its reader,
switching it on tells whether the writer or the reader is at fault.

generic_writer.py and generic_reader.py are GenericWriter.java and
GenericReader.java (NativeEncoder's NativeWriter and NativeReader in Java
alone): simple_writer2.py's and huffman_writer.py's codings in one program (the
**Entropy** menu), each with the least-squares deltas or the average filter
(the **Delta** menu), in up to 64 bands. Their files are the Java programs',
byte for byte; with the least-squares deltas those are simple_writer2.py's and
huffman_writer.py's, so generic_reader.py opens those too. The Entropy menu
also has Context tables (context_tables.py): fixed tables chosen by each
delta's own context (its neighbours' activity and its second opinion) in
place of the context aware coding's adaptive models, the deltas rANS coded
with them, about 1-8% bigger than context aware and faster to decode, each
channel on its own (version 2; version 1, with the context aware coding's
contexts, is read too);
and Huffman tables, neighbour Huffman (neighbour_mapper.py): the deltas Huffman coded
with tables chosen by each delta's neighbours, a run mode and pairs in the
quiet parts, a second opinion (the median edge detector's distance from the
prediction) picking the tables too, and a delta's sign flipped where that
(or, where it's 0, the neighbours') is negative (version 3), the same files
as HuffmanWriter2.java.

The Pixel format's ID byte is 'X'; it was 'P' until that turned out to be the
Packet format's too, so pixel_reader.py explains a 'P' file instead of
reading it.

Three smaller programs:

```
python3 comparison.py image.png [scale] [display width]   # delta coder vs JPEG, rate and distortion
python3 segment_steer_demo.py [dimension] [budget] [workers]  # steered arithmetic coding demo
python3 test_get_digits.py                                # repeating-decimal demo (asks for a and b)
```

Requirements: `numpy`, `PySide6`, `opencv-python` (image loading), and `numba`.
`comparison.py` also uses `pillow` if it's installed, to make JPEGs exactly as
Java's ImageIO does.
Numba is optional but strongly recommended: without it everything still works,
identically, but slowly. The first run compiles the Numba code (about a minute);
after that it loads from the cache in `__pycache__`.

## Modules

| Module | Java | Contents |
|---|---|---|
| `delta_writer.py` | DeltaWriter | `DeltaCoder` (survey, apply, save — usable without a window) and the window |
| `delta_reader.py` | DeltaReader | `DeltaDecoder` (usable without a window) and the window |
| `delta_writer2.py` | DeltaWriter2 | `DeltaCoder2`: delta types 6–13 only, String* datatype, map-coding report |
| `simple_writer.py` | SimpleWriter | `SimpleCoder`: least squares alone, context-aware-coded deltas; each channel's window radius chosen by the analysis |
| `simple_reader.py` | SimpleReader | `SimpleDecoder` |
| `simple_writer2.py` | SimpleWriter2 | `SimpleCoder2`: the same coding with the channels green, blue-green, red-green and window radius 10, no analysis |
| `simple_reader2.py` | SimpleReader2 | `SimpleDecoder2` |
| `huffman_writer.py` | HuffmanWriter | `HuffmanCoder`: Simple 2 up to the entropy coding, then StringMapper's unary strings and CodeMapper's regular Huffman code per channel; less compression, faster decoding |
| `huffman_reader.py` | HuffmanReader | `HuffmanDecoder` |
| `generic_writer.py` | GenericWriter | `GenericCoder`: Simple 2's channels, LS or average deltas, context aware, Context tables, Huffman or neighbour Huffman coded (NativeWriter's files) |
| `generic_reader.py` | GenericReader | `GenericDecoder`: reads all six (and Simple 2 and Huffman files) |
| `generic_writer2.py` | GenericWriter2 | `GenericCoder2`: the least-squares deltas, context aware, with Pixel Error (near-lossless: the error quantized in the coding's loop), Chroma (YCoCg-R, Co and Cg smaller), and the error signs' model (NativeWriter2's files) |
| `generic_reader2.py` | GenericReader2 | `GenericDecoder2` |
| `block_writer.py` | BlockWriter | `BlockCoder`: block map with context-aware-coded deltas; each channel's block size and predictors chosen by the survey |
| `block_reader.py` | BlockReader | `BlockDecoder` |
| `packet_writer.py` | PacketWriter | `PacketCoder`: unary strings split into separately compressed packets |
| `packet_reader.py` | PacketReader | `PacketDecoder` |
| `pixel_writer.py` | PixelWriter | `PixelCoder`: context-adaptive arithmetic coding of the pixels, block size search |
| `pixel_reader.py` | PixelReader | `PixelDecoder` |
| `viewer_support.py` | ViewerSupport | image window with zoom, dialogs, image loading, background jobs |
| `delta_mapper.py` | DeltaMapper | channel sets, delta types 0–13, maps, context-coded and context-aware-coded deltas, block search |
| `arithmetic_mapper.py` | ArithmeticMapper | range coder; static, adaptive and context coders; frequency tables |
| `string_mapper.py` | StringMapper | unary strings and their bit-run compression |
| `code_mapper.py` | CodeMapper | Huffman ("regular"), Shannon estimate, Deflate |
| `neighbour_mapper.py` | NeighbourMapper | the neighbour Huffman coding: tables chosen by each delta's neighbours, run mode, pairs |
| `context_tables.py` | ContextTables | the Context tables coding: each channel's own contexts, fixed tables, rANS |
| `length_coding.py` | LengthCoding | the table machinery the table codings share: bit streams, canonical Huffman tables, length-limited code lengths, code lengths written compactly |
| `resize_mapper.py` | ResizeMapper | Pixel Resolution resizing |
| `smooth_mapper.py` | SmoothMapper | Quantization > Smoothing (generic_writer.py): G, G-R and G-B, each through a bilateral filter and then anisotropic diffusion at its own levels, before quantizing; in integers, the same image as the Java and C to the bit |
| `segment_mapper.py` | SegmentMapper | the segmenting and packing the Packet programs use |
| `pixel_mapper.py` | PixelMapper | per-block context models for the pixels or prediction errors, red/green/blue or green-difference channels, MED or least-squares prediction |
| `image_mapper.py` | ImageMapper | the pixel-pyramid operators, dilation, area resampling, registration |
| `probabilistic_mapper.py` | ProbabilisticMapper | steering an exact arithmetic-coding interval, combinadic and c-sequence coders |
| `fraction_mapper.py` | FractionMapper | `BigFraction` (exact fractions plus the wheel's infinity and bottom), repeating decimal and binary digits |
| `arw_reader.py` | ArwReader | the raw sensor values of a Sony ARW (A7 IV Lossless Comp L, Uncompressed or Compressed), its levels, crop, colour pattern and white balance, with no raw library |
| `exif.py` | Exif | how a shot was taken (ISO, exposure time, f-number, focal lengths), as arw_reader.py reads it and the PNGs' text entries carry it |
| `deep_image.py` | DeepImage | deep images: 16-bit PNGs with more than 8 bits a value (precision, profile, gamma, text entries), their preview, and the prefix generic_writer.py writes ahead of their files |
| `arw_demosaic.py` | ArwDemosaic | Malvar-He-Cutler demosaicing of those into a 16-bit PNG: camera colours (with an ICC profile), white-balanced, or sRGB; turned upright if asked; the colour matrices of Sony's cameras, from LibRaw's table |
| `dng_reader.py` | DngReader | the raw values of a DNG (a colour mosaic, or linear raw; uncompressed or lossless JPEG), in standard form (black level off, lens shading gain maps applied), with the file's own white balance and colour matrix |
| `dng_demosaic.py` | DngDemosaic | a DNG into the same 16-bit PNGs as arw_demosaic.py |
| `demosaicer.py` | Demosaicer | ARW and DNG files, or folders of them, into 16-bit PNGs, in windows or from the command line |
| `comparison.py` | Comparison | rate-distortion comparison of the delta coder and JPEG |
| `segment_steer_demo.py` | SegmentSteerDemo | races candidate targets for ProbabilisticMapper's steering, on separate processes |
| `test_get_digits.py` | TestGetDigits | interactive demo of the decimal digit functions |
| `java_io.py` | — | DataInputStream / DataOutputStream equivalents |
| `numba_support.py` | — | the optional `@njit` and Java-style integer division |

These modules contain only what the Delta programs use. They replace the older
modules of the same names, so any other Python program that still uses the old
versions (for functions not here) needs the old files until it is ported.

HiDPI: Qt 6 scales the interface itself on Linux, Windows and macOS, so the Java
version's font-scaling fallback isn't needed.

## Raw camera files

`arw_reader.py`, `arw_demosaic.py`, `dng_reader.py`, `dng_demosaic.py` and
`demosaicer.py` are the Java classes of the same names: a Sony ARW or a DNG
(such as a phone's, from MotionCam or Samsung's Pro mode) to a 16-bit PNG with
no raw library, the same file to the byte as the Java version (given the same
zlib; the pixels are the same whatever the zlib). With Numba they are as fast
as Java, a few seconds for a 33 MP frame.

```
python3 demosaicer.py                                       # in windows: open a raw file, or convert a folder
python3 demosaicer.py file.ARW                              # in windows, that file
python3 demosaicer.py in out [--white-balance | --srgb | --srgb8] [--as-stored]
                                                            # a raw file or a folder of them; out a PNG or a folder
python3 arw_demosaic.py file.ARW out.png                    # the camera's linear colours, with an ICC profile
python3 arw_demosaic.py file.ARW out.png --white-balance    # the same, white-balanced
python3 arw_demosaic.py file.ARW out.png --srgb             # standard sRGB
python3 arw_demosaic.py file.ARW out.png --srgb8            # the same in 8 bits, as a JPEG holds
python3 dng_demosaic.py file.dng out.png [--white-balance | --srgb | --srgb8]
python3 arw_reader.py file.ARW [out.raw]                    # what's in the file; the raw values
python3 dng_reader.py file.dng                              # what's in the file
```

demosaicer.py's window shows the file upright in sRGB; File > Save... asks
which values to write and whether to turn the image upright, File > Convert
Folder... converts every ARW and DNG in a folder into a destination folder
(made if it isn't there, also when its name is typed into the dialog). A
folder's PNGs are named name.png, name_wb.png or name_srgb.png.

generic_writer.py codes these PNGs at their own precision (14 bits for the
A7 IV), as GenericWriter.java does: Color Resolution goes up to 13, Smoothing
works in a square-root domain where the sensor's noise is about the same at
every brightness (smooth_mapper.py; Smoothing > Levels for the Camera and ISO
sets the levels measured for the camera at the shot's ISO, from the PNG's
"Source" and "ISO" entries, which arw_demosaic.py writes with the exposure
time, f-number and focal lengths; so far the A7 IV's and the Galaxy S24
Ultra's main camera and 5x telephoto in MotionCam's DNGs), and the preview shows the camera colours
with their white balance, colour matrix and sRGB curve. The file starts with
deep_image.py's prefix (the depth and the PNG's description), then is the
usual format; 8-bit images' files are unchanged. `generic_reader.py file
out.png` writes the decoded image back as a 16-bit PNG with its profile and
text entries; coded without quantizing, that's the original PNG, byte for
byte. The files and PNGs are the Java versions', byte for byte. A deep
image's contexts (the context aware coding's and the Context tables') see
its deltas, values and predictions shifted right to about 10 bits
(DeepImage.context_shift: depth - Color Resolution - 10), so its buckets
aren't all at the top: 1-5% smaller files; the prefix is then version 2, and
version 1's files (unshifted) are still read.

generic_writer2.py and generic_reader2.py are GenericWriter2.java and
GenericReader2.java: generic_writer.py's least-squares deltas, context
aware, with Pixel Error (each value within it of itself; JPEG-LS's
near-lossless), Chroma Resolution (Y, Co and Cg, Co and Cg smaller), Chroma
Color Resolution and Chroma Error, the error signs' model for each part's
first channel, and the windows described in the Java README. A slider codes
when it's let go, the title shows the size and compression rate, and View >
Decoded, Original and Error (around mid grey, scaled to show) choose what's
shown (Ctrl+T switches between decoded and original). The coding loop is
Numba-compiled (delta_mapper's RowFit pieces, in the decoder's order); the
files are the Java's and NativeWriter2's, byte for byte.

`test/raw_convert.py` makes test images from raw files with LibRaw or
RawTherapee instead (any camera, and smoothing).

## The pixel pyramid

The pixel pyramid ("Average" in the old Java Quantization menu) has been taken
out of both the Java and the Python Delta programs. Both readers refuse old
files that used it, with a message. The Pixel programs have it, in Java and
Python: Quantization > Average in pixel_writer.py codes the red, green and
blue channels averaged over 1 or 2 levels of 2 x 2 squares, plus a sign bit
per pixel per level (pixel_mapper.py, with the operators in
`image_mapper.py`).

## Compatibility testing

The `test` folder has differential tests. A Java program writes random inputs
along with the Java outputs, and a Python script recomputes every output and
compares them:

```
java CoderCheck coders.bin && python3 check_coders.py coders.bin
java DeltaCheck delta.bin a.png b.png c.png d.png && python3 check_delta.py delta.bin
```

(Compile the Java with the Java programs' classes on the classpath; run the
Python from the `test` folder.)

Results when this was written:

- **Coders:** 1,010 cases, all identical. Covered: strings, the static,
  adaptive and context coders, Huffman, and resizing at every Pixel Resolution.
- **DeltaMapper:** about 8,000 cases, all identical. Covered: all 14 delta types
  and their decoders, the map forms, context deltas, smoothing, and the block
  search.
- **Whole files:** 700 files saved by both writers at the same settings, all
  byte-for-byte identical. Covered: 14 delta types × 5 entropy types × 3
  datatypes; lossless and quantized; odd image sizes; grey images.
- **Reading:** both readers decode every file (Java, Python and DeltaWriter2)
  to the same pixels.
- **FractionMapper (version 2.1):** 20,500 cases plus 129 rounding ties,
  all identical, and every digit expansion checked against exact
  arithmetic. Covered: BigFraction arithmetic and comparison including
  infinity and bottom, to_double, and decimal and binary digit expansions
  in both directions, including the inputs that overflowed before 2.1.
- **Comparison, SegmentSteerDemo, TestGetDigits:** the same output as the
  Java, line for line: Comparison on 4 images plus a half-size run (every
  number in both the JPEG and delta-coder tables), SegmentSteerDemo's segment
  and every target's search at 5 segment sizes, and TestGetDigits on 23
  inputs, including bad and overflowing ones.
- **PixelMapper:** 640 random cases (sizes 1-139 in each direction, every
  Color Resolution, block sizes 8-256, all 3 codings and both channel sets),
  every coded channel byte-for-byte identical and decoding back in both
  versions, and the block size search choosing the same size from the same
  table in 160 of them.
- **Pixel programs:** 31 files from 4 PNGs (a photo, a cat, two synthetic
  images with odd sizes) saved by the Java and Python writers: the start-up
  settings plus every coding and channel set and a range of Pixel and Color
  Resolutions. All byte-for-byte identical, with identical block-size
  tables. Both readers decode all 62 files, plus 23 version 1 and 2 copies,
  to the same pixels.
- **DeltaWriter2, Simple and Block programs:** 420 files from 5 PNGs (odd and
  even sizes, tiny, grey) saved by the Java and Python writers: every delta
  type each writer offers, all entropy types, a range of block sizes and
  predictor sets, Pixel and Color Resolution, and arithmetic block sizes. All
  byte-for-byte identical, with identical previews, and the startup analysis
  chose the same delta type, block settings and channel set as the Java for
  every image. Both readers decode all 840 files to the same pixels.

One difference to expect: JPEG decoders differ, so the same JPEG can load with
slightly different pixel values in Java and Python, and the saved files then
differ too (each still reads correctly in both readers). PNGs load identically.

## Result tables

Scripts in the `test` folder make tables of compression ratios and times for
one image, or a folder of them (run them from this folder; they expect
DeltaEncoder and NativeEncoder beside it, or `--java` and `--native` to say
where):

```
python test/results_table.py scrubjay.jpg   # the generic coder in its three versions
python test/coding_table.py scrubjay.jpg    # NativeWriter's codings compared
python test/combination_table.py scrubjay.jpg   # every delta / entropy combination, a column each
python test/combination_folder.py C:\Users\me\Raw   # the same for every PNG and JPEG in a folder, and a summary
python test/quality_folder.py C:\Users\me\Raw      # its sizes against the decoded images' error (PSNR), each smoothing
python test/raw_convert.py C:\Users\me\Raw         # raw camera files to PNG and JPEG test images (LibRaw or RawTherapee)
```

`results_table.py` times NativeWriter/NativeReader, GenericWriter/GenericReader
and generic_writer.py/generic_reader.py at each quantization, coding (context
aware, Context tables, Huffman, neighbour Huffman) and number of bands, and checks that all
three write the same files. `coding_table.py`
compares NativeWriter's codings (Context aware, Context tables, Huffman and Huffman tables)
at each quantization, delta type and number of bands. `combination_table.py`
puts every delta / entropy combination (LS and Avg, each with A, T, H and N)
in a column of its own, the rows each quantization and number of bands, in
blocks: the ratios, then each version's (--versions native,java,python)
encoding and decoding times (`--runs 0`: the ratios alone).
`combination_folder.py` makes that table for every PNG and JPEG in a folder
(ratios alone by default), then a summary: each image's JPEG against its PNG
(the same name, as made from one raw file), the totals over the folder, each
combination against LS-A, the cost of more bands, and each image's best
combination. Each saves its tables as .txt and .csv files (the folder script
in a folder of its own); the top of each script lists its options. With
`--smooth 0,2,2:1` (G, G-R and G-B's levels, each the bilateral level or
bilateral:anisotropic, 0 to 10), each version smooths the image as its
writer's Quantization > Smoothing does, and the checks then compare with the
smoothed image. `raw_convert.py` makes such a folder's images from raw camera files, all
developed alike (LibRaw through rawpy by default, with DCB demosaicing and the
camera's exposure, and a DNG's lens shading maps applied, as phones need; LibRaw's dcraw_emu for its wavelet noise reduction; or
RawTherapee's rawtherapee-cli with a profile); `--smooth iso` smooths each
image at levels set by its ISO and camera (measured on an A7 IV and a Galaxy S24 Ultra), `--smooth 0,3,3` at
levels of your own. `quality_folder.py` then sets each results folder's sizes (the
plain one's and each --smooth one's) beside the decoded images' error from
the originals, as PSNR for RGB, green and the colour differences, without
coding again (every method decodes to the same image).
