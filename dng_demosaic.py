"""
dng_demosaic.py version 1.0 -- DngDemosaic.java for Python.

Turns a DNG's raw values (dng_reader.py) into a 16-bit PNG, as
arw_demosaic.py does an ARW: the same three outputs, the same demosaicing
(Malvar, He and Cutler's, arw_demosaic.py's own code), the same PNG with an
ICC profile and text entries, so generic_writer.py codes it as a deep
image. The same file, byte for byte, as the Java version writes (given the
same zlib; the pixels are the same whatever the zlib).

A colour mosaic is demosaiced; linear raw (already demosaiced by the
camera, such as a Samsung phone's Pro mode) is taken as it is. The colour
matrix and white balance are the DNG's own (dng_reader.py), so any camera's
file is shown right, with no table of cameras.

The values written are dng_reader.py's standard form: black level off, the
phone's lens shading (GainMap) applied, scaled to a full scale of up to 14
bits, then times 4 in the PNG (as an ARW's). Without gain maps they are the
file's own values exactly (generic_writer.py finds their precision: 10 bits
for a MotionCam DNG, 12 for a Samsung one); with gain maps they keep the
gains' fractions too.

    python3 dng_demosaic.py file.dng out.png [--white-balance | --srgb | --srgb8]

demosaicer.py does the same in a window, for ARW and DNG files and folders
of them.
"""

import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import arw_demosaic as ad
import dng_reader
import exif as exif_module
from arw_demosaic import CAMERA, WHITE_BALANCED, SRGB, SRGB8, java_f6, jround
from numba_support import njit


def demosaic(dng, white_balance=None, srgb_from_camera=None):
    """
    The camera's linear colours over the crop: a mosaic demosaiced, linear
    raw cropped; white-balanced if white_balance isn't None, sRGB if
    srgb_from_camera isn't (as arw_demosaic.demosaic). Returns (red, green,
    blue), each crop_height x crop_width: linear 0 to dng.white_level, or
    sRGB 0 to 65535.
    """
    if dng.is_mosaic():
        return ad.demosaic(dng, white_balance, srgb_from_camera)
    # Linear raw: the crop, the white balance as arw_demosaic applies it (in fixed point, clipped).
    w, h, top = dng.crop_width, dng.crop_height, dng.white_level
    rgb = []
    for c in range(3):
        multiplier = jround((white_balance[c] if white_balance is not None else 1) * 4096)
        plane = dng.planes[c][dng.crop_top:dng.crop_top + h, dng.crop_left:dng.crop_left + w]
        out = np.zeros((h, w), dtype=np.uint16)
        with ThreadPoolExecutor(ad.THREADS) as pool:
            list(pool.map(lambda rows: balance_plane(plane, multiplier, top, out, rows[0], rows[1]),
                          ad.row_ranges(h)))
        rgb.append(out)
    return ad.to_srgb(rgb, top, srgb_from_camera) if srgb_from_camera is not None else tuple(rgb)


@njit
def balance_plane(plane, multiplier, top, out, first, last):
    width = plane.shape[1]
    for y in range(first, last):
        for x in range(width):
            v = np.int64(plane[y, x])
            if multiplier != 4096:
                v = (v * multiplier + 2048) >> 12
            out[y, x] = top if v > top else v


def number(v):
    """A number as written in the text entries: whole numbers without a fraction."""
    if v == int(v) and abs(v) < 1e9:
        return str(int(v))
    return java_f6(v)


def convert(dng, path, output, upright=False):
    """
    Demosaics a DNG (already read) into a 16-bit PNG, with an ICC profile and
    text entries saying what its values are. output is CAMERA,
    WHITE_BALANCED, SRGB or SRGB8; upright True turns the image as the camera
    says it was held (the file's Orientation tag). Returns what was written,
    in words; raises IOError if the file lacks what the output needs (a
    colour matrix for SRGB and SRGB8, a white balance for all but CAMERA).
    """
    srgb, balance, eight = output in (SRGB, SRGB8), output == WHITE_BALANCED, output == SRGB8
    matrix = ad.srgb_from_camera_matrix(dng.camera_from_xyz) if dng.camera_from_xyz is not None else None
    if srgb and matrix is None:
        raise IOError("the file has no colour matrix; the camera's own colours can still be written")
    if (srgb or balance) and dng.white_balance is None:
        raise IOError("the file has no white balance to apply")
    rgb = demosaic(dng, dng.white_balance if srgb or balance else None, matrix if srgb else None)

    top = dng.white_level
    scale = 1 if srgb else 4
    name = (dng.make + " " + dng.model).strip()
    text = {
        "Source": dng.model,
        "Software": "DngDemosaic (DeltaEncoder)",
    }
    dng.exif.put_text(text)
    text["Description"] = (
        "sRGB, 8-bit: camera white balance, colour matrix and sRGB curve applied; the 16-bit values rounded" if eight
        else "sRGB, 16-bit: camera white balance, colour matrix and sRGB curve applied" if srgb
        else "Camera RGB, linear, " + ("demosaiced" if dng.is_mosaic() else "linear raw (demosaiced by the camera)")
        + "; black level subtracted" + (", lens shading (GainMap) applied" if dng.gain_maps > 0 else "")
        + (", camera white balance applied" if balance else ", no white balance applied")
        + "; PNG value = camera value x %d" % scale)
    text["PNG value per camera value"] = str(scale)
    text["White balance applied"] = "yes" if srgb or balance else "no"
    # The camera values here are dng_reader's standard form: black 0, full scale white_level.
    text["Raw black level"] = "0"
    text["Raw white level"] = str(top)
    black = " ".join(number(v) for v in dng.file_black_levels)
    text["DNG levels"] = ("black %s, white %d; camera value = (DNG value - black)%s x %d"
                          % (black, dng.file_white_level, " x gain" if dng.gain_maps > 0 else "", 1 << dng.shift))
    text["DNG storage"] = dng.storage + (", colour mosaic" if dng.is_mosaic() else ", linear raw")
    if dng.focal_length_written > 0:
        text["DNG focal length"] = (exif_module.decimal(dng.focal_length_written) + " mm as written: the 35 mm film figure"
                                    " (the focal lengths here are the lens's own and in 35 mm terms)")
    if dng.white_balance is not None:
        text["Camera white balance"] = " ".join(java_f6(v) for v in dng.white_balance)
    if matrix is not None:
        text["Camera from XYZ (DNG ColorMatrix, illuminant %d)" % dng.matrix_illuminant] = \
            " ".join(java_f6(v) for v in dng.camera_from_xyz)
        text["Linear sRGB from white-balanced camera RGB"] = " ".join(java_f6(v) for row in matrix for v in row)
    profile = None
    if not srgb and matrix is not None:
        profile = ad.icc_profile(matrix, None if balance else dng.white_balance, top * scale,
                                 name + " camera RGB, linear" + (", white-balanced" if balance else ""))
    width, height = dng.crop_width, dng.crop_height
    if upright and dng.orientation != 1:
        rgb = ad.orient(rgb, dng.orientation)
        text["Orientation"] = "turned upright (the file's Orientation %d)" % dng.orientation
        if ad.turns_sideways(dng.orientation):
            width, height = height, width
    if eight:
        rgb = ad.to_eight_bits(rgb)
    ad.write_png(path, rgb, width, height, scale, srgb, profile, text, 8 if eight else 16)
    return "%s: %d x %d, %s" % (path, width, height,
                                "sRGB, 8 bits" if eight else "sRGB" if srgb
                                else "camera colours, linear, white-balanced" if balance else "camera colours, linear")


def main():
    if len(sys.argv) < 3:
        print("Usage: python3 dng_demosaic.py file.dng out.png [--white-balance | --srgb | --srgb8]")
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
    try:
        dng = dng_reader.read(sys.argv[1])
    except IOError as e:
        print(str(e))
        return
    read = time.perf_counter()
    try:
        done = convert(dng, sys.argv[2], output)
        print("%s; read %.2f s, %s and png %.2f s" % (done, read - start, "demosaic" if dng.is_mosaic() else "colour",
                                                     time.perf_counter() - read))
    except IOError as e:
        print(sys.argv[1] + ": " + str(e))


if __name__ == "__main__":
    main()
