"""Raw camera files to PNG and JPEG test images, all processed alike.

    python raw_convert.py folder [folder_out] [options]

For each raw file (.ARW, .DNG, .NEF, .CR2, .CR3, .RAF, .ORF, .RW2) in folder,
writes NAME.png and NAME.jpg (to folder_out, by default the same folder),
skipping any that are already there. Give a test set of another kind its own
folder_out.

Three ways to develop (--tool):

- libraw (the default): LibRaw through rawpy: the camera's white balance,
  DCB demosaicing, sRGB, 8 bits per channel, the full image the camera
  records (no crop, no resize), turned upright, the camera's exposure as it
  is; no sharpening, and no noise reduction unless asked for:
    --demosaic M            DCB (the default: the best of LibRaw's in our
                            tests), AHD, DHT, AAHD, PPG, VNG or LINEAR
    --auto-bright           LibRaw's auto-brightening: each image brightened
                            by its own amount (until 1% of it is white),
                            which alone can change a test file's size by 10
                            to 20% (--no-auto-bright, the default, is still
                            accepted)
    --fbdd off|light|full   FBDD noise reduction, before demosaicing
    --median N              N passes of a 3x3 median on the colour
                            differences, after demosaicing (colour noise only)
  A DNG's lens shading maps (phones' raw files carry them for their dark
  corners: up to 4x on a Galaxy S24 Ultra's main camera) are applied to the
  raw data first, as the DNG says, which LibRaw doesn't do itself.
    --no-gain-map           leave them out (with rawtherapee too)
- dcraw_emu: LibRaw's own command-line tool, as libraw, for its wavelet
  noise reduction on the raw data, before demosaicing (rawpy's crashes):
    --wavelet N             the threshold (e.g. 100 to 400; it's a fixed
                            amount, not relative to the image's noise, so it
                            acts more on clean images than noisy ones).
                            Off by default: thresholding quantizes in a
                            wavelet basis ahead of the coder's own
                            quantization; SmoothMapper did better at
                            every ISO in the A7 IV ladder test
  dcraw_emu is found on the PATH, or give --dcraw-emu PATH. --demosaic,
  --auto-bright, --fbdd and --median work with it too; a DNG's lens shading
  maps are not applied.
- rawtherapee (an option; LibRaw stays the default, being the easiest for
  anyone to install and script): RawTherapee's rawtherapee-cli, with a
  processing profile:
    --profile neutral       the camera's white balance, AMaZE demosaicing,
                            nothing else (RawTherapee's neutral defaults: no
                            noise reduction, sharpening or tone curve)
    --profile chroma        neutral, with RawTherapee's noise reduction on the
                            colour only (its strength set from each image)
    --profile nr            neutral, with noise reduction on brightness
                            (luminance 30) and the colour
    --profile FILE.pp3      any profile of your own (made in RawTherapee:
                            the Processing Profile's save button; with
                            Border=0 under [RAW Bayer], as the built-in ones
                            have, for the full frame, the same size as
                            LibRaw's: RawTherapee otherwise drops 4 pixels
                            at each edge)
    --demosaic M            with a built-in profile, its demosaicing: amaze
                            (the default), rcd, dcb, lmmse (which also cuts
                            fine colour, much as colour noise reduction does),
                            igv, ahd, vng4 or fast
  rawtherapee-cli is found on the PATH, or in C:\\Program Files\\RawTherapee
  (the newest version there), or give --rawtherapee PATH. It uses the
  camera's exposure (no auto-brightening); its demosaicing leaves less false
  colour than LibRaw's, and its colours are a little less saturated.

Noise smoothing, after developing, with any tool (SmoothMapper, as the
writers' Quantization > Smoothing):
    --smooth iso            levels from each file's ISO and camera, measured
                            on ISO ladders at this script's brightness
                            (LibRaw, no auto-brightening), as for --smooth
                            SPEC. Sony A7 IV (three ladders, three lenses,
                            ISO 100-6400): 1:1,2:1,2:1 at ISO 100,
                            1:1,2:2,2:2 at 200, 1:2,2:4,2:4 at 400,
                            2:2,3:5,3:5 at 800, 2:3,3:8,3:8 at 1600,
                            2:4,4:10,4:10 at 3200, 3:4,6:10,6:10 at 6400
                            and above. Galaxy S24
                            Ultra main camera, raw from MotionCam (one
                            ladder, ISO 100-3200): 2:2,3:9,3:9 at 100,
                            2:3,4:10,4:10 at 200, 3:3,8:10,8:10 at 400,
                            4:4,10:10,10:10 at 800, 4:8,10:10,10:10 at 1600,
                            5:8,10:10,10:10 at 3200 and above. Each ISO
                            setting takes the nearest; other cameras take
                            the A7 IV's, which suit a noisier camera, or a
                            darker exposure, too little
    --smooth SPEC           the same levels for every file, as the test
                            scripts' --smooth: "B,B,B" or "B:A,B:A,B:A"
                            (bilateral:anisotropic for G, G-R, G-B; 0 to 10)
  Give smoothed images their own folder_out.

The files:

- PNG: lossless, then oxipng at its highest level if pyoxipng is installed
  (smaller file; the pixels are the same at any level).
- JPEG: from the same pixels, quality 90, 4:2:0 colour subsampling, optimized
  Huffman tables; --png-only for none.

Needs: pip install rawpy pillow (numba for --smooth; pyoxipng optional); RawTherapee or LibRaw's
dcraw_emu for those tools.
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
try:
    import oxipng   # optional: only makes the PNG smaller (the pixels are the same)
except ImportError:
    oxipng = None
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # smooth_mapper, in the folder above

RAW = {".arw", ".dng", ".nef", ".cr2", ".cr3", ".raf", ".orf", ".rw2"}
LIBRAW_DEMOSAIC = {"AHD": 3, "DCB": 4, "DHT": 11, "AAHD": 12, "PPG": 2, "VNG": 1, "LINEAR": 0}   # (dcraw_emu's -q numbers)
RT_DEMOSAIC = ("amaze", "rcd", "dcb", "lmmse", "igv", "ahd", "vng4", "fast")
JPEG_QUALITY = 90
PNG_LEVEL = 6
FBDD_LEVELS = ("off", "light", "full")
# --smooth iso, by camera model: (up to this ISO, (bilateral, anisotropic) levels for G, G-R,
# G-B), the levels that did best on ISO ladders of that camera (the steps fall halfway between
# the ISOs measured, on a log scale). A camera not listed takes the A7 IV's.
SMOOTH_BY_ISO = {
    # Sony A7 IV: the levels with the smallest worst-case loss over three ladders (indoor chart
    # and map at 53 mm, garden at 24 mm, plaid at 150 mm), ISO 100 to 6400
    "ILCE-7M4": ((141, ((1, 1), (2, 1), (2, 1))),
                 (283, ((1, 1), (2, 2), (2, 2))),
                 (566, ((1, 2), (2, 4), (2, 4))),
                 (1131, ((2, 2), (3, 5), (3, 5))),
                 (2263, ((2, 3), (3, 8), (3, 8))),
                 (4525, ((2, 4), (4, 10), (4, 10))),
                 (float("inf"), ((3, 4), (6, 10), (6, 10)))),
    # Samsung Galaxy S24 Ultra, main camera, raw from MotionCam: one ladder, ISO 100 to 3200
    "SM-S928U": ((141, ((2, 2), (3, 9), (3, 9))),
                 (283, ((2, 3), (4, 10), (4, 10))),
                 (566, ((3, 3), (8, 10), (8, 10))),
                 (1131, ((4, 4), (10, 10), (10, 10))),
                 (2263, ((4, 8), (10, 10), (10, 10))),
                 (float("inf"), ((5, 8), (10, 10), (10, 10)))),
}
DEFAULT_SMOOTH_CAMERA = "ILCE-7M4"

# RawTherapee's built-in profiles (partial profiles: what they don't set
# stays at RawTherapee's neutral defaults).
PROFILE_HEAD = """[Version]
AppVersion=5.10
Version=349

[White Balance]
Enabled=true
Setting=Camera

[RAW]
FlatFieldFromMetaData=%(gain_map)s

[RAW Bayer]
Method=%(demosaic)s
Border=0
"""
DENOISE = """
[Directional Pyramid Denoising]
Enabled=true
Enhance=false
Median=false
Luma=%d
Ldetail=60
Method=Lab
LMethod=SLI
CMethod=AUT
C2Method=AUTO
SMethod=shal
Redchro=0
Bluechro=0
Gamma=1.7
Passes=1
"""
PROFILES = {"neutral": PROFILE_HEAD, "chroma": PROFILE_HEAD + DENOISE % 0, "nr": PROFILE_HEAD + DENOISE % 30}


def tiff_ifds(path):
    """The IFDs of a TIFF-based file (IFD0 first, then its SubIFDs and the
    next IFDs), each a dict of tag: (type, count, value bytes)."""
    import struct
    with open(path, "rb") as f:
        data = f.read()
    if data[:2] not in (b"II", b"MM"):
        return
    order = "<" if data[:2] == b"II" else ">"
    sizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4}
    ifds, seen = [struct.unpack(order + "I", data[4:8])[0]], set()
    while ifds:
        offset = ifds.pop(0)
        if offset == 0 or offset in seen or offset + 2 > len(data):   # 0: no more IFDs
            continue
        seen.add(offset)
        tags = {}
        count = struct.unpack(order + "H", data[offset:offset + 2])[0]
        for i in range(count):
            entry = data[offset + 2 + 12 * i:offset + 14 + 12 * i]
            if len(entry) < 12:
                break
            tag, kind, n = struct.unpack(order + "HHI", entry[:8])
            size = sizes.get(kind, 1) * n
            where = entry[8:12] if size <= 4 else None
            if where is None:
                start = struct.unpack(order + "I", entry[8:12])[0]
                if start + size > len(data):   # not a real entry: skip it
                    continue
                where = data[start:start + size]
            tags[tag] = (kind, n, where[:size])
        yield tags
        if 330 in tags and len(tags[330][2]) == 4 * tags[330][1]:   # SubIFDs
            ifds += list(struct.unpack(order + "%dI" % tags[330][1], tags[330][2]))
        next_at = offset + 2 + 12 * count
        if next_at + 4 <= len(data):
            ifds.append(struct.unpack(order + "I", data[next_at:next_at + 4])[0])


def tiff_tag(path, wanted):
    """The bytes of TIFF tag `wanted` in a DNG's raw image IFD (CFA or linear
    raw, found through IFD0 and its SubIFDs), or None."""
    import struct
    found = None
    for tags in tiff_ifds(path):
        if 262 in tags and wanted in tags:
            order = "<" if open(path, "rb").read(2) == b"II" else ">"
            photometric = struct.unpack(order + "H", tags[262][2][:2])[0]
            if photometric in (32803, 34892):   # CFA, linear raw
                found = tags[wanted][2]
    return found


def gain_maps(path):
    """A DNG's GainMap opcodes (OpcodeList2: lens shading, applied to the raw
    data before demosaicing), each (top, left, bottom, right, plane,
    row pitch, column pitch, map origin and spacing, map); [] if none, or if
    every gain is 1."""
    import struct
    if not path.lower().endswith(".dng"):
        return []
    blob = tiff_tag(path, 51009)
    if not blob:
        return []
    maps = []
    count, at = struct.unpack(">I", blob[:4])[0], 4
    for _ in range(count):
        opcode, _version, _flags, size = struct.unpack(">IIII", blob[at:at + 16])
        body = blob[at + 16:at + 16 + size]
        at += 16 + size
        if opcode != 9:   # GainMap
            continue
        top, left, bottom, right, plane, _planes, row_pitch, col_pitch, points_v, points_h = struct.unpack(">10I", body[:40])
        spacing_v, spacing_h, origin_v, origin_h = struct.unpack(">4d", body[40:72])
        map_planes = struct.unpack(">I", body[72:76])[0]
        gains = np.frombuffer(body[76:76 + 4 * points_v * points_h * map_planes], ">f4")
        gains = gains.reshape(points_v, points_h, map_planes)[..., 0].astype(np.float64)
        maps.append((top, left, bottom, right, plane, row_pitch, col_pitch,
                     origin_v, origin_h, spacing_v, spacing_h, gains))
    if all(np.all(m[-1] == 1) for m in maps):
        return []
    return maps


def map_gains(gains, rows, cols, height, width, origin_v, origin_h, spacing_v, spacing_h):
    """The gain map, interpolated bilinearly, at these pixel rows and
    columns (the map's positions are relative: 0 to 1 over the image)."""
    v = np.clip(((rows + 0.5) / height - origin_v) / spacing_v, 0, gains.shape[0] - 1)
    h = np.clip(((cols + 0.5) / width - origin_h) / spacing_h, 0, gains.shape[1] - 1)
    v0 = np.minimum(v.astype(int), max(gains.shape[0] - 2, 0))
    h0 = np.minimum(h.astype(int), max(gains.shape[1] - 2, 0))
    v1 = np.minimum(v0 + 1, gains.shape[0] - 1)
    h1 = np.minimum(h0 + 1, gains.shape[1] - 1)
    fv = (v - v0)[:, None]
    fh = (h - h0)[None, :]
    return (gains[v0][:, h0] * (1 - fv) * (1 - fh) + gains[v1][:, h0] * fv * (1 - fh)
            + gains[v0][:, h1] * (1 - fv) * fh + gains[v1][:, h1] * fv * fh)


def apply_gain_maps(raw, maps):
    """Applies a DNG's lens shading maps to rawpy's mosaic in place, at
    `scale` times the precision (so the gains add no rounding); returns the
    saturation level LibRaw should then use (user_sat)."""
    mosaic = raw.raw_image_visible
    height, width = mosaic.shape
    black = np.array(raw.black_level_per_channel, np.float64)[raw.raw_colors_visible]
    white = raw.white_level
    top_gain = max(float(m[-1].max()) for m in maps)
    scale = max(1, int((65535 - black.max()) / ((white - black.min()) * top_gain)))
    gain = np.ones((height, width))
    for top, left, bottom, right, _plane, row_pitch, col_pitch, ov, oh, sv, sh, gains in maps:
        rows = np.arange(top, min(bottom, height), row_pitch)
        cols = np.arange(left, min(right, width), col_pitch)
        gain[np.ix_(rows, cols)] *= map_gains(gains, rows, cols, height, width, ov, oh, sv, sh)
    values = black + (mosaic - black) * gain * scale
    mosaic[...] = np.clip(np.rint(values), 0, 65535).astype(mosaic.dtype)
    return int(round(black.min() + (white - black.min()) * scale))


def develop_libraw(path, fbdd="off", median=0, demosaic="DCB", auto_bright=False, gain_map=True):
    """The raw file's image through rawpy: 8-bit sRGB, height x width x 3.
    A DNG's lens shading maps (dark corners, on phones) are applied first,
    which LibRaw doesn't do itself."""
    import rawpy
    modes = {"off": rawpy.FBDDNoiseReductionMode.Off, "light": rawpy.FBDDNoiseReductionMode.Light,
             "full": rawpy.FBDDNoiseReductionMode.Full}
    maps = gain_maps(path) if gain_map else []
    with rawpy.imread(path) as raw:
        saturation = None
        if maps:
            if raw.raw_image_visible.ndim != 2:
                print("(lens shading map not applied: this DNG isn't a mosaic)")
            else:
                saturation = apply_gain_maps(raw, maps)
        return raw.postprocess(use_camera_wb=True,
                               demosaic_algorithm=getattr(rawpy.DemosaicAlgorithm, demosaic),
                               no_auto_bright=not auto_bright,
                               fbdd_noise_reduction=modes[fbdd],
                               median_filter_passes=median,
                               output_color=rawpy.ColorSpace.sRGB,
                               output_bps=8,
                               user_sat=saturation)


def develop_dcraw_emu(path, exe, wavelet, fbdd="off", median=0, demosaic="DCB", auto_bright=False):
    """The raw file's image through dcraw_emu, with the same settings as
    develop_libraw (camera white balance, sRGB, 8 bits) and wavelet noise
    reduction."""
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "image.tiff")
        cmd = [exe, "-w", "-q", str(LIBRAW_DEMOSAIC[demosaic]), "-o", "1", "-T", "-Z", out]
        if not auto_bright:
            cmd += ["-W"]
        if wavelet:
            cmd += ["-n", str(wavelet)]
        if fbdd != "off":
            cmd += ["-fbdd", str(FBDD_LEVELS.index(fbdd))]
        if median:
            cmd += ["-m", str(median)]
        run(cmd + [path])
        with Image.open(out) as im:
            return np.asarray(im.convert("RGB"))


def develop_rawtherapee(path, exe, profile):
    """The raw file's image through rawtherapee-cli and a profile (a .pp3
    file)."""
    with tempfile.TemporaryDirectory() as tmp:
        run([exe, "-q", "-Y", "-t", "-b8", "-p", profile, "-o", tmp + os.sep, "-c", path])
        made = glob.glob(os.path.join(tmp, "*.tif*"))
        if not made:
            raise RuntimeError("rawtherapee-cli made no image from %s" % path)
        with Image.open(made[0]) as im:
            return np.asarray(im.convert("RGB"))


def parse_smooth(spec):
    """'B,B,B' or 'B:A,B:A,B:A' to (bilateral, anisotropic) level lists."""
    parts = spec.split(",")
    if len(parts) != 3:
        raise ValueError("--smooth: iso, or three levels for G, G-R, G-B, like 0,3,3 or 2:1,4,4")
    bilateral, anisotropic = [], []
    for part in parts:
        levels = part.split(":")
        b = int(levels[0])
        a = int(levels[1]) if len(levels) > 1 else 0
        if not (0 <= b <= 10 and 0 <= a <= 10) or len(levels) > 2:
            raise ValueError("--smooth: each level 0 to 10, like 0,3,3 or 2:1,4,4")
        bilateral.append(b)
        anisotropic.append(a)
    return bilateral, anisotropic


def levels_for_iso(iso, camera=DEFAULT_SMOOTH_CAMERA):
    """--smooth iso's levels for an ISO and camera model: (bilateral,
    anisotropic) lists for G, G-R, G-B."""
    for top, levels in SMOOTH_BY_ISO.get(camera, SMOOTH_BY_ISO[DEFAULT_SMOOTH_CAMERA]):
        if iso <= top:
            return [b for b, _ in levels], [a for _, a in levels]


def camera_model(path):
    """The camera model a TIFF-based raw file (DNG, ARW, NEF, ...) names in
    its first IFD, or None."""
    for tags in tiff_ifds(path):
        model = tags.get(272)
        return model[2].split(b"\0")[0].decode("ascii", "replace").strip() if model else None
    return None


def raw_iso(path):
    """The ISO a raw file was taken at (LibRaw's reading of it)."""
    import rawpy
    with rawpy.imread(path) as raw:
        if not hasattr(raw, "other"):
            raise RuntimeError("--smooth iso needs a newer rawpy (0.25 or later) to read the ISO")
        return raw.other.iso_speed


def smooth_rgb(rgb, bilateral, anisotropic):
    """An 8-bit height x width x 3 image through SmoothMapper."""
    import smooth_mapper
    height, width = rgb.shape[:2]
    channels = [rgb[..., c].reshape(-1).astype(np.int64) for c in range(3)]
    out = smooth_mapper.smooth(channels, width, height, bilateral, anisotropic)
    return np.stack([c.reshape(height, width) for c in out], 2).astype(np.uint8)


def run(cmd):
    """Runs a command; raises with its output if it fails."""
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError("%s failed:\n%s%s" % (os.path.basename(cmd[0]), p.stdout, p.stderr))


def find_rawtherapee(given):
    """rawtherapee-cli: as given, on the PATH, or the newest in Program Files."""
    if given:
        return given
    exe = shutil.which("rawtherapee-cli")
    if exe:
        return exe
    found = sorted(glob.glob(os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "RawTherapee", "*", "rawtherapee-cli.exe")))
    return found[-1] if found else None


def main():
    parser = argparse.ArgumentParser(description="Raw camera files to PNG and JPEG test images (see the top of this file).")
    parser.add_argument("folder")
    parser.add_argument("folder_out", nargs="?")
    parser.add_argument("--tool", choices=("libraw", "dcraw_emu", "rawtherapee"), default="libraw")
    parser.add_argument("--fbdd", choices=FBDD_LEVELS, default="off")
    parser.add_argument("--median", type=int, default=0)
    parser.add_argument("--wavelet", type=int, default=0)
    parser.add_argument("--profile", default="neutral")
    parser.add_argument("--demosaic", default=None)
    parser.add_argument("--auto-bright", action="store_true")
    parser.add_argument("--no-auto-bright", action="store_true")     # the default; still accepted
    parser.add_argument("--dcraw-emu", default=None)
    parser.add_argument("--rawtherapee", default=None)
    parser.add_argument("--png-only", action="store_true")
    parser.add_argument("--smooth", default=None)
    parser.add_argument("--no-gain-map", action="store_true")
    args = parser.parse_args()
    fixed_smooth = None
    if args.smooth and args.smooth.lower() != "iso":
        try:
            fixed_smooth = parse_smooth(args.smooth)
        except ValueError as e:
            parser.error(str(e))
    folder = args.folder
    out = args.folder_out or folder
    os.makedirs(out, exist_ok=True)

    # The tool's settings, checked before any file is made.
    profile_file = None
    if args.tool == "rawtherapee":
        exe = find_rawtherapee(args.rawtherapee)
        if not exe:
            parser.error("rawtherapee-cli not found: install RawTherapee, or give --rawtherapee PATH")
        demosaic = (args.demosaic or "amaze").lower()
        if demosaic not in RT_DEMOSAIC:
            parser.error("--demosaic with rawtherapee: " + ", ".join(RT_DEMOSAIC))
        if args.auto_bright:
            parser.error("--auto-bright is LibRaw's: RawTherapee uses the camera's exposure")
        if args.profile in PROFILES:
            handle, profile_file = tempfile.mkstemp(suffix=".pp3")
            with os.fdopen(handle, "w") as f:
                f.write(PROFILES[args.profile] % {"demosaic": demosaic, "gain_map": str(not args.no_gain_map).lower()})
            profile = profile_file
        elif os.path.isfile(args.profile):
            if args.demosaic:
                parser.error("--demosaic works with the built-in profiles; a .pp3 of your own sets its own")
            profile = args.profile
        else:
            parser.error("--profile: neutral, chroma, nr or a .pp3 file")
        develop = lambda p: develop_rawtherapee(p, exe, profile)     # noqa: E731
    else:
        demosaic = (args.demosaic or "DCB").upper()
        if args.auto_bright and args.no_auto_bright:
            parser.error("--auto-bright or --no-auto-bright, not both")
        if demosaic not in LIBRAW_DEMOSAIC:
            parser.error("--demosaic with LibRaw: " + ", ".join(LIBRAW_DEMOSAIC))
    if args.tool == "dcraw_emu":
        exe = args.dcraw_emu or shutil.which("dcraw_emu")
        if not exe:
            parser.error("dcraw_emu not found: put LibRaw's bin folder on the PATH, or give --dcraw-emu PATH")
        develop = lambda p: develop_dcraw_emu(p, exe, args.wavelet, args.fbdd, args.median, demosaic, args.auto_bright)   # noqa: E731
    elif args.tool == "libraw":
        if args.wavelet:
            parser.error("--wavelet needs --tool dcraw_emu (rawpy's wavelet noise reduction crashes)")
        develop = lambda p: develop_libraw(p, args.fbdd, args.median, demosaic, args.auto_bright,
                                                not args.no_gain_map)   # noqa: E731

    try:
        for name in sorted(os.listdir(folder)):
            stem, ext = os.path.splitext(name)
            if ext.lower() not in RAW:
                continue
            png = os.path.join(out, stem + ".png")
            jpg = os.path.join(out, stem + ".jpg")
            if os.path.exists(png) and (args.png_only or os.path.exists(jpg)):
                print(name, "already done")
                continue
            t0 = time.time()
            try:
                rgb = develop(os.path.join(folder, name))
                smoothing = ""
                if args.smooth:
                    if fixed_smooth:
                        bilateral, anisotropic = fixed_smooth
                    else:
                        iso = raw_iso(os.path.join(folder, name))
                        camera = camera_model(os.path.join(folder, name))
                        if camera not in SMOOTH_BY_ISO:
                            camera = "%s (no table: %s's levels)" % (camera, DEFAULT_SMOOTH_CAMERA)
                        bilateral, anisotropic = levels_for_iso(iso, camera)
                        smoothing = "%s ISO %g, " % (camera, iso)
                    rgb = smooth_rgb(rgb, bilateral, anisotropic)
                    smoothing += "smoothed %s, " % ",".join("%d:%d" % ba if ba[1] else "%d" % ba[0]
                                                            for ba in zip(bilateral, anisotropic))
            except RuntimeError as e:
                print("%s: not converted: %s" % (name, e))
                continue
            image = Image.fromarray(np.ascontiguousarray(rgb), "RGB")
            image.save(png, compress_level=9)
            if oxipng is not None:
                oxipng.optimize(png, level=PNG_LEVEL, strip=oxipng.StripChunks.safe())
            if not args.png_only:
                image.save(jpg, quality=JPEG_QUALITY, subsampling=2, optimize=True)
            print("%s: %d x %d, %spng %.1f MB%s, %.0f s" % (name, image.width, image.height, smoothing, os.path.getsize(png) / 1e6,
                  "" if args.png_only else ", jpg %.1f MB" % (os.path.getsize(jpg) / 1e6), time.time() - t0), flush=True)
    finally:
        if profile_file:
            os.remove(profile_file)


if __name__ == "__main__":
    main()
