"""Raw camera files to PNG and JPEG test images, all processed alike.

    python raw_convert.py folder [folder_out] [options]

For each raw file (.ARW, .DNG, .NEF, .CR2, .CR3, .RAF, .ORF, .RW2) in folder,
writes NAME.png and NAME.jpg (to folder_out, by default the same folder),
skipping any that are already there. Give a test set of another kind its own
folder_out.

Three ways to develop (--tool):

- libraw (the default): LibRaw through rawpy: the camera's white balance,
  AHD demosaicing, sRGB, 8 bits per channel, the full image the camera
  records (no crop, no resize), turned upright, LibRaw's default brightness;
  no sharpening, and no noise reduction unless asked for:
    --demosaic M            AHD (the default), DCB, DHT, AAHD, PPG, VNG or
                            LINEAR
    --no-auto-bright        the camera's exposure as it is: LibRaw otherwise
                            brightens each image by its own amount (until 1%
                            of it is white), which alone can change a test
                            file's size by 10 to 20%
    --fbdd off|light|full   FBDD noise reduction, before demosaicing
    --median N              N passes of a 3x3 median on the colour
                            differences, after demosaicing (colour noise only)
- dcraw_emu: LibRaw's own command-line tool, as libraw, for its wavelet
  noise reduction on the raw data, before demosaicing (rawpy's crashes):
    --wavelet N             the threshold (e.g. 100 to 400; it's a fixed
                            amount, not relative to the image's noise, so it
                            acts more on clean images than noisy ones)
  dcraw_emu is found on the PATH, or give --dcraw-emu PATH. --demosaic,
  --no-auto-bright, --fbdd and --median work with it too.
- rawtherapee: RawTherapee's rawtherapee-cli, with a processing profile:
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

The files:

- PNG: lossless, then oxipng at its highest level if pyoxipng is installed
  (smaller file; the pixels are the same at any level).
- JPEG: from the same pixels, quality 90, 4:2:0 colour subsampling, optimized
  Huffman tables; --png-only for none.

Needs: pip install rawpy pillow (pyoxipng optional); RawTherapee or LibRaw's
dcraw_emu for those tools.
"""
import argparse
import glob
import os
import shutil
import subprocess
import tempfile
import time

import numpy as np
try:
    import oxipng   # optional: only makes the PNG smaller (the pixels are the same)
except ImportError:
    oxipng = None
from PIL import Image

RAW = {".arw", ".dng", ".nef", ".cr2", ".cr3", ".raf", ".orf", ".rw2"}
LIBRAW_DEMOSAIC = {"AHD": 3, "DCB": 4, "DHT": 11, "AAHD": 12, "PPG": 2, "VNG": 1, "LINEAR": 0}   # (dcraw_emu's -q numbers)
RT_DEMOSAIC = ("amaze", "rcd", "dcb", "lmmse", "igv", "ahd", "vng4", "fast")
JPEG_QUALITY = 90
PNG_LEVEL = 6
FBDD_LEVELS = ("off", "light", "full")

# RawTherapee's built-in profiles (partial profiles: what they don't set
# stays at RawTherapee's neutral defaults).
PROFILE_HEAD = """[Version]
AppVersion=5.10
Version=349

[White Balance]
Enabled=true
Setting=Camera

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


def develop_libraw(path, fbdd="off", median=0, demosaic="AHD", auto_bright=True):
    """The raw file's image through rawpy: 8-bit sRGB, height x width x 3."""
    import rawpy
    modes = {"off": rawpy.FBDDNoiseReductionMode.Off, "light": rawpy.FBDDNoiseReductionMode.Light,
             "full": rawpy.FBDDNoiseReductionMode.Full}
    with rawpy.imread(path) as raw:
        return raw.postprocess(use_camera_wb=True,
                               demosaic_algorithm=getattr(rawpy.DemosaicAlgorithm, demosaic),
                               no_auto_bright=not auto_bright,
                               fbdd_noise_reduction=modes[fbdd],
                               median_filter_passes=median,
                               output_color=rawpy.ColorSpace.sRGB,
                               output_bps=8)


def develop_dcraw_emu(path, exe, wavelet, fbdd="off", median=0, demosaic="AHD", auto_bright=True):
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
    parser.add_argument("--no-auto-bright", action="store_true")
    parser.add_argument("--dcraw-emu", default=None)
    parser.add_argument("--rawtherapee", default=None)
    parser.add_argument("--png-only", action="store_true")
    args = parser.parse_args()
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
        if args.no_auto_bright:
            print("(RawTherapee doesn't auto-brighten: --no-auto-bright changes nothing)")
        if args.profile in PROFILES:
            handle, profile_file = tempfile.mkstemp(suffix=".pp3")
            with os.fdopen(handle, "w") as f:
                f.write(PROFILES[args.profile] % {"demosaic": demosaic})
            profile = profile_file
        elif os.path.isfile(args.profile):
            if args.demosaic:
                parser.error("--demosaic works with the built-in profiles; a .pp3 of your own sets its own")
            profile = args.profile
        else:
            parser.error("--profile: neutral, chroma, nr or a .pp3 file")
        develop = lambda p: develop_rawtherapee(p, exe, profile)     # noqa: E731
    else:
        demosaic = (args.demosaic or "AHD").upper()
        if demosaic not in LIBRAW_DEMOSAIC:
            parser.error("--demosaic with LibRaw: " + ", ".join(LIBRAW_DEMOSAIC))
    if args.tool == "dcraw_emu":
        exe = args.dcraw_emu or shutil.which("dcraw_emu")
        if not exe:
            parser.error("dcraw_emu not found: put LibRaw's bin folder on the PATH, or give --dcraw-emu PATH")
        develop = lambda p: develop_dcraw_emu(p, exe, args.wavelet, args.fbdd, args.median, demosaic, not args.no_auto_bright)   # noqa: E731
    elif args.tool == "libraw":
        if args.wavelet:
            parser.error("--wavelet needs --tool dcraw_emu (rawpy's wavelet noise reduction crashes)")
        develop = lambda p: develop_libraw(p, args.fbdd, args.median, demosaic, not args.no_auto_bright)   # noqa: E731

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
            except RuntimeError as e:
                print("%s: not converted: %s" % (name, e))
                continue
            image = Image.fromarray(np.ascontiguousarray(rgb), "RGB")
            image.save(png, compress_level=9)
            if oxipng is not None:
                oxipng.optimize(png, level=PNG_LEVEL, strip=oxipng.StripChunks.safe())
            if not args.png_only:
                image.save(jpg, quality=JPEG_QUALITY, subsampling=2, optimize=True)
            print("%s: %d x %d, png %.1f MB%s, %.0f s" % (name, image.width, image.height, os.path.getsize(png) / 1e6,
                  "" if args.png_only else ", jpg %.1f MB" % (os.path.getsize(jpg) / 1e6), time.time() - t0), flush=True)
    finally:
        if profile_file:
            os.remove(profile_file)


if __name__ == "__main__":
    main()
