"""Size against quality for a folder that combination_folder.py has run: for
each smoothing (each results folder of the folder: the plain one and each
--smooth one) and quantization, the files' total ratio (one method's, LS-A
by default) beside how far the decoded images are from the originals:

    python test/quality_folder.py folder [options]

    --results DIR    where the results folders are (default: the current folder)
    --method M       the method whose sizes are shown (default LS-A)
    --tag TEXT       as combination_folder.py's --tag, if its runs had one
    --reference DIR  compare with the images of the same names in DIR instead
                     (for a folder of images made from the originals, such as
                     a denoised set: e.g. Raw/libraw_nr against Raw)

The results folders are found by name, as combination_folder.py names them:
results_folder_<folder>_<machine>[_smooth-...][_<tag>]. Their quantizations
are the ones measured.

Every method decodes to the same image (combination_folder's check), so the
quality comes without coding anything: each image is smoothed and quantized
as the writer's Apply does and rebuilt at full size as the reader rebuilds it
(GenericCoder.apply's preview, which is the decoded image), then compared
with the original, unsmoothed. The errors, as PSNR in dB (higher is better;
from the mean squared error over all the images' pixels, so a large image
counts for more):

    RGB      red, green and blue together
    G        green, which carries most of the detail
    colour   G - R and G - B (the colour differences), together

Each image's errors are kept in its results folder (quality_<image>.csv), so
a second run only measures what's new. The table is printed and saved, with a
CSV of every image's numbers, as quality_<folder>_<machine>.txt and .csv in
the current folder.
"""
import argparse
import contextlib
import csv as csvlib
import io
import math
import os
import re
import socket
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import viewer_support as vs              # noqa: E402
import generic_writer as gw              # noqa: E402
import combination_folder as cf          # noqa: E402
import results_table as rt               # noqa: E402

FIELDS = ("sq_rgb", "sq_g", "sq_colour", "n")   # sums of squared errors, and the pixels


def smoothing_of(name, base):
    """The --smooth setting a results folder's name says (none for the plain
    one), or None if it isn't one of the folder's."""
    if name == base:
        return "none"
    m = re.fullmatch(re.escape(base) + r"_smooth-([0-9.]+-[0-9.]+-[0-9.]+)", name)
    return m.group(1).replace("-", ",").replace(".", ":") if m else None


def errors(image, smooth, quants, reference=None):
    """{quant: {sq_rgb, sq_g, sq_colour, n}} for one image at one smoothing,
    against the image itself, or reference (an image of the same size)."""
    rgb = vs.read_image(image)
    coder = gw.GenericCoder(rgb, os.path.getsize(image))
    coder.smooth_bilateral, coder.smooth_anisotropic = (list(x) for x in rt.parse_smooth(smooth))
    original = (vs.read_image(reference) if reference else rgb).astype(np.int64)
    if original.shape != rgb.shape:
        raise SystemExit("%s and %s aren't the same size" % (image, reference))
    out = {}
    for q in quants:
        coder.pixel_shift, coder.pixel_quant = (int(x) for x in q.split("/"))
        with contextlib.redirect_stdout(io.StringIO()):
            back = coder.apply().astype(np.int64)
        e = back - original
        eg = e[..., 1]
        # The colour differences' errors: (G - R) and (G - B), back less original.
        er, eb = eg - e[..., 0], eg - e[..., 2]
        out[q] = {"sq_rgb": int((e * e).sum()), "sq_g": int((eg * eg).sum()),
                  "sq_colour": int((er * er).sum() + (eb * eb).sum()), "n": int(eg.size)}
    return out


def psnr(sq, count):
    """PSNR (dB) from a sum of squared errors over count values (inf: none)."""
    return float("inf") if sq == 0 else 10 * math.log10(255.0 * 255.0 * count / sq)


def main():
    parser = argparse.ArgumentParser(description="Size against quality for a folder combination_folder.py has run (see the top of this file).")
    parser.add_argument("folder")
    parser.add_argument("--results", default=".")
    parser.add_argument("--method", default="LS-A")
    parser.add_argument("--tag", default="")
    parser.add_argument("--reference", default=None)
    args = parser.parse_args()
    reference = os.path.abspath(args.reference) if args.reference else None
    folder = os.path.abspath(args.folder)
    machine = socket.gethostname().split(".")[0]
    name = os.path.basename(folder.rstrip("\\/"))
    base = "results_folder_%s_%s" % (name, machine)

    found = cf.images_in(folder)
    paths = {cf.table_stem(p): p for s in found for p in found[s].values()}
    sets = []   # (smoothing, results folder)
    for d in sorted(os.listdir(args.results)):
        stem = d[:-len("_" + args.tag)] if args.tag and d.endswith("_" + args.tag) else (None if args.tag else d)
        s = smoothing_of(stem, base) if stem else None
        if s is not None and os.path.isdir(os.path.join(args.results, d)):
            sets.append((s, os.path.join(args.results, d)))
    if not sets:
        sys.exit("No results folders %s* in %s" % (base, os.path.abspath(args.results)))
    sets.sort(key=lambda t: (t[0] != "none", t[0]))

    table = []    # (smoothing, quant, bytes, raw, sums)
    per_image = []
    for smooth, out in sets:
        rows = cf.read_rows(out, set(paths))
        quants = []
        for _, _, r in rows:
            if r["quant"] not in quants:
                quants.append(r["quant"])
        print("%s: %s, %d quantizations" % (os.path.basename(out), smooth, len(quants)), flush=True)
        totals = {q: {"bytes": 0, "raw": 0, **{f: 0 for f in FIELDS}} for q in quants}
        for stem in sorted({r[0] + "_" + r[1] for r in rows}):
            table_name = "combinations_" + stem
            image = paths[table_name]
            sizes = {r["quant"]: (r["bytes"], r["raw"]) for s_, k, r in rows
                     if s_ + "_" + k == stem and "%s-%s" % (r["delta"], r["coding"]) == args.method and r["bands"] == 1}
            if not sizes:
                continue
            # This image's errors: kept, or measured now.
            ref_image = os.path.join(reference, os.path.basename(image)) if reference else None
            if ref_image and not os.path.exists(ref_image):
                print("  %s: no %s: left out" % (os.path.basename(image), ref_image))
                continue
            cache = os.path.join(out, "quality_%s%s.csv" % (stem, "_vs_" + os.path.basename(reference.rstrip("\\/")) if reference else ""))
            have = {}
            if os.path.exists(cache):
                with open(cache, newline="", encoding="utf-8") as f:
                    for r in csvlib.DictReader(f):
                        have[r["quant"]] = {k: int(r[k]) for k in FIELDS}
            missing = [q for q in sizes if q not in have]
            if missing:
                print("  %s: measuring %s ..." % (os.path.basename(image), ", ".join(missing)), flush=True)
                have.update(errors(image, smooth, missing, ref_image))
                with open(cache, "w", newline="", encoding="utf-8") as f:
                    w = csvlib.writer(f)
                    w.writerow(("quant",) + FIELDS)
                    for q in sorted(have):
                        w.writerow([q] + [have[q][k] for k in FIELDS])
            for q, (nbytes, raw) in sizes.items():
                t = totals[q]
                t["bytes"] += nbytes
                t["raw"] += raw
                for k in FIELDS:
                    t[k] += have[q][k]
                e = have[q]
                per_image.append([smooth, q, os.path.basename(image), nbytes, "%.6f" % (nbytes / raw),
                                  "%.3f" % psnr(e["sq_rgb"], 3 * e["n"]), "%.3f" % psnr(e["sq_g"], e["n"]), "%.3f" % psnr(e["sq_colour"], 2 * e["n"])])
        for q in quants:
            if totals[q]["raw"]:
                table.append((smooth, q, totals[q]))

    # ---- The table ----
    lines = ["%s: %s files' total ratio (bytes / raw bytes, 1 band) against the decoded images' error from %s"
             % (folder, args.method, "the images of the same names in " + reference if reference else "the originals"),
             "PSNR in dB (higher is better; inf: exact), over all the images' pixels: RGB, G, colour (G-R and G-B)", ""]
    head = "%-12s %-5s %8s %8s %8s %8s" % ("smoothing", "quant", "ratio", "RGB", "G", "colour")
    lines.append(head)
    last = None
    for smooth, q, t in table:
        if last is not None and smooth != last:
            lines.append("")
        last = smooth
        lines.append("%-12s %-5s %8s %8.2f %8.2f %8.2f" % (smooth, q, ("%.4f" % (t["bytes"] / t["raw"]))[1:],
                     psnr(t["sq_rgb"], 3 * t["n"]), psnr(t["sq_g"], t["n"]), psnr(t["sq_colour"], 2 * t["n"])))
    lines.append("")
    lines.append("By size: every smoothing and quantization, smallest first")
    lines.append(head)
    for smooth, q, t in sorted(table, key=lambda x: x[2]["bytes"] / x[2]["raw"]):
        lines.append("%-12s %-5s %8s %8.2f %8.2f %8.2f" % (smooth, q, ("%.4f" % (t["bytes"] / t["raw"]))[1:],
                     psnr(t["sq_rgb"], 3 * t["n"]), psnr(t["sq_g"], t["n"]), psnr(t["sq_colour"], 2 * t["n"])))
    stem = ("quality_%s_%s" % (name, machine) + ("_" + args.tag if args.tag else "")
            + ("_vs_" + os.path.basename(reference.rstrip("\\/")) if reference else ""))
    with open(stem + ".txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(stem + ".csv", "w", encoding="utf-8") as f:
        f.write("smoothing,quant,image,bytes,ratio,psnr_rgb,psnr_g,psnr_colour\n")
        for r in per_image:
            f.write(",".join('"%s"' % x if isinstance(x, str) and "," in x else str(x) for x in r) + "\n")
    print()
    print("\n".join(lines))
    print("Saved %s.txt and %s.csv in %s" % (stem, stem, os.getcwd()))


if __name__ == "__main__":
    main()
