"""combination_table.py for every PNG and JPEG in a folder, then a summary
across them: each image's PNG against its JPEG (made from the same raw file,
as raw_convert.py makes them: the same name), and the totals over the folder.

    python test/combination_folder.py folder [options]

The options are combination_table.py's, with other defaults for large
images, and three more:

    --versions LIST  native, java, python      (default native)
    --quants LIST    color/pixel pairs         (default 0/0,1/1,2/2,3/4,4/5,2/0,4/0,0/2,0/4:
                                                the pairs, then Color Resolution alone, then Pixel Resolution alone)
    --bands LIST     band counts               (default 1,8,32)
    --deltas LIST    LS, Avg                   (default LS,Avg)
    --codings LIST   codings, in column order  (default A,T,H,N)
    --runs N         timed runs per setting    (default 0: ratios only, each setting coded and decoded once)
    --heap SIZE      the Java's heap           (default 8g; a 33 megapixel image needs several GB)
    --out DIR        where the tables go       (default results_folder_<folder>_<machine> in the current folder)
    --again          redo images already done  (by default an image with its table in --out is skipped,
                                                so a stopped run can be started again)
    --jdk DIR, --tag TEXT, --smooth SPEC, --native DIR, --java DIR as combination_table.py
                     (with --smooth, the default --out ends in it too, e.g. ..._smooth-0-2-2.1)

Each image's table and CSV go in --out as combinations_<name>_<ext>.txt and
.csv. Then, from those CSVs (every image in --out, done now or before), the
summary, summary.txt and summary.csv:

  - JPEG against PNG: for each image with both, at the fewest bands, how
    much bigger (+) or smaller (-) the file from the JPEG is than the file
    from the PNG, each quantization and combination; then over all pairs.
  - The totals: all the PNGs' bytes over all their raw bytes, the same for
    the JPEGs, each quantization, number of bands and combination (as one
    combination table for the whole folder; an image too small for that
    many bands counted at its most, as Save codes it).
  - Against LS-A: each combination's total size against LS-A's, each
    quantization, at the fewest bands.
  - The bands' cost: each total against the same combination's at 1 band.
  - The best combination for each image, each quantization, at the fewest bands.
  - With timing (--runs 1 or more), the times: each version's encoding and
    decoding in ms per megapixel of the image as read, over all the images,
    each quantization, number of bands and combination.
  - Any image whose check wasn't "ok".

Images: *.png, *.jpg and *.jpeg (any case). An image without a partner is
coded and in the totals, but not in JPEG against PNG.
"""
import argparse
import csv as csvlib
import os
import socket
import sys
import time

import combination_table as ct


def images_in(folder):
    """{stem: {"png": path, "jpg": path}} for the folder's PNGs and JPEGs."""
    found = {}
    for name in sorted(os.listdir(folder)):
        stem, ext = os.path.splitext(name)
        kind = {".png": "png", ".jpg": "jpg", ".jpeg": "jpg"}.get(ext.lower())
        if kind and os.path.isfile(os.path.join(folder, name)):
            found.setdefault(stem, {})[kind] = os.path.join(folder, name)
    return found


def table_stem(path):
    """The per-image table's name: combinations_<name>_<ext>."""
    name, ext = os.path.splitext(os.path.basename(path))
    return "combinations_%s_%s" % (name, ext[1:].lower())


def covers(csv_path, image, args):
    """Whether a per-image table made before has every quantization, method
    and band count asked for now (so the image needn't be run again). A band
    count the image hasn't room for at a quantization (64 rows a band, as
    Save allows) counts as its largest, as combination_table.py runs it."""
    from PIL import Image
    import delta_mapper as dm
    import generic_writer as gw
    import simple_writer2 as sw2
    have = set()
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csvlib.DictReader(f):
            have.add((row["quant"], "%s-%s" % (row["delta"], row["coding"]), int(row["bands"])))
    with Image.open(image) as im:
        xdim, ydim = im.size
    for q in args.quants:
        h = dm.get_quantized_size(xdim, ydim, int(q.split("/")[1]))[1]
        most = max(1, min(gw.MAX_BANDS, h // sw2.BAND_MIN_ROWS))
        for b in args.bands:
            for m in args.methods:
                if (q, m, min(b, most)) not in have:
                    return False
    return True


def read_rows(out, stems=None):
    """The per-image CSVs in out (those of stems, if given): [(stem, kind,
    row dict)]."""
    rows = []
    for name in sorted(os.listdir(out)):
        if not (name.startswith("combinations_") and name.endswith(".csv")):
            continue
        if stems is not None and name[:-4] not in stems:
            continue
        with open(os.path.join(out, name), newline="", encoding="utf-8") as f:
            for row in csvlib.DictReader(f):
                stem, ext = os.path.splitext(row["image"])
                kind = "jpg" if ext.lower() in (".jpg", ".jpeg") else "png"
                row["bytes"] = int(row["bytes"])
                row["bands"] = int(row["bands"])
                row["raw"] = int(row["raw"]) if row.get("raw") else round(row["bytes"] / float(row["ratio"]))   # (older tables: from the ratio)
                rows.append((stem, kind, row))
    return rows


def summary(rows, quants, methods, bands, heading, smoothed=False):
    """The summary's lines and CSV lines from the per-image rows (smoothed:
    the tables were made with --smooth)."""
    # Each image's raw size: 3 bytes a pixel of the image as read (the same
    # at every quantization: the ratios are all over it).
    raw = {}
    for stem, kind, r in rows:
        raw[(stem, kind)] = r["raw"]
    size = {}   # (stem, kind, quant, method, bands) -> bytes
    check = {}
    for stem, kind, r in rows:
        m = "%s-%s" % (r["delta"], r["coding"])
        size[(stem, kind, r["quant"], m, r["bands"])] = r["bytes"]
        if r.get("check", "ok") != "ok":
            check.setdefault((stem, kind), set()).add("%s %d band%s: %s" % (r["quant"], r["bands"], "" if r["bands"] == 1 else "s", r["check"]))
    images = sorted({(s, k) for s, k, _ in rows})
    stems = sorted({s for s, _ in images})
    pairs = [s for s in stems if (s, "png") in raw and (s, "jpg") in raw]
    quants = [q for q in quants if any(k[2] == q for k in size)] + sorted({k[2] for k in size} - set(quants))
    methods = [m for m in methods if any(k[3] == m for k in size)] + sorted({k[3] for k in size} - set(methods))
    bands = sorted(set(bands))   # (as asked for: an image too small for as many has its most)
    first = bands[0]
    width = 8
    # An image too small for n bands at a quantization has its most instead
    # (as Save: at least BAND_MIN_ROWS rows a band).
    have = {}
    for (s, k, q, m, n) in size:
        have.setdefault((s, k, q, m), []).append(n)

    def at(s, kind, q, m, n):
        got = [b for b in have.get((s, kind, q, m), []) if b <= n]
        return size[(s, kind, q, m, max(got))] if got else None

    lines = list(heading)
    lines.append("%d images (%d PNG, %d JPEG; %d pairs):" % (len(images), sum(k == "png" for _, k in images), sum(k == "jpg" for _, k in images), len(pairs)))
    for s in stems:
        kinds = [k for k in ("png", "jpg") if (s, k) in raw]
        px = raw[(s, kinds[0])] // 3
        lines.append("  %-20s %-8s %5.1f megapixels" % (s, "+".join(kinds), px / 1e6))
    lines.append("")
    out_csv = ["section,quant,bands,method,image,value"]
    heads = "".join("%*s" % (width, m) for m in methods)

    def total(kind, q, m, n, among=None):
        sel = [s for s in stems if (s, kind) in raw and (among is None or s in among)]
        sizes = [at(s, kind, q, m, n) for s in sel]
        if not sel or any(v is None for v in sizes):
            return None
        return sum(sizes) / float(sum(raw[(s, kind)] for s in sel))

    # ---- JPEG against PNG ----
    if pairs:
        lines.append("JPEG against PNG: the file from the JPEG against the file from the PNG, %d band%s (%%)" % (first, "" if first == 1 else "s"))
        lines.append("%-20s %-5s %s" % ("image", "quant", heads))
        for q in quants:
            for s in pairs:
                cells = []
                for m in methods:
                    a, b = at(s, "png", q, m, first), at(s, "jpg", q, m, first)
                    if a and b:
                        cells.append("%+*.1f" % (width, 100.0 * (b - a) / a))
                        out_csv.append("jpg_vs_png,%s,%d,%s,%s,%.4f" % (q, first, m, s, 100.0 * (b - a) / a))
                    else:
                        cells.append("%*s" % (width, "-"))
                lines.append("%-20s %-5s %s" % (s, q, "".join(cells)))
            cells = []
            for m in methods:
                a, b = total("png", q, m, first, pairs), total("jpg", q, m, first, pairs)
                cells.append("%+*.1f" % (width, 100.0 * (b - a) / a) if a and b else "%*s" % (width, "-"))
                if a and b:
                    out_csv.append("jpg_vs_png,%s,%d,%s,ALL,%.4f" % (q, first, m, 100.0 * (b - a) / a))
            lines.append("%-20s %-5s %s" % ("all pairs", q, "".join(cells)))
            lines.append("")

    # ---- The totals ----
    for kind, title in (("png", "PNG"), ("jpg", "JPEG")):
        if not any(k == kind for _, k in images):
            continue
        lines.append("All the %ss: total ratio (bytes / raw bytes)" % title)
        lines.append("%-5s %5s %s" % ("quant", "bands", heads))
        for q in quants:
            for n in bands:
                vals = [total(kind, q, m, n) for m in methods]
                if all(v is None for v in vals):
                    continue
                lines.append("%-5s %5d %s" % (q, n, "".join("%*s" % (width, ("%.4f" % v)[1:] if v is not None and v < 1 else ("%.4f" % v if v is not None else "-")) for v in vals)))
                for m, v in zip(methods, vals):
                    if v is not None:
                        out_csv.append("total_%s,%s,%d,%s,ALL,%.6f" % (kind, q, n, m, v))
            lines.append("")

    # ---- Against LS-A ----
    if "LS-A" in methods:
        for kind, title in (("png", "PNG"), ("jpg", "JPEG")):
            if not any(k == kind for _, k in images):
                continue
            lines.append("All the %ss against LS-A, %d band%s (%%)" % (title, first, "" if first == 1 else "s"))
            lines.append("%-5s %5s %s" % ("quant", "", heads))
            for q in quants:
                base = total(kind, q, "LS-A", first)
                if base is None:
                    continue
                cells = []
                for m in methods:
                    v = total(kind, q, m, first)
                    cells.append("%+*.1f" % (width, 100.0 * (v - base) / base) if v is not None else "%*s" % (width, "-"))
                    if v is not None:
                        out_csv.append("vs_LS-A_%s,%s,%d,%s,ALL,%.4f" % (kind, q, first, m, 100.0 * (v - base) / base))
                lines.append("%-5s %5s %s" % (q, "", "".join(cells)))
            lines.append("")

    # ---- The bands' cost ----
    if len(bands) > 1:
        for kind, title in (("png", "PNG"), ("jpg", "JPEG")):
            if not any(k == kind for _, k in images):
                continue
            lines.append("All the %ss: each number of bands against %d (%%)" % (title, first))
            lines.append("%-5s %5s %s" % ("quant", "bands", heads))
            for q in quants:
                for n in bands[1:]:
                    cells, any_value = [], False
                    for m in methods:
                        a, b = total(kind, q, m, first), total(kind, q, m, n)
                        if a and b:
                            any_value = True
                            cells.append("%+*.2f" % (width, 100.0 * (b - a) / a))
                            out_csv.append("bands_%s,%s,%d,%s,ALL,%.4f" % (kind, q, n, m, 100.0 * (b - a) / a))
                        else:
                            cells.append("%*s" % (width, "-"))
                    if any_value:
                        lines.append("%-5s %5d %s" % (q, n, "".join(cells)))
            lines.append("")

    # ---- The best combination for each image ----
    lines.append("The best combination for each image, %d band%s" % (first, "" if first == 1 else "s"))
    lines.append("%-24s %s" % ("image", "".join("%*s" % (width, q) for q in quants)))
    for s, k in images:
        cells = []
        for q in quants:
            got = [(at(s, k, q, m, first), m) for m in methods if at(s, k, q, m, first) is not None]
            cells.append("%*s" % (width, min(got)[1] if got else "-"))
            if got:
                out_csv.append("best,%s,%d,%s,%s.%s,%d" % (q, first, min(got)[1], s, k, min(got)[0]))
        lines.append("%-24s %s" % ("%s.%s" % (s, k), "".join(cells)))
    lines.append("")

    # ---- Times ----
    # ms per megapixel of the image as read (the same divisor at every
    # quantization, as the ratios), over every image with times.
    versions = []
    for _, _, r in rows:
        for key in r:
            if key.startswith("encode_ms_") and key[10:] not in versions:
                versions.append(key[10:])
    for v in versions:
        ms = {}
        for stem, kind, r in rows:
            e, d = r.get("encode_ms_" + v), r.get("decode_ms_" + v)
            if not e or not d or float(e) <= 0:
                continue   # (not run, or ratios only)
            key = (r["quant"], "%s-%s" % (r["delta"], r["coding"]), r["bands"])
            t = ms.setdefault(key, [0.0, 0.0, 0.0])
            t[0] += float(e); t[1] += float(d); t[2] += raw[(stem, kind)] / 3e6
        if not ms:
            continue
        timed = len({(s, k) for s, k, r in rows if float(r.get("encode_ms_" + v) or 0) > 0})
        for i, what in ((0, "encoding"), (1, "decoding")):
            lines.append("%s %s: ms per megapixel, %d images" % (v.capitalize(), what, timed))
            lines.append("%-5s %5s %s" % ("quant", "bands", heads))
            for q in quants:
                for n in sorted({k[2] for k in ms if k[0] == q}):
                    cells = []
                    for m in methods:
                        t = ms.get((q, m, n))
                        cells.append("%*.1f" % (width, t[i] / t[2]) if t else "%*s" % (width, "-"))
                        if t:
                            out_csv.append("%s_ms_per_mp_%s,%s,%d,%s,ALL,%.3f" % (what[:6], v, q, n, m, t[i] / t[2]))
                    lines.append("%-5s %5d %s" % (q, n, "".join(cells)))
                lines.append("")

    # ---- Checks ----
    if check:
        lines.append("Checks not ok:")
        for (s, k), problems in sorted(check.items()):
            lines.append("  %s.%s: %s" % (s, k, "; ".join(sorted(problems))))
    else:
        lines.append("Checks: every image ok (each combination decoded to the same image; at 0/0, the original%s)."
                     % (", smoothed" if smoothed else ""))
    return lines, out_csv


def main():
    parser = argparse.ArgumentParser(description="combination_table.py for every PNG and JPEG in a folder, and a summary (see the top of this file).")
    parser.add_argument("folder")
    ct.add_options(parser)
    parser.set_defaults(quants="0/0,1/1,2/2,3/4,4/5,2/0,4/0,0/2,0/4", bands="1,8,32", runs=0)
    parser.add_argument("--heap", default="8g")
    parser.add_argument("--out", default=None)
    parser.add_argument("--again", action="store_true")
    args = parser.parse_args()
    ct.check_options(parser, args)
    folder = os.path.abspath(args.folder)
    if not os.path.isdir(folder):
        sys.exit("No folder " + folder)
    machine = socket.gethostname().split(".")[0]
    out = os.path.abspath(args.out or "results_folder_%s_%s%s%s" % (os.path.basename(folder.rstrip("\\/")), machine, ct.smooth_suffix(args),
                                                                   "_" + args.tag if args.tag else ""))
    os.makedirs(out, exist_ok=True)
    if args.heap and "-Xmx" not in os.environ.get("JAVA_OPTS", ""):
        os.environ["JAVA_OPTS"] = (os.environ.get("JAVA_OPTS", "") + " -Xmx" + args.heap).strip()

    found = images_in(folder)
    if not found:
        sys.exit("No PNG or JPEG images in " + folder)
    paths = [found[s][k] for s in sorted(found) for k in ("png", "jpg") if k in found[s]]
    print("%d images in %s; tables to %s" % (len(paths), folder, out))
    for i, path in enumerate(paths, 1):
        stem = table_stem(path)
        done = os.path.join(out, stem + ".csv")
        if not args.again and os.path.exists(done):
            if covers(done, path, args):
                print("[%d/%d] %s: done before" % (i, len(paths), os.path.basename(path)))
                continue
            print("[%d/%d] %s: done before, but without some of the settings asked for now: again" % (i, len(paths), os.path.basename(path)))
        print("[%d/%d] %s ..." % (i, len(paths), os.path.basename(path)), flush=True)
        t0 = time.time()
        try:
            lines, csv, _ = ct.combination(path, args)
        except SystemExit as e:
            print("  left out: %s" % e)
            continue
        ct.save(lines, csv, stem, out)
        print("  %s: %.0f s" % (stem, time.time() - t0), flush=True)

    # (Only the images in the folder now: tables of images since moved out
    # are left out.)
    rows = read_rows(out, {table_stem(p) for p in paths})
    if not rows:
        sys.exit("No tables in " + out)
    heading = ["Folder %s: summary of the combination tables in %s" % (folder, out),
               "Ratios are bytes over the raw image's (3 bytes a pixel): smaller is better.", ""]
    lines, out_csv = summary(rows, args.quants, args.methods, args.bands, heading, ct.rt.smoothing(args))
    with open(os.path.join(out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(out, "summary.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(out_csv) + "\n")
    print()
    print("\n".join(lines))
    print("Saved summary.txt and summary.csv in %s" % out)


if __name__ == "__main__":
    main()
