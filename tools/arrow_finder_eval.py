"""Score the arrow finder (arrows.py) on signs labelled in sign-sim's fixture format.

  python tools/arrow_finder_eval.py tests/fixtures/arrows
  python tools/arrow_finder_eval.py data/arrows_dev --out arrow_dev.json --show 10

Every labelled wayfinding arrow is matched to a found one (greedy, best first): IoU >= 0.3,
or ("inside") the found box lies >= 80% inside the labelled one and is >= 35% of its size.
"inside" is the glyph of a framed arrow (square tile, disc, ring), labelled by its frame: same
place and direction for pairing; counted separately so the strict IoU figure stays visible.
Each labelled arrow is then:
  right    found, confident, right direction
  unsure   found, but no direction was sure enough (cheap: the sign is seen again closer)
  wrong    found, confident, WRONG direction (costly: it would be spoken)
  missed   not found
and every confident arrow matching no labelled arrow is a "false arrow" (costly too: a letter
or an icon's inner arrow given a direction). All by arrow size (longer side, px).

--ocr rapid (default) runs RapidOCR as the app does; --ocr labels uses the labelled text
lines instead (the finder alone, without OCR's errors).
Tune on sign-sim dev signs (data/arrows_dev), not on the test fixtures or SiGNgapore.
"""
import argparse
import glob
import json
import os
import sys
import time
from collections import Counter, defaultdict

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import arrows  # noqa: E402

BINS = [(0, 12, "<12"), (12, 20, "12-20"), (20, 32, "20-32"), (32, 1e9, ">=32")]
OUTCOMES = ("right", "unsure", "wrong", "missed")


def size_bin(size):
    return next(name for lo, hi, name in BINS if lo <= size < hi)


def iou(a, b):
    return arrows._iou_contain(a, b)[0]


def match(gt, found, thr=0.3):
    """{gt index: (found index, "iou" | "inside")}, greedy, IoU matches first."""
    cands = []
    for i, g in enumerate(gt):
        gb = g["box"]
        gs = max(gb[2] - gb[0], gb[3] - gb[1])
        for j, f in enumerate(found):
            v, contain = arrows._iou_contain(gb, f.box)
            fa = (f.box[2] - f.box[0]) * (f.box[3] - f.box[1])
            inside = arrows._iou_contain(gb, f.box)[1] if fa <= (gb[2] - gb[0]) * (gb[3] - gb[1]) else 0
            if v >= thr:
                cands.append((1 + v, i, j, "iou"))
            elif inside >= 0.8 and f.size >= 0.35 * gs:
                cands.append((inside, i, j, "inside"))
    used_g, used_f, out = set(), set(), {}
    for v, i, j, how in sorted(cands, reverse=True):
        if i in used_g or j in used_f:
            continue
        used_g.add(i), used_f.add(j)
        out[i] = (j, how)
    return out


def label_files(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            out += sorted(f for f in glob.glob(os.path.join(p, "**", "*.json"), recursive=True)
                          if os.path.basename(f) != "index.json")
        else:
            out.append(p)
    return out


def evaluate(files, clf, ocr="rapid", detector=None):
    engine = None
    if ocr == "rapid":
        from signfilter import ocr_engine, ocr_lines
        engine = ocr_engine()
    rows, false_arrows, per_sign, ms = [], [], [], []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            lab = json.load(fh)
        img = cv2.imread(os.path.join(os.path.dirname(f), lab["image"]))
        if ocr == "rapid":
            lines = ocr_lines(engine, img)
        else:
            lines = [(t["text"], 1.0, t["box"], []) for t in lab.get("text_lines", [])]
        t0 = time.perf_counter()
        found = arrows.find(img, lines, clf, detector=detector)
        ms.append(1000 * (time.perf_counter() - t0))
        gt = lab.get("arrows", [])
        pairs = match(gt, found)
        sign = Counter()
        for i, g in enumerate(gt):
            size = max(g["box"][2] - g["box"][0], g["box"][3] - g["box"][1])
            j, how = pairs.get(i, (None, None))
            if j is None:
                out, fd = "missed", None
            else:
                fd = found[j]
                out = "unsure" if fd.status == arrows.UNSURE else (
                    "right" if fd.direction == g["direction"] else "wrong")
            sign[out] += 1
            rows.append(dict(sign=lab["id"], file=f, size=size, truth=g["direction"], outcome=out, match=how,
                             found=fd.as_dict() if fd else None, design=g.get("design")))
        matched = {j for j, _ in pairs.values()}
        for j, fd in enumerate(found):
            if j not in matched and fd.status == arrows.ARROW:
                false_arrows.append(dict(sign=lab["id"], file=f, size=fd.size, **fd.as_dict()))
                sign["false"] += 1
        per_sign.append(dict(sign=lab["id"], file=f, **sign))
    return rows, false_arrows, per_sign, ms


def report(rows, false_arrows, ms, n_signs):
    by = defaultdict(Counter)
    for r in rows:
        by[size_bin(r["size"])][r["outcome"]] += 1
    fa = Counter(size_bin(a["size"]) for a in false_arrows)
    lines = [f"{n_signs} signs, {len(rows)} labelled arrows; finder {sorted(ms)[len(ms) // 2]:.0f} ms "
             f"median, {max(ms):.0f} ms max per sign (classifier included, OCR not)", "",
             f"{'size px':>8} {'arrows':>7} " + " ".join(f"{o:>7}" for o in OUTCOMES) + f" {'false':>7}"]
    tot = Counter()
    for _, _, name in BINS:
        c = by[name]
        n = sum(c.values())
        tot.update(c)
        lines.append(f"{name:>8} {n:>7} " + " ".join(f"{c[o]:>7}" for o in OUTCOMES) + f" {fa[name]:>7}")
    n = sum(tot.values())
    lines.append(f"{'all':>8} {n:>7} " + " ".join(f"{tot[o]:>7}" for o in OUTCOMES) + f" {len(false_arrows):>7}")
    if n:
        conf = tot["right"] + tot["wrong"] + len(false_arrows)
        lines += ["", f"found (any status) {1 - tot['missed'] / n:.1%}   right {tot['right'] / n:.1%}   "
                  f"unsure {tot['unsure'] / n:.1%}   wrong {tot['wrong']}   false arrows {len(false_arrows)}   "
                  f"confident precision {tot['right'] / conf:.1%}" if conf else "",
                  f"strict (IoU only): found {sum(r['match'] == 'iou' for r in rows) / n:.1%}; "
                  f"{sum(r['match'] == 'inside' for r in rows)} found as the glyph inside the labelled frame"]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="label files or folders (searched recursively)")
    ap.add_argument("--model", default=arrows.default_model_path())
    ap.add_argument("--ocr", choices=["rapid", "labels"], default="rapid")
    ap.add_argument("--detector", help="finder v2: sign-sim arrow detector .onnx ('auto': see arrows.py)")
    ap.add_argument("--out", help="write every arrow's outcome here (json)")
    ap.add_argument("--show", type=int, default=0, help="print this many non-right cases")
    a = ap.parse_args(argv)
    if not a.model:
        ap.error("no model: pass --model or set SIGN_NAV_ARROW_MODEL")
    clf = arrows.ArrowClassifier(a.model)
    files = label_files(a.paths)
    det = None
    if a.detector:
        det = arrows.ArrowDetector(arrows.default_detector_path() if a.detector == "auto" else a.detector)
    rows, false_arrows, per_sign, ms = evaluate(files, clf, a.ocr, det)
    print(f"model {clf.name}, finder: {det.name if det else 'shape rules'}, OCR: {a.ocr}")
    print(report(rows, false_arrows, ms, len(files)))
    if a.show:
        bad = [r for r in rows if r["outcome"] != "right"][:a.show]
        for r in bad:
            print(f"  {r['sign']:<22} {r['size']:>5.0f}px {r['truth']:<10} {r['outcome']:<7} {r['found']}")
        for fa in false_arrows[:a.show]:
            print(f"  {fa['sign']:<22} {fa['size']:>5.0f}px FALSE {fa['direction']} p={fa['prob']} "
                  f"src={fa['source']} box={fa['box']}")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(dict(rows=rows, false_arrows=false_arrows, per_sign=per_sign, ms=ms), f, indent=1)


if __name__ == "__main__":
    main()
