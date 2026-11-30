"""Score arrow pairing + the decision policy (arrows.pair / arrows.decide) on signs labelled
in sign-sim's fixture format, with a simulated Gemma read.

  python tools/arrow_pairing_eval.py data/arrows_dev/b0* --gemma diag-straight
  python tools/arrow_pairing_eval.py tests/fixtures/arrows --arrows labels --ocr labels

Gemma is simulated from the labelled entries (`--gemma`):
  truth          Gemma right everywhere (checks the classifier doesn't break right answers)
  diag-straight  Gemma's known failure: diagonals read as one of their parts
                 (up-left -> left, down-right -> right; real SiGNgapore2D: 0/64 diagonals)
  scrambled      every arrow wrong (how much the classifier can repair)
Entries whose labelled arrow is "none" stay "none".

Per entry, the final arrow is "right", "unclear" (UNCLEAR, cheap: seen again closer) or
"wrong" (costly: would be spoken), by the size of the arrow that serves it, next to Gemma's
own; pairing itself is scored against the label's arrow -> entries links (right arrow, wrong
arrow, none paired). --arrows labels uses the labelled arrow boxes (pairing alone),
--arrows found runs the finder; --ocr as in arrow_finder_eval.py.
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import arrows  # noqa: E402
from arrow_finder_eval import BINS, label_files, size_bin  # noqa: E402

STRAIGHT = {"up-left": "left", "up-right": "right", "down-left": "left", "down-right": "right"}
WRONG = {"left": "right", "right": "left", "up": "down", "down": "up", "up-left": "down-right",
         "up-right": "down-left", "down-left": "up-right", "down-right": "up-left"}


def gemma(entries, mode):
    out = []
    for e in entries:
        a = e.get("arrow", "none")
        if a != "none" and mode == "diag-straight":
            a = STRAIGHT.get(a, a)
        elif a != "none" and mode == "scrambled":
            a = WRONG[a]
        out.append(dict(e, arrow=a))
    return out


def outcome(arrow, truth):
    if arrow == truth:
        return "right"
    return "unclear" if arrow == arrows.UNCLEAR else "wrong"


def evaluate(files, clf, ocr="rapid", which="found", mode="diag-straight", unsure="gemma",
             override_none=False, agree_deg=arrows.AGREE_DEG, detector=None):
    engine = None
    if ocr == "rapid":
        from signfilter import ocr_engine, ocr_lines
        engine = ocr_engine()
    rows = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            lab = json.load(fh)
        img = cv2.imread(os.path.join(os.path.dirname(f), lab["image"]))
        lines = (ocr_lines(engine, img) if ocr == "rapid"
                 else [(t["text"], 1.0, t["box"], []) for t in lab.get("text_lines", [])])
        if which == "labels":
            found = [arrows.Arrow(tuple(a["box"]), arrows.ARROW, a["direction"], 1.0, 0.0, "label")
                     for a in lab["arrows"]]
        else:
            found = arrows.find(img, lines, clf, detector=detector)
        truth = lab["entries"]
        read = gemma(truth, mode)
        pairs = arrows.pair(read, lines, found, arrows.layout(img, lines, found))
        final = [arrows.decide(e, p, unsure, override_none, agree_deg) for e, p in zip(read, pairs)]
        serving = {i: a for a in lab["arrows"] for i in a["entries"]}
        for i, (t, r, p, d) in enumerate(zip(truth, read, pairs, final)):
            g = serving.get(i)
            size = max(g["box"][2] - g["box"][0], g["box"][3] - g["box"][1]) if g else None
            if g is None:
                paired = "no arrow (ok)" if p.arrow is None else "no arrow, paired"
            elif p.arrow is None:
                paired = "not paired"
            else:
                iou, contain = arrows._iou_contain(g["box"], p.arrow.box)
                paired = "right arrow" if iou >= 0.3 or contain >= 0.8 else "wrong arrow"
            rows.append(dict(sign=lab["id"], file=f, entry=t["text"], src=t.get("from", "text"),
                             truth=t.get("arrow", "none"), gemma=r["arrow"], final=d["arrow"],
                             source=d["arrow_source"], rule=p.rule, paired=paired, size=size,
                             gemma_outcome=outcome(r["arrow"], t.get("arrow", "none")),
                             outcome=outcome(d["arrow"], t.get("arrow", "none"))))
    return rows


def report(rows):
    out = []
    def table(title, key):
        by = defaultdict(Counter)
        for r in rows:
            by[key(r)][r["gemma_outcome"] + "/g"] += 1
            by[key(r)][r["outcome"]] += 1
        out.append(f"{title:>14} {'entries':>8} | {'Gemma right':>11} {'wrong':>6} | "
                   f"{'right':>6} {'unclear':>7} {'wrong':>6}")
        for k in sorted(by, key=str):
            c = by[k]
            n = c["right/g"] + c["wrong/g"] + c["unclear/g"]
            out.append(f"{str(k):>14} {n:>8} | {c['right/g']:>11} {c['wrong/g']:>6} | "
                       f"{c['right']:>6} {c['unclear']:>7} {c['wrong']:>6}")
        out.append("")
    order = {name: i for i, (_, _, name) in enumerate(BINS)}
    table("arrow size", lambda r: f"{order[size_bin(r['size'])]}:{size_bin(r['size'])}" if r["size"] else "9:none")
    table("entry from", lambda r: r["src"])
    pc = Counter(r["paired"] for r in rows)
    out.append("pairing: " + "   ".join(f"{k} {v}" for k, v in pc.most_common()))
    sc = Counter(r["source"] for r in rows)
    out.append("source:  " + "   ".join(f"{k} {v}" for k, v in sc.most_common()))
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--model", default=arrows.default_model_path())
    ap.add_argument("--ocr", choices=["rapid", "labels"], default="rapid")
    ap.add_argument("--arrows", choices=["found", "labels"], default="found")
    ap.add_argument("--gemma", choices=["truth", "diag-straight", "scrambled"], default="diag-straight")
    ap.add_argument("--unsure", choices=arrows.UNSURE_POLICIES, default="gemma")
    ap.add_argument("--override-none", action="store_true")
    ap.add_argument("--detector", help="finder v2: sign-sim arrow detector .onnx ('auto': see arrows.py)")
    ap.add_argument("--agree-deg", type=float, default=arrows.AGREE_DEG,
                    help="classifier replaces Gemma only within this angle; -1 = always (spec as written)")
    ap.add_argument("--out")
    ap.add_argument("--show", type=int, default=0, help="print this many final-wrong entries")
    a = ap.parse_args(argv)
    clf = arrows.ArrowClassifier(a.model) if a.arrows == "found" else None
    agree = None if a.agree_deg < 0 else a.agree_deg
    det = None
    if a.detector:
        det = arrows.ArrowDetector(arrows.default_detector_path() if a.detector == "auto" else a.detector)
    rows = evaluate(label_files(a.paths), clf, a.ocr, a.arrows, a.gemma, a.unsure, a.override_none, agree, det)
    print(f"OCR {a.ocr}, arrows {a.arrows}, Gemma {a.gemma}, unsure -> {a.unsure}, "
          f"override none {a.override_none}, agree within {agree}\n")
    print(report(rows))
    for r in [r for r in rows if r["outcome"] == "wrong"][:a.show]:
        print(f"  {r['sign']:<20} {r['entry'][:28]:<28} truth {r['truth']:<10} gemma {r['gemma']:<10} "
              f"final {r['final']:<10} {r['source']:<12} {r['rule']} {r['paired']}")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
