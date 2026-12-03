"""Real DEV check for the arrow finder: the user's hand-boxed arrows on sign-sim's 22 reference
photos, cropped the way the app crops signs and shrunk to set arrow sizes ("stepping back").

  python tools/dev_photo_arrows.py build \
      --labels ../sign-sim/sign_sim_references/arrows_dev_photos.jsonl \
      --images ../sign-sim/sign_sim_references/dev_photos --out data/dev_photo_arrows
  python tools/dev_photo_arrows.py score data/dev_photo_arrows --detector auto

DEV data (not test): thresholds and the v2 detector may be tuned here. SiGNgapore2D stays the
once-per-version test set.

build: the app's sign detector (Grounding DINO, detector.SignDetector) boxes signs on each full
photo; each box plus rectify.CONTEXT on every side is cropped axis-aligned (the app also
rectifies, left out here so the hand boxes map exactly). A labelled arrow belongs to the
smallest crop holding its centre; arrows in no crop go into one "fallback" crop per photo
(their union plus 2 arrow sizes a side), counted separately. Then every photo's crops are
shrunk together so its median arrow (longer side) is T px, for each T in --sizes, as if the
photo were taken from further away; photos without arrows use the median over all photos.
Nothing is enlarged: "full" is the original resolution.
Writes <out>/<T>/<photo>_s<k>.png + .json in sign-sim's fixture format (arrow_finder_eval.py).

score: tools/arrow_finder_eval.py on each size folder, for each detector threshold in --scores.
"""
import argparse
import json
import os
import statistics
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SIZES = (8, 12, 16, 20, 28, 40)


def load_photo(path):
    from PIL import ImageOps, Image
    if path.suffix.lower() in (".heic", ".heif"):
        import pillow_heif
        pillow_heif.register_heif_opener()
    rgb = np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def longer(b):
    return max(b[2] - b[0], b[3] - b[1])


def expand(box, shape, ctx):
    x1, y1, x2, y2 = box
    m = ctx * (y2 - y1)
    return [max(0, int(x1 - m)), max(0, int(y1 - m)), min(shape[1], int(np.ceil(x2 + m))),
            min(shape[0], int(np.ceil(y2 + m)))]


def inside(pt, box):
    return box[0] <= pt[0] < box[2] and box[1] <= pt[1] < box[3]


def build(a):
    import rectify
    from detector import SignDetector
    recs = [json.loads(l) for l in open(a.labels, encoding="utf-8") if l.strip()]
    by_name = {Path(r["image"]).name: r for r in recs}
    photos = sorted(p for p in Path(a.images).iterdir() if p.name in by_name)
    all_sizes = [longer(x["box"]) for r in recs for x in r["arrows"] if x["arrow"] != "unclear"]
    global_ref = statistics.median(all_sizes)
    det = SignDetector()
    signs = []                    # (photo name, k, crop box, arrows in photo px, ref, how)
    n_unclear = 0
    for p in photos:
        img = load_photo(p)
        arrows_ = [x for x in by_name[p.name]["arrows"] if x["arrow"] != "unclear"]
        n_unclear += len(by_name[p.name]["arrows"]) - len(arrows_)
        ref = statistics.median(longer(x["box"]) for x in arrows_) if arrows_ else global_ref
        crops = [expand(b, img.shape, rectify.CONTEXT) for b, _ in det(img)]
        owned = {i: [] for i in range(len(crops))}
        loose = []
        for x in arrows_:
            c = ((x["box"][0] + x["box"][2]) / 2, (x["box"][1] + x["box"][3]) / 2)
            holders = [i for i, cb in enumerate(crops) if inside(c, cb)]
            if holders:
                i = min(holders, key=lambda i: (crops[i][2] - crops[i][0]) * (crops[i][3] - crops[i][1]))
                owned[i].append(x)
            else:
                loose.append(x)
        for i, cb in enumerate(crops):
            signs.append((p.name, i, cb, owned[i], ref, "dino", img))
        if loose:
            u = [min(x["box"][0] for x in loose), min(x["box"][1] for x in loose),
                 max(x["box"][2] for x in loose), max(x["box"][3] for x in loose)]
            m = 2 * ref
            cb = [max(0, int(u[0] - m)), max(0, int(u[1] - m)), min(img.shape[1], int(u[2] + m)),
                  min(img.shape[0], int(u[3] + m))]
            signs.append((p.name, len(crops), cb, loose, ref, "fallback", img))
        print(f"{p.name}: {len(crops)} sign boxes, {len(arrows_)} arrows, {len(loose)} outside every box")
    summary = dict(photos=len(photos), sign_crops=sum(s[5] == "dino" for s in signs),
                   fallback_crops=sum(s[5] == "fallback" for s in signs),
                   arrows=len(all_sizes), arrows_in_fallback=sum(len(s[3]) for s in signs if s[5] == "fallback"),
                   unclear_left_out=n_unclear, global_median_px=global_ref)
    out = Path(a.out)
    for T in ["full", *a.sizes]:
        d = out / str(T)
        d.mkdir(parents=True, exist_ok=True)
        for name, k, cb, arr, ref, how, img in signs:
            f = 1.0 if T == "full" else T / ref
            if f > 1.0:
                continue                                  # never enlarge
            crop = img[cb[1]:cb[3], cb[0]:cb[2]]
            if f < 1.0:
                crop = cv2.resize(crop, (max(1, round(crop.shape[1] * f)), max(1, round(crop.shape[0] * f))),
                                  interpolation=cv2.INTER_AREA)
            sid = f"{Path(name).stem}_s{k}"
            cv2.imwrite(str(d / f"{sid}.png"), crop)
            lab = dict(id=sid, image=f"{sid}.png",
                       arrows=[dict(box=[round((x["box"][0] - cb[0]) * f, 1), round((x["box"][1] - cb[1]) * f, 1),
                                         round((x["box"][2] - cb[0]) * f, 1), round((x["box"][3] - cb[1]) * f, 1)],
                                    direction=x["arrow"]) for x in arr],
                       text_lines=[], entries=[],
                       source=dict(photo=name, sign=k, crop_box=cb, scale=round(f, 4), crop=how))
            (d / f"{sid}.json").write_text(json.dumps(lab, indent=1), encoding="utf-8")
    (out / "index.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


def build_wide(a):
    """Crops of <root>/full grown around their centre (real photo pixels) until the crop's median
    arrow is T px at the detector's input size (it letterboxes every crop to `--input` px), as on
    big or wide signs. Shrinking (build) cannot do this: the letterbox scales crops back up."""
    root = Path(a.root)
    labs = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((root / "full").glob("*.json"))]
    photos = {}
    all_sizes = [longer(x["box"]) for L in labs for x in L["arrows"]]
    global_ref = statistics.median(all_sizes)
    for T in a.sizes:
        d = root / f"wide{T}"
        d.mkdir(parents=True, exist_ok=True)
        kept = skipped = 0
        for L in labs:
            name, cb = L["source"]["photo"], L["source"]["crop_box"]
            if name not in photos:
                photos[name] = load_photo(Path(a.images) / name)
            img = photos[name]
            ref = statistics.median(longer(x["box"]) for x in L["arrows"]) if L["arrows"] else global_ref
            need = a.input * ref / T                       # crop longer side for T px at input size
            w, h = cb[2] - cb[0], cb[3] - cb[1]
            g = need / max(w, h)
            if g <= 1:
                skipped += 1                               # already that small or smaller
                continue
            nw, nh = min(img.shape[1], w * g), min(img.shape[0], h * g)
            if max(nw, nh) < 0.9 * need:
                skipped += 1                               # the photo isn't big enough
                continue
            cx, cy = (cb[0] + cb[2]) / 2, (cb[1] + cb[3]) / 2
            x0 = int(np.clip(cx - nw / 2, 0, img.shape[1] - nw))
            y0 = int(np.clip(cy - nh / 2, 0, img.shape[0] - nh))
            nb = [x0, y0, int(x0 + nw), int(y0 + nh)]
            # labelled arrows of the whole photo that fall inside the grown crop
            arr = [x for x in by_photo(labs, name) if inside(((x["box"][0] + x["box"][2]) / 2,
                                                              (x["box"][1] + x["box"][3]) / 2), nb)]
            sid = L["id"]
            cv2.imwrite(str(d / f"{sid}.png"), img[nb[1]:nb[3], nb[0]:nb[2]])
            out = dict(id=sid, image=f"{sid}.png",
                       arrows=[dict(box=[x["box"][0] - nb[0], x["box"][1] - nb[1], x["box"][2] - nb[0],
                                         x["box"][3] - nb[1]], direction=x["direction"]) for x in arr],
                       text_lines=[], entries=[], source=dict(L["source"], crop_box=nb, grown=round(g, 2)))
            (d / f"{sid}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
            kept += 1
        print(f"wide{T}: {kept} crops, {skipped} skipped (photo too small or crop already that wide)")


def by_photo(labs, name):
    """Every labelled arrow of a photo, in photo pixels (from the full-size crops)."""
    seen, out = set(), []
    for L in labs:
        if L["source"]["photo"] != name:
            continue
        cb = L["source"]["crop_box"]
        for x in L["arrows"]:
            b = (x["box"][0] + cb[0], x["box"][1] + cb[1], x["box"][2] + cb[0], x["box"][3] + cb[1])
            if b not in seen:
                seen.add(b)
                out.append(dict(box=list(b), direction=x["direction"]))
    return out


def score(a):
    import arrows
    from tools.arrow_finder_eval import evaluate, label_files, report
    clf = arrows.ArrowClassifier(a.model or arrows.default_model_path())
    det = arrows.ArrowDetector(arrows.default_detector_path() if a.detector == "auto" else a.detector,
                               text_target=a.text_target)
    base = det.min_score
    root = Path(a.root)
    def order(d):
        digits = "".join(ch for ch in d.name if ch.isdigit())
        return (d.name.rstrip("0123456789"), d.name == "full", int(digits) if digits else 0)
    folders = sorted((d for d in root.iterdir() if d.is_dir() and d.name.startswith(a.only)), key=order)
    results = []
    for thr in a.scores or [base]:
        det.min_score = thr
        for d in folders:
            files = label_files([str(d)])
            rows, false_arrows, per_sign, ms = evaluate(files, clf, a.ocr, det)
            n = len(rows)
            c = {o: sum(r["outcome"] == o for r in rows) for o in ("right", "unsure", "wrong", "missed")}
            results.append(dict(threshold=thr, size=d.name, signs=len(files), arrows=n, **c,
                                false=len(false_arrows),
                                false_no_arrow_signs=sum(1 for fa in false_arrows
                                                         if not json.load(open(fa["file"]))["arrows"])))
            if a.verbose:
                print(f"\n== threshold {thr}, size {d.name}")
                print(report(rows, false_arrows, ms, len(files)))
    mode = f"rect, text lines -> {a.text_target:g} px" if a.text_target else "square letterbox"
    print(f"\nmodel {clf.name}, detector {det.name} (its own threshold {base}), OCR {a.ocr}, input: {mode}")
    print(f"{'thr':>5} {'size':>5} {'arrows':>6} {'found':>6} {'right':>6} {'unsure':>6} {'wrong':>6} "
          f"{'missed':>6} {'false':>6} {'(on no-arrow signs)':>20}")
    for r in results:
        n = r["arrows"] or 1
        print(f"{r['threshold']:>5} {r['size']:>5} {r['arrows']:>6} {1 - r['missed'] / n:>6.0%} {r['right']:>6} "
              f"{r['unsure']:>6} {r['wrong']:>6} {r['missed']:>6} {r['false']:>6} {r['false_no_arrow_signs']:>20}")
    if a.out:
        Path(a.out).write_text(json.dumps(results, indent=1), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--labels", required=True)
    b.add_argument("--images", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    w = sub.add_parser("build-wide")
    w.add_argument("root", help="the build output (reads <root>/full)")
    w.add_argument("--images", required=True)
    w.add_argument("--sizes", type=int, nargs="+", default=[10, 14, 20, 28])
    w.add_argument("--input", type=int, default=640, help="the detector's letterbox size")
    s = sub.add_parser("score")
    s.add_argument("root")
    s.add_argument("--detector", default="auto")
    s.add_argument("--model")
    s.add_argument("--ocr", choices=["rapid", "labels"], default="rapid")
    s.add_argument("--scores", type=float, nargs="+", help="detector thresholds to try")
    s.add_argument("--text-target", type=float, help="rect input: median OCR line -> this many px "
                   "(dynamic ONNX only); default: the square letterbox")
    s.add_argument("--only", default="", help="score only size folders starting with this (e.g. wide)")
    s.add_argument("--out")
    s.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    {"build": build, "build-wide": build_wide, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
