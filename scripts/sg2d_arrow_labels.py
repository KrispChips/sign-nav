"""SiGNgapore2D sign crops + sign-sim's hand-boxed arrows -> the fixture format that
scripts/arrow_finder_eval.py scores (spec section 4, item 1: the finder on real signs).

  python scripts/sg2d_arrow_labels.py --hand ../sign-sim/sign_sim_references/arrows_signgapore2d.jsonl \
      --gt data/SiGNgapore2D/gt/gt_annotation.json --images data/SiGNgapore2D/images \
      --out data/sg2d_arrows
  python scripts/arrow_finder_eval.py data/sg2d_arrows

TEST DATA: score once per finder version, tune nothing on it. The hand boxes are private
(sign-sim keeps them out of git); the output folder is under data/ (gitignored).

Each labelled sign (a "done" sign of a photo) becomes <photo>_s<k>.png, cropped with the same
[centre, size] box as legibility.calibrate.crop_box (the closest, full-resolution view), and
<photo>_s<k>.json with its wayfinding arrows in crop pixels. Boxes labelled "unclear" (33 of
800) are left out, as sign-sim does. Only wayfinding arrows were boxed: pictogram arrows
(escalator, lift) the finder reports count as false arrows, which is what they are.
"""
import argparse
import json
import os
from pathlib import Path

import cv2


def crop_origin(shape, bbox):
    cx, cy, w, h = [float(v) for v in bbox]
    x1, y1 = max(0, int(round(cx - w / 2))), max(0, int(round(cy - h / 2)))
    x2, y2 = min(shape[1], int(round(cx + w / 2))), min(shape[0], int(round(cy + h / 2)))
    return x1, y1, x2, y2


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hand", required=True, help="sign-sim's arrows_signgapore2d.jsonl")
    ap.add_argument("--gt", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    gt = {Path(r["imagePath"]).name: r["annotation"] for r in json.load(open(a.gt, encoding="utf-8"))}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n_signs = n_arrows = n_unclear = 0
    for line in open(a.hand, encoding="utf-8"):
        if not line.strip():
            continue
        rec = json.loads(line)
        name = Path(rec["image"]).name
        img = cv2.imread(os.path.join(a.images, name))
        signs = gt.get(name)
        if img is None or signs is None:
            print(f"skipped {name}: no image or annotation")
            continue
        for k in rec.get("done", []):
            if k is None or k >= len(signs):
                continue
            x1, y1, x2, y2 = crop_origin(img.shape, signs[k]["boundingBox"])
            crop = img[y1:y2, x1:x2]
            arrows = []
            for b in rec["arrows"]:
                if b.get("sign") != k:
                    continue
                if b["arrow"] == "unclear":
                    n_unclear += 1
                    continue
                bx0, by0, bx1, by1 = b["box"]
                arrows.append({"box": [bx0 - x1, by0 - y1, bx1 - x1, by1 - y1], "direction": b["arrow"]})
            sid = f"{Path(name).stem}_s{k}"
            cv2.imwrite(str(out / f"{sid}.png"), crop)
            (out / f"{sid}.json").write_text(json.dumps(
                {"id": sid, "image": f"{sid}.png", "arrows": arrows, "text_lines": [], "entries": [],
                 "source": {"photo": name, "sign": k, "crop_origin": [x1, y1]}}, indent=1), encoding="utf-8")
            n_signs += 1
            n_arrows += len(arrows)
    print(f"{n_signs} signs, {n_arrows} arrows ({n_unclear} 'unclear' boxes left out) -> {out}")


if __name__ == "__main__":
    main()
