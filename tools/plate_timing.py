"""Where does the time go on door plates? Replays a recorded walk through main.py's own
detector, tracker, sign filter and Gemma, and logs every sighting of every sign: when it was
first boxed, how big it was, its tracker quality, what plain OCR reads on that very view, when
main.py's tracker would hand it to the reader, and what Gemma says and how long it takes.

A second tracker runs on detections down to --low-thr (main.py uses --box-thr 0.30), only to
see whether a plate could have been boxed earlier.

  # 1. run (GPU + Ollama; minutes): sightings, handouts, crops and contact sheets
  python tools/plate_timing.py run --source walk.mp4 --hfov 69 --out plate_timing/walk
  # 2. label: look at plate_timing/walk/sheet_*.jpg, write plate_timing/walk/labels.json
  #    {"<low track id>": "014-190", ...}   (only the door plates; "?" if unreadable to you)
  # 3. report (seconds)
  python tools/plate_timing.py report --out plate_timing/walk

Times are video seconds. Gemma runs synchronously here, so "said" is handout + filter +
Gemma's own latency, without the queueing behind other signs that main.py would add.
"""
import argparse
import json
import os
import re
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tracker as tracker_mod                      # noqa: E402
from tracker import Tracker, quality               # noqa: E402


class _RecordingTrack(tracker_mod.Track):
    """Same as Track, plus the latest sighting's detector score and quality (not used by the
    tracker's decisions)."""

    def add(self, frame, box, score):
        super().add(frame, box, score)
        self.last_score = float(score)
        self.last_q = quality(self.last_info, score)


tracker_mod.Track = _RecordingTrack   # Tracker.update looks Track up in its module


def room_ids(text):
    """Room-number-like tokens in OCR / Gemma text ("010-A146", "014-190", "#04-03B")."""
    out = []
    text = re.sub(r"\(\d\.\d+\)", " ", text or "")       # OCR's "(0.99)" confidences
    for tok in re.findall(r"#?[A-Za-z]{0,2}\d[\w.\-]*", text):
        tok = tok.rstrip(".-")
        if len(re.sub(r"\D", "", tok)) >= 3:       # any numbering: "010-A146", "#04-03B"
            out.append(tok.upper())
    return out


def _iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------------------- run

def run(a):
    from detector import DISTRACTORS, SignDetector
    from signfilter import ClipCheck, OcrCheck, SignFilter
    from sources import Camera, video_frames
    from vlm import SignReader

    os.makedirs(os.path.join(a.out, "crops"), exist_ok=True)
    detector = SignDetector(box_thr=a.low_thr, distractors=DISTRACTORS)
    ocr = OcrCheck(a.ocr_min_conf, 2)
    sign_filter = SignFilter(ocr, ClipCheck(device=detector.device))
    reader = None if a.no_vlm else SignReader(a.model)
    if reader is not None:
        reader.warm_up()
    main_tr = Tracker(ready_q=0.5, patience=0.3, lost_after=0.5)   # main.py's defaults
    low_tr = Tracker(auto_ready=False)
    sightings = open(os.path.join(a.out, "sightings.jsonl"), "w")
    handouts = open(os.path.join(a.out, "handouts.jsonl"), "w")
    frames = video_frames(a.source, Camera(None, a.hfov), None, a.fps, reconnect=False)
    n, t_wall = 0, time.time()
    for frame in frames:
        dets = detector(frame.image)
        main_dets = [(b, s) for b, s in dets if s >= a.box_thr]
        ready = main_tr.update(frame, main_dets)
        low_tr.update(frame, dets)
        for tr in low_tr.tracks:
            if tr.last_t != frame.t:
                continue
            t0 = time.perf_counter()
            ok, nchars, text = ocr(tr.last_crop)
            ms = 1000 * (time.perf_counter() - t0)
            main_ids = [m.id for m in main_tr.tracks if m.last_t == frame.t
                        and _iou(m.box, tr.box) > 0.5]
            k = tr.hits
            if k <= 3 or k % 3 == 0 or room_ids(text):     # a sample of views for the sheets
                cv2.imwrite(os.path.join(a.out, "crops", f"low{tr.id:04d}_{k:03d}.jpg"),
                            tr.last_crop)
            sightings.write(json.dumps(dict(
                low=tr.id, t=round(frame.t, 2), hit=k, score=round(tr.last_score, 3),
                q=round(tr.last_q, 3), h_px=round(tr.last_info["height_px"], 1),
                box=[round(float(x)) for x in tr.box], ocr=text, ocr_chars=nchars,
                ocr_ids=room_ids(text), ocr_ms=round(ms, 1), main=main_ids[:1])) + "\n")
        for tr in ready:
            rec = dict(main=tr.id, t=round(frame.t, 2), first_t=round(tr.first_t, 2),
                       best_t=round(tr.best_t, 2), best_q=round(tr.best_q, 3),
                       h_px=round(tr.best_info["height_px"], 1), attempt=tr.attempts)
            t0 = time.perf_counter()
            keep, reason, text = sign_filter(tr.best_crop)
            rec.update(filter_ms=round(1000 * (time.perf_counter() - t0), 1), keep=keep,
                       filter=reason, ocr=text, ocr_ids=room_ids(text))
            if not keep:
                main_tr.reject(tr, reason)
            elif reader is not None:
                t0 = time.perf_counter()
                try:
                    entries, _ = reader(tr.best_crop)
                except Exception as e:  # noqa: BLE001
                    entries = [{"text": f"<error {e}>"}]
                vlm_text = " | ".join(str(e.get("text", "")) for e in entries)
                rec.update(vlm_s=round(time.perf_counter() - t0, 2), vlm=vlm_text,
                           vlm_ids=room_ids(vlm_text))
            cv2.imwrite(os.path.join(a.out, "crops", f"main{tr.id:04d}_best.jpg"), tr.best_crop)
            handouts.write(json.dumps(rec) + "\n"); handouts.flush()
        n += 1
        if n % 50 == 0:
            print(f"[run] t={frame.t:5.1f}s  {n} frames  {time.time() - t_wall:.0f} s wall",
                  flush=True)
    sightings.close(); handouts.close()
    sheets(a.out)
    print(f"[run] done: {n} frames. Now label the plates in {a.out}/sheet_*.jpg -> labels.json")


def _load(out, name):
    p = os.path.join(out, name)
    return [json.loads(line) for line in open(p)] if os.path.exists(p) else []


def sheets(out, per_sheet=24, min_hits=3):
    """One row per low-threshold track (seen at least `min_hits` times): up to 6 views
    across its life, each captioned with time, height and OCR."""
    rows = {}
    for s in _load(out, "sightings.jsonl"):
        rows.setdefault(s["low"], []).append(s)
    ids = [k for k, v in sorted(rows.items()) if len(v) >= min_hits]
    crops = os.path.join(out, "crops")
    for si in range(0, len(ids), per_sheet):
        lines = []
        for tid in ids[si:si + per_sheet]:
            ss = [s for s in rows[tid]
                  if os.path.exists(os.path.join(crops, f"low{tid:04d}_{s['hit']:03d}.jpg"))]
            pick = [ss[round(i * (len(ss) - 1) / 5)] for i in range(min(6, len(ss)))]
            pick = list({s["hit"]: s for s in pick}.values())
            tiles = []
            for s in pick:
                im = cv2.imread(os.path.join(crops, f"low{tid:04d}_{s['hit']:03d}.jpg"))
                im = cv2.resize(im, (int(im.shape[1] * 110 / im.shape[0]), 110))[:, :220]
                cap = np.full((40, 220, 3), 255, np.uint8)
                cv2.putText(cap, f"{s['t']:.1f}s h{s['h_px']:.0f} q{s['q']:.2f}", (2, 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
                cv2.putText(cap, re.sub(r"[^\x20-\x7e]", "?", s["ocr"])[:34], (2, 32),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 0, 0), 1)
                tile = np.full((150, 220, 3), 255, np.uint8)
                tile[:110, :im.shape[1]] = im
                tile[110:] = cap
                tiles.append(tile)
            label = np.full((150, 70, 3), 230, np.uint8)
            cv2.putText(label, f"#{tid}", (4, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            row = np.hstack([label] + tiles + [np.full((150, 220, 3), 255, np.uint8)]
                            * (6 - len(tiles)))
            lines.append(np.vstack([row, np.full((4, row.shape[1], 3), 120, np.uint8)]))
        cv2.imwrite(os.path.join(out, f"sheet_{si // per_sheet + 1:02d}.jpg"), np.vstack(lines))


# ---------------------------------------------------------------------------- report

def _norm(s):
    return re.sub(r"[^0-9A-Z]", "", str(s).upper().replace("O", "0"))


def report(a):
    labels = json.load(open(os.path.join(a.out, "labels.json")))
    sights = _load(a.out, "sightings.jsonl")
    hands = _load(a.out, "handouts.jsonl")
    for s in sights:                     # from the saved text: room_ids may have changed
        s["ocr_ids"] = room_ids(s["ocr"])
    for h in hands:
        h["ocr_ids"], h["vlm_ids"] = room_ids(h.get("ocr", "")), room_ids(h.get("vlm", ""))
    by_low = {}
    for s in sights:
        by_low.setdefault(s["low"], []).append(s)
    rows = []
    for low, truth in labels.items():
        ss = by_low.get(int(low), [])
        if not ss:
            continue
        key = _norm(truth)
        first = ss[0]
        main_ss = [s for s in ss if s["main"]]
        main_ids = sorted({s["main"][0] for s in main_ss})
        ocr_ok = [s for s in ss if key and any(_norm(x) == key for x in s["ocr_ids"])]
        ocr_wrong = [s for s in ss if s["ocr_ids"] and not any(_norm(x) == key
                                                                for x in s["ocr_ids"])]
        hs = [h for h in hands if h["main"] in main_ids]
        h0 = hs[0] if hs else None
        said = None
        for h in hs:
            if h.get("keep") and any(_norm(x) == key for x in h.get("vlm_ids", [])):
                said = h["t"] + h["filter_ms"] / 1000 + h.get("vlm_s", 0)
                break
        rows.append(dict(
            plate=truth, low=int(low), main=main_ids,
            first_low=first["t"], first_low_h=first["h_px"], first_low_score=first["score"],
            first_main=main_ss[0]["t"] if main_ss else None,
            first_main_h=main_ss[0]["h_px"] if main_ss else None,
            ocr_first=ocr_ok[0]["t"] if ocr_ok else None,
            ocr_first_h=ocr_ok[0]["h_px"] if ocr_ok else None,
            ocr_right=len(ocr_ok), ocr_wrong=len(ocr_wrong), views=len(ss),
            handout=h0["t"] if h0 else None, handout_q=h0["best_q"] if h0 else None,
            handout_h=h0["h_px"] if h0 else None,
            filter=h0["filter"] if h0 else None, kept=h0["keep"] if h0 else None,
            vlm=" / ".join(h.get("vlm", "-") for h in hs) or None,
            vlm_s=h0.get("vlm_s") if h0 else None, said=said, last=ss[-1]["t"]))
    with open(os.path.join(a.out, "report.json"), "w") as f:
        json.dump(rows, f, indent=1)

    def f(x, fmt="{:.1f}"):
        return "-" if x is None else fmt.format(x)
    hdr = ("plate", "1st box@low", "1st box@0.30", "OCR right 1st", "handout", "said",
           "last seen", "OCR ok/wrong/views", "Gemma (s)")
    print(" | ".join(hdr))
    for r in rows:
        print(" | ".join([
            r["plate"],
            f"{f(r['first_low'])}s h{f(r['first_low_h'], '{:.0f}')}",
            f"{f(r['first_main'])}s h{f(r['first_main_h'], '{:.0f}')}",
            f"{f(r['ocr_first'])}s h{f(r['ocr_first_h'], '{:.0f}')}",
            f"{f(r['handout'])}s q{f(r['handout_q'], '{:.2f}')} h{f(r['handout_h'], '{:.0f}')}",
            f"{f(r['said'])}s", f"{f(r['last'])}s",
            f"{r['ocr_right']}/{r['ocr_wrong']}/{r['views']}",
            f"{r['vlm'] or '-'} ({f(r['vlm_s'], '{:.2f}')})"]))
    gaps = [(r["handout"] - r["first_main"]) for r in rows
            if r["handout"] is not None and r["first_main"] is not None]
    if gaps:
        print(f"\ntracker wait (first box -> handout): median {np.median(gaps):.1f} s, "
              f"max {max(gaps):.1f} s over {len(gaps)} plates")
    early = [(r["handout"] - r["ocr_first"]) for r in rows
             if r["handout"] is not None and r["ocr_first"] is not None]
    if early:
        print(f"OCR right before handout by: median {np.median(early):.1f} s "
              f"({sum(e > 0 for e in early)}/{len(early)} plates earlier)")
    print(f"never boxed at 0.30: {sum(r['first_main'] is None for r in rows)}/{len(rows)}; "
          f"never handed out: {sum(r['handout'] is None for r in rows)}; "
          f"never said: {sum(r['said'] is None for r in rows)}; "
          f"OCR never right: {sum(r['ocr_first'] is None for r in rows)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--source", required=True)
    r.add_argument("--hfov", type=float, default=70.0)
    r.add_argument("--fps", type=float, default=5.0)
    r.add_argument("--box-thr", type=float, default=0.30, help="main.py's detection threshold")
    r.add_argument("--low-thr", type=float, default=0.15, help="the observing tracker's")
    r.add_argument("--ocr-min-conf", type=float, default=0.6)
    r.add_argument("--model", default="gemma4:e4b")
    r.add_argument("--no-vlm", action="store_true")
    r.add_argument("--out", required=True)
    s = sub.add_parser("sheets")
    s.add_argument("--out", required=True)
    p = sub.add_parser("report")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"run": run, "sheets": lambda a: sheets(a.out), "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
