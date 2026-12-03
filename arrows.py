"""Wayfinding arrows on a sign crop: find them and classify each one with sign-sim's arrow
classifier (docs/arrow-classifier-integration.md, phases 1-2: model + finder; pairing with
the read entries comes next).

The model is an ONNX export with a metadata JSON beside it (`arrows_v3.onnx` +
`arrows_v3.json`). Everything model-specific comes from that JSON: class order, input size,
crop context, acceptance thresholds. Input is raw RGB float32 0-255, NHWC; normalisation and
softmax are inside the graph. The crop is cut exactly like sign-sim's reference
(`signsim.arrowboxes.classifier_input`): a square of side max(w, h) * context around the
glyph box, corners truncated with int(), outside the image black, PIL bilinear resize.

  clf = ArrowClassifier("arrows_v3.onnx")
  arrows = find(crop_bgr, ocr_lines, clf)   # ocr_lines: [(text, conf, box)] in crop pixels
  [a for a in arrows if a.status == "arrow"]   # confident: a.direction, a.prob

Finder (no training of its own): candidate shapes from Otsu binarisation in both polarities
(light-on-dark and dark-on-light), sized against the OCR line height; a line OCR read as a
bare arrow character is a candidate too; with no OCR text, sliding windows as well. Every
candidate is classified in one batch. Shapes inside OCR text boxes are KEPT: on the sign-sim
fixtures OCR's line box swallows the arrow on most signs (it even reads it as "↑" or "<"),
so letters are told apart with OCR's single-character boxes instead: a shape centred on a
letter or digit inside a word of 2+ characters is dropped; one on an arrow-like character, a
lone character (OCR reads arrows as "K", "7", "个"), or a glyph OCR skipped, stays.

Each kept arrow has a status, because the app streams (the same sign is seen again closer)
and a confident wrong direction costs far more than none:
  "arrow"   the model's acceptance rule holds (p(direction) >= min, p(no_arrow) < max)
  "unsure"  it is an arrow (p(no_arrow) < max) but no direction is sure enough
Candidates the model calls no_arrow are dropped.
"""
import json
import os
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
from PIL import Image

ARROW, UNSURE = "arrow", "unsure"
# Arrow size / median OCR line height, from the sign-sim fixtures: RapidOCR's line boxes are
# about twice the letter height, arrows 0.4-1.6x the line box. A little margin each side.
SIZE_RANGE = (0.3, 2.0)
NO_TEXT_REF = 0.5           # with no OCR text, "line height" = this * the crop's short side
MAX_ASPECT = 3.0            # candidate w/h (and h/w) at most this
MIN_FILL = 0.12             # component pixels / its box area (thin outlines and noise go)
MAX_CANDIDATES = 160        # per sign, the ones closest in size to the line height first
WINDOW_SCALES = (0.35, 0.5, 0.7)   # sliding windows (no OCR text), x the crop's short side
NMS_IOU, NMS_CONTAIN = 0.1, 0.3     # overlap = the same glyph (real arrows never overlap)
LONE_CHAR_ASPECT = 2.0      # a lone character this narrow is a letter ("LEVEL 1"), not an arrow
# Candidates must lie near the text (live crops include a margin of wall): within these many
# OCR line heights of the text lines' hull. sign-sim dev signs: arrows sit <= 1 line height
# above / below the text, and up to ~7 to the side (split rows).
TEXT_MARGIN_Y, TEXT_MARGIN_X = 1.0, 6.0
CLOSE = 0.08                # closing kernel for split outlines, x the OCR line height
# A line OCR read as nothing but an arrow character.
ARROW_CHARS = set("←→↑↓↖↗↘↙⇐⇒⇑⇓⬅➡⬆⬇➔➜➝➞►◄▲▼<>^个介")


def default_model_path() -> Optional[str]:
    """$SIGN_NAV_ARROW_MODEL, else sign-sim's checkout next to this repo, if present."""
    p = os.environ.get("SIGN_NAV_ARROW_MODEL") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "sign-sim", "checkpoints", "arrows_v3",
        "onnx", "arrows_v3.onnx")
    return p if os.path.exists(p) else None


@dataclass
class Arrow:
    box: tuple                     # x0, y0, x1, y1 in crop pixels
    status: str                    # ARROW or UNSURE
    direction: Optional[str]       # best direction (also given when UNSURE, for the logs)
    prob: float                    # p(direction)
    p_no_arrow: float
    source: str = "shape"          # shape / ocr-char / window
    probs: dict = field(default_factory=dict, repr=False)

    @property
    def size(self) -> float:
        return max(self.box[2] - self.box[0], self.box[3] - self.box[1])

    def as_dict(self) -> dict:
        return dict(box=[round(float(v), 1) for v in self.box], status=self.status,
                    direction=self.direction, prob=round(self.prob, 3),
                    p_no_arrow=round(self.p_no_arrow, 3), source=self.source)


class ArrowClassifier:
    """The exported classifier: (image, glyph boxes) -> class probabilities."""

    def __init__(self, model_path: str, meta_path: Optional[str] = None, providers=None,
                 text_target: Optional[float] = None, max_side: int = 1280, stride: int = 32):
        """text_target (needs an ONNX exported with dynamic height/width): scale each crop so its
        median OCR text line is this many px and pad only to the stride, instead of letterboxing
        it into a size x size square - on wide signs most of that square is padding and the
        arrows (about one text line tall) shrink below what the detector finds. Crops without
        OCR lines, and the longer side, are limited as in the square mode / to max_side."""
        import onnxruntime as ort
        meta_path = meta_path or os.path.splitext(model_path)[0] + ".json"
        with open(meta_path, encoding="utf-8") as f:
            self.meta = meta = json.load(f)
        self.classes = list(meta["classes"])
        self.no_arrow = self.classes.index("no_arrow")
        self.directions = [c for c in self.classes if c != "no_arrow"]
        shape = meta["input"]["shape"]                       # ["n", 64, 64, 3], NHWC
        if meta["input"].get("layout", "NHWC") != "NHWC" or shape[3] != 3:
            raise ValueError(f"unsupported classifier input: {meta['input']}")
        if meta["input"].get("channel_order", "RGB") != "RGB":
            raise ValueError("classifier expects RGB input")
        self.size = (int(shape[2]), int(shape[1]))           # PIL (w, h)
        self.context = float(meta["context"])
        self.min_prob = float(meta["accept"]["min_direction_prob"])
        self.max_no_arrow = float(meta["accept"]["max_no_arrow_prob"])
        self.name = meta.get("name", os.path.basename(model_path))
        self.sess = ort.InferenceSession(model_path, providers=providers or ["CPUExecutionProvider"])
        self.input_name = meta["input"].get("name") or self.sess.get_inputs()[0].name
        self.text_target, self.max_side, self.stride = text_target, max_side, stride
        if text_target and isinstance(self.sess.get_inputs()[0].shape[2], int):
            raise ValueError(f"{model_path}: fixed input shape; text_target needs a dynamic export")
        self.last_mode = None                     # "rect" | "square": how the last crop went in

    def inputs(self, image: Image.Image, boxes) -> np.ndarray:
        """PIL RGB image + glyph boxes -> (n, h, w, 3) float32 0-255, as sign-sim cuts them."""
        out = []
        for x0, y0, x1, y1 in boxes:
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            side = max(x1 - x0, y1 - y0) * self.context
            c = image.crop((int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2)))
            out.append(np.asarray(c.resize(self.size, Image.BILINEAR), dtype=np.float32))
        return np.stack(out) if out else np.zeros((0, self.size[1], self.size[0], 3), np.float32)

    def probs(self, image: Image.Image, boxes) -> np.ndarray:
        x = self.inputs(image, boxes)
        if not len(x):
            return np.zeros((0, len(self.classes)), np.float32)
        return self.sess.run(None, {self.input_name: x})[0]

    def judge(self, p) -> tuple:
        """One probability row -> (status or None for no_arrow, direction, p(direction))."""
        dirs = [(float(p[i]), c) for i, c in enumerate(self.classes) if i != self.no_arrow]
        prob, direction = max(dirs)
        p_no = float(p[self.no_arrow])
        if p_no >= self.max_no_arrow:
            return None, direction, prob
        return (ARROW if prob >= self.min_prob else UNSURE), direction, prob


# ---------------------------------------------------------------- candidates

def _line_boxes(ocr_lines):
    out = []
    for line in ocr_lines or ():
        box = line[2] if len(line) > 2 else None
        if box is None:
            continue
        b = np.asarray(box, dtype=float)
        if b.ndim == 2:                                   # polygon [[x, y], ...]
            b = np.array([b[:, 0].min(), b[:, 1].min(), b[:, 0].max(), b[:, 1].max()])
        chars = list(line[3]) if len(line) > 3 and line[3] else []
        out.append((str(line[0]), float(line[1]), tuple(b), _with_word_len(str(line[0]), chars)))
    return out


def _with_word_len(text, chars):
    """[(char, box)] -> [(char, box, length of the word it is in)]. OCR's single-character
    boxes come one per non-space character of the line text, in order."""
    lens = [len(w) for w in text.split() for _ in w]
    if len(lens) != len(chars):
        lens = [len(text.replace(" ", ""))] * len(chars)
    return [(c[0], c[1], n) for c, n in zip(chars, lens)]


def _is_letter(box, chars):
    """A shape centred on a character OCR read as a letter or digit inside a word of two or
    more characters. A lone character stays a candidate: OCR reads arrows as "K", "7", "V",
    "个", "介", "日" ... mostly as a word, or a whole line, of their own."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    best = None
    for ch, (x0, y0, x1, y1), wlen in chars:
        if not y0 - 1 <= cy <= y1 + 1:
            continue
        d = abs((x0 + x1) / 2 - cx)
        if d <= 0.5 * max(x1 - x0, 1.0) + 1 and (best is None or d < best[0]):
            best = (d, ch, wlen)
    if best is None or not best[1].isalnum():
        return False
    w, h = box[2] - box[0], box[3] - box[1]
    return best[2] >= 2 or max(w, h) > LONE_CHAR_ASPECT * max(1.0, min(w, h))   # "1", "I", "l"


def _components(gray, lo, hi, close_px=0):
    """Boxes of solid shapes, from Otsu in both polarities, sized lo..hi (longer side). With
    close_px, also from the masks closed by that much (an outlined arrow's head and shaft come
    apart under blur)."""
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    masks = [bw, 255 - bw]
    if close_px >= 2:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px))
        masks += [cv2.morphologyEx(m, cv2.MORPH_CLOSE, k) for m in masks]
    boxes = set()
    for mask in masks:
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for x, y, w, h, area in stats[1:]:
            side = max(w, h)
            if not lo <= side <= hi or max(w, h) > MAX_ASPECT * max(1, min(w, h)):
                continue
            if area < MIN_FILL * w * h:
                continue
            boxes.add((float(x), float(y), float(x + w), float(y + h)))
    return list(boxes)


def _windows(w, h):
    short = min(w, h)
    out = []
    for s in WINDOW_SCALES:
        win = s * short
        step = max(1.0, win / 3)
        glyph = win / 1.8182        # the classifier's crop is ~win: glyph box = win / context
        ys = np.arange(0, max(1.0, h - win) + 1e-6, step)
        xs = np.arange(0, max(1.0, w - win) + 1e-6, step)
        for y in ys:
            for x in xs:
                cx, cy = x + win / 2, y + win / 2
                out.append((cx - glyph / 2, cy - glyph / 2, cx + glyph / 2, cy + glyph / 2))
    return out


def sign_region(gray, lines, ref):
    """Where the sign is in the crop (live crops include wall around it): the smallest solid
    region (either polarity) holding all the OCR text, i.e. the sign's panel; when there is
    none (the panel is the whole crop, or blends into the wall), the text lines' hull plus
    TEXT_MARGIN_X / TEXT_MARGIN_Y line heights."""
    hull = _union([b for *_, b, _ in lines])
    H, W = gray.shape[:2]
    tol = 0.5 * ref
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    best = None
    for mask in (bw, 255 - bw):
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for x, y, w, h, _ in stats[1:]:
            if (x <= hull[0] + tol and y <= hull[1] + tol and x + w >= hull[2] - tol
                    and y + h >= hull[3] - tol and w * h < 0.9 * W * H):
                if best is None or w * h < best[2] * best[3]:
                    best = (x, y, w, h)
    if best is not None:
        x, y, w, h = best
        return (float(x), float(y), float(x + w), float(y + h))
    return (hull[0] - TEXT_MARGIN_X * ref, hull[1] - TEXT_MARGIN_Y * ref,
            hull[2] + TEXT_MARGIN_X * ref, hull[3] + TEXT_MARGIN_Y * ref)


def candidates(crop_bgr, ocr_lines):
    """(box, source) proposals for the classifier."""
    h, w = crop_bgr.shape[:2]
    lines = _line_boxes(ocr_lines)
    heights = [b[3] - b[1] for _, _, b, _ in lines if b[3] > b[1]]
    ref = float(np.median(heights)) if heights else NO_TEXT_REF * min(w, h)
    lo, hi = SIZE_RANGE[0] * ref, SIZE_RANGE[1] * ref
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    shapes = _components(gray, lo, hi, close_px=int(round(CLOSE * ref)) if heights else 0)
    chars = [c for *_, cs in lines for c in cs]
    shapes = [b for b in shapes if not _is_letter(b, chars)]
    if heights:
        region = sign_region(gray, lines, ref)
        shapes = [b for b in shapes if _inside(b, region)]
    shapes.sort(key=lambda b: abs(np.log(max(1.0, max(b[2] - b[0], b[3] - b[1])) / ref)))
    out = [(b, "shape") for b in shapes[:MAX_CANDIDATES]]
    for text, _, b, _ in lines:
        t = text.replace(" ", "")
        if t and all(ch in ARROW_CHARS for ch in t):
            out.append((b, "ocr-char"))
    if not heights:
        out += [(b, "window") for b in _windows(w, h)]
    return out


# ---------------------------------------------------------------- find

def _iou_contain(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    aa, ab = (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
    union = aa + ab - inter
    return (inter / union if union > 0 else 0.0), (inter / min(aa, ab) if min(aa, ab) > 0 else 0.0)


def suppress(arrows):
    """One arrow per place. Overlapping finds are the same glyph seen whole and in pieces
    (head, shaft, inner glyph of a frame, nearby windows): keep the most complete one (shapes
    before windows, then the larger), and if a confident piece points another way than a
    confident keeper, the keeper becomes UNSURE: disagreement is not worth a spoken direction."""
    order = sorted(arrows, key=lambda a: (a.source != "window", a.size, a.status == ARROW, a.prob),
                   reverse=True)
    kept = []
    for a in order:
        hit = [k for k in kept if _overlaps(a.box, k.box)]
        if not hit:
            kept.append(a)
            continue
        for k in hit:
            if a.status == ARROW and k.status == ARROW and a.direction != k.direction:
                k.status = UNSURE
    return kept


def _overlaps(a, b):
    iou, contain = _iou_contain(a, b)
    return iou >= NMS_IOU or contain >= NMS_CONTAIN


class ArrowDetector:
    """sign-sim's wayfinding-arrow detector (v2 finder: YOLO11n fine-tuned on synthetic signs,
    sign-sim train/arrow_detector.py). Sign crop -> arrow boxes; the classifier still gives
    the direction. Contract from the JSON beside the ONNX: input 1x3xSxS RGB 0-1, letterboxed
    (aspect kept, centred, padded 114); output 1x5xN rows cx, cy, w, h (input px), score; NMS
    here. letterbox() / decode() mirror sign-sim's reference functions (tested to match).
    License: AGPL-3.0 (Ultralytics), unlike the classifier."""

    def __init__(self, model_path: str, meta_path: Optional[str] = None, providers=None,
                 text_target: Optional[float] = None, max_side: int = 1280, stride: int = 32):
        """text_target (needs an ONNX exported with dynamic height/width): scale each crop so its
        median OCR text line is this many px and pad only to the stride, instead of letterboxing
        it into a size x size square - on wide signs most of that square is padding and the
        arrows (about one text line tall) shrink below what the detector finds. Crops without
        OCR lines, and the longer side, are limited as in the square mode / to max_side."""
        import onnxruntime as ort
        meta_path = meta_path or os.path.splitext(model_path)[0] + ".json"
        with open(meta_path, encoding="utf-8") as f:
            self.meta = meta = json.load(f)
        lb = meta["letterbox"]
        self.size, self.pad = int(lb["size"]), int(lb["pad_value"])
        self.min_score = float(meta["accept"]["min_score"])
        self.nms_iou = float(meta["accept"]["nms_iou"])
        self.name = meta.get("name", os.path.basename(model_path))
        self.sess = ort.InferenceSession(model_path, providers=providers or ["CPUExecutionProvider"])
        self.input_name = meta["input"].get("name") or self.sess.get_inputs()[0].name
        self.text_target, self.max_side, self.stride = text_target, max_side, stride
        if text_target and isinstance(self.sess.get_inputs()[0].shape[2], int):
            raise ValueError(f"{model_path}: fixed input shape; text_target needs a dynamic export")
        self.last_mode = None                     # "rect" | "square": how the last crop went in

    def letterbox(self, rgb):
        h, w = rgb.shape[:2]
        s = min(self.size / h, self.size / w)
        nh, nw = max(1, round(h * s)), max(1, round(w * s))
        im = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        top, left = (self.size - nh) // 2, (self.size - nw) // 2
        canvas = np.full((self.size, self.size, 3), self.pad, np.uint8)
        canvas[top:top + nh, left:left + nw] = im
        return canvas.astype(np.float32).transpose(2, 0, 1)[None] / 255.0, s, (left, top)

    def rect(self, rgb, text_h):
        """Scale so text lines are text_target px (longer side <= max_side), pad (centred, 114)
        to the next multiple of the stride. Same return as letterbox()."""
        h, w = rgb.shape[:2]
        s = min(self.text_target / text_h, self.max_side / max(h, w))
        nh, nw = max(1, round(h * s)), max(1, round(w * s))
        im = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        H, W = (-(-n // self.stride) * self.stride for n in (nh, nw))
        top, left = (H - nh) // 2, (W - nw) // 2
        canvas = np.full((H, W, 3), self.pad, np.uint8)
        canvas[top:top + nh, left:left + nw] = im
        return canvas.astype(np.float32).transpose(2, 0, 1)[None] / 255.0, s, (left, top)

    def decode(self, out, scale, pad, min_score=None, max_det=100):
        """Raw output -> [(x0, y0, x1, y1, score)] in crop pixels, best first."""
        conf = self.min_score if min_score is None else min_score
        p = out[0].T
        p = p[p[:, 4] >= conf]
        if not len(p):
            return []
        cx, cy, w, h, sc = p.T
        x0, y0 = cx - w / 2, cy - h / 2
        keep = cv2.dnn.NMSBoxes(np.stack([x0, y0, w, h], 1).tolist(), sc.tolist(), conf, self.nms_iou)
        keep = np.array(keep).reshape(-1)[:max_det]
        res = []
        for i in keep:
            bx0, by0 = (x0[i] - pad[0]) / scale, (y0[i] - pad[1]) / scale
            res.append((float(bx0), float(by0), float(bx0 + w[i] / scale), float(by0 + h[i] / scale), float(sc[i])))
        return sorted(res, key=lambda r: -r[4])

    def __call__(self, crop_bgr, min_score=None, text_h=None):
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        if self.text_target and text_h:
            x, s, pad = self.rect(rgb, text_h)
            self.last_mode = "rect"
        else:
            x, s, pad = self.letterbox(rgb)
            self.last_mode = "square"
        return self.decode(self.sess.run(None, {self.input_name: x})[0], s, pad, min_score)


def default_detector_path() -> Optional[str]:
    """$SIGN_NAV_ARROW_DETECTOR, else sign-sim's checkout next to this repo, if present."""
    p = os.environ.get("SIGN_NAV_ARROW_DETECTOR") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "sign-sim", "checkpoints", "arrowdet_v1",
        "onnx", "arrowdet_v1.onnx")
    return p if os.path.exists(p) else None


def find(crop_bgr, ocr_lines, clf: ArrowClassifier, keep_unsure=True, detector=None):
    """Sign crop (BGR) + OCR lines [(text, conf, box)] -> arrows (ARROW and, by default, UNSURE).
    With `detector` (ArrowDetector), its boxes replace the shape candidates (finder v2)."""
    if detector is not None:
        text_h = None
        if getattr(detector, "text_target", None):
            hs = [b[3] - b[1] for _, _, b, _ in _line_boxes(ocr_lines)]
            text_h = float(np.median(hs)) if hs else None
        cands = [((x0, y0, x1, y1), "detector") for x0, y0, x1, y1, _ in detector(crop_bgr, text_h=text_h)]
    else:
        cands = candidates(crop_bgr, ocr_lines)
    if not cands:
        return []
    image = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
    probs = clf.probs(image, [b for b, _ in cands])
    found = []
    for (box, src), p in zip(cands, probs):
        status, direction, prob = clf.judge(p)
        if status is None or (status == UNSURE and not keep_unsure):
            continue
        found.append(Arrow(tuple(float(v) for v in box), status, direction, prob,
                           float(p[clf.no_arrow]), src,
                           {c: round(float(v), 3) for c, v in zip(clf.classes, p)}))
    return suppress(found)


# ---------------------------------------------------------------- pairing (phase 3)
# Which entry does each arrow serve? The rules sign-sim draws its labels by (its
# docs/phase2-plan.md, "Pairing rules"), applied to the read sign: each Gemma entry is located
# by its words among OCR's, then
#   row rule    an arrow beside the entry, at either end of its row, no other text between
#   block rule  an arrow beside a stack of aligned lines serves every line of the stack
#   symbols     (pictograms named as places, no OCR text): the sign's one direction, if all
#               its confident arrows agree; otherwise Gemma's arrow stands
# then a policy decides whose arrow is used (decide()).

UNCLEAR = "unclear"         # entry arrow: an arrow serves it, but its direction isn't sure
ROW_OVERLAP = 0.5           # vertical overlap / the smaller height, for the row rule
END_FRACTION = 0.2          # an arrow inside the entry's box (OCR read "<- Lobby" as one
                            # word) counts as at that end when it is in the outer 20%
BLOCK_ALIGN = 0.6           # x line height: block lines' left (or right) edges agree within this
BLOCK_GAP = 1.5             # x line height: largest vertical gap between lines of a block
BLOCK_REACH = 0.5           # x line height: the arrow's centre within the block's span +- this


ICON_SIZE = (0.4, 2.5)      # x OCR line height: pictogram size
ICON_TEXT_GAP = 0.6         # x OCR line height: icons this close beside a text line belong to it
ICON_ROW_GAP = 1.5          # x OCR line height: icons closer than this side by side = one row
SEP_LONG, SEP_THIN = 2.0, 0.2   # dividers: >= 2 line heights long, <= 0.2 thick


@dataclass
class Layout:
    """What else is on the sign besides text and arrows (from the image)."""
    icons: list = field(default_factory=list)      # rows of pictograms (boxes)
    vseps: list = field(default_factory=list)      # vertical dividers (overhead board segments)
    hseps: list = field(default_factory=list)      # horizontal rules


def layout(crop_bgr, ocr_lines, arrows=()):
    """Icon rows and dividers: shapes that are neither text (inside an OCR line box) nor a
    found arrow, near the text."""
    lines = _line_boxes(ocr_lines)
    heights = [b[3] - b[1] for _, _, b, _ in lines if b[3] > b[1]]
    if not heights:
        return Layout()
    ref = float(np.median(heights))
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    boxes = _components(gray, 0, 1e9)
    region = sign_region(gray, lines, ref)
    lay, icons = Layout(), []
    for b in boxes:
        w, h = b[2] - b[0], b[3] - b[1]
        if not _inside(b, region):
            continue
        if h >= SEP_LONG * ref and w <= SEP_THIN * ref:
            lay.vseps.append(b)
        elif w >= SEP_LONG * ref and h <= SEP_THIN * ref:
            lay.hseps.append(b)
        elif ICON_SIZE[0] * ref <= max(w, h) <= ICON_SIZE[1] * ref and max(w, h) <= MAX_ASPECT * max(1, min(w, h)):
            if any(_iou_contain(b, lb)[1] >= 0.5 for *_, lb, _ in lines):
                continue                                   # text
            if any(_iou_contain(b, a.box)[1] >= 0.3 for a in arrows):
                continue                                   # an arrow (or part of one)
            icons.append(b)
    # drop shapes nested in another (an icon's inner parts, both polarities), then rows
    icons = [b for b in icons if not any(o != b and _inside(b, o) for o in icons)]
    rows = []
    for b in sorted(icons):
        for r in rows:
            ov = min(r[3], b[3]) - max(r[1], b[1])
            if ov >= 0.5 * min(r[3] - r[1], b[3] - b[1]) and b[0] - r[2] <= ICON_ROW_GAP * ref:
                rows[rows.index(r)] = _union([r, b])
                break
        else:
            rows.append(b)
    # an icon group right beside a text line, in its row, belongs to that line (the toilet
    # icon of "Toilets", an escalator icon between text and arrow): not a row of symbols
    def beside_text(r):
        for *_, lb, _ in lines:
            ov = min(r[3], lb[3]) - max(r[1], lb[1])
            if ov >= 0.5 * min(r[3] - r[1], lb[3] - lb[1]) and max(lb[0] - r[2], r[0] - lb[2]) <= ICON_TEXT_GAP * ref:
                return True
        return False
    lay.icons = sorted((r for r in rows if not beside_text(r)), key=lambda r: (r[1], r[0]))
    return lay


@dataclass
class Word:
    tokens: list            # uppercase alphanumeric tokens (legibility.trigger._words)
    box: tuple
    line: int


@dataclass
class Pair:
    box: Optional[tuple]    # the entry's text on the sign (None: not located)
    arrow: Optional[Arrow]  # the arrow serving it (None: none found)
    rule: Optional[str]     # "row" / "block" / "only-direction"


def _tokens(text):
    from legibility.trigger import _words
    return _words(text)


def _same(a, b):
    from rapidfuzz import fuzz
    from legibility.trigger import OCR_AGREE
    return a == b or (len(a) >= 3 and len(b) >= 3 and fuzz.ratio(a, b) >= OCR_AGREE)


def _union(boxes):
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def ocr_words(ocr_lines) -> list:
    """OCR lines -> words with boxes: from the single-character boxes when OCR gave them
    (letters and digits only, so an arrow OCR read into the word stays out), else the line
    box split by character position."""
    out = []
    for i, (text, _, box, chars) in enumerate(_line_boxes(ocr_lines)):
        words = text.split()
        if chars and len(chars) == sum(len(w) for w in words):
            k = 0
            for w in words:
                cs = chars[k:k + len(w)]
                k += len(w)
                keep = [c for c in cs if c[0].isalnum()] or cs
                out.append(Word(_tokens(w), _union([tuple(c[1]) for c in keep]), i))
        else:
            n, pos = max(1, len(text)), 0
            x0, y0, x1, y1 = box
            for w in words:
                s = text.index(w, pos)
                pos = s + len(w)
                out.append(Word(_tokens(w), (x0 + (x1 - x0) * s / n, y0, x0 + (x1 - x0) * pos / n, y1), i))
    return [w for w in out if w.tokens]


def entry_box(text, words):
    """Where an entry's text is: the OCR line matching most of its words (plus the next lines
    when the entry wraps), as the union of the matching words. None if under half match."""
    want = _tokens(text)
    if not want or not words:
        return None
    lines = {}
    for w in words:
        lines.setdefault(w.line, []).append(w)

    def match(ws, todo):
        got, used = [], set()
        for t in todo:
            for j, w in enumerate(ws):
                if j not in used and any(_same(t, o) for o in w.tokens):
                    got.append((t, w))
                    used.add(j)
                    break
        return got

    scored = sorted(((len(match(ws, want)), -i, i) for i, ws in lines.items()), reverse=True)
    if not scored or scored[0][0] == 0:
        return None
    anchor = scored[0][2]
    got = match(lines[anchor], want)
    ab = _union([w.box for _, w in got])
    h = ab[3] - ab[1]
    left = list(want)
    for t, _ in got:
        left.remove(t)
    for i, ws in sorted(lines.items(), key=lambda kv: abs(_union([w.box for w in kv[1]])[1] - ab[1])):
        if i == anchor or not left:
            continue
        lb = _union([w.box for w in ws])
        gap = max(lb[1] - ab[3], ab[1] - lb[3])
        if gap > h or min(lb[2], ab[2]) - max(lb[0], ab[0]) < -h:     # not the next line
            continue
        more = match(ws, left)
        for t, _ in more:
            left.remove(t)
        got += more
    if len(got) < len(want) / 2:
        return None
    return _union([w.box for _, w in got])


def _inside(b, outer):
    return b[0] >= outer[0] - 1 and b[2] <= outer[2] + 1 and b[1] >= outer[1] - 1 and b[3] <= outer[3] + 1


def _between(words, x0, x1, y0, y1, vseps=()):
    """Some OCR word's centre, or a vertical divider, lies horizontally between x0..x1 within
    the band y0..y1."""
    for b in [w.box for w in words] + list(vseps):
        cx = (b[0] + b[2]) / 2
        ov = min(b[3], y1) - max(b[1], y0)
        if x0 < cx < x1 and ov >= 0.5 * min(b[3] - b[1], y1 - y0):
            return True
    return False


def _side(a, box):
    """('left' | 'right', gap) if arrow a is at that end of box (beside it, or merged into its
    outer END_FRACTION); else (None, None)."""
    w = box[2] - box[0]
    acx = (a.box[0] + a.box[2]) / 2
    if acx < box[0] + END_FRACTION * w:
        return "left", max(0.0, box[0] - a.box[2])
    if acx > box[2] - END_FRACTION * w:
        return "right", max(0.0, a.box[0] - box[2])
    return None, None


def _blockers(words, a, own):
    """OCR words that can stand between an arrow and its text: not the arrow itself (OCR
    often reads it as a character) and not inside the text's own box(es)."""
    return [w for w in words if _iou_contain(w.box, a.box)[1] < 0.5
            and not any(_inside(w.box, b) for b in own)]


def _row_arrow(box, arrows, words, vseps=()):
    best = None
    for a in arrows:
        ah, bh = a.box[3] - a.box[1], box[3] - box[1]
        ov = min(box[3], a.box[3]) - max(box[1], a.box[1])
        if ov < ROW_OVERLAP * min(ah, bh):
            continue
        side, gap = _side(a, box)
        if side is None:
            continue
        x0, x1 = (a.box[2], box[0]) if side == "left" else (box[2], a.box[0])
        y0, y1 = max(box[1], a.box[1]), min(box[3], a.box[3])
        if _between(_blockers(words, a, [box]), x0, x1, y0, y1, vseps):
            continue
        if best is None or gap < best[0]:
            best = (gap, a)
    return best[1] if best else None


def _block(i, boxes, h, hseps=()):
    """Boxes (entries' text, icon rows) stacked with boxes[i], left- or right-aligned with it,
    not across a horizontal rule: the larger stack."""
    best = [i]
    for edge in (0, 2):
        members, grown = {i}, True
        while grown:
            grown = False
            y0 = min(boxes[k][1] for k in members)
            y1 = max(boxes[k][3] for k in members)
            for j, b in enumerate(boxes):
                if j in members or b is None:
                    continue
                gap = max(b[1] - y1, y0 - b[3])
                lo, hi = (y1, b[1]) if b[1] >= y1 else (b[3], y0)
                ruled = any(lo <= (r[1] + r[3]) / 2 <= hi and min(r[2], b[2]) > max(r[0], b[0])
                            for r in hseps)
                if abs(b[edge] - boxes[i][edge]) <= BLOCK_ALIGN * h and gap <= BLOCK_GAP * h and not ruled:
                    members.add(j)
                    grown = True
        if len(members) > len(best):
            best = sorted(members)
    return best


def _block_arrow(i, boxes, arrows, words, h, lay):
    members = _block(i, boxes, h, lay.hseps)
    if len(members) < 2:
        return None
    own = [boxes[k] for k in members]
    span = _union(own)
    box = boxes[i]
    best = None
    for a in arrows:
        acy = (a.box[1] + a.box[3]) / 2
        if not span[1] - BLOCK_REACH * h <= acy <= span[3] + BLOCK_REACH * h:
            continue
        if a.box[2] <= span[0] + END_FRACTION * h:
            x0, x1 = a.box[2], span[0]
        elif a.box[0] >= span[2] - END_FRACTION * h:
            x0, x1 = span[2], a.box[0]
        else:
            continue
        if _between(_blockers(words, a, own), x0, x1, span[1], span[3], lay.vseps):
            continue
        d = abs(acy - (box[1] + box[3]) / 2)
        if best is None or d < best[0]:
            best = (d, a)
    return best[1] if best else None


def _icon_row_for(i, entries, boxes, icons):
    """The icon row a symbol entry sits in: the one nearest the text entry Gemma read just
    before it (else just after it); the only one if there is one."""
    if len(icons) <= 1:
        return 0 if icons else None
    for order in (range(i - 1, -1, -1), range(i + 1, len(entries))):
        for j in order:
            if entries[j].get("from") != "symbol" and boxes[j] is not None:
                b = boxes[j]
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                return min(range(len(icons)), key=lambda k: abs((icons[k][1] + icons[k][3]) / 2 - cy)
                           + 0.25 * abs((icons[k][0] + icons[k][2]) / 2 - cx))
    return None


def pair(entries, ocr_lines, arrows, lay: Optional[Layout] = None) -> list:
    """One Pair per entry: where it is on the sign and which found arrow (if any) serves it.
    `lay` (layout()) adds icon rows (where symbol entries are; lines of a block too) and
    dividers (an arrow doesn't serve text across one)."""
    lay = lay or Layout()
    words = ocr_words(ocr_lines)
    text_boxes = [None if e.get("from") == "symbol" else entry_box(e.get("text", ""), words)
                  for e in entries]
    hs = [b[3] - b[1] for b in text_boxes if b is not None]
    h = float(np.median(hs)) if hs else 0.0
    boxes = list(text_boxes)
    for i, e in enumerate(entries):
        if e.get("from") == "symbol":
            k = _icon_row_for(i, entries, text_boxes, lay.icons)
            boxes[i] = None if k is None else tuple(lay.icons[k])
    # icon rows nobody claimed still make blocks whole
    extra = [tuple(r) for r in lay.icons if tuple(r) not in boxes]
    all_boxes = boxes + extra
    confident = [a for a in arrows if a.status == ARROW]
    out = []
    for i, (e, box) in enumerate(zip(entries, boxes)):
        if box is None:
            if e.get("from") == "symbol" and len({a.direction for a in confident}) == 1:
                out.append(Pair(None, max(confident, key=lambda a: a.prob), "only-direction"))
            else:
                out.append(Pair(None, None, None))
            continue
        a = _row_arrow(box, arrows, words, lay.vseps)
        if a is not None:
            out.append(Pair(box, a, "row"))
            continue
        a = _block_arrow(i, all_boxes, arrows, words, h, lay) if h else None
        out.append(Pair(box, a, "block" if a is not None else None))
    return out


# ---------------------------------------------------------------- policy

UNSURE_POLICIES = ("gemma", "unclear")
AGREE_DEG = 45
_ANGLE = {"up": 0, "up-right": 45, "right": 90, "down-right": 135, "down": 180,
          "down-left": 225, "left": 270, "up-left": 315}


def angle_between(a, b):
    """Degrees between two arrow directions (None if either isn't one)."""
    if a not in _ANGLE or b not in _ANGLE:
        return None
    d = abs(_ANGLE[a] - _ANGLE[b]) % 360
    return min(d, 360 - d)


def decide(entry, p: Pair, unsure="gemma", override_none=False, agree_deg=AGREE_DEG):
    """Whose arrow (spec 2.4), plus what an UNSURE arrow does (`unsure`):
      Gemma: a direction, paired confident arrow  -> the classifier's  ("classifier")
      Gemma: a direction, paired UNSURE arrow     -> Gemma's ("gemma-unsure") or "unclear"
      Gemma: a direction, no arrow paired          -> Gemma's ("gemma")
      Gemma: none, confident arrow by the row rule -> the classifier's only with override_none
      Gemma: none, otherwise                       -> none (door plates sit beside other arrows)
    With agree_deg (default 45; None = off, the spec's table as written), the classifier's
    direction replaces Gemma's only within that many degrees of it. A bigger disagreement is
    a conflict, handled like an UNSURE arrow ("conflict" / "unclear"): on sign-sim dev signs
    the classifier's fixes of Gemma's typical error (a diagonal read as one of its parts) are
    all 45 deg away, while most arrows paired with the wrong entry are 90-180 deg away.
    "unclear" is not "none": "none" means the place is HERE (a door plate), which must never
    come from an arrow we couldn't read."""
    if unsure not in UNSURE_POLICIES:
        raise ValueError(f"unsure policy must be one of {UNSURE_POLICIES}")
    g = entry.get("arrow", "none")
    out = dict(entry, arrow_gemma=g, arrow_source="gemma", arrow_rule=p.rule)
    a = p.arrow
    if a is None:
        return out
    out["arrow_prob"] = round(a.prob, 3)
    out["arrow_found"] = a.direction
    if g != "none":
        d = angle_between(g, a.direction)
        conflict = agree_deg is not None and d is not None and d > agree_deg
        if a.status == ARROW and not conflict:
            out.update(arrow=a.direction, arrow_source="classifier")
        elif unsure == "unclear":
            out.update(arrow=UNCLEAR, arrow_source="unclear" if a.status != ARROW else "conflict-unclear")
        else:
            out["arrow_source"] = "gemma-unsure" if a.status != ARROW else "conflict-gemma"
    elif override_none and p.rule == "row" and a.status == ARROW:
        out.update(arrow=a.direction, arrow_source="classifier-none-override")
    return out


def apply_found(entries, ocr_lines, arrows, lay=None, unsure="gemma", override_none=False,
                agree_deg=AGREE_DEG):
    """Entries with the arrow decided per entry (arrow_gemma, arrow_source, ... added)."""
    return [decide(e, p, unsure, override_none, agree_deg)
            for e, p in zip(entries, pair(entries, ocr_lines, arrows, lay))]


def apply(crop_bgr, entries, ocr_lines, clf: ArrowClassifier, unsure="gemma", override_none=False,
          agree_deg=AGREE_DEG, detector=None):
    """Find the sign's arrows and re-decide each entry's arrow -> (entries, arrows found).
    `detector` (ArrowDetector): finder v2 instead of the shape rules."""
    found = find(crop_bgr, ocr_lines, clf, detector=detector)
    lay = layout(crop_bgr, ocr_lines, found)
    return apply_found(entries, ocr_lines, found, lay, unsure, override_none, agree_deg), found


# ---------------------------------------------------------------- closer looks (phase 5)
# A far arrow is small and blurry; the user keeps walking, so the same sign is seen again
# bigger. After Gemma's read, a sign whose arrows weren't settled stays on a list; whenever
# its current view is RECHECK_GAIN x bigger than at its last check:
#   open entries      the arrows are found again on that view (OCR + finder, no Gemma call)
#                     and the policy re-run on Gemma's entries. Open = the arrow found was
#                     unsure, or (only on a small sign, < NO_ARROW_MAX_PX tall at the read)
#                     Gemma gave a direction and no arrow was found: on a big sign a missed
#                     arrow (an exit icon's chevron) won't show up closer either.
#   conflict entries  (classifier > the agreement angle from Gemma) Gemma reads the closer
#                     view once more; if its new arrow agrees with the classifier's, the
#                     entry takes it. Seeing it again alone can't tell a misread from a
#                     mispairing (both repeat), a second, closer read by Gemma can.
# Only upgrades count: an entry becomes a confident direction both agree on. Nothing turns
# "unclear", and an entry already settled is never changed.

OPEN_SOURCES = ("unclear", "gemma-unsure")    # an arrow found but not sure
CONFLICT_SOURCES = ("conflict-unclear", "conflict-gemma")
RECHECK_GAIN = 1.25
RECHECK_MAX = 3
NO_ARROW_MAX_PX = 100


def is_open(e, height=0.0) -> bool:
    """An entry whose arrow a closer look by the finder could settle (see above)."""
    src = e.get("arrow_source")
    if src in OPEN_SOURCES:
        return True
    return (src == "gemma" and e.get("arrow_rule") is None and e.get("arrow_gemma", "none") != "none"
            and height < NO_ARROW_MAX_PX)


def is_conflict(e) -> bool:
    return e.get("arrow_source") in CONFLICT_SOURCES


def _same_text(a, b) -> bool:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return False
    hits = sum(any(_same(x, y) for y in tb) for x in ta)
    return hits >= max(len(ta), len(tb)) / 2


@dataclass
class _Pending:
    gemma: list            # Gemma's entries (Gemma's arrows), the policy's input
    final: list            # the entries as last delivered
    height: float          # sign height (px) at the last look
    open: set              # indices a finder look may settle
    conflicts: set         # indices a second Gemma read may settle
    checks: int = 0
    reask: Optional[str] = None     # None / "sent" / "done"


class Rechecker:
    """Which read signs to look at again, and what a new look changes.

      rc.add(track_id, gemma_entries, decided_entries, height_px)   # after a read
      tid = rc.due({track_id: height_px, ...})     # signs in view now -> one to look at, or None
      if rc.wants_finder(tid):
          changed, entries = rc.update(tid, apply(view, rc.gemma_entries(tid), ...)[0], h)
      if rc.wants_reask(tid):
          rc.reask_sent(tid)     # ... Gemma reads the view; then, with apply() on that new read:
          changed, entries = rc.resolve(tid, decided_new_entries)
      rc.forget(alive_ids)
    """

    def __init__(self, gain=RECHECK_GAIN, max_checks=RECHECK_MAX, reask=True):
        self.gain, self.max_checks, self.reask = gain, max_checks, reask
        self.pending: dict = {}

    def add(self, tid, gemma, final, height):
        open_ = {i for i, e in enumerate(final) if is_open(e, height)}
        conflicts = {i for i, e in enumerate(final) if is_conflict(e)} if self.reask else set()
        if open_ or conflicts:
            self.pending[tid] = _Pending([dict(e) for e in gemma], [dict(e) for e in final],
                                         float(height), open_, conflicts)
        else:
            self.pending.pop(tid, None)

    def _active(self, p) -> bool:
        finder = bool(p.open) and p.checks < self.max_checks
        gemma = bool(p.conflicts) and p.reask is None
        return finder or gemma

    def due(self, heights: dict):
        """The pending sign in view that grew most since its last look (by at least `gain`)."""
        best = None
        for tid, h in heights.items():
            p = self.pending.get(tid)
            if p is None or not self._active(p) or h < self.gain * p.height:
                continue
            if best is None or h / p.height > best[0]:
                best = (h / p.height, tid)
        return best[1] if best else None

    def wants_finder(self, tid) -> bool:
        p = self.pending[tid]
        return bool(p.open) and p.checks < self.max_checks

    def wants_reask(self, tid) -> bool:
        p = self.pending[tid]
        return bool(p.conflicts) and p.reask is None

    def gemma_entries(self, tid):
        return [dict(e) for e in self.pending[tid].gemma]

    def looked(self, tid, height):
        """A look happened at this size (the next one needs `gain` more)."""
        self.pending[tid].height = float(height)

    def update(self, tid, new_entries, height):
        """A finder look's decided entries (same order as Gemma's first read) -> (indices that
        changed, the sign's entries now)."""
        p = self.pending[tid]
        p.checks += 1
        p.height = float(height)
        changed = []
        for i in sorted(p.open):
            new = new_entries[i]
            if new.get("arrow_source") == "classifier":
                old = p.final[i]
                p.final[i] = dict(new, arrow_recheck=p.checks)      # settled
                p.open.discard(i)
                if new["arrow"] != old["arrow"]:
                    changed.append(i)                               # ... and worth saying
        self._maybe_done(tid)
        return changed, [dict(e) for e in p.final]

    def reask_sent(self, tid):
        self.pending[tid].reask = "sent"

    def resolve(self, tid, new_entries):
        """Gemma's second read of a closer view, decided by the policy (apply()) -> (indices
        of the FIRST read's entries that changed, the sign's entries now). A conflict entry
        is settled when the same text in the new read got the classifier's direction (so
        Gemma's new arrow agrees with it)."""
        p = self.pending.get(tid)
        if p is None:
            return [], None
        p.reask = "done"
        changed = []
        for i in sorted(p.conflicts):
            old = p.final[i]
            match = next((n for n in new_entries if _same_text(old.get("text", ""), n.get("text", ""))), None)
            if match is not None and match.get("arrow_source") == "classifier":
                p.final[i] = dict(match, text=old["text"], arrow_gemma=old.get("arrow_gemma"),
                                  arrow_gemma2=match.get("arrow_gemma"), arrow_source="classifier-reask")
                if match["arrow"] != old["arrow"]:
                    changed.append(i)
        p.conflicts.clear()
        self._maybe_done(tid)
        return changed, [dict(e) for e in p.final]

    def _maybe_done(self, tid):
        p = self.pending[tid]
        if p.reask == "sent":
            return                      # Gemma's answer still to come
        if not self._active(p):
            del self.pending[tid]

    def forget(self, alive):
        for tid in [t for t, p in self.pending.items() if t not in alive and p.reask != "sent"]:
            del self.pending[tid]
