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

    def __init__(self, model_path: str, meta_path: Optional[str] = None, providers=None):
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
        x0 = min(b[0] for *_, b, _ in lines) - TEXT_MARGIN_X * ref
        x1 = max(b[2] for *_, b, _ in lines) + TEXT_MARGIN_X * ref
        y0 = min(b[1] for *_, b, _ in lines) - TEXT_MARGIN_Y * ref
        y1 = max(b[3] for *_, b, _ in lines) + TEXT_MARGIN_Y * ref
        shapes = [b for b in shapes if b[0] >= x0 and b[2] <= x1 and b[1] >= y0 and b[3] <= y1]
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


def find(crop_bgr, ocr_lines, clf: ArrowClassifier, keep_unsure=True):
    """Sign crop (BGR) + OCR lines [(text, conf, box)] -> arrows (ARROW and, by default, UNSURE)."""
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
