"""Is this crop really a sign? Runs once per track on its best rectified crop, between the
tracker and the VLM, to save Gemma calls on lights, outlets, paintings and the like.

  keep, reason, ocr_text = sign_filter(crop)

Stage 1 (distractor phrases in the detector prompt) lives in detector.py.
Stage 2: PP-OCR text detection + recognition (RapidOCR on ONNX Runtime, no PaddlePaddle).
         Keep if confident lines hold at least `min_chars` letters/digits ("B2" passes,
         an outlet read as "O" doesn't). No text boxes = fast reject, the recognizer never runs.
Stage 3: CLIP ViT-B/32, only for crops that failed OCR, to rescue symbol-only signs
         (restroom pictograms, exit running man, elevator/stairs icons).
         Keep if sum(P(positive prompts)) - sum(P(negative prompts)) > `clip_margin`.

Recall matters more than precision: a missed exit sign is worse than a wasted Gemma call.
When in doubt, loosen the thresholds."""
import re
import time

import cv2
import numpy as np

POSITIVE_PROMPTS = (
    "a restroom sign with a pictogram",
    "an exit sign",
    "a wayfinding sign with an arrow",
    "a room number sign next to a door",
    "an elevator sign",
    "a stairs sign",
)
NEGATIVE_PROMPTS = (
    "a light panel", "a ceiling light", "an electrical outlet", "a light switch",
    "a painting", "a picture frame", "a window", "an air vent",
    "a blank white wall", "a door", "a bulletin board",
)


OCR_SIDE_LEN = 320


def ocr_engine(side_len=OCR_SIDE_LEN):
    """The one OCR configuration used live and in calibration (legibility measurements depend
    on it: box heights change with the detector's input size).
    The resize limit is the setting that matters: the default scales the SHORT side up to
    736 px, ~10x slower on small crops. The angle classifier is off since crops are already
    rectified."""
    import logging
    from rapidocr import RapidOCR
    # "The text detection result is empty" is logged for every crop without text, which for
    # distant signs is most of them: keep RapidOCR to errors only.
    logging.getLogger("RapidOCR").setLevel(logging.ERROR)
    # NOTE: RapidOCR keeps use_det/use_cls/use_rec from the previous call on the same engine,
    # so every call in this repo passes all three explicitly.
    engine = RapidOCR(params={"Det.limit_type": "max", "Det.limit_side_len": side_len,
                              "Global.use_cls": False})
    logging.getLogger("RapidOCR").setLevel(logging.ERROR)   # RapidOCR resets it on creation
    return engine


def elongated_tiles(crop, max_aspect=2.0, overlap=0.25, max_tiles=8):
    """A long banner ("DINING @ B3 | EVENT HALL ... @ B4 | ION PATERSON LINK", ~10:1) would be
    shrunk to OCR_SIDE_LEN on its LONG side, its text to a few pixels, and rejected. Cut crops
    longer than `max_aspect` into overlapping near-square tiles instead; others pass whole."""
    h, w = crop.shape[:2]
    long_, short = max(h, w), min(h, w)
    if short == 0 or long_ <= max_aspect * short:
        return [crop]
    size = int(1.5 * short)
    step = max(1, int(size * (1 - overlap)))
    n = min(max_tiles, 1 + -(-(long_ - size) // step))
    starts = [round(i * (long_ - size) / max(1, n - 1)) for i in range(n)]
    return [crop[:, s:s + size] if w >= h else crop[s:s + size, :] for s in starts]


def tile_offsets(crop, **kw):
    """(dx, dy) of each tile `elongated_tiles(crop, **kw)` returns, in the same order."""
    tiles = elongated_tiles(crop, **kw)
    if len(tiles) == 1:
        return [(0, 0)]
    h, w = crop.shape[:2]
    long_ = max(h, w)
    size = (tiles[0].shape[1] if w >= h else tiles[0].shape[0])
    n = len(tiles)
    starts = [round(i * (long_ - size) / max(1, n - 1)) for i in range(n)]
    return [(s, 0) if w >= h else (0, s) for s in starts]


def _xyxy(poly, dx=0, dy=0):
    p = np.asarray(poly, dtype=float)
    return [p[:, 0].min() + dx, p[:, 1].min() + dy, p[:, 0].max() + dx, p[:, 1].max() + dy]


def ocr_lines(engine, crop):
    """[(text, conf, box, chars)] for a crop: box = [x0, y0, x1, y1] in crop pixels, chars =
    [(char, box)] (RapidOCR's single-character boxes; the arrow finder uses them to tell
    letters from arrows). Long banners are read in tiles, as OcrCheck does; overlapping tiles
    may repeat a line. Costs about the same as a plain call."""
    out = []
    for tile, (dx, dy) in zip(elongated_tiles(crop), tile_offsets(crop)):
        r = engine(tile, use_det=True, use_cls=False, use_rec=True,
                   return_word_box=True, return_single_char_box=True)
        n = len(r.txts or ())
        boxes = r.boxes if r.boxes is not None else [None] * n
        words = getattr(r, "word_results", None) or [()] * n
        for t, c, b, ws in zip(r.txts or (), r.scores or (), boxes, words):
            chars = [(w[0], _xyxy(w[2], dx, dy)) for w in ws or () if len(w) > 2 and w[2] is not None]
            out.append((t, float(c), None if b is None else _xyxy(b, dx, dy), chars))
    return out


def boosted_ocr_lines(engine, crop, side_len=OCR_SIDE_LEN):
    """ocr_lines() on a contrast-equalised (CLAHE, OpenCV's usual 2.0 / 8x8) copy, enlarged up
    to 2x when the crop is smaller than OCR's working size; boxes in the original crop's pixels."""
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    s = min(2.0, side_len / max(1, max(g.shape[:2])))
    if s > 1.0:
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    else:
        s = 1.0
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
    out = []
    for t, c, b, chars in ocr_lines(engine, cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)):
        sc = lambda bb: None if bb is None else [v / s for v in bb]  # noqa: E731
        out.append((t, c, sc(b), [(ch, sc(bb)) for ch, bb in chars]))
    return out


class OcrCheck:
    def __init__(self, min_conf=0.6, min_chars=2, side_len=OCR_SIDE_LEN, engine=None, boost=True):
        self.engine = engine or ocr_engine(side_len)
        self.min_conf, self.min_chars = min_conf, min_chars
        self.boost = boost        # second try on a contrast-boosted copy when nothing was read
        self.boosted = False      # the last call's text came from that second try
        self.last_lines = []      # [(text, conf, box)] of the last call, for the arrow finder

    def __call__(self, crop):
        self.last_lines = ocr_lines(self.engine, crop)
        self.boosted = False
        n = self._count(self.last_lines)
        if n == 0 and self.boost:
            # Faint print (light grey on white, behind glass) gives OCR nothing at all: one more
            # try on a contrast-equalised, enlarged copy. Only for crops with no text found, so
            # signs that already read cost nothing extra. Boxes are mapped back to crop pixels.
            lines = boosted_ocr_lines(self.engine, crop)
            m = self._count(lines)
            if m > 0:
                self.last_lines, n, self.boosted = lines, m, True
        lines = [(t, c) for t, c, *_ in self.last_lines]
        text = " | ".join(f"{t} ({c:.2f})" for t, c in lines) + (" [boosted]" if self.boosted else "")
        return n >= self.min_chars, n, text

    def _count(self, lines):
        return sum(len(re.findall(r"[0-9A-Za-z]", t)) for t, c, *_ in lines if c >= self.min_conf)


class ClipCheck:
    def __init__(self, model_id="openai/clip-vit-base-patch32", margin=0.0, device=None,
                 positives=POSITIVE_PROMPTS, negatives=NEGATIVE_PROMPTS):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch, self.margin, self.n_pos = torch, margin, len(positives)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(model_id).to(self.device).eval()
        self.proc = CLIPProcessor.from_pretrained(model_id)
        with torch.no_grad():   # text embeddings once, at startup
            t = self.proc(text=list(positives) + list(negatives), return_tensors="pt",
                          padding=True).to(self.device)
            self.text = self._unit(self.model.get_text_features(**t))

    def _unit(self, out):
        # transformers 4.x returns the projected embedding, 5.x a model output holding it.
        e = out if self.torch.is_tensor(out) else out.pooler_output
        return e / e.norm(dim=-1, keepdim=True)

    def __call__(self, crop):
        from PIL import Image
        img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        with self.torch.no_grad():
            px = self.proc(images=img, return_tensors="pt").to(self.device)
            emb = self._unit(self.model.get_image_features(**px))
            p = (self.model.logit_scale.exp() * emb @ self.text.T).softmax(-1)[0]
        score = float(p[:self.n_pos].sum() - p[self.n_pos:].sum())
        return score > self.margin, score


class SignFilter:
    """crop -> (keep, reason, ocr_text). `stats` counts decisions for the run summary."""

    def __init__(self, ocr=None, clip=None):
        self.ocr, self.clip = ocr, clip
        self.stats = dict(checked=0, ocr_kept=0, ocr_rejected=0, clip_rescued=0, rejected=0)
        self.last_ms = 0.0

    def __call__(self, crop):
        t0 = time.perf_counter()
        self.stats["checked"] += 1
        keep, n, text = self.ocr(crop)
        reason = f"ocr:{n} chars"
        if keep:
            self.stats["ocr_kept"] += 1
        else:
            self.stats["ocr_rejected"] += 1
            if self.clip is not None:
                keep, score = self.clip(crop)
                reason += f", clip:{score:+.2f}"
                if keep:
                    self.stats["clip_rescued"] += 1
            if not keep:
                self.stats["rejected"] += 1
        self.last_ms = 1000 * (time.perf_counter() - t0)
        return keep, reason, text
