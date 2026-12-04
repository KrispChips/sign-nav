# Arrow classifier integration (spec)

Status: agreed design, not implemented. Self-contained: meant to start a Claude Code session
in sign-nav (and a short one in sign-sim) without prior conversation. General by construction:
nothing may be tuned to one building or dataset; SiGNgapore and SiGNgapore2D are test data.

## 1. Why

sign-nav reads each sign with Gemma 4 E4B, which returns `{"entries": [{"text", "arrow"}]}`.
Its arrows are the weakest part:

| arrows, real signs | Gemma (whole sign, prompt v4) | Gemma (isolated arrow crop) | sign-sim Track A classifier (isolated arrow crop) |
|---|---|---|---|
| exact | ~75% | 93.2% | **96.9%** |
| diagonals | **0/64** | 28/56 | **55/56** |
| time per arrow | (part of the ~0.3 s read) | ~2.2 s | milliseconds |

(SiGNgapore2D, 767 hand-boxed wayfinding arrows; sign-sim `eval/README.md`.) The classifier
was trained only on synthetic crops (sign-sim `datasets/arrows_v1`, 20k). Prompting never fixed
diagonals. On SiGNgapore venue E4 (goal-sign pairs), Gemma v4 scores 52/89, and its largest
fixable error group is direction errors on signs it read: diagonals read as left/right/up,
forward read as right, and "locational" (none) given although an arrow serves the entry.

The classifier's 96.9% assumes oracle boxes. The work here: **find the arrows on the sign
crop, classify each one, and pair each arrow with the entries it serves**, then let that
direction replace Gemma's.

## 2. Design

```
sign crop (rectified, as Gemma gets it)
  |-- Gemma (unchanged): entries [{text, arrow, from, via}]
  |-- RapidOCR (already run on this crop for the cross-check): text lines with boxes
  |-- arrow finder: candidate boxes -> classifier -> arrows [{box, direction, prob}]
  '-- pairing: entries <-> OCR lines <-> arrows by layout  ->  final arrow per entry
```

Gemma keeps doing what it is good at (reading destinations, naming symbols). The geometry
(where the arrow is, which way it points, which lines it serves) moves to code.

### 2.1 Model package (from sign-sim)

sign-sim exports the classifier as **ONNX** (sign-nav already uses onnxruntime for depth; no
model class to duplicate) plus a metadata JSON:
```json
{"name": "arrows_v2", "classes": ["up-left","up","up-right","left","right",
 "down-left","down","down-right","no_arrow"], "input": [64, 64, 3], "channel_order": "RGB",
 "normalize": {"scale": 255.0, "mean": 0.5, "std": 0.25}, "context": 1.8182,
 "resize": "bilinear", "trained_on": "datasets/arrows_v2 (synthetic only)",
 "real_eval": {"exact": 0.969, "diagonals": "55/56", "boxes": "oracle"}}
```
- `context`: crop side / glyph side (sign-sim `arrowboxes.CONTEXT = 1/0.55`). A detected arrow
  box must be expanded by this ratio, square, before resizing, exactly as in training.
- Published as a release asset (GitHub Release or Hugging Face), never committed; sign-nav
  loads it by path: `--arrow-model path/to/arrows_v2.onnx` (metadata next to it).
- Class vocabulary = sign-nav `vlm.ARROWS` minus `none`, plus `no_arrow`.

### 2.2 Arrow finder (sign-nav `arrows.py`, new)

Input: the sign crop (BGR) and the OCR line boxes. Output: arrows with box, direction, prob.

v1, no new training: **proposals + classifier rejection**
1. Proposals from shape: binarise (Otsu, both polarities: light-on-dark and dark-on-light),
   connected components; keep solid shapes whose size is 0.6-3x the median OCR text height
   (arrows on signs are about cap height to twice it), aspect 0.3-3, not inside an OCR text
   box. Merge components that touch (two-part arrows, chevrons).
2. Fallback when OCR finds no text: sliding square windows at 3 scales relative to the crop's
   short side, stride 1/3 window.
3. Classify every proposal (batched, one ONNX call per sign); keep `prob(direction) >= 0.6`
   and `prob(no_arrow) < 0.4`; non-maximum suppression (IoU 0.3).
4. Arrows inside pictograms (the small arrows under an escalator icon, the up/down pair above
   a lift) are NOT wayfinding arrows: they must come out as `no_arrow` (see 2.4, sign-sim
   tasks) or be dropped by size (much smaller than the row's big arrow).

v2 (later, if v1's recall is low): a small detector (e.g. YOLO) trained in sign-sim on the
generator's exact element polygons (sign + arrow boxes), replacing steps 1-2.

### 2.3 Pairing (sign-nav `arrows.py`)

Same rules the generator uses to make labels (sign-sim `docs/phase2-plan.md`, "Pairing
rules"), applied to the read sign:
1. **Entry -> text box**: match each Gemma entry to OCR lines by fuzzy text (word-level, as
   `legibility.trigger.cross_check` does; partial lines allowed); the entry's box is the union.
   Entries with no OCR match (symbols named as places, unreadable OCR) get no box.
2. **Row rule**: an arrow whose vertical extent overlaps the entry's box by >= 50% of the
   smaller height, at either end of the row, nearest horizontally (no other text box between
   them), serves that entry.
3. **Block rule**: an arrow beside a vertical block of lines (left or right of it, within the
   block's vertical span, block lines left-aligned or right-aligned) serves every line of the
   block.
4. **Symbol entries** (`from: symbol`, no box): take the arrow of the row they sit in when
   the symbol's row can be found from the remaining non-text region; otherwise keep Gemma's.
5. A level panel ("L2" alone at the side), room plates and directory lists keep `none`.
6. `via` (escalator / stairs / lift icon between text and arrow) never replaces the arrow.

### 2.4 Decision policy (which arrow wins)

Per entry:
| Gemma says | pairing found an arrow | result |
|---|---|---|
| a direction | yes | **classifier's direction** (`arrow_source: "classifier"`) |
| a direction | no | Gemma's (`"gemma"`) |
| none | yes, by the row rule | classifier's direction (`"classifier-none-override"`) |
| none | only by the block rule | keep none (door plates sit beside unrelated arrows) |
| none | no | none |

The none-override is a separate switch (`--arrow-override-none`, default on only if it wins
on the evaluation below). Log every disagreement.

### 2.5 Where it runs in sign-nav

- After the reader returns (`main.py` `handle_read`), before the OCR cross-check and the guide:
  `entries = arrows.apply(crop, entries, ocr_lines)`. Same in `eval_signgapore.py read` and
  `vlm_eval.py`, so offline and live use one code path.
- OCR line boxes: the filter/legibility step already runs RapidOCR on this crop; keep its boxes
  and texts (today only the text is passed on) and hand them to `apply`.
- Off by default until it passes section 4: `--arrow-model` enables it.
- `reads.jsonl`: per sign, the arrows found (box, direction, prob), each entry's
  `arrow_gemma`, `arrow`, `arrow_source`. The annotated video's chat card marks entries whose
  arrow came from the classifier.
- Speech: `direction.arrow_phrase` already handles diagonals for a sign facing the user
  ("up-right" -> ahead to the right); wall-mounted signs keep left/right only. Check that
  diagonals now reaching it are phrased well.

## 3. Work items

### sign-sim (small)
1. Add pictogram-arrow negatives to the `no_arrow` class (escalator, lift up/down, stairs icons
   from `assets/icons/vertical_transport__*`; the arrows inside exit running-man icons), and
   crops cut by an imperfect finder (off-centre, too wide, half a glyph). Retrain as
   `arrows_v2`; synthetic validation only, then one real check on the hand boxes.
2. Export ONNX + metadata (2.1); publish as a release asset.
3. Provide ~20 synthetic sign crops with exact labels (entries, arrow boxes) as test fixtures
   for sign-nav (synthetic, so they can be committed there).

### sign-nav
1. `arrows.py`: load the ONNX model, `find(crop, ocr_lines)`, `pair(entries, ocr_lines, arrows)`,
   `apply(crop, entries, ocr_lines)`; unit tests on the sign-sim fixtures (finder recall/precision
   vs fixture boxes, pairing exactness, policy table above).
2. Keep OCR boxes from the existing OCR pass; wire `apply` into `main.py`, `eval_signgapore.py`,
   `vlm_eval.py`; `--arrow-model`, `--arrow-override-none`; logging as in 2.5.
3. Evaluation (section 4), then decide the defaults.

## 4. Evaluation and acceptance (fixed before any real score is seen)

Test data is scored once per version; nothing is tuned on it.

1. **Finder alone** (SiGNgapore2D sign crops vs sign-sim's private hand boxes): arrow recall and
   precision at IoU >= 0.3, and direction accuracy of matched arrows (end to end, not oracle).
2. **Sign reading** (`vlm_eval.py` on SiGNgapore2D): arrow exact, within 45 deg, diagonals,
   text recall, invented entries; Gemma alone vs Gemma + classifier.
3. **Goal pairs** (`eval_signgapore.py`, E4, official and guide metrics): vs 52/89, with the
   error-group table (no reading / direction / locational / escalator / diagonal).
4. **Held out**: one more SiGNgapore venue (E1 or E3) and the US building photos, once, at the end.
5. **Live**: added time per sign (target < 50 ms), no change to frame rate.

Pass (to make it the default):
- sign reading: arrow exact **+10 points** over Gemma alone; diagonals **>= 70%**; text recall
  and invented entries unchanged (within 1 point / 0.02 per read);
- goal pairs E4: **+5 pairs**, no new error group;
- finder: recall >= 85% at precision >= 85%.
If the finder misses the bar while oracle boxes work, go to the v2 detector before tuning rules.

## 5. Risks

| risk | mitigation |
|---|---|
| finder picks pictogram arrows or letters (V, A, >) | `no_arrow` negatives; size rule vs row arrow; OCR text boxes excluded |
| wrong pairing on dense signs | fall back to Gemma's arrow when the rules don't apply; log disagreements |
| crops differ from training (context ratio, rectification) | metadata carries the context ratio; fixtures exercise the same crop path |
| none-override on door plates | only by the row rule; separate switch, measured |
| over-trusting the classifier | per-arrow prob threshold; Gemma's arrow kept when unsure |

## 6. Out of scope (later)
Pictogram classifier (same pattern: find icons, classify, name the place; `via` qualifiers),
the v2 detector, fine-tuning Gemma (sign-sim Phase 7 check 2 retry).

## 7. Small arrows on real signs (2026-12-02, DEV data only)

Real DEV set: the 22 sign-sim reference photos, 28 hand-boxed wayfinding arrows (21 up, 4 left,
3 right, no diagonals), via `scripts/dev_photo_arrows.py` (Grounding DINO crops as the app makes
them; DINO missed the sign around 7 of the 28 arrows). SiGNgapore2D was not touched.

- Shrinking crops tests nothing: the detector letterboxes every crop to 640, so what decides a
  find is the arrow's size *at the detector input*. On wide signs most of that square is padding:
  21% of SiGNgapore2D arrows (labels only) are < 20 px there, our dev arrows 36-54 px. "wide"
  crops (more real photo around the sign) recreate that.
- **Rect input** (`ArrowDetector(text_target=45)`, dynamic-shape ONNX): crop scaled so the median
  OCR text line is 45 px, padded only to the stride, longer side <= 1280. Arrows are ~1.36x the
  text-line height (1.09-1.65). Crops without OCR text fall back to the square letterbox.
- **Scale-match augmentation** (sign-sim `make_arrowdet_dataset.py --scale-match 0.5`, after
  Yu et al., WACV 2020): half the arrow signs get a wider, lower-resolution view so the median
  arrow is 8-30 px at the 640 input. arrowdet_v2 = same seeds as v1 with it on (arrows < 20 px at
  input: 8.5% -> 37.5%).

Found, at 0.25 (directions: 0 wrong in every setting):

| arrow px at input | v1 square | v1 rect | v2 square | v2 rect |
|---|---|---|---|---|
| 14 (wide) | 48% | 86% | 76% | 100% |
| 20 (wide) | 95% | 100% | 98% | 100% |
| 28 (wide) | 97% | 100% | 97% | 100% |
| distinct false-arrow spots | - | 4 | - | 13 |

Lowering v1's threshold to 0.05 only lifted 14 px to 62%: resolution, not threshold. v2's false
arrows: 6 map arrows (north arrows, "Guest Entrance" legend/markers - sign-sim draws no maps),
3 room numbers at 8-12 px, 4 one-offs. Synthetic dev b00-b09: v1 = v2 (772/774 right, 0 false).

**Parked** (user, 2026-12-02: demo first; the arrow step stays OFF by default). Next, together
with reading building maps: sign-sim draws maps/legends/north arrows as unlabelled negatives ->
arrowdet_v2.1, then conditional tiling for crops without OCR text, then score once on
SiGNgapore2D (finder, vlm_eval, E4) and the held-out venue.
