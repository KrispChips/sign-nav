# sign-nav

Reads wayfinding signs through Ray-Ban Meta glasses for blind and low-vision walkers, guides
toward a goal the user names, and keeps a small memory of the walk. The user stays in charge:
sign-nav says what the signs say and what it has seen, not what to do.

```
glasses ──Bluetooth──► phone app (android/) ──Wi-Fi / Tailscale / USB──► PC (all the work)
   ▲   camera, head motion, voice                                            │
   └──────────── speech + earcons, played on the glasses ◄───────────────────┘
```

On the PC (`sign-nav`, `src/signnav/main.py`):

```
frame ──► Grounding DINO ──► tracker (best sighting per sign) ──► OCR / CLIP filter ──┬─► door plate? plain OCR
                                                                                      └─► Gemma 4 E4B (Ollama) on the rectified crop
                                                                                                │
      goal (asked by voice at start-up) ──► target parser + sign matcher ──► guide ◄────────────┘
                                                                              │
frame ──► Depth Anything V2 ──► hallways / entrances / open areas ──► walk memory (junction graph) ──► what gets said
```

Status (December 2026):

- **Works live** on the glasses through the phone app, and on recorded walks (video files or
  `sign-nav-record` folders with the glasses' motion).
- **Step 1, goal guidance** (`docs/step1-goal.md`): done. Voice is the main input.
- **Step 2, memory of the walk** (`docs/step2-memory.md`): graph, signs into the graph, junction
  earcon + sign hints, "where am I" / "what's here" are built. A recorded re-walk of the demo
  route with motion is still to do; step counting isn't in yet.
- **Arrow classifier** (`docs/arrow-classifier-integration.md`): built, **off by default**; it
  missed its acceptance bars and is parked until sign-sim's detector learns map negatives.
- **Legibility estimator**: built, **off in live runs** (no `legibility_calib.json`); signs are
  read at their best sighting instead.
- Glasses gestures (DAT Inputs) delivered no events on the current firmware; the phone's
  **Read it** button and voice cover the same commands.

## Repository layout

```
src/signnav/       the package: live loop (main.py), perception, guide, walk memory, legibility/,
                   evaluation/ (Gemma reading eval, SiGNgapore goal pairs)
scripts/           standalone tools: replays, scoring, arrow evals, fake phone, camera calibration
tests/             pytest suite (helpers: corridor_world.py, sg_dataset.py, render.py)
config/buildings/  optional room-numbering overrides per building
docs/              specs and results (LIVE, step1-goal, step2-memory, arrow classifier)
android/           the phone app (glasses stream, speech, earcons, voice, motion)
notebooks/         prompt playground (local)
data/              inputs, not in git: datasets, data/videos/walk.mp4, data/recordings/
runs/              outputs, not in git: debug dirs, annotated videos, eval runs
```

Modules (under `src/signnav/`):

| Module | Role |
|---|---|
| `main.py` | the loop: sources, perception, guide, memory, speech, debug logs, annotated video |
| `sources.py`, `record.py`, `live.py` | frames (video, stream, recording), undistortion, IMU / glasses motion; recording walks; phone links (speech, input, yaw) |
| `pipeline.py` | frame hub: depth thread and sign loop run side by side |
| `detector.py`, `tracker.py`, `rectify.py` | open-vocabulary sign detection, tracking + best sighting, perspective rectification |
| `signfilter.py` | OCR + CLIP check of each track's crop before Gemma |
| `plates.py` | simple door plates read with plain OCR, no Gemma |
| `vlm.py` | Gemma via Ollama, prompt versions, JSON output |
| `arrows.py` | arrow finder / classifier from sign-sim (off by default) |
| `direction.py` | bearing, heading, wall-sign arrow mapping |
| `targets.py`, `entries.py`, `matcher.py`, `roomid.py`, `facilities.py` | goal parser + sign matcher, any room numbering |
| `goal_intake.py`, `spoken_numbers.py`, `commands.py` | asking for the goal, "two fourteen" -> 214, what the user's words mean |
| `guide.py` | per read: speak, ask, note, or arrival |
| `intersection.py`, `intersection_replay.py` | hallways, entrances, open areas from monocular depth; offline replay |
| `memory.py`, `narrate.py` | step-2 junction graph of the walk; what gets said from it |
| `annotate.py` | the side-by-side annotated video |
| `legibility/` | when a sign is legible enough to read (not used live, see below) |
| `evaluation/` | Gemma reading eval (`vlm_eval`), SiGNgapore goal pairs (`eval_signgapore`) |

## Setup (PC)

```bash
pip install -e ".[dev]"         # the signnav package + pytest; adds the sign-nav and sign-nav-record commands
ollama pull gemma4:e4b          # ollama must be running
python -m pytest                # tests
```
Scripts in `scripts/` and the evaluations (`python -m signnav.evaluation.vlm_eval`, ...) use the
installed package, so install it once per environment.
Install torch for your GPU first (https://pytorch.org/get-started/locally). RTX 50-series
(Blackwell) cards need a CUDA 12.8+ build, e.g. `--index-url https://download.pytorch.org/whl/cu130`;
older builds like cu126 load but fail on the first GPU op. The detector then falls back to CPU.

Grounding DINO tiny, CLIP ViT-B/32 and Depth Anything V2 small (int8 ONNX) download from
Hugging Face on first run. RapidOCR's models ship inside its wheel. A GPU helps a lot (CPU works, slowly).
The arrow classifier and detector (optional) come from the sibling `../sign-sim` checkout.

## Quick start

**Live, with the glasses**: build and install the phone app, start the stream, then on the PC
(full walkthrough, protocol and troubleshooting in [`docs/LIVE.md`](docs/LIVE.md)):
```powershell
sign-nav --source http://<phone>:8080/frames.mjpg --speak-to <phone>:9002 --imu-from <phone>:9003 --hfov 70 --out-video live.mp4 --show
```
Once everything has loaded it asks "Where would you like to go?". Say a room number, a name, or
both, confirm with "yes", and walk. `--goal 214` skips the question; `--announce all` reads
every sign, no goal.

**Record a walk, replay it later** (same frames, same glasses motion, one clock):
```powershell
sign-nav-record --phone <phone> --note "entrance to 014-190"   # say "mark" or press Read it at junctions
sign-nav --source data\recordings\<folder> --hfov 70 --no-tts --out-video replay.mp4
```

**A plain video** (no motion; `scripts/visual_yaw.py` can estimate yaw from the video):
```bash
sign-nav --source data/videos/walk.mp4 --hfov 69 --goal 014-190 --no-tts --out-video guided.mp4 --commands
```
`--commands` lets you type what the user would say. Without the phone at all,
`scripts/fake_phone.py` stands in for it (a line is speech; `!button`, `!select`, `!capture`,
`!nav left` are buttons and gestures).

### Other cameras

Any stream or file OpenCV opens works as `--source` (an RTSP URL, a webcam index, an iPhone
video recorded as H.264 "Most Compatible" with the 0.5x lens). IMU from a CSV (`--imu`, columns
`t,yaw_deg` or `t,gyro_z`, `--imu-offset`, `--gyro-sign -1` if yaw decreases turning right) or
UDP JSON `{"yaw_deg": 12.3}` (`--udp-imu 9001`).

Calibrate a camera once from a checkerboard video at the recording resolution and orientation:
```bash
python scripts/calibrate.py --video board.mov --cols 9 --rows 6 --square 0.025 --out glasses.npz
```
then pass `--calib glasses.npz`. Without it set `--hfov` (glasses ~70 in portrait); bearings,
rectification and hallway widths depend on it.

## Guidance to a goal (`guide.py`, `goal_intake.py`)

Only what helps reach the goal is spoken. Any numbering works without setup (`014-190`, `A140`,
`C2.15`, `1200`, a name; spoken numbers like "two fourteen" too); `--rule` picks a YAML override.
After the goal it asks what the user already knows about the way and never overrides it: a
sign that disagrees is said with "You said ...; it's your call". Wording says what signs say,
not what to do. Per OCR-confirmed read the guide (spec in `docs/step1-goal.md`) decides:
**spoken** (the goal, a range / building / wing / floor containing it, a lift when it's on
another floor, matching arrows that disagree), **arrival** (the goal's own plate; guidance
stops), **asked** ("Sign on your left. Want to hear it?"), or **noted** (safety signs, other
rooms' plates; kept for the memory).

Voice commands (recognised on the phone, meaning decided on the PC in `commands.py`): "read it"
/ "yes" (the offered sign, or the newest one read), "repeat" / "what was that", "I usually go
left" (kept as the user's route knowledge), "stop guiding", and from the memory "where am I",
"what's here", "which way did the sign say", "more detail" / "less detail". The **Read it**
button and a glasses tap do the same as "read it". Speech the PC can't place (someone else
talking) is ignored unless it has just asked a question.

Decisions go to `runs/debug_out/reads.jsonl` (`guide` field), inputs and answers to `guide.jsonl`.
Replay recorded reads through the guide in seconds (no video, GPU or Gemma):
```powershell
python scripts/guide_replay.py --goal 014-190                     # every run in runs/debug_out/reads.jsonl
python scripts/guide_replay.py --goal A140 --run 7 --all --say "5:it's on the left"
```

## Memory of the walk (`memory.py`, `narrate.py`)

Step 2 (spec: `docs/step2-memory.md`): a topological graph built while walking. Junctions,
entrances and open areas from the depth detector are nodes; the walked corridors between them
are edges, oriented by head yaw; signs and room plates are attached to the node and way out
they point to, as votes for the goal. `memory.json` in the debug folder holds the graph;
`--no-memory` turns it off.

What gets said (Brief by default, "more detail" for Detailed): at a junction a short
**earcon** plays instead of "Hallway left."; once signs clearly say which way the goal is (at
least two, more than any other way) one hint follows, e.g. "Signs said 214, left." Ties are
"signs disagree"; nothing is said when the votes aren't there.

Offline, from a run's logs (`route_score.py` reports wrong hints apart from silences: a
wrong direction is costly, silence is cheap):
```powershell
python -m signnav.intersection_replay replay runs/walk_depth.npz --json data/walk_events.json   # junction events
python scripts/visual_yaw.py data/videos/walk.mp4 --hfov 69 --out data/walk_yaw.csv             # yaw, if the walk has no IMU
python scripts/memory_replay.py --yaw data/walk_yaw.csv --events data/walk_events.json --reads runs/debug_out/reads.jsonl --goal 014-190 --sketch graph.png
python scripts/route_score.py --route data/walk_route.json --yaw data/walk_yaw.csv --events data/walk_events.json --reads runs/debug_out/reads.jsonl
```

## Door plates (`plates.py`)

Every tracked sign's current view is OCR'd (~10 ms). A view with exactly one confident room ID,
at most two short names, no arrow and not cut off at the frame edge, seen that way on
`--plate-views` (2) views in a row, is read right there without Gemma. Small plates used to
leave the view before the tracker's quality bar was met. `--no-fast-plates` sends them to Gemma.

## Arrows (`arrows.py`, off by default)

Gemma gets about 70% of arrows right and almost never reports diagonals. `--arrow-model auto`
adds sign-sim's arrow classifier (with `--arrow-detector auto`, its YOLO arrow detector):
arrows found on the sign are paired with Gemma's entries and decide whose arrow wins
(`--arrow-unsure gemma|unclear`), and unsettled arrows are looked at again on closer views.
It improved arrows on SiGNgapore2D but missed the acceptance bars set in advance, so it stays
off. Results and next steps: `docs/arrow-classifier-integration.md`.

## Distractor filter (lights, outlets, paintings, ...)

Three stages, cheapest first. Stages 2-3 run once per track, on its best rectified crop,
right before the Gemma call:

1. **Distractor prompts** (`detector.py`): phrases like "ceiling light", "electrical outlet",
   "painting" are appended to the Grounding DINO prompt, and boxes labelled with them are
   dropped before NMS. A merged label such as "sign picture frame" is kept: only labels with
   a distractor word and none of sign/plate/number are dropped. Add phrases to `DISTRACTORS`
   one at a time and check recall after each (`--no-distractor-prompts` to compare); phrases
   close to the targets, like "poster" or "door", can steal real signs.
2. **OCR** (`signfilter.OcrCheck`, RapidOCR = PP-OCR det+rec on ONNX Runtime): keep if lines
   with confidence >= 0.6 hold >= 2 letters/digits ("B2" passes, an outlet read as "O" doesn't).
   The detector resize limit is set to `max` 320 (default `min` 736 was ~10-90x slower on
   crops) and the angle classifier is off, since crops are already rectified.
3. **CLIP ViT-B/32** (`signfilter.ClipCheck`), only for OCR rejects: rescues symbol-only
   signs (restroom, exit, elevator, stairs pictograms). Keep if P(sign prompts) - P(distractor
   prompts) > `--clip-margin` (0). Prompt lists are at the top of `signfilter.py`.

A rejected track can be retried once its best quality beats the rejected one by 30%, at most
two attempts in total (a far, unreadable real sign gets a second look up close).

Tuning: run a few corridor walks, then go through `runs/debug_out/rejected/` by hand.
Real signs there mean the filter is too strict: lower `--ocr-min-chars` or `--clip-margin`.
Distractors reaching Gemma (`track*.jpg`) mean add them to the prompt lists.
Recall matters more than precision: when in doubt, set the thresholds to keep.
`--no-clip` runs OCR only, `--no-filter` turns stages 2-3 off.

## Target parser and sign matcher

Given what the user asked for and what the VLM read off a sign: does this sign help, and how?
Pure Python (no I/O except loading a building config, no ML; `rapidfuzz` for fuzzy text).

```python
from signnav.targets import load_rule, parse_target
from signnav.matcher import Context, match_sign

rule = load_rule("multi_building")                 # config/buildings/multi_building.yaml
target = parse_target("014-100", rule)             # building 14, room 100, floor 1
m = match_sign(target, [{"text": "014-100 to 014-150", "arrow": "right"},
                        {"text": "Building 15", "arrow": "left"}],
               rule, ocr_text="014-100 TO 014-150 BUILDING 15", context=Context(user_floor=1))
m.level, m.arrow, m.confidence      # MatchLevel.RANGE, "right", 0.95
m.contradictions                    # "Building 15" <- left: rules that direction out
print(m.explain())
```

- **Targets**: rooms ("room 214", "014-100", "#04-03B"), facilities ("restroom", "exit A"),
  areas ("zone B"), buildings, floors, or names ("radiology", matched fuzzily against `aliases`).
- **Entries**: normalized (NFKC, dashes, filler words like ROOM/RM/# stripped when a number
  follows, OCR digit repair inside mostly-digit tokens only), split on `, & AND / +` (but not
  when every part is just a name, e.g. "CAR PICKUP/DROPOFF"), then typed in this order:
  RANGE, ROOM, BUILDING, FLOOR, AREA, FACILITY, NAMED, UNKNOWN. Room IDs are found with the
  building's regex before looking at connectors, so "014-100" is a room, not 14 to 100.
- **Levels** (best first): EXACT, RANGE, AREA, BUILDING, FLOOR, NAMED, SUBGOAL (elevator /
  stairs / escalator when the target is on another floor), NONE. **Contradictions** (a
  different building, a range on the target's floor without it, a different floor, another
  zone/wing, EXIT B for EXIT A) are listed separately for routing.
- **Combining**: best level wins; among ties the narrowest range / closest text is reported,
  and ties pointing different ways set `ambiguous`. A locational EXACT entry sets `arrived`,
  a locational BUILDING sets `inside_building`. If the matched text isn't in the OCR text
  (partial ratio < 80) the confidence is halved: get closer and re-read.
- **Arrows**: `entries.canonical_arrow()` maps dataset words to the VLM vocabulary
  (straight -> up, straight-left -> up-left, locational -> none).
- **Any building, no config** (`roomid.py`): `rule_for_goal(goal)` reads the goal's written
  form (`014-190`, `A140`, `C2.15`, `1200`, `120B`, `L3-07`, `#04-03`) as a shape and builds the
  rule from it, so signs are read the goal's way: `14-100` is building 14 room 100 for goal
  `014-190` but rooms 14 to 100 for a plain-number goal; a plate missing the goal's prefix or
  building (`190`, `140`) is a partial match (confidence x0.6 until `Context` knows the
  building / wing); a different prefix (`B140` for `A140`) contradicts. Floors guessed from
  room numbers are hints only: their contradictions are marked `weak`. Named goals use a
  no-hint rule (different digit counts = building-room, equal = range).
- **Building configs** (optional overrides): `default` (214, 1204 = floor 12, B12 = floor -1),
  `multi_building` (014-100), `singapore_units` (#04-01, #B1-05); `rule_for_goal(goal, override=...)`.

Tests: `python -m pytest`. Parser and matcher tables, 40 hand-written signs with expected
results (`tests/data/synthetic_signs.json`), pinned edge cases with the deferred ones skipped
and explained, and a dataset test on SiGNgapore2D ground truth. The GT isn't copied here (its
repo has no license file): clone https://github.com/AdaCompNUS/sign-understanding next to this
repo or set `SIGN_UNDERSTANDING_GT`; without it that test is skipped. Full report:
`python tests/sg_dataset.py`. Current numbers (205 signs, 1262 entries): UNKNOWN 1.3% (bare
"1"-"4", "A", "B"), 49/50 hand-labelled types right (the miss: "F01-11 TO F01-33", a unit
format no config covers yet), self-consistency 100% (1241 targets), 0 false EXACT/RANGE on 553
negatives. Self-consistency only shows the matcher finds an entry when asked for it; it is
not a measure of parsing accuracy (that's what the hand labels are for).

## Reader prompts (`vlm.py`, `evaluation/vlm_eval.py`)

From 3479 entries whose text Gemma read in the calibration run: arrows were right 62% of the
time. Diagonals are almost never reported (up-left right 2%, read as left 46%); labels of this
place such as floor markers "L2" get an invented arrow (20% read as up); left/right confusions
(18% / 9%). Signs whose entries share one arrow: 76%; signs whose entries point different
ways: 59%. Angle and distance barely matter, so this is the reader, not the pipeline. Answers
are unstable (only 18% of entries get the same arrow in every view) but correlated within a
sign, so majority votes help little (3 reads: 64.7% -> 68.4%).

`vlm.py` has prompt versions (`--prompt`): `v1` (original), `v2` (arrow glyph key, diagonals kept, one
arrow can serve several lines, "none" for labels of this place incl. floor markers), `v3`
(list the arrows first with where they are, then entries reference an arrow id), `v4` (the
default), `v5` (escalator ways, symbols as places), `v6` (v4 with worked examples). Compare:

```powershell
python -m signnav.evaluation.vlm_eval --gt data\SiGNgapore2D\gt\gt_annotation.json --images data\SiGNgapore2D\images --prompts v1 v2 v3 --cache runs\calib_runs\v1\cache
```
Result (80 signs x 2 views): v4 is the default. v1 / v2 / v4: arrows exact 70.9 / 75.4 /
74.7%, within 45 deg 77.2 / 84.0 / 83.2%, "none" 67.3 / 81.0 / 87.5%, text recall 62.3 / 65.2 /
65.8%, annotated pictograms reported 10.6 / 9.7 / 25.5%, translations returned 5 / 25 / 0.
v4's extra unmatched entries are mostly real unannotated text (distances, "AED") and
pictogram names; genuinely made-up ones ("Steven Medicine Center") are as rare as with v1.
Not solved by prompting: diagonal arrows (~0-2% for every prompt, reported as left/right)
and signs whose entries point different ways (~73%); hence the arrow classifier work above.
`--think` lets Gemma reason first: ~5 points better arrows, ~10x slower.

It reads each calibration sign at its closest view from two angles (the same views as the
calibration run, so v1 comes from its cache), and prints text recall, arrow accuracy (exact and
within 45 degrees), split by one-arrow vs mixed-arrow signs, straight / diagonal / "none", the
share of entries given the same arrow from both views, and invented entries per read. Add
`--model <ollama tag>` to try a larger model.

## Legibility estimator (`legibility/`)

Decides, per sighting, whether a sign's text is large enough to read now and, if not, how
much closer to get. `main.py` uses it when `legibility_calib.json` exists (`--legibility` for
another path, `--no-legibility` to ignore it); otherwise each sign is read at its best
sighting. **Live runs currently go without it**: a refit tested on a `walk.mp4` replay spoke
7 signs against 47 without it (most tracks stuck at "get closer"), so the file is not kept.
The read delay was cut through the tracker instead (`--patience 0.3`, `--lost-after 0.5`).
Check recall on a walk replay before turning it back on. With a calibration, the overlay shows
measured text height / threshold and the trigger's decision ("closer x1.8", "read", "face
sign"), and per-sighting decisions go to `runs/debug_out/legibility.jsonl`.

- `measure.py` (Part A): from the rectified crop, the OCR **detector** (no recognizer, same
  320 px settings as the filter) finds text lines. Line height = width at half maximum of the
  row-contrast profile inside each box, in **source pixels** (the crop is resampled to source
  scale first, so an enlarged crop gives the same number). `h_p25`, `h_med`, `n_lines`,
  `sign_px` (true shorter side), `angle` (from frontality), `sharpness`.
- `degrade.py` (Part B): plane rotation (0/30/50/70 deg), log-spaced area downscale, Gaussian +
  (half the time) motion blur, noise, JPEG 60-85; seeded per sample; output is a camera image +
  box + K that goes through the live `rectify -> measure` path.
- `calibrate.py` (Parts C-E): `run` degrades signs, reads each sample (cached by image + prompt
  hash, early stop after two zero-recall scales), writes `samples.jsonl`; `fit` writes
  `legibility_calib.json` + plots. Real-footage rows with the same fields can replace the
  synthetic ones later without touching the model.
- `model.py` (Part F): `is_legible`, `scale_needed`, `steps_closer(m, d_now, step_len=0.7)`,
  `blocked_by_angle`, with log interpolation between angle bins.
- `trigger.py` (Part G): median of 3, read when legible in 2 of 3 + sharp enough + not blocked;
  failed OCR cross-check -> threshold x1.3 and approach; 2 failures -> unreadable; max 3 reads.
- `simulate.py` (test 6): constant-speed approaches through the live path + trigger + reader.

Differences from the plan, found while building it:
- Line height is the half-maximum width inside each detector box, not the box itself. The
  box is padded and grows with blur: small blurred text read 35-40% too tall; half-maximum
  width tracks the truth within 10% from 8 px up on rendered signs.
- Boxes taller than 85% of the sign are dropped: with tiny text the detector sometimes
  returns one box around the whole sign, which made far signs look *more* legible.
- Thresholds are stored in live-measurement units (the accuracy curve is fitted on true
  height, then converted through the fitted live-vs-true relation), per angle.
- Two floors per angle: the detection floor (below it text often isn't found) and the
  accuracy floor (below it detected measurements stop being within 20%). The model trusts
  measurements above the accuracy floor; detected text below it counts as not legible.
- No-text fallback: a sign with no detected text is read as a pictogram only once it is as
  large as text signs are when their text gets detected (also fitted), so far-away text signs
  don't fire a premature read.
- Hallucination check uses the rate above each sign's full-resolution baseline: SiGNgapore2D
  only annotates navigational cues, so other real text on a sign isn't an invention.
- RapidOCR keeps `use_det/use_cls/use_rec` between calls on the same engine; every call in
  this repo now passes all three (regression test in `tests/test_measure.py`).

### Running the calibration (on the PC, needs Gemma via Ollama)

Download SiGNgapore2D (link in https://github.com/AdaCompNUS/sign-understanding, the
`dataset.zip` holds `images/` and the ground-truth JSON) and unzip it to `data\SiGNgapore2D`.

```powershell
python -m pip install -e .
# ~80 text signs + all symbol-only signs, 8 scales, 4 angles; early stopping keeps it to
# roughly 1500 Gemma calls (about an hour on an RTX 5060 Ti). Reruns are served from the cache.
python -m signnav.legibility.calibrate run --gt data\SiGNgapore2D\gt_annotation.json --images data\SiGNgapore2D\images --reader gemma --out runs\calib_runs\v1
python -m signnav.legibility.calibrate fit --samples runs\calib_runs\v1\samples.jsonl --out legibility_calib.json
# test 6: 20 simulated approaches with Gemma
python -m signnav.legibility.simulate --calib legibility_calib.json --gt data\SiGNgapore2D\gt_annotation.json --images data\SiGNgapore2D\images --reader gemma --signs 20 --out runs\sim_runs\v1
```
`fit` prints, per angle, Gemma's plateau (the share of text it reads even when big), the
threshold in true and live pixels, text accuracy above it, the hallucination rate there (and
its baseline), and arrow accuracy; plus both floors and the estimator error. Plots are saved
next to the JSON. `--target` is a fraction of the plateau (default 0.9: the threshold is where
getting closer stops paying off). The simulation reports final recall against the reader's
own ceiling at the closest view, for text and for text + arrow.

What the first real run (80 signs, 1615 Gemma reads) showed, and what changed because of it:
- SiGNgapore2D boxes are [centre x, centre y, w, h]; crops were offset until fixed.
- Gemma 4 E4B reads ~80-85% of annotated text even when it is large, so a fixed 90% target
  blocked every angle. Thresholds are now relative to the fitted plateau.
- Arrow errors (left/right swaps, "up" read as "right") don't shrink with size: ~60% of arrows
  right when the text is read. Legibility is fitted on text; arrows are reported separately
  and need their own fix (prompt / arrow handling), not a closer view.
- Most "hallucinations" were formatting ("TE 14"), partial reads or real unannotated text. An
  entry is now invented only if it is unrelated to every annotation.
- Live `h_p25` overstates legibility while small lines haven't been detected yet (the larger
  lines survive the distance): at the same measured height, text accuracy was 0.40-0.46 with
  lines still missing vs 0.56-0.65 with all lines visible. The trigger now waits until the
  line count stops growing, and the live-unit conversion uses only all-lines-visible samples.
  The estimator is still the weakest part (~39% median error with all lines visible).
- The "box taller than 85% of the sign" filter only applies to signs under 48 px: many
  dataset boxes are drawn tightly around one line, whose text really is sign-height.
- Thresholds from that run (text): 0 deg 23 px, 30 deg 29 px, 50 deg 33 px, 70 deg 58 px (true
  height); plateau 75-86%; hallucination at threshold 3-4% vs baseline 0.2-1.3%.
- Far away, almost every detection was not text (24 of 25 at scale <= 0.16, true text < 4 px)
  and measured as large text, firing failed reads: only lines the recognizer reads count now.
  The estimator error with all lines visible dropped from 38% to 28% median.

Simulated approaches with Gemma (20 reachable signs, 4 angles, walk + 4 close sightings):
1.05 reads per sign; text recall 67% vs the reader's 78% ceiling at the closest view (text +
arrow 50% vs 64%). The remaining text gap came from three signs, all read at full size:
two were Gemma's run-to-run variation at the same scale as the ceiling view, one failed the
OCR cross-check during the final close views and the walk ended before a second read. None
were premature. Not met: the plan's absolute targets (90% recall, estimator within 20%),
which this reader and this single-sighting estimator can't reach.

Dry run without Gemma or the dataset (OCR stand-in reader, rendered signs; output is marked
`dry_run` and is NOT a calibration): `--synthetic 12 --reader ocr` on `run`, then `fit` and
`simulate --synthetic 20 --reader ocr`. Here: 0.85 reads/sign, 79% final recall vs a 94%
reader ceiling, which says nothing about Gemma: the stand-in's cross-check can't fail.

## Hallways, entrances and open areas (`intersection.py`)

What gets detected (with the walk memory on, a hallway is an earcon plus any sign hint, see
above; these sentences are what Detailed mode and `--no-memory` say):
| event | when | said |
|---|---|---|
| hallway | a gap in a side wall at least `--hall-min` (1.4 m) wide: another corridor | *"Hallway ahead on your left."*, *"Hallways cross ahead, on both sides."*, *"Hallway ends ahead; it goes left and right."* (T, wall ahead), *"Hallway turns left ahead."* |
| entrance | a gap 0.6-1.4 m wide: a doorway | shown and logged; spoken only with `--speak-entrances` |
| open side | a gap over 5 m long: a lounge or atrium along one side | *"Open area ahead on your right."* |
| open area | no walls near either side, or both sides open at once | *"Open area ahead."* / *"Entering an open area."*, *"Leaving the open area."* |

How: each depth map becomes a top-down scan at eye height, one point per image column, in
metres. The floor at the bottom of the image sets the scale (it is `--eye-height` below the
camera). The depth model's unknown offset comes from the vanishing point: in inverse depth
each wall parallel to the corridor is a straight line through it, where the true value is
zero. The vanishing point is the centre of the farthest region; candidates (each cleanly seen
wall extended to it, and the two walls' crossing) are tried and the one both walls fit best
through wins. Walls are then fitted through it, one parameter per side, so cabinets and door
frames can't tilt them (pillars and cabinets sit inside the line, recesses less than 0.45 m
behind it, so neither is a gap); a gap is a run of columns seeing well past the
wall, and its width along the wall is measured from the rays at its two edges. Each gap is
tracked over frames; it's classified from close measurements (precision depends on the
viewing angle), then announced once.

On synthetic walks (`tests/corridor_world.py`: doorways into rooms, side hallways 2-3 m wide,
a crossing, a T, pillars + recesses + a cabinet, a lounge, a lobby; with depth noise, head
sway, walking off-centre, head pitch, a wide landscape lens, the wrong eye height):
182/192 walks give exactly the expected announcements. Misses: T junctions passed off-centre
(only one side announced); walking off-centre into a lobby or past a lounge with a wide lens
gives "Open area on your right" / "Open area ahead" instead of the other.

**On a real Meta glasses walk** (lobby, long corridor with glass offices, left turn; 90 s,
`--hfov 70`, labelled by the walker): every announcement correct, none false. Lobby
entered at 1.8 s and left at 29.4 s as the corridor starts (head turns in between don't end
it); entrance left at 31 s (the lactation room door); hallway right at 64 s (Biointerfaces
Institute); hallway left at 73 s (where the walk turns); entrance right at 84 s (the lab door).
Missed: a narrow path at 50 s mostly hidden by a pillar. Corridor width measured 1.6-2.1 m.
Before the vanishing-point fit, the same walk gave 1 correct, 9 false and 5 missed (cluttered
walls tilted the fit and made the corridor read 2-8 m wide).

What the geometry implies on the glasses (about +-35 deg to each side in portrait): a side
hallway is only seen obliquely, from about 3 m before it until about 1.4 m before it, so it
is announced shortly before you reach it, from 2-3 measurements. At ~1.4 processed frames/s
(the full pipeline on the PC) that's one or two; the depth model alone runs much faster, so
for live use run it on every frame (see Known limits).

Not handled by depth: **glass**. The depth model sees through glass walls and windows, so a
glass office front looks like a gap (an entrance or an open side). That needs an image cue.

Tuning on a recorded walk without the video, with `intersection_replay.py`:
```powershell
python -m signnav.intersection_replay dump --source data/videos/walk.mp4 --hfov 69 --out runs/walk_depth.npz   # PC, once
python -m signnav.intersection_replay replay runs/walk_depth.npz --sheet events.jpg --video replay.mp4
python -m signnav.intersection_replay replay runs/walk_depth.npz --labels walk_labels.json
```
The dump (~15 MB for 90 s) holds small depth maps and thumbnails; replays take seconds
and need no GPU. Labels are times in the video, e.g.
`{"hallway": [[31.5, "right"]], "entrance": [[40, "left"]], "open_area": [[0, 12]], "open_side": [[65, "right"]]}`;
`replay` prints correct / false / missed per kind. Knobs: `--eye-height`, `--hall-min`,
and the `PlaceTracker` / `find_gaps` defaults.

Depth updates pause while the head is turned more than 25 deg from the walking direction (needs
the IMU), since the image edges are then not the sides of the hallway.

**Runs in its own thread** (`pipeline.py`). Grounding DINO takes ~0.7 s a frame, the depth
model a fraction of that; in one loop, hallway detection ran at DINO's ~1.4 frames/s, which
live gives a side hallway one or two looks. Now a frame hub feeds two consumers: the depth
thread at `--depth-fps` (default `--fps`) and the sign loop at `--fps`.
- Live source: each takes the newest frame it hasn't seen, so neither waits for the other.
- Video file: each gets every one of its frames in order, so the results equal the single
  loop's (and `intersection_replay.py`'s); the run finishes sooner because the two overlap.
Speech, the chat log, logs and the video stay in the main thread, which picks up depth results
up to its current frame. The status line shows the depth rate; at the end it prints
`[depth] N frames, X/s, Y ms each`. At startup `[depth] on the GPU` / `on the CPU` says where
the model runs (for the GPU: `pip uninstall onnxruntime && pip install onnxruntime-gpu`).
`--no-depth-thread` restores the single loop. A higher `--depth-fps` (e.g. 10) gives more
looks per gap but decisions come sooner, e.g. a crossing may be announced side by side
("Hallway ahead on your right." then "Hallway on your left too.").

## Annotated video

```bash
sign-nav --source data/videos/walk.mp4 --hfov 69 --no-tts --out-video annotated.mp4
```
Left: the video with sign boxes (orange = still collecting sightings, green = sent to Gemma,
red = rejected by the filter),
a bird's-eye inset of the depth scan (bottom left: walls in white, gaps green = hallway,
yellow = entrance, blue = open side, red = undecided, and the measured corridor width),
and a red flash on each hallway / entrance / open-area event.
Right: a chat log, newest at the bottom. Each sign card shows the crop Gemma saw, "reading..."
until it answers, then the spoken sentence and every entry with its arrow. Opening events get
their own cards ("shown only" for entrances unless `--speak-entrances`). One output frame per processed frame, so it plays at real speed.
If ffmpeg is on PATH the file is re-encoded to H.264; otherwise it stays mp4v (VLC plays it).
Works together with `--show`, which then shows the same side-by-side view live.

## Debugging

Everything lands in `runs/debug_out/`:
- `trackNNNN.jpg`: the exact crop sent to Gemma (check rectification here first)
- `reads.jsonl`: raw model output, parsed entries, quality, bearing, wall/facing decision, and what was spoken

The `--show` window draws tracks: orange = still collecting sightings, green = sent to the VLM.

- `filter.jsonl`: every filter decision: track, attempt, quality, keep, reason
  (`ocr:0 chars, clip:-0.41`), raw OCR lines with confidences, time taken
- `rejected/trackNNNN_aK_<reason>.jpg`: every crop the filter rejected
- `summary.json` (also printed at the end): boxes dropped by distractor labels, crops checked,
  kept by OCR, rejected by OCR, rescued by CLIP, rejected, sent to the VLM
- `intersections.jsonl`: per frame, the scan (x, z per column), fitted walls, corridor width,
  gaps (distance range, width, track), events and what was spoken (or why the frame was skipped)
- `<kind>_NNNNN.Ns.jpg`: the frame at each hallway / entrance / open-area event

Knobs: `--ready-q` (lower = read earlier but from worse views), `--box-thr` (detector
confidence), `--fps`. Wall vs facing thresholds are in `direction.mounting()`.

## Known limits

- Heading = smoothed head yaw. The glasses' yaw drifts slowly; it is only used relative to the
  smoothed heading. Visual yaw from video drifts more, especially while looking around.
- Hallway detection: glass walls look like openings; widths scale with `--eye-height` and the
  camera's FOV (calibrate the glasses, or set `--hfov` right); a person stopping or turning
  their head mid-gap (without IMU) can split one gap into two; T junctions passed off-centre
  may only get one side announced. Depth and DINO share the GPU: if Ollama crashes or
  everything slows, lower `--depth-long-side` (e.g. 392) or run depth on the CPU.
- The head-turn pause only covers glances. A turn held longer than about a second becomes the
  new walking direction, so detection resumes.
- Memory: one floor only (no lift / stairs edges yet), no step counting yet, so distances in
  the graph are rough. Signs read after a turn arrive too late to help at that junction.
- Up/down arrows on wall-mounted signs are ambiguous by convention; they're announced as such.
  Diagonal arrows are rarely read right (see Arrows).
- Pure pictogram signs are not read in legibility mode (no pictogram calibration).
- Grounding DINO is slow per frame (~0.7 s). Once it works, auto-label recordings with it and
  train a small real-time detector (YOLOE vs Grounding DINO is on the list).
