"""Reads a rectified sign crop with a local VLM (Gemma 4 E4B via Ollama on the PC).

Prompt versions (compare them with `python -m signnav.evaluation.vlm_eval`):
  v1      the original prompt.
  v2      arrow rules: arrows shown as glyphs, diagonals kept, one arrow can serve several
          lines, "none" for labels of this place (incl. floor markers like L2 / B1).
  v3      layout first: list the sign's arrows (direction + where they are), then give each
          entry the id of its arrow. Aimed at pairing text with the wrong arrow, the main
          arrow error on signs whose entries point different ways.
  v5      the user's rewrite: short and plain; symbols named as places (taxi included);
          up-escalator / down-escalator as ways to a destination; "from": text|symbol.
  v6      the user's v4-based rewrite: v4's arrow rules and glyphs, symbols as places (taxi
          included) with "from", levels kept in the text, escalator / stairs / lift icons are
          not directions, and three worked examples.
  v4      v2 plus: each destination once, in English (multilingual signs repeat it in Malay,
          Chinese, Tamil), and pictograms named by the place they mark, never described.
          v2's extra "invented" entries were almost all such translations and icon
          descriptions (36 of v2's 71 vs 5 of v1's 38); v4 keeps v2's arrow rules without them.
Results on 80 SiGNgapore2D signs x 2 views (vlm_eval.py), v1 / v2 / v3: arrows exact
70.9 / 75.4 / 73.8%, within 45 deg 77.2 / 84.0 / 82.9%, text recall 62.3 / 65.2 / 61.6%,
invented entries per read 0.25 / 0.47 / 0.93.
v1 / v2 / v4: arrows exact 70.9 / 75.4 / 74.7%, within 45 deg 77.2 / 84.0 / 83.2%, "none"
67.3 / 81.0 / 87.5%, text recall 62.3 / 65.2 / 65.8%, annotated pictograms reported 11 / 10 /
26%, translations returned 5 / 25 / 0; made-up entries about the same for all. v4 is the
default. Diagonal arrows stay ~0-2% under every prompt (reported as left/right).
Whatever the prompt, parse() drops entries without a single Latin letter or digit.
All versions return the same entries: [{"text", "arrow"}] in the step 1 arrow vocabulary."""
import json
import re
import time

import cv2

from signnav.entries import canonical_arrow

PROMPT = """You are reading a sign for a blind pedestrian. The image is a cropped, perspective-corrected sign.
Return ONLY JSON in this form:
{"entries": [{"text": "...", "arrow": "left|right|up|down|up-left|up-right|down-left|down-right|none"}]}
Rules:
- One entry per destination, room number, or label on the sign.
- "arrow" is the direction of the arrow drawn next to that entry, exactly as it appears on the sign.
- Use "none" when the text labels THIS place (e.g. a room number or name on a door).
- Copy text exactly. Never guess text you cannot read. If nothing is legible, return {"entries": []}."""

_ARROW_KEY = """Arrow directions, as drawn:
  ← left    → right    ↑ up    ↓ down
  ↖ up-left    ↗ up-right    ↙ down-left    ↘ down-right
A diagonal arrow is a diagonal: report up-left/up-right/down-left/down-right, not left or right."""

PROMPT_V2 = f"""You are reading a sign for a blind pedestrian. The image is a cropped, perspective-corrected sign.
Return ONLY JSON in this form:
{{"entries": [{{"text": "...", "arrow": "left|right|up|down|up-left|up-right|down-left|down-right|none"}}]}}
{_ARROW_KEY}
Rules:
- One entry per destination, room number, or label on the sign.
- "arrow" is the arrow that points the way to THAT entry. One arrow often serves several lines
  (a block of destinations next to one arrow, or a row with the arrow at its end): give each of
  those lines that arrow. Look at which side of the text the arrow is on and which row it is in.
- Use "none" only when no arrow belongs to the entry: room numbers or names on a door, "you are
  here", and floor markers such as "L2" or "B1" that say which level THIS is.
- Never invent an arrow, and never drop one: if an arrow belongs to the entry, report it.
- Copy text exactly. Never guess text you cannot read. If nothing is legible, return {{"entries": []}}."""

PROMPT_V3 = f"""You are reading a sign for a blind pedestrian. The image is a cropped, perspective-corrected sign.
First list every arrow drawn on the sign, then every entry with the arrow that belongs to it.
Return ONLY JSON in this form:
{{"arrows": [{{"id": "A", "direction": "left|right|up|down|up-left|up-right|down-left|down-right", "where": "e.g. left end of the top row"}}],
  "entries": [{{"text": "...", "arrow": "A"}}]}}
{_ARROW_KEY}
Rules:
- "arrows": one item per arrow symbol actually drawn, with its direction exactly as drawn.
- "entries": one item per destination, room number, or label. "arrow" is the id of the arrow that
  points the way to it. One arrow often serves several lines (a block of destinations next to it,
  or the row it ends): give each of those lines that arrow's id.
- Use "none" when no arrow belongs to the entry: room numbers or names on a door, "you are here",
  and floor markers such as "L2" or "B1" that say which level THIS is.
- Copy text exactly. Never guess text you cannot read. If nothing is legible, return
  {{"arrows": [], "entries": []}}."""

_V4_RULES = """- Each destination once, in English: if the sign repeats it in other languages (Malay,
  Chinese, Tamil, ...), give only the English. Skip text that is only in another language.
- Pictograms: if a symbol marks a place (toilets, lift, stairs, exit, wheelchair access,
  information), give the place's name, e.g. "Toilets", with its arrow. Never describe the
  drawing ("man icon"), and skip decorative icons and logos.
"""
PROMPT_V4 = PROMPT_V2.replace("- Copy text exactly.", _V4_RULES + "- Copy text exactly.")

PROMPT_V5 = """Read this navigation sign (a cropped photo).

List every destination on it: written text (a place name or room number) or a symbol
that stands for a place (toilet, taxi, exit, wheelchair access, information, ...). Name
a symbol by its place, e.g. "Taxi", never by the drawing.

For each destination, give the way to it, as seen facing the sign:
  up (straight ahead), left, right, up-left, up-right, down, down-left, down-right,
  up-escalator, down-escalator, none.
An arrow beside a group of lines applies to every line in the group.
When the way to a destination is an escalator symbol, give up-escalator or down-escalator.
Arrows that are part of another symbol (for example inside an exit icon) are not directions.
Use none when no arrow belongs to it: a name on a door, "you are here", and floor markers
such as L2 or B1 that say which level this is.

English only; skip other languages. Copy text exactly; skip what you can't read.
If nothing is legible, return {"entries": []}.
Return only JSON: {"entries": [{"text": "...", "from": "text|symbol", "arrow": "..."}]}"""

PROMPT_V6 = """You are reading a sign for a blind pedestrian. The image is a cropped, perspective-corrected sign.
Return ONLY JSON in this form:
{"entries": [{"text": "...", "from": "text|symbol", "arrow": "left|right|up|down|up-left|up-right|down-left|down-right|none"}]}
Arrow directions, as drawn:
  ← left    → right    ↑ up    ↓ down
  ↖ up-left    ↗ up-right    ↙ down-left    ↘ down-right
Rules:
- One entry per destination: written text (a place name or room number), or a symbol that
  stands for a place (toilet, taxi, lift, exit, wheelchair access, information, ...). Name a
  symbol by its place, e.g. "Taxi", never by the drawing; skip decorative icons and logos.
  "from" says whether the entry came from text or from a symbol.
- "arrow" is the arrow that points the way to THAT entry. One arrow often serves several lines
  (a block of destinations next to one arrow, or a row with the arrow at its end): give each of
  those lines that arrow. Look at which side of the text the arrow is on and which row it is in.
- A level written beside a destination ("Food Court @ L3", "Pharmacy B1") is part of that
  destination: keep it in the text, and the entry still takes its arrow.
- An escalator, stairs or lift icon next to a destination shows how to change level; it is not
  the direction. If the entry has an arrow, give that arrow.
- Use "none" only when no arrow belongs to the entry: a name on a door, "you are here", or a
  level marker that names THIS floor (e.g. a lone "B3" or "L2" panel).
- Never invent an arrow, and never drop one: if an arrow belongs to the entry, report it.
- Each destination once, in English: if the sign repeats it in other languages, give only the
  English. Skip text that is only in another language.
- Copy text exactly. Never guess text you cannot read. If nothing is legible, return {"entries": []}.

Examples (signs described in words; read the real image the same way):

Sign 1: two rows, each with its own arrow at the right end, and a level panel on the far right.
  CITY LIBRARY @ L4    [escalator icon]  ↑   | L1
  BUS INTERCHANGE      [stairs icon]     →   |
{"entries": [
  {"text": "CITY LIBRARY @ L4", "from": "text", "arrow": "up"},
  {"text": "BUS INTERCHANGE", "from": "text", "arrow": "right"},
  {"text": "L1", "from": "text", "arrow": "none"}]}

Sign 2: one arrow on the left serves a block of three lines; a symbol row below has its own arrow.
  ↖   Lecture Theatres 1-4
      Seminar Rooms 201-215
      Student Services
  [toilet icon] [wheelchair icon]   ↘
{"entries": [
  {"text": "Lecture Theatres 1-4", "from": "text", "arrow": "up-left"},
  {"text": "Seminar Rooms 201-215", "from": "text", "arrow": "up-left"},
  {"text": "Student Services", "from": "text", "arrow": "up-left"},
  {"text": "Toilets", "from": "symbol", "arrow": "down-right"},
  {"text": "Wheelchair access", "from": "symbol", "arrow": "down-right"}]}

Sign 3: a door plate, with the name repeated in another language.
  Room 3.14  Radiology
  放射科
{"entries": [{"text": "Room 3.14 Radiology", "from": "text", "arrow": "none"}]}"""

PROMPTS = {"v1": PROMPT, "v2": PROMPT_V2, "v3": PROMPT_V3, "v4": PROMPT_V4, "v5": PROMPT_V5,
           "v6": PROMPT_V6}
DEFAULT_PROMPT = "v4"     # chosen with vlm_eval.py, see the module docstring
ARROWS = {"left", "right", "up", "down", "up-left", "up-right", "down-left", "down-right", "none"}
# v5 may answer "the way is an escalator / stairs": kept as arrow up/down plus "via", so
# everything downstream that only knows ARROWS still works.
_VIA = re.compile(r"^(up|down)[-_ ]?(escalator|stairs?)$")


def _prep(crop, long_side=640):
    h, w = crop.shape[:2]
    s = long_side / max(h, w)
    if s > 1:  # upscale small crops; the vision encoder resizes anyway
        crop = cv2.resize(crop, (int(w * s), int(h * s)), interpolation=cv2.INTER_CUBIC)
    return crop


def parse(raw, version="v1"):
    """Model output -> [{"text", "arrow"}]. Arrows may be ids (v3), words or glyphs."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(data, dict):
        return []
    ids = {}
    for a in data.get("arrows", []) if isinstance(data.get("arrows"), list) else []:
        if isinstance(a, dict) and a.get("id") is not None:
            ids[str(a["id"]).strip().upper()] = canonical_arrow(str(a.get("direction", "")))
    entries = []
    for e in data.get("entries", []) if isinstance(data.get("entries"), list) else []:
        if not isinstance(e, dict):
            continue
        text = str(e.get("text", "")).strip()
        if not re.search(r"[A-Za-z0-9]", text):   # nothing an English voice can say
            continue
        a = str(e.get("arrow", "none")).strip()
        via = _VIA.match(a.lower())
        if via:
            a = via.group(1)
        arrow = ids.get(a.upper()) if a.upper() in ids else canonical_arrow(a)
        if text:
            out = {"text": text, "arrow": arrow if arrow in ARROWS else "none"}
            if via:
                out["via"] = "stairs" if via.group(2).startswith("stair") else "escalator"
            if e.get("from") in ("text", "symbol"):
                out["from"] = e["from"]
            entries.append(out)
    return entries


class SignReader:
    """`think`: let Gemma 4 reason before answering. Off by default: with it on, Gemma wrote
    ~330-620 hidden tokens per sign (~2.5 s on an RTX 5060 Ti) for a ~20-token answer, and
    live reads queued behind each other (median 18 s from hand-off to result). Off: ~0.2-0.5 s.
    Compare accuracy with `python -m signnav.evaluation.vlm_eval --prompts v4:think v4`.
    `keep_alive`: keep the model loaded between reads (Ollama unloads it after 5 idle
    minutes by default, and reloading cost ~3 s on the next sign)."""

    def __init__(self, model="gemma4:e4b", host=None, prompt=DEFAULT_PROMPT, think=False,
                 keep_alive="2h"):
        import ollama
        self.client = ollama.Client(host=host) if host else ollama.Client()
        self.model, self.version = model, prompt
        self.prompt = PROMPTS[prompt]
        self.think, self.keep_alive = think, keep_alive

    def warm_up(self):
        """Load the model now, so the first sign doesn't wait for it."""
        try:
            self.client.chat(model=self.model, messages=[{"role": "user", "content": "hi"}],
                             think=self.think, keep_alive=self.keep_alive,
                             options={"num_predict": 1})
        except Exception as e:  # noqa: BLE001
            print(f"[vlm] warm-up failed (the first read will be slower): {e}")

    def __call__(self, crop, retries=1, wait_s=3.0):
        """One retry after a pause: Ollama's server can die when the GPU is short of memory
        (e.g. 'llama-server process has terminated ... CUDA error') and comes back on the
        next request."""
        ok, buf = cv2.imencode(".jpg", _prep(crop), [cv2.IMWRITE_JPEG_QUALITY, 92])
        for attempt in range(retries + 1):
            try:
                resp = self.client.chat(
                    model=self.model,
                    messages=[{"role": "user", "content": self.prompt, "images": [buf.tobytes()]}],
                    format="json", options={"temperature": 0},
                    think=self.think, keep_alive=self.keep_alive)
                break
            except Exception as e:  # noqa: BLE001
                if attempt == retries:
                    raise
                print(f"[vlm] {type(e).__name__}: {str(e)[:120]} -- retrying in {wait_s:.0f}s")
                time.sleep(wait_s)
        raw = resp["message"]["content"]
        return parse(raw, self.version), raw
