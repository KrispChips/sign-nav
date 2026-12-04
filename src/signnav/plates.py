"""Fast path for simple door plates: plain OCR instead of Gemma.

A door plate ("014-190", "Room 214", "1080", "010-A146", maybe a name under it) needs no
arrows or layout, and measured on the demo walk (scripts/plate_timing.py) small plates waited
for the tracker's quality bar until they had left the view, while OCR had read them right a
second earlier. So every tracked sign's current view is OCR'd (~10 ms), and a sign is taken as
a simple plate when, on `views` views in a row (default 2, so one misread can't decide):

- exactly one confident line is a single room ID (the whole line: no ranges, no lists),
- the other confident lines are at most two short names (no digits, no sign words),
- no arrow anywhere, and the view isn't cut off at the frame edge.

Everything else (directional signs, directories, pictograms, anything unsure) goes to Gemma as
before. A plate read here is not sent to Gemma.

  pr = PlateReader()
  plate = pr.update(track_id, ocr_lines, truncated=False)   # [(text, conf)] -> Plate or None
  plate.entries   # [{"text": "014-190", "arrow": "none"}, {"text": "Mechanical Engineering", ...}]
"""
import re
from dataclasses import dataclass, field
from typing import Optional

ID_MIN_CONF = 0.90       # the room ID line
LINE_MIN_CONF = 0.80     # other lines below this are ignored (tiny name text reads as noise)
NAME_MIN_CONF = 0.90     # names are passed on only when read this well
MAX_NAMES = 2
MAX_NAME_WORDS = 5

_ID = re.compile(r"^(?:(?:ROOM|RM|NO\.?|OFFICE|SUITE|UNIT)\s*)?"
                 r"(#?[A-Z]{0,3}\d{1,4}(?:[-.][A-Z]{0,2}\d{1,4})*[A-Z]?)$")
_ARROWS = re.compile(r"[←→↑↓↖↗↘↙⇐⇒⇑⇓➔➜➝➞►◄▲▼<>^]")
# Words that make a sign more than a door plate.
_SIGN_WORDS = re.compile(
    r"\b(?:TO|THRU|THROUGH|LEVEL|FLOOR|BUILDING|BLDG|WING|ZONE|EXIT|LIFT|ELEVATORS?|STAIRS?|"
    r"TOILETS?|RESTROOMS?|WASHROOMS?|MEN|WOMEN|ENTRANCE|ROOMS|OFFICES|ODD|EVEN|EMERGENCY)\b")


@dataclass
class Plate:
    room: str
    names: list[str] = field(default_factory=list)
    text: str = ""            # the OCR lines, for logs

    @property
    def entries(self) -> list[dict]:
        return ([{"text": self.room, "arrow": "none"}]
                + [{"text": n, "arrow": "none"} for n in self.names])


def room_id(line: str) -> Optional[str]:
    """The whole line is one room ID ("014-190", "Room 214", "A146"), at least 3 digits."""
    t = re.sub(r"\s+", " ", line.upper()).strip(" .,:;|")
    m = _ID.match(t.replace(" - ", "-"))
    if not m or len(re.sub(r"\D", "", m.group(1))) < 3:
        return None
    return m.group(1)


def classify(lines: list[tuple[str, float]]) -> Optional[Plate]:
    """One view's OCR lines -> Plate if it looks like a simple door plate, else None."""
    if any(_ARROWS.search(t) for t, _ in lines):
        return None
    ids, names = [], []
    for text, conf in lines:
        if conf < LINE_MIN_CONF:
            continue
        rid = room_id(text)
        if rid is not None:
            if conf < ID_MIN_CONF:
                return None
            ids.append(rid)
            continue
        t = text.strip(" .,:;|")
        if re.search(r"\d", t) or _SIGN_WORDS.search(t.upper()):
            return None                     # more numbers, or words of a directional sign
        if len(t.split()) > MAX_NAME_WORDS:
            return None
        if conf >= NAME_MIN_CONF and re.search(r"[A-Za-z]{2,}", t):
            names.append(t)
    if len(ids) != 1 or len(names) > MAX_NAMES:
        return None
    return Plate(ids[0], names, " | ".join(f"{t} ({c:.2f})" for t, c in lines))


class PlateReader:
    """Per track: accept a plate once `views` consecutive views agree on its room ID."""

    def __init__(self, views: int = 2):
        self.views = views
        self.history: dict[int, list[Optional[str]]] = {}
        self.done: set[int] = set()

    def update(self, track_id: int, lines: list[tuple[str, float]],
               truncated: bool = False) -> Optional[Plate]:
        if track_id in self.done:
            return None
        plate = None if truncated else classify(lines)
        h = self.history.setdefault(track_id, [])
        h.append(plate.room if plate else None)
        del h[:-self.views]
        if plate is None or len(h) < self.views or len(set(h)) != 1:
            return None
        self.done.add(track_id)
        return plate

    def forget(self, live_ids):
        """Drop history of tracks that ended."""
        for tid in list(self.history):
            if tid not in live_ids:
                del self.history[tid]
