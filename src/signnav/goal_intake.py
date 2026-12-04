"""Asking the user where they want to go, at start-up (before any sign is read).

The user may say a room number ("room 214", "014-190"), what they're after ("Radiology",
"Dr Tan's office", "the toilets"), or both ("Dr Tan's office, room 214"). Numbers may be
spoken ("two fourteen", "twenty eighty", "oh one four dash one ninety": spoken_numbers.py). We say back what we
heard and ask "Is that right?", because a misheard room number would guide them to the wrong
door; "yes" sets the goal, "no" asks again, and a new destination replaces the old one.
"Nowhere" / "just read the signs" means no goal: every sign is read.

  intake = GoalIntake()
  intake.start()                      # "Where would you like to go?"
  intake.hear("take me to Dr Tan's office in room 214")
                                      # "Room 214, Dr Tan's office. Is that right?"
  intake.hear("yes")                  # "Okay." ; intake.done, intake.goal -> Goal(...)

Pure Python, no I/O: main.py speaks the replies and feeds in what the user says.
"""
import re
from dataclasses import dataclass, field
from typing import Optional

from signnav import commands
from signnav.roomid import goal_shape
from signnav.spoken_numbers import spoken_to_digits

QUESTION = "Where would you like to go?"

# Lead-ins people put before the destination ("I'd like to go to ...", "take me to ...").
_LEAD = re.compile(
    r"^(?:(?:um+|uh+|so|okay|ok|hi|hey|yes|yeah|no|please|well|actually|sorry|i mean|"
    r"make (?:it|that)|instead)[, ]+)*"
    r"(?:(?:i(?:'d| would)? (?:like|want|need) to (?:go|get) to|i(?:'m| am) (?:going|heading) to|"
    r"i(?:'m| am) looking for|i(?:'d| would)? (?:like|want|need)|i(?:'m| am) after|"
    r"(?:can|could|would) you (?:please )?(?:take|bring|guide|get) me to|"
    r"(?:please )?(?:take|bring|guide|get) me to|(?:let's |let us )?go to|find|to)\s+)?",
    re.I)
_TRAIL = re.compile(r"[\s,.!?]*(?:instead|please|thanks|thank you)?[\s,.!?]*$", re.I)
_ARTICLE = re.compile(r"^(?:the|a|an)\s+", re.I)
# A room ID inside the sentence: optional "room"/"rm"/"number", then a token with a digit.
_ROOM = re.compile(r"(?:\b(?:room|rm|number|no\.?)\s*)?(#?[A-Za-z]{0,2}\d[\w.\-]*)", re.I)
# Words before a number that make it something other than a room ("level 2", "exit 3").
_NOT_ROOM_BEFORE = re.compile(
    r"\b(?:level|floor|storey|building|block|wing|zone|gate|exit|platform|bay|lift|elevator|"
    r"stairs?|stairwell|basement|car ?park|lot|bus|line)\s*$", re.I)
_JOINERS = re.compile(r"^(?:[\s,]|in|at|on|which is|that's|that is|it's|its|it is|called|"
                      r"named|the)+|(?:[\s,]|in|at|on|which is|that's|that is|it's|its|it is|"
                      r"called|named)+$", re.I)
_NO_GOAL = re.compile(r"^(?:nowhere|nowhere in particular|no ?where|nothing|none|no goal|"
                      r"(?:just )?(?:read|tell me) (?:all |every |the )?(?:the )?signs?"
                      r"(?: please)?|(?:i'?m )?just (?:looking|exploring|walking)(?: around)?)$")
_CONFIRM_YES = re.compile(r"^(?:that'?s (?:right|correct|it)|correct|right|exactly|yes that'?s "
                          r"(?:right|it)|yes (?:it is|correct|right))(?: please)?$")


@dataclass
class Goal:
    """What the user asked for. `room`: a room ID they said (None if none); `names`: what
    they said besides it (a place, department or person). `text` is the main goal for
    guide.Guide (the room if there is one, else the name); `names` become its aliases."""
    said: str
    room: Optional[str] = None
    names: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return self.room or (self.names[0] if self.names else "")

    @property
    def aliases(self) -> tuple[str, ...]:
        return tuple(self.names) if self.room else tuple(self.names[1:])

    def words(self) -> str:
        """How we say it back: "room 214, Dr Tan's office", "Radiology"."""
        bits = ([f"room {self.room}"] if self.room else []) + self.names
        return ", ".join(bits)


def parse_goal(text: str) -> Optional[Goal]:
    """What the user said -> Goal, or None if there's no destination in it."""
    said = str(text).strip()
    t = _TRAIL.sub("", _LEAD.sub("", said.strip(" ,.!?"))).strip(" ,.!?")
    t = spoken_to_digits(_ARTICLE.sub("", t).strip())   # "two fourteen" -> "214"
    if not t:
        return None
    room, rest = None, t
    for m in _ROOM.finditer(t):
        token = m.group(1).rstrip(".-")
        if _NOT_ROOM_BEFORE.search(t[:m.start()]) or goal_shape(token) is None:
            continue
        room = token
        rest = (t[:m.start()] + " " + t[m.end():])
        break
    names = []
    if rest is not t:
        name = re.sub(r"\s+", " ", _JOINERS.sub("", rest.strip(" ,.!?"))).strip(" ,.!?")
        name = _ARTICLE.sub("", name).strip()
        if name and re.search(r"[A-Za-z]{2,}", name):
            names.append(name)
    else:
        names.append(t)
    return Goal(said, room, names)


class GoalIntake:
    """Ask -> hear -> confirm. Each call returns the sentence to speak (or None)."""

    def __init__(self):
        self.pending: Optional[Goal] = None    # heard, waiting for "Is that right?"
        self.goal: Optional[Goal] = None       # confirmed
        self.done = False
        self.no_goal = False                   # the user wants every sign read instead
        self.heard: list[str] = []

    def start(self) -> str:
        return QUESTION

    def hear(self, text: str) -> Optional[str]:
        if self.done:
            return None
        self.heard.append(text)
        t = commands._clean(text)
        if not t:
            return None
        cmd = commands.parse(t)
        if self.pending is not None:
            if cmd.kind == "yes" or _CONFIRM_YES.match(t):
                return self._accept(self.pending)
            if cmd.kind == "no" or t in ("wrong", "that's wrong", "not right", "no that's wrong"):
                self.pending = None
                return f"Okay. {QUESTION}"
            if cmd.kind == "repeat":
                return self._confirm_text(self.pending)
        elif cmd.kind == "repeat":
            return QUESTION
        if _NO_GOAL.match(t):
            self.pending = Goal(text)            # no room, no names: read every sign
            return "No destination, so I'll read every sign I see. Is that right?"
        if cmd.kind in ("yes", "no", "stop"):
            return QUESTION if self.pending is None else self._confirm_text(self.pending)
        goal = parse_goal(text)
        if goal is None:
            return f"Sorry, I didn't catch that. {QUESTION}"
        self.pending = goal
        return self._confirm_text(goal)

    def again(self) -> str:
        """No answer for a while: ask (or confirm) again."""
        return QUESTION if self.pending is None else self._confirm_text(self.pending)

    def _confirm_text(self, goal: Goal) -> str:
        if not goal.text:
            return "No destination, so I'll read every sign I see. Is that right?"
        w = goal.words()
        return f"{w[0].upper() + w[1:]}. Is that right?"

    def _accept(self, goal: Goal) -> str:
        self.pending, self.done = None, True
        if not goal.text:
            self.no_goal = True
            return "Okay, reading every sign."
        self.goal = goal
        return None          # guide.Guide.start() says "Guiding to ..." next
