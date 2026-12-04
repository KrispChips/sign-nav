"""What the user said (recognised speech), a glasses gesture or the phone's button -> one
Command for guide.Guide (docs/step1-goal.md, section 4a). Simple word rules, no guessing:
anything that isn't a command or a plausible piece of route knowledge is "unknown"."""
import re
from dataclasses import dataclass
from typing import Optional

KINDS = ("read", "repeat", "stop", "yes", "no", "where", "here", "which", "more", "less", "note",
         "unknown")


@dataclass(frozen=True)
class Command:
    kind: str
    text: str = ""          # the words, for notes and logs
    source: str = "voice"   # voice / gesture / button


def _clean(text: str) -> str:
    t = re.sub(r"[^a-z0-9' ]+", " ", str(text).lower())
    return re.sub(r"\s+", " ", t).strip()


_READ = re.compile(r"^(?:please )?(?:read(?: it| that| the sign| me the sign)?|what does it say|"
                   r"what does the sign say|tell me more|go ahead)(?: please)?$")
# Natural requests, anywhere in a longer sentence ("there's a sign in front of me, can you read
# it"). Only request forms: "I read it yesterday" or "read the news" stay unknown.
_SIGN = r"(?:it|that|this|the sign|that sign|this sign|the signs?|these signs|those signs)"
_READ_REQUEST = re.compile(
    r"\b(?:can|could|would|will) you (?:please )?(?:read|tell me what)\b"
    r"|\b(?:please|just|now|so|and) read " + _SIGN + r"\b"
    r"|(?:^|\b(?:please|ok|okay|hey) )read (?:out )?" + _SIGN + r"\b"
    r"|\bwhat (?:does|did|do) " + _SIGN + r" say\b"
    r"|\bwhat(?:'s| is| does it say) (?:it )?(?:on |written on )?(?:that|this|the) signs?\b"
    r"|\bwhat(?:'s| is) (?:written )?on it\b"
    r"|\bis there a sign\b"
    r"|\bread (?:it|that|this|the sign) (?:to me|for me|out|aloud|out loud)\b")
_REPEAT = re.compile(r"^(?:what was that|say (?:it|that) again|repeat(?: that| it)?|"
                     r"come again|pardon|sorry)(?: please)?$")
_STOP = re.compile(r"^(?:stop|stop guiding|stop guidance|cancel|end guidance|i'?m done)(?: please)?$")
_YES = re.compile(r"^(?:yes|yeah|yep|sure|ok|okay)(?: please)?$")
# Step 2 (docs/step2-memory.md): questions answered from the memory of the walk, and Brief /
# Detailed. Matched before route-knowledge notes ("which way did the sign say" has "way").
_WHERE = re.compile(r"^(?:where am i|where are we|where am i now|where am i right now)(?: please)?$")
_HERE = re.compile(r"^(?:what'?s here|what is here|what are (?:my|the) options|what options do i have|"
                   r"which ways can i go|where can i go(?: from here)?)(?: please)?$")
_WHICH = re.compile(r"^(?:which way did (?:the|that) sign say|which way (?:was it|is it|again)|"
                    r"where did (?:the|that) sign say|what did the (?:last )?sign say)(?: please)?$")
_MORE = re.compile(r"^(?:more detail|more details|detailed mode|be more detailed)(?: please)?$")
_LESS = re.compile(r"^(?:less detail|fewer details|brief mode|be brief|shorter)(?: please)?$")
_NO = re.compile(r"^(?:no|nope|no thanks|nothing|not really|i don'?t know|no idea|skip)$")
# Route knowledge: directions, layout and habit words. Only then is free speech kept as a note.
_NOTE_WORDS = re.compile(
    r"\b(?:left|right|straight|ahead|back|behind|north|south|east|west|upstairs|downstairs|"
    r"floor|level|lift|elevator|stairs|corridor|hallway|hall|door|entrance|usually|always|"
    r"normally|shortcut|shorter|route|way|side|end|next to|near|past|opposite|turn|go)\b")


def parse(text: str, expecting_note: bool = False) -> Command:
    """Recognised speech -> Command. `expecting_note`: the user was just asked what they
    know about the way, so any reply that isn't a command or a "no" is their answer."""
    t = _clean(text)
    if not t:
        return Command("unknown", "")
    for kind, rx in (("read", _READ), ("repeat", _REPEAT), ("stop", _STOP), ("yes", _YES),
                     ("no", _NO), ("where", _WHERE), ("here", _HERE), ("which", _WHICH),
                     ("more", _MORE), ("less", _LESS)):
        if rx.match(t):
            return Command(kind, t)
    if _READ_REQUEST.search(t):
        return Command("read", t)
    if expecting_note or _NOTE_WORDS.search(t):
        return Command("note", str(text).strip())
    return Command("unknown", t)


# Acted on from a partial result, before the recogniser's closing silence (~1 s sooner). Not
# "yes" / "no": they often start a longer answer ("no, I usually go left") that we'd cut off.
EARLY_KINDS = ("read", "repeat", "stop")


class SpeechEvents:
    """The phone sends partial results while the user is still talking and the final one
    after a pause, all tagged with the same utterance number. A clear command in a partial is
    acted on at once, and the rest of that utterance is then ignored. Events from an older app
    (no "partial" / "utt") pass straight through."""

    def __init__(self):
        self.acted: set[str] = set()

    def text(self, ev: dict) -> Optional[str]:
        """The text to act on now, or None."""
        text = str(ev.get("text", ""))
        utt = ev.get("utt")
        partial = str(ev.get("partial", "false")).lower() == "true"
        if partial:
            if utt is None or utt in self.acted or parse(text).kind not in EARLY_KINDS:
                return None
            self.acted.add(utt)
            return text
        if utt is not None and utt in self.acted:
            self.acted.discard(utt)      # its command was already acted on
            return None
        return text


_FIRST_PERSON = re.compile(r"^(?:i|i'm|im|i've|my|it|it's|its|remember|note|we)\b")


def first_person(text: str) -> bool:
    """Said by the user about their own route ("I usually go left", "it's on the right",
    "remember ..."), not overheard chatter that happens to contain "left"."""
    return bool(_FIRST_PERSON.match(_clean(text)))


def from_gesture(event: str, direction: Optional[str] = None) -> Command:
    """Glasses Inputs / phone button events (section 4): select or the button reads what is
    waiting (or repeats); a capture press repeats."""
    if event in ("select", "button", "read"):
        return Command("read", event, "gesture" if event != "button" else "button")
    if event == "capture":
        return Command("repeat", event, "gesture")
    return Command("unknown", f"{event} {direction or ''}".strip(), "gesture")
