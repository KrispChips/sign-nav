"""What gets said from the step-2 memory (docs/step2-memory.md, "What gets said").

Information credited to its source, never orders; one sentence of about 8 words; Brief by
default. A direction is mentioned only when the graph's evidence is clear (the margin rule):
the best way has at least MIN_VOTES goal votes and strictly more than any other way. Two ways
tied at MIN_VOTES or more: "signs disagree". Anything weaker: say nothing new (the caller keeps
its plain sentence, e.g. today's hallway announcement, standing in for the earcon).

Functions return a sentence or None; they never speak."""
from __future__ import annotations

from typing import Optional

from signnav.direction import wrap
from signnav.memory import AT_JUNCTION_S, Memory, WayOut

MIN_VOTES = 2


def way_word(rel: float) -> str:
    """Body-relative, short: left / right / straight on / behind you (+ diagonals)."""
    a = abs(wrap(rel))
    side = "right" if wrap(rel) >= 0 else "left"
    if a <= 22.5:
        return "straight on"
    if a <= 67.5:
        return f"ahead {side}"
    if a <= 112.5:
        return side
    if a <= 157.5:
        return f"back {side}"
    return "behind you"


def votes(w: WayOut) -> int:
    return sum(l.votes for l in w.goal_labels)


def goal_choice(ways: list[WayOut]) -> tuple[Optional[WayOut], str]:
    """(the way the signs favour, 'clear') / (None, 'disagree') / (None, 'unknown')."""
    ranked = sorted(ways, key=votes, reverse=True)
    if not ranked or votes(ranked[0]) < MIN_VOTES:
        return None, "unknown"
    if len(ranked) > 1 and votes(ranked[1]) == votes(ranked[0]):
        return None, "disagree"
    return ranked[0], "clear"


def goal_name(w: WayOut, goal_words: str, building: Optional[int] = None) -> str:
    """How to name the goal for a way's best evidence: 'building 14' when only the building
    matched, else the goal itself."""
    best = max(w.goal_labels, key=lambda l: l.votes)
    if best.goal_level == "BUILDING" and building is not None:
        return f"building {building}"
    return goal_words


def hint(mem: Memory, goal_words: str, building: Optional[int] = None,
         detail: str = "brief") -> Optional[str]:
    """What the signs say about the goal at the current junction, without naming the junction
    ("Signs said building 14, left." / "Signs disagree about 214."), or None when nothing is
    clear (the margin rule)."""
    ways = mem.ways_out()
    best, status = goal_choice(ways)
    if status == "disagree":
        return f"Signs disagree about {goal_words}."
    if best is None:
        return None
    n = votes(best)
    s = f"Sign{'s' if n > 1 else ''} said {goal_name(best, goal_words, building)}, {way_word(best.rel)}."
    if detail == "detailed":
        others = [w for w in ways if w is not best]
        known = [f"{way_word(w.rel).capitalize()}: {', '.join(l.text for l in w.other_labels[:2])}"
                 for w in others if w.other_labels]
        if known:
            s += " " + ". ".join(known[:2]) + "."
    return s


def junction(mem: Memory, side: str, goal_words: str, building: Optional[int] = None,
             detail: str = "brief") -> Optional[str]:
    """At a junction depth just reported ('hallway' on `side`): one merged sentence when the
    signs say something clear about the goal there, else None (Detailed: says so)."""
    h = hint(mem, goal_words, building, detail)
    head = f"Hallway {side}."
    if h is None:
        return f"{head} No signs about {goal_words} here." if detail == "detailed" else None
    return f"{head} {h}"


class JunctionSpeech:
    """What is said at a hallway junction (user 2026-12-04): the junction earcon right away, in
    place of the spoken "Hallway left." warning; then the signs' hint, once, as soon as it is
    clear: at the junction itself, or from a sign read up to `window` s after it while the user
    is still at that junction. Never the warning twice. Detailed mode speaks the side too.

    at_junction() -> (earcon name or None, sentence or None); after_sign() -> sentence or None."""

    def __init__(self, window: float = AT_JUNCTION_S):
        self.window = window
        self.node: Optional[int] = None     # junction still waiting for its hint
        self.t = 0.0

    def at_junction(self, mem: Memory, t: float, side: str, goal_words: str,
                    building: Optional[int] = None, detail: str = "brief"):
        self.node, self.t = mem.cur_node, t
        h = hint(mem, goal_words, building, detail)
        if h is not None:
            self.node = None
        if detail == "detailed":
            return "junction", f"Hallway {side}. " + (h or f"No signs about {goal_words} yet.")
        return "junction", h

    def close(self):
        """The junction's hint is no longer wanted (e.g. the guide just spoke that sign)."""
        self.node = None

    def after_sign(self, mem: Memory, t: float, goal_words: str, building: Optional[int] = None,
                   detail: str = "brief") -> Optional[str]:
        if self.node is None:
            return None
        if mem.cur_node != self.node or t - self.t > self.window:
            self.node = None                # walked on: the hint would be about the wrong place
            return None
        h = hint(mem, goal_words, building, detail)
        if h is not None:
            self.node = None
        return h


def wrong_way(mem: Memory, goal_value: Optional[int], goal_words: str) -> Optional[str]:
    """Room numbers on the corridor moving away from the goal's number."""
    if goal_value is None:
        return None
    trend = mem.room_trend()
    last = mem.last_room()
    if trend is None or last is None or last.value is None:
        return None
    if trend == "falling" and goal_value > last.value:
        return f"Rooms going down. {goal_words} is behind you."
    if trend == "rising" and goal_value < last.value:
        return f"Rooms going up. {goal_words} is behind you."
    return None


# ---------------------------------------------------------------- answers to voice commands

def where_am_i(mem: Memory, goal_words: str, now: float) -> str:
    parts = []
    room = mem.last_room()
    if room is not None and now - room.t <= 60:
        parts.append(f"Near room {room.text}.")
    best = mem.latest_goal_sign()
    if best is not None:
        t, d, lab, where = best
        if where == "next":
            parts.append(f"{goal_words} should be {way_word(wrap(d - mem.heading_map()))} "
                         "at the next junction.")
        elif where == "here":
            parts.append(f"At a junction. Signs said {goal_words} is {way_word(wrap(d - mem.heading_map()))}.")
    return " ".join(parts) or "I don't know yet. No signs read so far."


def whats_here(mem: Memory, goal_words: str, building: Optional[int] = None) -> str:
    """The ways out with something known, goal first, at most four."""
    items = []
    for w in mem.ways_out()[:4]:
        if w.goal_labels:
            items.append(f"{way_word(w.rel).capitalize()}: {goal_name(w, goal_words, building)}, "
                         f"{votes(w)} sign{'s' if votes(w) > 1 else ''}")
        elif w.other_labels:
            items.append(f"{way_word(w.rel).capitalize()}: {', '.join(l.text for l in w.other_labels[:2])}")
        else:
            items.append(f"{way_word(w.rel).capitalize()}: nothing known")
    return (". ".join(items) + ".") if items else "No junction here that I know of."


def which_way(mem: Memory, goal_words: str, now: float) -> str:
    best = mem.latest_goal_sign()
    if best is None:
        return f"No sign about {goal_words} yet."
    t, d, lab, where = best
    ago = max(0, int(round(now - t)))
    when = f"{ago} seconds ago" if ago < 90 else f"{ago // 60} minutes ago"
    if where == "next":
        return f"{lab.text}: {way_word(wrap(d - mem.heading_map()))}, at the next junction. Sign seen {when}."
    if where == "here":
        return f"{lab.text}: {way_word(wrap(d - mem.heading_map()))}, here. Sign seen {when}."
    return f"Last sign about {goal_words} was at a junction you've passed, {when}."
