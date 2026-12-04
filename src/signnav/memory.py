"""Step 2: a small topological memory of the walk (docs/step2-memory.md).

Places and paths in the simplest hybrid form of Kuipers' Spatial Semantic Hierarchy: nodes are
junctions, open areas and the start; edges are corridors, walked or only seen leaving a
junction, each with a direction in the MAP frame and local annotations (what signs said leads
along it, the room numbers read on it, how long it took). No global geometry.

Map frame ("Manhattan world"): 0 = the first straight corridor walked; directions are snapped
to 90 deg (45 only when clearly diagonal). + = clockwise (right), like yaw everywhere here.

Inputs, all timestamped (seconds on the replay/live clock):
  heading(t, yaw)            smoothed head yaw (direction.Heading), deg, + = right; lasting
                             changes are turns, glances are ignored (TurnDetector)
  place(t, kind, side)       intersection.py events: hallway / entrance / open_area /
                             leave_open_area
  sign(t, entries, sign_id)  read sign entries as (text, arrow angle relative to the heading
                             or None, goal level or None); arrows become votes on the exit
                             they point to at the junction ahead (or the current one)
  room(t, text, value, side) a room plate read beside the corridor
  steps(t, n)                steps walked (edge lengths)
Queries (for what gets said, work item 5): ways_out(), latest_goal_sign(), last_room(),
room_trend(). Pure logic: no I/O, no models."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

from signnav.direction import wrap

TURN_MIN = 50.0          # deg: a lasting heading change at least this big is a turn
TURN_HOLD_S = 1.2        # s: ...held this long (shorter = a glance)
SETTLE_STD = 12.0        # deg: heading spread over the hold that counts as settled
DIAG_TOL = 15.0          # deg: within this of 45/135/... AND
DIAG_MIN_OFF = 30.0      #      at least this far from 0/90/... -> snapped to the diagonal
JUNCTION_WINDOW_S = 8.0  # s: a turn this soon after a hallway/entrance event is at that junction
AT_JUNCTION_S = 4.0      # s: a sign read this soon after a junction refers to that junction
AXES_STABLE_S = 5.0      # s: steady heading this long (outside open areas) sets the map axes;
                         # long enough that a short gap in an open area (crossing a lobby) does not


def snap(a: float) -> float:
    """Map-frame angle -> nearest 90, or 45-diagonal when clearly diagonal; in [-180, 180)."""
    a = wrap(a)
    ortho = 90.0 * round(a / 90.0)
    diag = 45.0 + 90.0 * math.floor(a / 90.0)
    if abs(wrap(a - diag)) <= DIAG_TOL and abs(wrap(a - ortho)) >= DIAG_MIN_OFF:
        return wrap(diag)
    return wrap(ortho)


@dataclass
class Turn:
    t_start: float
    t_end: float
    delta: float          # deg, + = right, unsnapped


class TurnDetector:
    """Lasting heading changes. Keeps a reference heading; when the last TURN_HOLD_S of samples
    all differ from it by >= TURN_MIN and agree with each other (spread <= SETTLE_STD), that is
    a turn. Small settled changes move the reference (gyro drift, a slight bend)."""

    def __init__(self):
        self.ref: Optional[float] = None
        self.buf: list[tuple[float, float]] = []      # (t, unwrapped heading)
        self.stable_since: Optional[float] = None
        self._u = None                                # unwrapping

    def feed(self, t: float, yaw: float) -> Optional[Turn]:
        self._u = yaw if self._u is None else self._u + wrap(yaw - self._u)
        h = self._u
        if self.ref is None:
            self.ref, self.stable_since = h, t
        self.buf.append((t, h))
        while self.buf and self.buf[0][0] < t - TURN_HOLD_S:
            self.buf.pop(0)
        if self.buf[-1][0] - self.buf[0][0] < 0.8 * TURN_HOLD_S:
            return None
        hs = [x for _, x in self.buf]
        mean = sum(hs) / len(hs)
        spread = max(hs) - min(hs)
        if spread > 2 * SETTLE_STD:
            self.stable_since = None
            return None
        if all(abs(x - self.ref) >= TURN_MIN for x in hs):
            delta = mean - self.ref
            # the turn began where the heading last left the reference
            t_start = self.buf[0][0]
            self.ref, self.stable_since = mean, t
            return Turn(t_start, t, delta)
        if abs(mean - self.ref) < TURN_MIN:
            self.ref = mean                            # follow drift / slight bends
        if self.stable_since is None:
            self.stable_since = t
        return None

    def stable_for(self, t: float) -> float:
        return 0.0 if self.stable_since is None else t - self.stable_since


@dataclass
class Label:
    """What signs said leads along an edge: soft evidence."""
    text: str
    goal_level: Optional[str]
    votes: int = 0
    seen: list = field(default_factory=list)           # times
    signs: list = field(default_factory=list)          # sign ids


@dataclass
class RoomSeen:
    text: str
    value: Optional[int]
    side: Optional[str]
    t: float


@dataclass
class Edge:
    id: int
    a: int                       # node it leaves
    dir: float                   # map frame, from a
    kind: str = "corridor"       # corridor / entrance (a doorway seen, not a corridor)
    b: Optional[int] = None      # node it reaches (None: open or unknown)
    walked: bool = False
    t_start: Optional[float] = None
    t_end: Optional[float] = None
    steps: int = 0
    labels: dict = field(default_factory=dict)       # text -> Label
    rooms: list = field(default_factory=list)        # RoomSeen, in order

    def duration(self) -> Optional[float]:
        if self.t_start is None or self.t_end is None:
            return None
        return self.t_end - self.t_start


@dataclass
class Node:
    id: int
    kind: str                    # start / junction / open_area
    t: float
    exits: dict = field(default_factory=dict)        # map dir -> edge id
    came: Optional[float] = None                     # map dir of the way back (arrived along)
    notes: list = field(default_factory=list)


@dataclass
class WayOut:
    dir: float                   # map frame
    rel: float                   # relative to the current heading, + = right
    edge: Edge
    goal_labels: list            # Labels with a goal level, most votes first
    other_labels: list


class Memory:
    def __init__(self):
        self.nodes: list[Node] = []
        self.edges: list[Edge] = []
        self.turns = TurnDetector()
        self.base: Optional[float] = None      # yaw that is map 0 (provisional until axes_set)
        self.axes_set = False
        self.yaw: Optional[float] = None       # latest heading (unwrapped by TurnDetector)
        self.walk_dir = 0.0                    # map direction being walked
        self.in_open_area = False
        self.cur_node: Optional[int] = None    # last node passed
        self.cur_edge: Optional[int] = None    # edge being walked
        self.pending: list[tuple[float, float, str, Optional[str], object]] = []   # signs for the junction ahead
        self.log: list[dict] = []

    # ------------------------------------------------------------ frame
    def map_dir(self, yaw: Optional[float] = None) -> float:
        """Snapped map direction of a heading (default: the current one)."""
        y = self.yaw if yaw is None else yaw
        return snap((y or 0.0) - (self.base or 0.0))

    def heading_map(self) -> float:
        """Map direction the user is walking (open area: where the head points)."""
        return self.map_dir() if self.in_open_area else self.walk_dir

    def edge(self, eid: Optional[int] = None) -> Optional[Edge]:
        eid = self.cur_edge if eid is None else eid
        return None if eid is None else self.edges[eid]

    # ------------------------------------------------------------ building
    def _node(self, kind: str, t: float) -> Node:
        n = Node(len(self.nodes), kind, t)
        self.nodes.append(n)
        return n

    def _edge(self, a: int, d: float, t: Optional[float], walked: bool, kind="corridor") -> Edge:
        node = self.nodes[a]
        d = snap(d)
        if d in node.exits:
            e = self.edges[node.exits[d]]
            if kind == "entrance" and not e.walked:
                e.kind = "entrance"     # a doorway seen there beats a corridor only signs implied
        else:
            e = Edge(len(self.edges), a, d, kind=kind)
            self.edges.append(e)
            node.exits[d] = e.id
        if walked:
            e.walked, e.kind = True, "corridor"
            e.t_start = t if e.t_start is None else e.t_start
        return e

    def start(self, t: float, yaw: Optional[float] = None):
        if yaw is not None:
            self.turns.feed(t, yaw)
            self.yaw = self.turns._u
        if self.base is None:
            self.base = self.yaw or 0.0            # provisional: the start heading is map 0
        n = self._node("start", t)
        self.cur_node = n.id
        self.walk_dir = self.map_dir()
        self.cur_edge = self._edge(n.id, self.walk_dir, t, walked=True).id
        self._say("start", t, node=n.id)

    def _arrive(self, kind: str, t: float, reuse_within: float = 0.0) -> Node:
        """Close the walked edge at a node (a recent junction is reused) and return it."""
        cur = self.nodes[self.cur_node] if self.cur_node is not None else None
        if cur is not None and cur.kind == kind and t - cur.t <= reuse_within:
            return cur
        n = self._node(kind, t)
        e = self.edge()
        if e is not None:
            e.b, e.t_end = n.id, t
            # the corridor walked so far is also an exit of the new node, backwards
            back = snap(self.walk_dir + 180)
            n.exits.setdefault(back, e.id)
            n.came = back
        self.cur_node = n.id
        self._flush_pending(n)
        return n

    def _flush_pending(self, n: Node):
        for t, d, text, level, sid in self.pending:
            self._vote(self._edge(n.id, d, None, walked=False), text, level, t, sid)
        self.pending.clear()

    @staticmethod
    def _vote(e: Edge, text: str, level: Optional[str], t: float, sid):
        lab = e.labels.setdefault(text, Label(text, level))
        if sid is not None and sid in lab.signs:
            return                       # one vote per sign: re-reads of it don't add up
        lab.votes += 1
        lab.seen.append(t)
        lab.signs.append(sid)
        if level and not lab.goal_level:
            lab.goal_level = level

    def _say(self, what: str, t: float, **kw):
        self.log.append(dict(event=what, t=round(t, 2), **kw))

    # ------------------------------------------------------------ inputs
    def heading(self, t: float, yaw: float):
        if self.cur_node is None:
            self.start(t, yaw)
            return
        turn = self.turns.feed(t, yaw)
        self.yaw = self.turns._u
        if (not self.axes_set and not self.in_open_area and turn is None
                and self.turns.stable_for(t) >= AXES_STABLE_S):
            self._set_axes(t)
        if turn is None or self.in_open_area:
            return
        d = snap(turn.delta)
        if d == 0:
            return
        n = self._arrive("junction", turn.t_start, reuse_within=JUNCTION_WINDOW_S)
        prev = self.edge()
        if prev is not None and prev.a == n.id and prev.b is None:
            prev.walked, prev.t_start = False, None      # straight on was only seen, not walked
        self.walk_dir = snap(self.walk_dir + d)
        self.cur_edge = self._edge(n.id, self.walk_dir, turn.t_end, walked=True).id
        self._say("turn", turn.t_start, node=n.id, delta=round(turn.delta), dir=self.walk_dir)

    def _set_axes(self, t: float):
        """The first steady corridor becomes map 0: rotate everything built so far (it was
        relative to the provisional start heading) by the snapped difference."""
        new_base = self.turns.ref
        shift = snap((self.base or 0.0) - new_base)
        self.base, self.axes_set = new_base, True
        if shift:
            for e in self.edges:
                e.dir = snap(e.dir + shift)
            for n in self.nodes:
                n.exits = {snap(d + shift): eid for d, eid in n.exits.items()}
                n.came = None if n.came is None else snap(n.came + shift)
            self.pending = [(tt, snap(d + shift), *rest) for tt, d, *rest in self.pending]
            self.walk_dir = snap(self.walk_dir + shift)
        self._say("axes", t, base=round(new_base, 1), shift=shift)

    def place(self, t: float, kind: str, side: Optional[str] = None):
        if self.cur_node is None:
            self.start(t)
        if kind == "open_area" and not self.in_open_area:
            n = self._arrive("open_area", t)
            self.in_open_area = True
            self.cur_edge = None
            self._say("open_area", t, node=n.id)
        elif kind == "leave_open_area" and self.in_open_area:
            self.in_open_area = False
            n = self.nodes[self.cur_node]
            self.turns.ref = self.turns._u                # leaving: heading is fresh
            self.walk_dir = self.map_dir()
            self.cur_edge = self._edge(n.id, self.walk_dir, t, walked=True).id
            self._say("leave_open_area", t, node=n.id, dir=self.edge().dir)
        elif kind in ("hallway", "entrance") and not self.in_open_area and side in ("left", "right"):
            d = self.walk_dir
            n = self._arrive("junction", t, reuse_within=1.0)
            self._edge(n.id, d + (90 if side == "right" else -90), None, walked=False,
                       kind="corridor" if kind == "hallway" else "entrance")
            self.cur_edge = self._edge(n.id, d, t, walked=True).id      # straight on, for now
            self._say(kind, t, node=n.id, side=side)

    def sign(self, t: float, entries, sign_id=None):
        """entries: (text, arrow angle relative to the heading or None, goal level or None)."""
        here = self.nodes[self.cur_node] if self.cur_node is not None else None
        at_junction = here is not None and here.kind != "start" and t - here.t <= AT_JUNCTION_S
        for text, angle, level in entries:
            if angle is None:
                e = self.edge()
                if e is not None:                       # a label for this place/corridor
                    self._vote(e, text, level, t, sign_id)
                continue
            d = snap(self.heading_map() + angle)
            if at_junction or self.in_open_area:
                self._vote(self._edge(here.id, d, None, walked=False), text, level, t, sign_id)
            else:
                self.pending.append((t, d, text, level, sign_id))
        self._say("sign", t, sign=sign_id, n=len(entries))

    def room(self, t: float, text: str, value: Optional[int] = None, side: Optional[str] = None):
        e = self.edge()
        if e is not None:
            e.rooms.append(RoomSeen(text, value, side, t))

    def steps(self, t: float, n: int):
        e = self.edge()
        if e is not None:
            e.steps += n

    # ------------------------------------------------------------ queries
    def ways_out(self, node: Optional[int] = None) -> list[WayOut]:
        """Exits of a node (default: the current one) other than the way we came, plus the
        exits the signs announced for the junction ahead (pending), relative to the heading;
        exits with something known about the goal first."""
        h = self.heading_map()
        out = []
        nid = self.cur_node if node is None else node
        came = self.nodes[nid].came if nid is not None else None
        if nid is not None:
            for d, eid in self.nodes[nid].exits.items():
                if d == came:
                    continue
                ed = self.edges[eid]
                out.append(self._way(d, h, ed))
        if node is None and self.pending:
            ahead = {}
            for t, d, text, level, sid in self.pending:
                ed = ahead.setdefault(d, Edge(-1, -1, d))
                self._vote(ed, text, level, t, sid)
            out += [self._way(d, h, ed) for d, ed in ahead.items()]
        return sorted(out, key=lambda w: (not w.goal_labels, abs(w.rel)))

    @staticmethod
    def _way(d, h, ed) -> WayOut:
        labs = sorted(ed.labels.values(), key=lambda l: -l.votes)
        return WayOut(d, wrap(d - h), ed, [l for l in labs if l.goal_level], [l for l in labs if not l.goal_level])

    def latest_goal_sign(self):
        """(time, map dir, label, where) of the most recent sign entry about the goal, or None.
        `where`: "next" (about the junction still ahead), "here" (an exit of the junction the
        user is at, not taken yet) or None (a junction already passed)."""
        best = None
        cands = []
        for e in self.edges:
            here = e.a == self.cur_node and e.id != self.cur_edge and not e.walked
            for l in e.labels.values():
                if l.goal_level:
                    cands.append((e.dir, l, "here" if here else None))
        cands += [(d, Label(text, level, 1, [t]), "next") for t, d, text, level, _ in self.pending if level]
        for d, l, where in cands:
            if best is None or l.seen[-1] > best[0]:
                best = (l.seen[-1], d, l, where)
        return best

    def last_room(self) -> Optional[RoomSeen]:
        rooms = [r for e in self.edges for r in e.rooms]
        return max(rooms, key=lambda r: r.t) if rooms else None

    def room_trend(self, eid: Optional[int] = None, n: int = 3) -> Optional[str]:
        """'rising' / 'falling' if the last n numbered rooms on the edge mostly move one way."""
        e = self.edge(eid)
        if e is None:
            return None
        vals = [r.value for r in e.rooms if r.value is not None][-n:]
        if len(vals) < n:
            return None
        steps = [b - a for a, b in zip(vals, vals[1:]) if b != a]
        if steps and all(s > 0 for s in steps):
            return "rising"
        if steps and all(s < 0 for s in steps):
            return "falling"
        return None

    def to_dict(self) -> dict:
        return dict(
            base=self.base,
            nodes=[dict(id=n.id, kind=n.kind, t=round(n.t, 2), exits={str(int(d)): e for d, e in n.exits.items()})
                   for n in self.nodes],
            edges=[dict(id=e.id, a=e.a, b=e.b, dir=e.dir, kind=e.kind, walked=e.walked,
                        t=[e.t_start, e.t_end], steps=e.steps,
                        labels={k: dict(votes=v.votes, goal=v.goal_level) for k, v in e.labels.items()},
                        rooms=[r.text for r in e.rooms]) for e in self.edges])


# ---------------------------------------------------------------- from step 1's sign reads

def entries_from_read(entries, rel, mount, target, rule, ocr_text=None, context=None):
    """A read sign (step 1: Gemma entries, where it is `rel`, `mount`) -> (signs, rooms) for
    Memory.sign() / Memory.room(): signs = [(text, arrow angle or None, goal level or None)],
    rooms = [(text, number or None)] for entries naming a room without an arrow (door plates,
    room signs). Goal levels come from step 1's matcher (EXACT, RANGE, ...); an entry that
    contradicts the goal (other building, other floor) gets none; building matches count only
    until the user is inside the goal's building, floor matches only from another floor
    (`context`: step 1's matcher.Context, what is known about where the user is)."""
    from signnav.direction import arrow_angle
    from signnav.matcher import MatchLevel, match_sign
    m = match_sign(target, entries, rule, ocr_text, context)
    signs, rooms = [], []
    for r in m.results:
        e = r.entry
        text = e.source or e.raw
        level = r.level.name if r.level > MatchLevel.NONE and not r.contradiction else None
        # A building match is a direction only until the user is inside the goal's building
        # (then every sign there carries it, pointing every way); a floor match only when the
        # user is known to be on another floor.
        ctx = context
        if r.level == MatchLevel.BUILDING and ctx is not None and ctx.user_building is not None                 and ctx.user_building == (target.building or (target.room.building if target.room else None)):
            level = None
        if r.level == MatchLevel.FLOOR and (ctx is None or ctx.user_floor is None
                                            or ctx.user_floor == getattr(target, "floor", None)):
            level = None
        if e.arrow in (None, "none", "unclear"):
            if e.rooms and not e.ranges:
                rid = e.rooms[0]
                rooms.append((rid.text, rid.key[-1] if rid.key else None))
            else:
                signs.append((text, None, level))
            continue
        signs.append((text, arrow_angle(e.arrow, rel, mount), level))
    return signs, rooms
