"""memory.py: the step-2 graph built from heading, junction events, signs and room plates."""
import pytest

from signnav.direction import arrow_angle
from signnav.memory import Memory, TurnDetector, snap


def walk(m, t0, t1, yaw, dt=0.1):
    """Feed a steady heading from t0 to t1."""
    t = t0
    while t < t1 - 1e-9:
        m.heading(t, yaw)
        t += dt
    return t1


def turn(m, t0, yaw0, yaw1, dur=1.5, dt=0.1):
    """A smooth turn from yaw0 to yaw1."""
    n = int(dur / dt)
    for i in range(n + 1):
        m.heading(t0 + i * dt, yaw0 + (yaw1 - yaw0) * i / n)
    return t0 + dur


def test_snap():
    assert snap(3) == 0 and snap(87) == 90 and snap(-95) == -90 and snap(178) == -180
    assert snap(44) == 45 and snap(-137) == -135      # clearly diagonal
    assert snap(25) == 0                               # not diagonal enough


def test_glance_is_not_a_turn():
    d = TurnDetector()
    turns = []
    for i in range(100):                       # 10 s straight with a 0.6 s glance right
        t = i * 0.1
        yaw = 70.0 if 4.0 <= t < 4.6 else 0.0
        r = d.feed(t, yaw)
        if r:
            turns.append(r)
    assert turns == []


def test_lasting_turn_detected():
    d = TurnDetector()
    out = [d.feed(i * 0.1, 0.0 if i < 30 else 92.0) for i in range(80)]
    turns = [r for r in out if r]
    assert len(turns) == 1 and snap(turns[0].delta) == 90


def test_straight_hallway_then_left_turn():
    m = Memory()
    m.start(0.0, 10.0)                         # start heading 10 deg (gyro offset)
    t = walk(m, 0.1, 8.0, 10.0)                # sets the axes: map 0 = this corridor
    assert m.axes_set and m.walk_dir == 0
    m.place(t, "hallway", "left")              # seen a few metres before reaching it
    t = walk(m, t, t + 3.0, 10.0)
    t = turn(m, t, 10.0, -80.0)                # takes it: left
    t = walk(m, t, t + 5.0, -80.0)
    assert m.walk_dir == -90
    j = [n for n in m.nodes if n.kind == "junction"]
    assert len(j) == 1, "the hallway event and the turn are one junction"
    exits = j[0].exits
    assert set(exits) == {-180, 0, -90}        # back, straight (seen), left (walked)
    assert m.edges[exits[-90]].walked and not m.edges[exits[0]].walked


def test_sign_arrow_votes_for_the_exit_at_the_next_junction():
    m = Memory()
    m.start(0.0, 0.0)
    t = walk(m, 0.1, 5.0, 0.0)
    m.sign(t, [("214", -90.0, "exact"), ("Restrooms", 90.0, None)], sign_id=7)
    ways = m.ways_out()                        # before the junction: announced exits ahead
    assert ways[0].rel == -90 and ways[0].goal_labels[0].text == "214"
    t = walk(m, t, t + 4.0, 0.0)
    m.place(t, "hallway", "left")
    j = m.nodes[m.cur_node]
    left = m.edges[j.exits[-90]]
    assert left.labels["214"].votes == 1 and left.labels["214"].goal_level == "exact"
    assert m.edges[j.exits[90]].labels["Restrooms"].votes == 1   # an exit the sign announced
    best = m.latest_goal_sign()
    assert best[1] == -90 and best[2].text == "214"


def test_sign_at_a_junction_refers_to_it():
    m = Memory()
    m.start(0.0, 0.0)
    t = walk(m, 0.1, 5.0, 0.0)
    m.place(t, "hallway", "right")
    m.sign(t + 1.0, [("Lab 3", 90.0, None)])
    j = m.nodes[m.cur_node]
    assert "Lab 3" in m.edges[j.exits[90]].labels
    assert not m.pending


def test_votes_add_up():
    m = Memory()
    m.start(0.0, 0.0)
    t = walk(m, 0.1, 3.0, 0.0)
    m.place(t, "hallway", "left")
    m.sign(t + 0.5, [("214", -90.0, "exact")], sign_id=1)
    m.sign(t + 1.5, [("214", -90.0, "exact")], sign_id=2)
    lab = m.edges[m.nodes[m.cur_node].exits[-90]].labels["214"]
    assert lab.votes == 2 and lab.signs == [1, 2]


def test_open_area_ignores_head_turns():
    m = Memory()
    m.start(0.0, 0.0)
    t = walk(m, 0.1, 3.0, 0.0)
    m.place(t, "open_area")
    t = turn(m, t, 0.0, 120.0)                 # looking around inside
    t = turn(m, t, 120.0, -60.0)
    t = walk(m, t, t + 2.0, 90.0)
    assert not [n for n in m.nodes if n.kind == "junction"]
    m.place(t, "leave_open_area")
    t = walk(m, t, t + 3.0, 90.0)
    assert m.walk_dir == 90                    # leaves heading right of the first corridor
    oa = [n for n in m.nodes if n.kind == "open_area"][0]
    assert 90 in oa.exits and m.edges[oa.exits[90]].walked


def test_rooms_and_trend():
    m = Memory()
    m.start(0.0, 0.0)
    for i, v in enumerate((220, 218, 216)):
        m.room(1.0 + i, str(v), v, "right")
    assert m.room_trend() == "falling"
    assert m.last_room().text == "216"


def test_arrow_angle_matches_spoken_rules():
    assert arrow_angle("up", 0.0, "facing") == 0
    assert arrow_angle("left", 0.0, "facing") == -90
    assert arrow_angle("up-right", 0.0, "facing") == 45
    assert arrow_angle("left", 80.0, "wall") == 0       # right-wall sign: its left is ahead
    assert arrow_angle("left", -80.0, "wall") == -180   # left-wall sign: its left is behind
    assert arrow_angle("up", 80.0, "wall") is None      # no agreed meaning
    assert arrow_angle("none", 0.0, "facing") is None


@pytest.mark.parametrize("start_yaw", [0.0, 37.0, -170.0])
def test_axes_independent_of_gyro_offset(start_yaw):
    m = Memory()
    m.start(0.0, start_yaw)
    t = walk(m, 0.1, 5.0, start_yaw)
    t = turn(m, t, start_yaw, start_yaw + 90)
    walk(m, t, t + 4.0, start_yaw + 90)
    assert [e.dir for e in m.edges if e.walked] == [0, 90]


def _goal(goal="014-190"):
    from signnav.roomid import rule_for_goal
    from signnav.targets import parse_target
    rule = rule_for_goal(goal)
    return parse_target(goal, rule), rule


def test_entries_from_read_levels_and_plates():
    from signnav.memory import entries_from_read
    target, rule = _goal()
    signs, rooms = entries_from_read(
        [{"text": "014-190", "arrow": "left"}, {"text": "Building 14", "arrow": "right"},
         {"text": "Restrooms", "arrow": "up"}],
        rel=0.0, mount="facing", target=target, rule=rule)
    by = {t: (a, lvl) for t, a, lvl in signs}
    assert by["014-190"] == (-90.0, "EXACT")
    assert by["Building 14"] == (90.0, "BUILDING")    # not inside building 14 yet: a direction
    from signnav.matcher import Context
    signs, _ = entries_from_read([{"text": "Building 14", "arrow": "right"}], 0.0, "facing",
                                 target, rule, context=Context(user_building=14))
    assert signs[0][2] is None                         # inside it: context only
    assert by["Restrooms"] == (0.0, None)
    signs, rooms = entries_from_read([{"text": "014-188", "arrow": "none"}], 60.0, "wall", target, rule)
    assert rooms == [("014-188", 188)] and not signs


def test_read_into_graph_end_to_end():
    from signnav.memory import entries_from_read
    target, rule = _goal()
    m = Memory()
    m.start(0.0, 0.0)
    t = walk(m, 0.1, 4.0, 0.0)
    signs, _ = entries_from_read([{"text": "014-190", "arrow": "left"}], 0.0, "facing", target, rule)
    m.sign(t, signs, sign_id=3)
    t = walk(m, t, t + 3.0, 0.0)
    m.place(t, "hallway", "left")
    best = m.latest_goal_sign()
    assert best[1] == -90 and best[2].goal_level == "EXACT"
    assert m.ways_out()[0].rel == -90


def test_entrance_on_a_sign_implied_exit_keeps_entrance_kind():
    m = Memory()
    m.start(0.0, 0.0)
    for t in range(0, 80):
        m.heading(t / 10, 0.0)
    m.pending.append((7.5, 90.0, "14", "BUILDING", 1))     # a sign: the goal is right, ahead
    m.place(8.0, "entrance", "right")
    n = m.nodes[m.cur_node]
    e = m.edges[n.exits[90.0]]
    assert e.kind == "entrance" and "14" in e.labels
