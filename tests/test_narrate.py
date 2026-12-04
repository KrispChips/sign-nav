"""narrate.py: what gets said from the walk's memory (margin rule, wording), and the step-2
voice commands."""
from signnav import commands
from signnav import narrate
from signnav.memory import Memory
from test_memory import walk


def corridor_with_votes(left=0, right=0, straight=0, level="EXACT", text="214"):
    m = Memory()
    m.start(0.0, 0.0)
    t = walk(m, 0.1, 4.0, 0.0)
    sid = 0
    for angle, n in ((-90.0, left), (90.0, right), (0.0, straight)):
        for _ in range(n):
            sid += 1
            m.sign(t, [(text, angle, level)], sign_id=sid)
            t += 0.5
    t = walk(m, t, t + 3.0, 0.0)
    return m, t


def test_clear_majority_is_said_as_information():
    m, t = corridor_with_votes(left=2, right=1)
    m.place(t, "hallway", "left")
    assert narrate.junction(m, "left", "214") == "Hallway left. Signs said 214, left."


def test_one_vote_is_not_enough():
    m, t = corridor_with_votes(right=1)
    m.place(t, "hallway", "right")
    assert narrate.junction(m, "right", "214") is None
    assert narrate.junction(m, "right", "214", detail="detailed") == "Hallway right. No signs about 214 here."


def test_tie_is_a_disagreement():
    m, t = corridor_with_votes(left=2, right=2)
    m.place(t, "hallway", "left")
    assert narrate.junction(m, "left", "214") == "Hallway left. Signs disagree about 214."


def test_building_level_names_the_building():
    m, t = corridor_with_votes(straight=3, level="BUILDING", text="14")
    m.place(t, "hallway", "right")
    assert narrate.junction(m, "right", "014-190", building=14) == \
        "Hallway right. Signs said building 14, straight on."


def test_answers():
    m, t = corridor_with_votes(left=2)
    assert narrate.which_way(m, "214", t).startswith("214: left, at the next junction. Sign seen")
    assert "214 should be left at the next junction" in narrate.where_am_i(m, "214", t)
    m.place(t, "hallway", "left")
    assert narrate.whats_here(m, "214").startswith("Left: 214, 2 signs.")
    assert narrate.which_way(m, "214", t + 1).startswith("214: left, here.")   # at the junction
    t = walk(m, t, t + 2.0, 0.0)
    from test_memory import turn
    t = turn(m, t, 0.0, -90.0)                  # takes the left
    walk(m, t, t + 3.0, -90.0)
    assert "junction you've passed" in narrate.which_way(m, "214", t + 4)


def test_nothing_known():
    m = Memory()
    m.start(0.0, 0.0)
    assert narrate.which_way(m, "214", 5.0) == "No sign about 214 yet."
    assert narrate.where_am_i(m, "214", 5.0) == "I don't know yet. No signs read so far."


def test_wrong_way():
    m = Memory()
    m.start(0.0, 0.0)
    for i, v in enumerate((220, 218, 216)):
        m.room(1.0 + i, str(v), v, "right")
    assert narrate.wrong_way(m, 230, "230") == "Rooms going down. 230 is behind you."
    assert narrate.wrong_way(m, 210, "210") is None


def test_way_words():
    assert [narrate.way_word(a) for a in (0, -90, 90, 45, -135, 180)] == \
        ["straight on", "left", "right", "ahead right", "back left", "behind you"]


def test_step2_commands_parse():
    p = commands.parse
    assert p("where am I").kind == "where"
    assert p("what's here").kind == "here"
    assert p("which way did the sign say").kind == "which"   # not a route note
    assert p("more detail").kind == "more" and p("brief mode").kind == "less"
    assert p("I usually go left").kind == "note"


def test_one_vote_per_sign():
    m = Memory()
    m.start(0.0, 0.0)
    t = walk(m, 0.1, 3.0, 0.0)
    for _ in range(3):                          # the same sign re-read three times
        m.sign(t, [("214", -90.0, "EXACT")], sign_id=5)
    m.place(t + 1, "hallway", "left")
    lab = m.edges[m.nodes[m.cur_node].exits[-90]].labels["214"]
    assert lab.votes == 1


# ---- junction speech (user 2026-12-04): earcon instead of "Hallway left.", hint once when clear

def test_junction_clear_now_gives_earcon_and_hint_without_the_warning():
    m, t = corridor_with_votes(left=2, right=1)
    m.place(t, "hallway", "left")
    js = narrate.JunctionSpeech()
    assert js.at_junction(m, t, "left", "214") == ("junction", "Signs said 214, left.")
    m.sign(t + 1.0, [("214", -90.0, "EXACT")], sign_id=99)
    assert js.after_sign(m, t + 1.0, "214") is None          # said once, not again


def test_junction_nothing_known_is_earcon_only_in_brief():
    m, t = corridor_with_votes(right=1)
    m.place(t, "hallway", "right")
    assert narrate.JunctionSpeech().at_junction(m, t, "right", "214") == ("junction", None)
    assert narrate.JunctionSpeech().at_junction(m, t, "right", "214", detail="detailed") == \
        ("junction", "Hallway right. No signs about 214 yet.")


def test_junction_hint_comes_late_when_signs_clear_the_margin():
    m, t = corridor_with_votes()
    m.place(t, "hallway", "left")
    js = narrate.JunctionSpeech()
    assert js.at_junction(m, t, "left", "214") == ("junction", None)
    m.sign(t + 1.0, [("214", -90.0, "EXACT")], sign_id=1)
    assert js.after_sign(m, t + 1.0, "214") is None           # one vote: not yet
    m.sign(t + 2.0, [("214", -90.0, "EXACT")], sign_id=2)
    assert js.after_sign(m, t + 2.0, "214") == "Signs said 214, left."
    m.sign(t + 2.5, [("214", -90.0, "EXACT")], sign_id=3)
    assert js.after_sign(m, t + 2.5, "214") is None           # once per junction


def test_junction_hint_not_said_after_the_window_or_once_closed():
    m, t = corridor_with_votes()
    m.place(t, "hallway", "left")
    js = narrate.JunctionSpeech(window=4.0)
    js.at_junction(m, t, "left", "214")
    for k, dt in enumerate((5.0, 5.5)):
        m.sign(t + dt, [("214", -90.0, "EXACT")], sign_id=k)
    assert js.after_sign(m, t + 5.5, "214") is None
    js.at_junction(m, t + 6.0, "left", "214")
    js.close()                                                 # e.g. the guide spoke the sign
    assert js.after_sign(m, t + 6.5, "214") is None
