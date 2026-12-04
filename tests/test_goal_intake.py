"""Asking where the user wants to go at start-up (goal_intake.py): a room number, a name, or
both; said back and confirmed before guidance starts."""
import pytest

from signnav.goal_intake import QUESTION, GoalIntake, parse_goal
from signnav.guide import Guide


@pytest.mark.parametrize("said,room,names", [
    ("room 214", "214", []),
    ("014-190", "014-190", []),
    ("take me to room A140 please", "A140", []),
    ("Radiology", None, ["Radiology"]),
    ("I'm looking for the toilets", None, ["toilets"]),
    ("uh I need to get to the library", None, ["library"]),
    ("I'd like to go to Dr Tan's office, room 214", "214", ["Dr Tan's office"]),
    ("Dr Tan's office in room C2.15", "C2.15", ["Dr Tan's office"]),
    ("can you take me to radiology which is room 1200", "1200", ["radiology"]),
    ("Room 214 Dr Tan", "214", ["Dr Tan"]),
    ("actually room 1200", "1200", []),
])
def test_parse_goal(said, room, names):
    g = parse_goal(said)
    assert g.room == room and g.names == names


@pytest.mark.parametrize("said", ["exit 3", "the toilet on level 2"])
def test_numbers_that_are_not_rooms_stay_in_the_name(said):
    g = parse_goal(said)
    assert g.room is None and g.text


def test_both_room_and_name_reach_the_guide():
    g = parse_goal("Dr Tan's office, room 214")
    guide = Guide(g.text, names=g.aliases)
    assert guide.target.room_id == "214"
    assert guide.target.aliases == ["Dr Tan's office"]
    assert "214, Dr Tan's office" in guide.start(0.0).text


def test_asks_then_confirms_before_accepting():
    i = GoalIntake()
    assert i.start() == QUESTION
    assert i.hear("room 214") == "Room 214. Is that right?"
    assert not i.done
    assert i.hear("yes") is None          # the guide's "Guiding to ..." follows
    assert i.done and i.goal.text == "214"


def test_no_asks_again_and_a_new_answer_replaces_the_old():
    i = GoalIntake()
    i.hear("room 214")
    assert i.hear("no") == f"Okay. {QUESTION}"
    assert i.hear("radiology") == "Radiology. Is that right?"
    assert i.hear("no, room 1200 instead") == "Room 1200. Is that right?"
    i.hear("that's right")
    assert i.goal.room == "1200"


def test_repeat_and_reask():
    i = GoalIntake()
    assert i.hear("what was that") == QUESTION
    i.hear("radiology")
    assert i.hear("what was that") == "Radiology. Is that right?"
    assert i.again() == "Radiology. Is that right?"


def test_no_destination_reads_every_sign():
    i = GoalIntake()
    assert "read every sign" in i.hear("just read the signs")
    i.hear("yes")
    assert i.done and i.no_goal and i.goal is None
