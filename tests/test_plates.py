"""Simple door plates read by plain OCR (plates.py): what counts as one, and agreement."""
import pytest

from signnav.plates import PlateReader, classify, room_id


@pytest.mark.parametrize("lines,room,names", [
    ([("010-A146", 1.0)], "010-A146", []),
    ([("014-190", 1.0), ("Kxaq vtm", 0.55)], "014-190", []),        # unreadable name: ignored
    ([("014-190", 0.99), ("Mechanical Engineering", 0.95)], "014-190", ["Mechanical Engineering"]),
    ([("Room 214", 0.98)], "214", []),
    ([("1080", 0.97)], "1080", []),
    ([("C2.15", 0.99)], "C2.15", []),
])
def test_simple_plates(lines, room, names):
    p = classify(lines)
    assert p is not None and p.room == room and p.names == names
    assert p.entries[0] == {"text": room, "arrow": "none"}


@pytest.mark.parametrize("lines", [
    [("014-1", 0.98), ("014-190", 1.0)],                 # two numbers
    [("Offices A121 - A128", 0.99)],                      # a range
    [("14", 1.0), ("16", 1.0), ("18 thru 60", 0.98)],     # directional numbers
    [("201 202 203", 0.99)],                              # a list of rooms
    [("014-190", 1.0), ("→", 0.7)],                       # an arrow
    [("EXIT", 1.0)],
    [("10", 0.99), ("First Level", 1.0)],                 # building / level sign
    [("214", 0.99), ("Level 2", 0.99)],
    [("214", 0.99), ("Toilets", 0.99)],
    [("014-190", 0.85)],                                  # not sure enough of the number
    [],
])
def test_not_simple_plates_go_to_gemma(lines):
    assert classify(lines) is None


def test_room_id_needs_three_digits():
    assert room_id("14") is None and room_id("B1") is None and room_id("A146") == "A146"


def test_views_must_agree():
    pr = PlateReader(views=2)
    assert pr.update(1, [("014-190", 1.0)]) is None             # one view isn't enough
    assert pr.update(1, [("014-19", 0.97)]) is None              # disagrees
    assert pr.update(1, [("014-190", 1.0)]) is None              # disagrees with the last one
    assert pr.update(1, [("014-190", 0.99)]).room == "014-190"   # two in a row agree
    pr2 = PlateReader(views=2)
    pr2.update(2, [("010-A146", 1.0)])
    p = pr2.update(2, [("010-A146", 0.96)])
    assert p.room == "010-A146"
    assert pr2.update(2, [("010-A146", 1.0)]) is None           # read once only


def test_cut_off_view_doesnt_count():
    pr = PlateReader(views=2)
    pr.update(1, [("014-1", 1.0)], truncated=True)
    assert pr.update(1, [("014-190", 1.0)]) is None
    assert pr.update(1, [("014-190", 1.0)]).room == "014-190"
