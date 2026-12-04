"""Room numbers as people say them (spoken_numbers.py)."""
import pytest

from signnav.goal_intake import parse_goal
from signnav.spoken_numbers import spoken_to_digits


@pytest.mark.parametrize("said,digits", [
    ("two fourteen", "214"),
    ("twenty eighty", "2080"),
    ("twenty-eighty", "2080"),
    ("two one four", "214"),
    ("two hundred fourteen", "214"),
    ("two hundred and fourteen", "214"),
    ("a hundred and five", "105"),
    ("twelve hundred", "1200"),
    ("twelve hundred five", "1205"),
    ("two thousand eighty", "2080"),
    ("two thousand and eighty", "2080"),
    ("two thousand three hundred", "2300"),
    ("fourteen oh five", "1405"),
    ("one oh five", "105"),
    ("twenty twenty one", "2021"),
    ("two twenty eight", "228"),
    ("oh one four dash one ninety", "014-190"),
    ("C two point fifteen", "C2.15"),
    ("L three dash oh seven", "L3-07"),
    ("one twenty B", "120B"),
    ("2:14", "214"),                       # the recogniser wrote it as a time
    ("2 fourteen", "214"),
    ("fourteen", "14"),                    # the whole reply is a number
])
def test_spoken_numbers(said, digits):
    assert spoken_to_digits(said) == digits


@pytest.mark.parametrize("said,out", [
    ("room A one forty", "room A140"),
    ("room a one forty", "room A140"),
    ("room one", "room 1"),
    ("level two room fourteen", "level 2 room 14"),
    ("the one on the left", "the one on the left"),   # a lone "one" is a word
    ("oh, radiology", "oh, radiology"),
    ("I want to go to room 214", "I want to go to room 214"),
])
def test_numbers_in_sentences(said, out):
    assert spoken_to_digits(said) == out


@pytest.mark.parametrize("said,room,names", [
    ("take me to two fourteen", "214", []),
    ("I need room twenty eighty", "2080", []),
    ("Dr Tan's office, room two fourteen", "214", ["Dr Tan's office"]),
    ("room A one forty please", "A140", []),
    ("oh one four dash one ninety", "014-190", []),
    ("the toilets on level two", None, ["toilets on level 2"]),
])
def test_spoken_goal(said, room, names):
    g = parse_goal(said)
    assert g.room == room and g.names == names
