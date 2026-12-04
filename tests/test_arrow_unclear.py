"""The "unclear" arrow (arrows.py: an arrow serves the entry but its direction isn't sure)
downstream: vocabulary, matcher, guide, speech, chat card, SiGNgapore scoring. It must never
act as "none" (this place / arrival)."""
from signnav.annotate import _arrow_note
from signnav.direction import UNCLEAR_PHRASE, describe
from signnav.entries import canonical_arrow, parse_entry
from signnav.evaluation.eval_signgapore import to_sg
from signnav.guide import Guide, Read
from signnav.matcher import match_sign
from signnav.targets import load_rule, parse_target

M = load_rule("multi_building")

AHEAD = dict(rel=0.0, mount="facing")


def read(sid, t, *entries):
    return Read(sign_id=sid, entries=[{"text": x, "arrow": a} for x, a in entries], t=t, **AHEAD)


def test_unclear_is_kept_and_is_not_locational():
    assert canonical_arrow("unclear") == "unclear"
    e = parse_entry("014-190", "unclear", M)[0]
    assert e.arrow == "unclear" and not e.locational


def test_goal_with_an_unclear_arrow_is_not_arrival():
    m = match_sign(parse_target("014-190", M), [{"text": "014-190", "arrow": "unclear"}], M)
    assert not m.arrived and m.arrow == "unclear"


def test_guide_says_unclear_once_then_speaks_the_clear_read():
    g = Guide("A140")
    d = g.on_read(read(7, 0.0, ("A140", "unclear")))
    assert d.kind == "spoken" and "isn't clear yet" in d.text and "arrival" not in d.kind
    assert g.current is None                            # not kept as the instruction
    assert g.on_read(read(7, 1.0, ("A140", "unclear"))).kind == "noted"
    d = g.on_read(read(7, 2.0, ("A140", "left")))      # same sign, read clearly from closer
    assert d.kind == "spoken" and "to the left" in d.text


def test_describe_says_the_arrow_is_not_clear():
    s = describe([{"text": "Toilets", "arrow": "unclear"}, {"text": "Exit", "arrow": "left"}], 0.0, "facing")
    assert f"Toilets, {UNCLEAR_PHRASE}." in s and "Exit" in s


def test_chat_card_note():
    assert _arrow_note({"arrow": "left"}) == ""
    assert _arrow_note({"arrow": "up-left", "arrow_gemma": "left", "arrow_source": "classifier"}) \
        == "  [classifier; Gemma: left]"
    assert "unclear" in _arrow_note({"arrow": "unclear", "arrow_gemma": "left",
                                     "arrow_source": "conflict-unclear", "arrow_found": "right"})


def test_signgapore_scoring_never_counts_unclear_as_locational():
    assert to_sg("Up Escalator", "unclear") == "unclear"
    assert to_sg("Exit", "none") == "locational"
