"""Pairing arrows with entries and the decision policy (arrows.pair / arrows.decide): rules
on hand-made layouts (no model, no image), then the sign-sim fixtures with their labelled
arrows and text (pairing alone; needs tests/fixtures/arrows, kept locally)."""
import glob
import os
import sys

import pytest

from signnav import arrows
from signnav.arrows import ARROW, UNCLEAR, UNSURE, Arrow, Layout, Pair, decide, entry_box, ocr_words, pair

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "arrows")


def line(text, x0, y0, h=20, cw=10):
    """An OCR line (text, conf, box, chars) with one 10 px box per character."""
    chars, x = [], x0
    for ch in text:
        if ch != " ":
            chars.append((ch, [x, y0, x + cw, y0 + h]))
        x += cw
    return (text, 1.0, [x0, y0, x0 + cw * len(text), y0 + h], chars)


def arrow(x0, y0, direction, size=20, status=ARROW, prob=0.95):
    return Arrow((x0, y0, x0 + size, y0 + size), status, direction, prob, 0.02)


def e(text, a="none", src="text"):
    return {"text": text, "arrow": a, "from": src}


# ---------------------------------------------------------------- where the entry is

def test_entry_box_one_line_and_wrapped():
    lines = [line("MAIL ROOM", 100, 0), line("Rideshare Pickup", 100, 30), line("Level 1", 100, 55)]
    words = ocr_words(lines)
    assert entry_box("Mail Room", words) == (100, 0, 190, 20)
    b = entry_box("Rideshare Pickup Level 1", words)          # wraps onto the next line
    assert b[1] == 30 and b[3] == 75
    assert entry_box("Radiology Department West", words) is None


def test_words_leave_out_an_arrow_read_into_the_line():
    w = ocr_words([line("←Lobby", 100, 0)])
    assert w[0].tokens == ["LOBBY"] and w[0].box[0] == 110       # the "←" box is not text


# ---------------------------------------------------------------- row rule

def test_row_rule_either_end():
    lines = [line("TOILETS", 100, 0), line("EXIT", 100, 40)]
    found = [arrow(200, 0, "up"), arrow(70, 40, "left")]
    p = pair([e("Toilets", "up"), e("Exit", "left")], lines, found)
    assert [x.arrow.direction for x in p] == ["up", "left"] and {x.rule for x in p} == {"row"}


def test_row_rule_takes_the_nearest_end():
    # split row: "<- Ground Transportation ........ [icons] ->"
    lines = [line("Ground Transportation", 100, 0)]
    near, far = arrow(70, 0, "left"), arrow(600, 0, "right")
    assert pair([e("Ground Transportation", "left")], lines, [far, near])[0].arrow is near


def test_text_or_a_divider_between_blocks_the_row():
    lines = [line("CAFE", 100, 0), line("BANK", 250, 0)]
    found = [arrow(330, 0, "right")]
    p = pair([e("Cafe", "up"), e("Bank", "right")], lines, found)
    assert p[0].arrow is None and p[1].arrow is found[0]
    lay = Layout(vseps=[(300, -20, 303, 60)])
    p = pair([e("Bank", "right")], [line("BANK", 250, 0)], found, lay)
    assert p[0].arrow is None


def test_arrow_merged_into_the_line_box_counts_at_its_end():
    lines = [("<Lobby", 1.0, [100, 0, 160, 20], [])]           # no character boxes
    a = arrow(100, 0, "left", size=10)
    assert pair([e("Lobby", "left")], lines, [a])[0].arrow is a


# ---------------------------------------------------------------- block rule

def test_one_arrow_beside_a_block_serves_every_line():
    lines = [line("Physics", 100, 0), line("Chemistry", 100, 25), line("Biology", 100, 50)]
    a = arrow(50, 20, "up-left", size=30)
    p = pair([e("Physics", "left"), e("Chemistry", "left"), e("Biology", "left")], lines, [a])
    assert all(x.arrow is a for x in p)
    assert [x.rule for x in p] == ["block", "row", "block"]


def test_a_horizontal_rule_ends_the_block():
    lines = [line("Physics", 100, 0), line("Chemistry", 100, 25), line("Biology", 100, 50)]
    a = arrow(50, 0, "left", size=20)
    lay = Layout(hseps=[(90, 46, 300, 48)])
    p = pair([e("Physics", "left"), e("Chemistry", "left"), e("Biology", "none")], lines, [a], lay)
    assert p[1].arrow is a and p[2].arrow is None


# ---------------------------------------------------------------- symbols

def test_symbols_take_the_icon_row_after_their_text():
    lines = [line("Lost and Found", 100, 0), line("Chapel", 100, 25), line("Concourse A", 100, 110)]
    lay = Layout(icons=[(100, 55, 200, 80), (100, 140, 180, 165)])
    right, down = arrow(260, 55, "right", size=25), arrow(260, 140, "down", size=25)
    ents = [e("Lost and Found", "right"), e("Chapel", "right"), e("Toilets", "right", "symbol"),
            e("Concourse A", "down"), e("Taxi", "down", "symbol")]
    p = pair(ents, lines, [right, down], lay)
    assert p[2].arrow is right and p[4].arrow is down


def test_symbols_without_icon_rows_take_the_only_direction():
    lines = [line("Exit", 100, 0)]
    a, b = arrow(200, 0, "left"), arrow(200, 60, "left", prob=0.99)
    p = pair([e("Exit", "left"), e("Toilets", "right", "symbol")], lines, [a, b])
    assert p[1].arrow is b and p[1].rule == "only-direction"
    c = arrow(200, 120, "up")
    assert pair([e("Toilets", "right", "symbol")], lines, [a, c])[0].arrow is None


# ---------------------------------------------------------------- policy

P_CONF, P_UNSURE = Pair((0, 0, 1, 1), arrow(0, 0, "up-left"), "row"), \
    Pair((0, 0, 1, 1), arrow(0, 0, "up-left", status=UNSURE, prob=0.5), "row")


@pytest.mark.parametrize("gemma,p,unsure,want,source", [
    ("left", P_CONF, "gemma", "up-left", "classifier"),             # Gemma's diagonal error fixed
    ("left", P_UNSURE, "gemma", "left", "gemma-unsure"),
    ("left", P_UNSURE, "unclear", UNCLEAR, "unclear"),
    ("left", Pair(None, None, None), "unclear", "left", "gemma"),    # nothing found: Gemma's
    ("down-right", P_CONF, "gemma", "down-right", "conflict-gemma"),  # 180 deg: likely mispaired
    ("down-right", P_CONF, "unclear", UNCLEAR, "conflict-unclear"),
    ("none", P_CONF, "gemma", "none", "gemma"),                      # door plates keep none
    ("none", P_UNSURE, "unclear", "none", "gemma"),                  # never "here" from an arrow
])
def test_decision_table(gemma, p, unsure, want, source):
    d = decide(e("Radiology", gemma), p, unsure)
    assert (d["arrow"], d["arrow_source"], d["arrow_gemma"]) == (want, source, gemma)


def test_none_override_only_by_the_row_rule_and_when_asked():
    block = Pair((0, 0, 1, 1), arrow(0, 0, "up"), "block")
    row = Pair((0, 0, 1, 1), arrow(0, 0, "up"), "row")
    assert decide(e("214"), row)["arrow"] == "none"
    assert decide(e("214"), row, override_none=True)["arrow"] == "up"
    assert decide(e("214"), block, override_none=True)["arrow"] == "none"


def test_agreement_rule_can_be_turned_off():
    assert decide(e("Radiology", "down-right"), P_CONF, agree_deg=None)["arrow"] == "up-left"
    with pytest.raises(ValueError):
        decide(e("Radiology", "left"), P_CONF, unsure="maybe")


# ---------------------------------------------------------------- sign-sim fixtures

@pytest.mark.skipif(not glob.glob(os.path.join(FIXTURES, "[0-9]*.json")),
                    reason="tests/fixtures/arrows not present")
def test_fixture_pairing_with_labelled_arrows_and_text():
    """Labelled arrows and text lines (pairing alone). Gemma right: nothing broken. Gemma
    wrong everywhere, classifier always trusted: first run 2026-11-29 114/117 right."""
    pytest.importorskip("cv2")
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    try:
        import arrow_pairing_eval as ev
    finally:
        sys.path.pop(0)
    files = sorted(glob.glob(os.path.join(FIXTURES, "[0-9]*.json")))
    rows = ev.evaluate(files, None, ocr="labels", which="labels", mode="truth")
    assert all(r["outcome"] == "right" for r in rows)
    rows = ev.evaluate(files, None, ocr="labels", which="labels", mode="scrambled", agree_deg=None)
    assert sum(r["outcome"] == "right" for r in rows) >= 110
