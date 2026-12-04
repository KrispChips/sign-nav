"""Arrow finder + classifier (arrows.py). Rules run everywhere; model tests need onnxruntime
and the arrows_v3 model (sign-sim checkout beside this repo, or $SIGN_NAV_ARROW_MODEL);
fixture tests need tests/fixtures/arrows (sign-sim scripts/make_fixtures.py, kept locally)."""
import glob
import json
import os
import sys

import numpy as np
import pytest

from signnav import arrows
from signnav.arrows import ARROW, UNSURE, Arrow, _is_letter, _with_word_len, suppress
from signnav.signfilter import elongated_tiles, tile_offsets

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "arrows")
MODEL = arrows.default_model_path()


def _fixture_files():
    return sorted(glob.glob(os.path.join(FIXTURES, "[0-9]*.json")))


need_model = pytest.mark.skipif(MODEL is None, reason="arrow model not found")
need_fixtures = pytest.mark.skipif(not _fixture_files(), reason="tests/fixtures/arrows not present")


@pytest.fixture(scope="module")
def clf():
    pytest.importorskip("onnxruntime")
    if MODEL is None:
        pytest.skip("arrow model not found")
    return arrows.ArrowClassifier(MODEL)


# ---------------------------------------------------------------- rules (no model)

def _chars(text, x0=0, w=10, y0=0, h=20):
    """Single-character boxes for a line, one per non-space character."""
    out, x = [], x0
    for ch in text:
        if ch != " ":
            out.append((ch, [x, y0, x + w, y0 + h]))
        x += w
    return _with_word_len(text, out)


def test_letter_inside_a_word_is_dropped():
    chars = _chars("BOARD ROOM")
    assert _is_letter((20, 2, 30, 18), chars)            # the "A" of BOARD


def test_lone_characters_stay_candidates():
    # OCR reads arrows as "K", "7", CJK characters ... as words of their own.
    for text in ("K", "MAIL ROOM K", "个", "Exit 介"):
        chars = _chars(text)
        x = 10 * (len(text) - 1)
        assert not _is_letter((x, 2, x + 10, 18), chars), text


def test_narrow_lone_character_is_a_letter():
    chars = _chars("LEVEL 1")
    assert _is_letter((61, 0, 66, 20), chars)            # "1": 5 x 20


def test_arrow_char_and_unread_glyph_stay():
    chars = _chars("BOARD ROOM ↑")
    assert not _is_letter((110, 2, 120, 18), chars)      # on "↑"
    assert not _is_letter((300, 2, 320, 18), chars)      # nothing OCR read there


def _a(box, status=ARROW, direction="up", prob=0.9, source="shape"):
    return Arrow(box, status, direction, prob, 0.05, source)


def test_overlapping_pieces_collapse_to_the_whole():
    whole, head = _a((0, 0, 40, 40)), _a((10, 0, 30, 15), prob=0.99)
    kept = suppress([head, whole])
    assert kept == [whole] and whole.status == ARROW


def test_disagreeing_confident_piece_makes_it_unsure():
    whole, piece = _a((0, 0, 40, 40), direction="up"), _a((0, 10, 15, 30), direction="left")
    kept = suppress([whole, piece])
    assert kept == [whole] and whole.status == UNSURE


def test_shapes_beat_windows_and_separate_arrows_stay():
    shape, window = _a((0, 0, 20, 20)), _a((5, 5, 35, 35), source="window")
    other = _a((100, 0, 120, 20), direction="left")
    kept = suppress([window, shape, other])
    assert shape in kept and other in kept and window not in kept


def test_tile_offsets_match_tiles():
    banner = np.arange(40 * 400 * 3, dtype=np.uint8).reshape(40, 400, 3)
    for tile, (dx, dy) in zip(elongated_tiles(banner), tile_offsets(banner)):
        h, w = tile.shape[:2]
        assert np.array_equal(tile, banner[dy:dy + h, dx:dx + w])
    assert tile_offsets(np.zeros((50, 60, 3), np.uint8)) == [(0, 0)]


# ---------------------------------------------------------------- model

def test_classes_and_thresholds_come_from_the_json(clf):
    meta = json.load(open(os.path.splitext(MODEL)[0] + ".json", encoding="utf-8"))
    assert clf.classes == meta["classes"]
    assert clf.directions == [c for c in meta["classes"] if c != "no_arrow"]
    assert clf.min_prob == meta["accept"]["min_direction_prob"]
    assert clf.max_no_arrow == meta["accept"]["max_no_arrow_prob"]
    assert clf.context == meta["context"]


def test_judge(clf):
    def row(**p):
        v = np.zeros(len(clf.classes), np.float32)
        for k, x in p.items():
            v[clf.classes.index(k.replace("_", "-") if k != "no_arrow" else k)] = x
        return v
    assert clf.judge(row(up=0.9, no_arrow=0.1))[:2] == (ARROW, "up")
    assert clf.judge(row(up_left=0.5, up=0.4, no_arrow=0.1))[:2] == (UNSURE, "up-left")
    assert clf.judge(row(up=0.55, no_arrow=0.45))[0] is None


def test_crop_matches_sign_sim_reference(clf):
    sim = os.path.join(os.path.dirname(MODEL), "..", "..", "..")
    sys.path.insert(0, os.path.abspath(sim))
    try:
        from signsim.arrowboxes import classifier_input
    except Exception:
        pytest.skip("sign-sim not importable here")
    finally:
        sys.path.pop(0)
    from PIL import Image
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (120, 200, 3), dtype=np.uint8))
    boxes = [(10.4, 20.7, 40.2, 51.9), (-5, -3, 20, 30), (180.5, 90, 215, 130)]   # edges: black
    ours = clf.inputs(img, boxes)
    ref = np.stack([classifier_input(img, b, clf.context) for b in boxes])
    assert ours.dtype == np.float32 and np.array_equal(ours, ref)


@need_fixtures
def test_labelled_boxes_all_right(clf):
    """Oracle boxes: every fixture arrow confident and right."""
    import cv2
    from PIL import Image
    for f in _fixture_files():
        lab = json.load(open(f, encoding="utf-8"))
        if not lab["arrows"]:
            continue
        img = Image.fromarray(cv2.cvtColor(cv2.imread(os.path.join(FIXTURES, lab["image"])),
                                           cv2.COLOR_BGR2RGB))
        probs = clf.probs(img, [a["box"] for a in lab["arrows"]])
        for a, p in zip(lab["arrows"], probs):
            status, direction, _ = clf.judge(p)
            assert (status, direction) == (ARROW, a["direction"]), (lab["id"], a["direction"])


@need_fixtures
def test_finder_on_fixtures(clf):
    """End to end with RapidOCR, as live. Floors from the first run (2026-11-29: 51/53 right,
    0 wrong, 5 false), so a regression shows; the numbers that count come from
    scripts/arrow_finder_eval.py on sign-sim dev signs."""
    pytest.importorskip("rapidocr")
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    try:
        import arrow_finder_eval as ev
    finally:
        sys.path.pop(0)
    rows, false_arrows, _, _ = ev.evaluate(_fixture_files(), clf, "rapid")
    outcomes = [r["outcome"] for r in rows]
    assert outcomes.count("wrong") == 0
    assert outcomes.count("right") >= 48
    assert len(false_arrows) <= 8
