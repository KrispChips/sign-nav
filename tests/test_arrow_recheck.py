"""Closer looks at a read sign's unsettled arrows (arrows.Rechecker, guide updates)."""
from arrows import Rechecker, is_open
from guide import Guide, Read

AHEAD = dict(rel=0.0, mount="facing")


def ent(text, arrow, gemma, source, rule="row"):
    return {"text": text, "arrow": arrow, "arrow_gemma": gemma, "arrow_source": source,
            "arrow_rule": rule}


GEMMA = [{"text": "Radiology", "arrow": "left"}, {"text": "Exit", "arrow": "right"},
         {"text": "214", "arrow": "none"}]
FIRST = [ent("Radiology", "unclear", "left", "unclear"),            # unsure arrow: open
         ent("Exit", "right", "right", "gemma", None),              # no arrow found: open
         ent("214", "none", "none", "gemma", None)]                 # a plate line: settled


def test_what_is_open():
    assert [is_open(e) for e in FIRST] == [True, True, False]
    assert not is_open(ent("X", "up-left", "left", "classifier"))
    assert not is_open(ent("X", "unclear", "left", "conflict-unclear"))     # conflicts stay
    assert is_open(ent("X", "left", "left", "gemma-unsure"))


def test_settled_signs_are_not_kept():
    rc = Rechecker()
    rc.add(1, GEMMA, [ent("Radiology", "up-left", "left", "classifier")], 40)
    assert rc.pending == {}


def test_due_only_when_bigger_and_the_biggest_gain_first():
    rc = Rechecker(gain=1.25)
    rc.add(1, GEMMA, FIRST, 40)
    rc.add(2, GEMMA, FIRST, 40)
    assert rc.due({1: 45, 2: 48}) is None            # not 25% bigger yet
    assert rc.due({1: 52, 2: 60}) == 2
    assert rc.due({3: 500}) is None                   # not a pending sign


def test_only_upgrades_count():
    rc = Rechecker()
    rc.add(1, GEMMA, FIRST, 40)
    new = [ent("Radiology", "up-left", "left", "classifier"),           # now sure: upgrade
           ent("Exit", "unclear", "right", "conflict-unclear"),         # worse: ignored
           ent("214", "none", "none", "gemma", None)]
    changed, entries = rc.update(1, new, 55)
    assert changed == [0]
    assert entries[0]["arrow"] == "up-left" and entries[0]["arrow_recheck"] == 1
    assert entries[1]["arrow"] == "right"                                # still Gemma's
    assert 1 in rc.pending and rc.due({1: 60}) is None and rc.due({1: 70}) == 1


def test_stops_when_settled_or_after_max_checks():
    rc = Rechecker(max_checks=2)
    rc.add(1, GEMMA, FIRST, 40)
    rc.update(1, FIRST, 55)
    rc.update(1, FIRST, 80)
    assert 1 not in rc.pending
    rc.add(2, GEMMA, FIRST, 40)
    rc.update(2, [ent("Radiology", "up-left", "left", "classifier"),
                  ent("Exit", "right", "right", "classifier"), FIRST[2]], 55)
    assert 2 not in rc.pending
    rc.add(3, GEMMA, FIRST, 40)
    rc.forget({1, 2})
    assert 3 not in rc.pending


def read(sid, t, arrow, update=False):
    return Read(sign_id=sid, entries=[{"text": "A140", "arrow": arrow}], t=t, update=update, **AHEAD)


def test_guide_speaks_a_refined_arrow_of_the_same_sign_as_an_update():
    g = Guide("A140")
    assert g.on_read(read(5, 0.0, "left")).kind == "spoken"
    assert g.on_read(read(5, 1.0, "up-left")).kind == "noted"           # a plain re-read: no
    d = g.on_read(read(5, 2.0, "up-left", update=True))
    assert d.kind == "spoken" and d.text.startswith("Update:") and "ahead to the left" in d.text
    assert g.on_read(read(5, 3.0, "up-left", update=True)).kind == "noted"   # said already


def test_unclear_then_settled_by_a_closer_look():
    g = Guide("A140")
    assert "isn't clear yet" in g.on_read(read(5, 0.0, "unclear")).text
    d = g.on_read(read(5, 1.0, "up-left", update=True))
    assert d.kind == "spoken" and "ahead to the left" in d.text
