"""Closer looks at a read sign's unsettled arrows (arrows.Rechecker, guide updates)."""
from signnav.arrows import Rechecker, is_open
from signnav.guide import Guide, Read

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


# ---------------------------------------------------------------- narrowing and asking Gemma again

def test_no_arrow_found_only_counts_on_a_small_sign():
    e = ent("Exit", "right", "right", "gemma", None)
    assert is_open(e, 60) and not is_open(e, 150)
    rc = Rechecker()
    rc.add(1, GEMMA[1:2], [e], 150)                  # a big exit sign: the chevron was missed
    assert rc.pending == {}


CONFLICT = [ent("Radiology", "unclear", "left", "conflict-unclear"),
            ent("214", "none", "none", "gemma", None)]
GEMMA2 = [{"text": "Radiology", "arrow": "left"}, {"text": "214", "arrow": "none"}]


def test_a_conflict_goes_back_to_gemma_once_and_agreement_settles_it():
    rc = Rechecker()
    rc.add(1, GEMMA2, CONFLICT, 40)
    assert rc.due({1: 55}) == 1 and not rc.wants_finder(1) and rc.wants_reask(1)
    rc.reask_sent(1)
    rc.forget(set())                                  # out of view: the answer is still awaited
    assert 1 in rc.pending and rc.due({1: 80}) is None
    second = [ent("RADIOLOGY", "up", "up-left", "classifier"),         # Gemma now says up-left
              ent("214", "none", "none", "gemma", None)]
    changed, entries = rc.resolve(1, second)
    assert changed == [0] and entries[0]["arrow"] == "up"
    assert entries[0]["text"] == "Radiology" and entries[0]["arrow_source"] == "classifier-reask"
    assert entries[0]["arrow_gemma"] == "left" and entries[0]["arrow_gemma2"] == "up-left"
    assert 1 not in rc.pending


def test_gemma_still_disagreeing_changes_nothing():
    rc = Rechecker()
    rc.add(1, GEMMA2, CONFLICT, 40)
    rc.reask_sent(1)
    changed, entries = rc.resolve(1, [ent("Radiology", "unclear", "left", "conflict-unclear")])
    assert changed == [] and entries[0]["arrow"] == "unclear" and 1 not in rc.pending
    assert rc.resolve(1, []) == ([], None)            # late or repeated answers are ignored


def test_conflicts_are_not_kept_when_asking_again_is_off():
    rc = Rechecker(reask=False)
    rc.add(1, GEMMA2, CONFLICT, 40)
    assert rc.pending == {}
