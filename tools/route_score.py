"""Score a walk replay against the user's hand-labelled route (docs/step2-memory.md, Evaluation).

  python tools/route_score.py --route data/walk_route.json --yaw data/walk_yaw.csv \
      --events data/walk_events.json --reads data/walk_run3/reads.jsonl

Two parts:
- Graph: each labelled junction / place is FOUND when a graph node falls in its time window
  (more than one node in a window = SPLIT); graph nodes in no window are EXTRA. For a found
  junction, the way the graph says was walked out of it is checked against the label.
- Said: what main.py would say at each junction (narrate.JunctionSpeech: the earcon, then the
  signs' hint at the junction or from a sign read soon after), and what the graph held for each
  junction by the end of its labelled window (votes read later, e.g. confirmation signs after
  the turn, don't count: they weren't known at the junction). Replays have no guide, so a hint
  the guide's own sign sentence would have replaced is still counted here. Each is CORRECT (names a goal way), WRONG (names another way; costly) or SILENT
  (nothing clear; cheap). Wrong is reported apart, never folded into an accuracy."""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from direction import wrap  # noqa: E402
import narrate  # noqa: E402
from memory_replay import build  # noqa: E402

OFFSET = {"left": -90.0, "straight": 0.0, "right": 90.0}


def rel_word(d: float) -> str:
    """Nearest of left / straight / right / back for a relative angle."""
    d = wrap(d)
    if abs(d) <= 45:
        return "straight"
    if abs(d) >= 135:
        return "back"
    return "right" if d > 0 else "left"


def in_window(t, w):
    return w[0] <= t <= w[1]


def verdict(status, best_dir, arrive_dir, goal_ways):
    if status != "clear":
        return "silent" if status == "unknown" else "silent (signs disagree)"
    return "correct" if rel_word(best_dir - arrive_dir) in goal_ways else "wrong"


def votes_by(w, t_end):
    return sum(sum(1 for s in l.seen if s <= t_end) for l in w.goal_labels)


def choice_by(ways, t_end):
    """narrate.goal_choice on the votes seen by t_end."""
    ranked = sorted(ways, key=lambda w: votes_by(w, t_end), reverse=True)
    if not ranked or votes_by(ranked[0], t_end) < narrate.MIN_VOTES:
        return None, "unknown"
    if len(ranked) > 1 and votes_by(ranked[1], t_end) == votes_by(ranked[0], t_end):
        return None, "disagree"
    return ranked[0], "clear"


def score(route, mem, spoken):
    out = {"junctions": [], "places": [], "extra": [], "said": [], "graph_votes": []}
    labelled = route["junctions"] + route["places"]
    matched = set()
    for lab in labelled:
        nodes = [n for n in mem.nodes if n.kind != "start" and in_window(n.t, lab["t"])]
        matched |= {n.id for n in nodes}
        row = {"id": lab["id"], "found": bool(nodes), "nodes": [n.id for n in nodes],
               "split": len(nodes) > 1}
        if nodes and lab in route["junctions"]:
            # arrival = walked edge into the first node; departure = walked edge out of the last
            first, last = nodes[0], nodes[-1]
            e_in = next((e for e in mem.edges if e.walked and e.b == first.id), None)
            e_out = next((e for e in mem.edges if e.walked and e.a == last.id and e.b != last.id
                          and (e.b is None or e.b not in row["nodes"])), None)
            if e_in is not None and e_out is not None:
                row["taken_graph"] = rel_word(e_out.dir - e_in.dir)
                row["taken_ok"] = row["taken_graph"] == lab["taken"]
        if nodes and lab in route["places"]:
            n = nodes[0]
            sides = [rel_word(d - next((e.dir for e in mem.edges if e.walked and e.b == n.id), 0.0))
                     for d, eid in n.exits.items() if mem.edges[eid].kind == "entrance"]
            row["side_ok"] = lab["side"] in sides
            row["room_on_graph"] = any(r.text == lab.get("text") for e in mem.edges for r in e.rooms)
        (out["junctions"] if lab in route["junctions"] else out["places"]).append(row)
    out["extra"] = [dict(node=n.id, kind=n.kind, t=round(n.t, 1)) for n in mem.nodes
                    if n.kind != "start" and n.id not in matched]

    for s in spoken:                                   # what was said, at the moment it was said
        lab = next((j for j in route["junctions"] if in_window(s["t_junction"], j["t"])), None)
        s = dict(s, junction=lab["id"] if lab else None)
        s["verdict"] = verdict(s["status"], s["best_dir"], s["arrive_dir"],
                               lab["goal_ways"]) if lab else ("extra" if s["sentence"] else "silent")
        out["said"].append(s)

    for row, lab in zip(out["junctions"], route["junctions"]):   # the finished graph's votes
        if not row["found"]:
            continue
        n = mem.nodes[row["nodes"][0]]
        e_in = next((e for e in mem.edges if e.walked and e.b == n.id), None)
        arrive = e_in.dir if e_in is not None else 0.0
        ways = []
        for nid in row["nodes"]:          # a split junction: pool its nodes' exits
            for d, eid in mem.nodes[nid].exits.items():
                ed = mem.edges[eid]
                if ed.b in row["nodes"] or (ed.walked and ed.b == nid):
                    continue
                ways.append(mem._way(d, mem.heading_map(), ed))
        end = lab["t"][1]
        best, status = choice_by(ways, end)
        out["graph_votes"].append(dict(
            junction=lab["id"], status=status,
            votes=[(rel_word(w.dir - arrive), votes_by(w, end)) for w in ways if votes_by(w, end)],
            verdict=verdict(status, best.dir if best else 0.0, arrive, lab["goal_ways"])))
    return out


def report(out):
    print("GRAPH")
    for r in out["junctions"] + out["places"]:
        bits = ["found" if r["found"] else "MISSED"]
        if r.get("split"):
            bits.append(f"split over nodes {r['nodes']}")
        if "taken_ok" in r:
            bits.append(f"walked out {r['taken_graph']}" + ("" if r["taken_ok"] else " (WRONG)"))
        if "side_ok" in r:
            bits.append("side ok" if r["side_ok"] else "side WRONG")
            bits.append("plate on graph" if r["room_on_graph"] else "plate not on graph")
        print(f"  {r['id']:<14} " + ", ".join(bits))
    print(f"  extra nodes: {out['extra'] or 'none'}")
    print("SAID AT THE JUNCTION (earcon at the hallway event, then the hint when clear)")
    for s in out["said"]:
        when = "at the junction" if s["t"] == s["t_junction"] else f"{s['t'] - s['t_junction']:.1f}s later"
        print(f"  {s['t_junction']:6.1f}s  {str(s['junction']):<14} {s['verdict']:<24} "
              f"{s['sentence']!r} ({when})  votes {s['votes']}")
    print("GRAPH BY THE END OF EACH JUNCTION'S WINDOW")
    for g in out["graph_votes"]:
        print(f"  {g['junction']:<14} {g['verdict']:<24} votes {g['votes']}")
    for name, rows in (("said", out["said"]), ("graph", out["graph_votes"])):
        v = [r["verdict"] for r in rows]
        print(f"TOTAL {name}: correct {v.count('correct')}, wrong {v.count('wrong')}, "
              f"silent {sum(x.startswith('silent') for x in v)}, extra {v.count('extra')}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--route", required=True, help="hand-labelled route JSON")
    ap.add_argument("--yaw", required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--reads")
    ap.add_argument("--goal", help="default: the route file's goal")
    ap.add_argument("--json", help="write the scores here")
    a = ap.parse_args(argv)
    with open(a.route, encoding="utf-8") as f:
        route = json.load(f)
    goal = a.goal or route["goal"]
    with open(a.yaw, newline="") as f:
        rows = [(float(r["t"]), float(r["yaw_deg"])) for r in csv.DictReader(f)]
    with open(a.events, encoding="utf-8") as f:
        events = json.load(f)["events"]
    reads = []
    if a.reads:
        with open(a.reads, encoding="utf-8") as f:
            reads = [json.loads(l) for l in f if l.strip()]

    from roomid import rule_for_goal
    from targets import parse_target
    tg = parse_target(goal, rule_for_goal(goal))
    words = tg.room_id if tg.room is not None else goal
    building = tg.building or (tg.room.building if tg.room else None)
    spoken, js = [], narrate.JunctionSpeech()

    def record(m, t, t_junction, sentence):
        ways = m.ways_out()
        best, status = narrate.goal_choice(ways)
        spoken.append(dict(t=round(t, 2), t_junction=round(t_junction, 2), status=status,
                           best_dir=best.dir if best else 0.0, arrive_dir=m.walk_dir,
                           votes=[(rel_word(w.dir - m.walk_dir), narrate.votes(w))
                                  for w in ways if narrate.votes(w)],
                           sentence=sentence))

    def on_place(m, e):                     # mirrors main.py handle_depth
        if e["kind"] == "hallway" and e.get("side") in ("left", "right"):
            _, sentence = js.at_junction(m, e["t"], e["side"], words, building)
            record(m, e["t"], e["t"], sentence)

    def on_read(m, r):                      # mirrors main.py memory_read
        t_j = js.t
        late = js.after_sign(m, r["t"], words, building)
        if late:                            # replaces the junction's silent entry
            spoken[:] = [s for s in spoken if s["t_junction"] != round(t_j, 2)]
            record(m, r["t"], t_j, late)

    mem = build(rows, events, reads=reads, goal=goal, on_place=on_place, on_read=on_read)
    out = score(route, mem, spoken)
    report(out)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
