"""Build the step-2 memory graph from a walk's yaw and junction events, and draw it.

  python intersection_replay.py replay walk_depth.npz --json data/walk_events.json
  python tools/visual_yaw.py walk.mp4 --hfov 69 --out data/walk_yaw.csv     # or a recording's yaw
  python tools/memory_replay.py --yaw data/walk_yaw.csv --events data/walk_events.json \
      --sketch graph.png

Yaw is smoothed like main.py's heading (direction.Heading). Signs and room plates are not fed
yet (work item 3). The sketch places nodes by walking time x --speed (no steps yet), so lengths
are rough; directions are the snapped map directions."""
import argparse
import csv
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from direction import Heading  # noqa: E402
from memory import Memory  # noqa: E402


def build(yaw_rows, events, tau=1.5, rate=10.0):
    m, h = Memory(), Heading(tau)
    evs = sorted(events, key=lambda e: e["t"])
    k, next_t = 0, 0.0
    for t, y in yaw_rows:
        h.update(y, t)
        while k < len(evs) and evs[k]["t"] <= t:
            e = evs[k]
            k += 1
            if m.cur_node is None:
                m.start(e["t"], h.value)
            m.place(e["t"], e["kind"], e.get("side"))
        if t + 1e-9 < next_t:
            continue
        next_t = t + 1.0 / rate
        m.heading(t, h.value)
    return m


def sketch(m, path, speed=1.2):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pos = {}
    for n in m.nodes:                       # place nodes along walked edges in time order
        if n.id == 0:
            pos[0] = (0.0, 0.0)
    for e in sorted((e for e in m.edges if e.walked and e.b is not None), key=lambda e: e.t_start or 0):
        if e.a in pos and e.b not in pos:
            L = speed * max(0.5, (e.duration() or 1.0))
            x, y = pos[e.a]
            a = math.radians(e.dir)          # map 0 = up, + = clockwise
            pos[e.b] = (x + L * math.sin(a), y + L * math.cos(a))
    fig, ax = plt.subplots(figsize=(7, 7))
    for e in m.edges:
        if e.a not in pos:
            continue
        x, y = pos[e.a]
        if e.walked and e.b in pos:
            x2, y2 = pos[e.b]
            ax.plot([x, x2], [y, y2], "-", color="tab:blue", lw=3)
        else:
            L = 4.0 if e.walked else 2.5
            a = math.radians(e.dir)
            x2, y2 = x + L * math.sin(a), y + L * math.cos(a)
            ax.plot([x, x2], [y, y2], "-" if e.walked else "--",
                    color="tab:blue" if e.walked else ("tab:orange" if e.kind == "entrance" else "gray"), lw=2)
        if e.labels:
            ax.text(x2, y2, ", ".join(e.labels), fontsize=8)
    for n in m.nodes:
        if n.id in pos:
            x, y = pos[n.id]
            ax.plot(x, y, "o", ms=10, color={"start": "green", "junction": "black", "open_area": "purple"}[n.kind])
            ax.text(x + 0.4, y + 0.4, f"{n.kind} {n.id}\n{n.t:.0f}s", fontsize=8)
    ax.set_aspect("equal")
    ax.set_title("memory graph (blue walked, grey seen, orange doorway; lengths ~ time)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=90)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yaw", required=True, help="CSV t,yaw_deg")
    ap.add_argument("--events", required=True, help="intersection_replay.py --json output")
    ap.add_argument("--sketch")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    with open(a.yaw, newline="") as f:
        rows = [(float(r["t"]), float(r["yaw_deg"])) for r in csv.DictReader(f)]
    with open(a.events, encoding="utf-8") as f:
        events = json.load(f)["events"]
    m = build(rows, events)
    for e in m.log:
        print("  ", e)
    print(f"{len(m.nodes)} nodes, {len(m.edges)} edges")
    for e in m.edges:
        print(f"   edge {e.id}: {e.a}->{e.b} dir {e.dir:+.0f} {e.kind}{' walked' if e.walked else ' seen'}"
              f" t={e.t_start if e.t_start is None else round(e.t_start, 1)}..{e.t_end if e.t_end is None else round(e.t_end, 1)}")
    if a.sketch:
        sketch(m, a.sketch)
        print("sketch:", a.sketch)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(m.to_dict(), f, indent=1)


if __name__ == "__main__":
    main()
