"""Export real simulator walks (geometry + every step) to JSON for the traversal web page.
Run from E:\\Project\\modres_alpha_main:
    python ..\\export_traversals.py <out folder> all              every benchmark plan, in chunks
    python ..\\export_traversals.py <out folder> <id> [<id> ...]  just these plans
Writes <out>/index.json (ids, room counts, split) and <out>/c<k>.json (CHUNK ids per file).

Seeds: 0 for every plan, plus the walk seeds gnn/train.py uses for the plan's split with the default
settings (all benchmark ids, --split-seed 0, --train-walks 5, --eval-walks 3). Each policy keeps only
the distinct walks ("runs") and maps every seed to one of them.
"""
import json
import os
import sys
from collections import defaultdict

from shapely.geometry import LineString

sys.path.insert(0, ".")
from data import modres_loader as ml
from simulator.views import plan_from_loader, PASSAGE
from simulator.explore import FRACTIONS, POLICIES, walk, walk_snapshots
from data.splits import split_by_plan

ROOT = r"E:\Project\ModRes-main\dataset"
BENCH = r"E:\Project\modres_alpha\validation_out\benchmark_plan_ids.txt"
CHUNK = 100                                   # plan ids per data file (by id // CHUNK)
SPLIT_SEEDS = {"train": [10_000 + w for w in range(5)],   # as build(...) in gnn/train.py
               "val": [20_000 + w for w in range(3)],
               "test": [30_000 + w for w in range(3)]}
r2 = lambda v: round(float(v), 2)


def opening(a, b):
    """The shared boundary segment of two rooms joined by an open passage."""
    for tol in (0.05, 0.15, 0.3):
        g = a.boundary.intersection(b.buffer(tol))
        lines = [g] if isinstance(g, LineString) else [l for l in getattr(g, "geoms", []) if isinstance(l, LineString)]
        lines = [l for l in lines if l.length > 0.2]
        if lines:
            s = max(lines, key=lambda l: l.length)
            return [[r2(s.coords[0][0]), r2(s.coords[0][1])], [r2(s.coords[-1][0]), r2(s.coords[-1][1])]]
    return None


def export_plan(pid, seeds):
    P = ml.load_plan(pid, ROOT)
    G = plan_from_loader(P)
    rooms = [{"t": G.types[r.rid], "a": r2(G.areas[r.rid]), "c": [r2(r.cx), r2(r.cy)],
              "p": [[r2(x), r2(y)] for x, y in r.polygon.exterior.coords[:-1]]} for r in P.rooms]
    edges = [[u, v, t] for (u, v), t in sorted(G.edges.items())]
    doors = [{"r": sorted(d.rooms), "p": [[r2(x), r2(y)] for x, y in d.polygon.exterior.coords[:-1]]}
             for d in P.doors if d.status == "ok" and d.rooms and len(d.rooms) == 2]
    passages = [{"r": [u, v], "s": opening(P.rooms[u].polygon, P.rooms[v].polygon)}
                for (u, v), t in sorted(G.edges.items()) if t == PASSAGE]
    walks = {}
    for pol in POLICIES:
        runs, seed_run = [], []
        for seed in seeds:
            states = list(walk(G, seed, pol))
            snaps = walk_snapshots(G, FRACTIONS, seed, pol, "nearest")
            run = {
                "order": states[-1].visited,
                "steps": [{"seen": sorted(s.seen), "door": sorted(s.behind_door)} for s in states],
                "snap": {str(int(p * 100)): len(s.visited) - 1 for p, s in snaps.items()},
            }
            if run not in runs:
                runs.append(run)
            seed_run.append([seed, runs.index(run)])
        walks[pol] = {"seeds": seed_run, "runs": runs}
    door = [r2(G.front_door[0]), r2(G.front_door[1])] if G.front_door else None
    return {"id": pid, "entrance": G.entrance, "door": door, "rooms": rooms, "edges": edges,
            "doors": doors, "passages": [p for p in passages if p["s"]], "walks": walks}


if __name__ == "__main__":
    out, args = sys.argv[1], sys.argv[2:]
    bench = [int(x) for x in open(BENCH).read().split()]
    split_of = {}
    for name, part in zip(("train", "val", "test"), split_by_plan(bench, 0)):
        split_of.update({pid: name for pid in part})
    ids = bench if args == ["all"] else [int(x) for x in args]
    os.makedirs(out, exist_ok=True)
    chunks, index, failed = defaultdict(list), [], []
    for n, pid in enumerate(ids):
        try:
            plan = export_plan(pid, [0] + SPLIT_SEEDS[split_of[pid]])
            plan["split"] = split_of[pid]
        except Exception as e:                # e.g. not fully walkable from the entrance
            failed.append((pid, str(e)[:80]))
            continue
        chunks[pid // CHUNK].append(plan)
        index.append([pid, len(plan["rooms"]), plan["split"][:2]])
        if n % 500 == 0:
            print(f"{n}/{len(ids)}", flush=True)
    for k, plans in chunks.items():
        with open(os.path.join(out, f"c{k}.json"), "w") as f:
            json.dump(plans, f, separators=(",", ":"))
    with open(os.path.join(out, "index.json"), "w") as f:
        json.dump({"chunk": CHUNK, "plans": index}, f, separators=(",", ":"))
    print(f"exported {len(index)} plans in {len(chunks)} files; {len(failed)} failed")
    for pid, err in failed[:20]:
        print(f"  {pid}: {err}")
