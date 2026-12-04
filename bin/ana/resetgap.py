# resetgap.py <jsonl...>: wall seconds from a run's end ("episode") to the next run being under way, after the latest start
import json, sys, numpy as np
gaps, evs_after = [], {}
for f in sys.argv[1:]:
    L = []
    for line in open(f):
        try: L.append(json.loads(line))
        except Exception: pass
    st = [k for k, e in enumerate(L) if e.get("ev") == "start"]
    L = L[st[-1]:] if st else L
    end = None
    for e in L:
        ev = e.get("ev")
        if ev == "episode":
            end = e["wall"]; evs_after = []
        elif end is not None:
            evs_after.append(ev)
            if ev == "game_state" and e.get("to") == "GameStatePlaying":
                gaps.append(e["wall"] - end); end = None
g = np.array(gaps)
if len(g):
    print(f"{len(g)} resets: mean {g.mean():.2f} s, median {np.median(g):.2f}, p90 {np.percentile(g, 90):.2f}, max {g.max():.2f}")
