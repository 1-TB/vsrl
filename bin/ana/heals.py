# heals.py <jsonl...>: big heals (health up >= 20 between consecutive ticks with unchanged max health; floor chicken
# heals 30) per 10 game minutes, and gem count jumps down (vacuum), by run position and launch/relaunch.
import json, sys, collections
acc = collections.defaultdict(lambda: [0, 0.0, 0, 0])  # runs, minutes, big heals, gem drops >= 30
for path in sys.argv[1:]:
    seg, k, prev = -1, 1, None
    for line in open(path):
        if '"ev":"start"' in line:
            seg += 1; k = 1; prev = None
        elif '"ev":"episode"' in line:
            e = json.loads(line)
            g = ("launch" if seg == 0 else "relaunch") + (" 1-2" if k <= 2 else " 3+")
            acc[g][0] += 1; acc[g][1] += e["t"] / 60
            k += 1; prev = None
        elif '"ev":"tick"' in line and '"GameStatePlaying"' in line:
            e = json.loads(line)
            g = ("launch" if seg == 0 else "relaunch") + (" 1-2" if k <= 2 else " 3+")
            if prev and prev["t"] <= e["t"] and e["maxhp"] == prev["maxhp"] and e["hp"] - prev["hp"] >= 20:
                acc[g][2] += 1
            if prev and prev["t"] <= e["t"] and prev.get("gems", 0) - e.get("gems", 0) >= 30:
                acc[g][3] += 1
            prev = e
for g in ("launch 1-2", "launch 3+", "relaunch 1-2", "relaunch 3+"):
    r, m, h, v = acc[g]
    if r:
        print(f"  {g:13s} {r:5d} runs  {m:7.0f} game-min   big heals {10 * h / m:5.2f} per 10 min   big gem drops {10 * v / m:5.2f} per 10 min")
