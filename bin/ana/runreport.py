# runreport.py <jsonl> <episode n>: what happened in one run - HP/level/enemies by minute, every level-up offer and pick,
# chests, distance travelled - from a game copy's log (current process segment containing that episode).
import json, sys, math
path, want = sys.argv[1], int(sys.argv[2])
seg, cur = [], []
for line in open(path):
    try:
        e = json.loads(line)
    except Exception:
        continue
    ev = e.get("ev")
    cur.append(e)
    if ev == "episode":
        if e.get("n") == want:
            seg = cur
        cur = []
    elif ev == "start":
        cur = [e]
run = [e for e in seg if e.get("ev") in ("tick", "levelup", "game_state", "episode")]
# keep only this run: from the last game_state into GameStateInitializing/Playing at t ~ 0
start = 0
for k, e in enumerate(run):
    if e.get("ev") == "game_state" and e.get("to") == "GameStatePlaying" and (e.get("t") or 0) <= 1:
        start = k
run = run[start:]
end = run[-1]
print(f"run {want}: survived {end['t'] // 60}:{end['t'] % 60:02d}, level {end['level']}, kills {end['kills']}")
ticks = [e for e in run if e.get("ev") == "tick" and "hp" in e]
print("\n min  HP     level  enemies  kills   moved (half-screens)")
last = None; dist = 0.0; px = py = None
for e in ticks:
    if px is not None:
        dist += math.hypot(e["x"] - px, e["y"] - py)
    px, py = e["x"], e["y"]
    m = int(e["t"]) // 60
    if m != last:
        print(f" {m:3d}  {e['hp']:3.0f}/{e['maxhp']:<3.0f} {e['level']:5d}  {e['enemies']:7d}  {e['kills']:6d}   {dist / 2.28:6.0f}")
        last = m
print("\nlevel-ups (offered -> picked):")
for e in run:
    if e.get("ev") == "levelup":
        off = e.get("offered", []); p = e.get("pick", -1)
        pick = off[p] if 0 <= p < len(off) else "?"
        others = ", ".join(o for i, o in enumerate(off) if i != p)
        print(f"  {int(e['t']) // 60:2d}:{int(e['t']) % 60:02d}  L{e['level']:<3d} {pick:28s} (also offered: {others})")
chests = [e for e in run if e.get("ev") == "game_state" and e.get("to") == "GameStateTreasure"]
print(f"\nchests opened: {len(chests)} at " + ", ".join(f"{int(e['t']) // 60}:{int(e['t']) % 60:02d}" for e in chests))
