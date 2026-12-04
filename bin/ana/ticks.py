# ticks.py <jsonl...>: per game minute, mean enemies, frame wall ms, game-logic ms, game seconds per real second
# (ticks after each copy's latest start only)
import json, sys, collections
agg = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0.0])
for f in sys.argv[1:]:
    L = open(f).read().splitlines()
    st = max((k for k, l in enumerate(L) if '"ev":"start"' in l), default=0)
    for l in L[st:]:
        if '"ev":"tick"' not in l or '"frame_ms"' not in l:
            continue
        try:
            e = json.loads(l)
        except Exception:
            continue
        if e.get("game") != "GameStatePlaying":
            continue
        a = agg[int(e["t"]) // 60]
        a[0] += 1; a[1] += e["enemies"]; a[2] += e["frame_ms"]; a[3] += e["logic_ms"]; a[4] += e["game_per_real"]
print("min   n  enemies  frame_ms  logic_ms  game_s/real_s")
for m in sorted(agg):
    n, en, fr, lo, gpr = agg[m]
    if n >= 5:
        print(f"{m:3d} {n:4d}  {en / n:6.0f}   {fr / n:6.3f}    {lo / n:6.3f}    {gpr / n:5.1f}")
