# byn.py <jsonl...>: survival by a run's position within its game process (n = 1 is the first run after launch).
import json, sys, collections
groups = collections.defaultdict(list)
order = [(1, 1), (2, 2), (3, 5), (6, 20), (21, 60), (61, 10**9)]
for path in sys.argv[1:]:
    for line in open(path):
        if '"ev":"episode"' not in line:
            continue
        try:
            e = json.loads(line)
        except Exception:
            continue
        n = e.get("n")
        for lo, hi in order:
            if lo <= n <= hi:
                groups[(lo, hi)].append(e)
for lo, hi in order:
    g = groups[(lo, hi)]
    if not g:
        continue
    t = sorted(e["t"] for e in g)
    m = sum(t) / len(t)
    lv = sum(e.get("level", 0) for e in g) / len(g)
    k = sum(e.get("kills", 0) for e in g) / len(g)
    long_ = sum(1 for x in t if x >= 900)
    print(f"  run {lo}-{hi if hi < 10**9 else 'up'} in process: {len(g):5d} runs  mean {m / 60:5.1f} min  median {t[len(t) // 2] / 60:5.1f}  level {lv:5.1f}  kills {k:6.0f}  >=15:00 {long_:3d} ({100 * long_ / len(g):.1f}%)")
