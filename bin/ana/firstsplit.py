# firstsplit.py <jsonl...>: runs 1-2 of the processes launched with the trainer vs of processes relaunched later,
# vs every other run in the same wall-clock span.
import json, sys
groups = {"launch 1-2": [], "launch 3+": [], "relaunch 1-2": [], "relaunch 3+": []}
for path in sys.argv[1:]:
    seg, k = -1, 1
    for line in open(path):
        if '"ev":"start"' in line:
            seg += 1; k = 1
        elif '"ev":"episode"' in line:
            e = json.loads(line)
            g = ("launch" if seg == 0 else "relaunch") + (" 1-2" if k <= 2 else " 3+")
            groups[g].append(e)
            k += 1
for g, v in groups.items():
    if not v: continue
    t = sorted(e["t"] for e in v)
    print(f"  {g:13s} {len(v):5d} runs  mean {sum(t) / len(t) / 60:5.1f} min  median {t[len(t) // 2] / 60:5.1f}  "
          f"level {sum(e['level'] for e in v) / len(v):5.1f}  kills {sum(e['kills'] for e in v) / len(v):6.0f}  >=15:00 {sum(1 for x in t if x >= 900):3d}")
