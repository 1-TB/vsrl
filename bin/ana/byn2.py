# byn2.py <jsonl...>: by a run's position in its process: level, kills and gems on screen at 3:00 and 5:00 (runs alive
# then), and final survival.
import json, sys, collections
B = [(1, 1), (2, 2), (3, 3), (4, 4), (5, 6), (7, 10), (11, 30), (31, 60)]
acc = {b: collections.defaultdict(list) for b in B}
def bucket(k):
    for b in B:
        if b[0] <= k <= b[1]:
            return b
for path in sys.argv[1:]:
    k, seen = 1, set()
    for line in open(path):
        if '"ev":"start"' in line:
            k, seen = 1, set()
        elif '"ev":"episode"' in line:
            e = json.loads(line); b = bucket(k)
            if b: acc[b]["T"].append(e["t"])
            k += 1; seen = set()
        elif '"ev":"tick"' in line and '"GameStatePlaying"' in line:
            e = json.loads(line); b = bucket(k)
            for c in (180, 300):
                if c not in seen and c <= e["t"] < c + 40 and b:
                    seen.add(c)
                    acc[b][f"lv{c}"].append(e["level"]); acc[b][f"k{c}"].append(e["kills"]); acc[b][f"g{c}"].append(e.get("gems", 0))
                    acc[b][f"e{c}"].append(e["enemies"])
mean = lambda v: sum(v) / len(v) if v else float("nan")
print("run in process |  runs  survived | at 3:00: level kills gems enemies | at 5:00: level kills gems enemies")
for b in B:
    a = acc[b]
    if not a["T"]: continue
    print(f"  {b[0]:>2}-{b[1]:<2}         | {len(a['T']):5d}  {mean(a['T']) / 60:5.1f} min | {mean(a['lv180']):5.1f} {mean(a['k180']):5.0f} {mean(a['g180']):5.1f} {mean(a['e180']):5.0f}"
          f"     | {mean(a['lv300']):5.1f} {mean(a['k300']):5.0f} {mean(a['g300']):5.1f} {mean(a['e300']):5.0f}")
