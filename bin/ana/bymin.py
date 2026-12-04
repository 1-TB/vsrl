# bymin.py <jsonl...>: kills / level / enemies / health / move by game minute, first two runs of a process vs later.
import json, sys, collections, math
S = {g: collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0.0]) for g in ("1-2", "3+")}
for path in sys.argv[1:]:
    k, seen = 1, set()
    for line in open(path):
        if '"ev":"start"' in line:
            k, seen = 1, set()
        elif '"ev":"episode"' in line:
            k += 1; seen = set()
        elif '"ev":"tick"' in line and '"GameStatePlaying"' in line:
            e = json.loads(line)
            m = int(e["t"]) // 60
            if m in seen or m > 8:
                continue
            seen.add(m)
            s = S["1-2" if k <= 2 else "3+"][m]
            s[0] += 1; s[1] += e["kills"]; s[2] += e["level"]; s[3] += e["enemies"]; s[4] += e["hp"] / e["maxhp"]
print(" min | kills       | level      | enemies    | health      (first two runs of a process | later runs)")
for m in range(9):
    a, b = S["1-2"][m], S["3+"][m]
    if not a[0] or not b[0]:
        continue
    f = lambda s, i: s[i] / s[0]
    print(f" {m:3d} | {f(a,1):5.0f} {f(b,1):5.0f} | {f(a,2):4.1f} {f(b,2):4.1f}  | {f(a,3):4.0f} {f(b,3):4.0f}  | {f(a,4):.2f} {f(b,4):.2f}   (n {a[0]} / {b[0]})")
