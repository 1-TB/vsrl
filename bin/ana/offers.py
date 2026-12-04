# offers.py <jsonl...>: level-up offers and picks by a run's position in its process (first two runs vs later).
import json, sys, collections
off = {"early": collections.Counter(), "late": collections.Counter()}
nl = {"early": 0, "late": 0}
evo = {"early": [0, 0], "late": [0, 0]}
unl = collections.Counter()
for path in sys.argv[1:]:
    k = 1
    for line in open(path):
        if '"ev":"start"' in line:
            k = 1
        elif '"ev":"unlocked"' in line:
            unl[k] += 1
        elif '"ev":"episode"' in line:
            try:
                e = json.loads(line)
                g = "early" if k <= 2 else "late"
                evo[g][0] += 1
                evo[g][1] += len(e.get("evos", []) or [])
            except Exception:
                pass
            k += 1
        elif '"ev":"levelup"' in line:
            e = json.loads(line)
            g = "early" if k <= 2 else "late"
            nl[g] += 1
            for o in e.get("offered", []):
                off[g][o.split(":", 1)[-1].rstrip("*")] += 1
print("'unlocked' events by run number in process:", dict(sorted(unl.items())[:6]))
items = sorted(set(off["early"]) | set(off["late"]))
print(f"{'item':16s} {'runs 1-2':>9s} {'runs 3+':>9s}   (offers per 100 level-ups)")
for it in sorted(items, key=lambda x: -(off['early'][x] / max(nl['early'], 1))):
    a = 100 * off["early"][it] / max(nl["early"], 1); b = 100 * off["late"][it] / max(nl["late"], 1)
    flag = "  <--" if (a > 2 * b + 1 or b > 2 * a + 1) else ""
    print(f"{it:16s} {a:9.1f} {b:9.1f}{flag}")
print("level-ups:", nl)
