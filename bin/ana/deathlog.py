# deathlog.py <label> <last_n_per_file> <jsonl...>: death times, level curve and builds from game logs.
import json, sys, collections, numpy as np
label, last_n, files = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
eps = []
for f in files:
    cur, mine = [], []
    for line in open(f):
        try: e = json.loads(line)
        except Exception: continue
        if e.get("ev") == "start": cur = []
        elif e.get("ev") == "levelup": cur.append(e)
        elif e.get("ev") == "episode":
            mine.append({"t": e["t"], "level": e["level"], "kills": e["kills"], "ups": cur}); cur = []
    eps += mine[-last_n:] if last_n > 0 else mine
t = np.array([e["t"] for e in eps], float)
print(f"== {label}: {len(eps)} episodes, survived mean {t.mean():.0f}s median {np.median(t):.0f}s  p10 {np.percentile(t,10):.0f} p90 {np.percentile(t,90):.0f}")
bins = list(range(0, 660, 60)) + [10_000]
h = np.histogram(t, bins)[0]
print("  died in minute:", "  ".join(f"{bins[i]//60}-{bins[i+1]//60 if bins[i+1] < 10_000 else '+'}:{100*h[i]/len(t):.0f}%" for i in range(len(h))))
# level reached by time T (among runs alive at T)
for T in (60, 120, 180, 240, 300):
    alive = [e for e in eps if e["t"] > T]
    lv = [1 + sum(1 for u in e["ups"] if u["t"] <= T) for e in alive]
    print(f"  at {T//60}:00  alive {100*len(alive)/len(eps):3.0f}%  level {np.mean(lv) if lv else float('nan'):.2f}")
# builds
picked = collections.Counter(); final_w = []; evo = 0
for e in eps:
    items = [u["offered"][u["pick"]] for u in e["ups"] if 0 <= u["pick"] < len(u["offered"])]
    for it in items: picked[it.split(":")[-1].rstrip("*") if it.startswith(("new:", "up:")) else it] += 1
    final_w.append(len({it.split(":")[1].rstrip("*") for it in items if it.startswith("new:")}))
print(f"  new items per run {np.mean(final_w):.1f}; most picked:", ", ".join(f"{k} {v/len(eps):.2f}" for k, v in picked.most_common(10)))
# early level vs survival
lv3 = np.array([1 + sum(1 for u in e["ups"] if u["t"] <= 150) for e in eps if e["t"] > 150]); t3 = np.array([e["t"] for e in eps if e["t"] > 150])
if len(lv3) > 5:
    for L in sorted(set(lv3)):
        m = lv3 == L
        if m.sum() >= 5: print(f"  level {L} at 2:30 -> survived mean {t3[m].mean():.0f}s (n={m.sum()})")
