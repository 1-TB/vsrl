# surge.py <last_n_per_file> <jsonl...>: who survives minute 7-8? State at 7:00 (HP, level, enemies, build)
# for runs that died in 7:00-8:00 vs runs that lived past 8:00, from the training game logs.
import json, sys, collections, numpy as np

last_n, files = int(sys.argv[1]), sys.argv[2:]
eps = []
for f in files:
    mine, ticks, ups = [], [], []
    for line in open(f):
        try:
            e = json.loads(line)
        except Exception:
            continue
        ev = e.get("ev")
        if ev in ("start", "start_run"):
            ticks, ups = [], []
        elif ev == "tick" and "hp" in e and e.get("game") == "GameStatePlaying":
            ticks.append(e)
        elif ev == "levelup":
            ups.append(e)
        elif ev == "episode":
            mine.append({"T": e["t"], "L": e["level"], "K": e["kills"], "ticks": ticks, "ups": ups})
            ticks, ups = [], []
    eps += mine[-last_n:]


def at(ep, t):
    """Last tick at or before game time t."""
    tk = [x for x in ep["ticks"] if x["t"] <= t]
    return tk[-1] if tk else None


def build(ep, t):
    have = collections.Counter()
    for u in ep["ups"]:
        if u["t"] > t or u.get("pick") is None or u["pick"] < 0 or u["pick"] >= len(u.get("offered", [])):
            continue
        k = u["offered"][u["pick"]]
        kind, _, name = k.partition(":")
        name = name.rstrip("*")
        if kind in ("new", "up"):
            have["W:" + name] += 1
        elif kind in ("newpassive", "uppassive", "passive"):
            have["P:" + name] += 1
        else:
            have[kind + ":" + name] += 1
    return have


T0, T1 = 420, 480
reach = [e for e in eps if e["T"] >= T0]
died = [e for e in reach if e["T"] < T1]
lived = [e for e in reach if e["T"] >= T1]
print(f"{len(eps)} episodes; {len(reach)} reached 7:00; {len(died)} died 7:00-8:00 ({100 * len(died) / max(len(reach), 1):.0f}%), {len(lived)} lived past 8:00")


def stats(g, name):
    rows = []
    for e in g:
        a, b = at(e, T0), at(e, T0 - 60)
        if a is None or b is None:
            continue
        hp = a["hp"] / max(a["maxhp"], 1)
        rows.append((hp, a["maxhp"], a["level"], a["enemies"], a["kills"], b["hp"] / max(b["maxhp"], 1), sum(build(e, T0).values())))
    r = np.array(rows)
    print(f"  {name:12s} n={len(r):3d}  HP@7:00 {r[:, 0].mean():.2f} (median {np.median(r[:, 0]):.2f})  HP@6:00 {r[:, 5].mean():.2f}  maxHP {r[:, 1].mean():.0f}  "
          f"level {r[:, 2].mean():.1f}  enemies {r[:, 3].mean():.0f}  kills {r[:, 4].mean():.0f}")
    return r


print("state at 7:00 (last tick <= 7:00):")
rd, rl = stats(died, "died 7-8"), stats(lived, "lived past 8")

# Survival of minute 7-8 by HP and by level at 7:00
allr = []
for e in reach:
    a = at(e, T0)
    if a:
        allr.append((a["hp"] / max(a["maxhp"], 1), a["level"], e["T"] >= T1))
allr = np.array(allr, float)
print("P(live past 8:00) by HP at 7:00:")
for lo, hi in [(0, .25), (.25, .5), (.5, .75), (.75, 1.01)]:
    s = (allr[:, 0] >= lo) & (allr[:, 0] < hi)
    if s.sum():
        print(f"  HP {lo:.2f}-{min(hi, 1):.2f}: n={s.sum():3d}  {100 * allr[s, 2].mean():3.0f}%")
print("P(live past 8:00) by level at 7:00:")
qs = np.percentile(allr[:, 1], [0, 25, 50, 75, 100])
for i in range(4):
    s = (allr[:, 1] >= qs[i]) & ((allr[:, 1] < qs[i + 1]) if i < 3 else (allr[:, 1] <= qs[i + 1]))
    if s.sum():
        print(f"  level {qs[i]:.0f}-{qs[i + 1]:.0f}: n={s.sum():3d}  {100 * allr[s, 2].mean():3.0f}%")

# Items held at 7:00
print("items held at 7:00: share of runs holding it (died / lived), P(live past 8) with vs without, mean level of item")
cnt = collections.Counter()
for e in reach:
    cnt.update(set(build(e, T0)))
base = np.mean([e["T"] >= T1 for e in reach])
rows = []
for k, n in cnt.items():
    if n < 15:
        continue
    w = [e["T"] >= T1 for e in reach if k in build(e, T0)]
    wo = [e["T"] >= T1 for e in reach if k not in build(e, T0)]
    lv = np.mean([build(e, T0)[k] for e in reach if k in build(e, T0)])
    hd = np.mean([k in build(e, T0) for e in died]); hl = np.mean([k in build(e, T0) for e in lived])
    rows.append((np.mean(w) - (np.mean(wo) if wo else base), k, hd, hl, np.mean(w), np.mean(wo) if wo else np.nan, lv, n))
for d, k, hd, hl, pw, pwo, lv, n in sorted(rows, reverse=True):
    print(f"  {k:24s} held {100 * hd:3.0f}% / {100 * hl:3.0f}%   live {100 * pw:3.0f}% with vs {100 * pwo:3.0f}% without ({100 * d:+4.0f})   lvl {lv:.1f}  n={n}")

# HP and enemies through the surge, all runs alive at each time
print("through the surge (runs alive at t): t / n / HP frac / enemies")
for t in range(360, 541, 15):
    g = [at(e, t) for e in eps if e["T"] > t]
    g = [x for x in g if x and x["t"] > t - 15]
    if len(g) >= 10:
        print(f"  {t // 60}:{t % 60:02d}  {len(g):3d}  {np.mean([x['hp'] / max(x['maxhp'], 1) for x in g]):.2f}  {np.mean([x['enemies'] for x in g]):4.0f}")
