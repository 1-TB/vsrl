# early.py <last_n> <jsonl...>: HP through the first 5 minutes (training logs), share of runs still at full HP,
# HP lost per 30 s of game time, and level at 5:00 by HP at 5:00.
import json, sys, numpy as np
last_n, files = int(sys.argv[1]), sys.argv[2:]
eps = []
for f in files:
    mine, ticks = [], []
    for line in open(f):
        if '"ev":"tick"' not in line and '"ev":"episode"' not in line and '"ev":"start' not in line:
            continue
        try:
            e = json.loads(line)
        except Exception:
            continue
        ev = e.get("ev")
        if ev in ("start", "start_run"):
            ticks = []
        elif ev == "tick" and "hp" in e and e.get("game") == "GameStatePlaying":
            ticks.append((e["t"], e["hp"] / max(e["maxhp"], 1), e["level"], e["enemies"], e["kills"]))
        elif ev == "episode":
            mine.append((e["t"], ticks)); ticks = []
    eps += mine[-last_n:]

def at(tk, t):
    x = [r for r in tk if r[0] <= t]
    return x[-1] if x else None

print(f"{len(eps)} runs")
print(" time  alive  HP mean  full HP  lost since prev  level  enemies")
prev = None
for t in range(0, 301, 30):
    rows = [at(tk, t) for T, tk in eps if T > t]
    rows = [r for r in rows if r and r[0] > t - 15]
    if not rows:
        continue
    hp = np.array([r[1] for r in rows]); lv = np.mean([r[2] for r in rows]); en = np.mean([r[3] for r in rows])
    print(f" {t // 60}:{t % 60:02d}  {len(rows):5d}  {hp.mean():.2f}     {100 * (hp >= 0.999).mean():3.0f}%     {'' if prev is None else f'{prev - hp.mean():+.3f}':>8s}       {lv:5.1f}  {en:5.0f}")
    prev = hp.mean()
r5 = [(at(tk, 300), T) for T, tk in eps if T > 300]
r5 = [(r, T) for r, T in r5 if r and r[0] > 285]
hp5 = np.array([r[1] for r, T in r5]); lv5 = np.array([r[2] for r, T in r5]); T5 = np.array([T for r, T in r5])
print("by HP at 5:00: share of runs, level at 5:00, mean survival")
for lo, hi in [(0, .5), (.5, .8), (.8, .999), (.999, 2)]:
    s = (hp5 >= lo) & (hp5 < hi)
    if s.sum():
        print(f"  HP {lo:.2f}-{min(hi, 1):.2f}: {100 * s.mean():3.0f}%  level {lv5[s].mean():.1f}  survived {T5[s].mean() / 60:.1f} min")
