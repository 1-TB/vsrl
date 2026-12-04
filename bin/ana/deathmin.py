# deathmin.py <dir>: deaths.py episodes grouped by when they died, plus enemy pressure by game minute.
import glob, os, sys, numpy as np

eps = []
for f in glob.glob(os.path.join(os.path.expanduser(sys.argv[1]), "*.npz")):
    z = np.load(f); cols = list(z["cols"]); x = z["x"]
    if len(x) > 50:
        eps.append({c: x[:, i] for i, c in enumerate(cols)} | {"T": float(z["t"]), "L": float(z["level"]), "K": float(z["kills"])})
print(f"{len(eps)} episodes, survived mean {np.mean([e['T'] for e in eps]):.0f}s")

# Pressure by game minute, over everything alive at that minute.
print("by game minute (all runs alive then): enemies on screen / within 1.0 / within 0.5 / boss within 1.0 / HP lost per min / level")
for m in range(11):
    rows = [(e["n_all"][s].mean(), e["n10"][s].mean(), e["n05"][s].mean(), e["boss10"][s].mean(),
             -np.diff(e["hp"][s])[np.diff(e["hp"][s]) < 0].sum() / (s.sum() / 600), e["level"][s].mean())
            for e in eps for s in [(e["t"] >= 60 * m) & (e["t"] < 60 * m + 60)] if s.sum() > 300]
    if len(rows) >= 3:
        r = np.mean(rows, 0)
        print(f"  {m}:00-{m + 1}:00  n={len(rows):3d}   {r[0]:5.1f} / {r[1]:5.1f} / {r[2]:5.2f} / {r[3]:4.2f} / {r[4]:4.2f} / {r[5]:4.1f}")

groups = [("died < 5:00", 0, 300), ("5:00-7:00", 300, 420), ("7:00-8:00", 420, 480), ("8:00+", 480, 1e9)]
print("deaths by when: n / level / HP at -60 -30 -10 -2 s / s below 50% HP / hits last 30 s / last 10 s: on screen, within 0.5, blocked dirs, boss within 1.0")
for name, lo, hi in groups:
    g = [e for e in eps if lo <= e["T"] < hi]
    if not g: continue
    hp = [np.nanmean([np.interp(e["T"] - o, e["t"], e["hp"]) for e in g]) for o in (60, 30, 10, 2)]
    below = np.median([e["T"] - e["t"][np.flatnonzero(e["hp"] >= 0.5)[-1]] if (e["hp"] >= 0.5).any() else np.nan for e in g])
    hits = np.mean([(np.diff(e["hp"][e["t"] >= e["T"] - 30]) < -0.005).sum() for e in g])
    last = lambda c: np.mean([e[c][e["t"] >= e["T"] - 10].mean() for e in g])
    print(f"  {name:12s} {len(g):3d} / {np.mean([e['L'] for e in g]):4.1f} / {hp[0]:.2f} {hp[1]:.2f} {hp[2]:.2f} {hp[3]:.2f} / {below:4.0f}s / {hits:4.1f} / "
          f"{last('n_all'):5.1f} {last('n05'):5.2f} {last('blocked'):4.2f} {last('boss10'):4.2f}")
