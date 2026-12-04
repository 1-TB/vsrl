# hpvalue.py <dir>...: how survival depends on HP left at 1:00 / 2:00 / 3:00 (episodes alive then).
import glob, os, sys, numpy as np
for d in sys.argv[1:]:
    eps = []
    for f in glob.glob(os.path.join(os.path.expanduser(d), "*.npz")):
        z = np.load(f); cols = list(z["cols"]); x = z["x"]
        eps.append((x[:, cols.index("t")], x[:, cols.index("hp")], float(z["t"])))
    print(f"== {os.path.basename(d.rstrip('/'))}")
    for T0 in (60, 120, 180):
        al = [(np.interp(T0, t, hp), T) for t, hp, T in eps if T > T0 + 1]
        hp, T = np.array(al).T
        b, a = np.polyfit(hp, T, 1)
        q = np.quantile(hp, [1/3, 2/3])
        groups = [T[hp <= q[0]], T[(hp > q[0]) & (hp <= q[1])], T[hp > q[1]]]
        print(f"  HP at {T0//60}:00 mean {hp.mean():.2f} | +10% HP -> {b/10:+.0f}s survival | survived by HP third (low/mid/high): "
              + " / ".join(f"{g.mean():.0f}s" for g in groups) + f"  (n={len(T)})")
