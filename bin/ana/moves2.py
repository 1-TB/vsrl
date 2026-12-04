"""Fair version of moves.py's split: only episodes alive at 5:00; drift measured in minutes 2-5 only.
Does running straight in minutes 2-5 change the level at 5:00 and how long the run lasts after that?"""
import glob, os, sys
import numpy as np
sys.argv += []
from moves import episodes, drift_windows
VMAX = 0.8
for r in sys.argv[1:]:
    rows = []
    for p in sorted(glob.glob(os.path.expanduser(f"~/vsrl/runs/{r}-*.jsonl"))):
        for ep, t_end, lvl in episodes(p)[-60:]:
            if t_end < 300 or len(ep) < 8: continue
            mid = [q for q in ep if 120 <= q[0] <= 300]
            if len(mid) < 4: continue
            d = drift_windows(mid, VMAX)
            if not len(d): continue
            l5 = [q[3] for q in ep if q[0] <= 300][-1]
            rows.append((d.mean(), l5, t_end, t_end >= 600))
    if not rows: continue
    a = np.array(rows, float)
    q = np.quantile(a[:, 0], [1 / 3, 2 / 3])
    out = []
    for lo, hi, name in [(-1, q[0], "weaving"), (q[0], q[1], "mid"), (q[1], 9, "straight")]:
        m = (a[:, 0] > lo) & (a[:, 0] <= hi)
        out.append(f"{name} {a[m, 0].mean():.2f}: lvl@5 {a[m, 1].mean():.2f}, survived {a[m, 2].mean():.0f}s, past 10:00 {100 * a[m, 3].mean():.0f}%")
    print(f"{r:6s} n={len(a):4d}  " + " | ".join(out))
