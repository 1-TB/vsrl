"""How straight does the player run? From the mod's per-game logs (~/vsrl/runs/<run>-<slot>.jsonl, a "tick" with game
time t and position x, y about once per wall second = every ~15 game seconds).
  drift   = distance moved over a 60 game-second window / 60 s, as a share of the top speed seen (p99 tick speed):
            1.0 = ran in a straight line the whole minute, ~0 = stayed in one area (circling, weaving)
  Per run (last N episodes per slot): mean drift, % of minutes spent running straight (drift > 0.75), level at 5:00,
  survival; and within a run, episodes split by their drift: does running straight cost levels / survival?
  python moves.py run11 run14 run16 run17 run18 run19 [--last 40]
"""
import glob, json, math, os, sys
import numpy as np

def episodes(path):
    ep, out = [], []
    with open(path, errors="replace") as f:
        for line in f:
            if '"ev":"tick"' in line or '"ev":"start_run"' in line or '"ev":"episode"' in line:
                try: e = json.loads(line)
                except ValueError: continue
                if e["ev"] == "start_run": ep = []
                elif e["ev"] == "tick" and e.get("game") == "GameStatePlaying" and "x" in e: ep.append((e["t"], e["x"], e["y"], e["level"]))
                elif e["ev"] == "episode": out.append((ep, e["t"], e["level"])); ep = []
    return out

def drift_windows(ep, vmax):
    t = np.array([p[0] for p in ep], float); xy = np.array([(p[1], p[2]) for p in ep], float)
    out = []
    for i in range(len(t)):
        j = np.searchsorted(t, t[i] + 60)
        if j >= len(t): break
        dt = t[j] - t[i]
        if 50 <= dt <= 80: out.append(np.hypot(*(xy[j] - xy[i])) / dt / vmax)
    return np.array(out)

args = [a for a in sys.argv[1:] if not a.startswith("--")]
last = int(sys.argv[sys.argv.index("--last") + 1]) if "--last" in sys.argv else 40
runs = {}
for r in args:
    eps = []
    for p in sorted(glob.glob(os.path.expanduser(f"~/vsrl/runs/{r}-*.jsonl"))):
        if "unity" in p: continue
        eps += episodes(p)[-last:]
    runs[r] = [e for e in eps if len(e[0]) >= 6]
# top speed: p99 of tick-to-tick speeds over everything
sp = []
for eps in runs.values():
    for ep, _, _ in eps:
        for a, b in zip(ep, ep[1:]):
            if 5 <= b[0] - a[0] <= 30: sp.append(math.hypot(b[1] - a[1], b[2] - a[2]) / (b[0] - a[0]))
vmax = float(np.percentile(sp, 99))
print(f"top speed (p99 tick-to-tick) {vmax:.3f} units/s")
print(f"{'run':6s} {'eps':>4s} {'drift':>6s} {'straight min':>12s} {'drift 0-3m':>10s} {'3-6m':>6s} {'6m+':>6s} {'lvl@5:00':>8s} {'survived':>8s}")
for r, eps in runs.items():
    d_all, d_by = [], {0: [], 1: [], 2: []}
    lv5, surv, ep_drift = [], [], []
    for ep, t_end, lvl in eps:
        d = drift_windows(ep, vmax)
        if not len(d): continue
        d_all.append(d); ep_drift.append(d.mean()); surv.append(t_end)
        ts = [p[0] for p in ep][:len(d)]
        for v, t in zip(d, ts): d_by[0 if t < 180 else 1 if t < 360 else 2].append(v)
        l5 = [p[3] for p in ep if p[0] <= 300]
        lv5.append(l5[-1] if t_end >= 300 and l5 else np.nan)
    if not d_all: continue
    D = np.concatenate(d_all)
    print(f"{r:6s} {len(surv):4d} {D.mean():6.2f} {100 * (D > 0.75).mean():11.0f}% {np.mean(d_by[0]):10.2f} {np.mean(d_by[1]):6.2f} "
          f"{np.mean(d_by[2]) if d_by[2] else float('nan'):6.2f} {np.nanmean(lv5):8.2f} {np.mean(surv):8.0f}")
    runs[r] = (np.array(ep_drift), np.array(lv5), np.array(surv))
print("\nwithin each run, episodes split into thirds by mean drift: level at 5:00 / survived s")
for r, v in runs.items():
    if not isinstance(v, tuple): continue
    dr, l5, sv = v
    q = np.quantile(dr, [1 / 3, 2 / 3])
    parts = []
    for lo, hi, name in [(-1, q[0], "weaving"), (q[0], q[1], "mid"), (q[1], 9, "straight")]:
        m = (dr > lo) & (dr <= hi)
        parts.append(f"{name} (drift {dr[m].mean():.2f}): lvl {np.nanmean(l5[m]):.2f} / {sv[m].mean():.0f}s")
    print(f"{r:6s} " + "   ".join(parts))
