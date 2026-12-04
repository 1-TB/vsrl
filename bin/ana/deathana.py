# deathana.py <dir> [<dir> ...]: summarise deaths.py episodes (per-decision features, 0.1 s steps).
import glob, os, sys, numpy as np

def load(d):
    eps = []
    for f in sorted(glob.glob(os.path.join(os.path.expanduser(d), "*.npz"))):
        z = np.load(f)
        cols = list(z["cols"])
        x = z["x"]
        eps.append({c: x[:, i] for i, c in enumerate(cols)} | {"T": float(z["t"]), "L": float(z["level"]), "K": float(z["kills"])})
    return eps

def pct(v): return f"{100 * v:4.0f}%"

for d in sys.argv[1:]:
    eps = [e for e in load(d) if len(e["t"]) > 50]
    if not eps: print(d, "no episodes"); continue
    T = np.array([e["T"] for e in eps])
    print(f"\n=== {os.path.basename(d.rstrip('/'))}: {len(eps)} episodes, survived mean {T.mean():.0f}s median {np.median(T):.0f}s, level {np.mean([e['L'] for e in eps]):.2f}")
    # HP before death
    offs = [60, 30, 20, 10, 5, 2, 0.5]
    hp_at = {o: np.nanmean([np.interp(e["T"] - o, e["t"], e["hp"]) if e["T"] - o > e["t"][0] else np.nan for e in eps]) for o in offs}
    print("  HP (fraction) before death:", "  ".join(f"-{o}s {hp_at[o]:.2f}" for o in offs))
    coll = []
    for e in eps:
        above = np.flatnonzero(e["hp"] >= 0.5)
        coll.append(e["T"] - e["t"][above[-1]] if len(above) else np.nan)
    coll = np.array(coll)
    print(f"  time from last HP>=50% to death: median {np.nanmedian(coll):.0f}s; <=10s in {pct(np.nanmean(coll <= 10))}, >60s in {pct(np.nanmean(coll > 60))}")
    # hits (HP drops) and heals
    hits_all = sum(int((np.diff(e["hp"]) < -0.005).sum()) for e in eps); mins = sum(e["T"] for e in eps) / 60
    heal_all = sum(int((np.diff(e["hp"]) > 0.005).sum()) for e in eps)
    last30 = [int((np.diff(e["hp"][e["t"] >= e["T"] - 30]) < -0.005).sum()) for e in eps]
    print(f"  hits/min overall {hits_all / mins:.1f}, in last 30 s {np.mean(last30) * 2:.1f}; heals/min {heal_all / mins:.2f}")
    # damage rate by game minute
    by_min = {}
    for e in eps:
        dh = np.diff(e["hp"]); m = (e["t"][1:] // 60).astype(int)
        for k in range(m.max() + 1):
            sel = m == k
            if sel.sum() > 100: by_min.setdefault(k, []).append(-dh[sel & (dh < 0)].sum() / (sel.sum() / 600))
    print("  HP lost per minute, by game minute:", "  ".join(f"{k}:{np.mean(v):.2f}(n{len(v)})" for k, v in sorted(by_min.items()) if k < 9))
    # crowding: whole life vs before death
    def window(e, lo, hi):
        return (e["t"] >= e["T"] - lo) & (e["t"] < e["T"] - hi)
    for name in ["n05", "n10", "blocked", "nearest", "boss10", "n_all"]:
        life = np.mean([e[name][e["t"] < e["T"] - 30].mean() for e in eps if (e["t"] < e["T"] - 30).any()])
        w10 = np.mean([e[name][window(e, 10, 2)].mean() for e in eps if window(e, 10, 2).any()])
        w2 = np.mean([e[name][window(e, 2, 0)].mean() for e in eps if window(e, 2, 0).any()])
        print(f"  {name:8s} life {life:6.2f}   last 10-2 s {w10:6.2f}   last 2 s {w2:6.2f}")
    # behaviour
    def frac(cond_fn, val_fn, eps_sel=eps, w=None):
        num = den = 0
        for e in eps_sel:
            m = cond_fn(e) if w is None else cond_fn(e) & w(e)
            num += val_fn(e)[m].sum(); den += m.sum()
        return num / max(den, 1), den
    stay_life, _ = frac(lambda e: e["t"] < e["T"] - 30, lambda e: e["act"] == 0)
    stay_end, _ = frac(lambda e: e["t"] >= e["T"] - 5, lambda e: e["act"] == 0)
    print(f"  standing still: life {pct(stay_life)}, last 5 s {pct(stay_end)}")
    risky, n_r = frac(lambda e: (e["gems10"] > 0) & (e["n05"] >= 3), lambda e: e["toward_gem"] > 0.5)
    safe, n_s = frac(lambda e: (e["gems10"] > 0) & (e["n05"] == 0), lambda e: e["toward_gem"] > 0.5)
    print(f"  heads for nearest gem: with >=3 enemies within 0.5 {pct(risky)} (n={n_r}), with none {pct(safe)} (n={n_s})")
    away_life, _ = frac(lambda e: (e["n05"] >= 3) & (e["t"] < e["T"] - 30), lambda e: e["away_enemy"])
    away_end, _ = frac(lambda e: (e["n05"] >= 3) & (e["t"] >= e["T"] - 10), lambda e: e["away_enemy"])
    print(f"  moving away from the crowd when >=3 within 0.5 (cos, 1 = straight away): life {away_life:.2f}, last 10 s {away_end:.2f}")
    # hit probability vs crowding
    out = []
    for k in [0, 1, 3, 6, 10]:
        num = den = 0
        for e in eps:
            hit_next = np.zeros(len(e["hp"]), bool)
            dh = np.diff(e["hp"]) < -0.005
            for s in range(1, 11): hit_next[:-s] |= dh[s - 1:len(dh)] if s <= len(dh) else False
            m = e["n05"] >= k
            num += hit_next[m].sum(); den += m.sum()
        out.append(f">={k}: {pct(num / max(den, 1))} ({100 * den / sum(len(e['t']) for e in eps):.0f}% of time)")
    print("  P(hit within 1 s) by enemies within 0.5:", "  ".join(out))
