"""Check the mod's obs v4 (mod 0.7, Obs4.cs) on live game states.
Starts games with VSRL_OBS=4 VSRL_OBS_CHECK=1 VSRL_OBS4_DEBUG=1: each observation arrives as the raw v2 message and the
mod's 1369 features. The scripted teacher plays. Checks:
  - the first 555 features equal vsenv2.encode3(raw) (v3 part unchanged, so widened v3 models act as before)
  - per-enemy stats line up with the v3 enemy rows (hp fraction and damage match the raw enemy at that position)
  - per-pickup values line up with the v3 pickup rows
and prints value ranges per v4 block plus a few wall / damage grids as text.
  VSRL_GAME_DIR=<game copy with mod 0.7> python test_obs4.py --games 2 --minutes 4
"""
import argparse, selectors, time
import numpy as np
from vsenv2 import (Game, encode3, H_T, STEP, RESET, CHOOSE, OFF_E, OFF_PK, E_FEATS, PK_FEATS, K_ENEMIES, K_PICKUPS,
                    OBS_DIM3, OBS_DIM4, V4_OFFSETS, GX4, GY4, H_HALFH)
from teacher import Teacher, DIRS


def grid_text(v, title):
    rows = [title]
    for j in reversed(range(GY4)):  # top row first
        rows.append("  " + "".join(" .:-=+*#%@"[min(9, int(round(x * 9)))] for x in v[j * GX4:(j + 1) * GX4]))
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=2)
    ap.add_argument("--minutes", type=float, default=4)
    ap.add_argument("--frame-skip", type=int, default=6)
    ap.add_argument("--base-port", type=int, default=22450)
    a = ap.parse_args()
    env = {"VSRL_LEVELUP": "evo", "VSRL_UNLOCK": "base", "VSRL_OBS": "4", "VSRL_OBS_CHECK": "1", "VSRL_OBS4_DEBUG": "1"}
    games = [Game(f"obs4-{i}", a.base_port + i, a.frame_skip, env) for i in range(a.games)]
    teachers = [Teacher(danger=1.0, orbit=0.3, sigma=0.10) for _ in games]
    sel = selectors.DefaultSelector()
    for i, g in enumerate(games):
        sel.register(g.sock, selectors.EVENT_READ, i)
    n, v3_bad, e_bad, e_n, p_bad, p_n = 0, 0, 0, 0, 0, 0
    lo = np.full(OBS_DIM4, np.inf); hi = np.full(OBS_DIM4, -np.inf); nz = np.zeros(OBS_DIM4); tot = np.zeros(OBS_DIM4)
    shown, next_show = 0, 60.0
    t_end = time.time() + a.minutes * 60
    try:
        while time.time() < t_end:
            for key, _ in sel.select(timeout=1.0):
                i = key.data
                g = games[i]
                o = g.recv_pair()
                x = o.enc
                assert len(x) == OBS_DIM4, len(x)
                if o.kind == 0 and not o.done:
                    n += 1
                    if np.abs(encode3(o) - x[:OBS_DIM3]).max() > 1e-4:
                        v3_bad += 1
                    lo = np.minimum(lo, x); hi = np.maximum(hi, x); nz += x != 0; tot += x
                    s = max(float(o.hdr[H_HALFH]), 1e-3)
                    # enemy rows: match v3 row position to the raw enemy list
                    es, ee = V4_OFFSETS["enemy stats"]
                    for j in range(min(K_ENEMIES, len(o.enemies))):
                        dx, dy = x[OFF_E + j * E_FEATS], x[OFF_E + j * E_FEATS + 1]
                        k = int(np.argmin(np.abs(o.enemies[:, 0] / s - dx) + np.abs(o.enemies[:, 1] / s - dy)))
                        row = x[es + j * 9: es + j * 9 + 9]
                        e_n += 1
                        if abs(row[1] - np.clip(o.enemies[k, 4], 0, 1)) > 1e-3 or abs(row[2] - np.log10(1 + abs(o.enemies[k, 5])) / 2) > 1e-3:
                            e_bad += 1
                    ps, pe = V4_OFFSETS["pickup+"]
                    rest = o.pickups[o.pickups[:, 2] != 8] if len(o.pickups) else o.pickups
                    for j in range(min(K_PICKUPS, len(rest))):
                        dx, dy = x[OFF_PK + j * PK_FEATS], x[OFF_PK + j * PK_FEATS + 1]
                        k = int(np.argmin(np.abs(rest[:, 0] / s - dx) + np.abs(rest[:, 1] / s - dy)))
                        p_n += 1
                        if abs(x[ps + j * 5] - np.log10(1 + max(rest[k, 3], 0)) / 2) > 1e-3:
                            p_bad += 1
                    t = float(o.hdr[H_T])
                    if i == 0 and t >= next_show and shown < 4:
                        shown += 1; next_show = t + 60.0
                        print(f"--- t {t:.0f}s, {len(o.enemies)} enemies, {len(o.pickups)} pickups")
                        print(grid_text(x[V4_OFFSETS["wall grid"][0]:V4_OFFSETS["wall grid"][1]], "walls (player at centre):"))
                        print(grid_text(x[V4_OFFSETS["damage grid"][0]:V4_OFFSETS["damage grid"][1]], "own damage:"))
                        r0, r1 = V4_OFFSETS["wall rays"]
                        print("rays", np.round(x[r0:r1], 2).tolist())
                        p0, p1 = V4_OFFSETS["player+"]
                        print("player+", np.round(x[p0:p1], 3).tolist())
                if o.done:
                    teachers[i].reset()
                    g.send(RESET)
                elif o.kind == 1:
                    g.send(CHOOSE, (teachers[i].levelup(o), 0))
                else:
                    g.send(STEP, DIRS[teachers[i].act(o)])
    finally:
        for g in games:
            g.kill()
    print(f"\n{n} step observations; v3 part differs from encode3 in {v3_bad}; enemy rows mismatched {e_bad}/{e_n}; "
          f"pickup rows mismatched {p_bad}/{p_n}")
    print(f"{'block':16s} {'min':>8s} {'max':>8s} {'mean':>8s} {'nonzero':>8s}")
    for name, (b0, b1) in V4_OFFSETS.items():
        print(f"{name:16s} {lo[b0:b1].min():8.3f} {hi[b0:b1].max():8.3f} {tot[b0:b1].sum() / max(n * (b1 - b0), 1):8.4f} "
              f"{nz[b0:b1].sum() / max(n * (b1 - b0), 1):8.1%}")
    p0, _ = V4_OFFSETS["player+"]
    names = ["xpfrac", "dhp", "vx", "vy", "cmdx", "cmdy", "movespd", "magnet", "might", "area", "cooldown", "amount",
             "armor", "regen", "duration", "projspd", "growth", "invul", "enemies", "luck"]
    print("player+ ranges: " + ", ".join(f"{nm} {lo[p0 + k]:.2f}..{hi[p0 + k]:.2f}" for k, nm in enumerate(names)))


if __name__ == "__main__":
    main()
