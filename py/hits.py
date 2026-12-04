"""Where does a model take its hits? Plays a model (sampled moves, as in training) with obs v4 + the raw v2 message
(VSRL_OBS=4, VSRL_OBS_CHECK=1), and for every hit classifies the situation at the decision just before it. Each
category is reported as its share of hits next to its share of all decisions: a category with a much bigger share of
hits than of time is where the hits come from. v3 models get the first 555 features.

  VSRL_VS_RUN=... python hits.py --policy ~/vsrl/train/models/64.2M-v1.zip --games 2 --minutes 15
"""
import argparse, math, selectors, time
from collections import defaultdict
import numpy as np
from sb3_contrib import MaskablePPO
from vsenv2 import (Game, ACTIONS, STEP, RESET, CHOOSE, H_T, H_HP, H_MAXHP, H_HALFH, action_mask, option_index, V4_OFFSETS, OBS_DIM3)

P0 = V4_OFFSETS["player+"][0]
RAY0 = V4_OFFSETS["wall rays"][0]
ES0 = V4_OFFSETS["enemy stats"][0]


def situation(o, a):
    """Flags describing the state o and the move a chosen in it."""
    s = max(float(o.hdr[H_HALFH]), 1e-3)
    x = o.enc
    f = {}
    cmd = ACTIONS[a]
    moving = a != 0
    vx, vy = x[P0 + 2], x[P0 + 3]
    speed = math.hypot(vx, vy)
    f["stand still"] = not moving
    f["blocked (moving <30% of speed)"] = moving and speed < 0.12
    ray = x[RAY0 + 2 * (a - 1)] if moving else 1.0
    f["wall within 0.2 ahead"] = moving and ray * 3.0 < 0.2
    e = o.enemies
    if len(e):
        xy = e[:, :2] / s
        d = np.hypot(xy[:, 0], xy[:, 1])
        k = int(np.argmin(d))
        f["enemy within 0.25"] = d[k] < 0.25
        f["3+ enemies within 0.5"] = (d < 0.5).sum() >= 3
        if moving:
            ang = np.arctan2(xy[:, 1], xy[:, 0]) - math.atan2(cmd[1], cmd[0])
            cos = np.cos(ang)
            f["moving toward an enemy within 0.5"] = bool(((d < 0.5) & (cos > math.cos(math.pi / 4))).any())
        else:
            f["moving toward an enemy within 0.5"] = False
        # escape routes: moves whose 45-degree cone has no enemy within 0.4 and no wall within 0.15
        free = 0
        for m in range(1, 9):
            c = ACTIONS[m]
            ang = np.arctan2(xy[:, 1], xy[:, 0]) - math.atan2(c[1], c[0])
            blocked = ((d < 0.4) & (np.cos(ang) > math.cos(math.pi / 8 * 1.5))).any() or x[RAY0 + 2 * (m - 1)] * 3.0 < 0.15
            free += not blocked
        f["boxed in (<=2 free moves)"] = free <= 2
        sp = np.hypot(e[:, 2], e[:, 3]) / s
        f["nearest enemy faster than player"] = bool(d[k] < 0.5 and sp[k] > 0.45)
        f["boss within 0.6"] = bool(((e[:, 5] < 0) & (d < 0.6)).any())
    p = o.pickups
    gem = p[p[:, 2] == 6] if len(p) else p
    if moving and len(gem):
        gxy = gem[:, :2] / s
        gd = np.hypot(gxy[:, 0], gxy[:, 1])
        j = int(np.argmin(gd))
        f["heading for a gem (nearest within 1.0)"] = bool(gd[j] < 1.0 and
                                                          (gxy[j] @ cmd) / max(gd[j], 1e-6) > math.cos(math.pi / 4))
    else:
        f["heading for a gem (nearest within 1.0)"] = False
    t = float(o.hdr[H_T])
    f["minute 7-8 surge"] = 420 <= t < 480
    f["HP below 50%"] = o.hdr[H_HP] / max(o.hdr[H_MAXHP], 1) < 0.5
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--games", type=int, default=2)
    ap.add_argument("--minutes", type=float, default=15)
    ap.add_argument("--base-port", type=int, default=22750)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--show-picks", action="store_true", help="print the model's option probabilities at each level-up")
    ap.add_argument("--levelup", default="evo", choices=["evo", "agent"],
                    help="evo: the mod's scripted picks; agent: the model picks (as in training with --levelup agent)")
    a = ap.parse_args()
    model = MaskablePPO.load(a.policy, device="cpu")
    dim = model.observation_space.shape[0]
    n_act = int(model.action_space.n)
    env = {"VSRL_LEVELUP": a.levelup, "VSRL_UNLOCK": "base", "VSRL_OBS": "4", "VSRL_OBS_CHECK": "1"}
    games = [Game(f"hits{a.base_port + i}", a.base_port + i, 6, env) for i in range(a.games)]
    sel = selectors.DefaultSelector()
    for i, g in enumerate(games):
        sel.register(g.sock, selectors.EVENT_READ, i)
    prev = [None] * len(games)  # (obs, action, flags) of the last decision
    n_dec, n_hits, dmg_total, game_s, eps = 0, 0, 0.0, 0.0, []
    time_cnt, hit_cnt, hit_dmg = defaultdict(int), defaultdict(int), defaultdict(float)
    hits_by_min, secs_by_min = defaultdict(int), defaultdict(float)
    t_end = time.time() + a.minutes * 60
    try:
        while time.time() < t_end:
            for key, _ in sel.select(timeout=1.0):
                i = key.data
                g = games[i]
                o = g.recv_pair()
                pv = prev[i]
                if pv is not None and not o.done and o.kind == 0 and pv[0].kind == 0:
                    drop = (pv[0].hdr[H_HP] - o.hdr[H_HP]) / max(o.hdr[H_MAXHP], 1)
                    if drop > 1e-4:
                        n_hits += 1; dmg_total += drop
                        hits_by_min[int(o.hdr[H_T] // 60)] += 1
                        for k, v in pv[2].items():
                            if v:
                                hit_cnt[k] += 1; hit_dmg[k] += drop
                if o.done:
                    eps.append(float(o.hdr[H_T]))
                    prev[i] = None
                    g.send(RESET)
                    continue
                if o.kind == 1:
                    pick = 0
                    if a.levelup == "agent":
                        x = o.enc[:dim] if dim <= OBS_DIM3 else o.enc
                        pick = option_index(int(model.predict(x, action_masks=action_mask(o, n_act), deterministic=a.deterministic)[0]), n_act)
                        if a.show_picks:
                            import torch
                            with torch.no_grad():
                                pr = model.policy.get_distribution(torch.as_tensor(x[None]), action_masks=action_mask(o, n_act)[None]).distribution.probs[0].numpy()
                            pr = pr[n_act - 4:] if n_act > len(ACTIONS) else pr
                            print(f"levelup t={o.hdr[H_T]:.0f} options={len(o.opts)} probs={np.round(pr[:len(o.opts)], 3).tolist()} pick={pick}", flush=True)
                    g.send(CHOOSE, (pick, 0))
                    prev[i] = None
                    continue
                x = o.enc[:dim] if dim <= OBS_DIM3 else o.enc
                act = int(model.predict(x, action_masks=action_mask(o, n_act), deterministic=a.deterministic)[0])
                f = situation(o, act)
                n_dec += 1; game_s += 0.1
                secs_by_min[int(o.hdr[H_T] // 60)] += 0.1
                for k, v in f.items():
                    if v:
                        time_cnt[k] += 1
                prev[i] = (o, act, f)
                g.send(STEP, tuple(ACTIONS[act]))
    finally:
        for g in games:
            g.kill()
    print(f"{a.policy}: {len(eps)} finished runs (mean {np.mean(eps) if eps else 0:.0f} s), {n_dec} decisions "
          f"({game_s / 60:.0f} game-min), {n_hits} hits = {n_hits / max(game_s / 60, 1e-9):.1f}/min, "
          f"{dmg_total / max(game_s / 60, 1e-9):.3f} HP bars/min")
    print(f"{'situation at the decision before the hit':44s} {'% of time':>9s} {'% of hits':>9s} {'% of dmg':>9s} {'hit rate x':>10s}")
    for k in sorted(time_cnt, key=lambda k: -hit_cnt[k]):
        tt, hh = time_cnt[k] / max(n_dec, 1), hit_cnt[k] / max(n_hits, 1)
        print(f"{k:44s} {100 * tt:8.1f}% {100 * hh:8.1f}% {100 * hit_dmg[k] / max(dmg_total, 1e-9):8.1f}% {hh / max(tt, 1e-9):9.2f}")
    print("hits per minute by game minute: " + "  ".join(
        f"{m}:{hits_by_min[m] / max(secs_by_min[m] / 60, 1e-9):.1f}" for m in sorted(secs_by_min) if secs_by_min[m] > 30))


if __name__ == "__main__":
    main()
