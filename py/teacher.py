"""Scripted teacher: a planning heuristic player, used to evaluate a baseline and to generate
pre-training data for the RL policy (observation v2/v3 + chosen action per step).

    .venv/bin/python teacher.py --games 2 --minutes 10                  # evaluate
    .venv/bin/python teacher.py --games 4 --minutes 40 --out ~/vsrl/demos/teacher   # also save data

Movement: every decision tries the 9 actions (stay + 8 directions) over a short horizon against the
enemies' predicted positions (position + velocity * t) and scores danger (Gaussian proximity) against
progress toward a target: the best gem (value / distance, discounted in crowds), a boss chest, or roast
chicken when hurt. With nothing worth taking it orbits the crowd at a distance so weapons keep hitting.
Level-ups (VSRL_LEVELUP=agent): the same evolution-aware preference as the mod's "evo" mode.
"""
from __future__ import annotations

import argparse
import math
import os
import selectors
import signal
import time

import numpy as np

from vsenv2 import (ACTIONS, CHOOSE, GEM, H_HALFH, H_HP, H_KILLS, H_LEVEL, H_MAXHP, H_PX, H_PY, H_T, QUIT, RESET,
                    ROAST, STEP, TREASURE, Game, Obs, action_mask, encoder)

DIRS = ACTIONS  # (9, 2), index 0 = stay


COINS = {2, 3, 4, 5}
VACUUM = 10


class Teacher:
    """Planning heuristic. Parameters: danger (weight of enemy proximity), sigma (danger radius,
    half-view heights), orbit (preferred distance from the crowd centre when there is nothing to
    take), engage_hp (health fraction above which it orbits close), commit (seconds to stick to a
    target). Ideas from the user's Jev harness: health-scaled caution, specials, per-direction gem
    clusters, path safety, target commitment, no quick reversals."""

    def __init__(self, danger=3.0, sigma=0.14, orbit=0.35, engage_hp=0.5, commit=1.2, horizon=(0.15, 0.3, 0.5)):
        self.danger_w, self.sigma, self.orbit, self.engage_hp, self.commit_s = danger, sigma, orbit, engage_hp, commit
        self.horizon = horizon
        self.speed = 0.75
        self.reset()

    def reset(self):
        self.last_pos = self.last_t = None
        self.last_act, self.last_act_t = 0, -9.0
        self.target_abs, self.target_until, self.target_w = None, -1.0, 0.0
        self.orbit_sign = 1.0

    def levelup(self, o: Obs) -> int:
        best, best_s = 0, -1.0
        for i, (t, cat, lvl, evo) in enumerate(o.opts):
            c, pair = int(cat), evo > 0.5
            s = {2: 5.0 if pair else 2.0, 3: 4.5 if pair else 1.0, 1: 3.5 if pair else 3.0, 4: 1.5 if pair else 1.0}.get(c, 0.0)
            if s > best_s:
                best, best_s = i, s
        return best

    @staticmethod
    def _on_path(ep, vec, radius):
        if not len(ep):
            return 0
        L2 = float(vec @ vec) or 1e-6
        t = np.clip(ep @ vec / L2, 0, 1)
        return int((np.hypot(*(ep - t[:, None] * vec[None, :]).T) < radius).sum())

    def act(self, o: Obs) -> int:
        h = o.hdr
        s = max(float(h[H_HALFH]), 1e-3)
        now = float(h[H_T])
        pos = np.array([h[H_PX], h[H_PY]]) / s
        if self.last_pos is not None and self.last_act != 0 and self.last_t is not None:
            dt = now - self.last_t
            if 0.05 < dt < 1.0:
                v = np.hypot(*(pos - self.last_pos)) / dt
                if 0.1 < v < 5.0:
                    self.speed = 0.9 * self.speed + 0.1 * v
        self.last_pos, self.last_t = pos, now
        hp = float(h[H_HP]) / max(float(h[H_MAXHP]), 1.0)
        caution = 1.0 + 2.0 * (1.0 - hp)
        sigma = self.sigma * (1.0 + 0.8 * (1.0 - hp))
        contact = 2.2 * sigma

        e = o.enemies
        ep = e[:, :2] / s if len(e) else np.zeros((0, 2))
        ev = e[:, 2:4] / s if len(e) else np.zeros((0, 2))
        ew = (1.0 + 2.0 * (e[:, 5] < 0)) if len(e) else np.zeros(0)  # bosses x3

        # Keep a committed target unless reached or its path got crowded.
        target = None
        if self.target_abs is not None and now < self.target_until:
            rel = self.target_abs - pos
            if np.hypot(*rel) > 0.06 and self._on_path(ep, rel, contact) <= (1 if hp > 0.5 else 0):
                target = rel
        if target is None:
            self.target_abs = None
            p = o.pickups
            best, best_sc = None, 0.0
            if len(p):
                typ = p[:, 2].astype(int)
                xy = p[:, :2] / s
                d = np.hypot(xy[:, 0], xy[:, 1])
                cand = []
                for k in np.flatnonzero(typ == TREASURE):
                    cand.append((xy[k], 30.0 / (d[k] + 0.5)))
                for k in np.flatnonzero(typ == VACUUM):
                    if d[k] < 2.5:
                        cand.append((xy[k], 20.0 / (d[k] + 0.3)))
                if hp < 0.6:
                    for k in np.flatnonzero(typ == ROAST):
                        cand.append((xy[k], 12.0 / (d[k] + 0.2)))
                for k in np.flatnonzero(~np.isin(typ, [GEM, TREASURE, VACUUM, ROAST] + list(COINS))):
                    if d[k] < 1.5:
                        cand.append((xy[k], 3.0 / (d[k] + 0.3)))
                gem = np.flatnonzero((typ == GEM) & (d < 1.3) & (d > 0.03))
                if len(gem):
                    sec = (np.arctan2(xy[gem, 1], xy[gem, 0]) // (np.pi / 4)).astype(int) % 8
                    for sct in np.unique(sec):
                        idx = gem[sec == sct]
                        cl = np.array([(np.hypot(*(xy[gem] - xy[j]).T) < 0.25).sum() for j in idx])
                        sc = (1 + np.log1p(cl + p[idx, 3])) / (d[idx] + 0.25)
                        j = int(np.argmax(sc))
                        cand.append((xy[idx[j]], float(sc[j])))
                for vec, sc in cand:
                    n = self._on_path(ep, vec, contact)
                    if hp < 0.35 and n > 0:
                        continue
                    sc = sc / (1.0 + 1.5 * n * caution)
                    if sc > best_sc:
                        best, best_sc = vec, sc
            if best is not None and best_sc > 0.3:
                target = best
                self.target_abs, self.target_until = pos + best, now + self.commit_s
                self.target_w = min(best_sc / 4.0, 2.5)
        tw = self.target_w if target is not None else 0.0

        # Nothing to take: orbit the crowd centre (close when healthy so weapons keep hitting).
        if target is None and len(ep):
            near = ep[np.hypot(ep[:, 0], ep[:, 1]) < 1.3]
            if len(near):
                c = near.mean(0)
                dc = np.hypot(*c) + 1e-6
                want = self.orbit if hp > self.engage_hp else self.orbit * 2.0
                radial = -c / dc * (want - dc)
                tangent = np.array([-c[1], c[0]]) / dc * self.orbit_sign
                target, tw = (radial + tangent) * 0.6, 0.7

        best_a, best_score = 0, -1e9
        for a in range(len(DIRS)):
            move = DIRS[a] * self.speed
            danger = 0.0
            if len(ep):
                for t in self.horizon:
                    rel = ep + ev * t - move * t
                    danger += (ew * np.exp(-(rel ** 2).sum(1) / (2 * sigma ** 2))).sum()
            goal = 0.0
            if target is not None:
                t = self.horizon[-1]
                goal = (np.hypot(*target) - np.hypot(*(target - move * t))) * tw * 4.0
            sc = -self.danger_w * caution * danger + goal - (0.02 if a == 0 else 0.0)
            # No quick reversals (> 135 degrees within 0.7 s) unless it is clearly safer.
            if a and self.last_act and now - self.last_act_t < 0.7 and float(DIRS[a] @ DIRS[self.last_act]) < -0.7:
                sc -= 0.3
            if sc > best_score:
                best_a, best_score = a, sc
        if best_a != self.last_act:
            self.last_act_t = now
        self.last_act = best_a
        return best_a


def parse_configs(spec: str):
    out = []
    for part in [p for p in spec.split(";") if p.strip()]:
        kw = {}
        for kv in part.split(","):
            k, v = kv.split("=")
            kw[k.strip()] = float(v)
        out.append(kw)
    return out or [{}]


class Behaviour:
    """Per-step behaviour stats for one game (movement steps only)."""

    def __init__(self):
        self.n = self.stay = self.rev = self.hits = self.contact = 0
        self.near = 0.0
        self.path = 0.0
        self.start = self.last_pos = self.last_hp = None
        self.last_a = 0

    def step(self, o, a):
        h = o.hdr
        s = max(float(h[H_HALFH]), 1e-3)
        pos = np.array([h[H_PX], h[H_PY]]) / s
        hp = float(h[H_HP])
        if self.start is None:
            self.start = pos
        if self.last_pos is not None:
            self.path += float(np.hypot(*(pos - self.last_pos)))
        if self.last_hp is not None and hp < self.last_hp - 1e-3:
            self.hits += 1
        e = o.enemies
        d = np.hypot(e[:, 0], e[:, 1]) / s if len(e) else np.array([9.0])
        self.near += float(d.min())
        self.contact += int((d < 0.25).any())
        self.stay += int(a == 0)
        if a and self.last_a and float(DIRS[a] @ DIRS[self.last_a]) < -0.7:
            self.rev += 1
        self.n += 1
        self.last_pos, self.last_hp, self.last_a = pos, hp, a

    def summary(self, secs):
        m = max(secs / 60.0, 1e-3)
        disp = float(np.hypot(*(self.last_pos - self.start))) if self.start is not None else 0.0
        return dict(hits_per_min=self.hits / m, near=self.near / max(self.n, 1), contact=self.contact / max(self.n, 1),
                    stay=self.stay / max(self.n, 1), reversals_per_min=self.rev / m, wander=disp / max(self.path, 1e-6))


BEH = []


def summarize(results, configs, per_cfg):
    if BEH:
        keys = BEH[0].keys()
        print("BEHAVIOUR " + "  ".join(f"{k} {np.mean([b[k] for b in BEH]):.3f}" for k in keys))
    if len(configs) > 1:
        for ci, cfg in enumerate(configs):
            if per_cfg[ci]:
                r = np.array(per_cfg[ci])
                print(f"CONFIG {cfg}: {len(r)} runs, survived mean {r[:, 0].mean():.0f}s median {np.median(r[:, 0]):.0f}s max {r[:, 0].max():.0f}s, level {r[:, 1].mean():.1f}, kills {r[:, 2].mean():.0f}")
    if results:
        r = np.array(results)
        print(f"TEACHER {len(r)} runs: survived mean {r[:, 0].mean():.0f}s median {np.median(r[:, 0]):.0f}s max {r[:, 0].max():.0f}s, "
              f"level {r[:, 1].mean():.1f}, kills {r[:, 2].mean():.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=2)
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--frame-skip", type=int, default=6)
    ap.add_argument("--base-port", type=int, default=22010)
    ap.add_argument("--unlock", default="base")
    ap.add_argument("--enc", type=int, default=3)
    ap.add_argument("--policy", help="evaluate this model .zip (MaskablePPO) instead of the scripted teacher")
    ap.add_argument("--stochastic", action="store_true", help="with --policy: sample actions instead of taking the most likely")
    ap.add_argument("--out", help="directory for pre-training data (obs, action, mask .npz per episode)")
    ap.add_argument("--tag", default="teach")
    ap.add_argument("--levelup", default="agent", help="VSRL_LEVELUP: agent (policy/teacher picks) or the mod's own (evo, weapons, first)")
    ap.add_argument("--configs", default="", help='e.g. "danger=2,orbit=0.3;danger=4,orbit=0.5" (round-robin over games)')
    a = ap.parse_args()

    enc = encoder(a.enc)
    model = None
    if a.policy:
        import torch
        from sb3_contrib import MaskablePPO
        torch.set_num_threads(2)
        model = MaskablePPO.load(os.path.expanduser(a.policy), device="cpu")
    env = {"VSRL_LEVELUP": a.levelup}
    if a.enc >= 4:  # mod-encoded features; the raw message comes first for the teacher and behaviour stats
        env.update(VSRL_OBS=str(a.enc), VSRL_OBS_CHECK="1")
    if a.unlock:
        env["VSRL_UNLOCK"] = a.unlock
    games = [Game(f"{a.tag}{i}", a.base_port + i, a.frame_skip, env) for i in range(a.games)]
    configs = parse_configs(a.configs)
    teachers = [Teacher(**configs[i % len(configs)]) for i in range(len(games))]
    per_cfg = {i: [] for i in range(len(configs))}
    bufs = [([], [], []) for _ in games]
    behs = [Behaviour() for _ in games]
    results, ep_count = [], 0
    if a.out:
        os.makedirs(os.path.expanduser(a.out), exist_ok=True)
    sel = selectors.DefaultSelector()
    for i, g in enumerate(games):
        sel.register(g.sock, selectors.EVENT_READ, i)
    t_end = time.time() + a.minutes * 60

    def _term(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)
    try:
        while time.time() < t_end:
            for key, _ in sel.select(timeout=1.0):
                i = key.data
                g, tch = games[i], teachers[i]
                o = g.recv_pair() if a.enc >= 4 else g.recv()
                if o.done:
                    results.append((float(o.hdr[H_T]), float(o.hdr[H_LEVEL]), float(o.hdr[H_KILLS])))
                    per_cfg[i % len(configs)].append(results[-1])
                    print(f"[{g.gid}] survived {int(o.hdr[H_T]) // 60}:{int(o.hdr[H_T]) % 60:02d} level {o.hdr[H_LEVEL]:.0f} kills {o.hdr[H_KILLS]:.0f}", flush=True)
                    if a.out and bufs[i][0]:
                        X, A, M = bufs[i]
                        np.savez_compressed(os.path.join(os.path.expanduser(a.out), f"{a.tag}-{int(time.time())}-{i}-{ep_count}.npz"),
                                            obs=np.array(X, np.float32), act=np.array(A, np.int64), mask=np.array(M, bool),
                                            survived=o.hdr[H_T], enc=a.enc)
                    ep_count += 1
                    bufs[i] = ([], [], [])
                    tch.reset()
                    if behs[i].n:
                        BEH.append(behs[i].summary(float(o.hdr[H_T])))
                    behs[i] = Behaviour()
                    g.send(RESET)
                    continue
                if model is not None:
                    act = int(model.predict(enc(o), action_masks=action_mask(o), deterministic=not a.stochastic)[0])
                elif o.kind == 1:
                    act = tch.levelup(o)
                else:
                    act = tch.act(o)
                if o.kind == 1:
                    g.send(CHOOSE, (act, 0))
                else:
                    g.send(STEP, DIRS[act])
                if o.kind == 0:
                    behs[i].step(o, act)
                if a.out:
                    bufs[i][0].append(enc(o)); bufs[i][1].append(act); bufs[i][2].append(action_mask(o))
    except KeyboardInterrupt:
        print("stopped early", flush=True)
    finally:
        summarize(results, configs, per_cfg)
        for g in games:
            try:
                g.send(QUIT)
            except Exception:
                pass
        time.sleep(1)
        for g in games:
            g.kill()



if __name__ == "__main__":
    main()
