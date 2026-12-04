"""Per-step logging of how runs end: plays a checkpoint (sampling, as in training) or the scripted teacher and
saves per-decision features for every episode, for analysing what happens in the seconds before death.

  python deaths.py --policy ckpt.zip --games 4 --minutes 10 --out ~/vsrl/runs/deaths/run11
  python deaths.py --games 3 --minutes 10 --out ~/vsrl/runs/deaths/teacher
"""
import argparse, os, selectors, signal, time
import numpy as np
from vsenv2 import Game, encoder, action_mask, H_T, H_HP, H_MAXHP, H_LEVEL, H_KILLS, H_HALFH, GEM, ROAST, STEP, RESET, CHOOSE
from teacher import Teacher, DIRS

COLS = ["t", "hp", "level", "kills", "n025", "n05", "n10", "n_all", "nearest", "boss10", "blocked", "gems05", "gems10",
        "act", "toward_gem", "away_enemy", "roast10"]


def features(o, act):
    h = o.hdr
    s = max(float(h[H_HALFH]), 1e-3)
    e = o.enemies[:, :2] / s if len(o.enemies) else np.zeros((0, 2), np.float32)
    d = np.sqrt((e ** 2).sum(1)) if len(e) else np.zeros(0)
    boss = (o.enemies[:, 5] < 0) if len(o.enemies) else np.zeros(0, bool)
    # Directions (of the 8 moves) with an enemy within 0.35 half-heights in a 45-degree cone: "boxed in" measure.
    blocked = 0
    close = e[d < 0.35]
    if len(close):
        ang = np.arctan2(close[:, 1], close[:, 0])
        for k in range(8):
            diff = np.abs((ang - k * np.pi / 4 + np.pi) % (2 * np.pi) - np.pi)
            blocked += bool((diff < np.pi / 8 + 1e-6).any())
    p = o.pickups
    gx = p[p[:, 2].astype(int) == GEM, :2] / s if len(p) else np.zeros((0, 2))
    gd = np.sqrt((gx ** 2).sum(1)) if len(gx) else np.zeros(0)
    rx = p[p[:, 2].astype(int) == ROAST, :2] / s if len(p) else np.zeros((0, 2))
    mv = DIRS[act]
    toward_gem = float(mv @ (gx[gd.argmin()] / max(gd.min(), 1e-6))) if len(gx) and act else 0.0
    away = 0.0
    if len(e) and act:
        w = 1.0 / np.maximum(d, 0.05) ** 2
        c = (e * w[:, None]).sum(0); c /= max(np.linalg.norm(c), 1e-6)  # danger-weighted direction of enemies
        away = float(-(mv @ c))
    return [float(h[H_T]), float(h[H_HP] / max(h[H_MAXHP], 1)), float(h[H_LEVEL]), float(h[H_KILLS]),
            int((d < 0.25).sum()), int((d < 0.5).sum()), int((d < 1.0).sum()), len(d), float(d.min()) if len(d) else 9.0,
            int((boss & (d < 1.0)).sum()), blocked, int((gd < 0.5).sum()), int((gd < 1.0).sum()), act, toward_gem, away,
            int((np.sqrt((rx ** 2).sum(1)) < 1.0).sum()) if len(rx) else 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy")
    ap.add_argument("--games", type=int, default=4)
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--base-port", type=int, default=22500)
    ap.add_argument("--tag", default="dth")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = os.path.expanduser(a.out); os.makedirs(out, exist_ok=True)
    model, enc = None, encoder(3)
    if a.policy:
        import torch
        from sb3_contrib import MaskablePPO
        torch.set_num_threads(1)
        model = MaskablePPO.load(os.path.expanduser(a.policy), device="cpu")
    games = [Game(f"{a.tag}{i}", a.base_port + i, 6, {"VSRL_LEVELUP": "agent", "VSRL_UNLOCK": "base"}) for i in range(a.games)]
    teachers = [Teacher(danger=1.0, orbit=0.3, sigma=0.10) for _ in games]
    rows = [[] for _ in games]
    sel = selectors.DefaultSelector()
    for i, g in enumerate(games):
        sel.register(g.sock, selectors.EVENT_READ, i)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    n_ep, t_end = 0, time.time() + a.minutes * 60
    try:
        while time.time() < t_end:
            for key, _ in sel.select(timeout=1.0):
                i = key.data
                g = games[i]
                o = g.recv()
                if o.done:
                    if rows[i]:
                        np.savez(os.path.join(out, f"{a.tag}-{i}-{n_ep}.npz"), x=np.array(rows[i], np.float32), cols=COLS,
                                 t=o.hdr[H_T], level=o.hdr[H_LEVEL], kills=o.hdr[H_KILLS])
                        n_ep += 1
                    rows[i] = []
                    teachers[i].reset()
                    g.send(RESET)
                    continue
                if model is not None:
                    act = int(model.predict(enc(o), action_masks=action_mask(o), deterministic=False)[0])
                else:
                    act = teachers[i].levelup(o) if o.kind == 1 else teachers[i].act(o)
                if o.kind == 1:
                    g.send(CHOOSE, (act, 0))
                else:
                    g.send(STEP, DIRS[act])
                    rows[i].append(features(o, act))
    except KeyboardInterrupt:
        pass
    finally:
        for g in games:
            g.kill()
    print(f"{n_ep} episodes saved to {out}")


if __name__ == "__main__":
    main()
