"""Watch a trained agent play at normal speed in a window on your desktop.

    .venv/bin/python play.py ~/vsrl/train/run1/final.zip            # 3 runs, then exit
    .venv/bin/python play.py ~/vsrl/train/run1/ckpt/ppo_500000_steps.zip --episodes 1
    .venv/bin/python play.py MODEL --fast                            # headless, full speed, stats only
"""
import argparse
import os
import time

import numpy as np
from stable_baselines3 import PPO

from vsenv import ACTIONS, KILL, QUIT, RESET, STEP, Game, encode, H_T, H_LEVEL, H_KILLS

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--episodes", type=int, default=3)
ap.add_argument("--fast", action="store_true", help="headless at full speed instead of a desktop window")
ap.add_argument("--stochastic", action="store_true", help="sample actions instead of taking the best one")
ap.add_argument("--port", type=int, default=20901)
a = ap.parse_args()

model = PPO.load(os.path.expanduser(a.model), device="cpu")
extra = {} if a.fast else {"VSRL_DESKTOP": "1", "VSRL_MUTE": "0"}
g = Game("watch", a.port, 4, extra)
try:
    results = []
    while len(results) < a.episodes:
        o = g.recv()
        if o.done:
            results.append((o.hdr[H_T], o.hdr[H_LEVEL], o.hdr[H_KILLS]))
            print(f"episode {len(results)}: survived {o.hdr[H_T]:.0f}s, level {o.hdr[H_LEVEL]:.0f}, kills {o.hdr[H_KILLS]:.0f}", flush=True)
            g.send(QUIT if len(results) >= a.episodes else RESET)
            continue
        act, _ = model.predict(encode(o), deterministic=not a.stochastic)
        g.send(STEP, ACTIONS[int(act)])
    t = np.array(results)
    print(f"mean survived {t[:, 0].mean():.0f}s, mean level {t[:, 1].mean():.1f}, mean kills {t[:, 2].mean():.0f}")
    time.sleep(1)
finally:
    g.kill()
