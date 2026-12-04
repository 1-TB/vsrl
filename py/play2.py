"""Watch a run 4+ agent (observation v2, MaskablePPO, agent-chosen level-ups) play at normal speed.

    .venv/bin/python play2.py ~/vsrl/train/run4/ckpt/ppo_2000000_steps.zip       # window on your desktop
    .venv/bin/python play2.py MODEL --fast --episodes 10                          # headless, full speed, stats

For run 1-3 models use play.py.
"""
import argparse
import json
import os
import time

import numpy as np
from sb3_contrib import MaskablePPO

from vsenv2 import ACTIONS, CHOOSE, H_KILLS, H_LEVEL, H_T, QUIT, RESET, STEP, Game, action_mask, encoder

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--episodes", type=int, default=3)
ap.add_argument("--fast", action="store_true", help="headless at full speed instead of a desktop window")
ap.add_argument("--stochastic", action="store_true", help="sample actions instead of taking the most likely one")
ap.add_argument("--port", type=int, default=20900)
a = ap.parse_args()

path = os.path.expanduser(a.model)
run_json = os.path.join(os.path.dirname(path).removesuffix("/ckpt"), "run.json")
cfg = json.load(open(run_json)) if os.path.exists(run_json) else {}
frame_skip, levelup = cfg.get("frame_skip", 6), cfg.get("levelup", "agent")
encode = encoder(cfg.get("enc", 2))  # run 4 predates the "enc" setting and uses encoder v2
model = MaskablePPO.load(path, device="cpu")
extra = {"VSRL_LEVELUP": levelup}
if not a.fast:
    extra.update(VSRL_DESKTOP="1", VSRL_MUTE="0", VSRL_STEP=str(1 / 60), VSRL_FPS_CAP="60")
g = Game("watch2", a.port, frame_skip, extra)
try:
    results = []
    while len(results) < a.episodes:
        o = g.recv()
        if o.done:
            results.append((o.hdr[H_T], o.hdr[H_LEVEL], o.hdr[H_KILLS]))
            print(f"episode {len(results)}: survived {int(o.hdr[H_T]) // 60}:{int(o.hdr[H_T]) % 60:02d}, level {o.hdr[H_LEVEL]:.0f}, kills {o.hdr[H_KILLS]:.0f}", flush=True)
            g.send(QUIT if len(results) >= a.episodes else RESET)
            continue
        act, _ = model.predict(encode(o), action_masks=action_mask(o), deterministic=not a.stochastic)
        if o.kind == 1:
            g.send(CHOOSE, (int(act), 0))
        else:
            g.send(STEP, ACTIONS[int(act)])
    r = np.array(results)
    print(f"mean survived {r[:, 0].mean():.0f}s, mean level {r[:, 1].mean():.1f}, mean kills {r[:, 2].mean():.0f}")
    time.sleep(1)
finally:
    g.kill()
