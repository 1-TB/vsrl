"""dumprun.py <model.zip> <runs> <dump dir> [port]: play <runs> runs in ONE game-dev process with the model (sampled,
as in training: enc 4, mod encoding, agent level-ups with pick outputs), with the diagnostic mod writing the game's
state at each run start to <dump dir> (VSRL_DATADUMP). Prints each run's survival, level and kills."""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.expanduser("~/vsrl/py"))
from apool import AsyncPool
from vsenv2 import RewardCfg, N_ACTIONS_PICK
from atrain import NumpyActor
from sb3_contrib import MaskablePPO

model_path, n_runs, dump = sys.argv[1], int(sys.argv[2]), os.path.expanduser(sys.argv[3])
port = int(sys.argv[4]) if len(sys.argv) > 4 else 23500
model = MaskablePPO.load(model_path, device="cpu")
actor = NumpyActor(model.policy)
extra = {"VSRL_GAME_DIR": os.path.expanduser("~/vsrl/game-dev"), "VSRL_UNLOCK": "base", "VSRL_OBS": "4", "VSRL_DATADUMP": dump}
pool = AsyncPool(n_slots=1, spares=0, frame_skip=6, base_port=port, reward_cfg=RewardCfg(), recycle_every=10**6,
                 tag="dd-", levelup="agent", extra_env=extra, enc=4, n_actions=N_ACTIONS_PICK)
try:
    pool.start()
    done, t0 = 0, time.time()
    while done < n_runs:
        for i in pool.ready_slots():
            a, _, _ = actor.act(pool.cur_obs[i:i + 1], pool.cur_mask[i:i + 1])
            pool.send(i, int(a[0]))
        for tr in pool.poll(0.5):
            if tr.done or tr.truncated:
                done += 1
                v = tr.info.get("vs", {})
                print(f"run {done}: wall {time.time() - t0:5.0f} s  survived {v.get('survived', 0) / 60:5.1f} min  level {v.get('level', 0):3.0f}  kills {v.get('kills', 0):6.0f}", flush=True)
finally:
    pool.close()
