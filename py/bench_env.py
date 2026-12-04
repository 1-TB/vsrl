"""Random-action throughput check for VSVecEnv."""
import argparse, time
import numpy as np
from vsenv import VSVecEnv

ap = argparse.ArgumentParser()
ap.add_argument("--slots", type=int, default=8)
ap.add_argument("--spares", type=int, default=2)
ap.add_argument("--secs", type=float, default=90)
a = ap.parse_args()

env = VSVecEnv(n_slots=a.slots, spares=a.spares, tag="b")
try:
    t0 = time.time()
    obs = env.reset()
    print(f"reset in {time.time() - t0:.1f}s, obs {obs.shape}", flush=True)
    rng = np.random.default_rng(0)
    steps, eps, surv = 0, 0, []
    act = rng.integers(0, 9, a.slots)
    t0 = time.time()
    while time.time() - t0 < a.secs:
        # Sticky random actions (change ~every 8 decisions) so the character actually travels.
        change = rng.random(a.slots) < 0.125
        act = np.where(change, rng.integers(0, 9, a.slots), act)
        obs, rew, done, info = env.step(act)
        steps += a.slots
        for i in np.flatnonzero(done):
            eps += 1
            surv.append(info[i]["vs"]["survived"])
    dt = time.time() - t0
    print(f"{steps} env steps in {dt:.0f}s = {steps / dt:.0f} steps/s ({steps / dt * 4 / 60:.1f}x real time per... total game-s/s)")
    print(f"episodes {eps}, survived mean {np.mean(surv) if surv else 0:.0f}s, max {max(surv) if surv else 0:.0f}s")
    print("pool stats", env.stats)
    print("obs sample min/max", float(obs.min()), float(obs.max()), "nonzero", int((obs != 0).sum(1).mean()))
finally:
    env.close()
