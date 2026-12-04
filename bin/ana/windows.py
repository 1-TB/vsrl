# windows.py <run> [window_M]: training metrics averaged over fixed step windows.
import glob, os, sys, numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
run, w = sys.argv[1], float(sys.argv[2]) * 1e6 if len(sys.argv) > 2 else 0.5e6
TAGS = ["vs/survived_mean", "vs/level_mean", "vs/kills_mean", "rollout/ep_rew_mean", "train/entropy_loss", "vs/survived_max100", "pool/steps_per_s"]
S = {}
for d in sorted(glob.glob(os.path.expanduser(f"~/vsrl/train/{run}/ppo_*")), key=os.path.getmtime):
    ea = EventAccumulator(d, size_guidance={"scalars": 0}); ea.Reload()
    for tag in TAGS:
        if tag in ea.Tags()["scalars"]:
            for e in ea.Scalars(tag): S.setdefault(tag, {})[e.step] = e.value
steps = sorted(S["vs/survived_mean"])
print(f"{run}: {steps[-1] / 1e6:.2f}M steps")
print("  window        survived  level  kills  reward  entropy  best/100  dec/s")
for lo in np.arange(0, steps[-1] + 1, w):
    sel = [s for s in steps if lo <= s < lo + w]
    if not sel: continue
    def f(t):
        v = [S[t][s] for s in sel if s in S.get(t, {})]
        return np.mean(v) if v else float("nan")
    sv = f("vs/survived_mean")
    print(f"  {lo / 1e6:4.1f}-{(lo + w) / 1e6:4.1f}M  {int(sv) // 60}:{int(sv) % 60:02d}     {f('vs/level_mean'):.2f}   {f('vs/kills_mean'):4.0f}   {f('rollout/ep_rew_mean'):5.1f}   {-f('train/entropy_loss'):.3f}   {f('vs/survived_max100'):5.0f}   {f('pool/steps_per_s'):5.0f}")
