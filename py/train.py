"""PPO on Vampire Survivors (Antonio, Mad Forest, movement only; level-ups are scripted by the mod).

    .venv/bin/python -u train.py --name run1 --steps 2_000_000
    kill $(cat ~/vsrl/train/run1/pid)                # stop cleanly (saves interrupted.zip)
    .venv/bin/tensorboard --logdir ~/vsrl/train      # http://localhost:6006

Outputs go to ~/vsrl/train/<name>/: TensorBoard logs, checkpoints, VecNormalize stats, final model.
"""
import argparse
import json
import os
import signal
import time
from collections import deque

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import VecNormalize

from vsenv import RewardCfg, VSVecEnv


class VSStats(BaseCallback):
    """Logs game-side episode stats (survival time, level, kills) and pool health."""

    def __init__(self):
        super().__init__()
        self.buf = deque(maxlen=100)
        self.best = 0.0
        self.t0 = time.time()

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            vs = info.get("vs")
            if vs:
                self.buf.append(vs)
                self.best = max(self.best, vs["survived"])
        return True

    def _on_rollout_end(self) -> None:
        if self.buf:
            for k in ("survived", "level", "kills"):
                self.logger.record(f"vs/{k}_mean", float(np.mean([e[k] for e in self.buf])))
            self.logger.record("vs/survived_max100", float(max(e["survived"] for e in self.buf)))
            self.logger.record("vs/died_frac", float(np.mean([e["died"] for e in self.buf])))
        self.logger.record("vs/survived_best", self.best)
        venv = self.training_env.venv if hasattr(self.training_env, "venv") else self.training_env
        for k, v in venv.stats.items():
            self.logger.record(f"pool/{k}", v)
        self.logger.record("pool/steps_per_s", self.num_timesteps / max(time.time() - self.t0, 1e-6))


def _sigterm(signum, frame):
    raise KeyboardInterrupt  # stop like Ctrl-C: save, then close every game


def main():
    signal.signal(signal.SIGTERM, _sigterm)
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=time.strftime("run-%Y%m%d-%H%M%S"))
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--slots", type=int, default=14)
    ap.add_argument("--spares", type=int, default=4)
    ap.add_argument("--recycle-every", type=int, default=60, help="restart a game copy after this many episodes (memory creep)")
    ap.add_argument("--device", default="cpu", help="cpu is faster than cuda for this small MLP")
    ap.add_argument("--torch-threads", type=int, default=2, help="keep PyTorch off the game copies' cores")
    ap.add_argument("--frame-skip", type=int, default=4)
    ap.add_argument("--n-steps", type=int, default=256, help="rollout length per env")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--alive", type=float, default=RewardCfg.alive_per_sec, help="reward per game second alive")
    ap.add_argument("--xp", type=float, default=RewardCfg.xp, help="reward per XP point")
    ap.add_argument("--level-bonus", type=float, default=RewardCfg.level, help="reward per level gained")
    ap.add_argument("--damage", type=float, default=RewardCfg.damage, help="penalty per full health bar lost")
    ap.add_argument("--death", type=float, default=RewardCfg.death, help="penalty for dying")
    ap.add_argument("--resume", help="path to a model .zip to continue from")
    ap.add_argument("--base-port", type=int, default=21410)
    a = ap.parse_args()

    torch.set_num_threads(a.torch_threads)
    out = os.path.expanduser(f"~/vsrl/train/{a.name}")
    os.makedirs(out, exist_ok=True)
    # For the dashboard and for stopping the run: our own PID and the run's settings.
    with open(os.path.join(out, "pid"), "w") as f:
        f.write(str(os.getpid()))
    with open(os.path.join(out, "run.json"), "w") as f:
        json.dump(dict(vars(a), started=time.time()), f, indent=1)
    env = VSVecEnv(n_slots=a.slots, spares=a.spares, frame_skip=a.frame_skip, base_port=a.base_port,
                   reward_cfg=RewardCfg(alive_per_sec=a.alive, xp=a.xp, level=a.level_bonus, damage=a.damage, death=a.death),
                   recycle_every=a.recycle_every, tag=f"{a.name[:12]}-")
    norm_path = os.path.join(out, "vecnormalize.pkl")
    if a.resume and os.path.exists(norm_path):
        env = VecNormalize.load(norm_path, env)
    else:
        env = VecNormalize(env, norm_obs=False, norm_reward=True, gamma=a.gamma)
    try:
        if a.resume:
            model = PPO.load(a.resume, env=env, device=a.device)
        else:
            model = PPO("MlpPolicy", env, n_steps=a.n_steps, batch_size=512, n_epochs=4, learning_rate=a.lr,
                        gamma=a.gamma, gae_lambda=0.95, ent_coef=a.ent, clip_range=0.2, vf_coef=0.5,
                        policy_kwargs=dict(net_arch=[256, 256], activation_fn=torch.nn.ReLU),
                        tensorboard_log=out, device=a.device, verbose=1)
        ckpt = CheckpointCallback(save_freq=max(100_000 // a.slots, 1), save_path=os.path.join(out, "ckpt"),
                                  name_prefix="ppo", save_vecnormalize=True)
        try:
            model.learn(total_timesteps=a.steps, callback=[VSStats(), ckpt], tb_log_name="ppo",
                        reset_num_timesteps=not a.resume)
            model.save(os.path.join(out, "final"))
        except KeyboardInterrupt:
            print("interrupted: saving interrupted.zip", flush=True)
            model.save(os.path.join(out, "interrupted"))
        env.save(norm_path)
    finally:
        env.close()


if __name__ == "__main__":
    main()
