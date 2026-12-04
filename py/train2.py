"""MaskablePPO on Vampire Survivors with observation v2 (enemy velocities, inventory) and, by default,
agent-chosen level-ups. Successor to train.py (runs 1-3).

    .venv/bin/python -u train2.py --name run4 --steps 30_000_000 [--init ~/vsrl/train/bc1/bc.zip]
    kill $(cat ~/vsrl/train/run4/pid)                 # stop cleanly (saves interrupted.zip)

Outputs go to ~/vsrl/train/<name>/ like train.py, so the dashboard shows it too.
"""
import argparse
import json
import os
import signal
import time
from collections import Counter, deque

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import VecNormalize

from vsenv2 import RewardCfg, VSVecEnv2


class VSStats(BaseCallback):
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
            picks = Counter(p for e in self.buf for p in e.get("levelup_picks", []))
            n = sum(picks.values())
            self.logger.record("vs/levelups_per_run", n / len(self.buf))
            for k in range(4):
                self.logger.record(f"vs/levelup_pick{k}_frac", picks.get(k, 0) / n if n else 0.0)
        self.logger.record("vs/survived_best", self.best)
        venv = self.training_env.venv if hasattr(self.training_env, "venv") else self.training_env
        for k, v in venv.stats.items():
            self.logger.record(f"pool/{k}", v)
        self.logger.record("pool/steps_per_s", self.num_timesteps / max(time.time() - self.t0, 1e-6))


def _sigterm(signum, frame):
    raise KeyboardInterrupt


def main():
    signal.signal(signal.SIGTERM, _sigterm)
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=time.strftime("run-%Y%m%d-%H%M%S"))
    ap.add_argument("--steps", type=int, default=30_000_000)
    ap.add_argument("--slots", type=int, default=14)
    ap.add_argument("--spares", type=int, default=4)
    ap.add_argument("--frame-skip", type=int, default=6)
    ap.add_argument("--n-steps", type=int, default=256)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.997, help="0.997 at 10 decisions/s ~ the 33 s horizon of runs 2-3")
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--alive", type=float, default=0.1)
    ap.add_argument("--xp", type=float, default=0.2)
    ap.add_argument("--level-bonus", type=float, default=1.0)
    ap.add_argument("--kill", type=float, default=0.02)
    ap.add_argument("--damage", type=float, default=1.0)
    ap.add_argument("--death", type=float, default=5.0)
    ap.add_argument("--chest", type=float, default=2.0, help="reward per treasure chest opened")
    ap.add_argument("--evo", type=float, default=0.0, help="reward per evolved weapon gained")
    ap.add_argument("--enc", type=int, default=3, help="observation encoder: 2 (run 4) or 3 (+ evolution/chest features)")
    ap.add_argument("--levelup", default="agent", choices=["agent", "weapons", "first"])
    ap.add_argument("--recycle-every", type=int, default=60)
    ap.add_argument("--unlock", default="base", help="VSRL_UNLOCK for the games: base = classic weapons + evolution passives, '' = fresh save")
    ap.add_argument("--init", help="policy weights to start from (e.g. bc.py output)")
    ap.add_argument("--resume", help="model .zip to continue from (keeps optimizer state)")
    ap.add_argument("--base-port", type=int, default=21010)
    ap.add_argument("--game-dir", default=None, help="game copy to run (default ~/vsrl/game)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--torch-threads", type=int, default=2)
    a = ap.parse_args()

    torch.set_num_threads(a.torch_threads)
    out = os.path.expanduser(f"~/vsrl/train/{a.name}")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "pid"), "w") as f:
        f.write(str(os.getpid()))
    with open(os.path.join(out, "run.json"), "w") as f:
        json.dump(dict(vars(a), started=time.time(), trainer="train2.py"), f, indent=1)

    extra = {"VSRL_GAME_DIR": os.path.expanduser(a.game_dir)} if a.game_dir else {}
    if a.unlock:
        extra["VSRL_UNLOCK"] = a.unlock
    env = VSVecEnv2(n_slots=a.slots, spares=a.spares, frame_skip=a.frame_skip, base_port=a.base_port,
                    reward_cfg=RewardCfg(alive_per_sec=a.alive, xp=a.xp, level=a.level_bonus, kill=a.kill, damage=a.damage, death=a.death, chest=a.chest, evo=a.evo),
                    recycle_every=a.recycle_every, tag=f"{a.name[:12]}-", levelup=a.levelup, extra_env=extra, enc=a.enc)
    norm_path = os.path.join(out, "vecnormalize.pkl")
    env = VecNormalize.load(norm_path, env) if a.resume and os.path.exists(norm_path) else \
        VecNormalize(env, norm_obs=False, norm_reward=True, gamma=a.gamma)
    try:
        if a.resume:
            model = MaskablePPO.load(a.resume, env=env, device=a.device)
        else:
            model = MaskablePPO("MlpPolicy", env, n_steps=a.n_steps, batch_size=a.batch, n_epochs=4, learning_rate=a.lr,
                                gamma=a.gamma, gae_lambda=0.95, ent_coef=a.ent, clip_range=0.2, vf_coef=0.5,
                                policy_kwargs=dict(net_arch=[256, 256], activation_fn=torch.nn.ReLU),
                                tensorboard_log=out, device=a.device, verbose=1)
            if a.init:
                src = MaskablePPO.load(os.path.expanduser(a.init), device=a.device)
                # Copy the actor (and shared extractor) from the pre-trained policy; the value head stays fresh.
                own = model.policy.state_dict()
                loaded = {k: v for k, v in src.policy.state_dict().items() if k in own and own[k].shape == v.shape and not k.startswith("value_net")}
                own.update(loaded)
                model.policy.load_state_dict(own)
                print(f"initialised {len(loaded)} tensors from {a.init}", flush=True)
        ckpt = CheckpointCallback(save_freq=max(200_000 // a.slots, 1), save_path=os.path.join(out, "ckpt"),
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
