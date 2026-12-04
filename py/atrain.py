"""Asynchronous MaskablePPO: same algorithm and policy as train2.py, but game copies never wait for
each other. Each copy gets its action as soon as its own observation arrives (batched with whatever
else is ready); the only synchronisation is the end of a rollout (n_steps per copy). Acting uses a
CPU copy of the policy; the PPO update runs on the GPU and the weights are copied back afterwards.

    .venv/bin/python -u atrain.py --name run4 --steps 30_000_000 [--init ~/vsrl/train/bc1/bc.zip]
    kill $(cat ~/vsrl/train/run4/pid)                 # stop cleanly (saves interrupted.zip)
"""
import argparse
import copy
import glob
import json
import os
import pickle
import signal
import time

import numpy as np
import torch as th
from gymnasium import spaces
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.vec_env import VecEnv

from apool import AsyncPool
from train2 import VSStats
from vsenv2 import N_ACTIONS, N_ACTIONS_PICK, OBS_DIM, RewardCfg


class PoolShell(VecEnv):
    """Gives SB3 the VecEnv it expects (spaces, num_envs, reset); stepping happens in collect_rollouts."""

    def __init__(self, pool: AsyncPool):
        self.pool = pool
        super().__init__(pool.n, spaces.Box(-np.inf, np.inf, shape=(pool.dim,), dtype=np.float32), spaces.Discrete(pool.n_actions))
        self.stats = pool.stats

    def reset(self):
        return self.pool.start()

    def step_async(self, actions):
        raise NotImplementedError("AsyncMaskablePPO steps the pool directly")

    def step_wait(self):
        raise NotImplementedError

    def close(self):
        self.pool.close()

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name, None)] * self.num_envs

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        if method_name == "action_masks":
            return list(self.pool.cur_mask.copy())
        return [None] * self.num_envs

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs

    def seed(self, seed=None):
        return [None] * self.num_envs

    def get_images(self):
        return [None] * self.num_envs


class NumpyActor:
    """The acting policy in plain numpy: the same maths as MaskableActorCriticPolicy (two 256-unit ReLU MLPs,
    masked categorical, actions masked to -1e8), without torch's per-call overhead, which took ~35% of the
    rollout loop when acting on 1-3 observations at a time. Sampling uses the Gumbel-max trick."""

    def __init__(self, policy, seed=None):
        self.rng = np.random.default_rng(seed)
        self.load(policy)

    def load(self, policy):
        sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in policy.state_dict().items()}
        p0, v0 = sd["mlp_extractor.policy_net.0.weight"], sd["mlp_extractor.value_net.0.weight"]
        self.split = p0.shape[0]
        self.w0 = np.ascontiguousarray(np.concatenate([p0, v0]).T)  # first layers of both nets in one matmul
        self.b0 = np.concatenate([sd["mlp_extractor.policy_net.0.bias"], sd["mlp_extractor.value_net.0.bias"]])
        self.pw1, self.pb1 = np.ascontiguousarray(sd["mlp_extractor.policy_net.2.weight"].T), sd["mlp_extractor.policy_net.2.bias"]
        self.vw1, self.vb1 = np.ascontiguousarray(sd["mlp_extractor.value_net.2.weight"].T), sd["mlp_extractor.value_net.2.bias"]
        self.aw, self.ab = np.ascontiguousarray(sd["action_net.weight"].T), sd["action_net.bias"]
        self.vw, self.vb = np.ascontiguousarray(sd["value_net.weight"].T), sd["value_net.bias"]

    def _layer0(self, obs):
        obs = np.asarray(obs, np.float32)
        # OpenBLAS is slow for 2-7 row matrices (3 rows cost more than 8), so small batches go row by row.
        z = np.stack([o @ self.w0 for o in obs]) if 1 < len(obs) < 8 else obs @ self.w0
        return np.maximum(z + self.b0, 0.0)

    def _value(self, z):
        return (np.maximum(z[:, self.split:] @ self.vw1 + self.vb1, 0.0) @ self.vw + self.vb).ravel()

    def values(self, obs):
        return self._value(self._layer0(obs))

    def act(self, obs, masks):
        z = self._layer0(obs)
        logits = np.maximum(z[:, :self.split] @ self.pw1 + self.pb1, 0.0) @ self.aw + self.ab
        logits = np.where(masks, logits, np.float32(-1e8))
        m = logits.max(1, keepdims=True)
        lse = m[:, 0] + np.log(np.exp(logits - m).sum(1))
        a = (logits + self.rng.gumbel(size=logits.shape)).argmax(1)
        return a, self._value(z), logits[np.arange(len(a)), a] - lse


class AsyncMaskablePPO(MaskablePPO):
    def _setup_learn(self, *args, **kwargs):
        out = super()._setup_learn(*args, **kwargs)
        self.act_policy = copy.deepcopy(self.policy).to("cpu")
        self.act_policy.set_training_mode(False)
        self.np_actor = NumpyActor(self.act_policy)
        if not hasattr(self, "ret_rms"):
            self.ret_rms = RunningMeanStd(shape=())
        self._ret = np.zeros(self.env.num_envs)
        self.timing = {"collect_s": 0.0, "train_s": 0.0}
        return out

    def _norm_reward(self, i, r, done):
        # Same scheme as VecNormalize(norm_reward=True): scale by the std of the discounted return.
        self._ret[i] = self._ret[i] * self.gamma + r
        # RunningMeanStd.update for a single value (batch_var 0, count 1), as plain floats.
        rms, x = self.ret_rms, float(self._ret[i])
        tot = rms.count + 1.0
        delta = x - float(rms.mean)
        rms.mean = float(rms.mean) + delta / tot
        rms.var = (float(rms.var) * rms.count + delta * delta * rms.count / tot) / tot
        rms.count = tot
        if done:
            self._ret[i] = 0.0
        return float(np.clip(r / np.sqrt(self.ret_rms.var + 1e-8), -self.rew_clip, self.rew_clip))

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps, use_masking=True):
        t0 = time.time()
        pool: AsyncPool = env.pool
        n = env.num_envs
        rollout_buffer.reset()
        callback.on_rollout_start()
        t = np.zeros(n, np.int64)          # steps collected per slot this rollout
        pending = np.full(n, -1, np.int64)  # buffer row awaiting its outcome, per slot
        last_done = np.zeros(n, bool)
        rb = rollout_buffer
        while (t < n_rollout_steps).any() or (pending >= 0).any():
            ready = pool.ready_slots(limit_mask=(t < n_rollout_steps) & (pending < 0))
            if len(ready):
                obs = pool.cur_obs[ready]
                masks = pool.cur_mask[ready]
                acts, vals, lps = self.np_actor.act(obs, masks)
                for k, i in enumerate(ready):
                    row = t[i]
                    rb.observations[row, i] = obs[k]
                    rb.actions[row, i] = acts[k]
                    rb.values[row, i] = vals[k]
                    rb.log_probs[row, i] = lps[k]
                    rb.action_masks[row, i] = masks[k]
                    rb.episode_starts[row, i] = pool.episode_start[i]
                    pending[i] = row
                    pool.send(i, acts[k])
            for tr in pool.poll(timeout=0 if len(ready) else 0.05):
                i = tr.slot
                row = pending[i]
                if row < 0:
                    continue
                r = tr.reward
                if tr.done and tr.truncated and tr.terminal_obs is not None:
                    r += self.gamma * float(self.np_actor.values(tr.terminal_obs[None])[0])
                rb.rewards[row, i] = self._norm_reward(i, r, tr.done)
                pending[i] = -1
                t[i] += 1
                last_done[i] = tr.done
                self.num_timesteps += 1
                infos = [tr.info] if tr.info else [{}]
                callback.update_locals({"infos": infos, "dones": np.array([tr.done])})
                if not callback.on_step():
                    return False
                self._update_info_buffer(infos, np.array([tr.done]))
        # Bootstrap from each slot's next observation (ignored where the last step ended an episode).
        last_values = self.np_actor.values(pool.cur_obs)
        last_values = np.where(last_done, 0.0, last_values)
        rb.pos, rb.full = n_rollout_steps, True
        rb.compute_returns_and_advantage(last_values=th.as_tensor(last_values), dones=last_done)
        self._last_obs = pool.cur_obs.copy()
        self._last_episode_starts = last_done.copy()
        self.timing["collect_s"] += time.time() - t0
        callback.update_locals(locals())
        callback.on_rollout_end()
        return True

    rew_clip = 10.0  # cap on a normalised step reward (VecNormalize's default); raise it for big death penalties
    actor_freeze = 0  # PPO updates during which only the value network learns (after --init from BC)
    # Teacher anchor (--bc-data): after each PPO update, bc_steps minibatches of behaviour cloning on the
    # teacher data, weighted bc_coef * (1 - steps / bc_decay), so PPO fine-tunes instead of overwriting.
    bc_data = None
    bc_coef, bc_decay, bc_steps, bc_batch = 0.0, 1, 0, 1024

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["bc_data", "np_actor"]

    def _bc_anchor(self):
        coef = self.bc_coef * max(0.0, 1.0 - self.num_timesteps / self.bc_decay)
        self.logger.record("bc/coef", coef)
        if self.bc_data is None or coef <= 0.0:
            return
        X, A, M = self.bc_data
        self.policy.set_training_mode(True)
        tot = 0.0
        for _ in range(self.bc_steps):
            idx = th.randint(0, len(A), (self.bc_batch,))
            dist = self.policy.get_distribution(X[idx].float().to(self.device), action_masks=M[idx].numpy())
            nll = -dist.log_prob(A[idx].to(self.device)).mean()
            self.policy.optimizer.zero_grad()
            (coef * nll).backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()
            tot += nll.item()
        self.policy.set_training_mode(False)
        self.logger.record("bc/nll", tot / self.bc_steps)

    def train(self):
        t0 = time.time()
        frozen = self._n_updates < self.actor_freeze * self.n_epochs
        actor = [p for n, p in self.policy.named_parameters() if n.startswith(("mlp_extractor.policy_net", "action_net"))]
        for p in actor:
            p.requires_grad_(not frozen)
        self.logger.record("pool/actor_frozen", float(frozen))
        super().train()
        for p in actor:
            p.requires_grad_(True)
        self._bc_anchor()
        self.act_policy.load_state_dict({k: v.detach().cpu() for k, v in self.policy.state_dict().items()})
        self.np_actor.load(self.act_policy)
        self.timing["train_s"] += time.time() - t0
        tot = sum(self.timing.values())
        self.logger.record("pool/train_frac", self.timing["train_s"] / tot if tot else 0.0)
        self.logger.record("pool/starved_s", self.env.pool.stats["starved_s"])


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
    ap.add_argument("--step", type=float, default=0.0,
                    help="game seconds per frame (VSRL_STEP; 0 = the mod's 1/60). Keep step x frame-skip = 0.1 s per decision")
    ap.add_argument("--mod-encode", action="store_true",
                    help="games send the encoded features (mod >= 0.6, VSRL_OBS=3) instead of raw lists for Python to encode")
    ap.add_argument("--n-steps", type=int, default=256)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.997)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--alive", type=float, default=0.1)
    ap.add_argument("--xp", type=float, default=0.2)
    ap.add_argument("--level-bonus", type=float, default=1.0)
    ap.add_argument("--kill", type=float, default=0.02)
    ap.add_argument("--damage", type=float, default=1.0)
    ap.add_argument("--damage-early", type=float, default=-1.0, help="damage weight before --early-secs of game time (< 0: same as --damage)")
    ap.add_argument("--early-secs", type=float, default=300.0)
    ap.add_argument("--death", type=float, default=5.0)
    ap.add_argument("--chest", type=float, default=2.0, help="reward per treasure chest opened")
    ap.add_argument("--evo", type=float, default=0.0, help="reward per evolved weapon gained")
    ap.add_argument("--rew-clip", type=float, default=10.0, help="cap on each normalised step reward; must exceed death / return std")
    ap.add_argument("--progress", type=float, default=0.0, help="reward per level, paid as the XP bar fills (use with --xp 0 --level-bonus 0)")
    ap.add_argument("--alive-hp", type=float, default=0.0, help="extra alive pay per second x current HP fraction")
    ap.add_argument("--heal", type=float, default=0.0, help="reward per full health bar regained")
    ap.add_argument("--enc", type=int, default=3, help="observation encoder: 2 (run 4) or 3 (+ evolution/chest features)")
    ap.add_argument("--levelup", default="agent", choices=["agent", "evo", "weapons", "first"],
                    help="who picks level-ups: the policy (agent) or the mod (evo = evolution-aware, as the teacher)")
    ap.add_argument("--pick-outputs", action="store_true",
                    help="with --levelup agent: level-up picks get their own policy outputs (a 9-move model is widened with "
                         "zero rows, so it starts out choosing among the offered options uniformly)")
    ap.add_argument("--recycle-every", type=int, default=60)
    ap.add_argument("--unlock", default="base", help="VSRL_UNLOCK for the games: base = classic weapons + evolution passives, '' = fresh save")
    ap.add_argument("--init", help="policy weights to start from (e.g. bc.py output)")
    ap.add_argument("--init-value", action="store_true",
                    help="with --init: also load the value head and return stats (same rewards as the source run)")
    ap.add_argument("--vf-warmup", type=int, default=0, help="with --init: PPO updates that train only the value network before the policy may change")
    ap.add_argument("--bc-data", default="", help="teacher data glob (teacher.py --out) to anchor the policy to during PPO")
    ap.add_argument("--bc-coef", type=float, default=1.0, help="weight of the teacher anchor at the start")
    ap.add_argument("--bc-decay", type=int, default=5_000_000, help="steps over which the anchor fades linearly to 0")
    ap.add_argument("--bc-steps", type=int, default=8, help="behaviour-cloning minibatches (1024) after each PPO update")
    ap.add_argument("--bc-samples", type=int, default=400_000, help="teacher samples kept in memory (float16)")
    ap.add_argument("--resume", help="model .zip to continue from (weights, optimizer, return stats; logs go to this run's dir)")
    ap.add_argument("--set-lr", type=float, help="with --resume: replace the saved learning rate")
    ap.add_argument("--base-port", type=int, default=21010)
    ap.add_argument("--game-dir", default=None)
    ap.add_argument("--device", default="cuda", help="device for the PPO update (acting is always on the CPU)")
    ap.add_argument("--torch-threads", type=int, default=2)
    a = ap.parse_args()

    th.set_num_threads(a.torch_threads)
    out = os.path.expanduser(f"~/vsrl/train/{a.name}")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "pid"), "w") as f:
        f.write(str(os.getpid()))
    with open(os.path.join(out, "run.json"), "w") as f:
        json.dump(dict(vars(a), started=time.time(), trainer="atrain.py", powerups=os.environ.get("VSRL_POWERUPS", ""),
                       beginners_luck=os.environ.get("VSRL_BEGINNERS_LUCK", "6")), f, indent=1)

    extra = {"VSRL_GAME_DIR": os.path.expanduser(a.game_dir)} if a.game_dir else {}
    if a.unlock:
        extra["VSRL_UNLOCK"] = a.unlock
    if a.step:
        extra["VSRL_STEP"] = repr(a.step)
    if a.mod_encode:
        assert a.enc >= 3, "the mod encodes with encoder v3 or v4"
        extra["VSRL_OBS"] = str(a.enc)
    pool = AsyncPool(n_slots=a.slots, spares=a.spares, frame_skip=a.frame_skip, base_port=a.base_port,
                     reward_cfg=RewardCfg(alive_per_sec=a.alive, xp=a.xp, level=a.level_bonus, kill=a.kill, damage=a.damage, damage_early=a.damage_early, early_secs=a.early_secs, death=a.death, chest=a.chest, evo=a.evo,
                                         progress=a.progress, heal=a.heal, alive_hp=a.alive_hp),
                     recycle_every=a.recycle_every, tag=f"{a.name[:12]}-", levelup=a.levelup, extra_env=extra, enc=a.enc,
                     n_actions=N_ACTIONS_PICK if a.pick_outputs else N_ACTIONS)
    env = PoolShell(pool)
    rms_path = os.path.join(out, "ret_rms.pkl")
    try:
        if a.resume:
            model = AsyncMaskablePPO.load(a.resume, env=env, device=a.device)
            model.tensorboard_log = out
            if a.set_lr:
                model.learning_rate = a.set_lr
                model._setup_lr_schedule()
            print(f"resumed {a.resume} at {model.num_timesteps:,} steps, lr {model.learning_rate}", flush=True)
            if os.path.exists(rms_path):
                with open(rms_path, "rb") as f:
                    model.ret_rms = pickle.load(f)
        else:
            model = AsyncMaskablePPO("MlpPolicy", env, n_steps=a.n_steps, batch_size=a.batch, n_epochs=4, learning_rate=a.lr,
                                     gamma=a.gamma, gae_lambda=0.95, ent_coef=a.ent, clip_range=0.2, vf_coef=0.5,
                                     policy_kwargs=dict(net_arch=[256, 256], activation_fn=th.nn.ReLU),
                                     tensorboard_log=out, device=a.device, verbose=1)
            if a.init:
                src = MaskablePPO.load(os.path.expanduser(a.init), device=a.device)
                own = model.policy.state_dict()
                loaded, widened = {}, []
                for k, v in src.policy.state_dict().items():
                    if k not in own or (k.startswith("value_net") and not a.init_value):
                        continue
                    if own[k].shape == v.shape:
                        loaded[k] = v
                    elif v.dim() == 2 and own[k].shape[0] == v.shape[0] and own[k].shape[1] > v.shape[1]:
                        # Wider input (newer encoder appends features): old weights on the old inputs, zeros on the new,
                        # so the network starts out computing exactly what it did.
                        w = th.zeros_like(own[k])
                        w[:, :v.shape[1]] = v
                        loaded[k] = w
                        widened.append(f"{k} {tuple(v.shape)}->{tuple(w.shape)}")
                    elif k.startswith("action_net") and own[k].shape[0] > v.shape[0] and own[k].shape[1:] == v.shape[1:]:
                        # More actions (--pick-outputs): old rows for the old actions, zeros for the new ones, so moves
                        # are unchanged and the new pick outputs start equal (uniform over the offered options).
                        w = th.zeros_like(own[k])
                        w[:v.shape[0]] = v
                        loaded[k] = w
                        widened.append(f"{k} {tuple(v.shape)}->{tuple(w.shape)}")
                own.update(loaded)
                model.policy.load_state_dict(own)
                print(f"initialised {len(loaded)} tensors from {a.init}" + (f"; widened {', '.join(widened)}" if widened else ""), flush=True)
                if a.init_value and getattr(src, "ret_rms", None) is not None:
                    model.ret_rms = src.ret_rms
                    print(f"return stats from {a.init}: var {model.ret_rms.var:.3g}, count {model.ret_rms.count:.3g}", flush=True)
                    if abs(float(src.gamma) - a.gamma) > 1e-12:
                        # The return scale changes with gamma: keep the old stats as a start but let them re-adapt
                        # within ~1M steps instead of being pinned by tens of millions of old samples.
                        model.ret_rms.count = min(float(model.ret_rms.count), 1e5)
                        print(f"gamma {src.gamma} -> {a.gamma}: return stats count capped at {model.ret_rms.count:.3g}", flush=True)
                model.actor_freeze = a.vf_warmup
        if a.bc_data and a.bc_coef > 0:
            files = sorted(glob.glob(os.path.expanduser(a.bc_data)))
            total = sum(len(np.load(f)["act"]) for f in files)
            frac, rng = min(1.0, a.bc_samples / max(total, 1)), np.random.default_rng(0)
            Xs, As, Ms = [], [], []
            for f in files:  # subsample file by file, straight to float16, to keep peak memory low
                z = np.load(f)
                keep = rng.random(len(z["act"])) < frac
                Xs.append(z["obs"][keep].astype(np.float16)); As.append(z["act"][keep]); Ms.append(z["mask"][keep])
            X, A, M = np.concatenate(Xs), np.concatenate(As), np.concatenate(Ms)
            del Xs
            model.bc_data = (th.as_tensor(X), th.as_tensor(A), th.as_tensor(M))
            model.bc_coef, model.bc_decay, model.bc_steps = a.bc_coef, a.bc_decay, a.bc_steps
            print(f"teacher anchor: {len(A)} samples from {len(files)} files, coef {a.bc_coef} fading to 0 by {a.bc_decay:,} steps, "
                  f"{a.bc_steps} minibatches per update", flush=True)
        model.rew_clip = a.rew_clip
        ckpt = CheckpointCallback(save_freq=200_000, save_path=os.path.join(out, "ckpt"), name_prefix="ppo")
        try:
            model.learn(total_timesteps=a.steps, callback=[VSStats(), ckpt], tb_log_name="ppo", reset_num_timesteps=not a.resume)
            model.save(os.path.join(out, "final"))
        except KeyboardInterrupt:
            print("interrupted: saving interrupted.zip", flush=True)
            model.save(os.path.join(out, "interrupted"))
        with open(rms_path, "wb") as f:
            pickle.dump(getattr(model, "ret_rms", None), f)
    finally:
        env.close()


if __name__ == "__main__":
    main()
