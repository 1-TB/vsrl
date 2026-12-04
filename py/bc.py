"""Behaviour cloning: pre-train the policy on recorded human play (record.py) before PPO.

    .venv/bin/python bc.py --out ~/vsrl/train/bc1           # all ~/vsrl/demos/*.bin
    .venv/bin/python train2.py --name run4 --init ~/vsrl/train/bc1/bc.zip

Each record is an observation (format v2) plus the direction the human held. The direction becomes
one of the 9 discrete actions (stay, or the nearest of 8 compass directions). Left-right mirrored
copies of every record are added, since Mad Forest has no handedness. The policy network has the same
shape as train2.py's MaskablePPO policy, so its weights load straight into PPO.
"""
import argparse
import glob
import math
import os
import struct

import numpy as np
import torch
from gymnasium import spaces
from sb3_contrib import MaskablePPO

from vsenv2 import (ACTIONS, BUCKETS, E_FEATS, H_DIRX, H_DONE, K_ENEMIES, K_OPTS, K_PICKUPS, N_ACTIONS, OBS_DIM,
                    OFF_CHEST, OFF_E, OFF_INV, OFF_OPT, OFF_PK, OFF_SECT, PK_FEATS, SECTORS, encoder, obs_dim, parse)


def to_action(mx: float, my: float) -> int:
    if mx * mx + my * my < 0.09:
        return 0
    return 1 + int(round(math.atan2(my, mx) / (math.pi / 4))) % 8


# Mirror x: compass index k (angle k*45deg) maps to (4 - k) mod 8.
MIRROR_ACTION = np.array([0] + [1 + (4 - k) % 8 for k in range(8)])


def mirror(x: np.ndarray) -> np.ndarray:
    """Left-right mirror of an encoded observation (negate every x component, flip sector order)."""
    y = x.copy()  # works for encoder v2 and v3 (v3 only appends x-symmetric features)
    y[..., 2] = -y[..., 2]                                      # lastDirX
    e = y[..., OFF_E:OFF_PK].reshape(*y.shape[:-1], K_ENEMIES, E_FEATS)
    e[..., 0] *= -1; e[..., 2] *= -1                            # dx, vx
    p = y[..., OFF_PK:OFF_CHEST].reshape(*y.shape[:-1], K_PICKUPS, PK_FEATS)
    p[..., 0] *= -1
    y[..., OFF_CHEST] *= -1
    for base in (OFF_SECT, OFF_SECT + SECTORS):                 # sector k (angle) -> mirrored angle
        s = y[..., base:base + SECTORS].copy()
        idx = (SECTORS // 2 - 1 - np.arange(SECTORS)) % SECTORS
        y[..., base:base + SECTORS] = s[..., idx]
    return y


def load_npz(paths, min_survived=0.0):
    """Teacher data (teacher.py --out): obs already encoded, plus action and action mask."""
    X, A, M = [], [], []
    for path in paths:
        z = np.load(path)
        if float(z["survived"]) < min_survived:
            continue
        X.append(z["obs"]); A.append(z["act"]); M.append(z["mask"])
    if not X:
        return np.zeros((0, 1), np.float32), np.zeros(0, np.int64), np.zeros((0, N_ACTIONS), bool)
    return np.concatenate(X), np.concatenate(A), np.concatenate(M)


def load(paths, enc=3):
    encode = encoder(enc)
    X, A = [], []
    for path in paths:
        buf = open(path, "rb").read()
        off = 0
        while off < len(buf):
            try:
                o, off = parse(buf, off)
                mx, my = struct.unpack_from("<2f", buf, off)
                off += 8
            except Exception:
                break
            if o.hdr[H_DONE] > 0.5:
                continue
            X.append(encode(o))
            A.append(to_action(mx, my))
    return np.array(X, np.float32), np.array(A, np.int64)


def make_model(arch=(256, 256), enc=3):
    """A MaskablePPO with train2.py's policy shape, built without an environment."""
    from stable_baselines3.common.env_util import DummyVecEnv
    import gymnasium as gym

    dim = obs_dim(enc)

    class Dummy(gym.Env):
        observation_space = spaces.Box(-np.inf, np.inf, shape=(dim,), dtype=np.float32)
        action_space = spaces.Discrete(N_ACTIONS)

        def reset(self, seed=None, options=None):
            return np.zeros(dim, np.float32), {}

        def step(self, a):
            return np.zeros(dim, np.float32), 0.0, True, False, {}

        def action_masks(self):
            return np.ones(N_ACTIONS, bool)

    return MaskablePPO("MlpPolicy", DummyVecEnv([Dummy]), policy_kwargs=dict(net_arch=list(arch), activation_fn=torch.nn.ReLU), device="cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", default=os.path.expanduser("~/vsrl/demos/*.bin"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--no-mirror", action="store_true", help="don't add mirrored copies of human demos")
    ap.add_argument("--configs", default="", help="teacher data: keep only files from these game indices mod N, e.g. '6,7/8'")
    ap.add_argument("--enc", type=int, default=3, help="must match the run you initialise (train2/atrain --enc)")
    ap.add_argument("--npz", default="", help="teacher data glob, e.g. '~/vsrl/demos/teacher/*.npz' (added to --demos)")
    ap.add_argument("--min-survived", type=float, default=0.0, help="only teacher episodes that survived at least this many seconds")
    a = ap.parse_args()

    paths = sorted(glob.glob(os.path.expanduser(a.demos))) if a.demos else []
    X, A = load(paths, a.enc) if paths else (np.zeros((0, obs_dim(a.enc)), np.float32), np.zeros(0, np.int64))
    if not a.no_mirror and len(X):
        # Human demos only. Teacher data is plentiful, and the mirror is approximate: the encoder's
        # direction sectors truncate toward zero (sector 0 is double-wide, sector 4 empty), so the
        # sector features have no exact left-right permutation.
        X, A = np.concatenate([X, mirror(X)]), np.concatenate([A, MIRROR_ACTION[A]])
    M = np.ones((len(X), N_ACTIONS), bool)
    if a.npz:
        npz = sorted(glob.glob(os.path.expanduser(a.npz)))
        if a.configs:  # file names are <tag>-<time>-<game index>-<episode>.npz; game i ran config i mod N
            keep, n = a.configs.split("/")
            keep = {int(k) for k in keep.split(",")}
            npz = [f for f in npz if int(os.path.basename(f).split("-")[2]) % int(n) in keep]
        Xt_, At_, Mt_ = load_npz(npz, a.min_survived)
        if len(Xt_):
            X, A, M = np.concatenate([X, Xt_]), np.concatenate([A, At_]), np.concatenate([M, Mt_])
        print(f"teacher data: {len(npz)} episodes found, {len(Xt_)} samples kept (min survived {a.min_survived:.0f}s)")
    if not len(X):
        raise SystemExit("no training data")
    print(f"{len(paths)} demo files, {len(X)} samples in all, action histogram {np.bincount(A, minlength=N_ACTIONS).tolist()}")

    rng = np.random.default_rng(0)
    perm = rng.permutation(len(X))
    nval = max(1, len(X) // 10)
    val, tr = perm[:nval], perm[nval:]
    model = make_model(enc=a.enc)
    pol = model.policy
    opt = torch.optim.Adam(pol.parameters(), lr=3e-4)
    Xt, At, Mt = torch.as_tensor(X), torch.as_tensor(A), M
    for ep in range(a.epochs):
        pol.train()
        rng.shuffle(tr)
        tot = 0.0
        for i in range(0, len(tr), 512):
            b = tr[i:i + 512]
            dist = pol.get_distribution(Xt[b], action_masks=Mt[b])
            loss = -dist.log_prob(At[b]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        pol.eval()
        with torch.no_grad():
            dv = pol.get_distribution(Xt[val], action_masks=Mt[val])
            vloss = -dv.log_prob(At[val]).mean().item()
            acc = (dv.distribution.probs.argmax(1) == At[val]).float().mean().item()
        print(f"epoch {ep + 1:2d}: train nll {tot / len(tr):.3f}  val nll {vloss:.3f}  val acc {acc:.3f}", flush=True)
    os.makedirs(os.path.expanduser(a.out), exist_ok=True)
    model.save(os.path.join(os.path.expanduser(a.out), "bc"))
    print("saved", os.path.join(a.out, "bc.zip"))


if __name__ == "__main__":
    main()
