"""Vampire Survivors as a Stable-Baselines3 VecEnv, backed by headless game copies.

Each game copy runs the VsRl mod in bot mode (see ~/vsrl/mod/VsRl/BotLink.cs) and talks a lockstep
protocol over 127.0.0.1. The VecEnv has `n_slots` env slots backed by a pool of `n_slots + spares`
game processes: a game that finishes an episode reloads in the background (about 1.5 s) while a
spare that is already waiting at the first frame of a new run takes over its slot, so one game's
restart never stalls the whole batch.
"""
from __future__ import annotations

import math
import os
import selectors
import socket
import struct
import subprocess
import time
from dataclasses import dataclass, field

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

MAGIC = 0x4C525356
STEP, RESET, QUIT, KILL = 0, 1, 2, 3
H_T, H_HP, H_MAXHP, H_LEVEL, H_XP, H_KILLS, H_PX, H_PY, H_HALFW, H_HALFH, H_DIRX, H_DIRY, H_DONE, H_FRAME, H_EP, H_GOLD = range(16)

GEM, TREASURE, ROAST, VACUUM = 6, 8, 12, 10
K_ENEMIES, K_PICKUPS, SECTORS = 32, 16, 16

# Discrete(9): stay + 8 compass directions (screen x right, y up).
ACTIONS = np.array([[0.0, 0.0]] + [[math.cos(a), math.sin(a)] for a in np.arange(8) * math.pi / 4], dtype=np.float32)

OBS_DIM = 6 + K_ENEMIES * 3 + K_PICKUPS * 5 + 3 + SECTORS * 2

VS_RUN = os.path.expanduser(os.environ.get("VSRL_VS_RUN", "~/vsrl/bin/vs-run"))  # vs-run-flatpak on Flatpak-Steam hosts


@dataclass
class Obs:
    hdr: np.ndarray       # (16,)
    enemies: np.ndarray   # (n, 4): dx, dy, hpFrac, power (negative = boss)
    pickups: np.ndarray   # (n, 4): dx, dy, itemType, value

    @property
    def done(self) -> bool:
        return self.hdr[H_DONE] > 0.5


def encode(o: Obs) -> np.ndarray:
    """Egocentric feature vector. Distances are in units of the half-view height."""
    h = o.hdr
    s = max(float(h[H_HALFH]), 1e-3)
    out = np.zeros(OBS_DIM, dtype=np.float32)
    maxhp = max(float(h[H_MAXHP]), 1.0)
    out[0:6] = [h[H_HP] / maxhp, h[H_LEVEL] / 50.0, h[H_DIRX], h[H_DIRY], h[H_T] / 1800.0, min(maxhp / 200.0, 2.0)]
    i = 6

    e = o.enemies
    if len(e):
        xy = e[:, :2] / s
        d2 = (xy ** 2).sum(1)
        k = min(K_ENEMIES, len(e))
        idx = np.argpartition(d2, k - 1)[:k] if len(e) > k else np.arange(len(e))
        idx = idx[np.argsort(d2[idx])]
        block = np.zeros((K_ENEMIES, 3), dtype=np.float32)
        block[:k, :2] = xy[idx]
        block[:k, 2] = 1.0 + (e[idx, 3] < 0)  # 1 = enemy, 2 = boss; 0 = empty slot
        out[i:i + K_ENEMIES * 3] = block.ravel()
        # Crowd density by direction at two ranges, beyond the nearest K.
        ang = (np.arctan2(xy[:, 1], xy[:, 0]) / (2 * math.pi) * SECTORS).astype(np.int64) % SECTORS
        d = np.sqrt(d2)
        near = np.bincount(ang[d < 0.6], minlength=SECTORS)
        far = np.bincount(ang[(d >= 0.6) & (d < 2.0)], minlength=SECTORS)
        j = 6 + K_ENEMIES * 3 + K_PICKUPS * 5 + 3
        out[j:j + SECTORS] = np.log1p(near)
        out[j + SECTORS:j + 2 * SECTORS] = np.log1p(far)
    i += K_ENEMIES * 3

    p = o.pickups
    if len(p):
        typ = p[:, 2].astype(np.int64)
        rest = p[typ != TREASURE]
        if len(rest):
            xy = rest[:, :2] / s
            d2 = (xy ** 2).sum(1)
            k = min(K_PICKUPS, len(rest))
            idx = np.argpartition(d2, k - 1)[:k] if len(rest) > k else np.arange(len(rest))
            idx = idx[np.argsort(d2[idx])]
            t = rest[idx, 2].astype(np.int64)
            block = np.zeros((K_PICKUPS, 5), dtype=np.float32)
            block[:k, :2] = xy[idx]
            block[:k, 2] = t == GEM
            block[:k, 3] = t == ROAST
            block[:k, 4] = (t != GEM) & (t != ROAST)
            out[i:i + K_PICKUPS * 5] = block.ravel()
        chests = p[typ == TREASURE]
        if len(chests):
            xy = chests[:, :2] / s
            c = xy[np.argmin((xy ** 2).sum(1))]
            dist = float(np.hypot(*c))
            out[i + K_PICKUPS * 5:i + K_PICKUPS * 5 + 3] = [c[0] / max(dist, 1e-6), c[1] / max(dist, 1e-6), min(dist / 4.0, 1.0)]
    return out


@dataclass
class RewardCfg:
    alive_per_sec: float = 0.1
    xp: float = 0.2          # per XP point (run1 used 0.02: too weak, the agent learned to dodge, not to level)
    level: float = 1.0       # per level gained
    damage: float = 1.0      # per full-health-bar lost
    death: float = 5.0


def reward(prev: np.ndarray, cur: np.ndarray, died: bool, cfg: RewardCfg) -> float:
    dt = max(float(cur[H_T] - prev[H_T]), 0.0)
    dxp = max(float(cur[H_XP] - prev[H_XP]), 0.0)
    dlvl = max(float(cur[H_LEVEL] - prev[H_LEVEL]), 0.0)
    dmg = max(float(prev[H_HP] - cur[H_HP]), 0.0) / max(float(prev[H_MAXHP]), 1.0) if not died else 0.0
    r = cfg.alive_per_sec * dt + cfg.xp * dxp + cfg.level * dlvl - cfg.damage * dmg
    if died:
        r -= cfg.death
    return r


class Game:
    """One headless game process and its lockstep socket."""

    ACTIVE, DRAIN, RESETTING, READY = "active", "drain", "resetting", "ready"

    def __init__(self, gid: str, port: int, frame_skip: int, extra_env: dict | None = None):
        self.gid, self.port, self.frame_skip = gid, port, frame_skip
        self.extra_env = extra_env or {}
        self.proc = None
        self.sock = None
        self.state = self.RESETTING
        self.pending: Obs | None = None
        self.episodes = 0
        self.launch()

    def launch(self):
        env = dict(os.environ, VSRL_PORT=str(self.port), VSRL_FRAME_SKIP=str(self.frame_skip), **self.extra_env)
        self.proc = subprocess.Popen([VS_RUN, self.gid, "0"], env=env, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL, start_new_session=True)
        deadline = time.time() + 60
        while True:
            try:
                self.sock = socket.create_connection(("127.0.0.1", self.port), timeout=2)
                if self.sock.getsockname() == self.sock.getpeername():
                    # TCP self-connect: with nothing listening yet, the kernel can pick the target port
                    # itself as the ephemeral source port. Drop it and retry.
                    self.sock.close()
                    raise ConnectionRefusedError("self-connect")
                break
            except OSError:
                if time.time() > deadline or self.proc.poll() is not None:
                    raise RuntimeError(f"game {self.gid} did not open port {self.port}")
                time.sleep(0.1)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.settimeout(120)
        self.state = self.RESETTING  # first obs arrives when the first run starts
        self.pending = None
        self.episodes = 0

    def kill(self):
        try:
            if self.sock:
                self.sock.close()
        except OSError:
            pass
        self.sock = None
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, 15)
                self.proc.wait(timeout=20)
            except Exception:
                try:
                    os.killpg(self.proc.pid, 9)
                except Exception:
                    pass

    def restart(self):
        self.kill()
        self.launch()

    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray(n)
        view = memoryview(buf)
        got = 0
        while got < n:
            r = self.sock.recv_into(view[got:], n - got)
            if r == 0:
                raise ConnectionError(f"game {self.gid} closed the link")
            got += r
        return bytes(buf)

    def recv(self) -> Obs:
        magic, h, ne, npk = struct.unpack("<4I", self._recv_exact(16))
        if magic != MAGIC:
            raise ConnectionError(f"game {self.gid}: bad magic {magic:#x}")
        vals = np.frombuffer(self._recv_exact(4 * (h + 4 * ne + 4 * npk)), dtype="<f4")
        return Obs(vals[:h].copy(), vals[h:h + 4 * ne].reshape(ne, 4), vals[h + 4 * ne:].reshape(npk, 4))

    def send(self, cmd: int, move=(0.0, 0.0)):
        self.sock.sendall(struct.pack("<Iff", cmd, float(move[0]), float(move[1])))


class VSVecEnv(VecEnv):
    def __init__(self, n_slots: int = 8, spares: int = 2, frame_skip: int = 4, base_port: int = 47810,
                 max_episode_secs: float = 1800.0, reward_cfg: RewardCfg | None = None, recycle_every: int = 100,
                 tag: str = "w", extra_env: dict | None = None):
        self.frame_skip = frame_skip
        self.max_episode_secs = max_episode_secs
        self.rcfg = reward_cfg or RewardCfg()
        self.recycle_every = recycle_every
        obs_space = spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32)
        super().__init__(n_slots, obs_space, spaces.Discrete(len(ACTIONS)))
        self.games = [Game(f"{tag}{i}", base_port + i, frame_skip, extra_env) for i in range(n_slots + spares)]
        self.slots: list[Game | None] = [None] * n_slots
        self.prev_hdr = [None] * n_slots
        self.ep_ret = np.zeros(n_slots)
        self.ep_len = np.zeros(n_slots, dtype=np.int64)
        self.actions = None
        self.sel = selectors.DefaultSelector()
        self.stats = {"restarts": 0, "spare_waits": 0, "spare_wait_s": 0.0,
                      "game_ms": 0.0, "encode_ms": 0.0, "trainer_ms": 0.0}  # per batch step, smoothed
        self._t_sent = self._t_ret = None
        self._enc = 0.0

    # ---- pool management ----
    def _advance_background(self, block: bool):
        """Progress DRAIN/RESETTING games. With block=True, wait until at least one is READY."""
        while True:
            busy = [g for g in self.games if g.state in (Game.DRAIN, Game.RESETTING)]
            for g in busy:
                self.sel.register(g.sock, selectors.EVENT_READ, g)
            try:
                if any(g.state == Game.READY for g in self.games) and block:
                    block = False
                events = self.sel.select(timeout=None if block and busy else 0)
            finally:
                for g in busy:
                    self.sel.unregister(g.sock)
            if not events:
                return
            for key, _ in events:
                g: Game = key.data
                try:
                    o = g.recv()
                except (ConnectionError, OSError, socket.timeout):
                    self.stats["restarts"] += 1
                    g.restart()
                    continue
                if g.state == Game.DRAIN:
                    if o.done:
                        self._after_episode(g)
                    else:
                        g.send(STEP)  # still dying; keep stepping with no move
                elif g.state == Game.RESETTING:
                    if o.done:  # stray terminal (e.g. killed during reload); acknowledge it
                        self._after_episode(g)
                    else:
                        g.pending, g.state = o, Game.READY
            if not block:
                return

    def _after_episode(self, g: Game):
        g.episodes += 1
        if self.recycle_every and g.episodes >= self.recycle_every:
            try:
                g.send(QUIT)
            except OSError:
                pass
            g.restart()  # fresh process: keeps memory and in-run state from drifting
        else:
            g.send(RESET)
            g.state = Game.RESETTING

    def _take_ready(self) -> Game:
        self._advance_background(block=False)
        ready = [g for g in self.games if g.state == Game.READY]
        if not ready:
            t0 = time.time()
            self.stats["spare_waits"] += 1
            self._advance_background(block=True)
            self.stats["spare_wait_s"] += time.time() - t0
            ready = [g for g in self.games if g.state == Game.READY]
        g = ready[0]
        g.state = Game.ACTIVE
        return g

    def _start_slot(self, i: int) -> np.ndarray:
        g = self._take_ready()
        self.slots[i] = g
        o, g.pending = g.pending, None
        self.prev_hdr[i] = o.hdr
        self.ep_ret[i] = 0.0
        self.ep_len[i] = 0
        return encode(o)

    # ---- VecEnv API ----
    def reset(self):
        for g in self.slots:
            if g is not None and g.state == Game.ACTIVE:
                g.send(KILL)
                g.state = Game.DRAIN
        self.slots = [None] * self.num_envs
        return np.stack([self._start_slot(i) for i in range(self.num_envs)])

    def _ema(self, k, v, a=0.02):
        self.stats[k] = v if self.stats[k] == 0.0 else (1 - a) * self.stats[k] + a * v

    def step_async(self, actions):
        now = time.perf_counter()
        if self._t_ret is not None:
            self._ema("trainer_ms", 1000 * (now - self._t_ret))  # policy, rollout buffer, callbacks
        self._t_sent = now
        self.actions = np.asarray(actions)
        for i, g in enumerate(self.slots):
            g.send(STEP, ACTIONS[int(self.actions[i])])

    def step_wait(self):
        obs = np.zeros((self.num_envs, OBS_DIM), dtype=np.float32)
        rews = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        infos = [{} for _ in range(self.num_envs)]
        for i, g in enumerate(self.slots):
            try:
                o = g.recv()
            except (ConnectionError, OSError, socket.timeout):
                # Lost a game mid-episode: restart it and end the slot's episode as truncated.
                self.stats["restarts"] += 1
                g.restart()
                infos[i] = {"TimeLimit.truncated": True, "terminal_observation": np.zeros(OBS_DIM, np.float32),
                            "game_crash": True}
                dones[i] = True
                obs[i] = self._start_slot(i)
                continue
            died = o.done
            r = reward(self.prev_hdr[i], o.hdr, died, self.rcfg)
            self.ep_ret[i] += r
            self.ep_len[i] += 1
            rews[i] = r
            truncated = (not died) and o.hdr[H_T] >= self.max_episode_secs
            if died or truncated:
                last = o.hdr if not died else self.prev_hdr[i]
                infos[i] = {
                    "terminal_observation": encode(o),
                    "TimeLimit.truncated": truncated,
                    "episode": {"r": float(self.ep_ret[i]), "l": int(self.ep_len[i]), "t": time.time()},
                    "vs": {"survived": float(last[H_T]), "level": float(last[H_LEVEL]),
                           "kills": float(last[H_KILLS]), "xp": float(last[H_XP]), "died": bool(died)},
                }
                dones[i] = True
                if died:
                    self._after_episode(g)
                else:
                    g.send(KILL)
                    g.state = Game.DRAIN
                obs[i] = self._start_slot(i)
            else:
                self.prev_hdr[i] = o.hdr
                te = time.perf_counter()
                obs[i] = encode(o)
                self._enc += time.perf_counter() - te
        now = time.perf_counter()
        if self._t_sent is not None:
            self._ema("encode_ms", 1000 * self._enc)
            self._ema("game_ms", 1000 * (now - self._t_sent - self._enc))  # waiting on the slowest game
        self._enc = 0.0
        self._t_ret = now
        return obs, rews, dones, infos

    def close(self):
        for g in self.games:
            try:
                g.send(QUIT)
            except Exception:
                pass
        time.sleep(1.0)
        for g in self.games:
            g.kill()

    # Unused parts of the VecEnv interface.
    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name, None)] * self.num_envs

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        return [None] * self.num_envs

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs

    def seed(self, seed=None):
        return [None] * self.num_envs

    def get_images(self):
        return [None] * self.num_envs
