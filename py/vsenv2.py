"""Vampire Survivors VecEnv, observation format v2 (mod >= 0.4, VSRL_OBS=2).

Differences from vsenv (v1, runs 1-3):
  * enemies carry velocities (from position change between observations),
  * the player's inventory (weapons and passive items with levels) is observed,
  * optional agent-chosen level-ups (VSRL_LEVELUP=agent): a level-up is an extra decision step whose
    observation lists the offered options; the same Discrete(9) action picks option 0..n-1 and an
    action mask (sb3-contrib MaskablePPO) restricts it to the offered ones,
  * a kill reward, and frame skip is a parameter (default 6).
Pool mechanics (spares, recycling, crash recovery) are the same as vsenv.
"""
from __future__ import annotations

import math
import os
import selectors
import socket
import struct
import subprocess
import time
from dataclasses import dataclass

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

MAGIC_V1, MAGIC_V2 = 0x4C525356, 0x32525356
MAGIC_V3 = 0x33525356  # "VSR3": header + encoded features (mod >= 0.6, VSRL_OBS=3)
STEP, RESET, QUIT, KILL, CHOOSE = 0, 1, 2, 3, 4
H_T, H_HP, H_MAXHP, H_LEVEL, H_XP, H_KILLS, H_PX, H_PY, H_HALFW, H_HALFH, H_DIRX, H_DIRY, H_DONE, H_FRAME, H_EP, H_KIND = range(16)
H_CHESTS, H_EVOS = 16, 17  # mod >= 0.5 (v2 header of 18): chests opened this run, evolved weapons owned

GEM, TREASURE, ROAST = 6, 8, 12
K_ENEMIES, K_PICKUPS, SECTORS, K_OPTS, BUCKETS = 32, 16, 16, 4, 48
ACTIONS = np.array([[0.0, 0.0]] + [[math.cos(a), math.sin(a)] for a in np.arange(8) * math.pi / 4], dtype=np.float32)
N_ACTIONS = len(ACTIONS)
# Separate level-up outputs (atrain --pick-outputs): the policy gets K_OPTS more actions, PICK0 + k = take option k.
# Moves and picks then never share an output, so a movement habit can't decide the build.
PICK0 = N_ACTIONS
N_ACTIONS_PICK = N_ACTIONS + K_OPTS

# Layout of the encoded vector.
P_FEATS = 8
E_FEATS, PK_FEATS, OPT_FEATS = 5, 5, 5 + 1 + BUCKETS
OFF_E = P_FEATS
OFF_PK = OFF_E + K_ENEMIES * E_FEATS
OFF_CHEST = OFF_PK + K_PICKUPS * PK_FEATS
OFF_SECT = OFF_CHEST + 3
OFF_INV = OFF_SECT + 2 * SECTORS
OFF_OPT = OFF_INV + BUCKETS + 2
OBS_DIM = OFF_OPT + K_OPTS * OPT_FEATS          # encoder v2 (run 4)
OBS_DIM3 = OBS_DIM + K_OPTS + 2                  # encoder v3: + per-option evolution flag, evolved weapons, chests
# Encoder v4 (mod 0.7, VSRL_OBS=4; computed by the mod only, layout in mod Obs4.cs): v3 followed by these blocks.
GX4, GY4 = 15, 9
V4_BLOCKS = [("player+", 20), ("enemy stats", K_ENEMIES * 9), ("enemy sectors+", 3 * SECTORS), ("pickup+", K_PICKUPS * 5),
             ("gem sectors", 2 * SECTORS), ("far gems", 4), ("weapon ready", BUCKETS), ("damage grid", GX4 * GY4),
             ("wall grid", GX4 * GY4), ("wall rays", 16), ("destructibles", 8)]
V4_OFFSETS = {}
_o = OBS_DIM3
for _name, _n in V4_BLOCKS:
    V4_OFFSETS[_name] = (_o, _o + _n)
    _o += _n
OBS_DIM4 = _o                                    # 1369


def obs_dim(enc: int) -> int:
    return OBS_DIM4 if enc >= 4 else OBS_DIM3 if enc >= 3 else OBS_DIM

VS_RUN = os.path.expanduser(os.environ.get("VSRL_VS_RUN", "~/vsrl/bin/vs-run"))  # vs-run-flatpak on Flatpak-Steam hosts


def bucket(type_id: float) -> int:
    """Weapon/passive types hashed into BUCKETS slots; pickup options (>= 100000) share the last one."""
    t = int(type_id)
    return BUCKETS - 1 if t >= 100000 else t % (BUCKETS - 1)


@dataclass
class Obs:
    hdr: np.ndarray       # (16,)
    enemies: np.ndarray   # (n, 6): dx, dy, vx, vy, hpFrac, power (negative = boss)
    pickups: np.ndarray   # (n, 4): dx, dy, itemType, value
    inv: np.ndarray       # (n, 4): weaponType, level, isPassive, maxLevel
    opts: np.ndarray      # (n, 4): type, category, newLevel, 0
    enc: np.ndarray | None = None  # obs v3: the mod's encode3 vector (raw lists are then empty, opts only counted)

    @property
    def done(self) -> bool:
        return self.hdr[H_DONE] > 0.5

    @property
    def kind(self) -> int:
        return int(self.hdr[H_KIND])


_EMPTY6, _EMPTY4 = np.zeros((0, 6), np.float32), np.zeros((0, 4), np.float32)


def parse(buf: bytes, offset: int = 0):
    """Parse one message from a byte buffer (socket or recording). Returns (Obs, new_offset)."""
    magic, h = struct.unpack_from("<2I", buf, offset)
    if magic == MAGIC_V2:
        ne, npk, ninv, nopt = struct.unpack_from("<4I", buf, offset + 8)
        o = offset + 24
        n = h + 6 * ne + 4 * npk + 4 * ninv + 4 * nopt
        v = np.frombuffer(buf, dtype="<f4", count=n, offset=o)
        a = h
        hdr = v[:a].copy(); e = v[a:a + 6 * ne].reshape(ne, 6); a += 6 * ne
        pk = v[a:a + 4 * npk].reshape(npk, 4); a += 4 * npk
        inv = v[a:a + 4 * ninv].reshape(ninv, 4); a += 4 * ninv
        opts = v[a:a + 4 * nopt].reshape(nopt, 4)
        return Obs(hdr, e, pk, inv, opts), o + 4 * n
    if magic == MAGIC_V1:
        ne, npk = struct.unpack_from("<2I", buf, offset + 8)
        o = offset + 16
        n = h + 4 * ne + 4 * npk
        v = np.frombuffer(buf, dtype="<f4", count=n, offset=o)
        e4 = v[h:h + 4 * ne].reshape(ne, 4)
        e = np.zeros((ne, 6), np.float32); e[:, :2] = e4[:, :2]; e[:, 4:] = e4[:, 2:]
        return Obs(v[:h].copy(), e, v[h + 4 * ne:].reshape(npk, 4), np.zeros((0, 4), np.float32), np.zeros((0, 4), np.float32)), o + 4 * n
    raise ValueError(f"bad magic {magic:#x}")


def nearest(xy: np.ndarray, k: int) -> np.ndarray:
    d2 = (xy ** 2).sum(1)
    kk = min(k, len(xy))
    idx = np.argpartition(d2, kk - 1)[:kk] if len(xy) > kk else np.arange(len(xy))
    return idx[np.argsort(d2[idx])]


def encode(o: Obs) -> np.ndarray:
    """Egocentric feature vector; distances in half-view heights, velocities in half-view heights/s.
    Same features as encode_ref (the original, kept for tests) with fewer numpy calls: it runs once per
    decision on the trainer's single thread, so its cost limits training speed. With obs v3 the mod has
    already computed it (mod ObsEncoder.cs, a port of this function and encode3: keep them in step)."""
    if o.enc is not None:
        return o.enc[:OBS_DIM]
    h = o.hdr
    s = max(float(h[H_HALFH]), 1e-3)
    out = np.zeros(OBS_DIM, dtype=np.float32)
    maxhp = max(float(h[H_MAXHP]), 1.0)
    out[0:P_FEATS] = [h[H_HP] / maxhp, h[H_LEVEL] / 50.0, h[H_DIRX], h[H_DIRY], h[H_T] / 1800.0,
                      min(maxhp / 200.0, 2.0), float(o.kind == 1), len(o.opts) / K_OPTS]

    e = o.enemies
    n = len(e)
    if n:
        xy = e[:, :2] / s
        d2 = xy[:, 0] * xy[:, 0] + xy[:, 1] * xy[:, 1]
        k = min(K_ENEMIES, n)
        idx = np.argpartition(d2, k - 1)[:k] if n > k else np.arange(n)
        idx = idx[np.argsort(d2[idx])]
        blk = out[OFF_E:OFF_PK].reshape(K_ENEMIES, E_FEATS)
        blk[:k, :2] = xy[idx]
        blk[:k, 2:4] = np.clip(e[idx, 2:4] / s, -5, 5)
        blk[:k, 4] = 1.0 + (e[idx, 5] < 0)  # 1 enemy, 2 boss, 0 empty
        # Direction sectors (truncating toward zero, as encode_ref) for the near ring (< 0.6) then 0.6-2.0.
        ang = (np.arctan2(xy[:, 1], xy[:, 0]) / (2 * math.pi) * SECTORS).astype(np.int64) % SECTORS
        d = np.sqrt(d2)
        ring = np.where(d < 0.6, 0, np.where(d < 2.0, SECTORS, 2 * SECTORS))
        out[OFF_SECT:OFF_INV] = np.log1p(np.bincount(ang + ring, minlength=3 * SECTORS)[:2 * SECTORS])

    p = o.pickups
    if len(p):
        typ = p[:, 2].astype(np.int64)
        is_chest = typ == TREASURE
        rest = p[~is_chest] if is_chest.any() else p
        m = len(rest)
        if m:
            xy = rest[:, :2] / s
            d2 = xy[:, 0] * xy[:, 0] + xy[:, 1] * xy[:, 1]
            k = min(K_PICKUPS, m)
            idx = np.argpartition(d2, k - 1)[:k] if m > k else np.arange(m)
            idx = idx[np.argsort(d2[idx])]
            t = rest[idx, 2].astype(np.int64)
            blk = out[OFF_PK:OFF_CHEST].reshape(K_PICKUPS, PK_FEATS)
            blk[:k, :2] = xy[idx]
            gem, roast = t == GEM, t == ROAST
            blk[:k, 2] = gem
            blk[:k, 3] = roast
            blk[:k, 4] = ~(gem | roast)
        if is_chest.any():
            xy = p[is_chest, :2] / s
            c = xy[np.argmin((xy ** 2).sum(1))]
            dist = float(np.hypot(*c))
            out[OFF_CHEST:OFF_SECT] = [c[0] / max(dist, 1e-6), c[1] / max(dist, 1e-6), min(dist / 4.0, 1.0)]

    if len(o.inv):
        weapons = passives = 0
        for t, lvl, passive, mx in o.inv.tolist():
            b = OFF_INV + bucket(t)
            v = lvl / max(mx, 1.0)
            if v > out[b]:
                out[b] = v
            if passive < 0.5:
                weapons += 1
            else:
                passives += 1
        out[OFF_INV + BUCKETS] = weapons / 6.0
        out[OFF_INV + BUCKETS + 1] = passives / 6.0

    for j, (t, cat, lvl, _) in enumerate(o.opts[:K_OPTS].tolist()):
        base = OFF_OPT + j * OPT_FEATS
        c = int(cat)
        if 1 <= c <= 5:
            out[base + c - 1] = 1.0
        out[base + 5] = lvl / 8.0
        out[base + 6 + bucket(t)] = 1.0
    return out


def encode_ref(o: Obs) -> np.ndarray:
    """Egocentric feature vector; distances in half-view heights, velocities in half-view heights/s."""
    h = o.hdr
    s = max(float(h[H_HALFH]), 1e-3)
    out = np.zeros(OBS_DIM, dtype=np.float32)
    maxhp = max(float(h[H_MAXHP]), 1.0)
    out[0:P_FEATS] = [h[H_HP] / maxhp, h[H_LEVEL] / 50.0, h[H_DIRX], h[H_DIRY], h[H_T] / 1800.0,
                      min(maxhp / 200.0, 2.0), float(o.kind == 1), len(o.opts) / K_OPTS]

    e = o.enemies
    if len(e):
        xy = e[:, :2] / s
        idx = nearest(xy, K_ENEMIES)
        blk = np.zeros((K_ENEMIES, E_FEATS), np.float32)
        blk[:len(idx), :2] = xy[idx]
        blk[:len(idx), 2:4] = np.clip(e[idx, 2:4] / s, -5, 5)
        blk[:len(idx), 4] = 1.0 + (e[idx, 5] < 0)  # 1 enemy, 2 boss, 0 empty
        out[OFF_E:OFF_PK] = blk.ravel()
        ang = (np.arctan2(xy[:, 1], xy[:, 0]) / (2 * math.pi) * SECTORS).astype(np.int64) % SECTORS
        d = np.sqrt((xy ** 2).sum(1))
        out[OFF_SECT:OFF_SECT + SECTORS] = np.log1p(np.bincount(ang[d < 0.6], minlength=SECTORS))
        out[OFF_SECT + SECTORS:OFF_INV] = np.log1p(np.bincount(ang[(d >= 0.6) & (d < 2.0)], minlength=SECTORS))

    p = o.pickups
    if len(p):
        typ = p[:, 2].astype(np.int64)
        rest = p[typ != TREASURE]
        if len(rest):
            xy = rest[:, :2] / s
            idx = nearest(xy, K_PICKUPS)
            t = rest[idx, 2].astype(np.int64)
            blk = np.zeros((K_PICKUPS, PK_FEATS), np.float32)
            blk[:len(idx), :2] = xy[idx]
            blk[:len(idx), 2] = t == GEM
            blk[:len(idx), 3] = t == ROAST
            blk[:len(idx), 4] = (t != GEM) & (t != ROAST)
            out[OFF_PK:OFF_CHEST] = blk.ravel()
        chests = p[typ == TREASURE]
        if len(chests):
            xy = chests[:, :2] / s
            c = xy[np.argmin((xy ** 2).sum(1))]
            dist = float(np.hypot(*c))
            out[OFF_CHEST:OFF_SECT] = [c[0] / max(dist, 1e-6), c[1] / max(dist, 1e-6), min(dist / 4.0, 1.0)]

    inv = o.inv
    if len(inv):
        for t, lvl, passive, mx in inv:
            out[OFF_INV + bucket(t)] = max(out[OFF_INV + bucket(t)], lvl / max(mx, 1.0))
        out[OFF_INV + BUCKETS] = (inv[:, 2] < 0.5).sum() / 6.0
        out[OFF_INV + BUCKETS + 1] = (inv[:, 2] >= 0.5).sum() / 6.0

    for j, (t, cat, lvl, _) in enumerate(o.opts[:K_OPTS]):
        base = OFF_OPT + j * OPT_FEATS
        c = int(cat)
        if 1 <= c <= 5:
            out[base + c - 1] = 1.0
        out[base + 5] = lvl / 8.0
        out[base + 6 + bucket(t)] = 1.0
    return out


def encode3(o: Obs) -> np.ndarray:
    """v2 features followed by evolution/chest features (appended so the v2 part is unchanged)."""
    if o.enc is not None:
        return o.enc[:OBS_DIM3]
    out = np.zeros(OBS_DIM3, dtype=np.float32)
    out[:OBS_DIM] = encode(o)
    for j, row in enumerate(o.opts[:K_OPTS]):
        out[OBS_DIM + j] = row[3]
    h = o.hdr
    if len(h) > H_EVOS:
        out[OBS_DIM + K_OPTS] = h[H_EVOS] / 6.0
        out[OBS_DIM + K_OPTS + 1] = min(h[H_CHESTS] / 10.0, 2.0)
    return out


def encode4(o: Obs) -> np.ndarray:
    """v4 exists only as the mod's encoding (VSRL_OBS=4)."""
    if o.enc is None or len(o.enc) != OBS_DIM4:
        raise ValueError("encoder v4 needs observations encoded by the mod (VSRL_OBS=4, mod >= 0.7)")
    return o.enc


def encoder(enc: int):
    return encode4 if enc >= 4 else encode3 if enc >= 3 else encode


def action_mask(o: Obs, n_actions: int = N_ACTIONS) -> np.ndarray:
    """n_actions = the policy's action count: N_ACTIONS (picks reuse move outputs 0..n-1) or N_ACTIONS_PICK."""
    m = np.ones(n_actions, dtype=bool)
    if n_actions > N_ACTIONS:
        if o.kind == 1:
            m[:] = False
            m[PICK0:PICK0 + max(1, min(len(o.opts), n_actions - PICK0))] = True
        else:
            m[PICK0:] = False
        return m
    if o.kind == 1:
        m[:] = False
        m[:max(1, min(len(o.opts), N_ACTIONS))] = True
    return m


def option_index(action: int, n_actions: int = N_ACTIONS) -> int:
    """The level-up option an action picks."""
    return int(action) - PICK0 if n_actions > N_ACTIONS else int(action)


@dataclass
class RewardCfg:
    alive_per_sec: float = 0.1
    xp: float = 0.2
    level: float = 1.0
    kill: float = 0.02       # per kill (new in v2)
    damage: float = 1.0      # per full health bar lost
    death: float = 5.0
    chest: float = 2.0       # per treasure chest opened (mod >= 0.5)
    evo: float = 0.0         # per evolved weapon gained (mod >= 0.5; off by default)
    progress: float = 0.0    # per level of progress, paid continuously as the XP bar fills (scale-free alternative to xp + level)
    heal: float = 0.0        # per full health bar regained (chicken, regen); pair with damage so healing undoes the penalty
    alive_hp: float = 0.0    # extra alive pay per second times the current HP fraction: keeping HP high pays for the
                             # rest of the run (every run ends at 0 HP, so a damage penalty alone only rewards later hits)
    damage_early: float = -1.0  # damage weight before early_secs of game time (< 0: use damage). Early hits are small
    early_secs: float = 300.0   # and avoidable, but the HP they take decides the minute 7-8 wave (run21: 0.42 HP at 5:00)


def level_progress(h: np.ndarray) -> float:
    """Level plus the filled fraction of the XP bar, using the game's LevelUpFactory.CalculateXpFactor:
    total XP to reach level L+1 is a(L) * L^2 with a(L) = min(5 + 1.5 * floor(L / 20), 8)."""
    lvl = max(int(round(float(h[H_LEVEL]))), 1)
    a = lambda l: min(5.0 + 1.5 * (l // 20), 8.0)
    need, prev = a(lvl) * lvl * lvl, a(lvl - 1) * (lvl - 1) ** 2
    return lvl + min(max((float(h[H_XP]) - prev) / max(need - prev, 1e-6), 0.0), 1.0)


def reward(prev: np.ndarray, cur: np.ndarray, died: bool, cfg: RewardCfg) -> float:
    dt = max(float(cur[H_T] - prev[H_T]), 0.0)
    dxp = max(float(cur[H_XP] - prev[H_XP]), 0.0)
    dlvl = max(float(cur[H_LEVEL] - prev[H_LEVEL]), 0.0)
    dk = max(float(cur[H_KILLS] - prev[H_KILLS]), 0.0)
    dmg = max(float(prev[H_HP] - cur[H_HP]), 0.0) / max(float(prev[H_MAXHP]), 1.0) if not died else 0.0
    w_dmg = cfg.damage_early if cfg.damage_early >= 0 and float(prev[H_T]) < cfg.early_secs else cfg.damage
    r = cfg.alive_per_sec * dt + cfg.xp * dxp + cfg.level * dlvl + cfg.kill * dk - w_dmg * dmg
    if cfg.alive_hp and not died:
        r += cfg.alive_hp * dt * min(max(float(cur[H_HP]) / max(float(cur[H_MAXHP]), 1.0), 0.0), 1.0)
    if cfg.progress:
        r += cfg.progress * max(level_progress(cur) - level_progress(prev), 0.0)
    if cfg.heal and not died:
        r += cfg.heal * max(float(cur[H_HP] - prev[H_HP]), 0.0) / max(float(cur[H_MAXHP]), 1.0)
    if len(cur) > H_EVOS and len(prev) > H_EVOS:
        r += cfg.chest * max(float(cur[H_CHESTS] - prev[H_CHESTS]), 0.0)
        r += cfg.evo * max(float(cur[H_EVOS] - prev[H_EVOS]), 0.0)
    return r - cfg.death if died else r


class Game:
    """One headless game process and its lockstep socket."""

    ACTIVE, DRAIN, RESETTING, READY = "active", "drain", "resetting", "ready"
    LAUNCHING, STOPPING, QUEUED = "launching", "stopping", "queued"  # used by apool's background (re)launches

    def __init__(self, gid: str, port: int, frame_skip: int, extra_env: dict | None = None, launch: bool = True):
        self.gid, self.port, self.frame_skip = gid, port, frame_skip
        self.extra_env = extra_env or {}
        self.proc = self.sock = None
        self.state, self.pending, self.episodes = self.RESETTING, None, 0
        self.fails, self.next_try, self.deadline = 0, 0.0, 0.0
        if launch:
            self.launch()
        else:
            self.state = self.QUEUED

    def launch(self, tries: int = 3):
        # A game copy can crash while starting (seen once in seven headless starts, in Mono's garbage collector during
        # the mod's start-up patching). Every launch, including restarts in the middle of training, retries a few times
        # before giving up, so one bad start doesn't stop the trainer.
        for k in range(tries):
            try:
                return self._launch_once()
            except RuntimeError as e:
                self.kill()
                if k == tries - 1:
                    raise
                print(f"{e}; relaunching (try {k + 2}/{tries})", flush=True)

    def _launch_once(self):
        self.spawn()
        while not self.try_connect():
            time.sleep(0.1)

    def spawn(self, timeout: float = 60.0):
        """Start the game process without waiting for it; try_connect() finishes the launch."""
        env = dict(os.environ, VSRL_PORT=str(self.port), VSRL_FRAME_SKIP=str(self.frame_skip), VSRL_OBS="2")
        env.update(self.extra_env)  # may override VSRL_OBS (3 = encoded by the mod)
        self.sock = None
        self.proc = subprocess.Popen([VS_RUN, self.gid, "0"], env=env, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL, start_new_session=True)
        self.deadline = time.time() + timeout
        self.state = self.LAUNCHING

    def try_connect(self) -> bool:
        """One attempt to reach a spawned game's port. True once connected (state RESETTING: its first observation
        is the start of a run); False if it isn't listening yet; RuntimeError if it died or ran out of time."""
        try:
            sock = socket.create_connection(("127.0.0.1", self.port), timeout=2)
            if sock.getsockname() == sock.getpeername():
                # TCP self-connect: with nothing listening yet, the kernel can pick the target port
                # itself as the ephemeral source port. Drop it and retry.
                sock.close()
                raise ConnectionRefusedError("self-connect")
        except OSError:
            if time.time() > self.deadline or self.proc.poll() is not None:
                raise RuntimeError(f"game {self.gid} did not open port {self.port}")
            return False
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(120)
        self.sock = sock
        self.state, self.pending, self.episodes = self.RESETTING, None, 0
        return True

    def stop(self):
        """Ask the game to exit without waiting (apool reaps it); kill() is the blocking version."""
        try:
            if self.sock:
                self.sock.close()
        except OSError:
            pass
        self.sock = None
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, 15)
            except OSError:
                pass
        self.deadline = time.time() + 20
        self.state = self.STOPPING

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
        head = self._recv_exact(8)
        magic, h = struct.unpack("<2I", head)
        if magic == MAGIC_V3:
            d, nopt = struct.unpack("<2I", self._recv_exact(8))
            v = np.frombuffer(self._recv_exact(4 * (h + d)), dtype="<f4")
            return Obs(v[:h], _EMPTY6, _EMPTY4, _EMPTY4, np.zeros((nopt, 4), np.float32), v[h:])
        if magic == MAGIC_V2:
            counts = self._recv_exact(16)
            ne, npk, ninv, nopt = struct.unpack("<4I", counts)
            body = self._recv_exact(4 * (h + 6 * ne + 4 * npk + 4 * ninv + 4 * nopt))
            return parse(head + counts + body)[0]
        if magic == MAGIC_V1:
            counts = self._recv_exact(8)
            ne, npk = struct.unpack("<2I", counts)
            body = self._recv_exact(4 * (h + 4 * ne + 4 * npk))
            return parse(head + counts + body)[0]
        raise ConnectionError(f"game {self.gid}: bad magic {magic:#x}")

    def recv_pair(self) -> Obs:
        """With VSRL_OBS_CHECK=1: the raw v2 message, then the mod-encoded one; returns the raw Obs carrying .enc."""
        raw, e = self.recv(), self.recv()
        assert raw.enc is None and e.enc is not None, "expected a v2 message followed by an encoded one (VSRL_OBS_CHECK=1)"
        raw.enc = e.enc
        return raw

    def send(self, cmd: int, a=(0.0, 0.0)):
        self.sock.sendall(struct.pack("<Iff", cmd, float(a[0]), float(a[1])))


class VSVecEnv2(VecEnv):
    def __init__(self, n_slots: int = 14, spares: int = 4, frame_skip: int = 6, base_port: int = 47810,
                 max_episode_secs: float = 1800.0, reward_cfg: RewardCfg | None = None, recycle_every: int = 60,
                 tag: str = "w", levelup: str = "agent", extra_env: dict | None = None, enc: int = 3):
        self.frame_skip, self.max_episode_secs = frame_skip, max_episode_secs
        self.enc_fn, self.dim = encoder(enc), obs_dim(enc)
        self.rcfg = reward_cfg or RewardCfg()
        self.recycle_every = recycle_every
        super().__init__(n_slots, spaces.Box(-np.inf, np.inf, shape=(self.dim,), dtype=np.float32), spaces.Discrete(N_ACTIONS))
        env = dict(extra_env or {}, VSRL_LEVELUP=levelup)
        self.games = [Game(f"{tag}{i}", base_port + i, frame_skip, env) for i in range(n_slots + spares)]
        self.slots: list[Game | None] = [None] * n_slots
        self.prev_hdr = [None] * n_slots
        self.kind = np.zeros(n_slots, dtype=np.int64)
        self.masks = np.ones((n_slots, N_ACTIONS), dtype=bool)
        self.ep_ret = np.zeros(n_slots)
        self.ep_len = np.zeros(n_slots, dtype=np.int64)
        self.ep_levelup_picks = [[] for _ in range(n_slots)]
        self.sel = selectors.DefaultSelector()
        self.stats = {"restarts": 0, "spare_waits": 0, "spare_wait_s": 0.0, "game_ms": 0.0, "encode_ms": 0.0, "trainer_ms": 0.0}
        self._t_sent = self._t_ret = None
        self._enc = 0.0

    # ---- pool management (as vsenv) ----
    def _answer_background(self, g: Game, o: Obs):
        if o.kind == 1:
            g.send(CHOOSE, (0, 0))  # a game not in a slot never decides anything that matters
        elif g.state == Game.DRAIN:
            if o.done:
                self._after_episode(g)
            else:
                g.send(STEP)
        elif g.state == Game.RESETTING:
            if o.done:
                self._after_episode(g)
            else:
                g.pending, g.state = o, Game.READY

    def _advance_background(self, block: bool):
        while True:
            busy = [g for g in self.games if g.state in (Game.DRAIN, Game.RESETTING)]
            for g in busy:
                self.sel.register(g.sock, selectors.EVENT_READ, g)
            try:
                if block and any(g.state == Game.READY for g in self.games):
                    block = False
                events = self.sel.select(timeout=None if block and busy else 0)
            finally:
                for g in busy:
                    self.sel.unregister(g.sock)
            if not events:
                return
            for key, _ in events:
                g = key.data
                try:
                    self._answer_background(g, g.recv())
                except (ConnectionError, OSError, socket.timeout):
                    self.stats["restarts"] += 1
                    g.restart()
            if not block:
                return

    def _after_episode(self, g: Game):
        g.episodes += 1
        if self.recycle_every and g.episodes >= self.recycle_every:
            try:
                g.send(QUIT)
            except OSError:
                pass
            g.restart()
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
        self.ep_ret[i], self.ep_len[i] = 0.0, 0
        self.ep_levelup_picks[i] = []
        self.kind[i], self.masks[i] = o.kind, action_mask(o)
        return self.enc_fn(o)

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
            self._ema("trainer_ms", 1000 * (now - self._t_ret))
        self._t_sent = now
        for i, g in enumerate(self.slots):
            a = int(actions[i])
            if self.kind[i] == 1:
                self.ep_levelup_picks[i].append(a)
                g.send(CHOOSE, (a, 0))
            else:
                g.send(STEP, ACTIONS[a])

    def step_wait(self):
        obs = np.zeros((self.num_envs, self.dim), dtype=np.float32)
        rews = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        infos = [{} for _ in range(self.num_envs)]
        for i, g in enumerate(self.slots):
            try:
                o = g.recv()
            except (ConnectionError, OSError, socket.timeout):
                self.stats["restarts"] += 1
                g.restart()
                infos[i] = {"TimeLimit.truncated": True, "terminal_observation": np.zeros(self.dim, np.float32), "game_crash": True}
                dones[i] = True
                obs[i] = self._start_slot(i)
                continue
            self.ep_len[i] += 1
            if o.kind == 1:  # level-up decision: the game is paused, nothing has happened yet
                self.kind[i], self.masks[i] = 1, action_mask(o)
                te = time.perf_counter(); obs[i] = self.enc_fn(o); self._enc += time.perf_counter() - te
                continue
            died = o.done
            r = reward(self.prev_hdr[i], o.hdr, died, self.rcfg)
            self.ep_ret[i] += r
            rews[i] = r
            truncated = (not died) and o.hdr[H_T] >= self.max_episode_secs
            if died or truncated:
                last = self.prev_hdr[i] if died else o.hdr
                infos[i] = {
                    "terminal_observation": self.enc_fn(o),
                    "TimeLimit.truncated": truncated,
                    "episode": {"r": float(self.ep_ret[i]), "l": int(self.ep_len[i]), "t": time.time()},
                    "vs": {"survived": float(last[H_T]), "level": float(last[H_LEVEL]), "kills": float(last[H_KILLS]),
                           "xp": float(last[H_XP]), "died": bool(died), "levelup_picks": list(self.ep_levelup_picks[i])},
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
                self.kind[i], self.masks[i] = 0, action_mask(o)
                te = time.perf_counter(); obs[i] = self.enc_fn(o); self._enc += time.perf_counter() - te
        now = time.perf_counter()
        if self._t_sent is not None:
            self._ema("encode_ms", 1000 * self._enc)
            self._ema("game_ms", 1000 * (now - self._t_sent - self._enc))
        self._enc, self._t_ret = 0.0, now
        return obs, rews, dones, infos

    def action_masks(self) -> np.ndarray:
        return self.masks.copy()

    def close(self):
        for g in self.games:
            try:
                g.send(QUIT)
            except Exception:
                pass
        time.sleep(1.0)
        for g in self.games:
            g.kill()

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name, None)] * self.num_envs

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        if method_name == "action_masks":
            return list(self.masks.copy())
        return [None] * self.num_envs

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs

    def seed(self, seed=None):
        return [None] * self.num_envs

    def get_images(self):
        return [None] * self.num_envs
