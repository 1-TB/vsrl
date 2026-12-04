"""Asynchronous game pool: every game copy runs at its own pace.

The synchronous VecEnv (vsenv/vsenv2) makes all slots wait for the slowest game at every step. Here a
slot gets its next action as soon as its own observation arrives, batched with whatever else is
ready, so a slow game never holds up the others. Spares, recycling and crash recovery work as in
vsenv2 (and reuse its Game, encoding, masks and rewards).
"""
from __future__ import annotations

import os
import selectors
import socket
import time

import numpy as np

from vsenv2 import (ACTIONS, CHOOSE, H_KILLS, H_LEVEL, H_T, H_XP, KILL, N_ACTIONS, OBS_DIM, QUIT, RESET, STEP, Game, Obs, encoder, obs_dim,
                    option_index,
                    RewardCfg, action_mask, encode, reward)


class Transition:
    __slots__ = ("slot", "reward", "done", "truncated", "info", "terminal_obs")

    def __init__(self, slot, reward, done, truncated, info, terminal_obs):
        self.slot, self.reward, self.done, self.truncated, self.info, self.terminal_obs = slot, reward, done, truncated, info, terminal_obs


class AsyncPool:
    def __init__(self, n_slots=14, spares=4, frame_skip=6, base_port=48010, reward_cfg: RewardCfg | None = None,
                 recycle_every=60, tag="a", levelup="agent", extra_env=None, max_episode_secs=1800.0, enc=3,
                 n_actions=N_ACTIONS):
        self.n = n_slots
        self.n_actions = n_actions
        self.enc_fn, self.dim = encoder(enc), obs_dim(enc)
        self.rcfg = reward_cfg or RewardCfg()
        self.recycle_every, self.max_episode_secs = recycle_every, max_episode_secs
        env = dict(extra_env or {}, VSRL_LEVELUP=levelup)
        self.games = [Game(f"{tag}{i}", base_port + i, frame_skip, env, launch=False) for i in range(n_slots + spares)]
        self._down = len(self.games)  # games not yet (re)launched; poll() services them while > 0
        self.slot_game: list[Game | None] = [None] * n_slots
        self.cur_obs = np.zeros((n_slots, self.dim), np.float32)
        self.cur_mask = np.ones((n_slots, n_actions), bool)
        self.has_obs = np.zeros(n_slots, bool)       # slot holds an observation it can act on
        self.waiting = np.zeros(n_slots, bool)       # action sent, outcome not back yet
        self.episode_start = np.ones(n_slots, bool)  # current obs is the first of an episode
        self.kind = np.zeros(n_slots, np.int64)
        self.prev_hdr = [None] * n_slots
        self.ep_ret = np.zeros(n_slots)
        self.ep_len = np.zeros(n_slots, np.int64)
        self.picks = [[] for _ in range(n_slots)]
        self.sel = selectors.DefaultSelector()
        self._reg = {}  # fd -> (socket, tag) currently registered with self.sel
        self.stats = {"restarts": 0, "starved_s": 0.0, "steps": 0, "launch_fails": 0}
        self._starved_since = {}
        self._launch_all()

    # ---- launching ----
    # Games start in parallel (at most MAX_LAUNCHING at once) and every relaunch during training (recycling, crash
    # recovery) happens in the background: the trainer never waits for a game to start. A relaunched game becomes a
    # spare once it reaches its first run. Launching the copies one at a time took ~5 s each (1:38 for 21); a blocking
    # relaunch stalled every slot for those ~5 s, ~17 times an hour.
    MAX_LAUNCHING = int(os.environ.get("VSRL_MAX_LAUNCHING", "8"))
    _DOWN = (Game.QUEUED, Game.LAUNCHING, Game.STOPPING)

    def _launch_all(self):
        t0 = time.time()
        try:
            while self._down:
                self._service(startup=True)
                time.sleep(0.05)
        except BaseException:
            for g in self.games:
                g.kill()
            raise
        print(f"launched {len(self.games)} game copies in {time.time() - t0:.0f} s", flush=True)

    def _relaunch(self, g: Game):
        """Stop a game and start it again in the background."""
        g.stop()
        self._down += 1

    def _service(self, startup: bool = False):
        now = time.time()
        launching = 0
        for g in self.games:
            if g.state == Game.STOPPING:
                if g.proc is None or g.proc.poll() is not None:
                    g.state = Game.QUEUED
                elif now > g.deadline:
                    try:
                        os.killpg(g.proc.pid, 9)
                    except OSError:
                        pass
                    g.deadline = now + 10
            elif g.state == Game.LAUNCHING:
                launching += 1
                if now < g.next_try:
                    continue
                g.next_try = now + 0.1
                try:
                    if g.try_connect():
                        g.fails = 0
                        launching -= 1
                except RuntimeError as e:
                    g.fails += 1
                    self.stats["launch_fails"] += 1
                    if startup and g.fails >= 3:
                        raise
                    print(f"{e} (failure {g.fails}); relaunching", flush=True)
                    g.stop()
                    g.next_try = now + (30.0 if g.fails >= 3 else 0.0)
                    launching -= 1
        for g in self.games:
            if g.state == Game.QUEUED and launching < self.MAX_LAUNCHING and now >= g.next_try:
                g.spawn()
                launching += 1
        self._down = sum(g.state in self._DOWN for g in self.games)

    # ---- slot bookkeeping ----
    def _set_obs(self, i, o: Obs, new_episode: bool):
        self.cur_obs[i] = self.enc_fn(o)
        self.cur_mask[i] = action_mask(o, self.n_actions)
        self.kind[i] = o.kind
        self.has_obs[i] = True
        if new_episode:
            self.episode_start[i] = True
            self.prev_hdr[i] = o.hdr
            self.ep_ret[i], self.ep_len[i], self.picks[i] = 0.0, 0, []
        elif o.kind == 0:
            self.prev_hdr[i] = o.hdr

    def _assign(self, i) -> bool:
        ready = [g for g in self.games if g.state == Game.READY]
        if not ready:
            return False
        g = ready[0]
        g.state = Game.ACTIVE
        self.slot_game[i] = g
        o, g.pending = g.pending, None
        self._set_obs(i, o, new_episode=True)
        if i in self._starved_since:
            self.stats["starved_s"] += time.time() - self._starved_since.pop(i)
        return True

    def _after_episode(self, g: Game):
        g.episodes += 1
        if self.recycle_every and g.episodes >= self.recycle_every:
            try:
                g.send(QUIT)
            except OSError:
                pass
            self._relaunch(g)
        else:
            g.send(RESET)
            g.state = Game.RESETTING

    def _background(self, g: Game, o: Obs):
        if o.kind == 1:
            g.send(CHOOSE, (0, 0))
        elif o.done:
            self._after_episode(g)
        elif g.state == Game.DRAIN:
            g.send(STEP)
        elif g.state == Game.RESETTING:
            g.pending, g.state = o, Game.READY

    def start(self):
        """Fill every slot with a game at the first frame of a run (blocks until all are ready)."""
        while not self.has_obs.all():  # poll() hands ready games to empty slots
            self.poll(timeout=0.5)
        self._starved_since.clear()
        self.stats["starved_s"] = 0.0
        return self.cur_obs.copy()

    # ---- acting ----
    def ready_slots(self, limit_mask=None) -> np.ndarray:
        r = self.has_obs & ~self.waiting
        return np.flatnonzero(r if limit_mask is None else r & limit_mask)

    def send(self, i, action: int):
        g = self.slot_game[i]
        if self.kind[i] == 1:
            k = option_index(action, self.n_actions)
            self.picks[i].append(k)
            g.send(CHOOSE, (k, 0))
        else:
            g.send(STEP, ACTIONS[int(action)])
        self.has_obs[i] = False
        self.waiting[i] = True
        self.episode_start[i] = False

    def poll(self, timeout: float | None) -> list[Transition]:
        """Wait up to `timeout` for games to answer; return the slot transitions that completed."""
        if self._down:
            self._service()
        out = []
        want = {}  # fd -> (socket, tag)
        for i in np.flatnonzero(self.waiting):
            sock = self.slot_game[i].sock
            want[sock.fileno()] = (sock, ("slot", int(i)))
        for g in self.games:
            if g.state in (Game.DRAIN, Game.RESETTING):
                want[g.sock.fileno()] = (g.sock, ("bg", g))
        want.pop(-1, None)
        self._sync_selector(want)
        if not want:
            return out
        events = self.sel.select(timeout=timeout)
        for key, _ in events:
            kind, ref = key.data
            if kind == "bg":
                try:
                    self._background(ref, ref.recv())
                except (ConnectionError, OSError, socket.timeout):
                    self.stats["restarts"] += 1
                    self._relaunch(ref)
                continue
            i = ref
            g = self.slot_game[i]
            self.waiting[i] = False
            try:
                o = g.recv()
            except (ConnectionError, OSError, socket.timeout):
                self.stats["restarts"] += 1
                self._relaunch(g)
                self.slot_game[i] = None
                out.append(Transition(i, 0.0, True, True, {"game_crash": True}, np.zeros(self.dim, np.float32)))
                self._refill(i)
                continue
            self.ep_len[i] += 1
            self.stats["steps"] += 1
            if o.kind == 1:  # level-up decision, reached part-way through the last move's frames
                # Pay that move for what its frames did (gem, level progress, hits) and start the pick's reward from
                # here, so a pick is judged only by what follows it.
                r = reward(self.prev_hdr[i], o.hdr, False, self.rcfg) if self.prev_hdr[i] is not None else 0.0
                self.ep_ret[i] += r
                out.append(Transition(i, r, False, False, {}, None))
                self._set_obs(i, o, new_episode=False)
                self.prev_hdr[i] = o.hdr
                continue
            died = o.done
            r = reward(self.prev_hdr[i], o.hdr, died, self.rcfg)
            self.ep_ret[i] += r
            truncated = (not died) and o.hdr[H_T] >= self.max_episode_secs
            if died or truncated:
                last = self.prev_hdr[i] if died else o.hdr
                info = {"episode": {"r": float(self.ep_ret[i]), "l": int(self.ep_len[i]), "t": time.time()},
                        "vs": {"survived": float(last[H_T]), "level": float(last[H_LEVEL]), "kills": float(last[H_KILLS]),
                               "xp": float(last[H_XP]), "died": bool(died), "levelup_picks": list(self.picks[i])}}
                term = self.enc_fn(o)
                if died:
                    self._after_episode(g)
                else:
                    g.send(KILL)
                    g.state = Game.DRAIN
                self.slot_game[i] = None
                out.append(Transition(i, r, True, truncated, info, term))
                self._refill(i)
            else:
                out.append(Transition(i, r, False, False, {}, None))
                self._set_obs(i, o, new_episode=False)
        # Slots left without a game get one as soon as a spare is ready.
        for i in np.flatnonzero(~self.has_obs & ~self.waiting):
            if self.slot_game[i] is None:
                self._refill(i)
        return out

    def _sync_selector(self, want):
        """Keep the selector's registrations equal to `want`, changing only what differs (registering and
        unregistering every socket on every poll cost ~7% of the trainer's main thread). Entries are keyed by
        fd and checked by socket identity, so a restarted game's new socket on a reused fd is re-registered."""
        reg = self._reg
        for fd in list(reg):
            w = want.get(fd)
            if w is None or w[0] is not reg[fd][0]:
                try:
                    self.sel.unregister(fd)
                except (KeyError, ValueError, OSError):
                    pass
                del reg[fd]
        for fd, (sock, tag) in want.items():
            cur = reg.get(fd)
            if cur is None:
                self.sel.register(sock, selectors.EVENT_READ, tag)
                reg[fd] = (sock, tag)
            elif cur[1] != tag:
                self.sel.modify(sock, selectors.EVENT_READ, tag)
                reg[fd] = (sock, tag)

    def _refill(self, i):
        self.has_obs[i] = False
        self.episode_start[i] = True
        if not self._assign(i):
            self._starved_since.setdefault(i, time.time())

    def close(self):
        for g in self.games:
            try:
                g.send(QUIT)
            except Exception:
                pass
        time.sleep(1.0)
        for g in self.games:
            g.kill()
