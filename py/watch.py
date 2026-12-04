"""Watch a trained model play one live game in the browser, at a speed you control.

    ~/vsrl/bin/watch-server            (FlowZ; then open http://10.200.20.132:8078)

One extra game copy (id "watch", port 22900) runs at the training settings (640x360, frame skip and level-up mode
from the model's run.json) but draws every frame and keeps its HUD. The agent's decisions are paced to the chosen
speed (1x = real time: one decision per 0.1 s of game time); pausing simply holds the reply, so the game stops
exactly where it is. Frames come from the copy's private sway via grim (in the vsrl-box distrobox) and reach the
page as an MJPEG stream. The page also shows the policy's move probabilities and value estimate for every decision.

The page can also change the game: account upgrades (as in the model's training run, the user's own 27 ranks, or
none) and the stage (VSRL_STAGE; models have only trained on Mad Forest). Either change restarts the game. The watch
game runs from ~/vsrl/game-dev, whose mod reads VSRL_STAGE (the training folder's mod may not).

Controls only affect this watch game. Models must be .zip files under ~/vsrl/train. With no viewer for 60 s the game
pauses; after 9 minutes paused without a viewer it is closed to free memory (the game drops the link at 10 min).
"""
import argparse, glob, json, os, re, shutil, signal, subprocess, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import numpy as np
import torch as th
from sb3_contrib import MaskablePPO

from vsenv2 import (Game, ACTIONS, STEP, RESET, KILL, CHOOSE, H_T, H_HP, H_MAXHP, H_LEVEL, H_KILLS, encoder,
                    action_mask, option_index)

HOME = os.path.expanduser("~")
TRAIN = os.path.realpath(os.path.join(HOME, "vsrl", "train"))  # ~/vsrl is a symlink on FlowZ
WATCH_DIR = os.path.join(HOME, "vsrl", "watch")
XDG = os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
HERE = os.path.dirname(os.path.abspath(__file__))
GID, PORT = "watch", 22900
SPEEDS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 0.0]  # 0 = as fast as possible
# The PowerUp-shop ranks in the user's own save (27 ranks), for upgrades "on".
ACCOUNT_POWERUPS = "POWER:5,MOVESPEED:2,DURATION:1,SPEED:1,REGEN:4,GREED:2,MAGNET:2,COOLDOWN:1,MAXHEALTH:3,LUCK:1,ARMOR:1,AREA:1,AMOUNT:1,GROWTH:2"
UPGRADES = ("trained", "on", "off")  # as in the model's training run (run.json "powerups") / ACCOUNT_POWERUPS / none
# (StageType name, name in the game, group). Training uses Mad Forest only.
STAGES = [("FOREST", "Mad Forest", "Stages"), ("LIBRARY", "Inlaid Library", "Stages"), ("WAREHOUSE", "Dairy Plant", "Stages"),
          ("TOWER", "Gallo Tower", "Stages"), ("CHAPEL", "Cappella Magna", "Stages"),
          ("MOLISE", "Il Molise", "Bonus stages"), ("SINKING", "Moongolow", "Bonus stages"),
          ("GREENACRES", "Green Acres", "Bonus stages"), ("RASH", "Boss Rash", "Bonus stages"),
          ("BONEZONE", "The Bone Zone", "Bonus stages"), ("TOWERBRIDGE", "Tiny Bridge", "Bonus stages"),
          ("BATCOUNTRY", "Bat Country", "Bonus stages"), ("ASTRALSTAIR", "Astral Stair", "Bonus stages"),
          ("WHITEOUT", "Whiteout", "Bonus stages"), ("SPAZIE", "Space 54", "Bonus stages"),
          ("LABORRATORY", "Laborratory", "Bonus stages"), ("CARLOCART", "Carlo Cart", "Bonus stages"),
          ("EX_WESTWOODS", "Westwoods", "Bonus stages"), ("EX_MAZERELLA", "Mazerella", "Bonus stages"),
          ("EX_LYCAEUM", "Lycaeum", "Bonus stages")]
# Left out after a test start on 2026-12-03 (watch/stagetest.py): COOP (the run ends by itself at ~40 s with no enemies),
# MACHINE (Eudaimonia M.: no enemies), STAGEX and DEVILROOM (special non-combat stages).
STAGE_NAMES = {k: n for k, n, _ in STAGES}


def ranks(powerups):
    """Total ranks in a "TYPE:rank,..." string."""
    total = 0
    for part in (powerups or "").split(","):
        try:
            total += int(part.split(":")[1])
        except (IndexError, ValueError):
            pass
    return total

th.set_num_threads(1)


def list_models():
    """Checkpoints worth watching: everything in train/best, named zips in each run, and each run's newest checkpoints."""
    out = glob.glob(os.path.join(TRAIN, "models", "*.zip")) + glob.glob(os.path.join(TRAIN, "best", "*.zip"))
    for run in glob.glob(os.path.join(TRAIN, "run*")):
        out += glob.glob(os.path.join(run, "*.zip"))
        ck = sorted(glob.glob(os.path.join(run, "ckpt", "ppo_*_steps.zip")),
                    key=lambda p: int(re.search(r"ppo_(\d+)_steps", p).group(1)))
        out += ck[-6:]
    out = sorted({os.path.realpath(p) for p in out}, key=os.path.getmtime, reverse=True)
    return [{"path": p, "label": os.path.relpath(p, TRAIN), "mtime": os.path.getmtime(p)} for p in out[:150]]


def run_config(path):
    """Settings of the run a checkpoint came from: a sidecar <model>.json ("settings"), else train/<run>/run.json
    (best/<run>-<x>.zip maps to train/<run>)."""
    try:
        with open(path[:-4] + ".json") as f:
            return json.load(f).get("settings", {})
    except (OSError, ValueError):
        pass
    rel = os.path.relpath(path, TRAIN).split(os.sep)
    run = rel[0] if rel[0] != "best" else re.split(r"[-_]", os.path.basename(path))[0]
    try:
        with open(os.path.join(TRAIN, run, "run.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


class Watcher:
    def __init__(self, game_dir):
        self.game_dir = game_dir
        self.lock = threading.Lock()
        self.model = self.model_path = self.cfg = self.enc = None
        self.want_model = None
        self.speed, self.paused, self.stochastic = 1.0, True, True
        self.upgrades, self.stage = "trained", "FOREST"  # game settings chosen on the page
        self.want_relaunch = False  # set when they change: the driver restarts the game if they differ from `launched`
        self.launched = {}  # the running game's settings: {"powerups", "stage"}
        self.step_once = self.restart = self.stop = False
        self.last_seen = time.time()
        self.paused_since = time.time()
        self.game = self.grabber = None
        self.view = {}  # latest decision, for the page
        self.history = []  # (t, value, hp_frac) for the current episode
        self.episodes = []
        self.message = "Pick a model and press play."
        threading.Thread(target=self._loop, daemon=True, name="driver").start()

    # ---------- game and frames ----------
    def _launch(self):
        cfg = self.cfg
        env = {"VSRL_OBS": str(self.enc), "VSRL_LEVELUP": cfg.get("levelup", "evo"), "VSRL_UNLOCK": cfg.get("unlock") or "base",
               "VSRL_RENDER_EVERY": "1", "VSRL_STRIP": "0", "VSRL_MUTE": "1", "VSRL_GAME_DIR": self.game_dir,
               "VSRL_LOG": os.path.join(WATCH_DIR, "game.jsonl")}
        if cfg.get("step"):
            env["VSRL_STEP"] = repr(cfg["step"])
        settings = self._settings(cfg)
        if settings["powerups"]:
            env["VSRL_POWERUPS"] = settings["powerups"]
        env["VSRL_STAGE"] = settings["stage"]
        self.launched = settings
        self.message = f"Starting the game on {STAGE_NAMES.get(settings['stage'], settings['stage'])} (about 20 s)..."
        self.game = Game(GID, PORT, int(cfg.get("frame_skip", 6)), env)
        self.game.sock.settimeout(None)
        self._start_grabber()
        self.message = ""

    def _settings(self, cfg):
        """Game settings for the next launch: account upgrades as chosen on the page and the stage."""
        with self.lock:
            mode, stage = self.upgrades, self.stage
        pu = {"trained": (cfg or {}).get("powerups") or "", "on": ACCOUNT_POWERUPS, "off": ""}[mode]
        return {"powerups": pu, "stage": stage}

    def _start_grabber(self):
        sock = os.path.join(XDG, f"vsrl-sway-{GID}", "wayland-1")
        out = os.path.join(WATCH_DIR, "frame.jpg")
        script = (f'while [ -S "{sock}" ] && [ ! -e "{WATCH_DIR}/stop-grab" ]; do '
                  f'grim -t jpeg -q 80 "{out}.tmp" 2>/dev/null && mv -f "{out}.tmp" "{out}"; sleep 0.03; done')
        try:
            os.remove(os.path.join(WATCH_DIR, "stop-grab"))
        except OSError:
            pass
        cmd = ["sh", "-c", script]
        if not shutil.which("grim") and shutil.which("distrobox"):
            cmd = ["distrobox", "enter", "vsrl-box", "--", "env", f"WAYLAND_DISPLAY={sock}"] + cmd
        self.grabber = subprocess.Popen(cmd, env=dict(os.environ, WAYLAND_DISPLAY=sock), stdout=subprocess.DEVNULL,
                                        stderr=subprocess.DEVNULL, start_new_session=True)

    def _close_game(self):
        open(os.path.join(WATCH_DIR, "stop-grab"), "w").close()
        if self.game:
            self.game.kill()
            self.game = None
        if self.grabber:
            try:
                self.grabber.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(self.grabber.pid, 9)
            self.grabber = None

    # ---------- driver ----------
    def _load(self, path):
        self.message = f"Loading {os.path.relpath(path, TRAIN)}..."
        model = MaskablePPO.load(path, device="cpu")
        enc = {555: 3, 1369: 4}.get(model.observation_space.shape[0], 3)
        cfg = run_config(path)
        old = self.cfg or {}
        relaunch = (self.game is None or enc != self.enc or cfg.get("levelup", "evo") != old.get("levelup", "evo")
                    or self._settings(cfg) != self.launched)
        self.model, self.model_path, self.cfg, self.enc = model, path, cfg, enc
        if relaunch:
            self._close_game()
        self.message = ""

    def _decide(self, o):
        x = encoder(self.enc)(o)
        mask = action_mask(o, int(self.model.action_space.n))
        with th.no_grad():
            obs = th.as_tensor(np.array(x, dtype=np.float32))[None]
            dist = self.model.policy.get_distribution(obs, action_masks=mask[None])
            probs = dist.distribution.probs[0].numpy().astype(float)
            value = float(self.model.policy.predict_values(obs)[0, 0])
        a = int(np.random.choice(len(probs), p=probs / probs.sum())) if self.stochastic else int(np.argmax(probs))
        return a, probs, value

    def _wait_turn(self, t_last):
        """Hold the reply until the pace (or a step / restart / model change) allows the next decision."""
        while True:
            with self.lock:
                idle = time.time() - self.last_seen
                if idle > 60 and not self.paused:
                    self.paused, self.paused_since, self.message = True, time.time(), "Paused: no viewer."
                if self.want_model or self.restart or self.stop or self.want_relaunch:
                    return
                if self.paused:
                    if self.step_once:
                        self.step_once = False
                        return
                    if idle > 60 and time.time() - self.paused_since > 540:
                        self.stop, self.message = True, "Closed the idle game to free memory; press play to start again."
                        return
                else:
                    gap = 0.1 / self.speed if self.speed > 0 else 0.0
                    if time.time() - t_last >= gap:
                        return
            time.sleep(0.005)

    def _loop(self):
        while True:
            try:
                with self.lock:
                    want, stop, recheck = self.want_model, self.stop, self.want_relaunch
                    self.want_model, self.stop, self.want_relaunch = None, False, False
                if stop:
                    self._close_game()
                if want:
                    self._load(want)
                # Upgrades or stage changed on the page: restart the game with them (even when paused, so it shows).
                relaunch = recheck and self.game is not None and self._settings(self.cfg) != self.launched
                if relaunch:
                    self._close_game()
                    with self.lock:
                        self.history, self.view = [], {}
                if self.model is None or self.paused and self.game is None and not relaunch:
                    time.sleep(0.1)
                    continue
                if self.game is None:
                    self._launch()
                self._play()
            except Exception as e:  # keep serving; the page shows what went wrong
                self.message = f"{type(e).__name__}: {e}"
                self._close_game()
                with self.lock:
                    self.paused = True
                time.sleep(1)

    def _play(self):
        g, t_last = self.game, 0.0
        while True:
            o = g.recv()
            if o.done:
                ep = {"survived": float(o.hdr[H_T]), "level": float(o.hdr[H_LEVEL]), "kills": float(o.hdr[H_KILLS]),
                      "model": os.path.relpath(self.model_path, TRAIN), "end": time.time(),
                      "stage": STAGE_NAMES.get(self.launched.get("stage"), self.launched.get("stage")),
                      "ranks": ranks(self.launched.get("powerups"))}
                with self.lock:
                    self.episodes = ([ep] + self.episodes)[:30]
                    self.history = []
                g.send(RESET)
                continue
            a, probs, value = self._decide(o)
            hp, maxhp = float(o.hdr[H_HP]), max(float(o.hdr[H_MAXHP]), 1.0)
            with self.lock:
                self.view = {"t": float(o.hdr[H_T]), "hp": hp, "maxhp": maxhp, "level": float(o.hdr[H_LEVEL]),
                             "kills": float(o.hdr[H_KILLS]), "probs": probs.tolist(), "action": a, "value": value,
                             "levelup": o.kind == 1}
                if o.kind == 0:
                    self.history.append((round(float(o.hdr[H_T]), 2), round(value, 3), round(hp / maxhp, 3)))
                    if len(self.history) > 20000:
                        self.history = self.history[-20000:]
            self._wait_turn(t_last)
            t_last = time.time()
            with self.lock:
                restart, change, stop = self.restart, self.want_model is not None or self.want_relaunch, self.stop
                self.restart = False
            if restart:
                g.send(KILL)
            elif o.kind == 1:
                g.send(CHOOSE, (option_index(a, int(self.model.action_space.n)), 0))
            else:
                g.send(STEP, tuple(ACTIONS[a]))
            if change or stop:
                return

    # ---------- API ----------
    def state(self, since=0):
        with self.lock:
            self.last_seen = time.time()
            hist = self.history if since <= 0 else [h for h in self.history if h[0] > since]
            return {"model": os.path.relpath(self.model_path, TRAIN) if self.model_path else None, "enc": self.enc,
                    "levelup": (self.cfg or {}).get("levelup"), "trained_ranks": ranks((self.cfg or {}).get("powerups")),
                    "upgrades": self.upgrades, "account_ranks": ranks(ACCOUNT_POWERUPS), "stage": self.stage,
                    "stages": STAGES, "launched": {"stage": self.launched.get("stage"), "ranks": ranks(self.launched.get("powerups"))},
                    "speed": self.speed, "paused": self.paused,
                    "stochastic": self.stochastic, "running": self.game is not None, "message": self.message,
                    "view": self.view, "history": hist[-3000:], "episodes": self.episodes}

    def control(self, c):
        with self.lock:
            self.last_seen = time.time()
            if "model" in c:
                p = os.path.realpath(str(c["model"]))
                if not p.startswith(os.path.realpath(TRAIN) + os.sep) or not p.endswith(".zip") or not os.path.isfile(p):
                    raise ValueError("models must be .zip files under ~/vsrl/train")
                self.want_model = p
            if "speed" in c:
                s = float(c["speed"])
                if s not in SPEEDS:
                    raise ValueError(f"speed must be one of {SPEEDS}")
                self.speed = s
            if "paused" in c:
                self.paused = bool(c["paused"])
                if self.paused:
                    self.paused_since = time.time()
            if "upgrades" in c:
                u = str(c["upgrades"])
                if u not in UPGRADES:
                    raise ValueError(f"upgrades must be one of {UPGRADES}")
                self.upgrades, self.want_relaunch = u, True
            if "stage" in c:
                st = str(c["stage"])
                if st not in STAGE_NAMES:
                    raise ValueError("unknown stage")
                self.stage, self.want_relaunch = st, True
            if c.get("step"):
                self.step_once = True
            if "stochastic" in c:
                self.stochastic = bool(c["stochastic"])
            if c.get("restart"):
                self.restart = True
            if c.get("close"):
                self.stop, self.paused = True, True


W = None


class Handler(BaseHTTPRequestHandler):
    server_version = "vsrl-watch/1"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, separators=(",", ":")).encode(), "application/json")

    def do_GET(self):
        u = urlparse(self.path)
        try:
            if u.path in ("/", "/index.html"):
                with open(os.path.join(HERE, "watch.html"), "rb") as f:
                    self._send(200, f.read(), "text/html; charset=utf-8")
            elif u.path == "/api/state":
                since = float(dict(p.split("=", 1) for p in u.query.split("&") if "=" in p).get("since", 0) or 0)
                self._json(W.state(since))
            elif u.path == "/api/models":
                self._json(list_models())
            elif u.path == "/stream":
                self._stream()
            else:
                self._send(404, b"not found", "text/plain")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n > 10000:
                raise ValueError("request too large")
            W.control(json.loads(self.rfile.read(n) or b"{}"))
            self._json({"ok": True})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            self._json({"error": f"{type(e).__name__}: {e}"}, 400)

    def _stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        path, last = os.path.join(WATCH_DIR, "frame.jpg"), 0.0
        while True:
            W.last_seen = time.time()
            try:
                m = os.path.getmtime(path)
                if m != last:
                    with open(path, "rb") as f:
                        img = f.read()
                    last = m
                    if img[:2] == b"\xff\xd8":
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(img)).encode()
                                         + b"\r\n\r\n" + img + b"\r\n")
                        self.wfile.flush()
            except OSError as e:
                if isinstance(e, (BrokenPipeError, ConnectionResetError)):
                    return
            time.sleep(0.03)


def main():
    global W
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8078)
    ap.add_argument("--game-dir", default=os.path.join(HOME, "vsrl", "game-dev"))  # its mod reads VSRL_STAGE
    a = ap.parse_args()
    os.makedirs(WATCH_DIR, exist_ok=True)
    W = Watcher(a.game_dir)

    def _term(signum, frame):  # stop the game too: it runs in its own session
        W._close_game()
        os._exit(0)
    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGINT, _term)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.daemon_threads = True
    print(f"vsrl watch on http://{a.host}:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
