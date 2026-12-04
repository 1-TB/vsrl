#!/usr/bin/env python3
"""Read-only LAN dashboard for the Vampire Survivors RL runs in ~/vsrl.

    ~/vsrl/py/.venv/bin/python ~/vsrl/dash/server.py --port 8077

Serves index.html plus a small JSON API. It only reads: TensorBoard event files and checkpoints in
~/vsrl/train/<run>/, the game copies' JSON-lines logs in ~/vsrl/runs/, /proc, and nvidia-smi.
The live view grabs a JPEG from a training game's private headless sway with grim. Nothing in the
API can start, stop or change anything.
"""
import argparse
import glob
import json
import os
import re
import shlex
import shutil
import subprocess
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

HOME = os.path.expanduser("~")
TRAIN = os.path.join(HOME, "vsrl", "train")
RUNS = os.path.join(HOME, "vsrl", "runs")
XDG = os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
HERE = os.path.dirname(os.path.abspath(__file__))
NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

SCALARS = [
    "vs/survived_mean", "vs/survived_max100", "vs/survived_best", "vs/level_mean", "vs/kills_mean",
    "vs/died_frac", "rollout/ep_rew_mean", "rollout/ep_len_mean", "pool/steps_per_s", "pool/spare_wait_s",
    "pool/restarts", "train/entropy_loss", "train/value_loss", "train/approx_kl", "train/explained_variance",
]
MAX_POINTS = 400
EARLY_T = list(range(0, 301, 30))  # game seconds at which health is sampled for the first-5-minutes view
EARLY_RECENT = 12                  # runs per game copy in the "recent" summary (~250 runs with 21 copies)
EARLY_WINDOW, EARLY_EVERY = 150, 50  # trend: rolling window of runs, one point per this many runs
STAGE_RECENT = 20                    # runs per game copy in the stage summary (~400 runs with 21 copies)
CLEAR_SECS = 1799                    # a run is cut at 30:00 (the stage's end; logged as 30:01)
STAGE_BUCKETS = [(0, 300, "0–5 min"), (300, 600, "5–10"), (600, 900, "10–15"), (900, 1200, "15–20"),
                 (1200, 1500, "20–25"), (1500, CLEAR_SECS, "25–30"), (CLEAR_SECS, 10**9, "Cleared 30:00")]


def stage_summary(T):
    """Survival times (s) of finished runs -> shares reaching 15/20/30 minutes, median, and the survival histogram."""
    if not T:
        return None
    T = sorted(T)
    n = len(T)
    share = lambda c: sum(1 for t in T if t >= c) / n
    return {"n": n, "reach15": share(900), "reach20": share(1200), "clear": share(CLEAR_SECS), "median": T[n // 2],
            "hist": [{"label": lab, "lo": lo, "count": sum(1 for t in T if lo <= t < hi)} for lo, hi, lab in STAGE_BUCKETS]}


def early_record(e, ticks):
    """Health (fraction of max) at each EARLY_T and level at 5:00 for one finished run, from its first-5-minute
    ticks. None where the run had already ended (or no tick fell within 30 game seconds before that time)."""
    T = float(e.get("t") or 0.0)
    hp = []
    for c in EARLY_T:
        if T <= c:
            hp.append(None)
        elif c == 0:
            hp.append(1.0)
        else:
            x = [r for r in ticks if r[0] <= c]
            hp.append(x[-1][1] if x and x[-1][0] > c - 30 else None)
    lv = [r[2] for r in ticks if r[0] <= 300 and r[2] is not None]
    return {"T": T, "hp": hp, "lvl5": lv[-1] if T > 300 and lv else None}


def _mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def early_summary(recs):
    """Mean health through 0:00-5:00 (runs still alive at each time), and the 5:00 figures."""
    if not recs:
        return None
    curve = []
    for j, c in enumerate(EARLY_T):
        m = _mean([r["hp"][j] for r in recs])
        if m is not None:
            curve.append([c, m])
    hp5 = [r["hp"][-1] for r in recs if r["hp"][-1] is not None]
    return {"n": len(recs), "curve": curve, "hp5": _mean(hp5), "full5": _mean([1.0 if h >= 0.999 else 0.0 for h in hp5]),
            "lvl5": _mean([r["lvl5"] for r in recs]), "reach5": len(hp5) / len(recs)}


def downsample(points, n=MAX_POINTS):
    if len(points) <= n:
        return points
    step = len(points) / n
    out = [points[int(i * step)] for i in range(n)]
    out[-1] = points[-1]
    return out


def read_tail(path, nbytes=65536):
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - nbytes))
            data = f.read()
        lines = data.split(b"\n")
        if size > nbytes:
            lines = lines[1:]  # first line is probably partial
        return [l.decode("utf-8", "replace") for l in lines if l.strip()]
    except OSError:
        return []


class GameLog:
    """Incremental reader for one game copy's JSON-lines log: only new bytes are parsed each time.
    Keeps the current process's segment (everything after its last "start" event)."""

    def __init__(self, path):
        self.path, self.offset, self.ino = path, 0, None
        self.episodes, self.tick, self.last_wall, self.partial = [], None, 0.0, b""
        self.gfx = None   # graphics device of the current process ("Null" = headless, nothing is drawn)
        self.powerups = None  # {"ranks", "set"} from the mod's "powerups" event (VSRL_POWERUPS), current process
        self.early = []   # every finished run in the file (all processes), see early_record
        self._eticks = []  # (game time, health fraction, level) ticks of the current run's first 5 minutes

    def update(self):
        try:
            st = os.stat(self.path)
        except OSError:
            return
        if st.st_ino != self.ino or st.st_size < self.offset:  # replaced or truncated: start over
            self.__init__(self.path)
            self.ino = st.st_ino
        if st.st_size == self.offset:
            return
        with open(self.path, "rb") as f:
            f.seek(self.offset)
            data = self.partial + f.read()
            self.offset = f.tell()
        lines = data.split(b"\n")
        self.partial = lines.pop()  # incomplete last line, if any
        for raw in lines:
            try:
                e = json.loads(raw)
            except ValueError:
                continue
            ev = e.get("ev")
            if ev == "start":
                self.episodes, self.tick, self._eticks = [], None, []
                self.gfx, self.powerups = e.get("gfx"), None
            elif ev == "powerups":
                self.powerups = {"ranks": e.get("ranks", 0), "set": e.get("set", "")}
            elif ev == "tick":
                self.tick = e
                if e.get("game") == "GameStatePlaying" and e.get("hp") is not None and (e.get("t") or 0) <= 320:
                    self._eticks.append((e.get("t") or 0, e["hp"] / max(e.get("maxhp") or 1, 1), e.get("level")))
            elif ev == "episode":
                self.episodes.append(e)
                self.early.append(early_record(e, self._eticks))
                self._eticks = []
            self.last_wall = e.get("wall", self.last_wall)


class RunState:
    """Incrementally reloaded TensorBoard scalars for one run."""

    def __init__(self, name):
        self.name = name
        self.acc = {}
        self.files = {}
        self.lock = threading.Lock()

    def scalars(self):
        out = {}
        for d in sorted(glob.glob(os.path.join(TRAIN, self.name, "ppo_*"))):
            files = frozenset(glob.glob(os.path.join(d, "events.out.tfevents.*")))
            # A restarted run with the same name replaces the event files: start reading afresh.
            if d not in self.acc or not self.files.get(d, frozenset()) <= files:
                self.acc[d] = EventAccumulator(d, size_guidance={"scalars": 0})
            self.files[d] = files
            try:
                self.acc[d].Reload()
            except Exception:
                continue
            tags = set(self.acc[d].Tags().get("scalars", []))
            for t in SCALARS:
                if t in tags:
                    out.setdefault(t, []).extend((e.step, e.value, e.wall_time) for e in self.acc[d].Scalars(t))
        for t in out:
            out[t].sort()
        return out


class Collector:
    def __init__(self):
        self.runs = {}
        self.cpu_prev = None
        self.machine = {}
        self.lock = threading.Lock()
        self.status_cache = {}
        self.logs = {}
        self.shot_cache = {}
        threading.Thread(target=self._machine_loop, daemon=True).start()

    # ---------- machine ----------
    def _machine_loop(self):
        while True:
            try:
                m = self._machine_once()
                with self.lock:
                    self.machine = m
            except Exception as e:
                with self.lock:
                    self.machine = {"error": str(e)}
            time.sleep(3)

    def _machine_once(self):
        with open("/proc/stat") as f:
            parts = [int(x) for x in f.readline().split()[1:]]
        idle, total = parts[3] + parts[4], sum(parts[:8])
        cpu = None
        if self.cpu_prev:
            di, dt = idle - self.cpu_prev[0], total - self.cpu_prev[1]
            cpu = 100.0 * (1 - di / dt) if dt > 0 else None
        self.cpu_prev = (idle, total)
        mem = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                mem[k] = int(v.split()[0]) * 1024
        games, game_rss = 0, 0
        for pid in os.listdir("/proc"):
            if not pid.isdigit():
                continue
            try:
                with open(f"/proc/{pid}/comm") as f:
                    if f.read().strip() != "VampireSurvivor":
                        continue
                with open(f"/proc/{pid}/statm") as f:
                    game_rss += int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
                games += 1
            except OSError:
                continue
        gpu = None
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
            name, util, mu, mt, temp, pw = [x.strip() for x in r.stdout.strip().split(",")]
            gpu = {"name": name, "util": float(util), "mem_used": float(mu), "mem_total": float(mt),
                   "temp": float(temp), "power": float(pw)}
        except Exception:
            pass
        return {"cpu": cpu, "ncpu": os.cpu_count(), "load": os.getloadavg(),
                "mem_total": mem.get("MemTotal"), "mem_avail": mem.get("MemAvailable"),
                "games": games, "game_rss": game_rss, "gpu": gpu, "time": time.time()}

    # ---------- runs ----------
    def list_runs(self):
        out = []
        for d in glob.glob(os.path.join(TRAIN, "*")):
            name = os.path.basename(d)
            if not os.path.isdir(d) or not NAME_RE.match(name) or not glob.glob(os.path.join(d, "ppo_*")):
                continue
            proc = self._proc(name)
            out.append({"name": name, "running": proc is not None, "mtime": os.path.getmtime(d)})
        out.sort(key=lambda r: (not r["running"], -r["mtime"]))
        return out

    def _proc(self, name):
        try:
            with open(os.path.join(TRAIN, name, "pid")) as f:
                pid = int(f.read().strip())
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                argv = [a.decode() for a in f.read().split(b"\0") if a]
            if not any(a.endswith("train.py") for a in argv) or name not in argv:
                return None
            with open(f"/proc/{pid}/stat") as f:
                start_ticks = int(f.read().rsplit(")", 1)[1].split()[19])
            with open("/proc/uptime") as f:
                uptime = float(f.read().split()[0])
            started = time.time() - (uptime - start_ticks / os.sysconf("SC_CLK_TCK"))
            return {"pid": pid, "argv": argv, "started": started}
        except (OSError, ValueError, IndexError):
            return None

    def status(self, name):
        if not NAME_RE.match(name) or not os.path.isdir(os.path.join(TRAIN, name)):
            return None
        rs = self.runs.setdefault(name, RunState(name))
        with rs.lock:
            sc = rs.scalars()
        proc = self._proc(name)
        total = None
        cfg_path = os.path.join(TRAIN, name, "run.json")
        if os.path.exists(cfg_path):
            try:
                with open(cfg_path) as f:
                    total = json.load(f).get("steps")
            except (OSError, ValueError):
                pass
        if total is None and proc:
            argv = proc["argv"]
            if "--steps" in argv and argv.index("--steps") + 1 < len(argv):
                total = int(argv[argv.index("--steps") + 1].replace("_", ""))
        series = {t: downsample([[s, v] for s, v, _ in pts]) for t, pts in sc.items()}
        latest = {t: pts[-1][1] for t, pts in sc.items() if pts}
        steps_now, rate, last_update = 0, None, None
        ref = sc.get("pool/steps_per_s") or sc.get("vs/survived_mean")
        if ref:
            steps_now = ref[-1][0]
            last_update = ref[-1][2]
            window = [p for p in ref if p[2] >= ref[-1][2] - 600]  # last 10 minutes
            if len(window) >= 2 and window[-1][2] > window[0][2]:
                rate = (window[-1][0] - window[0][0]) / (window[-1][2] - window[0][2])
        ckpts = []
        for p in sorted(glob.glob(os.path.join(TRAIN, name, "ckpt", "ppo_*_steps.zip")), key=os.path.getmtime)[-5:][::-1]:
            m = re.search(r"ppo_(\d+)_steps\.zip$", p)
            ckpts.append({"file": os.path.relpath(p, HOME), "steps": int(m.group(1)) if m else None,
                          "mtime": os.path.getmtime(p)})
        for extra in ("final.zip", "interrupted.zip"):
            p = os.path.join(TRAIN, name, extra)
            if os.path.exists(p):
                ckpts.insert(0, {"file": os.path.relpath(p, HOME), "steps": None, "mtime": os.path.getmtime(p)})
        trainer = None
        try:
            with open(os.path.join(TRAIN, name, "run.json")) as f:
                trainer = json.load(f).get("trainer")
        except (OSError, ValueError):
            pass
        play = "play2.py" if trainer in ("train2.py", "atrain.py") else "play.py"
        log_tail = read_tail(os.path.join(TRAIN, name, "train.log"), 16384)
        errors = [l for l in log_tail if "Traceback" in l or "Error" in l][-5:]
        games, episodes = self._games(name)
        early = self._early(name, steps_now)
        stage = self._stage(name, steps_now)
        with self.lock:
            machine = dict(self.machine)
        # Reference levels drawn on the charts, e.g. the scripted teacher:
        #   ~/vsrl/train/baselines.json  {"vs/survived_mean": {"label": "Teacher", "value": 276}, ...}
        baselines = {}
        try:
            with open(os.path.join(TRAIN, "baselines.json")) as f:
                baselines = {k: v for k, v in json.load(f).items()
                             if isinstance(v, dict) and isinstance(v.get("value"), (int, float))}
        except (OSError, ValueError, AttributeError):
            pass
        return {
            "name": name, "running": proc is not None, "pid": proc and proc["pid"],
            "started": proc and proc["started"], "steps": steps_now, "total": total, "rate": rate,
            "last_update": last_update, "latest": latest, "series": series, "checkpoints": ckpts,
            "errors": errors, "games": games, "play": play, "episodes": episodes, "machine": machine,
            "baselines": baselines, "early": early, "stage": stage, "setup": self._setup(name), "now": time.time(),
        }

    # ---------- first 5 minutes ----------
    def _logs_of(self, name):
        tag = f"{name[:12]}-"
        out = []
        for path in glob.glob(os.path.join(RUNS, f"{glob.escape(tag)}*.jsonl")):
            if re.fullmatch(re.escape(tag) + r"\d+", os.path.basename(path)[:-6]):
                log = self.logs.setdefault(path, GameLog(path))
                log.update()
                out.append(log)
        return out

    def _run_cfg(self, name):
        try:
            with open(os.path.join(TRAIN, name, "run.json")) as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def _setup(self, name):
        """Game settings not in run.json: account upgrades (VSRL_POWERUPS) as logged by the copies' mods."""
        ups = [log.powerups for log in self._logs_of(name) if log.offset]
        known = [u for u in ups if u is not None]
        if not ups:
            return None
        if not known:
            return {"powerups": 0, "set": ""}
        return {"powerups": max(u["ranks"] for u in known), "set": known[0]["set"]}

    def _stage(self, name, steps_now):
        """Beating the stage: survival of recent runs (last STAGE_RECENT per copy) and the share reaching 20:00 and
        30:00 over training (rolling EARLY_WINDOW runs, x = approximate decisions as in _early)."""
        logs = self._logs_of(name)
        recent = stage_summary([r["T"] for log in logs for r in log.early[-STAGE_RECENT:]])
        pts = []
        for log in logs:
            n = len(log.early)
            pts += [((k + 1) / n * steps_now, r["T"]) for k, r in enumerate(log.early)]
        pts.sort(key=lambda p: p[0])
        trend = {"reach20": [], "clear": []}
        for end in range(EARLY_WINDOW, len(pts) + 1, EARLY_EVERY):
            s = stage_summary([t for _, t in pts[end - EARLY_WINDOW:end]])
            for k in trend:
                trend[k].append([pts[end - 1][0], s[k]])
        best = max((t for _, t in pts), default=None)
        return {"recent": recent, "trend": trend, "runs": len(pts), "best": best,
                "clears": sum(1 for _, t in pts if t >= CLEAR_SECS)}

    def _early(self, name, steps_now):
        """Health through the first 5 minutes: recent runs, a trend over training, and the same figures at the end of
        the run this one started from (--init / --resume) for comparison."""
        logs = self._logs_of(name)
        recent = [r for log in logs for r in log.early[-EARLY_RECENT:]]
        # Trend: every copy plays for the whole run, so a run's position in its copy's log approximates when it
        # ended; x = that fraction of the decisions trained so far.
        pts = []
        for log in logs:
            n = len(log.early)
            pts += [((k + 1) / n * steps_now, r) for k, r in enumerate(log.early)]
        pts.sort(key=lambda p: p[0])
        trend = {"hp5": [], "full5": [], "lvl5": []}
        for end in range(EARLY_WINDOW, len(pts) + 1, EARLY_EVERY):
            s = early_summary([r for _, r in pts[end - EARLY_WINDOW:end]])
            x = pts[end - 1][0]
            for k in trend:
                if s[k] is not None:
                    trend[k].append([x, s[k]])
        cfg = self._run_cfg(name)
        ref_name, ref = None, None
        for key in ("init", "resume"):
            m = re.search(r"/train/([^/]+)/", cfg.get(key) or "")
            if m and m.group(1) != name and NAME_RE.match(m.group(1)):
                ref_name = m.group(1)
                break
        if ref_name:
            ref = early_summary([r for log in self._logs_of(ref_name) for r in log.early[-EARLY_RECENT:]])
        def penalty(c):
            if "damage" not in c:
                return None
            return {"damage": c.get("damage"), "early": c.get("damage_early"), "early_secs": c.get("early_secs")}
        return {"recent": early_summary(recent), "trend": trend, "ref_name": ref_name, "ref": ref, "penalty": penalty(cfg),
                "ref_setup": self._setup(ref_name) if ref_name else None,
                "ref_penalty": penalty(self._run_cfg(ref_name)) if ref_name else None, "runs": sum(len(log.early) for log in logs)}

    def _games(self, name):
        tag = f"{name[:12]}-"
        games, episodes = [], []
        for path in glob.glob(os.path.join(RUNS, f"{glob.escape(tag)}*.jsonl")):
            gid = os.path.basename(path)[:-6]
            if not re.fullmatch(re.escape(tag) + r"\d+", gid):
                continue
            log = self.logs.setdefault(path, GameLog(path))
            log.update()
            if log.tick is None and not log.episodes:
                continue
            mtime = os.path.getmtime(path)
            tick = log.tick
            alive = os.path.isdir(os.path.join(XDG, f"vsrl-sway-{gid}"))
            age = time.time() - mtime
            state = "stopped"
            if alive:
                g = tick.get("game") if tick else ""
                if g == "GameStatePlaying" and age < 4:
                    state = "playing"
                elif g == "GameStatePlaying":
                    state = "spare"  # blocked at the first frame of a fresh run, waiting for a slot
                elif g in ("GameStateLevelUp", "GameStateTreasure", "GameStateItemFound"):
                    state = "popup"
                else:
                    state = "restarting"
            games.append({
                "id": gid, "state": state, "age": age, "episodes": len(log.episodes),
                "t": tick and tick.get("t"), "level": tick and tick.get("level"), "hp": tick and tick.get("hp"),
                "maxhp": tick and tick.get("maxhp"), "enemies": tick and tick.get("enemies"),
                "kills": tick and tick.get("kills"), "fps": tick and tick.get("fps"), "gfx": log.gfx,
            })
            for e in log.episodes[-40:]:
                episodes.append({"game": gid, "time": mtime - (log.last_wall - e.get("wall", 0)),
                                 "survived": e.get("t"), "level": e.get("level"), "kills": e.get("kills")})
        games.sort(key=lambda g: int(g["id"].rsplit("-", 1)[1]))
        episodes.sort(key=lambda e: -e["time"])
        return games, episodes[:40]

    # ---------- live view ----------
    def shot(self, gid):
        if not NAME_RE.match(gid):
            return None
        sock = os.path.join(XDG, f"vsrl-sway-{gid}", "wayland-1")
        if not os.path.exists(sock):
            return None
        cached = self.shot_cache.get(gid)
        if cached and time.time() - cached[0] < 2.0:
            return cached[1]
        # Hosts without grim (FlowZ) run it inside the vsrl-box distrobox, where sway lives.
        cmd = ["grim", "-t", "jpeg", "-q", "75", "-"]
        if not shutil.which("grim") and shutil.which("distrobox"):
            cmd = ["distrobox", "enter", "vsrl-box", "--", "env", f"WAYLAND_DISPLAY={sock}"] + cmd
        try:
            r = subprocess.run(cmd, env=dict(os.environ, WAYLAND_DISPLAY=sock), capture_output=True, timeout=10)
            if r.returncode != 0 or not r.stdout:
                return None
        except (OSError, subprocess.TimeoutExpired):
            return None
        self.shot_cache[gid] = (time.time(), r.stdout)
        return r.stdout


COLLECTOR = None


class Handler(BaseHTTPRequestHandler):
    server_version = "vsrl-dash/1"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype, cache="no-store"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, separators=(",", ":")).encode(), "application/json")

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path in ("/", "/index.html"):
                with open(os.path.join(HERE, "index.html"), "rb") as f:
                    self._send(200, f.read(), "text/html; charset=utf-8")
            elif u.path == "/api/runs":
                self._json(COLLECTOR.list_runs())
            elif u.path == "/api/status":
                st = COLLECTOR.status(q.get("run", [""])[0])
                self._json(st if st else {"error": "no such run"}, 200 if st else 404)
            elif u.path == "/api/shot":
                img = COLLECTOR.shot(q.get("game", [""])[0])
                if img:
                    self._send(200, img, "image/jpeg")
                else:
                    self._send(404, b"no live view", "text/plain")
            else:
                self._send(404, b"not found", "text/plain")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:  # keep the server up; report the error to the page
            self._json({"error": f"{type(e).__name__}: {e}"}, 500)


def main():
    global COLLECTOR
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8077)
    a = ap.parse_args()
    COLLECTOR = Collector()
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.daemon_threads = True
    print(f"vsrl dashboard on http://{a.host}:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
