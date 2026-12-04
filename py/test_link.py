#!/usr/bin/env python3
"""Protocol smoke test: one game copy, a hand-written policy, two episodes.

Episode 1 plays until death (or KILL after --max-steps); episode 2 is ended with KILL after 200 steps
to exercise truncation. Prints per-episode stats and step latency.
"""
import argparse, math, os, socket, struct, subprocess, sys, time

MAGIC = 0x4C525356
HDR = ["t", "hp", "maxhp", "level", "xp", "kills", "px", "py", "halfw", "halfh",
       "dirx", "diry", "done", "frame", "episode", "gold"]
STEP, RESET, QUIT, KILL = 0, 1, 2, 3


def recv_exact(s, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = s.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("game closed the link")
        buf += chunk
    return bytes(buf)


def recv_obs(s):
    magic, h, ne, np_ = struct.unpack("<4I", recv_exact(s, 16))
    assert magic == MAGIC, hex(magic)
    vals = struct.unpack(f"<{h + 4 * ne + 4 * np_}f", recv_exact(s, 4 * (h + 4 * ne + 4 * np_)))
    hdr = dict(zip(HDR, vals[:h]))
    en = [vals[h + 4 * i: h + 4 * i + 4] for i in range(ne)]
    pk = [vals[h + 4 * ne + 4 * i: h + 4 * ne + 4 * i + 4] for i in range(np_)]
    return hdr, en, pk


def policy(hdr, en, pk):
    hw, hh = hdr["halfw"], hdr["halfh"]
    fx = fy = 0.0
    for dx, dy, hpf, pw in en:  # repulsion, normalised to screen units
        x, y = dx / hw, dy / hh
        d2 = max(x * x + y * y, 1e-3)
        if d2 < 0.5:
            fx -= x / d2
            fy -= y / d2
    gems = [(dx / hw, dy / hh) for dx, dy, typ, val in pk if int(typ) == 6]
    if gems:
        x, y = min(gems, key=lambda g: g[0] ** 2 + g[1] ** 2)
        d = math.hypot(x, y) + 1e-6
        fx += 2.0 * x / d
        fy += 2.0 * y / d
    n = math.hypot(fx, fy)
    return (fx / n, fy / n) if n > 1e-6 else (0.0, 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=47800)
    ap.add_argument("--max-steps", type=int, default=6000)
    a = ap.parse_args()
    env = dict(os.environ, VSRL_PORT=str(a.port))
    game = subprocess.Popen([os.path.expanduser("~/vsrl/bin/vs-run"), "link-test", "0"], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        s = None
        for _ in range(300):
            try:
                s = socket.create_connection(("127.0.0.1", a.port), timeout=5)
                break
            except OSError:
                time.sleep(0.1)
        assert s, "could not connect"
        s.settimeout(120)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        t0 = time.time()
        ep, steps, lat, maxne = 0, 0, 0.0, 0
        while ep < 2:
            ts = time.perf_counter()
            hdr, en, pk = recv_obs(s)
            maxne = max(maxne, len(en))
            if hdr["done"]:
                print(f"episode {int(hdr['episode'])}: done at t={hdr['t']:.0f}s level={hdr['level']:.0f} "
                      f"kills={hdr['kills']:.0f} steps={steps} max_enemies_seen={maxne} "
                      f"wall={time.time() - t0:.1f}s mean_wait={1000 * lat / max(steps, 1):.2f}ms", flush=True)
                ep += 1
                s.sendall(struct.pack("<Iff", QUIT if ep >= 2 else RESET, 0, 0))
                steps, lat, maxne, t0 = 0, 0.0, 0, time.time()
                continue
            lat += time.perf_counter() - ts
            steps += 1
            if steps == 1:
                print(f"episode {int(hdr['episode'])} first obs: hp={hdr['hp']:.0f}/{hdr['maxhp']:.0f} "
                      f"view=±{hdr['halfw']:.2f}x±{hdr['halfh']:.2f} enemies={len(en)} pickups={len(pk)}", flush=True)
            limit = 200 if ep == 1 else a.max_steps
            mx, my = policy(hdr, en, pk)
            s.sendall(struct.pack("<Iff", KILL if steps >= limit else STEP, mx, my))
        game.wait(timeout=30)
        print("game exited with", game.returncode)
    finally:
        if game.poll() is None:
            game.terminate()
            game.wait(timeout=30)


if __name__ == "__main__":
    sys.exit(main())
