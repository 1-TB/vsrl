"""Check the mod's encoder (obs v3, mod ObsEncoder.cs) against vsenv2.encode3 on live game states.

Starts games with VSRL_OBS=3 VSRL_OBS_CHECK=1, so each observation arrives twice: the raw v2 message, then the
v3 message with the mod's 555 features. The scripted teacher plays (so states are realistic: crowds, gems,
chests, level-ups, deaths). Reports the largest difference per feature block and how often slots differ.

  VSRL_GAME_DIR=<game copy with the new mod> python test_modenc.py --games 2 --minutes 3
"""
import argparse, os, selectors, time
import numpy as np
from vsenv2 import (Game, encode3, H_T, STEP, RESET, CHOOSE, OFF_E, OFF_PK, OFF_CHEST, OFF_SECT, OFF_INV, OFF_OPT,
                    OBS_DIM, OBS_DIM3)
from teacher import Teacher, DIRS

BLOCKS = [("player", 0, OFF_E), ("enemies", OFF_E, OFF_PK), ("pickups", OFF_PK, OFF_CHEST), ("chest", OFF_CHEST, OFF_SECT),
          ("sectors", OFF_SECT, OFF_INV), ("inventory", OFF_INV, OFF_OPT), ("options", OFF_OPT, OBS_DIM), ("v3 extra", OBS_DIM, OBS_DIM3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=2)
    ap.add_argument("--minutes", type=float, default=3)
    ap.add_argument("--frame-skip", type=int, default=6)
    ap.add_argument("--base-port", type=int, default=22400)
    a = ap.parse_args()
    env = {"VSRL_LEVELUP": "agent", "VSRL_UNLOCK": "base", "VSRL_OBS": "3", "VSRL_OBS_CHECK": "1"}
    games = [Game(f"enc{i}", a.base_port + i, a.frame_skip, env) for i in range(a.games)]
    teachers = [Teacher(danger=1.0, orbit=0.3, sigma=0.10) for _ in games]
    sel = selectors.DefaultSelector()
    for i, g in enumerate(games):
        sel.register(g.sock, selectors.EVENT_READ, i)
    n, kinds, worst = 0, [0, 0], np.zeros(OBS_DIM3)
    n_bad = {name: 0 for name, _, _ in BLOCKS}
    examples = []
    t_end = time.time() + a.minutes * 60
    try:
        while time.time() < t_end:
            for key, _ in sel.select(timeout=1.0):
                i = key.data
                g = games[i]
                raw, v3 = g.recv(), g.recv()
                assert raw.enc is None and v3.enc is not None, "expected a v2 message followed by a v3 message"
                assert np.array_equal(raw.hdr, v3.hdr) and len(raw.opts) == len(v3.opts)
                diff = np.abs(encode3(raw) - v3.enc)
                worst = np.maximum(worst, diff)
                n += 1
                kinds[min(raw.kind, 1)] += 1
                for name, lo, hi in BLOCKS:
                    if diff[lo:hi].max() > 1e-4:
                        n_bad[name] += 1
                        if len(examples) < 6:
                            j = lo + int(diff[lo:hi].argmax())
                            examples.append(f"{name}[{j - lo}] python {encode3(raw)[j]:.6f} mod {v3.enc[j]:.6f} "
                                            f"(enemies {len(raw.enemies)}, pickups {len(raw.pickups)})")
                if raw.done:
                    teachers[i].reset()
                    g.send(RESET)
                elif raw.kind == 1:
                    g.send(CHOOSE, (teachers[i].levelup(raw), 0))
                else:
                    g.send(STEP, DIRS[teachers[i].act(raw)])
    finally:
        for g in games:
            g.kill()
    print(f"{n} observations ({kinds[0]} steps, {kinds[1]} level-ups)")
    for name, lo, hi in BLOCKS:
        print(f"  {name:10s} max |python - mod| {worst[lo:hi].max():.2e}   observations differing > 1e-4: {n_bad[name]}")
    for e in examples:
        print("  e.g.", e)


if __name__ == "__main__":
    main()
