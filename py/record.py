"""Record your own play as training demonstrations.

    cd ~/vsrl/py && .venv/bin/python record.py

Opens the bot's copy of the game in a 1280x720 window on your desktop, at normal speed (60 fps).
Play with the keyboard (WASD / arrow keys). Runs start by themselves as Antonio on Mad Forest, level-up
choices are made for you (evolution-aware, like the scripted policy) and a new run starts after each death, so
you only steer. Close the game window when you're done.

What gets saved: every 6 frames (10 times a second) the same observation the agent sees plus the
direction you're holding, appended to ~/vsrl/demos/<timestamp>.bin. Your real save, achievements and
Steam Cloud are not touched (same isolation as the bot copies).
"""
import argparse
import os
import struct
import subprocess
import sys
import time

from vsenv2 import H_DONE, H_EP, H_LEVEL, H_KILLS, H_T, parse

ap = argparse.ArgumentParser()
ap.add_argument("--frame-skip", type=int, default=6, help="must match training (run 4 uses 6)")
ap.add_argument("--out", default=os.path.expanduser(f"~/vsrl/demos/{time.strftime('%Y%m%d-%H%M%S')}.bin"))
a = ap.parse_args()

os.makedirs(os.path.dirname(a.out), exist_ok=True)
env = dict(os.environ,
           VSRL_DESKTOP="1", VSRL_RECORD=a.out, VSRL_STEP=str(1 / 60), VSRL_FPS_CAP="60",
           VSRL_FRAME_SKIP=str(a.frame_skip), VSRL_LEVELUP="evo", VSRL_MUTE="0")
print(f"Recording to {a.out}\nPlay with WASD or the arrow keys; close the game window to finish.", flush=True)
subprocess.run([os.path.expanduser("~/vsrl/bin/vs-run"), "record", "0"], env=env)

if not os.path.exists(a.out):
    sys.exit("No recording was written.")
buf = open(a.out, "rb").read()
off, runs, steps, moving = 0, [], 0, 0
while off < len(buf):
    try:
        o, off = parse(buf, off)
        mx, my = struct.unpack_from("<2f", buf, off)
        off += 8
    except Exception:
        break
    if o.hdr[H_DONE] > 0.5:
        runs.append((o.hdr[H_T], o.hdr[H_LEVEL], o.hdr[H_KILLS]))
    else:
        steps += 1
        moving += (mx * mx + my * my) > 0.09
print(f"\nSaved {steps} decisions ({moving} while moving) from {len(runs)} finished runs:")
for i, (t, lvl, k) in enumerate(runs, 1):
    print(f"  run {i}: survived {int(t) // 60}:{int(t) % 60:02d}, level {lvl:.0f}, kills {k:.0f}")
