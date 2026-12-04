#!/usr/bin/env bash
# fpsbench.sh <label> <copies> <seconds> [ENV=VAL ...]: standalone copies for N wall seconds; mean fps in game minutes 1-4
label=$1; k=$2; secs=$3; shift 3
cd ~/vsrl/runs; rm -f fb-$label-*
for i in $(seq 1 $k); do (env "$@" VSRL_GAME_DIR=${VSRL_GAME_DIR:-$HOME/vsrl/game-dev} VSRL_NOGFX=1 VSRL_GOD=1 VSRL_UNLOCK=base VSRL_POWERUPS="POWER:5,MOVESPEED:2,DURATION:1,SPEED:1,REGEN:4,GREED:2,MAGNET:2,COOLDOWN:1,MAXHEALTH:3,LUCK:1,ARMOR:1,AREA:1,AMOUNT:1,GROWTH:2" VSRL_LOG=$HOME/vsrl/runs/fb-$label-$i.jsonl timeout $((secs+30)) ~/vsrl/bin/vs-run-flatpak fb-$label-$i $secs >/dev/null 2>&1) & sleep 0.3; done; wait
python3 - "$label" <<"PY"
import json, glob, sys
W = {"early (min 1-4)": (60, 240), "late (min 15-25)": (900, 1500)}
acc = {k: [] for k in W}
for f in glob.glob(f"/var/home/jordan/vsrl/runs/fb-{sys.argv[1]}-*.jsonl"):
    for line in open(f):
        if "\"ev\":\"tick\"" in line and "GameStatePlaying" in line:
            d = json.loads(line)
            for k, (a, b) in W.items():
                if a <= d["t"] < b: acc[k].append(d["game_per_real"])
crash = sum(1 for f in glob.glob(f"/var/home/jordan/vsrl/runs/fb-{sys.argv[1]}-*-unity.log") if "Obtained" in open(f, errors="ignore").read())
print(sys.argv[1] + ": " + ", ".join(f"{k} x{sum(v)/len(v):.1f} game speed ({len(v)} ticks)" if v else f"{k} -" for k, v in acc.items()) + f", crashes {crash}")
PY
