#!/usr/bin/env bash
# capbench.sh <label> <copies> [ENV=VAL ...]: K standalone god-mode copies to 26 game-min; prints episode-average throughput
label=$1; k=$2; shift 2
cd ~/vsrl/runs; rm -f cap-$label-*.jsonl cap-$label-*-unity.log
t0=$(date +%s.%N)
for i in $(seq 1 $k); do (env "$@" VSRL_NOGFX=1 VSRL_GOD=1 VSRL_QUIT_AT=1560 VSRL_UNLOCK=base VSRL_POWERUPS="POWER:5,MOVESPEED:2,DURATION:1,SPEED:1,REGEN:4,GREED:2,MAGNET:2,COOLDOWN:1,MAXHEALTH:3,LUCK:1,ARMOR:1,AREA:1,AMOUNT:1,GROWTH:2" VSRL_LOG=$HOME/vsrl/runs/cap-$label-$i.jsonl timeout 1500 ${VSRL_VS_RUN:-$HOME/vsrl/bin/vs-run-flatpak} cap-$label-$i 1450 >/dev/null 2>&1) & sleep 0.3; done; wait
python3 - "$label" "$k" <<'PY'
import json, glob, sys
label, k = sys.argv[1], int(sys.argv[2])
rates, done = [], 0
for f in glob.glob(f"/var/home/jordan/vsrl/runs/cap-{label}-*.jsonl"):
    first = last = None
    for line in open(f):
        if '"ev":"tick"' in line and "GameStatePlaying" in line:
            d = json.loads(line)
            if first is None: first = d
            last = d
    if first and last and last["t"] > first["t"]:
        rates.append((last["t"] - first["t"]) / (last["wall"] - first["wall"]))
        done += last["t"] >= 1500
tot = sum(rates)
print(f"{label}: {len(rates)}/{k} copies ran ({done} reached 25 min); per copy {tot/len(rates):.1f} game-s/s; total {tot:.0f} game-s/s = {tot*10:.0f} decisions/s at frame skip 6")
PY
