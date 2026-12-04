#!/usr/bin/env bash
# startstress.sh <tag> <launches> <parallel> [env...]: start game-dev copies for 20 s each and count startup crashes.
tag=$1; n=$2; par=$3; shift 3
export VSRL_GAME_DIR=$HOME/vsrl/game-dev "$@"
rm -f ~/vsrl/runs/ss-$tag-*
one() { VSRL_PORT=$((23100 + $1)) timeout -k 10 45 ~/vsrl/bin/vs-run-flatpak ss-$tag-$1 20 >/dev/null 2>&1; }
for ((k = 0; k < n; k += par)); do
  for ((j = k; j < k + par && j < n; j++)); do one $j & done
  wait
done
crash=$(grep -l "Caught fatal" ~/vsrl/runs/ss-$tag-*-unity.log 2>/dev/null | wc -l)
menu=$(grep -l "\"ev\":\"start\"" ~/vsrl/runs/ss-$tag-*.jsonl 2>/dev/null | wc -l)
echo "$tag: $n launches, $crash crashed, $menu reached start ($*)"
for f in $(grep -l "Caught fatal" ~/vsrl/runs/ss-$tag-*-unity.log 2>/dev/null); do echo "  $f: $(grep -A16 "Caught fatal" $f | grep -o "in [A-Za-z_.:<>]*VsRl[^ ]*\|in GC_[a-z_]*" | head -3 | tr "\n" " ")"; done
