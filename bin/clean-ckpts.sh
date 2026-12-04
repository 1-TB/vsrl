#!/usr/bin/env bash
# Delete model checkpoints (*.zip) and return-stat pickles outside train/models and the running run19.
# Usage: clean-ckpts.sh [--delete]   (default: dry run, prints counts and a sample)
set -euo pipefail
V=$(realpath "$HOME/vsrl")
list() {
  find "$V/train" "$V/runs/evals" \( -name '*.zip' -o -name 'ret_rms*.pkl' \) \
       -not -path "$V/train/run19/*" -not -path "$V/train/run20/*" -not -path "$V/train/models/*" -print
}
echo "files: $(list | wc -l), $(list | xargs -r du -cb | tail -1 | cut -f1 | awk '{printf "%.2f GB", $1/1e9}')"
list | sed "s#$V/##" | head -3 || true
if [ "${1:-}" = --delete ]; then
  list | xargs -r rm -f
  find "$V/train" -type d -empty -delete
  echo "after: $(list | wc -l) left; models: $(ls "$V/train/models" | tr '\n' ' '); run19 ckpts: $(ls "$V/train/run19/ckpt" 2>/dev/null | wc -l)"
  du -sh "$V/train"
fi
