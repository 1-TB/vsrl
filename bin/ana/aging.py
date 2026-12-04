"""Game-side checks on a run's per-slot logs: does episode quality depend on how many episodes the game process has played
since it (re)started (aging), or on the slot? Usage: aging.py <run> [<run> ...]"""
import glob, json, os, sys
from collections import defaultdict
import numpy as np

by_k, by_slot = defaultdict(list), defaultdict(list)
for run in sys.argv[1:]:
    for f in glob.glob(os.path.expanduser(f"~/vsrl/runs/{run}-*.jsonl")):
        slot, k = os.path.basename(f)[len(run) + 1:-6], 0
        if not slot.isdigit():
            continue
        for line in open(f, errors="replace"):
            if '"ev":"start"' in line:
                k = 0
            elif '"ev":"episode"' in line:
                e = json.loads(line)
                k += 1
                row = (e["t"], e["level"], e["kills"])
                by_k[min((k - 1) // 10, 6)].append(row)
                by_slot[int(slot)].append(row)
def show(label, rows):
    a = np.array(rows, float)
    print(f"  {label:>10}  n {len(a):4d}  survived {a[:,0].mean():5.0f}s ± {a[:,0].std()/np.sqrt(len(a)):3.0f}  level {a[:,1].mean():5.2f}  kills {a[:,2].mean():4.0f}")
print("by episode number since the game process started:")
for b in sorted(by_k):
    show(f"{b*10+1}-{b*10+10}" if b < 6 else "61+", by_k[b])
print("by slot:")
for s in sorted(by_slot):
    show(f"slot {s}", by_slot[s])
