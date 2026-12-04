# profupd.py <jsonl...>: average the "profile_update" events (VSRL_PROFILE>=2): ms and calls per frame per Update method
import json, sys, collections
ms, calls, n = collections.Counter(), collections.Counter(), 0
for f in sys.argv[1:]:
    for l in open(f):
        if '"ev":"profile_update"' not in l:
            continue
        try:
            e = json.loads(l)
        except Exception:
            continue
        n += 1
        for k, (m, c) in e.get("ms_calls_per_frame", {}).items():
            ms[k] += m; calls[k] += c
print(f"{n} reports; ms per frame, calls per frame (top 20 per report, averaged over reports)")
for k, v in ms.most_common(25):
    print(f"  {v / n:7.3f} ms  {calls[k] / n:7.1f} calls  {k}")
