# prof.py <jsonl...>: average the mod's "profile" events (VSRL_PROFILE=1): ms per frame by player-loop stage,
# the mod's own work, and the link (build obs / send / wait for the trainer) on decision frames.
import json, sys, collections
stage, plug, link, n = collections.Counter(), collections.Counter(), collections.Counter(), 0
for f in sys.argv[1:]:
    for l in open(f):
        if '"ev":"profile"' not in l:
            continue
        try:
            e = json.loads(l)
        except Exception:
            continue
        n += 1
        stage.update(e.get("ms_per_frame", {})); plug.update(e.get("plugin_ms", {})); link.update(e.get("link_ms", {}))
print(f"{n} reports; ms per frame (averaged over reports)")
tot = sum(stage.values()) / n
print(f"  all stages: {tot:.3f} ms/frame (top 14 stages only)")
for k, v in stage.most_common(14):
    print(f"  {v / n:7.3f}  {100 * v / n / tot:4.0f}%  {k}")
print("  mod:  " + "  ".join(f"{k} {v / n:.3f}" for k, v in plug.items()))
print("  link: " + "  ".join(f"{k} {v / n:.3f}" for k, v in link.items()))
