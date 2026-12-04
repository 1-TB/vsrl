# sinceresume.py <jsonl...>: events after each copy's most recent "start" (link_lost, summary reasons, crashes)
import json, sys, collections
c = collections.Counter(); n = 0
for f in sys.argv[1:]:
    L = []
    for line in open(f):
        try: L.append(json.loads(line))
        except Exception: pass
    st = [k for k, e in enumerate(L) if e.get("ev") == "start" and e.get("gfx") == "Null"]
    if not st: continue
    n += 1
    for e in L[st[0]:]:
        if e.get("ev") in ("link_lost", "summary", "stuck", "start"):
            c[e["ev"] + (":" + e.get("why", "") if e.get("ev") == "summary" else "")] += 1
print(f"{n} copies with headless starts; events since first headless start: {dict(c)}")
