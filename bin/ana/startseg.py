# startseg.py <jsonl...>: what each game copy logged between its second-to-last and last start
import json, sys
for f in sys.argv[1:]:
    L = []
    for line in open(f):
        try: L.append(json.loads(line))
        except Exception: pass
    st = [k for k, e in enumerate(L) if e.get("ev") == "start"]
    if len(st) < 2:
        print(f, "starts", len(st)); continue
    seg = L[st[-2]:st[-1]]
    evs = [e["ev"] for e in seg]
    print(f"{f.split('/')[-1]:16s} gfx={seg[0].get('gfx')!s:10s} clock={'game_clock' in evs!s:5s} screen={'nogfx_screen' in evs!s:5s} events={len(seg):3d} last={evs[-1]}")
