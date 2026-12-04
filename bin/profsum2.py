import json, glob, sys, collections
pat = sys.argv[1]; top = int(sys.argv[2]) if len(sys.argv) > 2 else 30
B = collections.defaultdict(collections.Counter); C = collections.defaultdict(collections.Counter); N = collections.Counter()
for f in glob.glob(pat):
    for line in open(f):
        if '"ev":"profile_update"' not in line:
            continue
        d = json.loads(line); k = min(int(d["t"]) // 600, 2)
        for name, v in d["ms_calls_per_frame"].items():
            B[k][name] += v[0]; C[k][name] += v[1]
        N[k] += 1
for k in sorted(B):
    n = N[k]
    print("== game min %d-%d (%d samples): ms per frame [calls per frame], inclusive" % (k * 10, k * 10 + 10, n))
    for name, ms in B[k].most_common(top):
        print("  %-62s %6.3f  [%7.1f]" % (name.replace("VampireSurvivors.", ""), ms / n, C[k][name] / n))
