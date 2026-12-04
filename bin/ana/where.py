# where.py <seconds>: system-wide CPU by process name, and for game main threads / the trainer's main thread the share
# of wall time spent running, waiting for a CPU (run queue) and blocked (waiting on I/O, i.e. the other side).
import os, sys, time, collections
secs = float(sys.argv[1]); hz = os.sysconf("SC_CLK_TCK")

def snap():
    procs, mains = {}, {}
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            st = open(f"/proc/{p}/stat").read()
            comm = st[st.index("(") + 1:st.rindex(")")]
            f = st[st.rindex(")") + 2:].split()
            procs[p] = (comm, int(f[11]) + int(f[12]))
            cmd = open(f"/proc/{p}/cmdline", "rb").read().decode(errors="replace")
            if "VampireSurvivors.exe" in cmd and "-screen-width" in cmd or "atrain.py" in cmd:
                run, wait, _ = map(int, open(f"/proc/{p}/task/{p}/schedstat").read().split())
                mains[p] = ("trainer" if "atrain.py" in cmd else "game", run, wait)
        except (OSError, ValueError):
            pass
    return procs, mains

a, am = snap(); t0 = time.time(); time.sleep(secs); b, bm = snap(); dt = time.time() - t0
by = collections.Counter()
for p, (comm, t) in b.items():
    if p in a:
        by[comm] += (t - a[p][1]) / hz / dt * 100
print(f"total {sum(by.values()):.0f}% of {os.cpu_count() * 100}%")
for comm, v in by.most_common(10):
    print(f"  {v:6.0f}%  {comm}")
agg = collections.defaultdict(list)
for p, (kind, run, wait) in bm.items():
    if p in am:
        agg[kind].append(((run - am[p][1]) / 1e9 / dt, (wait - am[p][2]) / 1e9 / dt))
for kind, v in agg.items():
    r = sum(x[0] for x in v) / len(v); w = sum(x[1] for x in v) / len(v)
    print(f"{kind} main thread ({len(v)}): running {100 * r:.0f}%, waiting for a CPU {100 * w:.0f}%, blocked/idle {100 * (1 - r - w):.0f}%")
