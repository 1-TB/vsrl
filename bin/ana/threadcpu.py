# threadcpu.py <seconds> <cmdline-substring>: CPU by thread name, summed over all matching processes
import os, sys, time, collections
secs, pat = float(sys.argv[1]), sys.argv[2]
hz = os.sysconf("SC_CLK_TCK")

def snap():
    d = {}
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            cmd = open(f"/proc/{p}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if pat not in cmd or "threadcpu" in cmd:
            continue
        for t in os.listdir(f"/proc/{p}/task"):
            try:
                st = open(f"/proc/{p}/task/{t}/stat").read()
                comm = st[st.index("(") + 1:st.rindex(")")]
                f = st[st.rindex(")") + 2:].split()
                d[(p, t)] = (comm, int(f[11]) + int(f[12]))
            except (OSError, ValueError):
                pass
    return d

a = snap(); time.sleep(secs); b = snap()
by = collections.Counter(); procs = set()
for k, (comm, t1) in b.items():
    if k in a:
        by[comm] += (t1 - a[k][1]) / hz / secs * 100
        procs.add(k[0])
tot = sum(by.values())
print(f"{len(procs)} processes, total {tot:.0f}% CPU ({tot / max(len(procs), 1):.0f}% each)")
for comm, v in by.most_common(12):
    print(f"  {v:6.0f}%  {comm}")
