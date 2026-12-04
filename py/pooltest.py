# pooltest.py <slots> <spares> <seconds>: start an AsyncPool (parallel launch), play random legal actions, recycle
# every game after each run (background relaunch), and report launch time, runs, relaunches and the longest stall.
import sys, time, numpy as np
from apool import AsyncPool
from vsenv2 import N_ACTIONS_PICK
slots, spares, secs = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
t0 = time.time()
pool = AsyncPool(n_slots=slots, spares=spares, base_port=23300, recycle_every=int(sys.argv[4]) if len(sys.argv) > 4 else 1, tag="pt-", levelup="agent",
                 extra_env={"VSRL_OBS": "4", "VSRL_UNLOCK": "base"}, enc=4, n_actions=N_ACTIONS_PICK)
print(f"pool up in {time.time() - t0:.1f} s", flush=True)
pool.start()
print(f"all slots at a run start after {time.time() - t0:.1f} s", flush=True)
rng = np.random.default_rng(0)
t1 = last = time.time(); steps = runs = 0; worst = slowest = 0.0
while time.time() - t1 < secs:
    for i in pool.ready_slots():
        legal = np.flatnonzero(pool.cur_mask[i])
        pool.send(i, int(rng.choice(legal)))
    tp = time.time(); trs = pool.poll(timeout=0.05); slowest = max(slowest, time.time() - tp)
    now = time.time()
    if trs:
        worst = max(worst, now - last); last = now
    steps += len(trs); runs += sum(t.done for t in trs)
print(f"{steps} steps in {secs:.0f} s ({steps / secs:.0f}/s), {runs} runs ended, stats {pool.stats}, longest gap between steps {worst:.2f} s, slowest poll() {slowest * 1000:.0f} ms", flush=True)
pool.close()
