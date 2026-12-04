"""evalmatrix.py <model.zip> <out.jsonl> [passes] [port]: how well a model plays stages and characters it never trained
on. Plays the model (sampled, as in training: enc 4, mod encoding, agent level-ups with pick outputs, runs cut at
30:00) on every STAGES x CHARACTERS combination, one game-dev copy at a time (relaunched for each combination, since
the stage and character are set at launch), with the user's 27 account-upgrade ranks. Goes over the whole matrix
<passes> times, so early results already cover every combination. Appends one JSON line per finished run to
<out.jsonl> (re-running resumes: combinations already played in a pass are skipped). Waits while the machine has
less than MIN_FREE_GB of available memory, so it never squeezes the training copies."""
import json, os, sys, time
sys.path.insert(0, os.path.expanduser("~/vsrl/py"))
from apool import AsyncPool
from vsenv2 import RewardCfg, N_ACTIONS_PICK
from atrain import NumpyActor
from sb3_contrib import MaskablePPO

STAGES = ["FOREST", "LIBRARY", "WAREHOUSE", "TOWER", "CHAPEL"]
CHARACTERS = ["ANTONIO", "IMELDA", "GENNARO", "CIRO"]  # whip, magic wand, knife, fire wand (CIRO = Arca)
POWERUPS = "POWER:5,MOVESPEED:2,DURATION:1,SPEED:1,REGEN:4,GREED:2,MAGNET:2,COOLDOWN:1,MAXHEALTH:3,LUCK:1,ARMOR:1,AREA:1,AMOUNT:1,GROWTH:2"
MIN_FREE_GB = 2.5


def mem_available_gb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    return 0.0


def main():
    model_path, out = os.path.realpath(sys.argv[1]), os.path.expanduser(sys.argv[2])
    passes = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    port = int(sys.argv[4]) if len(sys.argv) > 4 else 23600
    model = MaskablePPO.load(model_path, device="cpu")
    actor = NumpyActor(model.policy)
    done_counts = {}
    if os.path.exists(out):
        for line in open(out):
            r = json.loads(line)
            k = (r["stage"], r["character"])
            done_counts[k] = done_counts.get(k, 0) + 1
    for p in range(passes):
        for stage in STAGES:
            for ch in CHARACTERS:
                if done_counts.get((stage, ch), 0) > p:
                    continue
                while mem_available_gb() < MIN_FREE_GB:
                    print(f"waiting: {mem_available_gb():.1f} GB available", flush=True)
                    time.sleep(30)
                extra = {"VSRL_GAME_DIR": os.path.expanduser("~/vsrl/game-dev"), "VSRL_UNLOCK": "base", "VSRL_OBS": "4",
                         "VSRL_STAGE": stage, "VSRL_CHARACTER": ch, "VSRL_POWERUPS": POWERUPS}
                pool = AsyncPool(n_slots=1, spares=0, frame_skip=6, base_port=port, reward_cfg=RewardCfg(),
                                 recycle_every=10**6, tag="ev-", levelup="agent", extra_env=extra, enc=4,
                                 n_actions=N_ACTIONS_PICK)
                t0, rec = time.time(), None
                try:
                    pool.start()
                    while rec is None:
                        for i in pool.ready_slots():
                            a, _, _ = actor.act(pool.cur_obs[i:i + 1], pool.cur_mask[i:i + 1])
                            pool.send(i, int(a[0]))
                        for tr in pool.poll(0.5):
                            if tr.done or tr.truncated:
                                v = tr.info.get("vs", {})
                                rec = {"model": model_path, "pass": p + 1, "stage": stage, "character": ch,
                                       "survived": round(float(v.get("survived", 0)), 1), "cleared": bool(tr.truncated),
                                       "level": v.get("level"), "kills": v.get("kills"), "wall_s": round(time.time() - t0),
                                       "end": time.time()}
                finally:
                    pool.close()
                with open(out, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                done_counts[(stage, ch)] = done_counts.get((stage, ch), 0) + 1
                print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
