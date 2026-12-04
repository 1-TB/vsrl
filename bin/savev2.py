import json, os, re, shutil, zipfile, hashlib
T = os.path.expanduser("~/vsrl/train")
def steps(f):
    with zipfile.ZipFile(os.path.join(T, f)) as z:
        return json.loads(z.read("data"))["num_timesteps"]
v1 = json.load(open(os.path.join(T, "models/64.2M-v1.json")))
r24, r24p, best = steps("run24/interrupted.zip"), steps("run24p/interrupted.zip"), steps("run25/best-25.0M.zip")
lineage = [["64.2M-v1", "run18 final; run19 started from it (run18/stopped-for-run19.zip, since deleted)", v1["decisions"]],
           ["run19", steps("run19/stopped-for-run20.zip")], ["run20", steps("run20/stopped-for-run21.zip")],
           ["run21", steps("run21/paused-1203-1534.zip")], ["run22", steps("run22/stopped-for-run23.zip")],
           ["run23", steps("run23/stopped-for-run24.zip")], ["run24", r24], ["run24p", r24p - r24],
           ["run25", best - r24p]]
total = sum(x[-1] for x in lineage)
name = f"{total / 1e6:.1f}M-v2"
# training-game stats over the 60 updates ending at the best checkpoint's window (run25 log)
rows = []
for b in open(os.path.join(T, "run25/train.log")).read().split("-----------------------------"):
    d = dict(re.findall(r"\|\s+(\w+)\s+\|\s+([-\d.e+]+)\s+\|", b))
    if "total_timesteps" in d and "survived_mean" in d:
        rows.append(d)
end = max(i for i, d in enumerate(rows) if int(d["total_timesteps"]) <= 25_533_440) + 1
w = rows[end - 60:end]
m = lambda k: sum(float(d[k]) for d in w) / len(w)
surv = m("survived_mean")
info = {"name": name, "decisions": total,
        "about": "Antonio, Mad Forest, movement + level-up picks by the policy (pick outputs, 13 actions), with the user's 27 "
                 "account PowerUp ranks. run25 checkpoint ppo_24982720 (its best stretch; run25 slipped afterwards and was "
                 "stopped at 34.3M), saved 2026-12-04.",
        "lineage": lineage,
        "settings": {"enc": 4, "levelup": "agent", "pick_outputs": True, "unlock": "base",
                     "powerups": "POWER:5,MOVESPEED:2,DURATION:1,SPEED:1,REGEN:4,GREED:2,MAGNET:2,COOLDOWN:1,MAXHEALTH:3,LUCK:1,ARMOR:1,AREA:1,AMOUNT:1,GROWTH:2",
                     "frame_skip": 3, "step": 0.033333335,
                     "step_note": "run19-run24p trained at 1/60 x frame skip 6; run25 at 1/30 x 3 (same 10 decisions per game-second)",
                     "gamma": 0.9995,
                     "rewards": "alive 0.1/s + 0.1/s x HP fraction, progress 27/level, kill 0.03, damage 200 per HP bar for the first 300 s "
                                "then 30, heal 10 per HP bar, death 50, chest 12, evo 10, normalised reward clip 100"},
        "eval": f"training games, run25's 60 updates ending at 25.5M: {int(surv // 60)}:{int(surv % 60):02d} mean survival, "
                f"{1 - m('died_frac'):.0%} of runs reached 30:00 (died {m('died_frac'):.2f}), level {m('level_mean'):.1f}, kills {m('kills_mean'):.0f}"}
dst = os.path.join(T, "models", name + ".zip")
assert not os.path.exists(dst), dst
shutil.copy2(os.path.join(T, "run25/best-25.0M.zip"), dst)
with open(os.path.join(T, "models", name + ".json"), "w") as f:
    f.write(json.dumps(info, indent=1))
same = hashlib.sha256(open(dst, "rb").read()).digest() == hashlib.sha256(open(os.path.join(T, "run25/best-25.0M.zip"), "rb").read()).digest()
print(json.dumps(info, indent=1)); print("copy identical:", same)
