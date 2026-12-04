import re, sys
txt = open(sys.argv[1]).read()
rows = []
for b in txt.split("-----------------------------"):
    d = dict(re.findall(r"\|\s+(\w+)\s+\|\s+([-\d.e+]+)\s+\|", b))
    if "total_timesteps" in d and "survived_mean" in d:
        rows.append(d)
print(len(rows), "updates; last steps", rows[-1]["total_timesteps"])
step = max(1, len(rows) // 12)
for d in rows[::step] + rows[-1:]:
    print(f'{int(d["total_timesteps"]):>9,}  t={int(d["time_elapsed"]):>6}s  survived {float(d["survived_mean"]):6.0f}  died {float(d.get("died_frac", "nan")):.2f}  level {float(d.get("level_mean", "nan")):5.1f}  entropy {d.get("entropy_loss", "?")}')
a, b = rows[-40], rows[-1]
print("last-40-update decisions/s:", round((float(b["total_timesteps"]) - float(a["total_timesteps"])) / (float(b["time_elapsed"]) - float(a["time_elapsed"]))))
