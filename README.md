# vsrl: reinforcement learning on Vampire Survivors

A MaskablePPO agent that plays Vampire Survivors. It drives headless copies of the game through a
BepInEx mod and a lockstep TCP link. The game itself runs unmodified (Unity, Mono on Linux); the mod only
patches it at runtime. **This repo contains no game files, no decompiled game code and no BepInEx
binaries**: you need your own copy of the game.

## Results

| Model | Decisions trained | What it plays | Training-game result |
|---|---|---|---|
| `models/64.2M-v1.zip` | 64,188,506 | Antonio, Mad Forest, movement only (the mod picks level-ups), no account upgrades | 7:32 mean survival, 22% of games past 10:00 |
| `models/137.0M-v2.zip` | 137,016,874 | Antonio, Mad Forest, movement + level-up picks, the 27 account PowerUp ranks of a real save | 24:46 mean survival, 68% of runs reach 30:00 |

Each `.json` next to a model lists its lineage (steps per run), observation encoder, rewards and settings.
`eval/run24.jsonl` is a stage x character check of an earlier v2-line model (run24 at 4.1M; 32 of 60
planned runs): 21 min mean survival, 10 of 32 runs cleared 30:00, on stages and characters it never
trained on.

Throughput on one 12-core / 24-thread machine (Ryzen AI Max 390, 30 GB RAM): ~1,000 decisions/s with
21 game copies at 30 game frames/s (run25), 710-780 at 60 frames/s (run24).

## Layout

| Folder | Contents |
|---|---|
| `mod/VsRl/` | The BepInEx 5 plugin (C#). Speed (fixed step `VSRL_STEP`, frame skip, no drawing, stripped HUD/audio), the link to the trainer (`BotLink.cs`), observation encoder v4 computed in the game (`Obs4.cs`, 1,369 features), level-up decisions, isolated profile (the real save is never written), account upgrades (`VSRL_POWERUPS`), stage/character (`VSRL_STAGE`, `VSRL_CHARACTER`), god mode for benchmarks, profilers (`VSRL_PROFILE` 1-4), and a no-Steam mode (`VSRL_OFFLINE=1`, only for rented machines). Settings are documented at the top of `Plugin.cs`. |
| `py/` | `vsenv2.py` (observations, masks, rewards, game process), `apool.py` (asynchronous pool of game copies, background relaunches), `atrain.py` (the trainer: async MaskablePPO with numpy acting), `train2.py` (older synchronous trainer), `teacher.py` + `bc.py` (scripted teacher and behaviour cloning), `evalmatrix.py` (stage x character evaluation), `watch.py` + `watch.html` (watch any checkpoint play in a browser), recording and test scripts. |
| `bin/` | Launchers (`vs-run` for a desktop with sway, `vs-run-flatpak` for Flatpak Steam), `start-runN` (the exact command of every run), throughput benchmarks (`capbench.sh`, `fpsbench.sh`), `watch-server`, and analysis helpers. |
| `dash/` | Read-only training dashboard (`server.py`, port 8077) and its systemd user unit. |
| `pod/` | Setup for a rented RunPod CPU machine (offline game copy, Xvfb, Python). |
| `history/` | Every run's `run.json` (all settings) and `train.log` (all metrics), plus `NIGHT-LOG.md`, the detailed work log. |

## Setup (as used)

The scripts expect the repo at `~/vsrl`, with these local, git-ignored folders next to the code:

- `game/`: a copy of the Steam install (a btrfs reflink: `cp -a --reflink=always`) with BepInEx 5.4.23.6
  (Linux x64) and `VsRl.dll` in `BepInEx/plugins/` (`mod/BepInEx.cfg` is the config the copies ran with).
  Never mod the Steam install itself.
- `py/.venv`: Python 3.13 with `requirements.txt` (CPU torch).
- `train/`, `runs/`: checkpoints and per-game logs written by the trainer and games.

Build the mod with the .NET SDK, pointing `GameDir` at the game copy (for the game's reference DLLs):

    dotnet build mod/VsRl -c Release -p:GameDir=$HOME/vsrl/game

Start a run with a `bin/start-runN` script as a template, e.g. `bin/start-run25` (resumes from a model
with `--resume`) or `bin/start-run24` (`--init` from a model). Stop with `kill $(cat train/<run>/pid)`:
the trainer saves `interrupted.zip`. To continue from v2:

    py/.venv/bin/python -u py/atrain.py --name run26 --resume models/137.0M-v2.zip ...   # flags as in bin/start-run25

One Steam account can run the game on one PC at a time, so don't train on two machines with the same
account.
