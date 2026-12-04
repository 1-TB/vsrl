# vsrl

An AI that taught itself to play Vampire Survivors.

It's a PPO agent (MaskablePPO from sb3-contrib) that plays through a BepInEx mod. The mod runs the game
headless, as fast as the CPU allows, and talks to the trainer over a local socket: the game sends what's
around the player, and the agent sends back a direction to move or which level-up to take. About 20 copies of
the game run side by side, all on one laptop CPU, with no GPU involved.

## How good is it?

| Model | Trained for | Plays | Result |
|---|---|---|---|
| v1 | 64M decisions | Antonio on Mad Forest, movement only | survives about 7.5 minutes |
| v2 | 137M decisions | Antonio on Mad Forest, moves and picks its own level-ups, with account upgrades | survives about 25 minutes on average and clears 30:00 in 2 out of 3 runs |

It also holds up on stages and characters it never trained on. An earlier v2 checkpoint averaged about
21 minutes across 5 stages and 4 characters.

Download v2 from [Releases](https://github.com/1-TB/vsrl/releases). Both models are also in `models/`, each with a `.json` that
lists its training settings.

## What's in here

- `mod/`: the BepInEx plugin (C#)
- `py/`: the environment, the trainer (`atrain.py`), a scripted teacher, evaluation, and a browser viewer to
  watch a model play (`watch.py`)
- `bin/`: launch scripts, benchmarks, and the exact command for every training run
- `dash/`: a training dashboard
- `history/`: settings and logs for every run, plus the dev log (`NIGHT-LOG.md`)

No game files are included; you need your own copy of the game.

## Running it

1. Copy the game to `~/vsrl/game`, install BepInEx 5.4.23.6 there, and build the mod into it:
   `dotnet build mod/VsRl -c Release -p:GameDir=$HOME/vsrl/game`
2. Set up Python: `python -m venv py/.venv && py/.venv/bin/pip install -r requirements.txt`
3. Train with a `bin/start-run*` script. `bin/start-run25` shows how to continue from a saved model.
