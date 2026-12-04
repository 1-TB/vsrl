#!/usr/bin/env bash
# User "vs": Python 3.13 env matching FlowZ's (torch 2.15.0 CPU, SB3 2.9.2, sb3-contrib 2.9.2, gymnasium 1.4.0,
# numpy 2.5.5, tensorboard 2.21.0) and the ~/vsrl layout the scripts expect.
set -euxo pipefail
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=$HOME/.local/bin:$PATH
mkdir -p ~/vsrl/py ~/vsrl/bin ~/vsrl/runs ~/vsrl/train ~/vsrl/profile/config
uv venv -p 3.13 ~/vsrl/py/.venv
uv pip install -p ~/vsrl/py/.venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
uv pip install -p ~/vsrl/py/.venv/bin/python stable-baselines3==2.9.2 sb3-contrib==2.9.2 gymnasium==1.4.0 numpy==2.5.5 tensorboard==2.21.0
~/vsrl/py/.venv/bin/python -c "import torch, sb3_contrib; print('python env ok', torch.__version__)"
