#!/usr/bin/env bash
# Root setup of a RunPod CPU pod (runpod/base:2.1.1-ubuntu2404) for offline training: no Steam client (the mod's
# VSRL_OFFLINE=1 login), a shared virtual display, the game's runtime libraries, and a Python 3.13 env matching
# FlowZ's (torch 2.15.0 CPU, SB3 / sb3-contrib 2.9.2, gymnasium 1.4.0, numpy 2.5.5, tensorboard 2.21.0).
set -euxo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get install -y -q --no-install-recommends xvfb x11-utils rsync psmisc procps file ca-certificates curl python3 \
  libgl1 libglu1-mesa libegl1 libx11-6 libxext6 libxcursor1 libxrandr2 libxinerama1 libxi6 libxss1 libxxf86vm1 \
  libasound2t64 libpulse0 libgtk-3-0t64 libudev1 libvulkan1 libnss3 libgbm1
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=$HOME/.local/bin:$PATH
mkdir -p ~/vsrl/py ~/vsrl/bin ~/vsrl/runs ~/vsrl/train ~/vsrl/profile/config
uv venv -p 3.13 ~/vsrl/py/.venv
uv pip install -p ~/vsrl/py/.venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
uv pip install -p ~/vsrl/py/.venv/bin/python stable-baselines3==2.9.2 sb3-contrib==2.9.2 gymnasium==1.4.0 numpy==2.5.5 tensorboard==2.21.0
~/vsrl/py/.venv/bin/python -c "import torch, sb3_contrib; print('python env ok', torch.__version__)"
pgrep -x Xvfb >/dev/null || (setsid nohup Xvfb :99 -screen 0 1280x800x24 -nolisten tcp > ~/xvfb.log 2>&1 < /dev/null &)
echo "setup done"
