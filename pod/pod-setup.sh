#!/usr/bin/env bash
# Root setup of the RunPod trial pod (runpod/base:2.1.1-ubuntu2404): user "vs" (Steam refuses to run as root), the
# Steam client, a virtual display plus VNC/noVNC for the one-time Steam login, the game's runtime libraries.
set -euxo pipefail
export DEBIAN_FRONTEND=noninteractive
if [ -f /etc/apt/sources.list.d/ubuntu.sources ]; then
  sed -i 's/^Components: .*/Components: main restricted universe multiverse/' /etc/apt/sources.list.d/ubuntu.sources
fi
dpkg --add-architecture i386
apt-get update -q
echo steam steam/question select "I AGREE" | debconf-set-selections
echo steam steam/license note '' | debconf-set-selections
apt-get install -y -q --no-install-recommends \
  xvfb x11vnc novnc websockify xdotool imagemagick x11-utils rsync psmisc procps dbus-x11 file \
  ca-certificates curl xz-utils zstd python3 \
  libgl1 libglu1-mesa libegl1 libx11-6 libxext6 libxcursor1 libxrandr2 libxinerama1 libxi6 libxss1 libxxf86vm1 \
  libasound2t64 libpulse0 libgtk-3-0t64 libudev1 libvulkan1 libnss3 libgbm1
apt-get install -y -q steam-installer
id vs >/dev/null 2>&1 || useradd -m -s /bin/bash vs
install -d -m 700 -o vs -g vs /home/vs/.ssh
cp /root/.ssh/authorized_keys /home/vs/.ssh/authorized_keys
chown vs:vs /home/vs/.ssh/authorized_keys && chmod 600 /home/vs/.ssh/authorized_keys
echo "root setup done"
