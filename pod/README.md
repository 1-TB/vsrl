# RunPod trial scripts (2026-12-03)

Tried on a 32-vCPU cpu3c pod (AMD EPYC 7702P, US-MO-1, $0.96/h); pod deleted after ~10 min.

UPDATE (same evening): the user authorized running their own copy on the pod without Steam (kept on the pod only, deleted
with it; the user says Poncle's owner is OK with it). The mod's VSRL_OFFLINE=1 (default off; never set on FlowZ) does
that: see Plugin.cs header. pod-setup-offline.sh + vs-run-pod + start-run24p are the Steam-free setup; the Steam/noVNC
scripts (pod-setup.sh, user-setup.sh, pod-display) are no longer used. Benchmark a pod's CPU before copying anything:
an oversold host was 33x slower per core.

Original finding: Vampire Survivors does not run without a logged-in Steam client. SteamworksAccount.LoginAsync calls
SteamClient.Init, which throws "SteamApi_Init returned false ... Steam isn't running ... Don't own App ID"; the game
then sits at its start screen. Working around that would mean defeating the game's Steam ownership check: not done.
The user does not want their own Steam account on a pod, so cloud training needs a separate Steam account that owns
the game (logged in once over the password-protected noVNC view that pod-display sets up).

- pod-setup.sh   root: i386 + Steam client (steam-installer), Xvfb, x11vnc/noVNC, game runtime libs, user "vs"
- user-setup.sh  user vs: uv + Python 3.13 venv matching FlowZ (torch 2.15.0 CPU, SB3/sb3-contrib 2.9.2, ...)
- pod-display    user vs: Xvfb :99 + Steam + noVNC on 6080 (VNC_PW), `pod-display vnc-off` after login
- vs-run-pod     VSRL_VS_RUN for the pod: shared display :99, Doorstop env as in vs-run-flatpak, -nographics
- start-run24p   run24 continued (--resume) with run24's settings; SLOTS/SPARES override copy counts
Copying the game from FlowZ (2.1 GB) took 24 s with rsync.
