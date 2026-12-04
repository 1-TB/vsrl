// VsRl: Vampire Survivors reinforcement-learning harness (BepInEx 5 plugin).
//
// It:
//   * isolates the bot from the real profile: saves go to the game's own in-memory DummyStorage and
//     achievements to DummyAchievementsManager (Steam login itself is untouched),
//   * locks each frame to a fixed slice of game time (Time.captureDeltaTime) with the frame cap off,
//     so the game runs as fast as the CPU allows while behaving per-frame like normal 60 fps play,
//   * auto-starts a run (Antonio and Mad Forest unless VSRL_CHARACTER / VSRL_STAGE), auto-picks level-ups, dismisses other popups,
//   * logs throughput (frames/s, game-seconds per real second) and game state as JSON lines.
//
// Settings come from environment variables so several instances can run side by side:
//   VSRL_STEP      game seconds per frame (default 1/60; 0 = leave Unity's timing alone)
//   VSRL_GOD       1 = player can't die (for measuring late-game load)
//   VSRL_QUIT_AT   quit after this many survived game seconds (0 = never)
//   VSRL_LOG       JSON-lines output path (default ~/vsrl/runs/bench-<pid>.jsonl)
//   VSRL_MUTE      1 (default) = mute audio
//   VSRL_RENDER    0 = disable all cameras (no world rendering; game logic still runs)
//   VSRL_RENDER_EVERY  render/present only every Nth frame during play; 0 = never (logic still runs every frame)
//   VSRL_GAME_CLOCK 1 (default with a fixed step) = UI wall-clock reads follow game time (see GameClock)
//   VSRL_XP_MULT   >0 = override the XP multiplier (testing: forces frequent level-up popups)
//   VSRL_LEVELUP   evo (default) | weapons | first | agent (trainer decides; needs VSRL_OBS=2)
//   VSRL_OBS       1 (default) | 2 | 3 (encoded features) | 4 (v3 + walls, weapons, enemy stats...): see BotLink, Obs4
//   VSRL_OBS_CHECK 1 = with VSRL_OBS=3/4, also send the raw v2 message (encoder test)
//   VSRL_OBS4_DEBUG 1 = log an obs4 summary line every 600 observations
//   VSRL_HEADLESS  1 = private headless display (set by vs-run); enables VSRL_STRIP
//   VSRL_STRIP     1 (default) = in headless copies, HUD canvases, audio, UI raycasts and input
//                  polling are off during normal play (see Strip)
//   VSRL_RECORD    path: record a human's play (v2 observations + the human's move every frame-skip
//                  frames); runs restart automatically like in bot mode
//   VSRL_FPS_CAP   >0 = cap frames per second (recording: real-time 60 fps with the fixed step)
//   VSRL_KSM_SELF  1 = opt this process into kernel same-page merging itself (for launchers that can't wrap
//                  the game, e.g. inside the Flatpak Steam sandbox); needs /sys/kernel/mm/ksm/run = 1
//   VSRL_UNLOCK    base = unlock the classic base-game weapons and their evolution passives in the bot's
//                  in-memory profile at every run start (a fresh save has almost none, so no evolutions)
//   VSRL_POWERUPS  "TYPE:rank,..." (e.g. POWER:5,MAXHEALTH:3) = PowerUp-shop ranks in the bot's in-memory profile,
//                  set at every run start (a fresh save has none); empty (default) = leave the profile alone
//   VSRL_BEGINNERS_LUCK 6 (default) = the save's rigged first chests are used up; -1 = leave the game's counter
//   VSRL_STAGE     StageType name of the stage to start (default FOREST, Mad Forest; e.g. LIBRARY, WAREHOUSE, TOWER,
//                  CHAPEL). An unknown name falls back to FOREST; the start_run event reports the stage used
//   VSRL_CHARACTER CharacterType name of the character (default ANTONIO; e.g. IMELDA, GENNARO, CIRO = Arca). It is
//                  added to the bot's in-memory profile's unlocked/bought characters; unknown names fall back to ANTONIO
//   VSRL_OFFLINE   1 = no Steam client (rented cloud machine running the user's own copy; Poncle OK per the user,
//                  2026-12-03): skip the game's early SteamClient.Init and take the offline branch SteamworksAccount.
//                  LoginAsync has for a failed SteamAPI_Init (local user, LoginState.LoggedIn). Default 0: the normal
//                  Steam login, as on FlowZ. Never set it on a machine with the user's Steam client
//   VSRL_QUEUED    QualitySettings.maxQueuedFrames (frames the CPU may run ahead of the GPU)
//   VSRL_PORT      >0 = bot mode: lockstep link to the trainer on 127.0.0.1:PORT (see BotLink)
//   VSRL_FRAME_SKIP frames per agent decision in bot mode (default 4)
//   VSRL_FREEZE_PROFILE 1 (default) = block achievement unlocks so runs stay comparable
//   VSRL_COSMETIC_OFF 1 (default) = damage numbers, flashing VFX and screen shake off (cheaper frames)

using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using BepInEx;
using HarmonyLib;
using UnityEngine;
using VampireSurvivors;
using VampireSurvivors.Data;
using VampireSurvivors.Framework;
using VampireSurvivors.Framework.Platforms;
using VampireSurvivors.Framework.DLC;
using VampireSurvivors.Framework.Platforms.SteamworksIntegration;
using VampireSurvivors.Signals;
using VampireSurvivors.UI;
using Debug = UnityEngine.Debug;

namespace VsRl
{
    [BepInPlugin("vsrl.bot", "VsRl", "0.7.0")]
    public class Plugin : BaseUnityPlugin
    {
        internal static Plugin Instance;

        static float Step;
        static bool God;
        static float QuitAt;
        static bool Mute;
        static bool Render;
        static int Queued;
        static int RenderEvery;
        internal static bool FreezeProfile;
        static bool CosmeticOff;
        static bool MemReportOn; int _memStage;
        static float XpMult; bool _clockChecked;
        // The save's Beginner's Luck counter rigs the first 6 chests a save ever opens (levels 1,1,2,1,1,3), and the
        // isolated in-memory save starts at 0 in every new process, so the first one or two runs of each game copy got
        // those chests and played a stronger game (run22: 9.5 vs 8.4 min, kills +40%). Set at the start of every run:
        // 6 = used up, as on any save past its first chests (default); -1 leaves the game's counter alone.
        static int BeginnersLuck;
        static bool Headless, StripOn; static int FpsCap; static string Unlock, PowerUps; static bool _powerUpsLogged; static StageType Stage = StageType.FOREST; static bool StageOk = true;
        static CharacterType Character = CharacterType.ANTONIO; static bool CharOk = true;
        public static bool Offline, OfflineSkipInit;
        bool _stripNow; readonly System.Collections.Generic.List<Canvas> _strippedCanvases = new System.Collections.Generic.List<Canvas>();
        static BinaryWriter _rec; static bool Recording => _rec != null;
        int _episode, _playFrame; bool _episodeActive;
        static bool Profile;
        static int ProfileLevel;
        bool _updProfInstalled;
        long _secApply, _secDrive, _secReport, _secN;
        double _lastProfileWall;
        int _renderCheck;
        static StreamWriter _log;

        AppStateMachine _app;
        GameStateMachine _game;
        string _appState = "", _gameState = "";
        long _stateSince; bool _stuckReported;
        int _framesInAppState, _framesInGameState;
        bool _startFired, _godApplied, _popupDone;
        int _findAppCooldown, _findGameCooldown; long _appLookups, _gameLookups;
        int _chests;
        internal static double LogicMs;
        double _lastFrameT = -1, _frameMsAcc, _frameMsMax; long _frameN;

        readonly Stopwatch _wall = Stopwatch.StartNew();
        double _lastReportWall;
        long _frames, _lastReportFrames;
        float _lastReportGameSecs;
        int _levelUps;

        static string Env(string k, string d) => Environment.GetEnvironmentVariable(k) ?? d;
        static float EnvF(string k, float d) =>
            float.TryParse(Environment.GetEnvironmentVariable(k), NumberStyles.Float, CultureInfo.InvariantCulture, out var v) ? v : d;

        void Awake()
        {
            Instance = this;
            Step = EnvF("VSRL_STEP", 1f / 60f);
            God = Env("VSRL_GOD", "0") == "1";
            QuitAt = EnvF("VSRL_QUIT_AT", 0f);
            Mute = Env("VSRL_MUTE", "1") == "1";
            Render = Env("VSRL_RENDER", "1") == "1";
            Queued = (int)EnvF("VSRL_QUEUED", 0f);
            int re = (int)EnvF("VSRL_RENDER_EVERY", 1f);
            RenderEvery = re <= 0 ? 1000000 : re;
            XpMult = EnvF("VSRL_XP_MULT", 0f);
            BeginnersLuck = (int)EnvF("VSRL_BEGINNERS_LUCK", 6f);
            LevelUpPolicy.Mode = Env("VSRL_LEVELUP", "evo");
            BotLink.ObsVersion = (int)EnvF("VSRL_OBS", 1f);
            BotLink.CheckEnc = Env("VSRL_OBS_CHECK", "0") == "1";
            Obs4.Debug = Env("VSRL_OBS4_DEBUG", "0") == "1";
            BotLink.FrameSkip = Math.Max(1, (int)EnvF("VSRL_FRAME_SKIP", 4f));
            Headless = Env("VSRL_HEADLESS", "0") == "1";
            StripOn = Env("VSRL_STRIP", "1") == "1";
            FpsCap = (int)EnvF("VSRL_FPS_CAP", 0f);
            Unlock = Env("VSRL_UNLOCK", "");
            PowerUps = Env("VSRL_POWERUPS", "");
            Offline = Env("VSRL_OFFLINE", "0") == "1";
            OfflineSkipInit = Env("VSRL_OFFLINE_SKIP_INIT", "1") == "1";
            var stageName = Env("VSRL_STAGE", "FOREST").Trim();
            StageType st = StageType.FOREST;
            StageOk = stageName.Length > 0 && !char.IsDigit(stageName[0]) && Enum.TryParse(stageName, true, out st) && Enum.IsDefined(typeof(StageType), st);
            Stage = StageOk ? st : StageType.FOREST;
            var charName = Env("VSRL_CHARACTER", "ANTONIO").Trim();
            CharacterType ch = CharacterType.ANTONIO;
            CharOk = charName.Length > 0 && !char.IsDigit(charName[0]) && Enum.TryParse(charName, true, out ch)
                     && Enum.IsDefined(typeof(CharacterType), ch) && ch != CharacterType.VOID;
            Character = CharOk ? ch : CharacterType.ANTONIO;
            var recPath = Env("VSRL_RECORD", "");
            if (recPath.Length > 0)
            {
                Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(recPath)));
                _rec = new BinaryWriter(new FileStream(recPath, FileMode.Append, FileAccess.Write, FileShare.Read, 1 << 16));
            }
            ProfileLevel = (int)EnvF("VSRL_PROFILE", 0f);
            FreezeProfile = Env("VSRL_FREEZE_PROFILE", "1") == "1";
            CosmeticOff = Env("VSRL_COSMETIC_OFF", "1") == "1";
            MemReportOn = Env("VSRL_MEMREPORT", "0") == "1";
            Profile = ProfileLevel >= 1;
            var home = Environment.GetEnvironmentVariable("HOME") ?? ".";
            var path = Env("VSRL_LOG", Path.Combine(home, "vsrl", "runs", $"bench-{Process.GetCurrentProcess().Id}.jsonl"));
            Directory.CreateDirectory(Path.GetDirectoryName(path));
            _log = new StreamWriter(path, append: true) { AutoFlush = true };

            var harmony = new Harmony("vsrl.bot"); harmony.PatchAll(typeof(Plugin).Assembly);
            if (Offline) OfflinePatches.Apply(harmony);
            AppWarningState.HasShown = true; // skip the epilepsy-warning screen
            if (Step > 0f && Env("VSRL_GAME_CLOCK", "1") == "1")
            {
                GameClock.Step = Step;
                var sw = Stopwatch.StartNew();
                var asms = new[] { "Doozy", "DOTween", "VampireSurvivors.Runtime" }.Select(n => { try { return System.Reflection.Assembly.Load(n); } catch (Exception) { return null; } }).Where(a => a != null).ToList();
                var extra = new System.Reflection.MethodBase[] { AccessTools.PropertyGetter(typeof(WaitForSecondsRealtime), "keepWaiting") };
                var (ok, bad) = GameClock.Install(new Harmony("vsrl.clock"), asms, extra);
                Emit("game_clock", $"\"patched\":{ok},\"failed\":{bad},\"assemblies\":{asms.Count},\"ms\":{sw.ElapsedMilliseconds}");
            }
            if (global::VsRl.Headless.NoGfx && Env("VSRL_NOGFX_SCREEN", "1") == "1")
            {
                var (sok, sbad) = global::VsRl.Headless.InstallScreen(new Harmony("vsrl.screen"));
                int sw = global::VsRl.Headless.ScreenW, sh = global::VsRl.Headless.ScreenH;
                Emit("nogfx_screen", $"\"w\":{sw},\"h\":{sh},\"patched\":{sok},\"failed\":{sbad}");
            }
            if (Env("VSRL_KSM_SELF", "0") == "1")
            {
                int r = -1;
                try { r = prctl(67 /* PR_SET_MEMORY_MERGE */, 1, 0, 0, 0); } catch (Exception) { }
                Emit("ksm_self", $"\"result\":{r}");
            }
            int port = (int)EnvF("VSRL_PORT", 0f);
            if (port > 0) BotLink.Start(port, (int)EnvF("VSRL_FRAME_SKIP", 4f));

            Emit("start", $"\"step\":{F(Step)},\"god\":{(God ? "true" : "false")},\"render\":{(Render ? "true" : "false")},\"queued\":{Queued},\"render_every\":{RenderEvery},\"gfx\":{Q(SystemInfo.graphicsDeviceType.ToString())},\"batchmode\":{(Application.isBatchMode ? "true" : "false")},\"args\":{Q(Environment.CommandLine)}");
            Logger.LogInfo($"VsRl loaded: step={Step} god={God} quitAt={QuitAt} log={path}");
        }

        // Classic base-game weapons and the passives that evolve them (Skull O'Maniac and Stone Mask left out).
        static readonly WeaponType[] BaseUnlocks =
        {
            WeaponType.MAGIC_MISSILE, WeaponType.WHIP, WeaponType.AXE, WeaponType.KNIFE, WeaponType.HOLYWATER,
            WeaponType.DIAMOND, WeaponType.FIREBALL, WeaponType.HOLYBOOK, WeaponType.CROSS, WeaponType.GARLIC,
            WeaponType.LAUREL, WeaponType.LIGHTNING, WeaponType.PENTAGRAM, WeaponType.SILF, WeaponType.SILF2,
            WeaponType.POWER, WeaponType.AREA, WeaponType.SPEED, WeaponType.COOLDOWN, WeaponType.DURATION,
            WeaponType.AMOUNT, WeaponType.MAXHEALTH, WeaponType.ARMOR, WeaponType.MOVESPEED, WeaponType.MAGNET,
            WeaponType.GROWTH, WeaponType.LUCK, WeaponType.REGEN,
        };

        [System.Runtime.InteropServices.DllImport("libc.so.6", SetLastError = true)]
        static extern int prctl(int option, ulong arg2, ulong arg3, ulong arg4, ulong arg5);

        void ApplyTiming()
        {
            if (Step <= 0f) return;
            if (Time.captureDeltaTime != Step) Time.captureDeltaTime = Step;
            int fr = FpsCap > 0 ? FpsCap : -1;
            if (Application.targetFrameRate != fr) Application.targetFrameRate = fr;
            if (QualitySettings.vSyncCount != 0) QualitySettings.vSyncCount = 0;
            if (Queued > 0 && QualitySettings.maxQueuedFrames != Queued) QualitySettings.maxQueuedFrames = Queued;
            if (Mute && AudioListener.volume != 0f) AudioListener.volume = 0f;
            // Only thin out rendering in normal play; menus, popups and stage init render every frame (the return to the
            // main menu waits on WaitForEndOfFrame, which only resumes on rendered frames; with -nographics the render
            // itself is a no-op, see Headless.cs).
            int want = GM.Core != null && _gameState == "GameStatePlaying" ? RenderEvery : 1;
            if (UnityEngine.Rendering.OnDemandRendering.renderFrameInterval != want) UnityEngine.Rendering.OnDemandRendering.renderFrameInterval = want;
            // Stage initialization waits on a camera, so only switch them off once the run is live.
            if (!Render && GM.Core != null && _gameState != "" && _gameState != "GameStateInitializing" && ++_renderCheck % 30 == 0)
                foreach (var c in Camera.allCameras) c.enabled = false;
        }

        void Update()
        {
            _frames++;
            var nowT = _wall.Elapsed.TotalMilliseconds;
            if (_lastFrameT >= 0) { var d = nowT - _lastFrameT; _frameMsAcc += d; if (d > _frameMsMax) _frameMsMax = d; _frameN++; }
            _lastFrameT = nowT;
            long t0 = Stopwatch.GetTimestamp();
            ApplyTiming();
            long t1 = Stopwatch.GetTimestamp();
            if (BotLink.Enabled) BotLink.Poll();
            try { DriveApp(); DriveGame(); }
            catch (Exception e) { Emit("error", $"\"msg\":{Q(e.ToString())}"); }
            long t2 = Stopwatch.GetTimestamp();
            UpdateStrip();
            Report();
            long t3 = Stopwatch.GetTimestamp();
            _secApply += t1 - t0; _secDrive += t2 - t1; _secReport += t3 - t2; _secN++;
            if (Profile && GM.Core != null && _gameState == "GameStatePlaying")
            {
                if (ProfileLevel >= 2) UpdateProfiler.Frame();
                if (!LoopProfiler.Installed)
                {
                    LoopProfiler.Install(); _lastProfileWall = _wall.Elapsed.TotalSeconds; LoopProfiler.TakeReport();
                    Emit("probe", Probe());
                    if (ProfileLevel >= 2 && !_updProfInstalled) { _updProfInstalled = true; var ph = new Harmony("vsrl.prof"); UpdateProfiler.Install(ph, ProfileLevel >= 3); if (ProfileLevel >= 4) UpdateProfiler.InstallPhysics(ph); Emit("update_profiler", $"\"patched\":{UpdateProfiler.Patched}"); UpdateProfiler.TakeReport(); }
                }
                else if (_wall.Elapsed.TotalSeconds - _lastProfileWall >= 10)
                {
                    _lastProfileWall = _wall.Elapsed.TotalSeconds;
                    double k = 1000.0 / Stopwatch.Frequency / Math.Max(1, _secN);
                    Emit("profile", $"\"t\":{F(GM.Core.SurvivedSeconds)},\"plugin_ms\":{{\"apply\":{F((float)(_secApply * k))},\"drive\":{F((float)(_secDrive * k))},\"report\":{F((float)(_secReport * k))}}},\"link_ms\":{{\"fill\":{F((float)(LoopProfiler.FillT * k))},\"send\":{F((float)(LoopProfiler.SendT * k))},\"wait\":{F((float)(LoopProfiler.WaitT * k))}}},\"ms_per_frame\":{LoopProfiler.TakeReport()}");
                    LoopProfiler.FillT = LoopProfiler.SendT = LoopProfiler.WaitT = 0;
                    _secApply = _secDrive = _secReport = _secN = 0;
                    if (ProfileLevel >= 2) Emit("profile_update", $"\"t\":{F(GM.Core.SurvivedSeconds)},\"ms_calls_per_frame\":{UpdateProfiler.TakeReport(ProfileLevel >= 4 ? 45 : 20)}");
                }
            }
        }

        void OnApplicationQuit()
        {
            try { _rec?.Flush(); _rec?.Close(); } catch (Exception) { }
            _rec = null;
        }

        // Cosmetic work off during normal play in headless copies (see Strip). Canvases that were on when
        // play started are switched back on for popups, menus and between runs.
        void UpdateStrip()
        {
            bool want = StripOn && Headless && GM.Core != null && _gameState == "GameStatePlaying";
            if (want == _stripNow) return;
            _stripNow = want;
            Strip.Active = want;
            Strip.InputActive = want && BotLink.Enabled;
            AudioListener.pause = want;
            if (want)
            {
                _strippedCanvases.Clear();
                foreach (var c in FindObjectsByType<Canvas>(FindObjectsSortMode.None))
                    if (c.enabled && c.isRootCanvas) { c.enabled = false; _strippedCanvases.Add(c); }
            }
            else
            {
                foreach (var c in _strippedCanvases) if (c != null) c.enabled = true;
                _strippedCanvases.Clear();
            }
        }

        // ---- menus: landing screen -> main menu -> start run ----
        void DriveApp()
        {
            // The menu state machine is destroyed once a run loads; don't search for it mid-run.
            if (GM.Core != null && _gameState != "") return;
            if (_app == null && --_findAppCooldown <= 0) { _findAppCooldown = 30; _app = FindAnyObjectByType<AppStateMachine>(); _appLookups++; }
            if (_app == null || _app.CurrentState == null) return;
            var s = _app.CurrentState.GetType().Name;
            if (s != _appState)
            {
                Emit("app_state", $"\"from\":{Q(_appState)},\"to\":{Q(s)}");
                _appState = s; _framesInAppState = 0;
                if (s == "AppMainMenuState") _startFired = false;
            }
            _framesInAppState++;

            if (s == "AppLandingPageState" && _framesInAppState == 3)
                _app.SignalBus.Fire<UISignals.LandingScreenCompletedSignal>();

            // In bot mode a run only starts once the trainer is connected.
            if (s == "AppMainMenuState" && !_startFired && _framesInAppState >= 3 && (!BotLink.Enabled || BotLink.Connected))
            {
                _startFired = true;
                var cfg = _app.Options.Config;
                cfg.SelectedCharacter = Character;
                if (!cfg.UnlockedCharacters.Contains(Character)) cfg.UnlockedCharacters.Add(Character);
                if (!cfg.BoughtCharacters.Contains(Character)) cfg.BoughtCharacters.Add(Character);
                cfg.SelectedStage = Stage;
                if (CosmeticOff) { cfg.DamageNumbersEnabled = false; cfg.FlashingVFXEnabled = false; cfg.ScreenShakeEnabled = false; }
                if (Unlock == "base")
                {
                    int added = 0;
                    foreach (var w in BaseUnlocks)
                        if (!cfg.UnlockedWeapons.Contains(w)) { cfg.UnlockedWeapons.Add(w); added++; }
                    if (added > 0) Emit("unlocked", $"\"added\":{added}");
                }
                if (PowerUps.Length > 0) SetPowerUps(_app.Options);
                Emit("start_run", $"\"stage\":{Q(Stage.ToString())},\"stage_ok\":{(StageOk ? "true" : "false")},\"character\":{Q(Character.ToString())},\"character_ok\":{(CharOk ? "true" : "false")},\"storage\":{Q(SystemPlatform.Account?.Storage?.GetType().Name)},\"achievements\":{Q(SystemPlatform.Account?.AchievementsManager?.GetType().Name)}");
                _app.FireEvent("START_GAME");
            }
        }

        // VSRL_POWERUPS: replace the profile's bought PowerUp ranks and rebuild PlayerStats from them (the game reads
        // PlayerStats when it creates the character, so this must run before START_GAME). Ranks above a power-up's
        // maximum are clamped by the game's own validation. Logged once per process.
        void SetPowerUps(VampireSurvivors.Objects.PlayerOptions opts)
        {
            var list = new System.Collections.Generic.List<VampireSurvivors.Data.PowerUp.PowerUpLevel>();
            var bad = new System.Collections.Generic.List<string>();
            foreach (var part in PowerUps.Split(','))
            {
                var kv = part.Trim().Split(':');
                if (kv.Length == 2 && Enum.TryParse<PowerUpType>(kv[0].Trim(), out var t) && int.TryParse(kv[1], out int lv) && lv > 0)
                    list.Add(new VampireSurvivors.Data.PowerUp.PowerUpLevel { PowerUp = t, Level = lv });
                else if (part.Trim().Length > 0) bad.Add(part.Trim());
            }
            opts.Config.BoughtPowerups = list;
            opts.PlayerStats.InitStats();
            if (!_powerUpsLogged)
            {
                _powerUpsLogged = true;
                Emit("powerups", $"\"set\":{Q(string.Join(",", list.Select(x => x.PowerUp + ":" + x.Level)))},\"ranks\":{list.Sum(x => x.Level)},\"bad\":{Q(string.Join(",", bad))}");
            }
        }

        // ---- in-run: dismiss popups, pick level-ups, end conditions ----
        void DriveGame()
        {
            var gm = GM.Core;
            if (gm == null) { _game = null; _godApplied = false; _gameState = ""; return; }
            if (_game == null && --_findGameCooldown <= 0) { _findGameCooldown = 30; _game = FindAnyObjectByType<GameStateMachine>(); _gameLookups++; }
            if (_game == null || _game.CurrentState == null) return;

            var s = _game.CurrentState.GetType().Name;
            if (s != _gameState)
            {
                Emit("game_state", $"\"from\":{Q(_gameState)},\"to\":{Q(s)},\"t\":{F(gm.SurvivedSeconds)}");
                if (s == "GameStatePlaying" && _gameState == "GameStateInitializing")
                {
                    if (_episode < 2)
                    {
                        var cam = Camera.main; var tt = cam != null ? cam.targetTexture : null;
                        Emit("camera", $"\"screen\":[{Screen.width},{Screen.height}],\"aspect\":{F(cam != null ? cam.aspect : -1f)},\"ortho\":{F(cam != null ? cam.orthographicSize : -1f)}," +
                             $"\"pixel\":[{(cam != null ? cam.pixelWidth : -1)},{(cam != null ? cam.pixelHeight : -1)}],\"target\":[{(tt != null ? tt.width : -1)},{(tt != null ? tt.height : -1)}]," +
                             $"\"world_tl\":{Q(cam != null ? cam.ViewportToWorldPoint(new Vector3(0, 1, 0)).ToString() : "")},\"world_br\":{Q(cam != null ? cam.ViewportToWorldPoint(new Vector3(1, 0, 0)).ToString() : "")}");
                    }
                    if (XpMult > 0f) GameManager.ExperienceMultiplier = XpMult;
                    _episode++; _playFrame = 0; _episodeActive = true;
                    var cfg = gm.PlayerOptions?.Config;
                    if (BeginnersLuck >= 0 && cfg != null) cfg.BeginnersLuck = BeginnersLuck;
                    if (DataDump.Enabled) DataDump.Write(_episode);
                    BotLink.ResetEpisode();
                    BotLink.EpisodeChests = 0;
                    BotLink.Move = Vector2.zero; BotLink.Controlling = BotLink.Connected;
                }
                _gameState = s; _framesInGameState = 0; _stateSince = Stopwatch.GetTimestamp();
            }
            _framesInGameState++;

            var p = gm.Player;
            if (God && p != null && !_godApplied) { p.SetPermanentInvulnerability(true); _godApplied = true; }

            // Popups are closed through their own pages, the way a player's button press would.
            // Firing state-machine events directly desyncs the Doozy UI graph ("Infinite Loop").
            int f = _framesInGameState;
            switch (s)
            {
                case "GameStateLevelUp":
                    if (f == 1) _popupDone = false;
                    if (!_popupDone && f >= 3 && f % 5 == 3)
                    {
                        var page = gm.LevelUpPage;
                        if (page != null && page.LevelUpItems.Count > 0)
                        {
                            var opts = page.LevelUpItems;
                            int pick;
                            if (LevelUpPolicy.Mode == "agent" && BotLink.Connected && BotLink.ObsVersion >= 2 && _episodeActive)
                            {
                                pick = BotLink.ExchangeLevelUp(opts, _playFrame, _episode);
                                if (pick == -1 || pick == -3) { Summary(pick == -1 ? "link_lost" : "quit_cmd"); Application.Quit(); return; }
                                if (pick < 0) pick = LevelUpPolicy.Pick(opts);
                            }
                            else pick = LevelUpPolicy.Pick(opts);
                            Emit("levelup", $"\"t\":{F(gm.SurvivedSeconds)},\"level\":{p?.Level ?? 0},\"offered\":[{string.Join(",", opts.Select(o => Q(LevelUpPolicy.Describe(o))))}],\"pick\":{pick}");
                            opts[pick].Select(); _popupDone = true; _levelUps++;
                        }
                        else if (f >= 60 && page != null) { page.Skip(); _popupDone = true; }
                    }
                    break;
                case "GameStateTreasure":
                    if (f == 1) _popupDone = false;
                    if (f == 10) FindAnyObjectByType<OpenTreasurePage>()?.OpenTreasure();
                    if (!_popupDone && f > 10 && f % 10 == 0)
                    {
                        var tp = FindAnyObjectByType<OpenTreasurePage>();
                        var done = tp != null ? Traverse.Create(tp).Field("DoneButton").GetValue<GameObject>() : null;
                        if (done != null && done.activeInHierarchy) { tp.ClaimTreasure(); _popupDone = true; _chests++; BotLink.EpisodeChests++; }
                    }
                    break;
                case "GameStateItemFound":
                    if (f == 10) FindAnyObjectByType<ItemFoundPage>()?.Receive();
                    break;
                case "GameStateCharacterFound":
                    if (f == 10) FindAnyObjectByType<CharacterFoundPage>()?.Reveal();
                    if (f == 120) FindAnyObjectByType<CharacterFoundPage>()?.CollectCharacter();
                    break;
                case "GameStatePlaying":
                    if (!_clockChecked && f == 120)
                    {
                        _clockChecked = true;
                        Emit("clock_check", $"\"deltaTime\":{F(Time.deltaTime * 1000)},\"unscaledDeltaTime\":{F(Time.unscaledDeltaTime * 1000)},\"captureDeltaTime\":{F(Time.captureDeltaTime * 1000)},\"frame_wall_ms\":{F((float)(_frameMsAcc / Math.Max(1, _frameN)))},\"game_clock\":{F(GameClock.Now)},\"realtime\":{F(Time.realtimeSinceStartup)}");
                    }
                    if (MemReportOn && _memStage == 0 && gm.SurvivedSeconds >= 10) { _memStage = 1; Emit("mem", MemReport.Snapshot("t10")); }
                    else if (MemReportOn && _memStage == 1) { _memStage = 2; Resources.UnloadUnusedAssets(); GC.Collect(); }
                    else if (MemReportOn && _memStage >= 2 && _memStage < 300) _memStage++;
                    else if (MemReportOn && _memStage == 300) { _memStage = 301; Emit("mem", MemReport.Snapshot("after_unload_gc")); }
                    if (_episodeActive && Recording && !BotLink.Connected)
                    {
                        if (_playFrame % BotLink.FrameSkip == 0 && p != null)
                            BotLink.WriteRecord(_rec, false, _playFrame, _episode, BotMovePatch.Raw(p));
                        _playFrame++;
                    }
                    if (_episodeActive && BotLink.Connected)
                    {
                        if (_playFrame % BotLink.FrameSkip == 0)
                        {
                            int cmd = BotLink.Exchange(false, _playFrame, _episode);
                            if (cmd < 0 || cmd == BotLink.CmdQuit) { Summary(cmd < 0 ? "link_lost" : "quit_cmd"); Application.Quit(); return; }
                            if (cmd == BotLink.CmdKill && p != null && !p.IsDead) { Emit("kill_cmd", $"\"t\":{F(gm.SurvivedSeconds)}"); p.Kill(); }
                        }
                        _playFrame++;
                    }
                    break;
                case "GameStateInitializing":
                case "GameStateInactive":
                    break;
                case "GameStateGameOver":
                    if (f == 1 && _episodeActive)
                    {
                        _episodeActive = false;
                        BotLink.Controlling = false;
                        Emit("episode", $"\"n\":{_episode},\"t\":{F(gm.SurvivedSeconds)},\"level\":{p?.Level ?? 0},\"kills\":{gm.PlayerOptions?.Config?.RunEnemies ?? 0},\"frames\":{_playFrame}");
                        if (Recording && p != null) { BotLink.WriteRecord(_rec, true, _playFrame, _episode, Vector2.zero); _rec.Flush(); }
                        if (BotLink.Connected)
                        {
                            int cmd = BotLink.Exchange(true, _playFrame, _episode);
                            if (cmd < 0 || cmd == BotLink.CmdQuit) { Summary(cmd < 0 ? "link_lost" : "quit_cmd"); Application.Quit(); return; }
                        }
                    }
                    if (!BotLink.Enabled && !Recording) { if (f == 2) { Summary("died"); Application.Quit(); } }
                    // Same signal GameOverPage.Quit fires, minus its 420 ms real-time UI delay.
                    else if (f == 3) _game.SignalBus.Fire<GameplaySignals.ReturnToAppSignal>();
                    break;
                case "GameStateRecap":
                    if (!BotLink.Enabled && !Recording) { if (f == 2) { Summary("died"); Application.Quit(); } }
                    // Same signal RecapPage fires when done, minus the recap screenshot and save.
                    else if (f == 3) _game.SignalBus.Fire<UISignals.RecapPageCompletedSignal>();
                    break;
                default:
                    if (f == 1) Emit("unhandled_state", $"\"state\":{Q(s)}");
                    break;
            }
            // Safety net: a popup that never closes ends the run instead of hanging a worker. Needs both 3600 frames and
            // 60 real seconds: without rendering (-nographics) idle menu frames run at ~3000/s, and returning to the menu
            // after a run (asset unload + scene load) takes longer than 3600 of them.
            if (s != "GameStatePlaying" && s != "GameStateInitializing" && f >= 60 * 60 && !_stuckReported
                && (Stopwatch.GetTimestamp() - _stateSince) > 60L * Stopwatch.Frequency)
            {
                _stuckReported = true;
                Emit("stuck", $"\"state\":{Q(s)}");
                Summary("stuck"); Application.Quit();
            }

            if (QuitAt > 0 && gm.SurvivedSeconds >= QuitAt && s == "GameStatePlaying")
            {
                Summary("quit_at"); QuitAt = 0; Application.Quit();
            }
        }

        // Average cost in microseconds of the engine calls ApplyTiming makes every frame.
        string Probe()
        {
            string Time1(string name, Action a)
            {
                long b = Stopwatch.GetTimestamp();
                for (int i = 0; i < 200; i++) a();
                return $"\"{name}\":{F((float)((Stopwatch.GetTimestamp() - b) * 1e6 / Stopwatch.Frequency / 200))}";
            }
            float sink = 0; int isink = 0;
            return string.Join(",", new[]
            {
                Time1("captureDeltaTime_get", () => sink += Time.captureDeltaTime),
                Time1("targetFrameRate_get", () => isink += Application.targetFrameRate),
                Time1("vSyncCount_get", () => isink += QualitySettings.vSyncCount),
                Time1("maxQueuedFrames_get", () => isink += QualitySettings.maxQueuedFrames),
                Time1("AudioListener_volume_get", () => sink += AudioListener.volume),
                Time1("GM_Player", () => isink += GM.Core.Player != null ? 1 : 0),
            }) + $",\"captureDeltaTime\":{Time.captureDeltaTime.ToString("R", CultureInfo.InvariantCulture)},\"step\":{Step.ToString("R", CultureInfo.InvariantCulture)},\"sink\":{F(sink + isink * 0)}";
        }

        void Report()
        {
            var now = _wall.Elapsed.TotalSeconds;
            if (now - _lastReportWall < 1.0) return;
            var dt = now - _lastReportWall;
            var gm = GM.Core;
            float gs = gm != null ? gm.SurvivedSeconds : 0f;
            var sb = new StringBuilder();
            sb.Append($"\"fps\":{F((float)((_frames - _lastReportFrames) / dt))}");
            if (_frameN > 0) sb.Append($",\"frame_ms\":{F((float)(_frameMsAcc / _frameN))},\"frame_ms_max\":{F((float)_frameMsMax)},\"logic_ms\":{F((float)(LogicMs / _frameN))}");
            _frameMsAcc = 0; _frameMsMax = 0; _frameN = 0; LogicMs = 0;
            sb.Append($",\"game_per_real\":{F((float)((gs - _lastReportGameSecs) / dt))}");
            sb.Append($",\"app\":{Q(_appState)},\"game\":{Q(_gameState)},\"t\":{F(gs)}");
            if (gm != null)
            {
                var p = gm.Player;
                sb.Append($",\"enemies\":{CountActive(gm.Enemies)},\"gems\":{gm.Gems?.Count ?? -1},\"kills\":{gm.PlayerOptions?.Config?.RunEnemies ?? -1}");
                if (p != null) sb.Append($",\"level\":{p.Level},\"hp\":{F(p.CurrentHealth())},\"maxhp\":{F(p.MaxHp())},\"x\":{F(p.transform.position.x)},\"y\":{F(p.transform.position.y)}");
            }
            Emit("tick", sb.ToString());
            _lastReportWall = now; _lastReportFrames = _frames; _lastReportGameSecs = gs;
        }

        // Group.countActive throws when the group holds a destroyed enemy (it lost the whole tick line, ~1 in 5).
        static int CountActive(Group g)
        {
            if (g == null) return -1;
            int n = 0;
            foreach (var go in g.getChildren()) if (go != null && go.active) n++;
            return n;
        }

        void Summary(string why)
        {
            var gm = GM.Core;
            Emit("summary", $"\"why\":{Q(why)},\"t\":{F(gm?.SurvivedSeconds ?? 0)},\"level\":{gm?.Player?.Level ?? 0},\"levelups\":{_levelUps},\"chests\":{_chests},\"lookups\":[{_appLookups},{_gameLookups}],\"frames\":{_frames},\"wall\":{F((float)_wall.Elapsed.TotalSeconds)}");
        }

        internal static void Emit(string ev, string body)
        {
            var line = $"{{\"ev\":{Q(ev)},\"wall\":{F((float)(Instance?._wall.Elapsed.TotalSeconds ?? 0))}{(body.Length > 0 ? "," + body : "")}}}";
            _log?.WriteLine(line);
        }

        static string F(float v) => v.ToString("0.###", CultureInfo.InvariantCulture);
        internal static string Q(string s)
        {
            if (s == null) return "null";
            var sb = new StringBuilder("\"");
            foreach (var c in s)
            {
                if (c == '"' || c == '\\') sb.Append('\\').Append(c);
                else if (c < 0x20) sb.Append("\\u").Append(((int)c).ToString("x4"));
                else sb.Append(c);
            }
            return sb.Append('"').ToString();
        }
    }

    // Times the game's own per-frame logic pass (every GameMonoBehaviour.UpdateCallback).
    [HarmonyPatch(typeof(Plugins.PauseSystem.GamePerfFixManager), "Update")]
    static class LogicTimer
    {
        static void Prefix(out long __state) => __state = Stopwatch.GetTimestamp();
        static void Postfix(long __state) => Plugin.LogicMs += (Stopwatch.GetTimestamp() - __state) * 1000.0 / Stopwatch.Frequency;
    }

    // Offline patches are applied only when VSRL_OFFLINE=1. Installing them unconditionally (even as no-ops) made
    // most launches crash in Mono's incremental GC (GC_mark_some) during start-up, on FlowZ too (2026-12-03).
    static class OfflinePatches
    {
        internal static void Apply(Harmony h)
        {
            void P(System.Reflection.MethodBase target, Type patch)
            {
                if (target == null) { Plugin.Emit("error", "\"msg\":\"offline patch target missing: " + patch.Name + "\""); return; }
                h.Patch(target, prefix: new HarmonyMethod(AccessTools.Method(patch, "Prefix")));
            }
            P(AccessTools.Method(typeof(EarlyInitHackSystem), "Awake"), typeof(OfflineEarlyInit));
            P(AccessTools.Method(typeof(SteamworksAccount), nameof(SteamworksAccount.LoginAsync)), typeof(OfflineLogin));
            P(AccessTools.Method(typeof(SteamworksAccount), nameof(SteamworksAccount.GetLicensedDlc)), typeof(OfflineLicensedDlc));
            P(AccessTools.Method(typeof(SteamworksAccount), nameof(SteamworksAccount.GetAvailableDlc)), typeof(OfflineAvailableDlc));
            P(AccessTools.Method(typeof(SteamworksAccount), nameof(SteamworksAccount.MountDlc)), typeof(OfflineMountDlc));
        }
    }

    // VSRL_OFFLINE=1 only (see the header): no Steam client on this machine.
    static class OfflineEarlyInit
    {
        static bool Prefix() => !(Plugin.Offline && Plugin.OfflineSkipInit);
    }

    // VSRL_OFFLINE=1 only: the game's own offline branch of LoginAsync (as when SteamAPI_Init fails), without calling Steam.
    static class OfflineLogin
    {
        static bool Prefix(SteamworksAccount __instance, Action<LoginResult> onComplete)
        {
            if (!Plugin.Offline) return true;
            AccessTools.Field(typeof(IBaseAccount), "m_Name").SetValue(__instance, "vsrl");
            AccessTools.Method(typeof(IBaseAccount), "SetState").Invoke(__instance, new object[] { LoginState.LoggedIn });
            Plugin.Emit("offline_login", "");
            onComplete?.Invoke(LoginResult.Successful);
            return false;
        }
    }

    // VSRL_OFFLINE=1 only: DLC licence = installed in the game folder (<game>/<DLC AppID>/), which is what Steam's
    // IsDlcInstalled reports for an owned DLC; MountDlc uses the game folder instead of SteamApps.AppInstallDir.
    static class OfflineDlc
    {
        internal static string Root => Path.GetDirectoryName(Application.dataPath);
        internal static System.Collections.Generic.List<DlcType> Installed()
        {
            var list = new System.Collections.Generic.List<DlcType>();
            foreach (var kv in DlcSystem.DlcCatalog._DlcData)
                if (!kv.Value._DoNotBuild && Directory.Exists(Path.Combine(Root, kv.Value._Steam._AppID)))
                    list.Add(kv.Key);
            Plugin.Emit("offline_dlc", "\"installed\":\"" + string.Join(" ", list) + "\"");
            return list;
        }
    }

    static class OfflineLicensedDlc
    {
        static bool Prefix(Action<System.Collections.Generic.List<DlcType>> onComplete)
        {
            if (!Plugin.Offline) return true;
            onComplete?.Invoke(OfflineDlc.Installed());
            return false;
        }
    }

    static class OfflineAvailableDlc
    {
        static bool Prefix(Action<System.Collections.Generic.List<DlcType>> onComplete)
        {
            if (!Plugin.Offline) return true;
            onComplete?.Invoke(OfflineDlc.Installed());
            return false;
        }
    }

    static class OfflineMountDlc
    {
        static bool Prefix(DlcType dlcType, Action<string> onComplete)
        {
            if (!Plugin.Offline) return true;
            if (!DlcSystem.DlcCatalog._DlcData.ContainsKey(dlcType)) { onComplete(null); return false; }
            onComplete(Path.Combine(OfflineDlc.Root, DlcSystem.DlcCatalog._DlcData[dlcType]._Steam._AppID));
            return false;
        }
    }

    // Keep the bot off the real profile: swap Steam Cloud storage and Steam achievements for the
    // game's own dummy implementations. Steam login/ownership is left alone.
    [HarmonyPatch(typeof(SteamworksAccount), MethodType.Constructor, new[] { typeof(int) })]
    static class IsolateProfilePatch
    {
        static void Postfix(SteamworksAccount __instance)
        {
            var t = Traverse.Create(__instance);
            t.Field("m_Storage").SetValue(new DummyStorage());
            t.Field("m_AchievementsManager").SetValue(new DummyAchievementsManager());
            Plugin.Emit("isolated_profile", "");
        }
    }
}
