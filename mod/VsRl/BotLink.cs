// Lockstep link between one game copy and the Python trainer.
//
// The game listens on 127.0.0.1:VSRL_PORT. While a run is in normal play, every VSRL_FRAME_SKIP
// frames it sends an observation and blocks until the trainer answers, so game time never runs
// ahead of the agent. Chests and other popups are handled by the autopilot in Plugin. Level-ups are
// too, unless VSRL_LEVELUP=agent, in which case the trainer gets a level-up decision message. When
// the player dies the game sends a final observation with done=1, waits for the reply, then restarts
// through the game-over and recap screens.
//
// Wire format (little-endian). VSRL_OBS=1 (default; runs 1-3):
//   game -> trainer: u32 magic 'VSRL', u32 H, u32 nEnemies, u32 nPickups,
//                    H floats header, nEnemies*4 floats (dx, dy, hpFrac, power),
//                    nPickups*4 floats (dx, dy, itemType, value)
// VSRL_OBS=2:
//   game -> trainer: u32 magic 'VSR2', u32 H, u32 nEnemies, u32 nPickups, u32 nInventory, u32 nOptions,
//                    H floats header, nEnemies*6 (dx, dy, vx, vy, hpFrac, power),
//                    nPickups*4 (dx, dy, itemType, value), nInventory*4 (weaponType, level, isPassive, maxLevel),
//                    nOptions*4 (weaponType or 100000+itemType, category, newLevel, evoPair)
// VSRL_OBS=4 (mod 0.7): as 3 with D = 1369: the v3 features followed by Obs4's (see Obs4.cs).
// VSRL_OBS=3 (mod 0.6): the trainer's encoded features instead of the raw lists (ObsEncoder.cs):
//   game -> trainer: u32 magic 'VSR3', u32 H (18), u32 D (555), u32 nOptions, H floats header, D floats.
//   With VSRL_OBS_CHECK=1 every v3 message is preceded by the v2 message for the same state (encoder test).
//   v2 header has H = 18: v1's 16, then chestsOpenedThisRun, evolvedWeaponsOwned.
//   header[15] = kind: 0 = normal step, 1 = level-up decision (options filled, enemies/pickups empty).
//   evoPair = 1 if the option forms an evolution pair with something owned (game's evoSynergy data).
//   option category: 1 new weapon, 2 weapon upgrade, 3 new passive, 4 passive upgrade, 5 other.
// trainer -> game: u32 cmd, f32 a, f32 b
//   cmd 0 STEP (move a,b), 1 RESET (after done: next run), 2 QUIT, 3 KILL (end the episode now),
//   4 CHOOSE (level-up decision: option index a).
// Header (H = 16): t, hp, maxHp, level, xp, kills, px, py, halfW, halfH, lastDirX, lastDirY,
//                  done, frameInEpisode, episode, kind (v1: always 0).

using System;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Reflection;
using System.Threading;
using HarmonyLib;
using UnityEngine;
using VampireSurvivors;
using VampireSurvivors.Achievements;
using VampireSurvivors.Data;
using VampireSurvivors.Framework;
using VampireSurvivors.Objects;
using VampireSurvivors.Objects.Characters;
using VampireSurvivors.Objects.Pickups;
using CharacterController = VampireSurvivors.Objects.Characters.CharacterController;

namespace VsRl
{
    static class BotLink
    {
        public const uint Magic = 0x4C525356;   // "VSRL"
        public const uint MagicV2 = 0x32525356; // "VSR2"
        public const uint MagicV3 = 0x33525356; // "VSR3"
        public static bool CheckEnc;            // v3: also send the v2 message (encoder comparison)
        static readonly byte[] V3Body = new byte[4 * (H2 + Obs4.Dim)];
        public const int H = 16;        // v1 header length
        public const int H2 = 18;       // v2: + chests opened this run, evolved weapons owned
        public static int EpisodeChests;
        public const int CmdStep = 0, CmdReset = 1, CmdQuit = 2, CmdKill = 3, CmdChoose = 4;
        const int MaxEnemies = 1024, MaxPickups = 512, MaxInv = 32, MaxOpts = 8;
        const float Range = 1.5f; // send objects within 1.5x the half-view in each axis

        public static int Port;
        public static int FrameSkip = 4;
        public static int ObsVersion = 1;
        public static bool Enabled => Port > 0;
        public static bool Connected => _client != null;
        public static bool Controlling;
        public static Vector2 Move;
        public static float LastA;

        static TcpListener _listener;
        static TcpClient _client;
        static BinaryReader _r;
        static BinaryWriter _w;
        static volatile TcpClient _pending;

        static readonly float[] Header = new float[H2];
        static readonly float[] Enemies = new float[MaxEnemies * 6];
        static readonly float[] Pickups = new float[MaxPickups * 4];
        static readonly float[] Inv = new float[MaxInv * 4];
        static readonly float[] Opts = new float[MaxOpts * 4];
        static int _ne, _np, _ninv, _nopt;
        static readonly HashSet<Pickup> SeenPickups = new HashSet<Pickup>();
        static Dictionary<EnemyController, Vector3> _lastPos = new Dictionary<EnemyController, Vector3>();
        static Dictionary<EnemyController, Vector3> _nextPos = new Dictionary<EnemyController, Vector3>();
        static float _lastObsTime = -1f;

        public static void Start(int port, int frameSkip)
        {
            Port = port;
            FrameSkip = Math.Max(1, frameSkip);
            _listener = new TcpListener(IPAddress.Loopback, port);
            _listener.Start();
            new Thread(() =>
            {
                try
                {
                    while (true)
                    {
                        var c = _listener.AcceptTcpClient();
                        c.NoDelay = true;
                        _pending = c;
                    }
                }
                catch (Exception) { }
            }) { IsBackground = true, Name = "vsrl-accept" }.Start();
            Plugin.Emit("link_listen", $"\"port\":{port},\"frame_skip\":{FrameSkip},\"obs\":{ObsVersion}");
        }

        // Main thread: adopt a newly accepted connection.
        public static void Poll()
        {
            var p = _pending;
            if (p == null) return;
            _pending = null;
            Close();
            _client = p;
            var s = p.GetStream();
            s.ReadTimeout = 600000;
            _r = new BinaryReader(s);
            _w = new BinaryWriter(new BufferedStream(s, 1 << 16));
            Plugin.Emit("link_connected", "");
        }

        public static void Close()
        {
            try { _client?.Close(); } catch (Exception) { }
            _client = null; _r = null; _w = null;
            Controlling = false; Move = Vector2.zero;
        }

        public static void ResetEpisode() { _lastPos.Clear(); _lastObsTime = -1f; Obs4.ResetEpisode(); }

        // Send one step observation and block for the reply. Returns the command, or -1 if the link broke.
        public static int Exchange(bool done, int frameInEpisode, int episode)
        {
            try
            {
                long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
                Fill(done, frameInEpisode, episode, kind: 0, options: null);
                long t1 = System.Diagnostics.Stopwatch.GetTimestamp();
                Write(_w);
                _w.Flush();
                long t2 = System.Diagnostics.Stopwatch.GetTimestamp();
                int r = ReadReply(updateMove: true);
                if (LoopProfiler.Installed)
                {
                    long t3 = System.Diagnostics.Stopwatch.GetTimestamp();
                    LoopProfiler.FillT += t1 - t0; LoopProfiler.SendT += t2 - t1; LoopProfiler.WaitT += t3 - t2;
                }
                return r;
            }
            catch (Exception e) { return Lost(e); }
        }

        // v2 only: ask the trainer to pick one of the offered level-up options. Returns the index, or
        // -1 if the link broke (or -2 if the trainer sent something other than CHOOSE).
        public static int ExchangeLevelUp(List<LevelUpItemUI> options, int frameInEpisode, int episode)
        {
            try
            {
                Fill(false, frameInEpisode, episode, kind: 1, options: options);
                Write(_w);
                _w.Flush();
                int cmd = ReadReply(updateMove: false);
                if (cmd == CmdQuit) return -3;
                if (cmd != CmdChoose) return -2;
                return Mathf.Clamp((int)LastA, 0, options.Count - 1);
            }
            catch (Exception e) { return Lost(e); }
        }

        // Demo recording: one observation (v2) followed by the human's move (2 floats).
        public static void WriteRecord(BinaryWriter w, bool done, int frameInEpisode, int episode, Vector2 humanMove)
        {
            int saved = ObsVersion;
            ObsVersion = 2;
            try
            {
                Fill(done, frameInEpisode, episode, kind: 0, options: null);
                Write(w);
                w.Write(humanMove.x); w.Write(humanMove.y);
            }
            finally { ObsVersion = saved; }
        }

        static int ReadReply(bool updateMove)
        {
            int cmd = _r.ReadInt32();
            float a = _r.ReadSingle(), b = _r.ReadSingle();
            if (float.IsNaN(a) || float.IsNaN(b)) { a = 0; b = 0; }
            LastA = a;
            if (updateMove) Move = new Vector2(Mathf.Clamp(a, -1f, 1f), Mathf.Clamp(b, -1f, 1f));
            return cmd;
        }

        static int Lost(Exception e)
        {
            Plugin.Emit("link_lost", $"\"msg\":\"{e.GetType().Name}\",\"trace\":\"{Obs4.Esc(e.ToString())}\"");
            Close();
            return -1;
        }

        static void Write(BinaryWriter w)
        {
            if (ObsVersion >= 3)
            {
                if (CheckEnc) WriteV2(w);
                ObsEncoder.Encode(Header, Enemies, _ne, Pickups, _np, Inv, _ninv, Opts, _nopt);
                int d = ObsEncoder.Dim;
                if (ObsVersion >= 4)
                {
                    Obs4.Encode(Header, Enemies, _ne, Pickups, _np, Inv, _ninv, step: (int)Header[15] == 0);
                    d = Obs4.Dim;
                }
                w.Write(MagicV3); w.Write(H2); w.Write(d); w.Write(_nopt);
                Buffer.BlockCopy(Header, 0, V3Body, 0, 4 * H2);
                Buffer.BlockCopy(ObsEncoder.Out, 0, V3Body, 4 * H2, 4 * d);
                w.Write(V3Body, 0, 4 * (H2 + d));
            }
            else if (ObsVersion == 2) WriteV2(w);
            else
            {
                w.Write(Magic); w.Write(H); w.Write(_ne); w.Write(_np);
                for (int i = 0; i < H; i++) w.Write(Header[i]);
                for (int k = 0; k < _ne; k++)  // v1 enemy layout: dx, dy, hpFrac, power
                {
                    w.Write(Enemies[k * 6]); w.Write(Enemies[k * 6 + 1]); w.Write(Enemies[k * 6 + 4]); w.Write(Enemies[k * 6 + 5]);
                }
                for (int i = 0; i < _np * 4; i++) w.Write(Pickups[i]);
            }
        }

        static void WriteV2(BinaryWriter w)
        {
            w.Write(MagicV2); w.Write(H2); w.Write(_ne); w.Write(_np); w.Write(_ninv); w.Write(_nopt);
            for (int i = 0; i < H2; i++) w.Write(Header[i]);
            for (int i = 0; i < _ne * 6; i++) w.Write(Enemies[i]);
            for (int i = 0; i < _np * 4; i++) w.Write(Pickups[i]);
            for (int i = 0; i < _ninv * 4; i++) w.Write(Inv[i]);
            for (int i = 0; i < _nopt * 4; i++) w.Write(Opts[i]);
        }

        static void Fill(bool done, int frameInEpisode, int episode, int kind, List<LevelUpItemUI> options)
        {
            var gm = GM.Core;
            var p = gm.Player;
            Vector3 pp = p.transform.position;
            var cam = Camera.main;
            float halfH = cam != null ? cam.orthographicSize : 1f;
            float halfW = cam != null ? halfH * cam.aspect : 1f;
            var dir = p.LastMovementDirection;

            Header[0] = gm.SurvivedSeconds;
            Header[1] = done ? 0f : p.CurrentHealth();
            Header[2] = p.MaxHp();
            Header[3] = p.Level;
            Header[4] = p.Xp;
            Header[5] = gm.PlayerOptions?.Config?.RunEnemies ?? 0;
            Header[6] = pp.x; Header[7] = pp.y;
            Header[8] = halfW; Header[9] = halfH;
            Header[10] = dir.x; Header[11] = dir.y;
            Header[12] = done ? 1f : 0f;
            Header[13] = frameInEpisode;
            Header[14] = episode;
            Header[15] = ObsVersion >= 2 ? kind : 0f;
            Header[16] = EpisodeChests;
            Header[17] = 0f;

            _ne = _np = _ninv = _nopt = 0;
            if (ObsVersion >= 2) FillInventory(p);
            if (kind == 1)
            {
                if (options != null)
                    foreach (var o in options)
                    {
                        if (_nopt >= MaxOpts) break;
                        var (type, cat, lvl, evo) = LevelUpPolicy.Features(o);
                        int k = _nopt * 4;
                        Opts[k] = type; Opts[k + 1] = cat; Opts[k + 2] = lvl; Opts[k + 3] = evo;
                        _nopt++;
                    }
                return;
            }

            float rx = halfW * Range, ry = halfH * Range;
            float now = Time.time, dt = _lastObsTime >= 0f ? now - _lastObsTime : 0f;
            _nextPos.Clear();
            _nAll = 0;
            if (ObsVersion >= 4) Obs4.Begin();
            AddEnemies(gm.Enemies, pp, rx, ry, dt, false, halfH);
            AddEnemies(gm.EnemiesThatIgnoreProjectiles, pp, rx, ry, dt, true, halfH);
            (_lastPos, _nextPos) = (_nextPos, _lastPos);
            _lastObsTime = now;

            // Pickups from three places, de-duplicated: GameManager.Gems (authoritative for gems),
            // StagePickups (floor items) and the pickup physics group (everything else, e.g. chests).
            SeenPickups.Clear();
            if (gm.Gems != null) foreach (var pk in gm.Gems) AddPickup(pk, pp, rx, ry);
            if (gm.StagePickups != null) foreach (var pk in gm.StagePickups) AddPickup(pk, pp, rx, ry);
            var group = gm.PickupGroup;
            if (group != null)
                foreach (var go in group.getChildren())
                    if (go != null && go.active) AddPickup(go as Pickup, pp, rx, ry);
            if (ObsVersion >= 4) Obs4.Collect(gm, p, pp, halfH, rx, ry, _nAll);
        }

        static int _nAll;  // live enemies anywhere (v4)

        static void AddPickup(Pickup pk, Vector3 pp, float rx, float ry)
        {
            if (_np >= MaxPickups || pk == null || !SeenPickups.Add(pk) || !pk.gameObject.activeInHierarchy) return;
            Vector3 q = pk.transform.position;
            float dx = q.x - pp.x, dy = q.y - pp.y;
            // Chests are always sent so the agent can learn to go fetch them.
            if (pk.PickupType != ItemType.TREASURE && (Math.Abs(dx) > rx || Math.Abs(dy) > ry))
            {
                if (ObsVersion >= 4 && pk.PickupType == ItemType.GEM) Obs4.AddFarGem(dx, dy, pk.Value);
                return;
            }
            int k = _np * 4;
            Pickups[k] = dx; Pickups[k + 1] = dy; Pickups[k + 2] = (float)pk.PickupType; Pickups[k + 3] = pk.Value;
            _np++;
        }

        static void AddEnemies(PhysicsGroup group, Vector3 pp, float rx, float ry, float dt, bool ignoresProjectiles, float halfH)
        {
            if (group == null) return;
            foreach (var go in group.getChildren())
            {
                if (_ne >= MaxEnemies) return;
                if (go == null || !go.active) continue;
                var e = go as EnemyController;
                if (e == null || e.IsDead) continue;
                _nAll++;
                Vector3 q = e.transform.position;
                float dx = q.x - pp.x, dy = q.y - pp.y;
                if (Math.Abs(dx) > rx || Math.Abs(dy) > ry) continue;
                float vx = 0f, vy = 0f;
                if (ObsVersion >= 2)
                {
                    // Velocity from the position change since the last observation, so knockback and
                    // forced movement count too. New enemies start at zero.
                    if (dt > 0f && _lastPos.TryGetValue(e, out var lp)) { vx = (q.x - lp.x) / dt; vy = (q.y - lp.y) / dt; }
                    _nextPos[e] = q;
                }
                int k = _ne * 6;
                Enemies[k] = dx; Enemies[k + 1] = dy; Enemies[k + 2] = vx; Enemies[k + 3] = vy;
                Enemies[k + 4] = e.NormalizedHp; Enemies[k + 5] = e.IsBoss ? -e.AttackPower : e.AttackPower;
                if (ObsVersion >= 4) Obs4.SetEnemy(_ne, e, ignoresProjectiles, halfH);
                _ne++;
            }
        }

        static void FillInventory(CharacterController p)
        {
            void AddList(List<Equipment> list, bool passiveList)
            {
                if (list == null) return;
                foreach (var eq in list)
                {
                    if (_ninv >= MaxInv || eq == null) continue;
                    int k = _ninv * 4;
                    Inv[k] = (int)eq.Type; Inv[k + 1] = eq.Level; Inv[k + 2] = passiveList || eq.IsPowerup() ? 1f : 0f; Inv[k + 3] = eq.LevelsNumber;
                    if (ObsVersion >= 4) Obs4.SetInv(_ninv, eq, Inv[k + 2] > 0.5f);
                    _ninv++;
                    if (!passiveList && LevelUpPolicy.IsEvolved(eq.Type)) Header[17] += 1f;
                }
            }
            AddList(p.WeaponsManager?.ActiveEquipment, false);
            AddList(p.AccessoriesManager?.ActiveEquipment, true);
        }
    }

    // The agent's move replaces the joystick for the main player, exactly where the game reads it.
    // Input blocks (cutscenes) and forced-movement effects keep priority.
    [HarmonyPatch(typeof(CharacterController), "HandlePlayerInput")]
    static class BotMovePatch
    {
        internal static readonly AccessTools.FieldRef<CharacterController, Vector2> Raw =
            AccessTools.FieldRefAccess<CharacterController, Vector2>("_currentDirectionRaw");
        static readonly AccessTools.FieldRef<CharacterController, bool> Blocked =
            AccessTools.FieldRefAccess<CharacterController, bool>("_blockInput");
        static readonly FieldInfo Deficiency = AccessTools.Field(typeof(CharacterController), "_deficiencyControl");
        static readonly Action<CharacterController> Process =
            AccessTools.MethodDelegate<Action<CharacterController>>(AccessTools.Method(typeof(CharacterController), "ProcessRawDirection"));

        static void Postfix(CharacterController __instance)
        {
            if (!BotLink.Controlling) return;
            var gm = GM.Core;
            if (gm == null || __instance != gm.Player) return;
            if (Blocked(__instance) || Deficiency.GetValue(__instance) != null) return;
            Raw(__instance) = BotLink.Move;
            Process(__instance);
        }
    }

    // Keep the in-memory profile fixed between runs: no achievement unlocks (they add weapons and
    // characters to the pools and would make the environment drift). Bot builds only.
    [HarmonyPatch(typeof(AchievementManager), nameof(AchievementManager.Unlock))]
    static class FreezeUnlockPatch
    {
        static bool Prefix(ref bool __result)
        {
            if (!Plugin.FreezeProfile) return true;
            __result = false;
            return false;
        }
    }

    [HarmonyPatch(typeof(AchievementManager), nameof(AchievementManager.UnlockAchievementDirectly))]
    static class FreezeUnlockDirectPatch
    {
        static bool Prefix() => !Plugin.FreezeProfile;
    }
}
