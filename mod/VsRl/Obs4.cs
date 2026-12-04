// Obs v4 (VSRL_OBS=4, mod 0.7): the v3 vector (ObsEncoder, 555 floats, unchanged) followed by 814 more, so a model
// trained on v3 can be widened with zero weights on the new inputs and start out playing exactly as before.
// Distances are in half-view heights (s = camera half-height), as in v3. Grids span the screen: 15 x 9 cells of
// 0.24 x 0.24, x in [-1.8, 1.8], y in [-1.08, 1.08], row-major from the bottom-left cell.
//
//   offset  size  block
//      555    20  player: xp progress to next level, HP change since the last observation (/max HP), own velocity
//                 (x, y; half-heights/s), commanded move (x, y), move speed, magnet radius, might, area, cooldown,
//                 amount, armor/10, recovery, duration, projectile speed, growth, invulnerable now,
//                 log1p(enemies alive anywhere)/6, luck
//      575   288  for the 32 nearest enemies, same order as v3: log10(1+hp)/3, hp fraction, log10(1+damage)/2,
//                 speed/100, log10(1+xp dropped)/2, radius, passes walls, ranged attacker, immune to projectiles
//      863    48  enemy counts beyond 2.0 by 16 directions (log1p); enemy HP totals by direction within 0.6 and
//                 0.6-2.0 (log10(1+sum)/3) - same direction sectors as v3
//      911    80  for the 16 nearest pickups, same order as v3: log10(1+value)/2 (gem XP), vacuum, rosary,
//                 orologion, little heart
//      991    32  gem XP by direction within 1.0 and beyond 1.0 (log10(1+sum)/2)
//     1023     4  gems beyond the sent range (off screen): log1p(count)/5, log10(1+XP)/3, XP-weighted direction (x, y)
//     1027    48  weapon readiness by inventory bucket (fraction of the firing interval elapsed)
//     1075   135  own damage grid: cell area covered by the player's projectiles/hitboxes (clipped to 1)
//     1210   135  wall grid: fraction of the cell that blocks the player (Walls, PlayerWall, Obstacle tiles)
//     1345    16  wall rays: distance to the first blocking tile in 16 directions (k * 22.5 deg), /3, 1 = none
//     1361     8  nearest 4 destructibles (light sources): dx, dy
//     1369        total

using System;
using System.Collections.Generic;
using System.Globalization;
using HarmonyLib;
using Unity.Mathematics;
using UnityEngine;
using VampireSurvivors.Framework;
using VampireSurvivors.Framework.TimerSystem;
using VampireSurvivors.Objects;
using VampireSurvivors.Objects.Characters;
using VampireSurvivors.Objects.Weapons;
using CharacterController = VampireSurvivors.Objects.Characters.CharacterController;

namespace VsRl
{
    static class Obs4
    {
        public const int PX = 20, EX = 9, PKX = 5, Rays = 16, NDestr = 4, GX = 15, GY = 9;
        public const float Cell = 0.24f, GridX0 = -1.8f, GridY0 = -1.08f, RayMax = 3.0f, RayStep = 0.06f;
        public const int OffP = ObsEncoder.Dim;                                   // 555
        public const int OffE = OffP + PX;                                        // 575
        public const int OffES = OffE + ObsEncoder.KEnemies * EX;                 // 863
        public const int OffPk = OffES + 3 * ObsEncoder.Sectors;                  // 911
        public const int OffGS = OffPk + ObsEncoder.KPickups * PKX;               // 991
        public const int OffFG = OffGS + 2 * ObsEncoder.Sectors;                  // 1023
        public const int OffRdy = OffFG + 4;                                      // 1027
        public const int OffDmg = OffRdy + ObsEncoder.Buckets;                    // 1075
        public const int OffWall = OffDmg + GX * GY;                              // 1210
        public const int OffRay = OffWall + GX * GY;                              // 1345
        public const int OffDes = OffRay + Rays;                                  // 1361
        public const int Dim = OffDes + 2 * NDestr;                               // 1369
        const int Gem = 6, Rosary = 9, Vacuum = 10, Orologion = 11, RosaryX = 30, LittleHeart = 18;
        const float TwoPi = 6.2831855f;

        public static bool Debug;
        static readonly float[] Player = new float[PX];
        static readonly float[] EnemyX = new float[1024 * EX];
        static readonly float[] InvReady = new float[32];
        static readonly float[] DmgGrid = new float[GX * GY], WallGrid = new float[GX * GY], RayDist = new float[Rays];
        static readonly float[] Destr = new float[2 * NDestr];
        static readonly float[] DKeys = new float[512];
        static readonly float[] DXY = new float[1024];
        static float _farN, _farXp, _farX, _farY;
        static float _lastHp = -1f, _lastT = -1f;
        static Vector3 _lastPP;
        static int _nObs;
        static readonly System.Diagnostics.Stopwatch Watch = new System.Diagnostics.Stopwatch();
        static readonly List<PhaserTilemap> Walls = new List<PhaserTilemap>();
        static readonly AccessTools.FieldRef<Weapon, Timer> FiringTimer = AccessTools.FieldRefAccess<Weapon, Timer>("_firingTimer");

        static int _errors;
        internal static string Esc(string m) =>
            (m.Length > 1500 ? m.Substring(0, 1500) : m).Replace("\\", "/").Replace("\"", "'").Replace("\r", "").Replace("\n", " | ");

        public static void ResetEpisode() { _lastHp = -1f; _lastT = -1f; }

        // Called by BotLink.Fill before enemies and pickups are gathered.
        public static void Begin() { _farN = _farXp = _farX = _farY = 0f; }

        public static void SetEnemy(int k, EnemyController e, bool ignoresProjectiles, float s)
        {
            int b = k * EX;
            var d = e.CurrentEnemyData;
            float r = 0f;
            var body = e.body;
            if (body != null) r = body._isCircle ? body._radius : 0.5f * Math.Max(body._size.x, body._size.y);
            EnemyX[b] = e.Hp; EnemyX[b + 1] = e.NormalizedHp; EnemyX[b + 2] = e.AttackPower; EnemyX[b + 3] = e.Speed * e.Slow;
            EnemyX[b + 4] = d != null ? d.xp : 0f; EnemyX[b + 5] = r / s;
            EnemyX[b + 6] = d != null && d.passThroughWalls ? 1f : 0f;
            EnemyX[b + 7] = d != null && d.bulletType.HasValue ? 1f : 0f;
            EnemyX[b + 8] = ignoresProjectiles ? 1f : 0f;
        }

        public static void AddFarGem(float dx, float dy, float xp)
        {
            float d = (float)Math.Sqrt(dx * dx + dy * dy);
            if (d < 1e-6f) return;
            _farN += 1f; _farXp += xp; _farX += xp * dx / d; _farY += xp * dy / d;
        }

        public static void SetInv(int k, Equipment eq, bool passive)
        {
            float v = 0f;
            if (!passive && eq is Weapon w)
            {
                var t = FiringTimer(w);
                if (t != null && t.Duration > 0f) v = Mathf.Clamp01(t.GetRatioComplete());
            }
            InvReady[k] = v;
        }

        // Everything that needs the live game: player stats, projectiles, walls, destructibles.
        public static void Collect(GameManager gm, CharacterController p, Vector3 pp, float s, float rx, float ry, int nEnemiesAll)
        {
            float now = Time.time, dt = _lastT >= 0f ? now - _lastT : 0f;
            float hp = p.CurrentHealth(), maxhp = Math.Max(p.MaxHp(), 1f);
            var f = Player;
            var luf = gm.LevelUpFactory;
            float xpFrac = 0f;
            if (luf != null)
            {
                float span = luf.XpRequiredToLevelUp - luf.PreviousXpRequiredToLevelUp;
                if (span > 0f) xpFrac = Mathf.Clamp01((p.Xp - luf.PreviousXpRequiredToLevelUp) / span);
            }
            f[0] = xpFrac;
            f[1] = _lastHp >= 0f ? Mathf.Clamp((hp - _lastHp) / maxhp, -1f, 1f) : 0f;
            f[2] = dt > 0f ? (pp.x - _lastPP.x) / dt / s : 0f;
            f[3] = dt > 0f ? (pp.y - _lastPP.y) / dt / s : 0f;
            f[4] = BotLink.Move.x; f[5] = BotLink.Move.y;
            f[6] = p.PMoveSpeed();
            var mag = p.Magnet;
            f[7] = mag != null && mag.body != null ? mag.body._radius / s : 0f;
            f[8] = p.PPowerFinal(); f[9] = p.PArea(); f[10] = p.PCooldown(); f[11] = p.PAmount();
            f[12] = p.PArmor() / 10f; f[13] = p.PRegen(); f[14] = p.PDuration(); f[15] = p.PSpeed(); f[16] = p.PGrowth();
            f[17] = p.IsInvulnerabilityWindowActive() ? 1f : 0f;
            f[18] = (float)Math.Log(1.0 + nEnemiesAll) / 6f;
            f[19] = p.PLuck();
            for (int i = 0; i < PX; i++) f[i] = float.IsNaN(f[i]) ? 0f : Mathf.Clamp(f[i], -5f, 5f);
            _lastHp = hp; _lastT = now; _lastPP = pp;

            if (Debug) Watch.Start();
            try
            {
                CollectDamage(p, pp, s);
                CollectWalls(gm, pp, s);
                CollectDestructibles(gm, pp, s, rx, ry);
            }
            catch (Exception e)
            {
                Array.Clear(DmgGrid, 0, DmgGrid.Length); Array.Clear(WallGrid, 0, WallGrid.Length);
                for (int k = 0; k < Rays; k++) RayDist[k] = 1f;
                Array.Clear(Destr, 0, Destr.Length);
                if (_errors++ < 3) Plugin.Emit("obs4_error", $"\"n\":{_errors},\"msg\":\"{Esc(e.ToString())}\"");
            }
            if (Debug) Watch.Stop();

            if (Debug && ++_nObs % 600 == 1) Report(gm, p, s);
        }

        static void CollectDamage(CharacterController p, Vector3 pp, float s)
        {
            Array.Clear(DmgGrid, 0, DmgGrid.Length);
            var list = p.WeaponsManager?.ActiveEquipment;
            if (list == null) return;
            foreach (var eq in list)
            {
                if (!(eq is Weapon w)) continue;
                var group = w.ProjectileGroup;
                if (group == null) continue;
                foreach (var go in group.getChildren())
                {
                    if (go == null || !go.active) continue;
                    var b = go.body;
                    if (b == null || !b._enable) continue;
                    float x0 = (b._position.x - pp.x) / s, y0 = (b._position.y - pp.y) / s;
                    float x1 = x0 + b._size.x / s, y1 = y0 + b._size.y / s;
                    if (x1 < x0) (x0, x1) = (x1, x0);
                    if (y1 < y0) (y0, y1) = (y1, y0);
                    Rasterize(x0, y0, x1, y1);
                }
            }
            for (int i = 0; i < DmgGrid.Length; i++) if (DmgGrid[i] > 1f) DmgGrid[i] = 1f;
        }

        static void Rasterize(float x0, float y0, float x1, float y1)
        {
            int i0 = Math.Max(0, (int)Math.Floor((x0 - GridX0) / Cell)), i1 = Math.Min(GX - 1, (int)Math.Floor((x1 - GridX0) / Cell));
            int j0 = Math.Max(0, (int)Math.Floor((y0 - GridY0) / Cell)), j1 = Math.Min(GY - 1, (int)Math.Floor((y1 - GridY0) / Cell));
            for (int j = j0; j <= j1; j++)
            {
                float cy0 = GridY0 + j * Cell, oy = Math.Min(y1, cy0 + Cell) - Math.Max(y0, cy0);
                if (oy <= 0f) continue;
                for (int i = i0; i <= i1; i++)
                {
                    float cx0 = GridX0 + i * Cell, ox = Math.Min(x1, cx0 + Cell) - Math.Max(x0, cx0);
                    if (ox > 0f) DmgGrid[j * GX + i] += ox * oy / (Cell * Cell);
                }
            }
        }

        // PhaserTilemap.IsTileAtPosition without its bug: it only checks the index's upper end, so a point on a layer's
        // left/bottom edge (cell -1 after rounding) throws IndexOutOfRangeException. Same lookup, every bound checked.
        static long _chkN, _chkDiff, _chkThrow;

        static bool IsWall(float wx, float wy)
        {
            bool mine = IsWallSafe(wx, wy);
            if (Debug)
            {
                bool orig = false;
                var pos = new float2(wx, wy);
                try { for (int k = 0; k < Walls.Count && !orig; k++) orig = Walls[k].IsTileAtPosition(pos); }
                catch (IndexOutOfRangeException) { _chkThrow++; orig = mine; }
                _chkN++; if (orig != mine) _chkDiff++;
            }
            return mine;
        }

        static bool IsWallSafe(float wx, float wy)
        {
            var pos = new float2(wx, wy);
            for (int k = 0; k < Walls.Count; k++)
            {
                var tm = Walls[k];
                var wb = tm._worldBounds;
                if (wx < wb.x || wx > wb.z || wy < wb.y || wy > wb.w) continue;
                int2 c = tm.data.WorldToCell(pos);
                var bd = tm._bounds;
                int cx = c.x - bd.position.x, cy = c.y - bd.position.y;
                if (cx < 0 || cy < 0 || cx >= bd.size.x || cy >= bd.size.y) continue;
                int idx = cy * bd.size.x + cx;
                if (idx < tm._phaserTiles.Length && tm._phaserTiles[idx] != null) return true;
            }
            return false;
        }

        static void CollectWalls(GameManager gm, Vector3 pp, float s)
        {
            Array.Clear(WallGrid, 0, WallGrid.Length);
            for (int k = 0; k < Rays; k++) RayDist[k] = 1f;
            Walls.Clear();
            var stage = gm.Stage;
            if (stage == null || !stage.HasTileSet || stage.TilingTileset == null) return;
            var all = stage.TilingTileset.GetPhaserTilemaps();
            if (all == null) return;
            // Only layers whose world bounds reach the area we sample (rays reach RayMax half-heights).
            float reach = (RayMax + Cell) * s;
            float qx0 = pp.x - reach, qx1 = pp.x + reach, qy0 = pp.y - reach, qy1 = pp.y + reach;
            foreach (var tm in all)
            {
                if (tm == null || !tm.active || tm._phaserTiles == null) continue;
                var wb = tm._worldBounds;
                if (wb.z < qx0 || wb.x > qx1 || wb.w < qy0 || wb.y > qy1) continue;
                Walls.Add(tm);
            }
            if (Walls.Count == 0) return;
            const float third = Cell / 3f;
            for (int j = 0; j < GY; j++)
                for (int i = 0; i < GX; i++)
                {
                    float cx = GridX0 + (i + 0.5f) * Cell, cy = GridY0 + (j + 0.5f) * Cell;
                    int hits = 0;
                    for (int u = -1; u <= 1; u++)
                        for (int v = -1; v <= 1; v++)
                            if (IsWall(pp.x + (cx + u * third) * s, pp.y + (cy + v * third) * s)) hits++;
                    WallGrid[j * GX + i] = hits / 9f;
                }
            for (int k = 0; k < Rays; k++)
            {
                float a = k * TwoPi / Rays, ux = (float)Math.Cos(a), uy = (float)Math.Sin(a);
                for (float d = RayStep; d <= RayMax + 1e-4f; d += RayStep)
                    if (IsWall(pp.x + ux * d * s, pp.y + uy * d * s)) { RayDist[k] = d / RayMax; break; }
            }
        }

        static void CollectDestructibles(GameManager gm, Vector3 pp, float s, float rx, float ry)
        {
            Array.Clear(Destr, 0, Destr.Length);
            var group = gm.Destructibles;
            if (group == null) return;
            int n = 0;
            foreach (var go in group.getChildren())
            {
                if (n >= DKeys.Length || go == null || !go.active) continue;
                Vector3 q = go.transform.position;
                float dx = q.x - pp.x, dy = q.y - pp.y;
                if (Math.Abs(dx) > rx || Math.Abs(dy) > ry) continue;
                dx /= s; dy /= s;
                DKeys[n] = dx * dx + dy * dy; DXY[2 * n] = dx; DXY[2 * n + 1] = dy; n++;
            }
            for (int m = 0; m < NDestr && m < n; m++)  // selection of the nearest few
            {
                int best = m;
                for (int i = m + 1; i < n; i++) if (DKeys[i] < DKeys[best]) best = i;
                (DKeys[m], DKeys[best]) = (DKeys[best], DKeys[m]);
                (DXY[2 * m], DXY[2 * best]) = (DXY[2 * best], DXY[2 * m]);
                (DXY[2 * m + 1], DXY[2 * best + 1]) = (DXY[2 * best + 1], DXY[2 * m + 1]);
                Destr[2 * m] = DXY[2 * m]; Destr[2 * m + 1] = DXY[2 * m + 1];
            }
        }

        static int Sector(float x, float y)
        {
            int a = (int)((float)Math.Atan2(y, x) / TwoPi * ObsEncoder.Sectors) % ObsEncoder.Sectors;  // as v3
            return a < 0 ? a + ObsEncoder.Sectors : a;
        }

        static float L10(float v) => (float)Math.Log10(1.0 + Math.Max(v, 0f));

        // Appends the v4 blocks to ObsEncoder.Out (after ObsEncoder.Encode has filled the v3 part and the orders).
        public static void Encode(float[] h, float[] en, int ne, float[] pk, int np, float[] inv, int ninv, bool step)
        {
            var o = ObsEncoder.Out;
            Array.Clear(o, OffP, Dim - OffP);
            if (!step) return;  // level-up decisions: v3 part only
            float s = Math.Max(h[9], 1e-3f);
            Array.Copy(Player, 0, o, OffP, PX);

            for (int j = 0; j < ObsEncoder.NEnemyOrder; j++)
            {
                int i = ObsEncoder.EnemyOrder[j], b = OffE + j * EX, x = i * EX;
                o[b] = L10(EnemyX[x]) / 3f; o[b + 1] = Mathf.Clamp01(EnemyX[x + 1]); o[b + 2] = L10(EnemyX[x + 2]) / 2f;
                o[b + 3] = Mathf.Clamp(EnemyX[x + 3] / 100f, 0f, 5f); o[b + 4] = L10(EnemyX[x + 4]) / 2f;
                o[b + 5] = Mathf.Clamp(EnemyX[x + 5], 0f, 2f);
                o[b + 6] = EnemyX[x + 6]; o[b + 7] = EnemyX[x + 7]; o[b + 8] = EnemyX[x + 8];
            }
            for (int i = 0; i < ne; i++)
            {
                float x = en[i * 6] / s, y = en[i * 6 + 1] / s, d = (float)Math.Sqrt(x * x + y * y);
                int a = Sector(x, y);
                if (d >= 2.0f) o[OffES + a] += 1f;
                else if (d < 0.6f) o[OffES + ObsEncoder.Sectors + a] += EnemyX[i * EX];
                else o[OffES + 2 * ObsEncoder.Sectors + a] += EnemyX[i * EX];
            }
            for (int a = 0; a < ObsEncoder.Sectors; a++)
            {
                o[OffES + a] = (float)Math.Log(1.0 + o[OffES + a]);
                o[OffES + ObsEncoder.Sectors + a] = L10(o[OffES + ObsEncoder.Sectors + a]) / 3f;
                o[OffES + 2 * ObsEncoder.Sectors + a] = L10(o[OffES + 2 * ObsEncoder.Sectors + a]) / 3f;
            }

            for (int j = 0; j < ObsEncoder.NPickupOrder; j++)
            {
                int i = ObsEncoder.PickupOrder[j], b = OffPk + j * PKX, t = (int)pk[i * 4 + 2];
                o[b] = L10(pk[i * 4 + 3]) / 2f;
                o[b + 1] = t == Vacuum ? 1f : 0f;
                o[b + 2] = t == Rosary || t == RosaryX ? 1f : 0f;
                o[b + 3] = t == Orologion ? 1f : 0f;
                o[b + 4] = t == LittleHeart ? 1f : 0f;
            }
            for (int i = 0; i < np; i++)
            {
                if ((int)pk[i * 4 + 2] != Gem) continue;
                float x = pk[i * 4] / s, y = pk[i * 4 + 1] / s, d = (float)Math.Sqrt(x * x + y * y);
                o[OffGS + (d < 1.0f ? 0 : ObsEncoder.Sectors) + Sector(x, y)] += pk[i * 4 + 3];
            }
            for (int a = 0; a < 2 * ObsEncoder.Sectors; a++) o[OffGS + a] = L10(o[OffGS + a]) / 2f;
            if (_farN > 0f)
            {
                float norm = (float)Math.Sqrt(_farX * _farX + _farY * _farY);
                o[OffFG] = (float)Math.Log(1.0 + _farN) / 5f; o[OffFG + 1] = L10(_farXp) / 3f;
                if (norm > 1e-6f) { o[OffFG + 2] = _farX / norm; o[OffFG + 3] = _farY / norm; }
            }

            for (int i = 0; i < ninv; i++)
            {
                int b = OffRdy + ObsEncoder.BucketOf(inv[i * 4]);
                if (InvReady[i] > o[b]) o[b] = InvReady[i];
            }
            Array.Copy(DmgGrid, 0, o, OffDmg, DmgGrid.Length);
            Array.Copy(WallGrid, 0, o, OffWall, WallGrid.Length);
            Array.Copy(RayDist, 0, o, OffRay, Rays);
            Array.Copy(Destr, 0, o, OffDes, Destr.Length);
        }

        static void Report(GameManager gm, CharacterController p, float s)
        {
            var ci = CultureInfo.InvariantCulture;
            string F(float v) => v.ToString("0.####", ci);
            float wall = 0f, dmg = 0f, rayMin = 1f;
            for (int i = 0; i < WallGrid.Length; i++) { wall += WallGrid[i]; dmg += DmgGrid[i]; }
            for (int k = 0; k < Rays; k++) rayMin = Math.Min(rayMin, RayDist[k]);
            Plugin.Emit("obs4", $"\"t\":{F(gm.SurvivedSeconds)},\"halfH\":{F(s)},\"tileset\":{(gm.Stage != null && gm.Stage.HasTileSet ? 1 : 0)}," +
                                $"\"collect_us\":{F((float)(Watch.Elapsed.TotalMilliseconds * 1000.0 / Math.Max(_nObs, 1)))}," +
                                $"\"wall_checks\":{_chkN},\"wall_diff\":{_chkDiff},\"wall_throws\":{_chkThrow},\"wall_tilemaps\":{Walls.Count},\"all_tilemaps\":{gm.Stage?.TilingTileset?.GetPhaserTilemaps()?.Count ?? 0},\"wall_cells\":{F(wall)},\"ray_min\":{F(rayMin)},\"dmg_cells\":{F(dmg)}," +
                                $"\"player\":[{string.Join(",", Array.ConvertAll(Player, F))}]");
        }
    }
}
