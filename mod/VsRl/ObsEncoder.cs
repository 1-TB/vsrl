// Obs v3 (VSRL_OBS=3): the trainer's 555-float feature vector (py/vsenv2.py encode + encode3), computed
// here so the single-threaded trainer only has to copy it. Encoding was ~30% of the trainer's rollout loop;
// spread over the game copies it is a few microseconds each.
//
// This is a line-by-line port and must stay in step with vsenv2.py. VSRL_OBS_CHECK=1 makes the game send
// the raw v2 message before every v3 one so py/test_modenc.py can compare the two encoders on live states.
// Expected differences: float rounding (~1e-6), and the order of enemies/pickups at exactly equal distance.

using System;

namespace VsRl
{
    static class ObsEncoder
    {
        public const int KEnemies = 32, KPickups = 16, Sectors = 16, KOpts = 4, Buckets = 48;
        public const int PFeats = 8, EFeats = 5, PkFeats = 5, OptFeats = 5 + 1 + Buckets;
        public const int OffE = PFeats;
        public const int OffPk = OffE + KEnemies * EFeats;
        public const int OffChest = OffPk + KPickups * PkFeats;
        public const int OffSect = OffChest + 3;
        public const int OffInv = OffSect + 2 * Sectors;
        public const int OffOpt = OffInv + Buckets + 2;
        public const int Dim2 = OffOpt + KOpts * OptFeats;  // encoder v2
        public const int Dim = Dim2 + KOpts + 2;            // encoder v3 = 555
        const int Gem = 6, Treasure = 8, Roast = 12;
        const float TwoPi = 6.2831855f;

        public static readonly float[] Out = new float[Obs4.Dim];  // v3 fills [0, Dim); Obs4 appends after it
        // Nearest-first order of the enemies/pickups that made it into the vector (indices into the raw lists), for Obs4.
        public static readonly int[] EnemyOrder = new int[KEnemies], PickupOrder = new int[KPickups];
        public static int NEnemyOrder, NPickupOrder;
        static readonly float[] Keys = new float[1024];
        static readonly int[] Idx = new int[1024];
        static readonly int[] Near = new int[Sectors], Mid = new int[Sectors];

        // vsenv2.bucket: weapon/passive types hashed into Buckets slots; pickup options (>= 100000) use the last.
        public static int BucketOf(float typeId) => Bucket(typeId);

        static int Bucket(float typeId)
        {
            int t = (int)typeId;
            if (t >= 100000) return Buckets - 1;
            int m = t % (Buckets - 1);
            return m < 0 ? m + Buckets - 1 : m;
        }

        // Header, enemies (n x 6), pickups (n x 4), inventory (n x 4) and options (n x 4) as BotLink.Fill left them.
        public static void Encode(float[] h, float[] en, int ne, float[] pk, int np, float[] inv, int ninv, float[] opts, int nopt)
        {
            var o = Out;
            Array.Clear(o, 0, Dim);
            NEnemyOrder = NPickupOrder = 0;
            float s = Math.Max(h[9], 1e-3f);
            float maxhp = Math.Max(h[2], 1f);
            o[0] = h[1] / maxhp; o[1] = h[3] / 50f; o[2] = h[10]; o[3] = h[11]; o[4] = h[0] / 1800f;
            o[5] = Math.Min(maxhp / 200f, 2f); o[6] = (int)h[15] == 1 ? 1f : 0f; o[7] = nopt / (float)KOpts;

            if (ne > 0)
            {
                Array.Clear(Near, 0, Sectors); Array.Clear(Mid, 0, Sectors);
                for (int i = 0; i < ne; i++)
                {
                    float x = en[i * 6] / s, y = en[i * 6 + 1] / s;
                    float d2 = x * x + y * y;
                    Keys[i] = d2; Idx[i] = i;
                    float d = (float)Math.Sqrt(d2);
                    if (d < 2.0f)
                    {
                        // Python: (arctan2(y, x) / 2pi * SECTORS).astype(int64) % SECTORS (truncates toward zero).
                        int a = (int)((float)Math.Atan2(y, x) / TwoPi * Sectors) % Sectors;
                        if (a < 0) a += Sectors;
                        if (d < 0.6f) Near[a]++; else Mid[a]++;
                    }
                }
                int k = Math.Min(KEnemies, ne);
                Array.Sort(Keys, Idx, 0, ne);
                for (int j = 0; j < k; j++)
                {
                    int i = Idx[j], b = OffE + j * EFeats;
                    o[b] = en[i * 6] / s; o[b + 1] = en[i * 6 + 1] / s;
                    o[b + 2] = Clamp5(en[i * 6 + 2] / s); o[b + 3] = Clamp5(en[i * 6 + 3] / s);
                    o[b + 4] = en[i * 6 + 5] < 0f ? 2f : 1f;  // 1 enemy, 2 boss, 0 empty
                    EnemyOrder[j] = i;
                }
                NEnemyOrder = k;
                for (int a = 0; a < Sectors; a++)
                {
                    o[OffSect + a] = (float)Math.Log(1.0 + Near[a]);
                    o[OffSect + Sectors + a] = (float)Math.Log(1.0 + Mid[a]);
                }
            }

            if (np > 0)
            {
                int m = 0, chest = -1;
                float chestD2 = float.MaxValue;
                for (int i = 0; i < np; i++)
                {
                    float x = pk[i * 4] / s, y = pk[i * 4 + 1] / s;
                    float d2 = x * x + y * y;
                    if ((int)pk[i * 4 + 2] == Treasure)
                    {
                        if (d2 < chestD2) { chestD2 = d2; chest = i; }  // first nearest, like argmin
                        continue;
                    }
                    Keys[m] = d2; Idx[m] = i; m++;
                }
                if (m > 0)
                {
                    int k = Math.Min(KPickups, m);
                    Array.Sort(Keys, Idx, 0, m);
                    for (int j = 0; j < k; j++)
                    {
                        int i = Idx[j], b = OffPk + j * PkFeats, t = (int)pk[i * 4 + 2];
                        o[b] = pk[i * 4] / s; o[b + 1] = pk[i * 4 + 1] / s;
                        o[b + 2] = t == Gem ? 1f : 0f;
                        o[b + 3] = t == Roast ? 1f : 0f;
                        o[b + 4] = t != Gem && t != Roast ? 1f : 0f;
                        PickupOrder[j] = i;
                    }
                    NPickupOrder = k;
                }
                if (chest >= 0)
                {
                    float cx = pk[chest * 4] / s, cy = pk[chest * 4 + 1] / s;
                    float dist = (float)Math.Sqrt((double)cx * cx + (double)cy * cy);
                    float dd = Math.Max(dist, 1e-6f);
                    o[OffChest] = cx / dd; o[OffChest + 1] = cy / dd; o[OffChest + 2] = Math.Min(dist / 4f, 1f);
                }
            }

            if (ninv > 0)
            {
                int weapons = 0, passives = 0;
                for (int i = 0; i < ninv; i++)
                {
                    int b = OffInv + Bucket(inv[i * 4]);
                    float v = inv[i * 4 + 1] / Math.Max(inv[i * 4 + 3], 1f);
                    if (v > o[b]) o[b] = v;
                    if (inv[i * 4 + 2] < 0.5f) weapons++; else passives++;
                }
                o[OffInv + Buckets] = weapons / 6f;
                o[OffInv + Buckets + 1] = passives / 6f;
            }

            for (int j = 0; j < Math.Min(nopt, KOpts); j++)
            {
                int b = OffOpt + j * OptFeats, c = (int)opts[j * 4 + 1];
                if (c >= 1 && c <= 5) o[b + c - 1] = 1f;
                o[b + 5] = opts[j * 4 + 2] / 8f;
                o[b + 6 + Bucket(opts[j * 4])] = 1f;
                o[Dim2 + j] = opts[j * 4 + 3];  // v3: evolution-pair flag
            }
            o[Dim2 + KOpts] = h[17] / 6f;
            o[Dim2 + KOpts + 1] = Math.Min(h[16] / 10f, 2f);
        }

        static float Clamp5(float v) => v < -5f ? -5f : (v > 5f ? 5f : v);
    }
}
