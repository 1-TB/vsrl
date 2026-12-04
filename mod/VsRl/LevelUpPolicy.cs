using System.Collections.Generic;
using System.Linq;
using HarmonyLib;
using VampireSurvivors;
using VampireSurvivors.Data;

namespace VsRl
{
    // Scripted level-up choice when the agent doesn't choose. "evo" (default): evolution-aware, using the
    // game's own evoSynergy data - upgrade a weapon whose evolution partner is owned, then take a passive
    // that pairs with an owned weapon, then a new weapon (a little higher if its partner is owned), then
    // weapon upgrades, then passives. "weapons": new weapon > weapon upgrade > passive (run 3).
    // "first": always the first option (runs 1 and 2). "agent" is handled by Plugin/BotLink.
    static class LevelUpPolicy
    {
        public static string Mode = "evo";

        static readonly AccessTools.FieldRef<LevelUpItemUI, WeaponType> Type = AccessTools.FieldRefAccess<LevelUpItemUI, WeaponType>("_type");
        static readonly AccessTools.FieldRef<LevelUpItemUI, bool> IsNew = AccessTools.FieldRefAccess<LevelUpItemUI, bool>("_isNew");
        static readonly AccessTools.FieldRef<LevelUpItemUI, bool> IsLimitBreak = AccessTools.FieldRefAccess<LevelUpItemUI, bool>("_isLimitBreak");
        static readonly AccessTools.FieldRef<LevelUpItemUI, VampireSurvivors.Data.Weapons.WeaponData> Data = AccessTools.FieldRefAccess<LevelUpItemUI, VampireSurvivors.Data.Weapons.WeaponData>("_data");

        // Passive items (Armor, Spinach, Laurel...) are WeaponTypes too; WeaponData.isPowerUp marks them.
        static bool IsWeapon(LevelUpItemUI o) => Type(o) != WeaponType.VOID && !(Data(o)?.isPowerUp ?? false);

        public static string Describe(LevelUpItemUI o)
        {
            if (IsLimitBreak(o)) return "limitbreak";
            var t = Type(o);
            string evo = PairsWithOwned(o) ? "*" : "";
            if (IsWeapon(o)) return (IsNew(o) ? "new:" : "up:") + t + evo;
            if (t != WeaponType.VOID) return (IsNew(o) ? "newpassive:" : "passive:") + t + evo;
            return "pickup:" + o.ItemType;
        }

        static readonly AccessTools.FieldRef<LevelUpItemUI, int> CurLevel = AccessTools.FieldRefAccess<LevelUpItemUI, int>("_currentLevel");

        // For the trainer (obs v2): type id (WeaponType, or 100000 + ItemType for pickups), category
        // (1 new weapon, 2 weapon upgrade, 3 new passive, 4 passive upgrade, 5 other), level after taking it.
        public static (float type, float category, float level, float evo) Features(LevelUpItemUI o)
        {
            var t = Type(o);
            float lvl = CurLevel(o), evo = PairsWithOwned(o) ? 1f : 0f;
            if (IsLimitBreak(o)) return ((int)t, 5f, lvl, 0f);
            if (IsWeapon(o)) return ((int)t, IsNew(o) ? 1f : 2f, lvl, evo);
            if (t != WeaponType.VOID) return ((int)t, IsNew(o) ? 3f : 4f, lvl, evo);
            return (100000 + (int)o.ItemType, 5f, lvl, 0f);
        }

        static VampireSurvivors.Data.Weapons.WeaponData DataOf(WeaponType t)
        {
            var all = VampireSurvivors.Framework.GM.Core?.DataManager?.GetConvertedWeapons();
            return all != null && all.TryGetValue(t, out var list) && list != null && list.Count > 0 ? list[0] : null;
        }

        static IEnumerable<WeaponType> Owned()
        {
            var p = VampireSurvivors.Framework.GM.Core?.Player;
            if (p == null) yield break;
            if (p.WeaponsManager?.ActiveEquipment != null) foreach (var e in p.WeaponsManager.ActiveEquipment) if (e != null) yield return e.Type;
            if (p.AccessoriesManager?.ActiveEquipment != null) foreach (var e in p.AccessoriesManager.ActiveEquipment) if (e != null) yield return e.Type;
        }

        public static bool IsEvolved(WeaponType t) => DataOf(t)?.isEvolution ?? false;

        // Does this option form an evolution pair with something already owned? Either the option's own
        // evoSynergy lists an owned item, or an owned item's evoSynergy lists the option.
        public static bool PairsWithOwned(LevelUpItemUI o)
        {
            var t = Type(o);
            if (t == WeaponType.VOID || IsLimitBreak(o)) return false;
            var owned = new HashSet<WeaponType>(Owned());
            var d = Data(o) ?? DataOf(t);
            if (d != null && d.evoSynergy != null && !string.IsNullOrEmpty(d.evoInto))
                foreach (var s in d.evoSynergy) if (s != t && owned.Contains(s)) return true;
            foreach (var w in owned)
            {
                if (w == t) continue;
                var wd = DataOf(w);
                if (wd?.evoSynergy != null && !string.IsNullOrEmpty(wd.evoInto) && wd.evoSynergy.Contains(t)) return true;
            }
            return false;
        }

        static float Score(LevelUpItemUI o)
        {
            if (IsLimitBreak(o)) return 0f;
            bool weapon = IsWeapon(o), passive = !weapon && Type(o) != WeaponType.VOID;
            if (Mode == "evo")
            {
                bool pair = PairsWithOwned(o);
                if (weapon && !IsNew(o) && pair) return 5f;     // rush a weapon whose partner we hold to max
                if (passive && IsNew(o) && pair) return 4.5f;  // take the partner of a weapon we hold
                if (weapon && IsNew(o)) return pair ? 3.5f : 3f;
                if (weapon) return 2f;
                if (passive) return pair ? 1.5f : 1f;
                return 0f;
            }
            if (weapon) return IsNew(o) ? 3f : 2f;
            return passive ? 1f : 0f;
        }

        public static int Pick(List<LevelUpItemUI> options)
        {
            if (Mode == "first" || options.Count == 0) return 0;
            int best = 0; float bestScore = -1f;
            for (int i = 0; i < options.Count; i++)
            {
                float s = Score(options[i]);
                if (s > bestScore) { best = i; bestScore = s; }
            }
            return best;
        }
    }
}
