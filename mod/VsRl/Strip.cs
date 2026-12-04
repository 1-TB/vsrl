using HarmonyLib;

namespace VsRl
{
    // Cosmetic work switched off in headless copies during normal play (VSRL_STRIP, default on).
    // Validated against kills/level at equal game time. Sprite animation is deliberately NOT stripped:
    // ~18 weapons and props finish gameplay actions (despawn, fire) on animation completion.
    static class Strip
    {
        public static bool Active;      // UI input raycasts off
        public static bool InputActive; // device polling off (bot mode only: nothing reads input)
    }

    [HarmonyPatch(typeof(UnityEngine.EventSystems.EventSystem), "Update")]
    static class StripEventSystemPatch
    {
        static bool Prefix() => !Strip.Active;
    }

    [HarmonyPatch]
    static class StripRewiredPatch
    {
        static System.Reflection.MethodBase TargetMethod() => AccessTools.Method(typeof(Rewired.InputManager_Base), "Update");
        static bool Prefix() => !Strip.InputActive;
    }
}
