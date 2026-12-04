using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Reflection.Emit;
using HarmonyLib;
using UnityEngine;
using UnityEngine.Rendering;
using VampireSurvivors.Installers;

namespace VsRl
{
    // Support for running the game with -nographics (Unity's Null graphics device): no GPU context, no textures
    // uploaded, no compositor needed. Each patch here does nothing when a real graphics device is present.
    static class Headless
    {
        public static readonly bool NoGfx = SystemInfo.graphicsDeviceType == GraphicsDeviceType.Null;
        static int _skips;

        // The Null device reports a 640x480 screen and can't be resized (Screen.SetResolution crashes the player). The
        // game sizes its camera render texture from Screen.width/height (CameraExtensions.GetRenderTextureSize), so the
        // view would be 4:3 instead of the 16:9 of a training copy: a different enemy spawn ring, different on-screen
        // weapon targets and a different halfW/halfH in the observation. Every read of Screen.width/height in the game's
        // assemblies is redirected to the size the game was launched with. Only VampireSurvivors.Runtime (camera, stages,
        // enemies, weapons, UI) and ProCamera2D are scanned: scanning Assembly-CSharp or PhaserPort crashed 6 of 30 headless
        // starts (segfault in Mono's GC during reflection), and their only Screen reads are Crystal.SafeArea (phone notches).
        // VSRL_SCREEN_ASMS overrides the list; VSRL_SCREEN_LIST=1 logs every patched method.
        public static int ScreenW = 640, ScreenH = 360;
        public static int Width() => ScreenW;
        public static int Height() => ScreenH;
        static readonly MethodInfo GetW = AccessTools.PropertyGetter(typeof(Screen), nameof(Screen.width));
        static readonly MethodInfo GetH = AccessTools.PropertyGetter(typeof(Screen), nameof(Screen.height));
        static readonly MethodInfo MyW = AccessTools.Method(typeof(Headless), nameof(Width));
        static readonly MethodInfo MyH = AccessTools.Method(typeof(Headless), nameof(Height));

        public static (int patched, int failed) InstallScreen(Harmony h)
        {
            ScreenW = Arg("-screen-width", 640); ScreenH = Arg("-screen-height", 360);
            var tr = new HarmonyMethod(typeof(Headless).GetMethod(nameof(ScreenTranspiler), BindingFlags.Static | BindingFlags.NonPublic));
            var names = (Environment.GetEnvironmentVariable("VSRL_SCREEN_ASMS") ?? "VampireSurvivors.Runtime,ProCamera2D").Split(',');
            var asms = names
                .Select(n => { try { return Assembly.Load(n); } catch (Exception) { return null; } }).Where(a => a != null);
            int ok = 0, bad = 0;
            foreach (var m in asms.SelectMany(a => GameClock.MethodsCalling(a, mi => mi.Equals(GetW) || mi.Equals(GetH))).Distinct())
            {
                if (Environment.GetEnvironmentVariable("VSRL_SCREEN_LIST") == "1")
                    Plugin.Emit("screen_reader", $"\"asm\":\"{m.Module.Assembly.GetName().Name}\",\"type\":\"{m.DeclaringType?.FullName}\",\"method\":\"{m.Name}\",\"params\":{m.GetParameters().Length}");
                try { h.Patch(m, transpiler: tr); ok++; }
                catch (Exception e) { bad++; Plugin.Emit("screen_patch_fail", $"\"method\":\"{m.DeclaringType?.FullName}.{m.Name}\",\"err\":\"{e.GetType().Name}\""); }
            }
            return (ok, bad);
        }

        static IEnumerable<CodeInstruction> ScreenTranspiler(IEnumerable<CodeInstruction> instructions)
        {
            foreach (var i in instructions)
            {
                if ((i.opcode == OpCodes.Call || i.opcode == OpCodes.Callvirt) && i.operand is MethodInfo mi)
                {
                    if (mi.Equals(GetW)) { i.opcode = OpCodes.Call; i.operand = MyW; }
                    else if (mi.Equals(GetH)) { i.opcode = OpCodes.Call; i.operand = MyH; }
                }
                yield return i;
            }
        }

        public static int Arg(string name, int dflt)
        {
            var a = System.Environment.GetCommandLineArgs();
            for (int i = 0; i + 1 < a.Length; i++)
                if (a[i] == name && int.TryParse(a[i + 1], out int v) && v > 0) return v;
            return dflt;
        }

        public static void Skipped(string what)
        {
            if (_skips++ < 20) Plugin.Emit("nogfx_skip", $"\"what\":\"{what}\"");
        }
    }

    // CoreInstaller.SetupGraphics reads Screen.currentResolution (0 x 0 on the Null device) and passes it to
    // Screen.SetResolution, which crashes the player natively ("requesting resize 0 x 0" then SIGSEGV; any size does).
    // Skipped: the screen size the game sees comes from Headless.InstallScreen. The mod sets vsync and the frame rate.
    [HarmonyPatch(typeof(CoreInstaller), "SetupGraphics")]
    static class NoGfxSetupGraphics
    {
        static bool Prefix()
        {
            if (!Headless.NoGfx) return true;
            Headless.Skipped("CoreInstaller.SetupGraphics");
            return false;
        }
    }

    // URP's render with the Null device only fails (it can't create its render textures, thousands of log lines per
    // restart, and the post-processing pass throws). Skip it: Unity's render step still runs, so WaitForEndOfFrame
    // coroutines resume (ScenePreloader waits on one before loading the main menu), but nothing is drawn. During play
    // the mod never renders anyway, so play is unchanged; no game logic here uses URP camera callbacks.
    [HarmonyPatch]
    static class NoGfxRender
    {
        static bool Prepare() => Headless.NoGfx;

        static System.Collections.Generic.IEnumerable<MethodBase> TargetMethods()
        {
            var t = AccessTools.TypeByName("UnityEngine.Rendering.Universal.UniversalRenderPipeline");
            foreach (var m in AccessTools.GetDeclaredMethods(t))
                if (m.Name == "Render" && !m.IsStatic && m.GetParameters().Length == 2) yield return m;
        }

        static bool Prefix() => false;
    }
}
