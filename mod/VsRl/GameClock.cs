using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Reflection.Emit;
using HarmonyLib;
using UnityEngine;

namespace VsRl
{
    // One clock for the whole game. With a fixed frame step the game simulates 1/60 s per frame, but
    // the UI stack (DOTween's independent tweens, Doozy's views, popups, wait nodes and its flow-graph
    // loop detector, the game's UI timers and hit-stop freeze) reads wall-clock time. At hundreds of
    // frames per second that desyncs the two: popups queue up faster than the UI can close them and
    // Doozy throws "Nody detected an Infinite Loop". Every such read is redirected here, so UI timing
    // runs on game time exactly as it would at 60 fps.
    public static class GameClock
    {
        public static float Step; // seconds of game time per frame; 0 = leave real time alone

        public static float Now => Step > 0f ? Time.frameCount * Step : Time.realtimeSinceStartup;
        public static double NowD => Step > 0f ? Time.frameCount * (double)Step : Time.realtimeSinceStartupAsDouble;
        // "Unscaled" time also runs on the wall clock under captureDeltaTime, so it is redirected too.
        public static float UnscaledNow => Step > 0f ? Time.frameCount * Step : Time.unscaledTime;
        public static double UnscaledNowD => Step > 0f ? Time.frameCount * (double)Step : Time.unscaledTimeAsDouble;
        public static float UnscaledDelta => Step > 0f ? Step : Time.unscaledDeltaTime;

        static readonly MethodInfo RealF = AccessTools.PropertyGetter(typeof(Time), nameof(Time.realtimeSinceStartup));
        static readonly MethodInfo RealD = AccessTools.PropertyGetter(typeof(Time), nameof(Time.realtimeSinceStartupAsDouble));
        static readonly MethodInfo NowF = AccessTools.PropertyGetter(typeof(GameClock), nameof(Now));
        static readonly MethodInfo NowDM = AccessTools.PropertyGetter(typeof(GameClock), nameof(NowD));
        static readonly Dictionary<MethodInfo, MethodInfo> Map = new Dictionary<MethodInfo, MethodInfo>
        {
            [RealF] = NowF,
            [RealD] = NowDM,
            [AccessTools.PropertyGetter(typeof(Time), nameof(Time.unscaledTime))] = AccessTools.PropertyGetter(typeof(GameClock), nameof(UnscaledNow)),
            [AccessTools.PropertyGetter(typeof(Time), nameof(Time.unscaledTimeAsDouble))] = AccessTools.PropertyGetter(typeof(GameClock), nameof(UnscaledNowD)),
            [AccessTools.PropertyGetter(typeof(Time), nameof(Time.unscaledDeltaTime))] = AccessTools.PropertyGetter(typeof(GameClock), nameof(UnscaledDelta)),
        };

        public static (int patched, int failed) Install(Harmony h, IEnumerable<Assembly> assemblies, IEnumerable<MethodBase> extra)
        {
            var tr = new HarmonyMethod(typeof(GameClock).GetMethod(nameof(Transpiler), BindingFlags.Static | BindingFlags.NonPublic));
            int ok = 0, bad = 0;
            foreach (var m in assemblies.SelectMany(MethodsCalling).Concat(extra).Distinct())
            {
                try { h.Patch(m, transpiler: tr); ok++; }
                catch (Exception e) { bad++; Plugin.Emit("clock_patch_fail", $"\"method\":\"{m.DeclaringType?.FullName}.{m.Name}\",\"err\":\"{e.GetType().Name}\""); }
            }
            return (ok, bad);
        }

        static IEnumerable<CodeInstruction> Transpiler(IEnumerable<CodeInstruction> instructions)
        {
            foreach (var i in instructions)
            {
                if ((i.opcode == OpCodes.Call || i.opcode == OpCodes.Callvirt) && i.operand is MethodInfo mi && Map.TryGetValue(mi, out var to))
                {
                    i.opcode = OpCodes.Call;
                    i.operand = to;
                }
                yield return i;
            }
        }

        // Methods whose IL reads any of the wall clocks in Map. Scans raw IL for call tokens and
        // resolves each distinct token once per module.
        static IEnumerable<MethodBase> MethodsCalling(Assembly asm) => MethodsCalling(asm, Map.ContainsKey);

        // Methods whose IL calls a method that `wanted` accepts (also used by Headless for Screen reads).
        internal static IEnumerable<MethodBase> MethodsCalling(Assembly asm, Func<MethodInfo, bool> wanted)
        {
            var found = new List<MethodBase>();
            Type[] types;
            try { types = asm.GetTypes(); }
            catch (ReflectionTypeLoadException e) { types = e.Types.Where(t => t != null).ToArray(); }
            var cache = new Dictionary<int, bool>();
            const BindingFlags all = BindingFlags.Instance | BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;
            foreach (var t in types)
            {
                if (t.ContainsGenericParameters) continue;
                IEnumerable<MethodBase> methods;
                try { methods = t.GetMethods(all).Cast<MethodBase>().Concat(t.GetConstructors(all)); }
                catch (Exception) { continue; }
                foreach (var m in methods)
                {
                    if (m.IsAbstract || m.ContainsGenericParameters) continue;
                    byte[] il;
                    try { il = m.GetMethodBody()?.GetILAsByteArray(); } catch (Exception) { continue; }
                    if (il == null) continue;
                    for (int k = 0; k + 4 < il.Length; k++)
                    {
                        if (il[k] != 0x28 && il[k] != 0x6F) continue; // call / callvirt
                        int tok = BitConverter.ToInt32(il, k + 1);
                        int table = (tok >> 24) & 0xFF;
                        if (table != 0x0A && table != 0x06) continue; // MemberRef / MethodDef
                        if (!cache.TryGetValue(tok, out bool hit))
                        {
                            try { hit = m.Module.ResolveMethod(tok) is MethodInfo r && wanted(r); }
                            catch (Exception) { hit = false; }
                            cache[tok] = hit;
                        }
                        if (hit) { found.Add(m); break; }
                    }
                }
            }
            return found;
        }
    }
}
