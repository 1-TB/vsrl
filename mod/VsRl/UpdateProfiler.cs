using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Reflection;
using HarmonyLib;
using UnityEngine;

namespace VsRl
{
    // Opt-in (VSRL_PROFILE=2): times every declared MonoBehaviour.Update in non-engine assemblies.
    static class UpdateProfiler
    {
        static readonly Dictionary<MethodBase, double[]> Stats = new Dictionary<MethodBase, double[]>(); // ms, calls
        static long _frames;
        public static int Patched;

        static readonly string[] Skip = { "UnityEngine.CoreModule", "System", "mscorlib", "netstandard", "Mono.", "BepInEx", "0Harmony", "HarmonyX", "MonoMod" };

        public static void Install(Harmony h, bool gameUpdates = false)
        {
            var pre = new HarmonyMethod(typeof(UpdateProfiler).GetMethod(nameof(Pre), BindingFlags.Static | BindingFlags.NonPublic));
            var post = new HarmonyMethod(typeof(UpdateProfiler).GetMethod(nameof(Post), BindingFlags.Static | BindingFlags.NonPublic));
            foreach (var asm in AppDomain.CurrentDomain.GetAssemblies())
            {
                var an = asm.GetName().Name;
                if (Skip.Any(s => an.StartsWith(s))) continue;
                Type[] types;
                try { types = asm.GetTypes(); } catch (ReflectionTypeLoadException e) { types = e.Types.Where(t => t != null).ToArray(); }
                foreach (var t in types)
                {
                    if (t.ContainsGenericParameters || !typeof(MonoBehaviour).IsAssignableFrom(t)) continue;
                    // Level 3 also times each GameMonoBehaviour's OnUpdate (the game's per-object logic pass).
                    var names = gameUpdates && typeof(GameMonoBehaviour).IsAssignableFrom(t) ? new[] { "Update", "OnUpdate" } : new[] { "Update" };
                    foreach (var name in names)
                    {
                        var m = t.GetMethod(name, BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly, null, Type.EmptyTypes, null);
                        if (m == null || m.IsAbstract || m.GetMethodBody() == null) continue;
                        try { h.Patch(m, pre, post); Patched++; } catch { }
                    }
                }
            }
        }

        // Level 4 (VSRL_PROFILE=4): also the arcade-physics internals (PhaserPort assembly), inclusive times.
        static readonly (string type, string[] names)[] PhysicsTargets =
        {
            ("World", new[] { "update", "step", "postUpdate", "UpdateGroups", "collideObjects", "collideSpriteVsGroup", "collideGroupVsGroup",
                              "collideHandler", "separate", "separateCircle", "EnsureTreeBuilt", "RefreshKmCache", "collideSpriteVsTilemapLayer",
                              "collideSpriteVsTilemapLayerFast", "collideGroupVsTilemapLayer", "BudgetedOverlap", "intersects", "circleBodyIntersects" }),
            ("RBush", new[] { "load", "clear", "search" }),
            ("Collider", new[] { "update" }), ("CircleSpecificCollider", new[] { "update" }), ("TilemapSetCollider", new[] { "update" }),
            ("Body", new[] { "preUpdate", "update", "postUpdate" }),
            ("Group", new[] { "UpdateHashSetElements", "getChildren", "contains" }),
        };
        public static void InstallPhysics(Harmony h)
        {
            var pre = new HarmonyMethod(typeof(UpdateProfiler).GetMethod(nameof(Pre), BindingFlags.Static | BindingFlags.NonPublic));
            var post = new HarmonyMethod(typeof(UpdateProfiler).GetMethod(nameof(Post), BindingFlags.Static | BindingFlags.NonPublic));
            var asm = AppDomain.CurrentDomain.GetAssemblies().FirstOrDefault(a => a.GetName().Name == "PhaserPort");
            if (asm == null) return;
            foreach (var (tn, names) in PhysicsTargets)
            {
                var t = asm.GetType(tn);
                if (t == null) continue;
                foreach (var m in t.GetMethods(BindingFlags.Instance | BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly))
                {
                    if (Array.IndexOf(names, m.Name) < 0 || m.IsAbstract || m.ContainsGenericParameters || m.GetMethodBody() == null) continue;
                    try { h.Patch(m, pre, post); Patched++; } catch { }
                }
            }
        }

        static void Pre(out long __state) => __state = Stopwatch.GetTimestamp();

        static void Post(long __state, MethodBase __originalMethod)
        {
            var ms = (Stopwatch.GetTimestamp() - __state) * 1000.0 / Stopwatch.Frequency;
            if (!Stats.TryGetValue(__originalMethod, out var s)) Stats[__originalMethod] = s = new double[2];
            s[0] += ms; s[1] += 1;
        }

        public static void Frame() => _frames++;

        public static string TakeReport(int top = 20)
        {
            if (_frames == 0) return "{}";
            var inv = System.Globalization.CultureInfo.InvariantCulture;
            var items = Stats.OrderByDescending(kv => kv.Value[0]).Take(top)
                .Select(kv => $"\"{kv.Key.DeclaringType.FullName}.{kv.Key.Name}\":[{(kv.Value[0] / _frames).ToString("0.###", inv)},{(kv.Value[1] / _frames).ToString("0.#", inv)}]");
            var r = "{" + string.Join(",", items) + "}";
            Stats.Clear(); _frames = 0;
            return r;
        }
    }
}
