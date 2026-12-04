using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using UnityEngine.LowLevel;

namespace VsRl
{
    // Opt-in (VSRL_PROFILE=1): puts a timing marker before every Unity player-loop subsystem and at
    // the end of each phase, and attributes the time between markers to the subsystem that ran.
    static class LoopProfiler
    {
        static readonly List<string> Names = new List<string>();
        static double[] _acc;
        static long _last;
        static int _lastIdx = -1;
        static long _frames;
        public static bool Installed;
        public static long FillT, SendT, WaitT; // BotLink.Exchange on decision frames: build obs, write it, wait for the action

        sealed class Marker { }

        public static void Install()
        {
            var loop = PlayerLoop.GetCurrentPlayerLoop();
            var phases = loop.subSystemList;
            for (int i = 0; i < phases.Length; i++)
            {
                var p = phases[i];
                var subs = p.subSystemList ?? new PlayerLoopSystem[0];
                var list = new List<PlayerLoopSystem>();
                if (i == 0) list.Add(Make(Add("<between frames>")));
                foreach (var sub in subs)
                {
                    list.Add(Make(Add(p.type?.Name + "." + (sub.type?.Name ?? "?"))));
                    list.Add(sub);
                }
                list.Add(Make(Add(p.type?.Name + ".<end>")));
                p.subSystemList = list.ToArray();
                phases[i] = p;
            }
            loop.subSystemList = phases;
            _acc = new double[Names.Count];
            PlayerLoop.SetPlayerLoop(loop);
            Installed = true;
        }

        static int Add(string n) { Names.Add(n); return Names.Count - 1; }

        static PlayerLoopSystem Make(int idx) => new PlayerLoopSystem
        {
            type = typeof(Marker),
            updateDelegate = () => Mark(idx)
        };

        static void Mark(int idx)
        {
            long now = Stopwatch.GetTimestamp();
            if (_lastIdx >= 0) _acc[_lastIdx] += (now - _last) * 1000.0 / Stopwatch.Frequency;
            if (idx == 0) _frames++;
            _last = now; _lastIdx = idx;
        }

        // Top entries as a JSON object of ms per frame, then reset.
        public static string TakeReport(int top = 14)
        {
            if (!Installed || _frames == 0) return "{}";
            var items = Enumerable.Range(0, Names.Count)
                .Select(i => (name: Names[i], ms: _acc[i] / _frames))
                .Where(x => x.ms >= 0.005).OrderByDescending(x => x.ms).Take(top)
                .Select(x => $"\"{x.name}\":{x.ms.ToString("0.###", System.Globalization.CultureInfo.InvariantCulture)}");
            var s = "{" + string.Join(",", items) + "}";
            System.Array.Clear(_acc, 0, _acc.Length); _frames = 0;
            return s;
        }
    }
}
