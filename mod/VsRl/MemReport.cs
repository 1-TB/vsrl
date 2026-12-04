using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using UnityEngine;
using UnityEngine.Profiling;

namespace VsRl
{
    // Opt-in (VSRL_MEMREPORT=1): where a game copy's memory goes, from Unity's point of view.
    static class MemReport
    {
        static string MB(long b) => (b / 1048576.0).ToString("0.#", CultureInfo.InvariantCulture);

        static long ProcAnonKb()
        {
            try
            {
                foreach (var line in File.ReadLines("/proc/self/status"))
                    if (line.StartsWith("RssAnon:"))
                        return long.Parse(line.Split(new[] { ' ', '\t' }, StringSplitOptions.RemoveEmptyEntries)[1]);
            }
            catch (Exception) { }
            return -1;
        }

        public static string Snapshot(string label)
        {
            var sb = new StringBuilder();
            sb.Append($"\"label\":\"{label}\",\"rss_anon_mb\":{MB(ProcAnonKb() * 1024)}");
            sb.Append($",\"mono_heap_mb\":{MB(Profiler.GetMonoHeapSizeLong())},\"mono_used_mb\":{MB(Profiler.GetMonoUsedSizeLong())}");
            sb.Append($",\"unity_alloc_mb\":{MB(Profiler.GetTotalAllocatedMemoryLong())},\"unity_reserved_mb\":{MB(Profiler.GetTotalReservedMemoryLong())}");
            sb.Append($",\"unity_unused_reserved_mb\":{MB(Profiler.GetTotalUnusedReservedMemoryLong())},\"gfx_driver_mb\":{MB(Profiler.GetAllocatedMemoryForGraphicsDriver())}");
            sb.Append($",\"gc_total_mb\":{MB(GC.GetTotalMemory(false))}");

            // Per-type totals. GetRuntimeMemorySizeLong may return 0 in release players, so textures and
            // audio also get a size estimate from their dimensions.
            var types = new (string, Type)[] {
                ("Texture2D", typeof(Texture2D)), ("RenderTexture", typeof(RenderTexture)), ("AudioClip", typeof(AudioClip)),
                ("Mesh", typeof(Mesh)), ("Sprite", typeof(Sprite)), ("Material", typeof(Material)), ("Shader", typeof(Shader)),
                ("Font", typeof(Font)), ("AnimationClip", typeof(AnimationClip)), ("GameObject", typeof(GameObject)),
                ("ScriptableObject", typeof(ScriptableObject)), ("TextAsset", typeof(TextAsset)) };
            sb.Append(",\"types\":{");
            bool first = true;
            foreach (var (name, t) in types)
            {
                var objs = Resources.FindObjectsOfTypeAll(t);
                long rt = 0, est = 0;
                foreach (var o in objs) rt += Profiler.GetRuntimeMemorySizeLong(o);
                if (t == typeof(Texture2D))
                    foreach (Texture2D tx in objs) est += (long)tx.width * tx.height * 4 * (tx.mipmapCount > 1 ? 4 : 3) / 3 * (tx.isReadable ? 2 : 1);
                if (t == typeof(AudioClip))
                    foreach (AudioClip ac in objs)
                        if (ac.loadType == AudioClipLoadType.DecompressOnLoad && ac.loadState == AudioDataLoadState.Loaded)
                            est += (long)ac.samples * ac.channels * 2;
                if (!first) sb.Append(',');
                first = false;
                sb.Append($"\"{name}\":[{objs.Length},{MB(rt)},{MB(est)}]");
            }
            sb.Append('}');

            // Largest textures and audio clips by estimate.
            var tex = Resources.FindObjectsOfTypeAll<Texture2D>()
                .Select(x => (x.name, mb: (long)x.width * x.height * 4 / 1048576.0, desc: $"{x.width}x{x.height} {x.format}{(x.isReadable ? " readable" : "")}"))
                .OrderByDescending(x => x.mb).Take(8);
            sb.Append(",\"top_textures\":[").Append(string.Join(",", tex.Select(x => $"\"{Esc(x.name)} {x.desc} {x.mb:0.#}MB\""))).Append(']');
            var aud = Resources.FindObjectsOfTypeAll<AudioClip>()
                .Select(x => (x.name, mb: (long)x.samples * x.channels * 2 / 1048576.0, desc: $"{x.loadType} {x.loadState} {x.length:0}s"))
                .OrderByDescending(x => x.mb).Take(6);
            sb.Append(",\"top_audio\":[").Append(string.Join(",", aud.Select(x => $"\"{Esc(x.name)} {x.desc} {x.mb:0.#}MB\""))).Append(']');
            var byLoad = Resources.FindObjectsOfTypeAll<AudioClip>().GroupBy(x => $"{x.loadType}/{x.loadState}")
                .Select(g => $"\"{g.Key}\":[{g.Count()},{g.Sum(x => (long)x.samples * x.channels * 2) / 1048576.0:0.#}]");
            sb.Append(",\"audio_by_load\":{").Append(string.Join(",", byLoad)).Append('}');
            return sb.ToString();
        }

        static string Esc(string s) => (s ?? "").Replace("\\", "/").Replace("\"", "'");
    }
}
