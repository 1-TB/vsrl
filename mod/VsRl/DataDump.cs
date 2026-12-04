using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Text;

namespace VsRl
{
    // Diagnostic, off unless VSRL_DATADUMP=<directory>: at the start of every run, write the game's process-wide state
    // to <directory>/p<port>-run<NNN>.txt as sorted "key = value" lines, so runs within one process can be diffed
    // (looking for state that carries over from one run to the next):
    //   statics.*  static fields of every VampireSurvivors.Runtime type (simple values; collection counts; one level of
    //              simple fields for objects such as singletons)
    //   gm.*       the GameManager's own fields, one level
    //   player.*   the first player's PlayerStats and controller, one level
    //   data.*     the DataManager, walked deep (converted weapon/enemy/stage/character/power-up data and source JSON)
    static class DataDump
    {
        public static readonly string Dir = Environment.GetEnvironmentVariable("VSRL_DATADUMP");
        public static bool Enabled => !string.IsNullOrEmpty(Dir);
        const BindingFlags Inst = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
        const BindingFlags Stat = BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;
        const int MaxLines = 3_000_000;

        static List<string> _lines;
        static HashSet<object> _seen;

        public static void Write(int run)
        {
            var sw = System.Diagnostics.Stopwatch.StartNew();
            _lines = new List<string>(200_000);
            _seen = new HashSet<object>(RefEq.I);
            string err = null;
            try
            {
                Statics();
                var gm = VampireSurvivors.Framework.GM.Core;
                if (gm != null)
                {
                    Shallow("gm", gm);
                    var p = gm.PlayerOne;
                    if (p != null) { Shallow("player.ctrl", p); Shallow("player.stats", p.PlayerStats); }
                    _seen.Clear();
                    Deep("data", gm.DataManager, 0);
                }
            }
            catch (Exception e) { err = e.GetType().Name + ": " + e.Message; }
            _lines.Sort(StringComparer.Ordinal);
            try
            {
                Directory.CreateDirectory(Dir);
                var port = Environment.GetEnvironmentVariable("VSRL_PORT") ?? "0";
                File.WriteAllLines(Path.Combine(Dir, $"p{port}-run{run:D3}.txt"), _lines);
            }
            catch (Exception e) { err = (err ?? "") + " write: " + e.Message; }
            Plugin.Emit("datadump", $"\"run\":{run},\"lines\":{_lines.Count},\"ms\":{sw.ElapsedMilliseconds},\"err\":{Plugin.Q(err)}");
            _lines = null; _seen = null;
        }

        static void Statics()
        {
            Type[] types;
            var asm = typeof(VampireSurvivors.Framework.GameManager).Assembly;
            try { types = asm.GetTypes(); }
            catch (ReflectionTypeLoadException e) { types = e.Types; }
            foreach (var t in types)
            {
                if (t == null || t.IsGenericTypeDefinition || t.ContainsGenericParameters) continue;
                FieldInfo[] fs;
                try { fs = t.GetFields(Stat); } catch { continue; }
                foreach (var f in fs)
                {
                    if (f.IsLiteral || f.FieldType.IsPointer) continue;
                    object v;
                    try { v = f.GetValue(null); } catch { continue; }
                    string key = $"statics.{t.FullName}.{f.Name}";
                    if (IsSimple(f.FieldType) || v == null || v is ICollection || v is UnityEngine.Object || v is Delegate) Add(key, v);
                    else Shallow(key, v);
                }
            }
        }

        static bool IsSimple(Type t) => t.IsPrimitive || t.IsEnum || t == typeof(string) || t == typeof(decimal);

        static string Fmt(object v)
        {
            switch (v)
            {
                case null: return "null";
                case float f: return f.ToString("R", System.Globalization.CultureInfo.InvariantCulture);
                case double d: return d.ToString("R", System.Globalization.CultureInfo.InvariantCulture);
                case string s: return s.Length > 300 ? s.Substring(0, 300) + $"...({s.Length})" : s;
                case UnityEngine.Object uo: return uo == null ? "destroyed " + v.GetType().Name : v.GetType().Name + ":" + uo.name;
                case Delegate dl: return "delegate " + (dl.Method?.Name ?? "?") + " x" + dl.GetInvocationList().Length;
                case ICollection c: return v.GetType().Name + " count=" + c.Count;
            }
            var t = v.GetType();
            if (IsSimple(t)) return Convert.ToString(v, System.Globalization.CultureInfo.InvariantCulture);
            if (t.IsValueType && t.Namespace != null && t.Namespace.StartsWith("UnityEngine")) return v.ToString();
            return "obj " + t.Name;
        }

        static void Add(string key, object v)
        {
            if (_lines.Count < MaxLines) _lines.Add(key + " = " + Fmt(v).Replace('\n', ' '));
        }

        // One level: the object's simple fields, collection counts and the types of its object fields.
        static void Shallow(string prefix, object o)
        {
            if (o == null) { Add(prefix, null); return; }
            for (var t = o.GetType(); t != null && t != typeof(object) && t != typeof(UnityEngine.Object); t = t.BaseType)
            {
                FieldInfo[] fs;
                try { fs = t.GetFields(Inst | BindingFlags.DeclaredOnly); } catch { continue; }
                foreach (var f in fs)
                {
                    object v;
                    try { v = f.GetValue(o); } catch { continue; }
                    Add($"{prefix}.{f.Name}", v);
                }
            }
        }

        // Deep walk for plain data: dictionaries by key, lists by index, objects by field; JSON tokens as text.
        static void Deep(string prefix, object o, int depth)
        {
            if (_lines.Count >= MaxLines) return;
            if (o == null) { Add(prefix, null); return; }
            var t = o.GetType();
            if (IsSimple(t) || o is UnityEngine.Object || o is Delegate || depth > 12) { Add(prefix, o); return; }
            var ns = t.Namespace ?? "";
            if (ns.StartsWith("Newtonsoft.Json.Linq")) { Add(prefix, o.ToString()); return; }
            if (ns.StartsWith("Zenject") || ns.StartsWith("UnityEngine") || ns.StartsWith("System.Threading") || ns.StartsWith("System.Reflection"))
            { Add(prefix, "obj " + t.Name); return; }
            if (!t.IsValueType && !_seen.Add(o)) { Add(prefix, "seen " + t.Name); return; }
            if (o is IDictionary d)
            {
                Add(prefix + "#count", d.Count);
                foreach (DictionaryEntry e in d) Deep($"{prefix}[{Fmt(e.Key)}]", e.Value, depth + 1);
                return;
            }
            if (o is IEnumerable en && !(o is string))
            {
                int i = 0;
                foreach (var x in en) Deep($"{prefix}[{i++}]", x, depth + 1);
                Add(prefix + "#count", i);
                return;
            }
            for (var bt = t; bt != null && bt != typeof(object); bt = bt.BaseType)
            {
                FieldInfo[] fs;
                try { fs = bt.GetFields(Inst | BindingFlags.DeclaredOnly); } catch { continue; }
                foreach (var f in fs)
                {
                    object v;
                    try { v = f.GetValue(o); } catch { continue; }
                    Deep($"{prefix}.{f.Name}", v, depth + 1);
                }
            }
        }

        sealed class RefEq : IEqualityComparer<object>
        {
            public static readonly RefEq I = new RefEq();
            public new bool Equals(object a, object b) => ReferenceEquals(a, b);
            public int GetHashCode(object o) => RuntimeHelpers.GetHashCode(o);
        }
    }
}
