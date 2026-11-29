#engine v8
// The inventory behind pix/processes.py: every installed PixInsight process
// with its parameters and defaults, as PixInsight itself reports them.
//
// PJSR under V8 offers no list of installed processes, and the process
// classes are resolved lazily, so this probes candidate names and keeps the
// ones that construct a process instance. Harvest the candidates from the
// process modules first:
//
//   for f in /Applications/PixInsight/bin/*-pxm.dylib; do
//     strings -n 4 "$f" | grep -E '^[A-Z][A-Za-z0-9]{3,40}$'; done | sort -u > candidates.txt
//
// then run this through AstroFlow's own runner, from a Terminal session (an
// instance started from an agent's shell is unreachable):
//
//   from pix.runner import run_scp
//   run_scp('run -x "/path/pixinsight_dump.js"', Path("/path"))
//
// with CANDIDATES and OUT set below. For each process: its toSource(), which
// is every parameter with its default as JavaScript (enumerations appear as
// Process.Value), the parameters as properties, and whether it would run
// globally with its defaults.
var CANDIDATES = "candidates.txt";
var OUT = "pixinsight_processes.json";
try {
  var names = File.readLines(CANDIDATES);
  var out = { pixinsight: CoreApplication.versionString, processes: [], probed: names.length };
  for (var i = 0; i < names.length; ++i) {
    var id = String(names[i]).trim(), inst;
    if (!id) continue;
    try { inst = eval("new " + id); } catch (x) { continue; }
    if (!inst || typeof inst.executeOn !== "function" && typeof inst.executeGlobal !== "function") continue;
    var rec = { id: id, parameters: [] };
    try { rec.source = inst.toSource(); } catch (x) { rec.sourceError = String(x); }
    try { rec.canExecuteGlobal = inst.canExecuteGlobal(); } catch (x) {}
    try {
      var own = Object.getOwnPropertyNames(inst);
      for (var j = 0; j < own.length; ++j) {
        var k = own[j], v;
        try { v = inst[k]; } catch (x) { continue; }
        if (typeof v === "function") continue;
        rec.parameters.push({ id: k, type: Array.isArray(v) ? "table" : typeof v,
                              value: Array.isArray(v) ? (v.length + " rows") : v });
      }
    } catch (x) { rec.error = String(x); }
    out.processes.push(rec);
  }
  File.writeTextFile(OUT, JSON.stringify(out, function (k, v) { return typeof v === "bigint" ? v.toString() + "n" : v; }));
} catch (x) { File.writeTextFile(OUT + ".error.txt", "ERR " + x + " " + (x && x.stack ? x.stack : "")); }
