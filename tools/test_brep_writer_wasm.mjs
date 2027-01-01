// The STEP <-> IFC writer module under node: it has to write what the native module writes. The
// files are in tests/fixtures/brep_writer (gen.py there makes them); tests/py/test_ifc_to_step_forms.py
// holds the native module to the same ones.
//
// Usage: node tools/test_brep_writer_wasm.mjs [adacpp_brep_writer.js]

import {createHash} from "node:crypto";
import {readFileSync} from "node:fs";
import {dirname, join} from "node:path";
import {fileURLToPath, pathToFileURL} from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const js = process.argv[2] ?? join(root, "build-wasm-brepwriter/wasm_output/adacpp_brep_writer.js");
const fixture = (name) => readFileSync(join(root, "tests/fixtures/brep_writer", name));

const told = [];
const M = await (await import(pathToFileURL(js))).default({printErr : (line) => told.push(line)});

let failures = 0;
function check(what, ok, more = "") {
    console.log(`${ok ? "ok  " : "FAIL"} ${what}${ok ? "" : ": " + more}`);
    failures += !ok;
}

// The records of a file without their numbers: each one with what it refers to in place of the references, sorted.
function records(text) {
    const byId = new Map([...text.matchAll(/^#(\d+)=(.*);$/gm) ].map((m) => [m[1], m[2]]));
    const full = new Map();
    const expand = (id) => {
        if (!full.has(id)) {
            const whole = byId.get(id).replace(/#(\d+)/g, (_, ref) => `<${expand(ref)}>`);
            full.set(id, createHash("sha1").update(whole).digest("hex"));
        }
        return full.get(id);
    };
    return [...byId ].map(([ id, own ]) => `${expand(id)} ${own.replace(/#\d+/g, "#")}`).sort();
}
const lines = (text) => text.split("\n");
// What rounding leaves of a 0, 1E-17 or -3E-17, is up to the compiler.
const rounded = (text) =>
    text.replace(/-?\d+\.\d*(E[-+]?\d+)?/g, (x) => Number(x).toFixed(9).replace(/^-(0\.0+)$/, "$1"));

function convert(source, target, solids, parts, run) {
    M.FS.writeFile("/in", fixture(source));
    const n = run("/in", "/out");
    check(`${source}: ${solids} bodies`, n === solids, `returned ${n}`);
    const got = parts(rounded(Buffer.from(M.FS.readFile("/out")).toString("latin1")));
    const want = parts(rounded(fixture(target).toString("latin1")));
    const at = want.findIndex((line, i) => line !== got[i]);
    check(`${source} -> ${target}`, at < 0 && got.length === want.length,
          at < 0 ? `${got.length} records, not ${want.length}`
                 : `record ${at + 1} is\n  ${got[at]}\nnot\n  ${want[at]}`);
}

// the IFC writer leaves the order of a few records to the compiler
convert("ring.step", "ring.ifc", 1, records, (i, o) => M.stepToIfc(i, o, "IFC4X3_ADD2", 2.0, 20.0, 0));
check("nothing to tell about faces", told.length === 0, told.join("\n"));

// open shells are surfaces, and told on stderr
convert("open.step", "open.ifc", 2, records, (i, o) => M.stepToIfc(i, o, "IFC4X3_ADD2", 2.0, 20.0, 0));
convert("open.ifc", "open_again.step", 2, lines, (i, o) => M.ifcToStep(i, o, 2.0, 20.0, 0));
check("open shells are told", told.length === 2 && told.every((l) => l.startsWith("[BREP-SURFACES] 2 of 2")),
      told.join("\n"));
told.length = 0;

// a revolved solid and a boolean are written as definitions, which is told on stderr
convert("forms.ifc", "forms.step", 10, lines, (i, o) => M.ifcToStep(i, o, 2.0, 20.0, 0));
const notes = told.filter((line) => line.startsWith("[STEP-NOT-BREP]"));
check("definitions are told in one line",
      notes.length === 1 && notes[0].includes("2 of 10") &&
          notes[0].includes("1 BOOLEAN_RESULT, 1 REVOLVED_AREA_SOLID"),
      told.join("\n"));

// the same with definitions for extrusions: the sixth argument
M.FS.writeFile("/in", fixture("forms.ifc"));
const n = M.ifcToStep("/in", "/out", 2.0, 20.0, 0, true);
const native = Buffer.from(M.FS.readFile("/out")).toString("latin1");
const definitions = (text) => (text.match(/=EXTRUDED_AREA_SOLID\(/g) ?? []).length;
check("native solids are asked for",
      n === 10 && definitions(native) > definitions(fixture("forms.step").toString("latin1")),
      `${n} solids, ${definitions(native)} definitions`);

// what is missing in the written file is told on stderr, by the names and numbers of the native module's dict
const MARKS = {
    drop_reasons : "[BREP-DROPPED]",
    not_kept : "[BREP-NOT-KEPT]",
    edges_straightened : "[EDGES-STRAIGHTENED]"
};
const missing = () => Object.fromEntries(Object.entries(MARKS).map(([ field, mark ]) => {
    const line = told.find((l) => l.startsWith(mark));
    const kinds = line ? line.slice(line.indexOf(": ") + 2).split(", ") : [];
    return [ field, Object.fromEntries(kinds.map((k) => [k.replace(/^\d+ /, ""), parseInt(k)])) ];
}));
const sorted = (o) =>
    JSON.stringify(o, (_, v) => v?.constructor === Object ? Object.fromEntries(Object.entries(v).sort()) : v);
check("complete files have nothing missing",
      sorted(missing()) === sorted({drop_reasons : {}, not_kept : {}, edges_straightened : {}}), told.join("\n"));
for (const [name, want] of Object.entries(JSON.parse(fixture("losses.json").toString()))) {
    told.length = 0;
    M.FS.writeFile("/in", fixture(name));
    const written = name.endsWith(".ifc") ? M.ifcToStep("/in", "/out", 2.0, 20.0, 0)
                                          : M.stepToIfc("/in", "/out", "IFC4X3_ADD2", 2.0, 20.0, 0);
    check(`${name}: 1 solid`, written === 1, `returned ${written}`);
    check(`${name}: what is missing is told`, sorted(missing()) === sorted(want), told.join("\n"));
}

if (failures) {
    console.error(`${failures} failure(s)`);
    process.exit(1);
}
console.log("B-rep writer wasm checks OK");
