// The adacpp_meshq wasm module under node: load the PUBLISHED artifact and check it against the
// hex-sweep mesher's numpy reference, through the same fixture the Python binding is checked
// against (tests/fixtures/meshq/meshq_cases.json), element by element, every element type. Also
// the error contract: bad input throws a JS Error carrying the reason.
//
// Usage: node tools/test_meshq_wasm.mjs

import {readFileSync} from "node:fs";
import {dirname, join} from "node:path";
import {fileURLToPath} from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const modPath = join(here, "../build-wasm-meshq/wasm_output/adacpp_meshq.js");
const fixture = JSON.parse(readFileSync(join(here, "../tests/fixtures/meshq/meshq_cases.json"), "utf8"));

const createAdacppMeshq = (await import(modPath)).default;
const m = await createAdacppMeshq();

let failures = 0;
const check = (name, cond, detail) => {
    console.log(`  ${cond ? "ok  " : "FAIL"} ${name}${detail ? " — " + detail : ""}`);
    if (!cond)
        failures++;
};
const close = (a, b) => Math.abs(a - b) <= 1e-12 * Math.abs(b) + 1e-15;

check("elementTypes()",
      JSON.stringify(m.elementTypes()) === JSON.stringify([ "hex8", "hex20", "wedge6", "wedge15", "tet4", "tet10" ]));

for (const c of fixture.cases) {
    const q = m.meshQuality(new Float64Array(c.nodes), new Int32Array(c.conn), c.etype);
    const n = c.sj.length;
    check(`${c.etype}: typed arrays, one entry per element`,
          q.sj instanceof Float64Array && q.ar instanceof Float64Array && q.inverted instanceof Uint8Array &&
              q.sj.length === n && q.ar.length === n && q.inverted.length === n);
    let bad = 0;
    for (let i = 0; i < n; ++i)
        if (!close(q.sj[i], c.sj[i]) || !close(q.ar[i], c.ar[i]) || q.inverted[i] !== c.inverted[i])
            bad++;
    check(`${c.etype}: ${n} elements match the numpy reference`, bad === 0, bad ? `${bad} differ` : "");
}

const throws = (name, fn, re) => {
    try {
        fn();
        check(name, false, "did not throw");
    } catch (e) {
        check(name, e instanceof Error && re.test(String(e.message)), String(e && e.message));
    }
};
throws("an unknown element type throws with the reason",
       () => m.meshQuality(new Float64Array(24), new Int32Array(8), "pyramid5"), /unknown element type/);
throws("a short connectivity throws", () => m.meshQuality(new Float64Array(24), new Int32Array(7), "hex8"),
       /multiple of 8/);
throws("an out-of-range node throws", () => m.meshQuality(new Float64Array(12), new Int32Array([ 0, 1, 2, 9 ]), "tet4"),
       /names node 9/);

console.log(failures ? `\n${failures} failure(s)` : "\nadacpp_meshq OK");
process.exit(failures ? 1 : 0);
