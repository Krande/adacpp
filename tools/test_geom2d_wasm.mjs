// The adacpp_geom2d wasm module under node: a smoke test of the embind surface against answers worked
// out by hand (the full known-answer suite runs natively and compiled to wasm: tests/geom2d/run.sh).
// Also the error contract: bad input throws a JS Error carrying the reason.
//
// Usage: node tools/test_geom2d_wasm.mjs [build-wasm-geom2d/wasm_output/adacpp_geom2d.js]

import {dirname, join, resolve} from "node:path";
import {fileURLToPath, pathToFileURL} from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const modPath =
    process.argv[2] ? resolve(process.argv[2]) : join(here, "../build-wasm-geom2d/wasm_output/adacpp_geom2d.js");
const createAdacppGeom2d = (await import(pathToFileURL(modPath).href)).default;
const g = await createAdacppGeom2d();

let failures = 0;
const check = (name, cond, detail) => {
    console.log(`  ${cond ? "ok  " : "FAIL"} ${name}${detail ? " — " + detail : ""}`);
    if (!cond)
        failures++;
};
const box = (x0, y0, x1, y1) => [new Float64Array([ x0, y0, x1, y0, x1, y1, x0, y1 ])];
const plain = (polys) => JSON.stringify(polys.map((p) => p.map((r) => Array.from(r))));

check("defaultPrecision() is 8", g.defaultPrecision() === 8);

// [0,2]^2 u [1,3]^2: the canonical 8-vertex outline, CCW from (0,0), area 7.
const u = g.union([ box(0, 0, 2, 2) ], [ box(1, 1, 3, 3) ], 8);
check("union: Float64Array rings", u.length === 1 && u[0][0] instanceof Float64Array);
check("union: canonical outline",
      plain(u) === JSON.stringify([ [ [ 0, 0, 2, 0, 2, 1, 3, 1, 3, 3, 1, 3, 1, 2, 0, 2 ] ] ]), plain(u));
check("union: area 7", g.area(u[0], false) === 7);
check("intersection: [1,2]^2", plain(g.intersection([ box(0, 0, 2, 2) ], [ box(1, 1, 3, 3) ], 8)) ===
                                   JSON.stringify([ [ [ 1, 1, 2, 1, 2, 2, 1, 2 ] ] ]));
check("difference of disjoint leaves a",
      plain(g.difference([ box(0, 0, 1, 1) ], [ box(5, 0, 6, 1) ], 8)) === plain([ box(0, 0, 1, 1) ]));
check("xor with itself is empty", g.xor([ box(0, 0, 1, 1) ], [ box(0, 0, 1, 1) ], 8).length === 0);

// A hole given CCW (its role comes from its position): area 12, canonical hole CW from (1,1).
const holed = [ box(0, 0, 4, 4)[0], box(1, 1, 3, 3)[0] ];
const ua = g.unionAll([ holed ], 8);
check("unionAll: hole made CW",
      plain(ua) === JSON.stringify([ [ [ 0, 0, 4, 0, 4, 4, 0, 4 ], [ 1, 1, 1, 3, 3, 3, 3, 1 ] ] ]), plain(ua));
check("area with hole 12", g.area(holed, false) === 12);

// Offsets of the unit square by 0.25: miter area 2.25, bevel 2.125.
check("offset miter",
      plain(g.offset([ box(0, 0, 1, 1) ], 0.25, "miter", 2, 0, 8)) === plain([ box(-0.25, -0.25, 1.25, 1.25) ]));
check("offset bevel area 2.125",
      Math.abs(g.area(g.offset([ box(0, 0, 1, 1) ], 0.25, "bevel", 2, 0, 8)[0], false) - 2.125) < 1e-12);
check("offset shrink past half is empty", g.offset([ box(0, 0, 1, 1) ], -0.6, "round", 2, 0, 8).length === 0);

check("simplify drops a 1e-4 dent", plain(g.simplify([ [ new Float64Array([ 0, 0, 0.5, 1e-4, 1, 0, 1, 1, 0, 1 ]) ] ],
                                                     1e-3, 8)) === plain([ box(0, 0, 1, 1) ]));
check("orient makes the outer CCW",
      g.area(g.orient([ new Float64Array([ 0, 0, 0, 1, 1, 1, 1, 0 ]) ], true), true) === 1);
check("convexHull", JSON.stringify(Array.from(g.convexHull([ 1, 1, 2, 0, 0, 0, 2, 2, 0, 2 ]))) ===
                        JSON.stringify([ 0, 0, 2, 0, 2, 2, 0, 2 ]));
const loc = g.locatePoints(holed, new Float64Array([ 0.5, 0.5, 2, 2, 0, 2, 5, 5 ]), 0);
check("locatePoints: inside, hole, boundary, outside",
      loc instanceof Int8Array && JSON.stringify(Array.from(loc)) === "[1,-1,0,-1]");
const pole = g.poleOfInaccessibility([ new Float64Array([ 0, 0, 2, 0, 2, 1, 1, 1, 1, 2, 0, 2 ]) ], 1e-7, 1 << 20);
const c = 2 - Math.SQRT2;
check("pole of the L: radius 2 - sqrt2", pole.converged && Math.abs(pole.radius - c) <= 1e-7, JSON.stringify(pole));

const throws = (name, fn, re) => {
    try {
        fn();
        check(name, false, "did not throw");
    } catch (e) {
        check(name, e instanceof Error && re.test(String(e.message)), String(e && e.message));
    }
};
throws("an unknown join throws", () => g.offset([ box(0, 0, 1, 1) ], 1, "pointy", 2, 0, 8), /join must be/);
throws("an odd-length ring throws", () => g.unionAll([ [ new Float64Array([ 0, 0, 1 ]) ] ], 8), /even length/);
throws("an out-of-range coordinate throws", () => g.unionAll([ box(0, 0, 1e11, 1) ], 8), /out of range/);

console.log(failures ? `\n${failures} failure(s)` : "\nadacpp_geom2d OK");
process.exit(failures ? 1 : 0);
