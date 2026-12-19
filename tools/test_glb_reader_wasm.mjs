// Malformed GLBs through the GLB diff and clash wasm modules under node. Both read with the one
// reader in src/diff/glb_reader.h, so each bad file must come back from both as {error: reason} --
// never a trap, never an empty result -- and the same instance must then still read a valid GLB.
// The C++ test (tests/diff) and the Python tests check the same cases against the native build.
//
// Usage: node tools/test_glb_reader_wasm.mjs [adacpp_glb_diff.js adacpp_clash.js]
// (defaults: the build-wasm-{glbdiff,clash} outputs; a module whose file is missing is reported as
//  skipped, so a partial build can still be checked.)

import {existsSync, readFileSync} from "node:fs";
import {dirname, join} from "node:path";
import {fileURLToPath, pathToFileURL} from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const [diffJs, clashJs] = [
    process.argv[2] ?? join(root, "build-wasm-glbdiff/wasm_output/adacpp_glb_diff.js"),
    process.argv[3] ?? join(root, "build-wasm-clash/wasm_output/adacpp_clash.js"),
];

let failures = 0;
const check = (name, cond, detail) => {
    console.log(`  ${cond ? "ok  " : "FAIL"} ${name}${detail ? " - " + detail : ""}`);
    if (!cond)
        failures++;
};

// ── GLBs ─────────────────────────────────────────────────────────────────────────────────────

const assemble = (doc, bin) => {
    let js = new TextEncoder().encode(typeof doc === "string" ? doc : JSON.stringify(doc));
    const pad = (4 - js.length % 4) % 4;
    const out = new Uint8Array(20 + js.length + pad + (bin ? 8 + bin.length : 0)).fill(0x20);
    const dv = new DataView(out.buffer);
    out.set([ 0x67, 0x6c, 0x54, 0x46 ], 0); // glTF
    dv.setUint32(4, 2, true);
    dv.setUint32(8, out.length, true);
    dv.setUint32(12, js.length + pad, true);
    out.set([ 0x4a, 0x53, 0x4f, 0x4e ], 16); // JSON
    out.set(js, 20);
    if (bin) {
        const at = 20 + js.length + pad;
        dv.setUint32(at, bin.length, true);
        out.set([ 0x42, 0x49, 0x4e, 0 ], at + 4); // BIN\0
        out.set(bin, at + 8);
    }
    return out;
};
const split = (glb) => {
    const dv = new DataView(glb.buffer, glb.byteOffset, glb.byteLength);
    const jlen = dv.getUint32(12, true);
    return {
        doc : JSON.parse(new TextDecoder().decode(glb.subarray(20, 20 + jlen))),
        bin : glb.slice(20 + jlen + 8),
        binStart : 20 + jlen + 8,
    };
};
// The same GLB with its JSON edited (and, optionally, its BIN).
const edit = (glb, fn) => {
    const {doc, bin} = split(glb);
    fn(doc, bin);
    return assemble(doc, bin);
};

// Three elements, one triangle each, in one node; `Index` is the index array type.
const makeGlb = (Index = Uint32Array) => {
    const n = 3;
    const pos = new Float32Array(9 * n), idx = new Index(3 * n);
    const hierarchy = {}, ranges = {};
    for (let e = 0; e < n; e++) {
        pos.set([ 10 * e, 0, 0, 10 * e + 1, 0, 0, 10 * e, 1, 0 ], 9 * e);
        idx.set([ 3 * e, 3 * e + 1, 3 * e + 2 ], 3 * e);
        hierarchy[String(e + 1)] = [ `el${e + 1}`, null ];
        ranges[String(e + 1)] = [ 3 * e, 3 ];
    }
    const idxBytes = idx.byteLength, idxPadded = idxBytes + (4 - idxBytes % 4) % 4;
    const bin = new Uint8Array(pos.byteLength + idxPadded);
    bin.set(new Uint8Array(pos.buffer), 0);
    bin.set(new Uint8Array(idx.buffer), pos.byteLength);
    const componentType = {1 : 5121, 2 : 5123, 4 : 5125}[Index.BYTES_PER_ELEMENT];
    return assemble({
        asset : {version : "2.0"},
        scene : 0,
        scenes : [ {nodes : [ 0 ], extras : {id_hierarchy : hierarchy, draw_ranges_n0 : ranges}} ],
        nodes : [ {name : "n0", mesh : 0} ],
        meshes : [ {primitives : [ {attributes : {POSITION : 0}, indices : 1} ]} ],
        accessors : [
            {bufferView : 0, componentType : 5126, count : 3 * n, type : "VEC3"},
            {bufferView : 1, componentType, count : 3 * n, type : "SCALAR"},
        ],
        bufferViews : [
            {buffer : 0, byteOffset : 0, byteLength : pos.byteLength},
            {buffer : 0, byteOffset : pos.byteLength, byteLength : idxBytes},
        ],
        buffers : [ {byteLength : bin.length} ],
    },
                    bin);
};

const good = makeGlb();
const prim = (j) => j.meshes[0].primitives[0];
// A real viewer GLB with EXT_meshopt_compression bufferViews, and the same with one compressed view
// overwritten.
const meshopt = new Uint8Array(readFileSync(join(root, "tests/fixtures/clash/glb_case.glb")));
const corruptMeshopt = edit(meshopt, (j, bin) => {
    const view = j.bufferViews.find((v) => v.extensions?.EXT_meshopt_compression);
    const e = view.extensions.EXT_meshopt_compression;
    bin.fill(0xff, e.byteOffset ?? 0, (e.byteOffset ?? 0) + e.byteLength);
});

// [name, bytes, a piece of the reason]
const bad = [
    [ "bad magic", good.map((b, i) => i === 0 ? 0x58 : b), "bad magic" ],
    [ "empty", new Uint8Array(0), "too short" ],
    [ "truncated header", good.subarray(0, 10), "too short" ],
    [ "truncated JSON", good.subarray(0, 30), "JSON chunk" ],
    [ "truncated BIN", good.subarray(0, good.length - 10), "BIN chunk" ],
    [ "JSON that does not parse", assemble("{not json", new Uint8Array(4)), "does not parse" ],
    [ "JSON that is not an object", assemble("[1,2]", new Uint8Array(4)), "not an object" ],
    [ "accessor index out of range", edit(good, (j) => { prim(j).indices = 7; }), "index accessor index 7" ],
    [ "bufferView index out of range", edit(good, (j) => { j.accessors[0].bufferView = 9; }), "bufferView index 9" ],
    [
        "bufferView past the BIN chunk", edit(good, (j) => { j.bufferViews[1].byteLength = 1e6; }),
        "past the end of the BIN"
    ],
    [ "accessor past its bufferView", edit(good, (j) => { j.accessors[1].count = 1e6; }), "past its bufferView" ],
    [ "index beyond the position count", edit(good, (j) => { j.accessors[0].count = 5; }), "past the position count" ],
    [
        "1-byte index beyond the position count", edit(makeGlb(Uint8Array), (j) => { j.accessors[0].count = 5; }),
        "past the position count"
    ],
    [ "corrupt meshopt data", corruptMeshopt, "failed to decode" ],
    [
        "unknown meshopt mode",
        edit(meshopt,
             (j) => {
                 j.bufferViews.find((v) => v.extensions?.EXT_meshopt_compression)
                     .extensions.EXT_meshopt_compression.mode = "QUADS";
             }),
        "unknown meshopt mode"
    ],
    [ "triangle strip", edit(good, (j) => { prim(j).mode = 5; }), "primitive mode 5" ],
    [ "unknown primitive mode", edit(good, (j) => { prim(j).mode = 9; }), "unknown primitive mode 9" ],
    [
        "Draco primitive", edit(good, (j) => { prim(j).extensions = {KHR_draco_mesh_compression : {}}; }),
        "KHR_draco_mesh_compression"
    ],
    [ "sparse accessor", edit(good, (j) => { j.accessors[0].sparse = {count : 1}; }), "sparse" ],
    [
        "draw range past the indices", edit(good, (j) => { j.scenes[0].extras.draw_ranges_n0["3"] = [ 6, 300 ]; }),
        "draw range of element 3"
    ],
    [ "no element table", edit(good, (j) => { delete j.scenes[0].extras; }), "not a viewer GLB" ],
];
const empty = assemble({asset : {version : "2.0"}}, null);

const load = async (file) => existsSync(file) ? await (await import(pathToFileURL(file).href)).default() : null;

// ── the diff module ──────────────────────────────────────────────────────────────────────────

const diffMod = await load(diffJs);
if (!diffMod) {
    console.log(`skipped: ${diffJs} is not built`);
} else {
    console.log("adacpp_glb_diff");
    const diff = (a, b) => diffMod.diffGlb(a, b, "byCentroid", 1e-3, 0xd50000ff);
    for (const [name, bytes, reason] of bad) {
        for (const [side, r] of [[ "scene", diff(bytes, good) ], [ "reference", diff(good, bytes) ]])
            check(`${name} as the ${side}`, typeof r.error === "string" && r.error.includes(reason),
                  r.error ?? "no error");
    }
    const same = (name, other) => {
        const r = diff(other, good);
        check(name, !r.error && r.counts.unchanged === 3 && r.counts.added === 0 && r.counts.removed === 0,
              r.error ?? JSON.stringify(r.counts));
    };
    same("the instance still diffs a valid GLB", good);
    same("1-byte indices are the same elements", makeGlb(Uint8Array));
    same("2-byte indices are the same elements", makeGlb(Uint16Array));
    const mo = diff(meshopt, meshopt);
    check("a meshopt-compressed GLB diffs against itself",
          !mo.error && mo.counts.unchanged > 0 && mo.counts.added + mo.counts.removed + mo.counts.modified === 0,
          mo.error ?? JSON.stringify(mo.counts));
    const e = diff(good, empty);
    check("a GLB that draws nothing is not an error", !e.error && e.counts.added === 3, e.error);
    const badMode = diffMod.diffGlb(good, good, "nope", 1e-3, 0);
    check("an unknown mode is an error", typeof badMode.error === "string", badMode.error);
}

// ── the clash module ─────────────────────────────────────────────────────────────────────────

const clashMod = await load(clashJs);
if (!clashMod) {
    console.log(`skipped: ${clashJs} is not built`);
} else {
    console.log("adacpp_clash");
    for (const [name, bytes, reason] of bad) {
        const m = clashMod.glbMembers(bytes, "z");
        check(`glbMembers: ${name}`, typeof m.error === "string" && m.error.includes(reason), m.error ?? "no error");
        const c = clashMod.findGlbContacts(bytes, 0.01, 1e-6, 1e-3, "z");
        check(`findGlbContacts: ${name}`, typeof c.error === "string" && c.error.includes(reason),
              c.error ?? "no error");
    }
    const wide = clashMod.glbMembers(good, "z");
    check("the instance still reads a valid GLB", !wide.error && wide.ids.length === 3, wide.error);
    for (const [name, Index] of [[ "1-byte", Uint8Array ], [ "2-byte", Uint16Array ]]) {
        const m = clashMod.glbMembers(makeGlb(Index), "z");
        check(`${name} indices are the same members`,
              !m.error && m.ids.join() === wide.ids.join() &&
                  Array.from(m.vertices).join() === Array.from(wide.vertices).join() &&
                  Array.from(m.triangles).join() === Array.from(wide.triangles).join(),
              m.error);
    }
    const mo = clashMod.glbMembers(meshopt, "z");
    check("a meshopt-compressed GLB has its members", !mo.error && mo.ids.length > 0, mo.error);
    const e = clashMod.glbMembers(empty, "z");
    check("a GLB that draws nothing has no members", !e.error && e.ids.length === 0, e.error);
}

if (!diffMod && !clashMod) {
    console.error("neither module is built");
    process.exit(2);
}
console.log(failures ? `${failures} FAILED` : "all passed");
process.exit(failures ? 1 : 0);
