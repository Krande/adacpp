// Malformed inputs to the STEP->GLB, IFC->GLB and B-rep writer wasm modules under node: each bad call
// must come back as a number or a catchable exception -- never a trap -- and the SAME instance must then
// still convert a valid file. Unreadable files (garbage, empty, header only, missing) must report
// nothing converted (<= 0: -1 or 0 by verb); a truncated file may legitimately convert the part that
// is readable, so only "no trap, instance still usable" is required of it. Lists nested past the
// reader's limit must come back as the error value, not as a stack overflow the caller has to catch.
//
// Usage: node tools/test_malformed_wasm.mjs [step_glb.js ifc_glb.js brep_writer.js]
// (defaults: the build-wasm-{stepglb,ifcglb,brepwriter} outputs; a module whose file is missing is
//  reported as skipped, so a partial build can still be checked.)

import {existsSync, readFileSync} from "node:fs";
import {dirname, join} from "node:path";
import {fileURLToPath} from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, "..");
const [stepJs, ifcJs, brepJs] = [
    process.argv[2] ?? join(root, "build-wasm-stepglb/wasm_output/adacpp_step_glb.js"),
    process.argv[3] ?? join(root, "build-wasm-ifcglb/wasm_output/adacpp_ifc_glb.js"),
    process.argv[4] ?? join(root, "build-wasm-brepwriter/wasm_output/adacpp_brep_writer.js"),
];

const validStep = readFileSync(join(root, "files/flat_plate_abaqus_10x10_m_wColors.stp"));
const validIfc = readFileSync(join(root, "files/my_test.ifc"));
const enc = (s) => new TextEncoder().encode(s);

const deep = `${"(".repeat(400000)}1${")".repeat(400000)}`;
const part21 = (record) => enc(`ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n${record}\nENDSEC;\nEND-ISO-10303-21;\n`);

const badSteps = {
    nested : part21(`#1=MANIFOLD_SOLID_BREP('',${deep});`),
    garbage : enc("this is not a STEP file at all\n\x00\x01\x02"),
    empty : new Uint8Array(0),
    truncated : validStep.subarray(0, Math.floor(validStep.length / 2)),
    header_only :
        enc("ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('x'),'2;1');\nENDSEC;\nDATA;\n#1=CARTESIAN_POINT('',(0.,0.,"),
};
const badIfcs = {
    nested : part21(`#1=IFCBEAM('0nested000000000000000',$,'nested',$,$,$,${deep},$,$);`),
    garbage : enc("not an ifc file"),
    empty : new Uint8Array(0),
    truncated : validIfc.subarray(0, Math.floor(validIfc.length / 2)),
    header_only : enc("ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n#1=IFCCARTESIANPOINT((0.,0."),
};

let failures = 0;
const fail = (msg) => {
    console.error("FAIL:", msg);
    failures++;
};

// Run `fn`; classify as {ok:false, value} (an error value or a catchable throw) -- anything else is a bug.
function attempt(fn) {
    try {
        return {threw : false, value : fn()};
    } catch (e) {
        return {threw : true, error : e};
    }
}
const isTrap = (e) => e instanceof WebAssembly.RuntimeError;

async function check(name, jsPath, bad, run, valid, isError) {
    if (!existsSync(jsPath)) {
        console.log(`SKIP ${name}: ${jsPath} is not built`);
        return;
    }
    const M = await (await import(jsPath)).default();
    try {
        M.FS.mkdir("/spill");
    } catch {
    }
    for (const [label, bytes] of Object.entries(bad)) {
        M.FS.writeFile("/bad.in", bytes);
        const r = attempt(() => run(M, "/bad.in", `/bad_${label}.out`));
        if (r.threw && isTrap(r.error))
            fail(`${name}/${label}: the module trapped (${r.error.message})`);
        else if (r.threw && label === "nested")
            fail(`${name}/${label}: threw ${r.error?.message ?? r.error}, expected an error value`);
        else if (!r.threw && label !== "truncated" && !isError(r.value))
            fail(`${name}/${label}: returned ${r.value}, expected an error value`);
        else
            console.log(`ok   ${name}/${label}: ${
                r.threw ? "threw " + String(r.error?.message ?? r.error).slice(0, 60) : "returned " + r.value}`);
        // the instance must still work
        const v = attempt(() => valid(M));
        if (v.threw || isError(v.value))
            fail(`${name}/${label}: a valid call after the bad one failed (${v.threw ? v.error : v.value})`);
    }
    const missing = attempt(() => run(M, "/does/not/exist.in", "/missing.out"));
    if (missing.threw ? isTrap(missing.error) : !isError(missing.value))
        fail(`${name}/missing: ${missing.threw ? missing.error : missing.value}`);
    else
        console.log(`ok   ${name}/missing file`);
    const v = attempt(() => valid(M));
    if (v.threw || isError(v.value))
        fail(`${name}: a valid call after the missing file failed`);
    return M;
}

const neg = (v) => v <= 0; // nothing converted (-1 on an I/O error, 0 when the file holds no model)
const zero = (v) => v <= 0;

const stepM = await check(
    "step-glb",
    stepJs,
    badSteps,
    (M, i, o) => M.stepToGlb(i, o, "/spill", 2.0, 20.0, false),
    (M) => {
        M.FS.writeFile("/v.stp", validStep);
        return M.stepToGlb("/v.stp", "/v.glb", "/spill", 2.0, 20.0, false);
    },
    neg,
);
if (stepM) {
    // the shard verbs have no number convention for a bad index: they must throw something catchable
    const r = attempt(() => stepM.StepGlbShard.prepare("/bad_garbage.in", "/idx.bin", 2));
    if (r.threw && isTrap(r.error))
        fail("step-glb/StepGlbShard.prepare trapped");
    else
        console.log(`ok   step-glb/StepGlbShard.prepare on garbage: ${r.threw ? "threw" : "returned " + r.value}`);
}

await check(
    "ifc-glb",
    ifcJs,
    badIfcs,
    (M, i, o) => M.ifcToGlb(i, o, "/spill", 2.0, 20.0, false),
    (M) => {
        M.FS.writeFile("/v.ifc", validIfc);
        return M.ifcToGlb("/v.ifc", "/v.glb", "/spill", 2.0, 20.0, false);
    },
    neg,
);
const ifcM = await check(
    "ifc-glb scanMembers",
    ifcJs,
    badIfcs,
    (M, i, o) => M.scanMembers(i, o),
    (M) => {
        M.FS.writeFile("/v.ifc", validIfc);
        return M.scanMembers("/v.ifc", "/v.jsonl");
    },
    neg,
);
if (ifcM) {
    const r = attempt(() => ifcM.clashJoints("/bad_garbage.in", "/j.json", 0.01, 0.01));
    if (r.threw ? isTrap(r.error) : !neg(r.value))
        fail(`ifc-glb/clashJoints: ${r.threw ? r.error : r.value}`);
    else
        console.log("ok   ifc-glb/clashJoints on garbage");
}

await check(
    "brep-writer stepToIfc",
    brepJs,
    badSteps,
    (M, i, o) => M.stepToIfc(i, o, "IFC4X3_ADD2", 2.0, 20.0, 0),
    (M) => {
        M.FS.writeFile("/v.stp", validStep);
        return M.stepToIfc("/v.stp", "/v.ifc", "IFC4X3_ADD2", 2.0, 20.0, 0);
    },
    zero,
);
await check(
    "brep-writer ifcToStep",
    brepJs,
    badIfcs,
    (M, i, o) => M.ifcToStep(i, o, 2.0, 20.0, 0),
    (M) => {
        M.FS.writeFile("/v.ifc", validIfc);
        return M.ifcToStep("/v.ifc", "/v.stp", 2.0, 20.0, 0);
    },
    zero,
);

if (failures) {
    console.error(`${failures} failure(s)`);
    process.exit(1);
}
console.log("malformed-input wasm checks OK");
