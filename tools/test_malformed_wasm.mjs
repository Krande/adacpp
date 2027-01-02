// Malformed inputs to the STEP->GLB, IFC->GLB and B-rep writer wasm modules under node: each bad call
// must come back as a number or a catchable exception -- never a trap -- and the SAME instance must then
// still convert a valid file. Unreadable files (garbage, empty, header only, missing) must report
// nothing converted (<= 0: -1 or 0 by verb); a truncated file may legitimately convert the part that
// is readable, so only "no trap, instance still usable" is required of it. Lists nested past the
// reader's limit must come back as the error value, not as a stack overflow the caller has to catch.
// Records that lead back to themselves cost the solid they belong to, and the rest of the file is converted. A chain
// of as many cuts as the STEP reader follows, and a longer one, must fit in the module's stack.
// Where each record names the next one twice, a boolean is worked out once at each level, and a solid with too many
// pieces or places is left out.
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

// One solid that is right and, in `body`, one that isn't: by how a record leads back to itself.
const step = (body) => part21(`#1=CARTESIAN_POINT('',(0.,0.,0.));\n#2=SPHERE('good',1.,#1);\n${body}`);
const cuts = (n) =>
    Array
        .from({length : n}, (_, k) => `#${10 + k}=BOOLEAN_RESULT('',.DIFFERENCE.,#${k ? 9 + k : 3},#${k % 2 ? 4 : 5});`)
        .join("\n");
const spheres = "#3=SPHERE('',2.,#1);\n#4=SPHERE('',1.,#1);\n#5=SPHERE('',0.5,#1);\n";
const badSolids = {
    open_shell : step("#3=SHELL_BASED_SURFACE_MODEL('',(#4));\n#4=ORIENTED_OPEN_SHELL('',*,#5,.T.);\n" +
                      "#5=ORIENTED_OPEN_SHELL('',*,#4,.F.);"),
    shell : step("#3=MANIFOLD_SOLID_BREP('',#4);\n#4=ORIENTED_CLOSED_SHELL('',*,#5,.T.);\n" +
                 "#5=ORIENTED_CLOSED_SHELL('',*,#4,.T.);"),
    cavity : step("#3=BREP_WITH_VOIDS('',#4,(#5));\n#4=CLOSED_SHELL('',());\n#5=ORIENTED_CLOSED_SHELL('',*,#5,.T.);"),
    boolean : step("#3=BOOLEAN_RESULT('',.UNION.,#4,#4);\n#4=BOOLEAN_RESULT('',.UNION.,#3,#3);"),
    edge : step("#3=MANIFOLD_SOLID_BREP('',#4);\n#4=CLOSED_SHELL('',(#5));\n#5=ADVANCED_FACE('',(#6),#12,.T.);\n" +
                "#6=FACE_OUTER_BOUND('',#7,.T.);\n#7=EDGE_LOOP('',(#8));\n#8=ORIENTED_EDGE('',*,*,#9,.T.);\n" +
                "#9=EDGE_CURVE('',#10,#10,#11,.T.);\n#10=VERTEX_POINT('',#1);\n" +
                "#11=SURFACE_CURVE('',#11,(),.CURVE_3D.);\n#12=PLANE('',#13);\n#13=AXIS2_PLACEMENT_3D('',#1,$,$);"),
};
const ifc = (body) => part21(`#1=IFCCARTESIANPOINT((0.,0.,0.));
#2=IFCAXIS2PLACEMENT3D(#1,$,$);
#3=IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-05,#2,$);
#4=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);
#5=IFCUNITASSIGNMENT((#4));
#6=IFCPROJECT('0project00000000000000',$,'p',$,$,$,$,(#3),#5);
#7=IFCLOCALPLACEMENT($,#2);
#8=IFCBLOCK(#2,1.,1.,1.);
#9=IFCSHAPEREPRESENTATION(#3,'Body','CSG',(#8));
#10=IFCPRODUCTDEFINITIONSHAPE($,$,(#9));
#11=IFCBEAM('0good00000000000000000',$,'good',$,$,#7,#10,$,$);
#12=IFCSHAPEREPRESENTATION(#3,'Body','CSG',(#20));
#13=IFCPRODUCTDEFINITIONSHAPE($,$,(#12));
#14=IFCBEAM('0bad000000000000000000',$,'bad',$,$,#7,#13,$,$);
#15=IFCDIRECTION((0.,0.,1.));
${body}`);
const badProducts = {
    boolean : ifc("#20=IFCBOOLEANRESULT(.UNION.,#21,#21);\n#21=IFCBOOLEANRESULT(.UNION.,#20,#20);"),
    csg_solid : ifc("#20=IFCCSGSOLID(#20);"),
    mapped_item : ifc("#20=IFCMAPPEDITEM(#21,#22);\n#21=IFCREPRESENTATIONMAP(#2,#12);\n" +
                      "#22=IFCCARTESIANTRANSFORMATIONOPERATOR3D($,$,#1,$,$);"),
    profile : ifc("#20=IFCEXTRUDEDAREASOLID(#21,#2,#15,1.);\n#21=IFCDERIVEDPROFILEDEF(.AREA.,$,#21,#22,$);\n" +
                  "#22=IFCCARTESIANTRANSFORMATIONOPERATOR2D($,$,#1,$);"),
    path : ifc("#20=IFCSWEPTDISKSOLID(#21,0.1,$,$,$);\n#21=IFCCOMPOSITECURVE((#22),.F.);\n" +
               "#22=IFCCOMPOSITECURVESEGMENT(.CONTINUOUS.,.T.,#21);"),
};

let failures = 0;
const said = []; // what the modules print on stderr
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
    const M = await (await import(jsPath)).default({
        printErr : (line) => {
            said.push(line);
            console.error(line);
        }
    });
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

// `run` gives as much for each file as for one with the right solid alone.
function checkCircles(name, M, good, bad, run, what = "circular") {
    if (!M)
        return;
    const converted = (bytes) => {
        M.FS.writeFile("/circle.in", bytes);
        return attempt(() => run(M, "/circle.in", "/circle.out"));
    };
    const expected = converted(good).value;
    if (!(expected > 0))
        fail(`${name}: ${expected} for the right solid alone`);
    for (const [label, bytes] of Object.entries(bad)) {
        const r = converted(bytes);
        if (r.threw || r.value !== expected)
            fail(`${name}/${what} ${label}: ${r.threw ? r.error : r.value}, expected ${expected}`);
        else
            console.log(`ok   ${name}/${what} ${label}: the rest is converted`);
    }
}
// A long chain of cuts is converted: it takes no stack, of which there is 1 MiB here.
const stepCuts = (n) => part21(`#1=CARTESIAN_POINT('',(0.,0.,0.));\n${spheres}${cuts(n)}`);
const ifcCuts = (n) =>
    ifc(Array
            .from({length : n},
                  (_, k) => `#${k ? 100 + k : 20}=IFCBOOLEANRESULT(.DIFFERENCE.,#${k + 1 < n ? 101 + k : 8},#16);`)
            .join("\n") +
        "\n#16=IFCBLOCK(#17,1.,1.,1.);\n#17=IFCAXIS2PLACEMENT3D(#18,$,$);\n" +
        "#18=IFCCARTESIANPOINT((5.,0.,0.));");
function checkCuts(name, M, file, run, sizes, expected) {
    if (!M)
        return;
    for (const n of sizes) {
        M.FS.writeFile("/cuts.in", file(n));
        const r = attempt(() => run(M, "/cuts.in", "/cuts.out"));
        if (r.threw || r.value !== expected)
            fail(`${name}/${n} cuts: ${r.threw ? r.error : r.value}`);
        else
            console.log(`ok   ${name}/${n} cuts: ${r.value}`);
    }
}

// Each level names the one below twice: 2^30 or 2^200 pieces.
const chained = (n, record) => Array.from({length : n}, (_, k) => record(100 + k, k + 1 < n ? 101 + k : 0)).join("\n");
const LEVELS = [ 30, 200 ];
const stepDoubled = (n) =>
    part21("#1=CARTESIAN_POINT('',(0.,0.,0.));\n#3=SPHERE('',2.,#1);\n" +
           chained(n, (me, next) => `#${me}=BOOLEAN_RESULT('',.UNION.,#${next || 3},#${next || 3});`));
const ifcDoubled = (n) => ifc(`#20=IFCCSGSOLID(#100);\n${
    chained(n, (me, next) => `#${me}=IFCBOOLEANRESULT(.UNION.,#${next || 8},#${next || 8});`)}`);
function checkDoubled(name, M, file, run) {
    if (!M)
        return;
    M.FS.writeFile("/once.in", file(1));
    const expected = run(M, "/once.in", "/once.out");
    if (!(expected > 0))
        fail(`${name}/a boolean of one solid twice: ${expected}`);
    checkCuts(`${name}/each used twice`, M, file, run, LEVELS, expected);
}
const byLevels = (make) => Object.fromEntries(
    Object.entries(make).flatMap(([ label, of ]) => LEVELS.map((n) => [`${label}, ${n} levels`, of(n)])));
const PARTS = 1000; // records a level
const sweptOutline = (curves) =>
    step("#3=EXTRUDED_AREA_SOLID('',#4,#6,1.);\n#4=CURVE_BOUNDED_SURFACE('',#5,(#100),.F.);\n" +
         "#5=PLANE('',#10);\n#6=DIRECTION('',(0.,0.,1.));\n#10=AXIS2_PLACEMENT_3D('',#1,$,$);\n" +
         "#7=CARTESIAN_POINT('',(1.,0.,0.));\n#8=CARTESIAN_POINT('',(1.,1.,0.));\n" +
         "#9=POLYLINE('',(#1,#7,#8,#1));\n" + curves);
const curveOf = (me, next, times) =>
    `#${me}=COMPOSITE_CURVE('',(${Array(times).fill(`#${me + PARTS}`).join(",")}),.F.);\n#${
        me + PARTS}=COMPOSITE_CURVE_SEGMENT(.CONTINUOUS.,.T.,#${next || 9});`;
const manySolids = byLevels({outline : (n) => sweptOutline(chained(n, (me, next) => curveOf(me, next, 2)))});
for (const n of LEVELS) // few levels, and many segments in each
    manySolids[`outline, ${n} segments at 4 levels`] = sweptOutline(chained(4, (me, next) => curveOf(me, next, n)));
const manyProducts = byLevels({
    path : (n) => ifc("#20=IFCSWEPTDISKSOLID(#100,0.1,$,$,$);\n#21=IFCPOLYLINE((#1,#22,#23));\n" +
                      "#22=IFCCARTESIANPOINT((0.,0.,5.));\n#23=IFCCARTESIANPOINT((0.,5.,5.));\n" +
                      chained(n, (me, next) => `#${me}=IFCCOMPOSITECURVE((#${me + PARTS},#${me + PARTS}),.F.);\n#${
                                     me + PARTS}=IFCCOMPOSITECURVESEGMENT(.CONTINUOUS.,.T.,#${next || 21});`)),
});
// The same long outline again and again, as holes: 20,000 times 2,000 points.
const ring = Array.from(
    {length : 2000}, (_, k) => [0.5 + 0.1 * Math.cos(k * Math.PI / 1000), 0.5 + 0.1 * Math.sin(k * Math.PI / 1000)].map(
                         (v) => v.toFixed(7)));
const ringOf = (name, z) =>
    ring.map(([ x, y ], k) => `#${10000 + k}=${name}(${z ? "''," : ""}(${x},${y}${z}));`).join("\n");
const ringRefs = `(${[...ring.keys(), 0].map((k) => `#${10000 + k}`).join(",")})`;
const often = (id) => `(${Array(20000).fill(id).join(",")})`;
manySolids["a hole 20000 times"] =
    step(`#3=EXTRUDED_AREA_SOLID('',#4,#10,#6,1.);\n#4=ARBITRARY_PROFILE_DEF_WITH_VOIDS(.AREA.,'',#9,${often("#11")});
#6=DIRECTION('',(0.,0.,1.));\n#7=CARTESIAN_POINT('',(1.,0.,0.));\n#8=CARTESIAN_POINT('',(1.,1.,0.));
#9=POLYLINE('',(#1,#7,#8,#1));\n#10=AXIS2_PLACEMENT_3D('',#1,$,$);\n#11=POLYLINE('',${ringRefs});
${ringOf("CARTESIAN_POINT", ",0.")}`);
manyProducts["a hole 20000 times"] = ifc(`#20=IFCEXTRUDEDAREASOLID(#21,#2,#15,1.);
#21=IFCARBITRARYPROFILEDEFWITHVOIDS(.AREA.,$,#22,${often("#23")});\n#22=IFCPOLYLINE((#1,#24,#25,#1));
#23=IFCPOLYLINE(${ringRefs});\n#24=IFCCARTESIANPOINT((1.,0.,0.));\n#25=IFCCARTESIANPOINT((1.,1.,0.));
${ringOf("IFCCARTESIANPOINT", "")}`);
manyProducts["a mapped item 20000 times of a solid 20000 times"] =
    new TextEncoder().encode(new TextDecoder()
                                 .decode(ifc(`#20=IFCMAPPEDITEM(#21,#22);\n#21=IFCREPRESENTATIONMAP(#2,#23);
#22=IFCCARTESIANTRANSFORMATIONOPERATOR3D($,$,#1,$,$);
#23=IFCSHAPEREPRESENTATION(#3,'Body','CSG',${often("#8")});`))
                                 .replace("'CSG',(#20)", `'CSG',${often("#20")}`));
// A part in an assembly in an assembly ..., `times` times in each; beside it the right solid.
const assembly = (n, times) => {
    const lines = [], node = (at, items) => `#${at}=PRODUCT('p','p','',());
#${at + 1}=PRODUCT_DEFINITION_FORMATION('','',#${at});\n#${at + 2}=PRODUCT_DEFINITION('','',#${at + 1},$);
#${at + 3}=PRODUCT_DEFINITION_SHAPE('','',#${at + 2});\n#${at + 4}=SHAPE_REPRESENTATION('',(#3${items}),$);
#${at + 5}=SHAPE_DEFINITION_REPRESENTATION(#${at + 3},#${at + 4});`;
    lines.push(
        "#3=AXIS2_PLACEMENT_3D('',#1,$,$);\n#4=SPHERE('part',2.,#1);\n#5=ITEM_DEFINED_TRANSFORMATION('','',#3,#3);",
        node(100, ",#4"));
    for (let k = 1; k <= n; ++k) {
        const at = 100 + 100 * k;
        lines.push(node(at, ""));
        for (let t = 0; t < times; ++t) {
            const use = at + 10 + 10 * t;
            lines.push(`#${use}=NEXT_ASSEMBLY_USAGE_OCCURRENCE('u','','',#${at + 2},#${at - 98},$);
#${use + 1}=PRODUCT_DEFINITION_SHAPE('','',#${use});
#${use + 2}=(REPRESENTATION_RELATIONSHIP('','',#${at - 96},#${
                at + 4})REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#5)SHAPE_REPRESENTATION_RELATIONSHIP());
#${use + 3}=CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#${use + 2},#${use + 1});`);
        }
    }
    return step(lines.join("\n"));
};
const rightOutline = sweptOutline(curveOf(100, 0, 1));
for (const n of LEVELS)
    manySolids[`assembly, ${n} levels`] = assembly(n, 2);
manySolids["assembly, 14000 levels of one part"] = assembly(14000, 1);

// The one large body of a file through the shards, which share its faces.
let sharedRuns = 0;
function sharedFaces(M, Shard, text, faces) {
    const at = `/shared${++sharedRuns}`, step = Math.ceil(faces / 4);
    said.length = 0;
    return attempt(() => {
        M.FS.mkdir(at);
        M.FS.writeFile(`${at}/in`, text);
        Shard.prepare(`${at}/in`, `${at}/index`, 2);
        const s = new Shard(`${at}/in`, `${at}/index`, 2.0, 20.0);
        if (s.hugeCount() !== 1)
            throw new Error(`${s.hugeCount()} large bodies`);
        for (let f = 0; f < faces; f += step)
            s.processHuge(0, f, Math.min(f + step, faces), at);
        const written = s.assembleHuge(0, step, at, at, 0);
        s.delete();
        if (M.FS.readdir(at).some((f) => f.endsWith(".part")))
            throw new Error("a part file is left");
        return written;
    });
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
const stepToGlb = (M, i, o) => M.stepToGlb(i, o, "/spill", 2.0, 20.0, false);
checkCircles("step-glb", stepM, step(""), badSolids, stepToGlb);
checkCircles("step-glb", stepM, step(""), manySolids, stepToGlb, "too much:");
checkDoubled("step-glb", stepM, stepDoubled, stepToGlb);
checkCuts("step-glb", stepM, stepCuts, (M, i, o) => M.stepToGlb(i, o, "/spill", 2.0, 20.0, false), [ 300, 1001 ], 576);
if (stepM) {
    // A solid so large that the shards share its faces, of which one leads back to itself: none of it is written.
    const large = step(`#20=CARTESIAN_POINT('',(1.,0.,0.));\n#21=CARTESIAN_POINT('',(0.,1.,0.));
#22=POLY_LOOP('',(#1,#20,#21));\n#23=FACE_OUTER_BOUND('',#22,.T.);\n#24=ADVANCED_FACE('',(#23),#12,.T.);
#25=MANIFOLD_SOLID_BREP('',#26);\n#26=CLOSED_SHELL('',(${"#24,".repeat(4999)}EDGE));
${new TextDecoder().decode(badSolids.edge).match(/#5=[^]*\$\);/)[0]}`);
    for (const [face, writes] of [[ "#24", true ], [ "#5", false ]]) {
        const M = stepM, dir = `/parts${face.slice(1)}`;
        M.FS.writeFile("/large.in", new TextDecoder().decode(large).replace("EDGE", face));
        M.FS.mkdir(dir);
        const r = attempt(() => {
            M.StepGlbShard.prepare("/large.in", "/large.bin", 2);
            const s = new M.StepGlbShard("/large.in", "/large.bin", 2.0, 20.0);
            if (s.hugeCount() !== 1)
                throw new Error(`${s.hugeCount()} large solids`);
            for (let f = 0; f < 5000; f += 1000)
                s.processHuge(0, f, f + 1000, dir);
            const triangles = s.assembleHuge(0, 1000, dir, dir, 0);
            s.delete();
            return triangles;
        });
        const left = M.FS.readdir(dir).filter((f) => f.endsWith(".part"));
        if (r.threw || r.value > 0 !== writes || left.length)
            fail(`step-glb/large solid with face ${face}: ${r.threw ? r.error : r.value}, parts left: ${left}`);
        else
            console.log(`ok   step-glb/large solid with face ${face}: ${r.value} triangles`);
    }
    // A face that is there so often that only all shards together tell: at 250,000 times there is none of the solid.
    for (const [times, writes] of [[ 100000, true ], [ 250000, false ]]) {
        const of =
            new TextDecoder().decode(large).replace(/\(#24,[^]*EDGE\)/, `(${Array(times).fill("#24").join(",")})`);
        const r = sharedFaces(stepM, stepM.StepGlbShard, of, times);
        const named = said.some((line) => /over a limit and is NOT in the GLB.*too-many-pieces:faces/.test(line));
        if (r.threw || r.value > 0 !== writes || named === writes)
            fail(`step-glb/one face ${times} times in shards: ${r.threw ? r.error : r.value}`);
        else
            console.log(`ok   step-glb/one face ${times} times in shards: ${r.value} triangles`);
    }
    // The solid of the outlines above is one that is read: they are refused for what they consist of.
    stepM.FS.writeFile("/alone.in", step(""));
    stepM.FS.writeFile("/outline.in", rightOutline);
    const [alone, both] = [ "/alone.in", "/outline.in" ].map((i) => stepToGlb(stepM, i, "/outline.out"));
    if (both > alone)
        console.log(`ok   step-glb/a right outline: ${both - alone} triangles`);
    else
        fail(`step-glb/a right outline isn't converted: ${both}`);
    // the shard verbs have no number convention for a bad index: they must throw something catchable
    const r = attempt(() => stepM.StepGlbShard.prepare("/bad_garbage.in", "/idx.bin", 2));
    if (r.threw && isTrap(r.error))
        fail("step-glb/StepGlbShard.prepare trapped");
    else
        console.log(`ok   step-glb/StepGlbShard.prepare on garbage: ${r.threw ? "threw" : "returned " + r.value}`);
}

const ifcGlbM = await check(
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
const ifcToGlb = (M, i, o) => M.ifcToGlb(i, o, "/spill", 2.0, 20.0, false);
checkCircles("ifc-glb", ifcGlbM, ifc(""), badProducts, ifcToGlb);
checkCircles("ifc-glb", ifcGlbM, ifc(""), manyProducts, ifcToGlb, "too much:");
checkDoubled("ifc-glb", ifcGlbM, ifcDoubled, ifcToGlb);
if (ifcGlbM) {
    // A curve is in no GLB, by design and without a word. One that has too many pieces to be read is named.
    const alignment = (n) => ifc(`#20=IFCGRADIENTCURVE((${Array(n).fill("#22").join(",")}),.F.,#21,$);
#21=IFCCOMPOSITECURVE((${Array(n).fill("#22").join(",")}),.F.);
#22=IFCCURVESEGMENT(.CONTINUOUS.,#23,IFCLENGTHMEASURE(0.),IFCLENGTHMEASURE(1.),#25);
#23=IFCAXIS2PLACEMENT2D(#24,$);\n#24=IFCCARTESIANPOINT((0.,0.));\n#25=IFCLINE(#24,#26);
#26=IFCVECTOR(#27,1.);\n#27=IFCDIRECTION((1.,0.));`);
    const sharded = (M, i) => {
        M.FS.mkdirTree("/lanes");
        M.IfcGlbShard.prepare(i, "/ifc.bin", 1);
        const s = new M.IfcGlbShard(i, "/ifc.bin", 2.0, 20.0);
        s.process(0, s.rootCount(), "/lanes", 0);
        s.delete();
    };
    for (const [n, named] of [[ 500, false ], [ 1000, true ]])
        for (const [way, run] of [[ "whole", ifcToGlb ], [ "in shards", sharded ]]) {
            ifcGlbM.FS.writeFile("/alignment.in", alignment(n));
            said.length = 0;
            const r = attempt(() => run(ifcGlbM, "/alignment.in", "/alignment.out"));
            const names = said.some((line) => /'bad' \(too many repeated pieces in a path/.test(line));
            if (r.threw || names !== named)
                fail(`ifc-glb/alignment of ${n} segments, ${way}: ${r.threw ? r.error : said.join("; ")}`);
            else
                console.log(`ok   ifc-glb/alignment of ${n} segments, ${way}: ${named ? "named" : "no loss"}`);
        }
}
for (const [times, writes] of ifcGlbM ? [ [ 100000, true ], [ 250000, false ] ] : []) {
    const of = new TextDecoder().decode(ifc(`#20=IFCFACETEDBREP(#21);
#21=IFCCLOSEDSHELL((${Array(times).fill("#22").join(",")}));\n#22=IFCFACE((#23));\n#23=IFCFACEOUTERBOUND(#24,.T.);
#24=IFCPOLYLOOP((#25,#26,#27));\n#25=IFCCARTESIANPOINT((0.,0.,0.));\n#26=IFCCARTESIANPOINT((1.,0.,0.));
#27=IFCCARTESIANPOINT((1.,1.,0.));`));
    const r = sharedFaces(ifcGlbM, ifcGlbM.IfcGlbShard, of, times);
    const named = said.some((line) => /is NOT in the GLB: .*'bad' \(too many repeated pieces in a body/.test(line));
    if (r.threw || r.value > 0 !== writes || named === writes)
        fail(`ifc-glb/one face ${times} times in shards: ${r.threw ? r.error : r.value}`);
    else
        console.log(`ok   ifc-glb/one face ${times} times in shards: ${r.value}`);
}
checkCuts("ifc-glb", ifcGlbM, ifcCuts, (M, i, o) => M.ifcToGlb(i, o, "/spill", 2.0, 20.0, false), [ 300, 1001, 5000 ],
          2);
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

const toIfcM = await check(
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
const stepToIfc = (M, i, o) => M.stepToIfc(i, o, "IFC4X3_ADD2", 2.0, 20.0, 0);
checkCircles("brep-writer stepToIfc", toIfcM, step(""), badSolids, stepToIfc);
checkCircles("brep-writer stepToIfc", toIfcM, step(""), manySolids, stepToIfc, "too much:");
checkDoubled("brep-writer stepToIfc", toIfcM, stepDoubled, stepToIfc);
checkCuts("brep-writer stepToIfc", toIfcM, stepCuts, stepToIfc, [ 300, 1001, 20000 ], 1);
const toStepM = await check(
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

const ifcToStep = (M, i, o) => M.ifcToStep(i, o, 2.0, 20.0, 0);
checkCircles("brep-writer ifcToStep", toStepM, ifc(""), badProducts, ifcToStep);
checkCircles("brep-writer ifcToStep", toStepM, ifc(""), manyProducts, ifcToStep, "too much:");
checkDoubled("brep-writer ifcToStep", toStepM, ifcDoubled, ifcToStep);
checkCuts("brep-writer ifcToStep", toStepM, ifcCuts, ifcToStep, [ 300, 1001, 20000 ], 2);

if (failures) {
    console.error(`${failures} failure(s)`);
    process.exit(1);
}
console.log("malformed-input wasm checks OK");
