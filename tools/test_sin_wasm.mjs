// Smoke + parity test of adacpp_sin (the SIN record index wasm module).
//
//   node tools/test_sin_wasm.mjs <dir with adacpp_sin.js> <deck.SIN> [expected .sin_index.bin]
//
// Builds the index of <deck.SIN> through a synchronous read callback, as the browser does over its
// local copy, and (when given) compares it byte for byte with an index adapy (or the native build)
// wrote for the same file. Exits non-zero on any difference.
import fs from "node:fs";
import path from "node:path";
import {pathToFileURL} from "node:url";

const [dir, deck, expected] = process.argv.slice(2);
if (!dir || !deck) {
    console.error("usage: node tools/test_sin_wasm.mjs <module dir> <deck.SIN> [expected index]");
    process.exit(2);
}
const {default : createAdacppSin} = await import(pathToFileURL(path.resolve(dir, "adacpp_sin.js")).href);
const m = await createAdacppSin();
console.log("adacpp_sin", m.version());

const fd = fs.openSync(deck, "r");
const size = fs.fstatSync(fd).size;
let reads = 0;
let readBytes = 0;
const read = (offset, length) => {
    const b = Buffer.allocUnsafe(length);
    const n = fs.readSync(fd, b, 0, length, offset);
    reads++;
    readBytes += n;
    return new Uint8Array(b.buffer, b.byteOffset, n);
};
const t = performance.now();
const r = m.buildSinIndex(size, read);
const secs = (performance.now() - t) / 1000;
if (!r.ok) {
    console.error("buildSinIndex failed:", r.error);
    process.exit(1);
}
console.log(
    `index ${r.bytes.length} bytes in ${secs.toFixed(1)}s; ${reads} reads, ${(readBytes / 1e6).toFixed(0)} MB ` +
        `(${(readBytes / size).toFixed(2)}x the file)`,
);

// A read that returns less than asked: an error the host sees, not a crash.
const short = m.buildSinIndex(1 << 20, (o, n) => new Uint8Array(Math.max(0, n - 1)));
console.log("short read:", short.ok ? "ok?!" : `refused (${short.error})`);
if (short.ok)
    process.exit(1);
// Bytes with no SIN structure: an index of nothing, as adapy's build_index gives (not an error).
const empty = m.buildSinIndex(1024, (o, n) => new Uint8Array(n));
console.log("no structure:", empty.ok ? `index of ${empty.bytes.length} bytes` : `refused (${empty.error})`);

if (expected) {
    const want = fs.readFileSync(expected);
    const same = want.length === r.bytes.length &&
                 Buffer.compare(want, Buffer.from(r.bytes.buffer, r.bytes.byteOffset, r.bytes.length)) === 0;
    console.log(`identical to ${path.basename(expected)}: ${same}`);
    if (!same)
        process.exit(1);
}
