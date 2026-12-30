// embind entry for the no-pyodide native B-rep WRITER wasm module (STEP→IFC + IFC→STEP).
//
// STANDALONE wasm module: the OCC-free, dep-free native B-rep writers (StreamIndex/Resolver +
// IfcResolver readers → ifc_emit/step_emit emitters) compiled with emscripten + embind — NO pyodide,
// NO Python, NO OCCT, NO ifcopenshell, NO nanobind. Shares ONE implementation with the nanobind
// module via brep_file_convert.h (adacpp::brep_convert::write_ifc_file_impl / write_ifc_to_step_impl).
//
// IO mirrors the CAD→GLB modules: both paths live in the emscripten FS (WASMFS). In a worker,
// `await Module.opfsMount("/opfs")` (src/wasmio/opfs_sync.js) and pass paths under it so a large
// STEP/IFC streams through `pread` (bounded RSS) and the output is written back to OPFS.
// Single-threaded (the writers are serial), so this links WITHOUT -pthread and runs on any page (no
// SharedArrayBuffer / cross-origin isolation required).

#include <string>

#include <emscripten/bind.h>

#include "brep_file_convert.h"
#include "wasm_guard.h"

namespace {

// Both tell on stderr (Module.printErr) what is missing in the file they wrote, and how many of its bodies are open
// surfaces: see report_left_out and report_surfaces.

// STEP → IFC. schema = "IFC4X3_ADD2" | "IFC4". Returns the number of solids and surfaces written (>0 success,
// 0 = nothing emitted / I/O error). deflection/angular_deg only affect face-set fallbacks.
long step_to_ifc(const std::string &in_path, const std::string &out_path, const std::string &schema, double deflection,
                 double angular_deg, long max_solids) {
    return adacpp::guard_failure_code("stepToIfc", 0, [&] {
        const adacpp::ifc_emit::FileStats fs =
            adacpp::brep_convert::write_ifc_file_impl(in_path, out_path, schema, deflection, angular_deg, max_solids);
        adacpp::brep_convert::report_left_out(fs);
        adacpp::brep_convert::report_surfaces(fs);
        return fs.bodies_out();
    });
}

// IFC → STEP (AP242). native_solids: an extrusion as its definition, not as its faces. Returns the number of products
// written (>0 success, 0 = nothing / I/O error).
long ifc_to_step_as(const std::string &in_path, const std::string &out_path, double deflection, double angular_deg,
                    long max_solids, bool native_solids) {
    return adacpp::guard_failure_code("ifcToStep", 0, [&] {
        const adacpp::brep_convert::IfcToStepStats fs = adacpp::brep_convert::write_ifc_to_step_impl(
            in_path, out_path, deflection, angular_deg, max_solids, native_solids);
        fs.report_not_brep();
        adacpp::brep_convert::report_left_out(fs, fs.not_kept);
        adacpp::brep_convert::report_surfaces(fs);
        return fs.bodies_out();
    });
}
long ifc_to_step(const std::string &in_path, const std::string &out_path, double deflection, double angular_deg,
                 long max_solids) {
    return ifc_to_step_as(in_path, out_path, deflection, angular_deg, max_solids, false);
}

} // namespace

EMSCRIPTEN_BINDINGS(adacpp_brep_writer) {
    emscripten::function("stepToIfc", &step_to_ifc);
    emscripten::function("ifcToStep", &ifc_to_step); // the two differ by the number of their arguments
    emscripten::function("ifcToStep", &ifc_to_step_as);
}
