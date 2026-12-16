#include "binding_core.h"
#include "cad/cad_py_wrap.h"
#include "cad/occt_fork_safety.h"
#include "clash/clash_py_wrap.h"
#include "fea/fea_py_wrap.h"
#include "geom/neutral/extrude_py_wrap.h"
#include "geom/neutral/meshq_py_wrap.h"
#include "geom/neutral/topo_py_wrap.h"
#include "geom2d/geom2d_py_wrap.h"
#include "occt_compat.h"

#include <exception>
#include <string>

#include <Standard_Failure.hxx>

#ifndef __EMSCRIPTEN__
#include "cadit/occt/occt_py_wrap.h"
#include "cadit/ifc/ifc_py_wrap.h"
#include "cadit/tinygltf/tiny_py_wrap.h"
#include "geom/geom_py_wrap.h"
#include "visit/visit_py_wrap.h"
#endif

// Define the modules that will be exposed in python
NB_MODULE(_ada_cpp_ext_impl, m) {
    // Park OCCT's global mesher thread pool across fork() (see occt_fork_safety.h). Registered at
    // import so it covers every consumer: adapy's REST worker forks per job AFTER converting, and
    // without this the child deadlocks in OSD_ThreadPool::WaitIdle() on threads fork() did not copy.
    adacpp::ensure_fork_safe_occt_threadpool();

    // On OCCT 7.9 Standard_Failure derives from Standard_Transient, NOT std::exception,
    // so nanobind's built-in std::exception translator can't convert it: an OCCT
    // throw escaping a binding becomes an untranslatable SystemError
    // ("nanobind::detail::nb_func_error_except(): exception could not be
    // translated"). Register a translator so every adacpp verb surfaces OCCT
    // failures as a clean Python RuntimeError (with the OCCT type + message)
    // instead. Non-OCCT exceptions fall through to the next translator.
    nb::register_exception_translator([](const std::exception_ptr &p, void * /*payload*/) {
        try {
            std::rethrow_exception(p);
        } catch (const Standard_Failure &e) {
            const char *msg = occt_failure_message(e);
            const std::string what = std::string("OCCT ") + occt_failure_type(e) + ": " + (msg ? msg : "");
            PyErr_SetString(PyExc_RuntimeError, what.c_str());
        }
    });

    auto cad_sub_module = m.def_submodule("cad", "Backend-agnostic CAD operations");
    cad_module(cad_sub_module);
    // OCC-free, so it belongs on the submodule that exists in every build, not the native-only ones.
    extrude_module(cad_sub_module);
    // ada.topo@1 locators + topology GLB: OCC-free, so in every build including Pyodide.
    topo_module(cad_sub_module);
    // Per-element mesh quality: OCC-free, the same code as the adacpp_meshq wasm module.
    meshq_module(cad_sub_module);
    // FEA result kernels: OCC-free too, and the same C++ as the adacpp_fea wasm module.
    auto fea_sub_module = m.def_submodule("fea", "Format-neutral FEA result kernels");
    fea_module(fea_sub_module);
    auto sin_sub_module = fea_sub_module.def_submodule("sin", "Sesam SIN result reader loops");
    sin_module(sin_sub_module);
    // 2D polygons with holes on Clipper2: OCC-free, in every build, and the same C++ as adacpp_geom2d.
    auto geom2d_sub_module = m.def_submodule("geom2d", "2D polygon booleans, offsetting and queries (Clipper2)");
    geom2d_module(geom2d_sub_module);
    // Convex-contact clash detection on coal: OCC-free, and the same C++ as the adacpp_clash wasm module.
    auto clash_sub_module = m.def_submodule("clash", "Convex-contact clash detection (coal)");
    clash_module(clash_sub_module);

#ifndef __EMSCRIPTEN__
    auto cadit_module = m.def_submodule("cadit", "CAD Interoperability toolkit");
    step_writer_module(cadit_module);
    tiny_gltf_module(cadit_module);
    auto ifc_submod = cadit_module.def_submodule("ifc", "IfcOpenShell interface toolkit");
    ifc_module(ifc_submod);
    auto occt_sub_module = cadit_module.def_submodule("occt", "Opencascade interface toolkit");
    occt_module(occt_sub_module);
    auto occt_conversion_module = cadit_module.def_submodule("conversion", "OCCT conversion module");
    step_to_glb_module(occt_conversion_module);
    auto visit_module = m.def_submodule("visit", "Visualization Interoperability toolkit");
    tess_helper_module(visit_module);
    tess_module(visit_module);
    // No `fem` submodule here: the gmsh-backed bindings are in _ada_cpp_gmsh_ext
    // (src/fem/gmsh_ext_py_wrap.cpp), the only module that links gmsh. Linking it into this module
    // made every `import adacpp` load libgmsh and run its static initialisers.
    auto geom_module = m.def_submodule("geom", "Geometry module");
    shape_module(geom_module);
#endif
}
