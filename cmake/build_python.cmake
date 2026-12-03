# Detect the installed nanobind package and import it into CMake
execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE NB_DIR
)

message(STATUS "NanoBind Cmake directory: " ${NB_DIR})
list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")

# Under the emscripten toolchain, find_package is restricted to CMAKE_FIND_ROOT_PATH.
# nanobind lives in the host conda env, not the cross-compile sysroot, so allow find
# to look outside the sysroot for the package config.
if(EMSCRIPTEN)
    set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE BOTH)

    # Pyodide Python modules are loaded dynamically by the runtime and never link
    # libpython, so find_package(Python COMPONENTS Development) is unavailable.
    # Provide the Python::Module / Python::SABIModule targets nanobind expects, plus
    # Python_SOABI / Python_SOSABI variables that drive the extension suffix.
    if(NOT TARGET Python::Module)
        add_library(Python::Module INTERFACE IMPORTED)
        target_include_directories(
            Python::Module
            INTERFACE "${Python_INCLUDE_DIR}"
        )
    endif()
    if(NOT TARGET Python::SABIModule)
        add_library(Python::SABIModule INTERFACE IMPORTED)
        target_include_directories(
            Python::SABIModule
            INTERFACE "${Python_INCLUDE_DIR}"
        )
    endif()
    set(Python_SOABI "cpython-313-wasm32-emscripten")
    set(Python_SOSABI "abi3")

    # The emscripten toolchain pins TARGET_SUPPORTS_SHARED_LIBS=FALSE globally, which
    # silently demotes MODULE targets (what nanobind_add_module produces) to STATIC
    # archives. Pyodide loads .so files that are wasm side modules, so flip the
    # property back on before nanobind_add_module runs.
    set_property(GLOBAL PROPERTY TARGET_SUPPORTS_SHARED_LIBS TRUE)
endif()

# Import nanobind through CMake's find_package mechanism
find_package(nanobind CONFIG REQUIRED)

# Print the list of cpp files separated by spaces without altering it
string(REPLACE ";" " " ADA_CPP_SOURCES_STR "${ADA_CPP_SOURCES}")
message(STATUS "AdaCpp sources: " ${ADA_CPP_SOURCES_STR})

# Create a Python module
nanobind_add_module(_ada_cpp_ext_impl STABLE_ABI ${ADA_CPP_SOURCES} ${ADA_CPP_PY_SOURCES})

# Link libraries to the module
target_link_libraries(_ada_cpp_ext_impl PRIVATE ${ADA_CPP_LINK_LIBS})

# Native builds: export ONLY the module init symbol, exactly as the wasm build below does.
#
# Up to ifcopenshell 0.8 adacpp statically linked libIfcParse.a / libIfcGeom.a, whose default-visibility
# symbols (~950 IfcParse/IfcSchema/IfcGeom on Linux) were then re-exported from our .so. The conda
# `ifcopenshell` Python extension exported the same namespaces from its OWN static copy, and when both
# loaded into one process macOS aborted inside ifcopenshell_wrapper.to_string: dyld coalesces exported
# weak C++ definitions (inline statics, template instantiations, typeinfo) across images, so the two
# copies shared state they were never built to share. From 0.9 both link the same shared libraries,
# but anything statically linked (OCCT-adjacent helpers, manifold, libtess2, ...) must still not leak,
# so keep exporting only the init symbol. nanobind already compiles OUR sources with -fvisibility=hidden.
#
# Nothing else resolves symbols out of this module: Python's import machinery calls PyInit_*, and
# adapy's only ctypes binding loads a separate library (libstep2glb_capi). So one exported symbol is
# the whole interface. Windows needs nothing -- a DLL exports only what is marked __declspec(dllexport).
if(NOT EMSCRIPTEN)
    if(APPLE)
        # ld64 mangles C names with a leading underscore.
        target_link_options(
            _ada_cpp_ext_impl
            PRIVATE "LINKER:-exported_symbol,_PyInit__ada_cpp_ext_impl"
        )
    elseif(UNIX)
        set(_ADACPP_EXPORT_MAP
            "${CMAKE_CURRENT_BINARY_DIR}/adacpp_py_exports.map"
        )
        file(
            WRITE "${_ADACPP_EXPORT_MAP}"
            "{\n  global: PyInit__ada_cpp_ext_impl;\n  local: *;\n};\n"
        )
        target_link_options(
            _ada_cpp_ext_impl
            PRIVATE "LINKER:--version-script=${_ADACPP_EXPORT_MAP}"
        )
        set_property(
            TARGET _ada_cpp_ext_impl
            APPEND
            PROPERTY LINK_DEPENDS "${_ADACPP_EXPORT_MAP}"
        )
    endif()
endif()

# _ada_cpp_gmsh_ext: the gmsh-backed bindings (adacpp.fem), the ONLY native module that links gmsh.
# A library linked into _ada_cpp_ext_impl is mapped -- and its static initialisers run -- on every
# `import adacpp`, meshing or not; conda-forge gmsh builds compiled for AVX2 then kill any process
# importing adacpp on a CPU without AVX. adacpp.fem imports this module on first call instead, so
# geometry-only processes never load libgmsh. The pyodide build is unaffected: gmsh is a static
# archive inside _ada_cpp_ext_impl.so there (wasm_gmsh.cmake) and runs only when called.
if(NOT EMSCRIPTEN)
    nanobind_add_module(_ada_cpp_gmsh_ext STABLE_ABI ${ADA_CPP_GMSH_PY_SOURCES})
    target_include_directories(_ada_cpp_gmsh_ext PRIVATE ${GMSH_INC})
    target_link_libraries(_ada_cpp_gmsh_ext PRIVATE ${GMSH_LIB})
    # Same single-symbol export surface as _ada_cpp_ext_impl above.
    if(APPLE)
        target_link_options(
            _ada_cpp_gmsh_ext
            PRIVATE "LINKER:-exported_symbol,_PyInit__ada_cpp_gmsh_ext"
        )
    elseif(UNIX)
        set(_ADACPP_GMSH_EXPORT_MAP
            "${CMAKE_CURRENT_BINARY_DIR}/adacpp_gmsh_py_exports.map"
        )
        file(
            WRITE "${_ADACPP_GMSH_EXPORT_MAP}"
            "{\n  global: PyInit__ada_cpp_gmsh_ext;\n  local: *;\n};\n"
        )
        target_link_options(
            _ada_cpp_gmsh_ext
            PRIVATE "LINKER:--version-script=${_ADACPP_GMSH_EXPORT_MAP}"
        )
        set_property(
            TARGET _ada_cpp_gmsh_ext
            APPEND
            PROPERTY LINK_DEPENDS "${_ADACPP_GMSH_EXPORT_MAP}"
        )
    endif()
endif()

# gzip-compressed IFC/STEP input: enable StreamIndex's zlib inflate ONLY on this target (it links
# ZLIB::ZLIB via ADA_CPP_LINK_LIBS). Other targets compile gunzip() as the no-op stub, so the
# minimal STP2GLB CLI / C++ tests need no zlib link. ZLIB_FOUND is set in the top-level CMakeLists.
if(ZLIB_FOUND)
    target_compile_definitions(_ada_cpp_ext_impl PRIVATE ADACPP_HAVE_ZLIB)
endif()

# Wasm builds: statically link the OCCT toolkits cross-built by wasm_occt.cmake.
# The OCCT IMPORTED targets carry their include dir as INTERFACE_INCLUDE_DIRECTORIES,
# so adding them here also makes <BRepPrimAPI_MakeBox.hxx> & friends resolve.
#
# Why --whole-archive (not just --start-group): nanobind-config.cmake forces
# `-Wl,--gc-sections` for Release/RelWithDebInfo builds. That post-link
# section-GC strips OCCT object files that no nanobind-emitted code directly
# references, including the static initializers that register OCCT types and
# the vtables those types rely on. Result is "getWasmTableEntry(...) is not
# a function" at module load — a vtable slot pointing at a discarded function.
# --whole-archive forces every .o in each OCCT toolkit to be linked, defeating
# both --gc-sections and any first-pass-undefined-symbol issue. Cost is wheel
# size (a few MB more); benefit is the .so actually loading.
#
# CMake registers WHOLE_ARCHIVE for many platforms but not the emscripten
# wasm32 target — define it ourselves.
if(EMSCRIPTEN AND DEFINED WASM_OCCT_TARGETS)
    set(CMAKE_C_LINK_GROUP_USING_RESCAN
        "LINKER:--start-group"
        "LINKER:--end-group"
    )
    set(CMAKE_C_LINK_GROUP_USING_RESCAN_SUPPORTED TRUE)
    set(CMAKE_CXX_LINK_GROUP_USING_RESCAN
        "LINKER:--start-group"
        "LINKER:--end-group"
    )
    set(CMAKE_CXX_LINK_GROUP_USING_RESCAN_SUPPORTED TRUE)
    target_link_libraries(
        _ada_cpp_ext_impl
        PRIVATE "$<LINK_GROUP:RESCAN,${WASM_OCCT_TARGETS}>"
    )
endif()

if(EMSCRIPTEN)
    # Emscripten + cmake's MODULE target produces an ar archive by default. Pyodide
    # loads .so files that are actually relocatable wasm side modules; force that
    # output here. WASM_BIGINT is required by pyodide (BigInt-aware i64 marshalling).
    # PyInit__ada_cpp_ext_impl must be explicitly retained — wasm-ld --gc-sections
    # would otherwise drop it (it's only reached through the Python C API).
    set_target_properties(_ada_cpp_ext_impl PROPERTIES SUFFIX ".so" PREFIX "")
    target_link_options(
        _ada_cpp_ext_impl
        PRIVATE
            "-sSIDE_MODULE=2"
            "-sWASM_BIGINT"
            "-fwasm-exceptions"
            "-sSUPPORT_LONGJMP=wasm"
            "-Wl,--export=PyInit__ada_cpp_ext_impl"
            "-Wl,--no-gc-sections"
        # NO -sEXPORT_ALL=1. adacpp must NOT export its statically-linked OCCT
        # symbols, or they interpose with the upstream ifcopenshell wheel's own
        # static OCCT when both load in one pyodide runtime — corrupting OCCT's
        # Standard_Type RTTI registry (a Geom_Line is misread and
        # GeomAdaptor_Curve::BSpline() throws). The real isolation comes from
        # building OCCT with -fvisibility=hidden (see wasm_occt.cmake), which
        # makes wasm-ld bind adacpp's OCCT refs DIRECTLY (no interposable GOT
        # imports); EXPORT_ALL would defeat that by re-exporting everything.
        # --no-gc-sections keeps OCCT functions DEFINED so intra-module vtable
        # refs resolve (the old EXPORT_ALL was a workaround for gc dropping them).
    )
    # The matching compile flag is required so try/catch in our code (and in
    # nanobind's dispatch) actually emit unwind tables. pyodide 0.29.x/emscripten
    # 4.0.9 use native WebAssembly exception handling (-fwasm-exceptions); every
    # translation unit in the link (adacpp, OCCT, nanobind) must agree on the EH
    # model or thrown exceptions reach std::terminate instead of the catch.
    # ADACPP_WITH_GMSH: export gmsh's C API from this side module so the shipped gmsh.py
    # can ctypes.CDLL this very .so and call it. Everything else stays unexported, as above.
    if(DEFINED ADACPP_GMSH_EXPORTS)
        foreach(_sym IN LISTS ADACPP_GMSH_EXPORTS)
            target_link_options(
                _ada_cpp_ext_impl
                PRIVATE "-Wl,--export=${_sym}"
            )
        endforeach()
    endif()
    target_compile_options(_ada_cpp_ext_impl PRIVATE "-fwasm-exceptions")
    # nanobind's static lib (nanobind-static-abi3) holds the dispatch code that
    # actually converts C++ exceptions into Python ones — without -fwasm-exceptions
    # there it'll pass them through as fatal aborts. Apply the same flag.
    if(TARGET nanobind-static-abi3)
        target_compile_options(nanobind-static-abi3 PRIVATE "-fwasm-exceptions")
    endif()

    # nanobind 3.0.1's headers call fprintf(stderr, ...) in nb_backend.h, nb_types.h
    # and ndarray.h without including <cstdio>. glibc and MSVC pull stdio in
    # transitively, so native builds never notice; emscripten's libc++ does not, and
    # every translation unit that includes a nanobind header dies with "use of
    # undeclared identifier 'stderr'". Upstream fixed it after 3.0.1 shipped
    # (wjakob/nanobind#1423, closed 2026-08-26), so force-include the header until a
    # release carrying the fix lands on conda-forge — then delete this block.
    # Applies to both targets for the same reason -fwasm-exceptions does: our code
    # and nanobind's own sources each include those headers.
    # COMPILE_LANGUAGE:CXX, not the bare flag: _ada_cpp_ext_impl also compiles C
    # (third_party/libtess2/Source/*.c) and <cstdio> is C++-only, so an
    # unconditional -include breaks every C TU with "'cstdio' file not found".
    target_compile_options(
        _ada_cpp_ext_impl
        PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-include;cstdio>"
    )
    if(TARGET nanobind-static-abi3)
        target_compile_options(
            nanobind-static-abi3
            PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-include;cstdio>"
        )
    endif()
endif()

if(EMSCRIPTEN)
    # Stage the wheel layout into ${CMAKE_INSTALL_PREFIX}/wheel/adacpp/. The
    # build_wheel.py script picks it up from there and builds the .whl.
    install(TARGETS _ada_cpp_ext_impl LIBRARY DESTINATION wheel/adacpp)
    install(
        DIRECTORY ${CMAKE_SOURCE_DIR}/src/adacpp/
        DESTINATION wheel/adacpp
        FILES_MATCHING
        PATTERN "*.py"
    )
    # ADACPP_WITH_GMSH: upstream gmsh.py (library-path patch only) as the top-level `gmsh` module, and
    # gmsh's licence beside it. tools/build_wheel.py packs top-level modules next to adacpp/.
    if(DEFINED ADACPP_GMSH_PY)
        install(FILES ${ADACPP_GMSH_PY} DESTINATION wheel)
        install(
            FILES ${ADACPP_GMSH_LICENSE}
            DESTINATION wheel/licenses
            RENAME LICENSE-gmsh.txt
        )
    endif()
else()
    # Set Python site-packages directory (can be overridden via -DPYTHON_SITE_PACKAGES)
    if(NOT DEFINED PYTHON_SITE_PACKAGES)
        execute_process(
            COMMAND
                "${Python_EXECUTABLE}" -c
                "import sysconfig; print(sysconfig.get_path('purelib'))"
            OUTPUT_STRIP_TRAILING_WHITESPACE
            OUTPUT_VARIABLE PYTHON_SITE_PACKAGES
        )
    endif()

    # Normalise to CMake path form (forward slashes) before it reaches install().
    # On Windows both sources of this value carry native backslashes: the preset
    # sets it from $penv{SP_DIR}, which pixi expands from %CONDA_PREFIX%, and
    # sysconfig.get_path('purelib') does the same. install() writes the raw string
    # into CMAKE_ABSOLUTE_DESTINATION_FILES in the generated cmake_install.cmake,
    # and from CMake 4 that file fails to parse — "C:\Some\Path\..." is rejected
    # as an invalid character escape '\A'. CMake 3.30 accepted it, so this only
    # surfaced on the 4.x bump.
    file(TO_CMAKE_PATH "${PYTHON_SITE_PACKAGES}" PYTHON_SITE_PACKAGES)

    message(STATUS "Python site-packages: ${PYTHON_SITE_PACKAGES}")

    # Install the module to site-packages/adacpp
    install(
        TARGETS _ada_cpp_ext_impl _ada_cpp_gmsh_ext
        LIBRARY DESTINATION ${PYTHON_SITE_PACKAGES}/adacpp
    )

    # Install the Python package files
    install(
        DIRECTORY ${CMAKE_SOURCE_DIR}/src/adacpp/
        DESTINATION ${PYTHON_SITE_PACKAGES}/adacpp
        FILES_MATCHING
        PATTERN "*.py"
    )
endif()
