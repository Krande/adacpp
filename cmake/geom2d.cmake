# adacpp_geom2d: the 2D polygon core (src/geom2d) as a small static library -- booleans, offsetting
# and simplification on Clipper2, the rest plain C++. It depends on Clipper2 and the standard library
# only, so its tests build without the rest of adacpp. Clipper2 is manifold's bundled copy
# (cmake/deps_manifold.cmake pins it), so include that first.
if(NOT TARGET Clipper2::Clipper2)
    message(
        FATAL_ERROR
        "geom2d.cmake needs the Clipper2::Clipper2 target: include cmake/deps_manifold.cmake first"
    )
endif()
add_library(
    adacpp_geom2d
    STATIC
    ${CMAKE_CURRENT_LIST_DIR}/../src/geom2d/geom2d.cpp
)
target_include_directories(
    adacpp_geom2d
    PUBLIC ${CMAKE_CURRENT_LIST_DIR}/../src/geom2d
)
target_link_libraries(adacpp_geom2d PUBLIC Clipper2::Clipper2)
target_compile_features(adacpp_geom2d PUBLIC cxx_std_20)
set_target_properties(adacpp_geom2d PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(EMSCRIPTEN)
    # Bad input throws std::invalid_argument: same EH model as everything it links into.
    target_compile_options(
        adacpp_geom2d
        PRIVATE -fwasm-exceptions -sSUPPORT_LONGJMP=wasm
    )
endif()
