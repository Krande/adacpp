# The test of the Python module, which no other program of this project uses. Included by src/render/CMakeLists.txt when
# it builds the module. ctest would count a skipped pytest as passed, so an adapter is required: without one it fails.

# The module as adacpp._render where the build left it, without the rest of the package, which needs OCCT.
file(
    GENERATE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/python/adacpp/__init__.py
    CONTENT "__path__.append(r'$<TARGET_FILE_DIR:_render>')\n"
)
add_test(
    NAME render_python
    COMMAND
        ${Python_EXECUTABLE} -m pytest --noconftest -p no:cacheprovider -rA
        ${CMAKE_CURRENT_LIST_DIR}/../py/test_render_threads.py
)
set_tests_properties(
    render_python
    PROPERTIES
        ENVIRONMENT
            "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}/python;ADACPP_TEST_REQUIRE_GPU=1"
)
