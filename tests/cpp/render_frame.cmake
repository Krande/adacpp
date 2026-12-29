# What tests/cpp/render_frame.cpp needs: the recorder's calls on top of those of ADACPP_RENDER_WRAPPED_CALLS, the check
# that no call of the renderer goes unrecorded, and the tool itself; and the calls that test_render_scene.cpp counts. Included by src/render/CMakeLists.txt.

# Wrapped by wgpu_work.h, which counts the draws and the memory of the scenes the scene test times.
if(TARGET adacpp_render_scene_test)
    set(_wrap
        wgpuBufferRelease
        wgpuDeviceCreateBuffer
        wgpuDeviceCreateRenderPipeline
        wgpuDeviceCreateTexture
        wgpuRenderPassEncoderDraw
        wgpuRenderPassEncoderDrawIndexed
        wgpuRenderPassEncoderDrawIndirect
        wgpuRenderPassEncoderSetPipeline
        wgpuTextureRelease
    )
    list(TRANSFORM _wrap PREPEND "LINKER:--wrap=")
    target_link_options(adacpp_render_scene_test PRIVATE ${_wrap})
    target_compile_definitions(
        adacpp_render_scene_test
        PRIVATE ADACPP_TEST_WGPU_WORK
    )
endif()

# Wrapped by wgpu_frame_record.h alone.
set(ADACPP_RENDER_RECORDED_CALLS
    wgpuCommandEncoderFinish
    wgpuComputePassEncoderEnd
    wgpuDeviceCreateCommandEncoder
    wgpuRenderPassEncoderEnd
)

# The renderer's calls that are not recorded, and why.
set(ADACPP_RENDER_UNRECORDED_CALLS
    # Lets go of an object that was used up: a pass that ended, an encoder that finished, a submitted command buffer.
    wgpuCommandBufferRelease
    wgpuCommandEncoderRelease
    wgpuComputePassEncoderRelease
    wgpuRenderPassEncoderRelease
    # Ask for what is known already; nothing goes to the GPU.
    wgpuAdapterGetInfo
    wgpuAdapterGetLimits
    wgpuAdapterHasFeature
    wgpuAdapterInfoFreeMembers
    wgpuBufferGetSize
    wgpuDeviceGetQueue
    wgpuDeviceHasFeature
    # The CPU's own access to a buffer whose mapping (wgpuBufferMapAsync, recorded) is done.
    wgpuBufferGetConstMappedRange
    wgpuBufferUnmap
    # The device's coming and going, and waiting for it: the host's (native_device.cpp), outside any frame.
    wgpuAdapterRelease
    wgpuCreateInstance
    wgpuDeviceAddRef
    wgpuDevicePoll
    wgpuDeviceRelease
    wgpuInstanceProcessEvents
    wgpuInstanceRelease
    wgpuInstanceRequestAdapter
    wgpuQuerySetRelease
    wgpuQueueRelease
)

add_test(
    NAME render_calls_recorded
    COMMAND
        ${CMAKE_COMMAND} -DNM=${CMAKE_NM}
        "-DLIBRARIES=$<TARGET_FILE:adacpp_render_core>,$<TARGET_FILE:adacpp_render_headless>"
        "-DRECORDED=$<JOIN:${ADACPP_RENDER_WRAPPED_CALLS};${ADACPP_RENDER_RECORDED_CALLS},$<COMMA>>"
        "-DUNRECORDED=$<JOIN:${ADACPP_RENDER_UNRECORDED_CALLS},$<COMMA>>" -P
        ${CMAKE_CURRENT_LIST_DIR}/check_render_calls.cmake
)

# The tool. It has the renderer compiled once more, as a library of its own: with debug info, which tells the functions
# a call came from, and without optimisation, which merges functions, so that some calls would seem to come from
# another one. What ships keeps its flags.
if(CMAKE_ADDR2LINE)
    # The names of WebGPU's enumerators, as functions: name_of(WGPUCompareFunction_Less) is "Less".
    file(
        STRINGS ${WEBGPU_INCLUDE_DIR}/webgpu.h
        _enumerators
        REGEX "^    WGPU[A-Za-z0-9]+_[A-Za-z0-9]+ = 0x"
    )
    set(_names "// Generated from webgpu.h by tests/cpp/render_frame.cmake.\n")
    set(_last "")
    foreach(_line IN LISTS _enumerators)
        string(REGEX MATCH "WGPU([A-Za-z0-9]+)_([A-Za-z0-9]+) =" _ "${_line}")
        set(_type ${CMAKE_MATCH_1})
        set(_name ${CMAKE_MATCH_2})
        if(NOT _type STREQUAL _last)
            if(_last)
                string(APPEND _names "    default: return \"?\";\n    }\n}\n")
            endif()
            string(
                APPEND _names
                "inline const char *name_of(WGPU${_type} v) {\n    switch (v) {\n"
            )
            set(_last ${_type})
        endif()
        if(NOT _name STREQUAL "Force32")
            string(
                APPEND _names
                "    case WGPU${_type}_${_name}: return \"${_name}\";\n"
            )
        endif()
    endforeach()
    string(APPEND _names "    default: return \"?\";\n    }\n}\n")
    file(
        CONFIGURE
        OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/wgpu_enum_names.h
        CONTENT "${_names}"
        @ONLY
    )

    add_library(adacpp_render_traced STATIC)
    foreach(_part adacpp_render_core adacpp_render_headless)
        get_target_property(_of ${_part} SOURCES)
        target_sources(adacpp_render_traced PRIVATE ${_of})
        get_target_property(_of ${_part} INCLUDE_DIRECTORIES)
        target_include_directories(adacpp_render_traced PUBLIC ${_of})
        get_target_property(_of ${_part} COMPILE_DEFINITIONS)
        if(_of)
            target_compile_definitions(adacpp_render_traced PRIVATE ${_of})
        endif()
        get_target_property(_of ${_part} LINK_LIBRARIES)
        if(_of)
            list(REMOVE_ITEM _of adacpp_render_core)
            target_link_libraries(adacpp_render_traced PRIVATE ${_of})
        endif()
    endforeach()
    target_compile_options(adacpp_render_traced PRIVATE -g -O0)
    add_executable(
        adacpp_render_frame
        ${CMAKE_CURRENT_LIST_DIR}/render_frame.cpp
    )
    target_compile_options(adacpp_render_frame PRIVATE -g)
    target_compile_definitions(
        adacpp_render_frame
        PRIVATE ADACPP_ADDR2LINE="${CMAKE_ADDR2LINE}"
    )
    target_include_directories(
        adacpp_render_frame
        PRIVATE ${CMAKE_CURRENT_BINARY_DIR}
    )
    set(_wrap ${ADACPP_RENDER_WRAPPED_CALLS} ${ADACPP_RENDER_RECORDED_CALLS})
    list(TRANSFORM _wrap PREPEND "LINKER:--wrap=")
    target_link_options(adacpp_render_frame PRIVATE ${_wrap})
    target_link_libraries(
        adacpp_render_frame
        PRIVATE adacpp_render_traced dl pthread m
    )
    set_target_properties(
        adacpp_render_frame
        PROPERTIES BUILD_RPATH "$ENV{CONDA_PREFIX}/lib"
    )

    # Pages like those under docs/explain can be made of the frames as they are now.
    find_package(Python3 3.11 COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(
            NAME render_frame_pages
            COMMAND
                ${Python3_EXECUTABLE} ${ADACPP_ROOT}/tools/render_frame/pages.py
                check $<TARGET_FILE:adacpp_render_frame>
        )
        set_tests_properties(render_frame_pages PROPERTIES SKIP_RETURN_CODE 77)
        add_test(
            NAME render_frame_recordings
            COMMAND
                ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_LIST_DIR}/check_recordings.py
                $<TARGET_FILE:adacpp_render_frame>
        )
        set_tests_properties(
            render_frame_recordings
            PROPERTIES SKIP_RETURN_CODE 77
        )
    endif()
endif()
