# Fails when the renderer's libraries call a WebGPU function that is neither recorded nor on the list of those that
# need not be, or when that list names one they do not call (see render_frame.cmake). Comma-separated lists.
foreach(_list LIBRARIES RECORDED UNRECORDED)
    string(REPLACE "," ";" ${_list} "${${_list}}")
endforeach()

set(_called "")
foreach(_library IN LISTS LIBRARIES)
    execute_process(
        COMMAND ${NM} -u ${_library}
        OUTPUT_VARIABLE _symbols
        COMMAND_ERROR_IS_FATAL ANY
    )
    string(REGEX MATCHALL "wgpu[A-Z][A-Za-z0-9]*" _found "${_symbols}")
    list(APPEND _called ${_found})
endforeach()
list(REMOVE_DUPLICATES _called)
list(LENGTH _called _count)
if(_count EQUAL 0)
    message(FATAL_ERROR "no WebGPU call found in ${LIBRARIES}")
endif()

set(_unknown ${_called})
list(REMOVE_ITEM _unknown ${RECORDED} ${UNRECORDED})
set(_unused ${UNRECORDED})
list(REMOVE_ITEM _unused ${_called})
if(_unknown)
    message(
        SEND_ERROR
        "called, but neither recorded nor listed as not recorded: ${_unknown}"
    )
endif()
if(_unused)
    message(SEND_ERROR "listed as not recorded, but not called: ${_unused}")
endif()
message(STATUS "${_count} WebGPU functions called")
