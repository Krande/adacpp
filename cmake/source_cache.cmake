# One copy of a dependency's git repository for all build folders, when SOURCE_CACHE_DIR (an environment variable) names a folder for it.
#
# FetchContent clones each git dependency again for every build folder, and its shallow clone still takes the tip of every branch.
# With several build folders that is the same download many times. adacpp_reuse_source() keeps one bare repository in the cache folder and lets git
# read from it instead of the URL, for the git commands of this configure run only. Each build folder still gets its own checkout, so patches and
# parallel builds don't meet. Without the variable, or when anything here fails, everything is fetched as before.
include_guard(GLOBAL)

# adacpp_reuse_source(<url> <version> [TAG <tag>])
#   url:     exactly as the dependency's GIT_REPOSITORY has it.
#   version: part of the copy's name. It has to change whenever the wanted commit does, since a copy is never updated.
#   TAG:     keep only this tag, not the whole history.
function(adacpp_reuse_source url version)
    cmake_parse_arguments(PARSE_ARGV 2 arg "" "TAG" "")
    set(dir "$ENV{SOURCE_CACHE_DIR}")
    if(NOT IS_ABSOLUTE "${dir}")
        return()
    endif()
    find_package(Git QUIET)
    if(NOT GIT_EXECUTABLE)
        return()
    endif()
    get_filename_component(name "${url}" NAME_WE)
    file(TO_CMAKE_PATH "${dir}" dir)
    set(copy "${dir}/${name}-${version}.git")
    if(NOT EXISTS "${copy}/HEAD")
        # not file(MAKE_DIRECTORY): that ends the configure run when it can't
        execute_process(
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${dir}"
            RESULT_VARIABLE failed
            OUTPUT_QUIET
            ERROR_QUIET
        )
        if(failed)
            return()
        endif()
        file(
            LOCK "${copy}.lock"
            GUARD FUNCTION
            TIMEOUT 600
            RESULT_VARIABLE locked
        )
        if(NOT locked EQUAL 0)
            return()
        endif()
    endif()
    if(NOT EXISTS "${copy}/HEAD") # another configure run may have made it meanwhile
        set(only)
        if(arg_TAG)
            set(only --depth 1 --branch "${arg_TAG}")
        endif()
        file(REMOVE_RECURSE "${copy}.part")
        execute_process(
            COMMAND
                "${GIT_EXECUTABLE}" -c advice.detachedHead=false clone --quiet
                --bare ${only} "${url}" "${copy}.part"
            RESULT_VARIABLE failed
            ERROR_VARIABLE why
        )
        if(failed)
            file(REMOVE_RECURSE "${copy}.part")
            message(STATUS "source cache: ${name} is fetched as usual (${why})")
            return()
        endif()
        file(RENAME "${copy}.part" "${copy}")
    endif()
    # git reads its settings from numbered variables: add one to those that are there.
    set(n "$ENV{GIT_CONFIG_COUNT}")
    if(NOT n MATCHES "^[0-9]+$")
        set(n 0)
    endif()
    set(ENV{GIT_CONFIG_KEY_${n}} "url.file://${copy}.insteadOf")
    set(ENV{GIT_CONFIG_VALUE_${n}} "${url}")
    math(EXPR n "${n} + 1")
    set(ENV{GIT_CONFIG_COUNT} "${n}")
    message(STATUS "source cache: ${name} from ${copy}")
endfunction()
