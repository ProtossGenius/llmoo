# ============================================================================
# Google Cloud TPU Backend (OpenXLA PJRT C API + StableHLO MLIR) CMake Module
#
# Include this file from CMakeLists.txt (either inside backend selection or at
# top/bottom of CMakeLists.txt). It idempotently:
#   1. Adds "TPU" to LLMOO_BACKEND cache STRINGS;
#   2. Configures LLMOO_BACKEND_SOURCES / LLMOO_BACKEND_MACRO for TPU;
#   3. Links ${CMAKE_DL_LIBS} (libdl on Linux) onto `llmoo`;
#   4. Registers `test_tpu_backend` when LLMOO_BUILD_TESTS and TPU are active.
# ============================================================================

include_guard(GLOBAL)

# 1. Register "TPU" in LLMOO_BACKEND dropdown strings
get_property(_llmoo_backend_strings CACHE LLMOO_BACKEND PROPERTY STRINGS)
if(NOT "TPU" IN_LIST _llmoo_backend_strings)
    list(APPEND _llmoo_backend_strings "TPU")
    set_property(CACHE LLMOO_BACKEND PROPERTY STRINGS ${_llmoo_backend_strings})
endif()

# 2. Configure sources & compile macro when LLMOO_BACKEND STREQUAL "TPU"
if(LLMOO_BACKEND STREQUAL "TPU")
    set(_llmoo_tpu_src "src/backend/tpu/tpu_backend.cpp")
    if(NOT _llmoo_tpu_src IN_LIST LLMOO_BACKEND_SOURCES)
        list(APPEND LLMOO_BACKEND_SOURCES "${_llmoo_tpu_src}")
    endif()
    set(LLMOO_BACKEND_MACRO LLMOO_BACKEND_TPU)

    function(_llmoo_configure_tpu_targets)
        if(TARGET llmoo)
            get_target_property(_llmoo_cur_srcs llmoo SOURCES)
            if(NOT "${_llmoo_tpu_src}" IN_LIST _llmoo_cur_srcs AND
               NOT "${CMAKE_CURRENT_SOURCE_DIR}/${_llmoo_tpu_src}" IN_LIST _llmoo_cur_srcs)
                target_sources(llmoo PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/${_llmoo_tpu_src}")
            endif()
            target_compile_definitions(llmoo PUBLIC LLMOO_BACKEND_TPU)
            target_link_libraries(llmoo PUBLIC ${CMAKE_DL_LIBS})
        endif()

        if(LLMOO_BUILD_TESTS AND COMMAND llmoo_add_gtest AND NOT TARGET test_tpu_backend)
            llmoo_add_gtest(test_tpu_backend tests/test_tpu_backend.cpp llmoo::llmoo)
            target_compile_definitions(test_tpu_backend PRIVATE LLMOO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
        endif()
    endfunction()

    if(TARGET llmoo)
        _llmoo_configure_tpu_targets()
    else()
        # Automatically wire link libraries & test target once CMakeLists.txt finishes defining them
        cmake_language(DEFER DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" CALL _llmoo_configure_tpu_targets)
    endif()
endif()
