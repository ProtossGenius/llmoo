# ============================================================================
# cmake/server_and_cli.cmake
# Self-contained CMake integration for:
#   - Transparent llmoo_server auto-proxy client (src/server/remote_client.cpp)
#   - Multi-Model Pool + 15-min Idle TTL Cache (src/server/model_pool.cpp)
#   - Unified `llmoo` CLI executable (apps/llmoo_cli.cpp)
#   - Unit & integration test suite (tests/test_server_pool_and_cli.cpp)
# ============================================================================

if(NOT EMSCRIPTEN AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/cpp-httplib/httplib.h")
    if(TARGET llmoo)
        target_sources(llmoo PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/server/remote_client.cpp")
        target_include_directories(llmoo PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/cpp-httplib")
        target_compile_definitions(llmoo PUBLIC LLMOO_HAS_SERVER_POOL=1)
        target_link_libraries(llmoo PUBLIC Threads::Threads)
    endif()

    if(TARGET llmoo_http)
        target_sources(llmoo_http PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/server/model_pool.cpp")
    endif()

    if(LLMOO_BUILD_APPS)
        add_executable(llmoo_cli "${CMAKE_CURRENT_SOURCE_DIR}/apps/llmoo_cli.cpp")
        set_target_properties(llmoo_cli PROPERTIES OUTPUT_NAME "llmoo")
        target_include_directories(llmoo_cli PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/cpp-httplib")
        target_link_libraries(llmoo_cli PRIVATE llmoo::llmoo Threads::Threads)
    endif()

    if(LLMOO_BUILD_TESTS AND TARGET llmoo_http)
        llmoo_add_gtest(test_server_pool_and_cli
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_server_pool_and_cli.cpp"
            llmoo_http
        )
        target_compile_definitions(test_server_pool_and_cli PRIVATE
            LLMOO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
        )
        if(TARGET llmoo_cli)
            target_compile_definitions(test_server_pool_and_cli PRIVATE
                LLMOO_CLI_BIN_PATH="$<TARGET_FILE:llmoo_cli>"
            )
            add_dependencies(test_server_pool_and_cli llmoo_cli)
        endif()
        if(TARGET bench_llmoo)
            target_compile_definitions(test_server_pool_and_cli PRIVATE
                LLMOO_BENCH_BIN_PATH="$<TARGET_FILE:bench_llmoo>"
            )
            add_dependencies(test_server_pool_and_cli bench_llmoo)
        endif()

        llmoo_add_gtest(test_zero_cpp_video_service
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_zero_cpp_video_service.cpp"
            llmoo_http
        )
        target_include_directories(test_zero_cpp_video_service PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/third_party/cpp-httplib"
        )
        target_compile_definitions(test_zero_cpp_video_service PRIVATE
            LLMOO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
        )
    endif()
endif()
