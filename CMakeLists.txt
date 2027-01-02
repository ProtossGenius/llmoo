cmake_minimum_required(VERSION 3.20)

# 与 third_party/mlx 对齐 macOS 部署目标版本，消除静态库链接版本差异警告
if(APPLE AND NOT CMAKE_OSX_DEPLOYMENT_TARGET)
    execute_process(
        COMMAND sw_vers -productVersion
        OUTPUT_VARIABLE _LLMOO_MACOS_VER
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(_LLMOO_MACOS_VER)
        set(CMAKE_OSX_DEPLOYMENT_TARGET "${_LLMOO_MACOS_VER}" CACHE STRING "macOS deployment target")
    endif()
endif()

project(llmoo VERSION 0.1.0 LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT EMSCRIPTEN)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

# Native builds compile a backend-independent core + auto-detected dynamic plugins (.dylib/.so).
# Setting legacy -DLLMOO_BACKEND=CPU|MLX|WGPU|CUDA|ROCM|TPU still works: it ensures that plugin is
# built and sets it as the default runtime preference when $LLMOO_BACKEND is unset.
if(EMSCRIPTEN)
    set(LLMOO_BACKEND "WGPU" CACHE STRING "llmoo compute backend: WGPU | CPU")
else()
    set(LLMOO_BACKEND "AUTO" CACHE STRING "llmoo compute backend preference: AUTO | MLX | CUDA | ROCM | TPU | WGPU | CPU")
endif()
set_property(CACHE LLMOO_BACKEND PROPERTY STRINGS "AUTO" "WGPU" "MLX" "CUDA" "ROCM" "CPU" "TPU")

option(LLMOO_BUILD_APPS        "Build llmoo CLI tools, benchmarks, and MNIST trainer" ON)
option(LLMOO_BUILD_SERVER      "Build llmoo OpenAI-compatible HTTP server (via third_party/cpp-httplib)" ON)
option(LLMOO_BUILD_TESTS       "Build llmoo unit tests" ON)
option(LLMOO_MLX_USE_SUBMODULE "Build latest MLX from third_party/mlx submodule instead of system MLX" ON)

find_package(Threads REQUIRED)

# JSON 库（nlohmann/json：供动态 ModelConfig 与超参数解析使用）
find_package(nlohmann_json 3.11 QUIET)
if(NOT nlohmann_json_FOUND)
    include(FetchContent)
    set(JSON_BuildTests OFF CACHE INTERNAL "")
    set(JSON_Install    OFF CACHE INTERNAL "")
    FetchContent_Declare(
        nlohmann_json
        URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(nlohmann_json)
endif()

# 构建期将 arch/**/*.oom 脚本自动嵌入为默认零外部依赖注册表（含可 import 的子图模块，运行期仍支持 --oom / model.oom 热覆盖）
find_package(Python3 COMPONENTS Interpreter REQUIRED)
file(GLOB_RECURSE LLMOO_OOM_ARCH_FILES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/arch/*.oom")
set(LLMOO_EMBEDDED_OOM_CPP "${CMAKE_CURRENT_BINARY_DIR}/generated/embedded_oom.cpp")
add_custom_command(
    OUTPUT "${LLMOO_EMBEDDED_OOM_CPP}"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_oom.py"
            --root "${CMAKE_CURRENT_SOURCE_DIR}/arch"
            "${LLMOO_EMBEDDED_OOM_CPP}" ${LLMOO_OOM_ARCH_FILES}
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_oom.py" ${LLMOO_OOM_ARCH_FILES}
    COMMENT "Embedding built-in .oom architecture scripts"
)

# ----------------------------------------------------------------------------
# 1. 独立 `.oom` 强类型 DSL 编译器前端库（可被 llmoo 核心库、动态后端插件与 oom-lsp 共享）
# ----------------------------------------------------------------------------
add_library(llmoo_oom STATIC
    src/io/model_io.cpp
    src/oom/lexer.cpp
    src/oom/parser.cpp
    src/oom/typechecker.cpp
    src/oom/compiler.cpp
    src/oom/lsp_session.cpp
    "${LLMOO_EMBEDDED_OOM_CPP}"
)
add_library(llmoo::oom ALIAS llmoo_oom)
target_include_directories(llmoo_oom
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_compile_features(llmoo_oom PUBLIC cxx_std_20)
target_link_libraries(llmoo_oom PUBLIC nlohmann_json::nlohmann_json Threads::Threads)
if(APPLE AND NOT EMSCRIPTEN)
    target_compile_definitions(llmoo_oom PRIVATE ACCELERATE_NEW_LAPACK)
    target_link_libraries(llmoo_oom PRIVATE "-framework Accelerate")
endif()

# 独立强类型 .oom 语言服务器（不依赖任何计算后端，支持 macOS/Linux 跨平台编译发布）
add_executable(oom-lsp tools/oom_lsp/oom_lsp.cpp)
target_link_libraries(oom-lsp PRIVATE llmoo::oom nlohmann_json::nlohmann_json)

# ----------------------------------------------------------------------------
# 2. 动态后端插件（原生构建）vs 静态后端（EMSCRIPTEN WASM）
# ----------------------------------------------------------------------------
set(LLMOO_CORE_BACKEND_SOURCES "")
set(LLMOO_CORE_BACKEND_MACROS "")

if(EMSCRIPTEN)
    # Keep EMSCRIPTEN static WGPU + CPU path 100% intact with zero overhead
    list(APPEND LLMOO_CORE_BACKEND_SOURCES
        src/backend/cpu/cpu_backend.cpp
        src/backend/plugin_loader.cpp
    )
    if(LLMOO_BACKEND STREQUAL "CPU")
        list(APPEND LLMOO_CORE_BACKEND_MACROS LLMOO_BACKEND_CPU)
    else()
        list(APPEND LLMOO_CORE_BACKEND_SOURCES
            src/backend/wgpu/wgpu_hal_wasm.cpp
            src/backend/wgpu/wgpu_backend.cpp
        )
        list(APPEND LLMOO_CORE_BACKEND_MACROS LLMOO_BACKEND_WGPU)
    endif()
else()
    # Native builds: llmoo core is 100% backend-independent (dlopen C99 plugins only!)
    string(TOUPPER "${LLMOO_BACKEND}" _LLMOO_BACKEND_UPPER)
    if(NOT _LLMOO_BACKEND_UPPER MATCHES "^(AUTO|WGPU|MLX|CUDA|ROCM|CPU|TPU)$")
        message(FATAL_ERROR "Unsupported LLMOO_BACKEND='${LLMOO_BACKEND}'. Choose AUTO, WGPU, MLX, CUDA, ROCM, CPU, or TPU.")
    endif()
    set(LLMOO_BACKEND "${_LLMOO_BACKEND_UPPER}")

    list(APPEND LLMOO_CORE_BACKEND_SOURCES src/backend/plugin_loader.cpp)
    if(NOT LLMOO_BACKEND STREQUAL "AUTO")
        string(TOLOWER "${LLMOO_BACKEND}" _LLMOO_DEFAULT_BACKEND_LOWER)
        set_source_files_properties(src/backend/plugin_loader.cpp PROPERTIES
            COMPILE_DEFINITIONS "LLMOO_DEFAULT_BACKEND=\"${_LLMOO_DEFAULT_BACKEND_LOWER}\""
        )
    endif()

    include(cmake/backend_plugins.cmake)
endif()

# ----------------------------------------------------------------------------
# 3. 核心库 llmoo（现代 CMake target + 别名 llmoo::llmoo；原生构建完全与后端解耦）
# ----------------------------------------------------------------------------
add_library(llmoo STATIC
    src/core/roofline.cpp
    src/ir/pass.cpp
    src/ir/shared_prefix.cpp
    src/ir/hw_prober.cpp
    src/ir/aot_artifact.cpp
    src/ir/dp_compiler.cpp
    src/ir/kernel_tuner.cpp
    src/model/tokenizer.cpp
    src/model/model.cpp
    src/model/compiled_runner.cpp
    src/model/oom_pipeline_runner.cpp
    src/model/video_pipeline.cpp
    src/model/ltx25_pipeline.cpp
    src/model/minimax_h3_pipeline.cpp
    src/opt/stress_workload.cpp
    src/opt/hot_optimizer.cpp
    src/opt/mcp_opt_server.cpp
    src/media/audio_dsp.cpp
    src/media/codec_registry.cpp
    src/media/image_io.cpp
    src/media/outetts_pipeline.cpp
    src/media/video_io.cpp
    src/server/chat_template.cpp
    src/data/mnist_dataset.cpp
    src/data/dataset_registry.cpp
    ${LLMOO_CORE_BACKEND_SOURCES}
)
set_source_files_properties(src/opt/stress_workload.cpp src/media/codec_registry.cpp PROPERTIES
    COMPILE_DEFINITIONS "LLMOO_SOURCE_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}\""
)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND NOT MSVC AND NOT EMSCRIPTEN)
    set_source_files_properties(
        src/media/codec_registry.cpp
        src/media/outetts_pipeline.cpp
        src/model/video_pipeline.cpp
        src/model/compiled_runner.cpp
        PROPERTIES COMPILE_OPTIONS "-O3;-march=native"
    )
endif()
add_library(llmoo::llmoo ALIAS llmoo)

target_include_directories(llmoo
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_compile_features(llmoo PUBLIC cxx_std_20)
if(LLMOO_CORE_BACKEND_MACROS)
    target_compile_definitions(llmoo PUBLIC ${LLMOO_CORE_BACKEND_MACROS})
endif()
target_link_libraries(llmoo PUBLIC llmoo::oom nlohmann_json::nlohmann_json)

if(NOT EMSCRIPTEN)
    target_link_libraries(llmoo PUBLIC ${CMAKE_DL_LIBS})
    if(TARGET llmoo_backend_plugins)
        add_dependencies(llmoo llmoo_backend_plugins)
    endif()
endif()

# ----------------------------------------------------------------------------
# 4. 应用程序与基准工具（单套统一二进制，运行时自动/按需加载后端插件）
# ----------------------------------------------------------------------------
if(LLMOO_BUILD_APPS)
    add_executable(bench_llmoo apps/bench_llmoo.cpp)
    target_link_libraries(bench_llmoo PRIVATE llmoo::llmoo)

    add_executable(train_mnist apps/train_mnist.cpp)
    target_link_libraries(train_mnist PRIVATE llmoo::llmoo)

    add_executable(verify_qwen apps/verify_qwen.cpp)
    target_link_libraries(verify_qwen PRIVATE llmoo::llmoo)

    add_executable(llmoo_shared_prefix apps/llmoo_shared_prefix.cpp)
    target_link_libraries(llmoo_shared_prefix PRIVATE llmoo::llmoo)
endif()

# ----------------------------------------------------------------------------
# 4a. 结构化代码编辑引擎与独立交互客户端（llmoo_edit / llmoo_edit_client）
# ----------------------------------------------------------------------------
add_library(llmoo_edit STATIC
    src/edit/protocol.cpp
    src/edit/task_tree.cpp
    src/edit/context_manager.cpp
    src/edit/workspace_executor.cpp
    src/edit/constrained_decoder.cpp
)
target_include_directories(llmoo_edit
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_link_libraries(llmoo_edit PUBLIC llmoo::llmoo)

if(LLMOO_BUILD_APPS)
    add_executable(llmoo_edit_client apps/llmoo_edit_client.cpp)
    target_link_libraries(llmoo_edit_client PRIVATE llmoo_edit)
endif()

# ----------------------------------------------------------------------------
# 4b. OpenAI 兼容 HTTP API 服务（复用 third_party/cpp-httplib）
# ----------------------------------------------------------------------------
if(LLMOO_BUILD_SERVER AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/cpp-httplib/httplib.h")
    add_library(llmoo_http STATIC src/server/openai_api.cpp)
    target_include_directories(llmoo_http
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/third_party/cpp-httplib>
    )
    target_link_libraries(llmoo_http PUBLIC llmoo::llmoo Threads::Threads)

    add_executable(llmoo_server apps/llmoo_server.cpp)
    target_link_libraries(llmoo_server PRIVATE llmoo_http)

    add_executable(llmoo_shared_prefix_server apps/llmoo_shared_prefix_server.cpp)
    target_link_libraries(llmoo_shared_prefix_server PRIVATE llmoo_http)
endif()

# ----------------------------------------------------------------------------
# 5. 单元测试（GoogleTest + CTest）
# ----------------------------------------------------------------------------
if(LLMOO_BUILD_TESTS)
    enable_testing()

    find_package(GTest QUIET CONFIG NO_SYSTEM_ENVIRONMENT_PATH)
    if(NOT GTest_FOUND)
        include(FetchContent)
        set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
        set(BUILD_GMOCK   OFF CACHE BOOL "" FORCE)
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        FetchContent_Declare(
            googletest
            URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
            DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        )
        FetchContent_MakeAvailable(googletest)
    endif()

    include(GoogleTest)

    function(llmoo_add_gtest target src)
        add_executable(${target} ${src})
        if(DEFINED googletest_SOURCE_DIR)
            target_include_directories(${target} BEFORE PRIVATE "${googletest_SOURCE_DIR}/googletest/include")
        endif()
        target_link_libraries(${target} PRIVATE GTest::gtest_main ${ARGN})
        gtest_discover_tests(${target} DISCOVERY_TIMEOUT 30)
    endfunction()

    llmoo_add_gtest(test_ir_pass     tests/test_ir_pass.cpp     llmoo::llmoo)
    llmoo_add_gtest(test_kernel_select tests/test_kernel_select.cpp llmoo::llmoo)
    llmoo_add_gtest(test_optimize_moe_and_paged tests/test_optimize_moe_and_paged.cpp llmoo::llmoo)
    target_compile_definitions(test_optimize_moe_and_paged PRIVATE LLMOO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    llmoo_add_gtest(test_ir_custom_blocks tests/test_ir_custom_blocks.cpp llmoo::llmoo)
    target_compile_definitions(test_ir_custom_blocks PRIVATE LLMOO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    llmoo_add_gtest(test_oom_dsl     tests/test_oom_dsl.cpp     llmoo::llmoo)
    target_compile_definitions(test_oom_dsl PRIVATE LLMOO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    llmoo_add_gtest(test_oom_train_and_diags tests/test_oom_train_and_diags.cpp llmoo::llmoo)
    llmoo_add_gtest(test_oom_lsp     tests/test_oom_lsp.cpp     nlohmann_json::nlohmann_json)
    target_compile_definitions(test_oom_lsp PRIVATE OOM_LSP_BIN_PATH="$<TARGET_FILE:oom-lsp>")
    add_dependencies(test_oom_lsp oom-lsp)
    llmoo_add_gtest(test_oom_lsp_and_use tests/test_oom_lsp_and_use.cpp llmoo::llmoo)
    target_compile_definitions(test_oom_lsp_and_use PRIVATE LLMOO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    llmoo_add_gtest(test_training    tests/test_training.cpp    llmoo::llmoo)
    llmoo_add_gtest(test_cpu_autodiff_and_multiscale tests/test_cpu_autodiff_and_multiscale.cpp llmoo::llmoo)
    target_compile_definitions(test_cpu_autodiff_and_multiscale PRIVATE LLMOO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    llmoo_add_gtest(test_model_io_formats tests/test_model_io_formats.cpp llmoo::llmoo)
    target_compile_definitions(test_model_io_formats PRIVATE LLMOO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    llmoo_add_gtest(test_wgpu_mnist_and_formats tests/test_wgpu_mnist_and_formats.cpp llmoo::llmoo)
    target_compile_definitions(test_wgpu_mnist_and_formats PRIVATE LLMOO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    llmoo_add_gtest(test_regressions tests/test_regressions.cpp llmoo::llmoo)
    llmoo_add_gtest(test_mlx_all_models tests/test_mlx_all_models.cpp llmoo::llmoo)
    target_compile_definitions(test_mlx_all_models PRIVATE LLMOO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    if(LLMOO_PLUGIN_MLX_ENABLED AND (LLMOO_BACKEND STREQUAL "MLX" OR LLMOO_BACKEND STREQUAL "AUTO"))
        target_compile_definitions(test_mlx_all_models PRIVATE LLMOO_BACKEND_MLX)
    endif()

    if(NOT EMSCRIPTEN)
        llmoo_add_gtest(test_backend_plugins tests/test_backend_plugins.cpp llmoo::llmoo)
        target_compile_definitions(test_backend_plugins PRIVATE
            LLMOO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
            LLMOO_BINARY_DIR="${CMAKE_BINARY_DIR}"
        )

        add_library(llmoo_codec_custom_test SHARED tests/codec_plugin_custom_test.cpp)
        target_include_directories(llmoo_codec_custom_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
        target_compile_features(llmoo_codec_custom_test PRIVATE cxx_std_20)
        set_target_properties(llmoo_codec_custom_test PROPERTIES
            CXX_VISIBILITY_PRESET hidden
            VISIBILITY_INLINES_HIDDEN ON
        )

        llmoo_add_gtest(test_codec_plugins tests/test_codec_plugins.cpp llmoo::llmoo)
        target_compile_definitions(test_codec_plugins PRIVATE
            LLMOO_CODEC_CUSTOM_TEST_PATH="$<TARGET_FILE:llmoo_codec_custom_test>"
        )
        add_dependencies(test_codec_plugins llmoo_codec_custom_test)
        llmoo_add_gtest(test_oom_executable_pipeline tests/test_oom_executable_pipeline.cpp llmoo::llmoo)
        target_compile_definitions(test_oom_executable_pipeline PRIVATE
            LLMOO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
            LLMOO_CODEC_CUSTOM_TEST_PATH="$<TARGET_FILE:llmoo_codec_custom_test>"
        )
        add_dependencies(test_oom_executable_pipeline llmoo_codec_custom_test)
        llmoo_add_gtest(test_oom_op_composition_calibration tests/test_oom_op_composition_calibration.cpp llmoo::llmoo)
        target_compile_definitions(test_oom_op_composition_calibration PRIVATE
            LLMOO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
        )
        llmoo_add_gtest(test_cpu_thread_pool tests/test_cpu_thread_pool.cpp llmoo::llmoo)
        llmoo_add_gtest(test_aot_dp_and_heterogeneous tests/test_aot_dp_and_heterogeneous.cpp llmoo::llmoo)
        target_compile_definitions(test_aot_dp_and_heterogeneous PRIVATE
            LLMOO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
        )
    endif()

    if(LLMOO_PLUGIN_WGPU_ENABLED)
        add_library(llmoo_wgpu_test_support STATIC
            src/backend/wgpu/wgpu_hal_native.cpp
            src/backend/wgpu/wgpu_backend.cpp
        )
        target_include_directories(llmoo_wgpu_test_support PUBLIC
            "${CMAKE_CURRENT_SOURCE_DIR}/include"
            "${WGPU_NATIVE_INCLUDE_DIR}"
        )
        target_link_libraries(llmoo_wgpu_test_support PUBLIC llmoo::oom "${WGPU_NATIVE_LIBRARY}")
        if(APPLE)
            target_link_libraries(llmoo_wgpu_test_support PUBLIC
                "-framework Metal"
                "-framework QuartzCore"
                "-framework Foundation"
            )
        endif()

        llmoo_add_gtest(test_wgpu_backend tests/test_wgpu_backend.cpp llmoo_wgpu_test_support llmoo::llmoo)
        llmoo_add_gtest(test_wgpu_gemma3_mobile tests/test_wgpu_gemma3_mobile.cpp llmoo_wgpu_test_support llmoo::llmoo)
    endif()

    if(TARGET llmoo_http)
        llmoo_add_gtest(test_multimodal_and_http tests/test_multimodal_and_http.cpp llmoo_http)
        llmoo_add_gtest(test_video_gen tests/test_video_gen.cpp llmoo_http)
        target_compile_definitions(test_video_gen PRIVATE
            LLMOO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
            LLMOO_HAS_HTTP_SERVER=1
        )
    else()
        llmoo_add_gtest(test_video_gen tests/test_video_gen.cpp llmoo::llmoo)
        target_compile_definitions(test_video_gen PRIVATE
            LLMOO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
        )
    endif()
    llmoo_add_gtest(test_edit_agent  tests/test_edit_agent.cpp  llmoo_edit)
    if(TARGET llmoo_http)
        llmoo_add_gtest(test_outetts_and_continuity tests/test_outetts_and_continuity.cpp llmoo_http)
        target_compile_definitions(test_outetts_and_continuity PRIVATE LLMOO_HAS_HTTP_SERVER=1)
    else()
        llmoo_add_gtest(test_outetts_and_continuity tests/test_outetts_and_continuity.cpp llmoo::llmoo)
    endif()
endif()

include(cmake/server_and_cli.cmake)

if(LLMOO_BUILD_TESTS AND NOT EMSCRIPTEN AND TARGET llmoo_http)
    llmoo_add_gtest(test_opt_modes_and_mcp tests/test_opt_modes_and_mcp.cpp llmoo_http)
    target_compile_definitions(test_opt_modes_and_mcp PRIVATE
        LLMOO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    )
    if(TARGET llmoo_cli)
        target_compile_definitions(test_opt_modes_and_mcp PRIVATE
            LLMOO_CLI_BIN_PATH="$<TARGET_FILE:llmoo_cli>"
        )
        add_dependencies(test_opt_modes_and_mcp llmoo_cli)
    endif()
endif()
