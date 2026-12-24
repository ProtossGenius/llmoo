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

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(LLMOO_BACKEND "WGPU" CACHE STRING "llmoo compute backend: WGPU | MLX | CUDA | ROCM | CPU | TPU")
set_property(CACHE LLMOO_BACKEND PROPERTY STRINGS "WGPU" "MLX" "CUDA" "ROCM" "CPU" "TPU")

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

# ----------------------------------------------------------------------------
# 1. 后端依赖配置
# ----------------------------------------------------------------------------
set(LLMOO_BACKEND_SOURCES "")
set(LLMOO_BACKEND_MACRO "")

include(cmake/tpu_backend.cmake)

if(LLMOO_BACKEND STREQUAL "MLX")
    if(LLMOO_MLX_USE_SUBMODULE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/mlx/CMakeLists.txt")
        set(MLX_BUILD_TESTS           OFF CACHE BOOL "" FORCE)
        set(MLX_BUILD_EXAMPLES        OFF CACHE BOOL "" FORCE)
        set(MLX_BUILD_BENCHMARKS      OFF CACHE BOOL "" FORCE)
        set(MLX_BUILD_PYTHON_BINDINGS OFF CACHE BOOL "" FORCE)
        set(MLX_BUILD_GGUF            ON  CACHE BOOL "" FORCE)
        set(MLX_BUILD_SAFETENSORS     ON  CACHE BOOL "" FORCE)
        add_subdirectory(third_party/mlx)
        set(LLMOO_MLX_TARGET mlx)
    else()
        find_package(MLX REQUIRED)
        set(LLMOO_MLX_TARGET "")
    endif()
    list(APPEND LLMOO_BACKEND_SOURCES src/backend/mlx/mlx_backend.cpp)
    set(LLMOO_BACKEND_MACRO LLMOO_BACKEND_MLX)
elseif(LLMOO_BACKEND STREQUAL "CUDA")
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
        set(CMAKE_CUDA_ARCHITECTURES "native" CACHE STRING "CUDA target architectures")
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    list(APPEND LLMOO_BACKEND_SOURCES src/backend/cuda/cuda_backend.cu)
    set(LLMOO_BACKEND_MACRO LLMOO_BACKEND_CUDA)
elseif(LLMOO_BACKEND STREQUAL "ROCM")
    if(NOT DEFINED CMAKE_HIP_COMPILER OR CMAKE_HIP_COMPILER STREQUAL "")
        find_program(_LLMOO_HIP_CLANG NAMES clang++ PATHS /usr/lib/llvm-21/bin /opt/rocm/llvm/bin)
        if(_LLMOO_HIP_CLANG)
            set(CMAKE_HIP_COMPILER "${_LLMOO_HIP_CLANG}" CACHE FILEPATH "HIP compiler")
        endif()
    endif()
    if(NOT DEFINED CMAKE_HIP_ARCHITECTURES OR CMAKE_HIP_ARCHITECTURES STREQUAL "")
        set(CMAKE_HIP_ARCHITECTURES "gfx1100" CACHE STRING "HIP target architectures")
    endif()
    enable_language(HIP)
    find_package(hip REQUIRED)
    find_package(hipblas REQUIRED)
    set(CMAKE_HIP_STANDARD 17)
    set(CMAKE_HIP_STANDARD_REQUIRED ON)
    list(APPEND LLMOO_BACKEND_SOURCES src/backend/rocm/rocm_backend.hip)
    set(LLMOO_BACKEND_MACRO LLMOO_BACKEND_ROCM)
elseif(LLMOO_BACKEND STREQUAL "CPU")
    # src/backend/cpu/cpu_backend.cpp is unconditionally compiled into `llmoo` so create_cpu_backend()
    # is always available alongside GPU backends; LLMOO_BACKEND_CPU also enables CPU create_backend().
    set(LLMOO_BACKEND_MACRO LLMOO_BACKEND_CPU)
elseif(LLMOO_BACKEND STREQUAL "TPU")
    # Configured via cmake/tpu_backend.cmake (PJRT C API + StableHLO MLIR)
elseif(LLMOO_BACKEND STREQUAL "WGPU")
    if(EMSCRIPTEN)
        list(APPEND LLMOO_BACKEND_SOURCES
            src/backend/wgpu/wgpu_hal_wasm.cpp
            src/backend/wgpu/wgpu_backend.cpp
        )
    else()
        find_path(WGPU_NATIVE_INCLUDE_DIR
            NAMES webgpu.h webgpu/webgpu.h
            HINTS ENV WGPU_NATIVE_ROOT
            PATH_SUFFIXES include
            PATHS /opt/homebrew/include /usr/local/include /usr/include
        )
        find_library(WGPU_NATIVE_LIBRARY
            NAMES wgpu_native
            HINTS ENV WGPU_NATIVE_ROOT
            PATH_SUFFIXES lib
            PATHS /opt/homebrew/lib /usr/local/lib /usr/lib
        )
        if(NOT WGPU_NATIVE_INCLUDE_DIR OR NOT WGPU_NATIVE_LIBRARY)
            message(FATAL_ERROR "wgpu-native not found (include='${WGPU_NATIVE_INCLUDE_DIR}', lib='${WGPU_NATIVE_LIBRARY}'). Install via 'brew install wgpu-native' or set WGPU_NATIVE_ROOT.")
        endif()
        list(APPEND LLMOO_BACKEND_SOURCES
            src/backend/wgpu/wgpu_hal_native.cpp
            src/backend/wgpu/wgpu_backend.cpp
        )
    endif()
    set(LLMOO_BACKEND_MACRO LLMOO_BACKEND_WGPU)
else()
    message(FATAL_ERROR "Unsupported LLMOO_BACKEND='${LLMOO_BACKEND}'. Choose WGPU, MLX, CUDA, ROCM, CPU, or TPU.")
endif()

# ----------------------------------------------------------------------------
# 1b. 独立 `.oom` 强类型 DSL 编译器前端库（可被 llmoo 核心库与 oom-lsp 共享）
# ----------------------------------------------------------------------------
add_library(llmoo_oom STATIC
    src/io/model_io.cpp
    src/oom/lexer.cpp
    src/oom/parser.cpp
    src/oom/typechecker.cpp
    src/oom/compiler.cpp
    src/oom/lsp_session.cpp
)
add_library(llmoo::oom ALIAS llmoo_oom)
target_include_directories(llmoo_oom
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_compile_features(llmoo_oom PUBLIC cxx_std_20)
target_link_libraries(llmoo_oom PUBLIC nlohmann_json::nlohmann_json)

# 独立强类型 .oom 语言服务器（不依赖任何计算后端，支持 macOS/Linux 跨平台编译发布）
add_executable(oom-lsp tools/oom_lsp/oom_lsp.cpp)
target_link_libraries(oom-lsp PRIVATE llmoo::oom nlohmann_json::nlohmann_json)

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
# 2. 核心库 llmoo（现代 CMake target + 别名 llmoo::llmoo）
# ----------------------------------------------------------------------------
add_library(llmoo STATIC
    src/core/roofline.cpp
    src/ir/pass.cpp
    src/ir/shared_prefix.cpp
    src/model/tokenizer.cpp
    src/model/model.cpp
    src/media/audio_dsp.cpp
    src/media/image_io.cpp
    src/server/chat_template.cpp
    src/data/mnist_dataset.cpp
    src/data/dataset_registry.cpp
    src/backend/cpu/cpu_backend.cpp
    "${LLMOO_EMBEDDED_OOM_CPP}"
    ${LLMOO_BACKEND_SOURCES}
)
add_library(llmoo::llmoo ALIAS llmoo)

target_include_directories(llmoo
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_compile_features(llmoo PUBLIC cxx_std_20)
target_compile_definitions(llmoo PUBLIC ${LLMOO_BACKEND_MACRO})
target_link_libraries(llmoo PUBLIC llmoo::oom nlohmann_json::nlohmann_json)

if(LLMOO_BACKEND STREQUAL "MLX")
    if(LLMOO_MLX_TARGET)
        target_link_libraries(llmoo PUBLIC ${LLMOO_MLX_TARGET})
    else()
        target_include_directories(llmoo PRIVATE ${MLX_INCLUDE_DIRS})
        target_link_libraries(llmoo PUBLIC ${MLX_LIBRARIES})
    endif()
elseif(LLMOO_BACKEND STREQUAL "CUDA")
    target_link_libraries(llmoo PUBLIC CUDA::cudart CUDA::cublas)
    target_compile_options(llmoo PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -O3>)
elseif(LLMOO_BACKEND STREQUAL "ROCM")
    target_link_libraries(llmoo PUBLIC hip::host roc::hipblas)
    target_compile_options(llmoo PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-O3 -ffast-math>)
elseif(LLMOO_BACKEND STREQUAL "WGPU")
    if(NOT EMSCRIPTEN)
        target_include_directories(llmoo PRIVATE "${WGPU_NATIVE_INCLUDE_DIR}")
        target_link_libraries(llmoo PUBLIC "${WGPU_NATIVE_LIBRARY}")
        if(APPLE)
            target_link_libraries(llmoo PUBLIC
                "-framework Metal"
                "-framework QuartzCore"
                "-framework Foundation"
            )
        endif()
    endif()
endif()

# ----------------------------------------------------------------------------
# 3. 应用程序与基准工具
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
# 3a. 结构化代码编辑引擎与独立交互客户端（llmoo_edit / llmoo_edit_client）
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
# 3b. OpenAI 兼容 HTTP API 服务（复用 third_party/cpp-httplib）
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
# 4. 单元测试（GoogleTest + CTest）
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
        gtest_discover_tests(${target})
    endfunction()

    llmoo_add_gtest(test_ir_pass     tests/test_ir_pass.cpp     llmoo::llmoo)
    llmoo_add_gtest(test_optimize_moe_and_paged tests/test_optimize_moe_and_paged.cpp llmoo::llmoo)
    target_compile_definitions(test_optimize_moe_and_paged PRIVATE LLMOO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    llmoo_add_gtest(test_ir_custom_blocks tests/test_ir_custom_blocks.cpp llmoo::llmoo)
    target_compile_definitions(test_ir_custom_blocks PRIVATE LLMOO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    llmoo_add_gtest(test_oom_dsl     tests/test_oom_dsl.cpp     llmoo::llmoo)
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
    if(LLMOO_BACKEND STREQUAL "WGPU")
        llmoo_add_gtest(test_wgpu_backend tests/test_wgpu_backend.cpp llmoo::llmoo)
        llmoo_add_gtest(test_wgpu_gemma3_mobile tests/test_wgpu_gemma3_mobile.cpp llmoo::llmoo)
    endif()
    if(TARGET llmoo_http)
        llmoo_add_gtest(test_multimodal_and_http tests/test_multimodal_and_http.cpp llmoo_http)
    endif()
    llmoo_add_gtest(test_edit_agent  tests/test_edit_agent.cpp  llmoo_edit)
endif()

include(cmake/server_and_cli.cmake)
