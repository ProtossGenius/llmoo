# ============================================================================
# cmake/backend_plugins.cmake
#
# Auto-detects and builds dynamic backend plugins (.dylib on macOS, .so on Linux)
# placed directly in ${CMAKE_BINARY_DIR} alongside the unified llmoo binaries.
#
# Each plugin:
#   - Links ONLY llmoo::oom (+ its backend SDK), NEVER llmoo core (zero symbol
#     collision and zero circular dependency!).
#   - Compiles with hidden default symbol visibility so ONLY
#     `llmoo_backend_plugin_entry` is exported via C99 ABI v1.
# ============================================================================

include_guard(GLOBAL)

if(EMSCRIPTEN)
    return()
endif()

include(CheckLanguage)

set(LLMOO_PLUGIN_CPU  "ON"   CACHE STRING "Build CPU dynamic backend plugin (ON|OFF)")
set(LLMOO_PLUGIN_MLX  "AUTO" CACHE STRING "Build MLX dynamic backend plugin (AUTO|ON|OFF)")
set(LLMOO_PLUGIN_WGPU "AUTO" CACHE STRING "Build WebGPU dynamic backend plugin (AUTO|ON|OFF)")
set(LLMOO_PLUGIN_CUDA "AUTO" CACHE STRING "Build CUDA dynamic backend plugin (AUTO|ON|OFF)")
set(LLMOO_PLUGIN_ROCM "AUTO" CACHE STRING "Build ROCm/HIP dynamic backend plugin (AUTO|ON|OFF)")
set(LLMOO_PLUGIN_TPU  "AUTO" CACHE STRING "Build TPU (PJRT) dynamic backend plugin (AUTO|ON|OFF)")

set(LLMOO_BUILT_PLUGIN_TARGETS "")
set(LLMOO_PLUGIN_CPU_ENABLED  OFF)
set(LLMOO_PLUGIN_MLX_ENABLED  OFF)
set(LLMOO_PLUGIN_WGPU_ENABLED OFF)
set(LLMOO_PLUGIN_CUDA_ENABLED OFF)
set(LLMOO_PLUGIN_ROCM_ENABLED OFF)
set(LLMOO_PLUGIN_TPU_ENABLED  OFF)

# Helper to configure common properties for every backend plugin shared library
function(_llmoo_configure_plugin_target target_name)
    set_target_properties(${target_name} PROPERTIES
        PREFIX "lib"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
        CXX_VISIBILITY_PRESET hidden
        C_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
        POSITION_INDEPENDENT_CODE ON
    )
    if(APPLE)
        set_target_properties(${target_name} PROPERTIES
            BUILD_RPATH "@loader_path"
            INSTALL_RPATH "@loader_path"
        )
    else()
        set_target_properties(${target_name} PROPERTIES
            BUILD_RPATH "$ORIGIN"
            INSTALL_RPATH "$ORIGIN"
        )
    endif()
    target_include_directories(${target_name} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/plugins"
    )
    target_compile_features(${target_name} PRIVATE cxx_std_20)
    target_link_libraries(${target_name} PRIVATE llmoo::oom nlohmann_json::nlohmann_json Threads::Threads)
endfunction()

# ----------------------------------------------------------------------------
# 1. CPU Plugin (always ON on native builds unless explicitly disabled)
# ----------------------------------------------------------------------------
if(NOT LLMOO_PLUGIN_CPU STREQUAL "OFF")
    add_library(llmoo_backend_cpu SHARED
        "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/cpu/cpu_backend.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/plugins/cpu_plugin.cpp"
    )
    _llmoo_configure_plugin_target(llmoo_backend_cpu)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND NOT MSVC)
        target_compile_options(llmoo_backend_cpu PRIVATE -O3 -march=native)
    elseif(NOT MSVC)
        target_compile_options(llmoo_backend_cpu PRIVATE -O3)
    endif()
    list(APPEND LLMOO_BUILT_PLUGIN_TARGETS llmoo_backend_cpu)
    set(LLMOO_PLUGIN_CPU_ENABLED ON)
endif()

# ----------------------------------------------------------------------------
# 2. MLX Plugin (auto ON on macOS when third_party/mlx or system MLX is found)
# ----------------------------------------------------------------------------
set(_want_mlx OFF)
set(_req_mlx  OFF)
if(LLMOO_PLUGIN_MLX STREQUAL "ON" OR LLMOO_BACKEND STREQUAL "MLX")
    set(_want_mlx ON)
    set(_req_mlx  ON)
elseif(LLMOO_PLUGIN_MLX STREQUAL "AUTO")
    set(_want_mlx ON)
endif()

if(_want_mlx AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/mlx/mlx_backend.cpp")
    set(_mlx_found OFF)
    set(LLMOO_MLX_TARGET "")
    if(APPLE AND LLMOO_MLX_USE_SUBMODULE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/mlx/CMakeLists.txt")
        set(MLX_BUILD_TESTS           OFF CACHE BOOL "" FORCE)
        set(MLX_BUILD_EXAMPLES        OFF CACHE BOOL "" FORCE)
        set(MLX_BUILD_BENCHMARKS      OFF CACHE BOOL "" FORCE)
        set(MLX_BUILD_PYTHON_BINDINGS OFF CACHE BOOL "" FORCE)
        set(MLX_BUILD_GGUF            ON  CACHE BOOL "" FORCE)
        set(MLX_BUILD_SAFETENSORS     ON  CACHE BOOL "" FORCE)
        set(BUILD_SHARED_LIBS         OFF CACHE BOOL "" FORCE)
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/third_party/mlx" "${CMAKE_BINARY_DIR}/third_party/mlx")
        set(LLMOO_MLX_TARGET mlx)
        set(_mlx_found ON)
    else()
        find_package(MLX QUIET)
        if(MLX_FOUND)
            set(_mlx_found ON)
        endif()
    endif()

    if(_mlx_found)
        add_library(llmoo_backend_mlx SHARED
            "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/mlx/mlx_backend.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/mlx/ltx25_mlx_ops.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/mlx/minimax_h3_mlx_ops.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/plugins/mlx_plugin.cpp"
        )
        _llmoo_configure_plugin_target(llmoo_backend_mlx)
        if(LLMOO_MLX_TARGET)
            target_link_libraries(llmoo_backend_mlx PRIVATE ${LLMOO_MLX_TARGET})
        else()
            target_include_directories(llmoo_backend_mlx PRIVATE ${MLX_INCLUDE_DIRS})
            target_link_libraries(llmoo_backend_mlx PRIVATE ${MLX_LIBRARIES})
        endif()
        list(APPEND LLMOO_BUILT_PLUGIN_TARGETS llmoo_backend_mlx)
        set(LLMOO_PLUGIN_MLX_ENABLED ON)
    elseif(_req_mlx)
        message(FATAL_ERROR "MLX backend plugin explicitly requested, but neither third_party/mlx nor system MLX was found.")
    endif()
endif()

# ----------------------------------------------------------------------------
# 3. WebGPU Plugin (auto ON when wgpu-native is found)
# ----------------------------------------------------------------------------
set(_want_wgpu OFF)
set(_req_wgpu  OFF)
if(LLMOO_PLUGIN_WGPU STREQUAL "ON" OR LLMOO_BACKEND STREQUAL "WGPU")
    set(_want_wgpu ON)
    set(_req_wgpu  ON)
elseif(LLMOO_PLUGIN_WGPU STREQUAL "AUTO")
    set(_want_wgpu ON)
endif()

if(_want_wgpu AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/wgpu/wgpu_backend.cpp")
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

    if(WGPU_NATIVE_INCLUDE_DIR AND WGPU_NATIVE_LIBRARY)
        add_library(llmoo_backend_wgpu SHARED
            "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/wgpu/wgpu_hal_native.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/wgpu/wgpu_backend.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/plugins/wgpu_plugin.cpp"
        )
        _llmoo_configure_plugin_target(llmoo_backend_wgpu)
        target_include_directories(llmoo_backend_wgpu PRIVATE "${WGPU_NATIVE_INCLUDE_DIR}")
        target_link_libraries(llmoo_backend_wgpu PRIVATE "${WGPU_NATIVE_LIBRARY}")
        if(APPLE)
            target_link_libraries(llmoo_backend_wgpu PRIVATE
                "-framework Metal"
                "-framework QuartzCore"
                "-framework Foundation"
            )
        endif()
        list(APPEND LLMOO_BUILT_PLUGIN_TARGETS llmoo_backend_wgpu)
        set(LLMOO_PLUGIN_WGPU_ENABLED ON)
    elseif(_req_wgpu)
        message(FATAL_ERROR "wgpu-native not found (include='${WGPU_NATIVE_INCLUDE_DIR}', lib='${WGPU_NATIVE_LIBRARY}'). Install via 'brew install wgpu-native' or set WGPU_NATIVE_ROOT.")
    endif()
endif()

# ----------------------------------------------------------------------------
# 4. CUDA Plugin (auto ON when nvcc / CMAKE_CUDA_COMPILER + CUDAToolkit found)
# ----------------------------------------------------------------------------
set(_want_cuda OFF)
set(_req_cuda  OFF)
if(LLMOO_PLUGIN_CUDA STREQUAL "ON" OR LLMOO_BACKEND STREQUAL "CUDA")
    set(_want_cuda ON)
    set(_req_cuda  ON)
elseif(LLMOO_PLUGIN_CUDA STREQUAL "AUTO")
    set(_want_cuda ON)
endif()

if(_want_cuda AND NOT APPLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/cuda/cuda_backend.cu")
    option(LLMOO_CUDA_PORTABLE_ARCHS "Build CUDA plugin for portable multi-arch targets (sm_61..sm_120 supported by nvcc)" OFF)

    # Decide initial CMAKE_CUDA_ARCHITECTURES BEFORE enable_language(CUDA) so CMake never fails
    # when configuring on a headless node without a local GPU.
    set(_llmoo_cuda_auto_archs OFF)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "" OR
       CMAKE_CUDA_ARCHITECTURES STREQUAL "auto" OR CMAKE_CUDA_ARCHITECTURES STREQUAL "portable")
        if(CMAKE_CUDA_ARCHITECTURES STREQUAL "portable" OR LLMOO_CUDA_PORTABLE_ARCHS)
            set(_llmoo_cuda_auto_archs ON)
        else()
            find_program(_LLMOO_NVIDIA_SMI nvidia-smi)
            set(_llmoo_has_local_gpu OFF)
            if(_LLMOO_NVIDIA_SMI)
                execute_process(
                    COMMAND "${_LLMOO_NVIDIA_SMI}" -L
                    RESULT_VARIABLE _smi_rc
                    OUTPUT_VARIABLE _smi_out
                    ERROR_QUIET
                )
                if(_smi_rc EQUAL 0 AND _smi_out MATCHES "GPU [0-9]+:")
                    set(_llmoo_has_local_gpu ON)
                endif()
            endif()
            if(_llmoo_has_local_gpu AND CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
                set(CMAKE_CUDA_ARCHITECTURES "native" CACHE STRING "CUDA target architectures" FORCE)
            else()
                set(_llmoo_cuda_auto_archs ON)
            endif()
        endif()
    endif()

    if(_llmoo_cuda_auto_archs)
        # Seed a universally valid baseline architecture during compiler check; refined below once nvcc version is known.
        set(CMAKE_CUDA_ARCHITECTURES "75" CACHE STRING "CUDA target architectures" FORCE)
    endif()

    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        find_package(CUDAToolkit QUIET)
        if(CUDAToolkit_FOUND)
            if(_llmoo_cuda_auto_archs)
                # Build nvcc-version-aware multi-arch target list across sm_61/75/80/89/90/120 with PTX forward fallback.
                # Note: CUDA 13.0+ dropped sm_61/sm_70 (min sm_75); older nvcc omits newer archs and relies on PTX from max arch.
                set(_llmoo_cuda_archs "")
                if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS "13.0")
                    list(APPEND _llmoo_cuda_archs "61")
                endif()
                list(APPEND _llmoo_cuda_archs "75")
                if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "11.0")
                    list(APPEND _llmoo_cuda_archs "80")
                endif()
                if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "11.8")
                    list(APPEND _llmoo_cuda_archs "89" "90")
                endif()
                if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
                    list(APPEND _llmoo_cuda_archs "120")
                endif()
                # Append explicit virtual PTX entry for the highest supported architecture for forward JIT compatibility
                list(GET _llmoo_cuda_archs -1 _llmoo_cuda_max_arch)
                list(APPEND _llmoo_cuda_archs "${_llmoo_cuda_max_arch}-virtual")
                list(REMOVE_DUPLICATES _llmoo_cuda_archs)
                set(CMAKE_CUDA_ARCHITECTURES "${_llmoo_cuda_archs}" CACHE STRING "CUDA target architectures" FORCE)
                message(STATUS "[llmoo] Auto-selected CUDA architectures for nvcc ${CMAKE_CUDA_COMPILER_VERSION}: ${CMAKE_CUDA_ARCHITECTURES}")
            endif()

            set(CMAKE_CUDA_STANDARD 17)
            set(CMAKE_CUDA_STANDARD_REQUIRED ON)
            add_library(llmoo_backend_cuda SHARED
                "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/cuda/cuda_backend.cu"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/cuda/ltx25_cuda_ops.cu"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/plugins/cuda_plugin.cu"
            )
            _llmoo_configure_plugin_target(llmoo_backend_cuda)
            set_target_properties(llmoo_backend_cuda PROPERTIES
                CUDA_STANDARD 17
                CUDA_STANDARD_REQUIRED ON
                CUDA_VISIBILITY_PRESET hidden
            )
            target_link_libraries(llmoo_backend_cuda PRIVATE CUDA::cudart CUDA::cublas CUDA::cublasLt)
            target_compile_options(llmoo_backend_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -O3>)
            list(APPEND LLMOO_BUILT_PLUGIN_TARGETS llmoo_backend_cuda)
            set(LLMOO_PLUGIN_CUDA_ENABLED ON)
        elseif(_req_cuda)
            message(FATAL_ERROR "CUDA backend plugin requested, but CUDAToolkit was not found.")
        endif()
    elseif(_req_cuda)
        message(FATAL_ERROR "CUDA backend plugin requested, but no CUDA compiler (nvcc) was found.")
    endif()
endif()

# ----------------------------------------------------------------------------
# 5. ROCm/HIP Plugin (auto ON when HIP/ROCm toolchain + hipblas are found)
# ----------------------------------------------------------------------------
set(_want_rocm OFF)
set(_req_rocm  OFF)
if(LLMOO_PLUGIN_ROCM STREQUAL "ON" OR LLMOO_BACKEND STREQUAL "ROCM")
    set(_want_rocm ON)
    set(_req_rocm  ON)
elseif(LLMOO_PLUGIN_ROCM STREQUAL "AUTO")
    set(_want_rocm ON)
endif()

if(_want_rocm AND NOT APPLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/rocm/rocm_backend.hip")
    find_package(hip QUIET PATHS /opt/rocm /opt/rocm/lib/cmake)
    find_package(hipblas QUIET PATHS /opt/rocm /opt/rocm/lib/cmake)
    if(hip_FOUND AND hipblas_FOUND)
        if(NOT DEFINED CMAKE_HIP_COMPILER OR CMAKE_HIP_COMPILER STREQUAL "")
            find_program(_LLMOO_HIP_CLANG NAMES clang++ PATHS /opt/rocm/llvm/bin /usr/lib/llvm-21/bin NO_DEFAULT_PATH)
            if(_LLMOO_HIP_CLANG)
                set(CMAKE_HIP_COMPILER "${_LLMOO_HIP_CLANG}" CACHE FILEPATH "HIP compiler")
            endif()
        endif()
        if(NOT DEFINED CMAKE_HIP_ARCHITECTURES OR CMAKE_HIP_ARCHITECTURES STREQUAL "")
            set(CMAKE_HIP_ARCHITECTURES "gfx1100" CACHE STRING "HIP target architectures")
        endif()
        check_language(HIP)
        if(CMAKE_HIP_COMPILER)
            enable_language(HIP)
            set(CMAKE_HIP_STANDARD 17)
            set(CMAKE_HIP_STANDARD_REQUIRED ON)
            add_library(llmoo_backend_rocm SHARED
                "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/rocm/rocm_backend.hip"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/plugins/rocm_plugin.hip"
            )
            _llmoo_configure_plugin_target(llmoo_backend_rocm)
            set_target_properties(llmoo_backend_rocm PROPERTIES
                HIP_STANDARD 17
                HIP_STANDARD_REQUIRED ON
            )
            target_link_libraries(llmoo_backend_rocm PRIVATE hip::host roc::hipblas)
            target_compile_options(llmoo_backend_rocm PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-O3 -ffast-math>)
            list(APPEND LLMOO_BUILT_PLUGIN_TARGETS llmoo_backend_rocm)
            set(LLMOO_PLUGIN_ROCM_ENABLED ON)
        elseif(_req_rocm)
            message(FATAL_ERROR "ROCm backend plugin requested, but no HIP compiler was found.")
        endif()
    elseif(_req_rocm)
        message(FATAL_ERROR "ROCm backend plugin requested, but hip/hipblas packages were not found.")
    endif()
endif()

# ----------------------------------------------------------------------------
# 6. Google Cloud TPU Plugin (auto ON on Linux/macOS; dlopens libtpu.so at runtime)
# ----------------------------------------------------------------------------
set(_want_tpu OFF)
if(LLMOO_PLUGIN_TPU STREQUAL "ON" OR LLMOO_BACKEND STREQUAL "TPU")
    set(_want_tpu ON)
elseif(LLMOO_PLUGIN_TPU STREQUAL "AUTO" AND UNIX)
    set(_want_tpu ON)
endif()

if(_want_tpu AND UNIX AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/tpu/tpu_backend.cpp")
    add_library(llmoo_backend_tpu SHARED
        "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/tpu/tpu_backend.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/cpu/cpu_backend.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/plugins/tpu_plugin.cpp"
    )
    _llmoo_configure_plugin_target(llmoo_backend_tpu)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND NOT MSVC)
        target_compile_options(llmoo_backend_tpu PRIVATE -O3 -march=native)
    endif()
    target_link_libraries(llmoo_backend_tpu PRIVATE ${CMAKE_DL_LIBS})
    list(APPEND LLMOO_BUILT_PLUGIN_TARGETS llmoo_backend_tpu)
    set(LLMOO_PLUGIN_TPU_ENABLED ON)
endif()

# Meta-target grouping all enabled backend plugins
add_custom_target(llmoo_backend_plugins ALL DEPENDS ${LLMOO_BUILT_PLUGIN_TARGETS})

message(STATUS "[llmoo] Dynamic backend plugins enabled: ${LLMOO_BUILT_PLUGIN_TARGETS}")
