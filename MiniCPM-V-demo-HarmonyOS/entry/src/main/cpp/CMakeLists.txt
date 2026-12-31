# Mirrors MiniCPM-V-demo-Android/app/src/main/cpp/CMakeLists.txt so that the
# HarmonyOS port can share the exact same llama.cpp-omni + mtmd source tree as the
# iOS and Android demos. Differences vs Android:
#  * uses HarmonyOS hilog instead of Android's <android/log.h>
#  * does not link the "android" or "log" system libraries; links libhilog_ndk.z
#  * OpenMP is left off in the first iteration; KleidiAI stays on for arm64

cmake_minimum_required(VERSION 3.22.1)

project("entry" VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED true)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED true)

# The OHOS toolchain adds its flags to the cached inputs on every configure.
# Saving those expanded flags back into the cache invalidates every native object.

# OHOS_ARCH is provided by the ohos-ndk toolchain (e.g. "arm64-v8a", "x86_64").
# We mirror the Android demo's per-arch defaults exactly.
if(DEFINED OHOS_ARCH)
    message(STATUS "Detected OHOS arch: ${OHOS_ARCH}")
    if(OHOS_ARCH STREQUAL "arm64-v8a")
        set(GGML_SYSTEM_ARCH "ARM")
        if(NOT DEFINED GGML_CPU_KLEIDIAI)
            set(GGML_CPU_KLEIDIAI ON)
        endif()
    elseif(OHOS_ARCH STREQUAL "x86_64")
        set(GGML_SYSTEM_ARCH "x86")
        set(GGML_CPU_KLEIDIAI OFF)
    else()
        message(WARNING "Unsupported OHOS_ARCH: ${OHOS_ARCH}, defaulting to generic CPU")
        set(GGML_SYSTEM_ARCH "")
        set(GGML_CPU_KLEIDIAI OFF)
    endif()
endif()

# llama.cpp-omni source lives at the repository root so it is shared with the
# iOS and Android demos. Layout:
#   MiniCPM-V-Apps/
#     ├── llama.cpp-omni/
#     ├── MiniCPM-V-demo-Android/
#     ├── MiniCPM-V-demo/                         (iOS)
#     └── MiniCPM-V-demo-HarmonyOS/
#         └── entry/src/main/cpp/CMakeLists.txt   <-- this file
#
# Going up five levels from this file lands us at the repository root.
if(NOT DEFINED LLAMA_SRC)
    set(LLAMA_SRC ${CMAKE_CURRENT_LIST_DIR}/../../../../../llama.cpp-omni)
endif()
get_filename_component(LLAMA_SRC ${LLAMA_SRC} ABSOLUTE)
if(NOT EXISTS ${LLAMA_SRC}/CMakeLists.txt)
    message(FATAL_ERROR
        "llama.cpp-omni not found at ${LLAMA_SRC}. "
        "Run `git submodule update --init` from the repository root.")
endif()
message(STATUS "Using llama.cpp-omni source at: ${LLAMA_SRC}")

add_subdirectory(${LLAMA_SRC} ${CMAKE_BINARY_DIR}/build-llama)

if(NOT DEFINED LLAMA_INSTALL_VERSION)
    set(LLAMA_INSTALL_VERSION "0.0.0")
endif()

# NOTE: With LLAMA_BUILD_TOOLS=ON, llama.cpp-omni's tools/CMakeLists.txt already
# adds mtmd and omni as subdirectories (lines 30-31).  We do NOT call
# add_subdirectory() for them again — that would create duplicate targets
# and trigger CMP0002 errors.  The targets mtmd, omni, voxcpm2_* are all
# available for linking because they are defined within the llama.cpp-omni tree.

# The .so name MUST match the dependency declared in oh-package.json5
# ("libentry.so") with the leading "lib" stripped, otherwise
# `import nativeModule from 'libentry.so'` will fail at runtime.
add_library(entry SHARED
        napi_init.cpp
        llama_napi.cpp
        omni_napi.cpp
        mcpm47_npu_napi.cpp)

target_compile_definitions(entry PRIVATE
        GGML_SYSTEM_ARCH=${GGML_SYSTEM_ARCH}
        GGML_CPU_KLEIDIAI=$<BOOL:${GGML_CPU_KLEIDIAI}>
)

target_include_directories(entry PRIVATE
        ${LLAMA_SRC}
        ${LLAMA_SRC}/common
        ${LLAMA_SRC}/include
        ${LLAMA_SRC}/ggml/include
        ${LLAMA_SRC}/ggml/src
        ${LLAMA_SRC}/tools/mtmd
        ${LLAMA_SRC}/tools/omni
        ${LLAMA_SRC}/tools/omni/voxcpm2
        # llama-common/peg-parser pulls in <nlohmann/json_fwd.hpp> via chat.h.
        # The vendored nlohmann headers live under llama.cpp-omni/vendor.
        ${LLAMA_SRC}/vendor)

find_library(HIAI_FOUNDATION_LIB
        NAMES hiai_foundation libhiai_foundation.so
        HINTS
            "${CMAKE_SYSROOT}/../../../hms/native/sysroot/usr/lib/aarch64-linux-ohos"
            "${OHOS_SDK_NATIVE}/../../hms/native/sysroot/usr/lib/aarch64-linux-ohos"
            "C:/Program Files/Huawei/DevEco Studio/sdk/default/hms/native/sysroot/usr/lib/aarch64-linux-ohos"
        NO_CMAKE_FIND_ROOT_PATH)
if(NOT HIAI_FOUNDATION_LIB)
    set(HIAI_FOUNDATION_LIB hiai_foundation)
endif()
message(STATUS "Using hiai_foundation: ${HIAI_FOUNDATION_LIB}")

target_link_libraries(entry PRIVATE
        libqos.so
        llama
        llama-common
        mtmd
        # VoxCPM2 TTS runtime (STATIC lib). Transitive deps (voxcpm2_llm,
        # voxcpm2_fsq, voxcpm2_acoustic, llama, ggml, llama-common) are pulled
        # in automatically. Mirrors Android demo's CMakeLists.txt.
        voxcpm2_runtime
        libace_napi.z.so
        libhilog_ndk.z.so
        libneural_network_core.so
        ${HIAI_FOUNDATION_LIB})


# ------------------------------------------------------------------
# Fix for HarmonyOS HAP packaging of versioned shared libraries.
# Without this, hvigor drops intermediate .so.0 symlinks and the
# dynamic linker fails because libllama_napi.so's NEEDED entries
# reference the SONAMEs.
# ------------------------------------------------------------------
set_target_properties(llama         PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_LIBRARY_OUTPUT_DIRECTORY})
set_target_properties(ggml          PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_LIBRARY_OUTPUT_DIRECTORY})
set_target_properties(ggml-base     PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_LIBRARY_OUTPUT_DIRECTORY})
set_target_properties(ggml-cpu      PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_LIBRARY_OUTPUT_DIRECTORY})
set_target_properties(llama-common  PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_LIBRARY_OUTPUT_DIRECTORY})
set_target_properties(mtmd          PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_LIBRARY_OUTPUT_DIRECTORY})

# Pin the Kirin sources with tools/prepare_qwen4.py or supply an external checkout.
set(QWEN4_ROOT "$ENV{QWEN4_ROOT}" CACHE PATH "Path to Qwen4_HarmonyOS")
if(NOT QWEN4_ROOT)
    set(QWEN4_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../.kirin-qwen4")
endif()
set(KIRIN_SRC "${QWEN4_ROOT}/ggml-kirin-npu")
if(NOT EXISTS "${KIRIN_SRC}/src/ggml_qwen4_35b_bench.cpp")
    message(FATAL_ERROR "Run python tools/prepare_qwen4.py in MiniCPM-V-demo-HarmonyOS before building")
endif()
include(qwen4_chat_engine.cmake)
add_library(kirin_qwen4 OBJECT
    ${Q4_BUILD}/ggml-kirin-npu.cpp
    ${KIRIN_SRC}/src/ggml-maleoon-gpu.cpp
    ${QWEN4_CHAT_SRC})
target_include_directories(kirin_qwen4 PRIVATE
    ${KIRIN_SRC}/include ${KIRIN_SRC}/src ${LLAMA_SRC}/ggml/include
    ${LLAMA_SRC}/ggml/src ${LLAMA_SRC}/ggml/src/ggml-cpu)
target_compile_definitions(kirin_qwen4 PRIVATE _GNU_SOURCE GGML_USE_CPU GGML_USE_LLAMAFILE KIRIN_NPU_USE_OH_NNRT)
target_compile_options(kirin_qwen4 PRIVATE -O3 -fPIC -march=armv8.2-a+dotprod+fp16+i8mm)
target_include_directories(entry PRIVATE ${KIRIN_SRC}/include ${KIRIN_SRC}/src)
target_link_libraries(entry PRIVATE kirin_qwen4 ggml ggml-cpu ggml-base)

# Optional signed on-device numerical test, excluded from normal HAPs.
option(KIRIN_PAIR_CHECK "Check two-row Q2 arithmetic on Qwen4 load" OFF)
if(KIRIN_PAIR_CHECK)
    target_include_directories(kirin_qwen4 BEFORE PRIVATE "${Q4_BUILD}")
    target_sources(kirin_qwen4 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../../../tools/test_kirin_pair_q2.cpp")
    target_compile_definitions(entry PRIVATE KIRIN_PAIR_CHECK)
endif()

# MiniCPM-o 5.5 Full-Duplex Kirin NPU Streaming Engine (isolated libomni55.so, zero symbol conflict)
set(O55_SRC_DIR "$ENV{O55_SRC}")
if(NOT O55_SRC_DIR OR NOT EXISTS "${O55_SRC_DIR}/tools/omni/token2wav/causal-vocoder.cpp")
    if(EXISTS "D:/kirin-o55/llama.cpp-omni-master/tools/omni/token2wav/causal-vocoder.cpp")
        set(O55_SRC_DIR "D:/kirin-o55/llama.cpp-omni-master")
    endif()
endif()
if(O55_SRC_DIR AND EXISTS "${O55_SRC_DIR}/tools/omni/token2wav/causal-vocoder.cpp")
    set(O55_SUB_SRC "${CMAKE_CURRENT_SOURCE_DIR}/../../../../tools/omni55/libomni55")
    set(O55_SUB_BIN "${CMAKE_BINARY_DIR}/omni55-subbuild")
    add_custom_target(omni55_engine ALL
        COMMAND "${CMAKE_COMMAND}"
            -S "${O55_SUB_SRC}"
            -B "${O55_SUB_BIN}"
            -G Ninja
            "-DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
            "-DCMAKE_TOOLCHAIN_FILE=${CMAKE_TOOLCHAIN_FILE}"
            "-DOHOS_SDK_NATIVE=${OHOS_SDK_NATIVE}"
            "-DHMOS_SDK_NATIVE=${HMOS_SDK_NATIVE}"
            "-DOHOS_ARCH=${OHOS_ARCH}"
            "-DOHOS_PLATFORM=${OHOS_PLATFORM}"
            "-DCMAKE_BUILD_TYPE=Release"
            "-DO55_SRC=${O55_SRC_DIR}"
            "-DQWEN4_ROOT=${QWEN4_ROOT}"
            "-DCMAKE_LIBRARY_OUTPUT_DIRECTORY=${CMAKE_LIBRARY_OUTPUT_DIRECTORY}"
        COMMAND "${CMAKE_COMMAND}" --build "${O55_SUB_BIN}" --target entry --parallel
        COMMENT "Building isolated MiniCPM-o 5.5 full-duplex engine (libomni55.so)"
        USES_TERMINAL
    )
    message(STATUS "MiniCPM-o 5.5 full-duplex engine enabled (O55_SRC=${O55_SRC_DIR})")
endif()
