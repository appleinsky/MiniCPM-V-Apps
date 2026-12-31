cmake_minimum_required(VERSION 3.22)
project(omni55 LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(GGML_SYSTEM_ARCH ARM)
set(GGML_CPU_ARM_ARCH "armv8.2-a+dotprod+fp16+i8mm")

foreach(opt BUILD_SHARED_LIBS LLAMA_BUILD_COMMON LLAMA_BUILD_TESTS LLAMA_BUILD_EXAMPLES LLAMA_BUILD_TOOLS
    LLAMA_BUILD_SERVER LLAMA_BUILD_APP LLAMA_BUILD_UI LLAMA_OPENSSL GGML_NATIVE GGML_OPENMP
    GGML_BACKEND_DL GGML_CPU_KLEIDIAI)
    set(${opt} OFF CACHE BOOL "" FORCE)
endforeach()

add_compile_options(-march=armv8.2-a+dotprod+fp16+i8mm)

if(NOT DEFINED O55_SRC OR NOT EXISTS "${O55_SRC}/CMakeLists.txt")
    set(O55_SRC "$ENV{O55_SRC}")
endif()
if(NOT EXISTS "${O55_SRC}/CMakeLists.txt")
    message(FATAL_ERROR "Set O55_SRC to llama.cpp-omni checkout with MiniCPM-o 5.5 support")
endif()
set(ENV{O55_SRC} "${O55_SRC}")

if(NOT DEFINED QWEN4_ROOT OR NOT EXISTS "${QWEN4_ROOT}/ggml-kirin-npu/src/kirin_superkernels.hpp")
    set(QWEN4_ROOT "$ENV{QWEN4_ROOT}")
endif()
set(KIRIN_SRC "${QWEN4_ROOT}/ggml-kirin-npu")
set(HMS "${CMAKE_SYSROOT}/../../../hms/native/sysroot/usr")
get_filename_component(O55_DIR "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)

add_subdirectory("${O55_SRC}" "${CMAKE_BINARY_DIR}/o55-llama")

# Reuse exact bench.cmake / moe.cmake transformations by naming the target `entry`
# and setting its OUTPUT_NAME to `omni55` so libomni55.so is emitted cleanly!
add_library(entry SHARED "${O55_DIR}/o55_napi.cpp")
set_target_properties(entry PROPERTIES
    OUTPUT_NAME "omni55"
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)
target_include_directories(entry PRIVATE "${KIRIN_SRC}/include" "${KIRIN_SRC}/src" "${HMS}/include")
target_link_directories(entry PRIVATE "${HMS}/lib/aarch64-linux-ohos")
target_link_options(entry PRIVATE "-Wl,--exclude-libs,ALL")
target_link_libraries(entry PRIVATE
    llama ggml ggml-cpu ggml-base
    libace_napi.z.so libhilog_ndk.z.so
    libneural_network_core.so hiai_foundation libohaudio.so)

# Pull in token2wav + Flow/Conv/Snake/DiT fusion + MoE/GDN/RMSNorm/Head hooks
include("${O55_DIR}/bench.cmake")
# Exclude standalone bench.cpp from libomni55.so (o55_napi.cpp is our interactive NAPI entry)
get_target_property(_srcs entry SOURCES)
list(FILTER _srcs EXCLUDE REGEX "bench\\.cpp$")
set_target_properties(entry PROPERTIES SOURCES "${_srcs}")
set_source_files_properties("${O55_DIR}/o55_napi.cpp" PROPERTIES
    COMPILE_OPTIONS "-O3;-march=armv8.2-a+dotprod+fp16+i8mm;-fexceptions")

set_source_files_properties("${O55_SRC}/src/llama-moe-slot.cpp" TARGET_DIRECTORY llama PROPERTIES
    COMPILE_OPTIONS "-DO55_EXPERT_FILE;-include;${O55_DIR}/ufs.hpp")
include("${O55_DIR}/moe.cmake")
