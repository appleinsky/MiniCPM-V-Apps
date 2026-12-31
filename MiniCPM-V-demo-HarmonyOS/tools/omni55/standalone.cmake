cmake_minimum_required(VERSION 3.22)
project(entry LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(GGML_SYSTEM_ARCH ARM)
set(GGML_CPU_ARM_ARCH "armv8.2-a+dotprod+fp16+i8mm")
foreach(opt BUILD_SHARED_LIBS LLAMA_BUILD_COMMON LLAMA_BUILD_TESTS LLAMA_BUILD_EXAMPLES LLAMA_BUILD_TOOLS
    LLAMA_BUILD_SERVER LLAMA_BUILD_APP LLAMA_BUILD_UI LLAMA_OPENSSL GGML_NATIVE GGML_OPENMP
    GGML_BACKEND_DL GGML_CPU_KLEIDIAI GGML_BUILD_EXAMPLES GGML_BUILD_TESTS)
    set(${opt} OFF)
endforeach()
add_compile_options(-march=armv8.2-a+dotprod+fp16+i8mm)
add_subdirectory("$ENV{O55_SRC}" "${CMAKE_BINARY_DIR}/o55-llama")
set(KIRIN_SRC "$ENV{QWEN4_ROOT}/ggml-kirin-npu")
set(HMS "${CMAKE_SYSROOT}/../../../hms/native/sysroot/usr")
set(O55_DIR "${CMAKE_CURRENT_LIST_DIR}/../../../../tools/omni55")
add_library(entry SHARED "${O55_DIR}/register.cpp")
target_include_directories(entry PRIVATE "${KIRIN_SRC}/include" "${KIRIN_SRC}/src" "${HMS}/include")
target_link_directories(entry PRIVATE "${HMS}/lib/aarch64-linux-ohos")
target_link_libraries(entry PRIVATE llama ggml ggml-cpu ggml-base libace_napi.z.so libhilog_ndk.z.so
    libneural_network_core.so hiai_foundation libohaudio.so)
include("${O55_DIR}/bench.cmake")
set_source_files_properties("$ENV{O55_SRC}/src/llama-moe-slot.cpp" TARGET_DIRECTORY llama PROPERTIES
    COMPILE_OPTIONS "-DO55_EXPERT_FILE;-include;${O55_DIR}/ufs.hpp")

include("${O55_DIR}/moe.cmake")
