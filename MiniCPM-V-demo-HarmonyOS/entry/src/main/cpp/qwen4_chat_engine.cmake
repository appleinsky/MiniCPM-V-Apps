# Adapt the pinned chat source and shared CPU kernels in the build tree.
# Native and NAPI targets retain the original device profile.
set(Q4_BUILD "${CMAKE_CURRENT_BINARY_DIR}/qwen4-chat")
set(QWEN4_INPUT "${KIRIN_SRC}/src/ggml_qwen4_35b_bench.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${QWEN4_INPUT}")
if(NOT EXISTS "${KIRIN_SRC}/src/kirin_device_profile.hpp")
    message(FATAL_ERROR "Use the fused revision in tools/prepare_qwen4.py")
endif()
set(Q4_STAGE "${Q4_BUILD}/stage")
set(QWEN4_CHAT_SRC "${Q4_BUILD}/qwen4_chat_engine.cpp")
configure_file("${QWEN4_INPUT}" "${Q4_STAGE}/qwen4_chat_engine.cpp" @ONLY NEWLINE_STYLE UNIX)

# Resolve quoted superkernel includes to the same build-local header
# in both translation units. Leave the pinned source checkout untouched.
configure_file("${KIRIN_SRC}/src/kirin_superkernels.hpp" "${Q4_STAGE}/kirin_superkernels.hpp" @ONLY NEWLINE_STYLE UNIX)
foreach(src ggml-kirin-npu.cpp kirin_fusion.hpp kirin_rwkv7_superkernels.hpp
            kirin_maleoon_async.hpp kirin_maleoon_gguf_q40.hpp)
    configure_file("${KIRIN_SRC}/src/${src}" "${Q4_BUILD}/${src}" COPYONLY)
endforeach()
configure_file("${CMAKE_CURRENT_SOURCE_DIR}/kirin_pair_q2.hpp" "${Q4_BUILD}/kirin_pair_q2.hpp" COPYONLY)
find_program(CHAT_GIT NAMES git git.exe REQUIRED NO_CMAKE_FIND_ROOT_PATH)
set(CHAT_PATCH "${CMAKE_CURRENT_SOURCE_DIR}/kirin_chat.patch")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CHAT_PATCH}")
execute_process(COMMAND "${CMAKE_COMMAND}" -E env "GIT_CEILING_DIRECTORIES=${CMAKE_CURRENT_BINARY_DIR}"
        "${CHAT_GIT}" apply --no-index --whitespace=nowarn "${CHAT_PATCH}"
    WORKING_DIRECTORY "${Q4_STAGE}" RESULT_VARIABLE rc ERROR_VARIABLE err)
if(NOT rc EQUAL 0)
    message(FATAL_ERROR "Cannot adapt pinned Kirin engine: ${err}")
endif()
configure_file("${Q4_STAGE}/qwen4_chat_engine.cpp" "${QWEN4_CHAT_SRC}" COPYONLY)
configure_file("${CMAKE_CURRENT_SOURCE_DIR}/kirin_output_format.hpp" "${Q4_BUILD}/kirin_output_format.hpp" COPYONLY)
configure_file("${CMAKE_CURRENT_SOURCE_DIR}/kirin_chat_policy.hpp" "${Q4_BUILD}/kirin_chat_policy.hpp" COPYONLY)
configure_file("${Q4_STAGE}/kirin_superkernels.hpp" "${Q4_BUILD}/kirin_superkernels.hpp" COPYONLY)
