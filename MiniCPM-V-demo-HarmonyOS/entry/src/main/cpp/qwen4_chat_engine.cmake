# Adapt the pinned engine only in the build directory. Never edit a caller's QWEN4_ROOT.
# Build the 9050 kernel overlay in isolation. Quote-includes from kirin_fusion.hpp
# and the engine must resolve the same kirin_superkernels.hpp (class layout).
find_program(Q4_GIT NAMES git git.exe REQUIRED NO_CMAKE_FIND_ROOT_PATH)
set(Q4_PATCH "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_kirin.patch")
set(Q4_BUILD "${CMAKE_CURRENT_BINARY_DIR}/qwen4-9050")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${Q4_PATCH}")
file(GLOB Q4_HEADERS "${KIRIN_SRC}/src/*.hpp")
foreach(src IN ITEMS ${Q4_HEADERS} "${KIRIN_SRC}/src/ggml-kirin-npu.cpp" "${KIRIN_SRC}/src/ggml_qwen4_35b_bench.cpp")
    get_filename_component(name "${src}" NAME)
    configure_file("${src}" "${Q4_BUILD}/${name}" @ONLY NEWLINE_STYLE UNIX)
endforeach()
execute_process(COMMAND "${CMAKE_COMMAND}" -E env "GIT_CEILING_DIRECTORIES=${CMAKE_CURRENT_BINARY_DIR}"
        "${Q4_GIT}" apply --no-index --whitespace=nowarn "${Q4_PATCH}"
    WORKING_DIRECTORY "${Q4_BUILD}" RESULT_VARIABLE rc ERROR_VARIABLE err)
if(NOT rc EQUAL 0)
    message(FATAL_ERROR "Cannot apply 9050 overlay. Use the revision pinned in tools/prepare_qwen4.py. ${err}")
endif()
set(QWEN4_INPUT "${Q4_BUILD}/ggml_qwen4_35b_bench.cpp")
file(READ "${QWEN4_INPUT}" engine)
function(chat_replace before after)
    string(FIND "${engine}" "${before}" pos)
    if(pos EQUAL -1)
        message(FATAL_ERROR "Qwen4 chat integration needs the revision in tools/prepare_qwen4.py: ${before}")
    endif()
    string(REPLACE "${before}" "${after}" engine "${engine}")
    set(engine "${engine}" PARENT_SCOPE)
endfunction()

# The stock ChatML reasoning header is shorter than the agent system prompts
# used upstream. A RAM checkpoint supports 8 tokens. Only allow short UFS
# records for the explicit, session-independent v3 system prompt flag.
chat_replace("sysEndOff >= 32" "sysEndOff >= 8")
chat_replace("prefixToks.size() < 16" "prefixToks.size() < (isSystemPrompt ? 8 : 16)")
chat_replace("hdr.totalSeen >= 16 &&"
    "(hdr.totalSeen >= 16 || (hdr.version == 3 && hdr.totalSeen >= 8 && hdr.sessionHash == 0 && (hdr.flags & kDiskFlagSystemPrompt))) &&")

# Publish restore results even when one prompt chunk takes several seconds.
chat_replace("int nextAnchorTarget = ((startOff / ckptStride)" [=[
    char initial[256];
    snprintf(initial, sizeof(initial),
        R"({"type":"prefill_progress","prefixMode":"%s","prefixCachedToks":%d,"done":%d,"total":%d,"elapsedMs":%.2f})",
        prefixMode, startOff, startOff, totalPrompt, nowMs() - tPref0);
    emitEvt(on_event, user_data, initial);
    int nextAnchorTarget = ((startOff / ckptStride)]=])
chat_replace("if (totalPrompt > chunkSize) {" "if (off < totalPrompt) {")
chat_replace([=[\"elapsedMs\":%.1f}"]=] [=[\"elapsedMs\":%.1f,\"cacheHitPct\":%.1f}"]=])
chat_replace("eng.diskPrefixIndex.size(), modeName, nowMs() - tPref0);"
    "eng.diskPrefixIndex.size(), modeName, nowMs() - tPref0, (prefHits + prefMiss) ? 100.0 * prefHits / (prefHits + prefMiss) : -1.0);")

set(QWEN4_CHAT_SRC "${Q4_BUILD}/qwen4_chat_engine.cpp")
file(CONFIGURE OUTPUT "${QWEN4_CHAT_SRC}" CONTENT "@engine@" @ONLY)
unset(engine)
