# Adapt the pinned engine only in the build directory. Never edit a caller's QWEN4_ROOT.
set(QWEN4_INPUT "${KIRIN_SRC}/src/ggml_qwen4_35b_bench.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${QWEN4_INPUT}")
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

set(QWEN4_CHAT_SRC "${CMAKE_CURRENT_BINARY_DIR}/qwen4_chat_engine.cpp")
file(CONFIGURE OUTPUT "${QWEN4_CHAT_SRC}" CONTENT "@engine@" @ONLY)
unset(engine)
