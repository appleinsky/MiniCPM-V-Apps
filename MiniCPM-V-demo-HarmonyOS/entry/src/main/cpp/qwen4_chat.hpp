#pragma once
#include "ggml_qwen4_phase3.h"
#include "kirin_metrics.hpp"
#include <chrono>
#include <functional>
#include <string>
#include <vector>

// Only the active model owns weights. ArkTS serializes load/reset/unload, while
// cancel can be called from the UI during a streaming turn.
class Qwen4Chat {
    std::string file, session;
    std::vector<std::string> history;

    struct Turn {
        const std::function<void(const std::string &)> & emit;
        std::string answer;
        std::string stats;
        bool done = false;
        KirinMetrics live;
    };

    static void event(const char * line, void * opaque) {
        if (!line) return;
        auto & turn = *static_cast<Turn *>(opaque);
        const auto e = nlohmann::json::parse(line, nullptr, false);
        if (!e.is_object()) return;
        const auto type = e.value("type", "");
        auto & m = turn.live;
        if (type == "prefill_progress" || type == "prefill_done" || type == "done" || type == "token") {
            m.mode = e.value("prefixMode", m.mode);
            m.cached = e.value("prefixCachedToks", m.cached);
            m.input = e.value("seqLen", e.value("total", m.input));
            if (type == "prefill_progress") {
                m.phase = "prefill";
                m.computed = std::max(0, e.value("done", 0) - m.cached);
                m.prefillMs = e.value("elapsedMs", 0.0);
            } else {
                m.phase = type == "done" ? "done" : "decode";
                m.prefillMs = e.value("ttftMs", m.prefillMs);
                m.computed = e.value("prefillComputedToks", m.computed);
                m.output = e.value("tokens", m.output);
                m.decodeTps = e.value("decodeTps", m.decodeTps);
                m.acceptance = e.value("accRate", m.acceptance);
            }
            if (type != "token" || m.output > 1) m.hit = e.value("cacheHitPct", m.hit);
            m.publish();
        }
        if (type == "token") {
            auto part = e.value("text", "");
            turn.answer += part;
            turn.emit(part);
        } else if (type == "done") {
            char summary[192];
            // The upstream prefillTps includes cache hits. Report only new work.
            snprintf(summary, sizeof(summary),
                     "Prefill %.1f tok/s · Decode %.1f tok/s · %.2fx | Prefix %d/%d tok · %s | New %d tok · Output %d tok · TTFT %.0f ms",
                     m.prefillMs > 0 ? 1000.0 * m.computed / m.prefillMs : 0.0, m.decodeTps, m.acceptance,
                     m.cached, m.input, m.mode.c_str(), m.computed, m.output, m.prefillMs);
            turn.stats = summary;
            turn.done = e.value("ok", false);
        }
    }

    static std::string content(std::string text) {
        // Prevent literal ChatML boundaries in a message from adding extra roles.
        for (const auto * marker : {"<|im_start|>", "<|im_end|>"}) {
            size_t i = 0;
            while ((i = text.find(marker, i)) != std::string::npos) text.replace(i++, 1, "&lt;");
        }
        return text;
    }

public:
    bool active() const { return !file.empty(); }
    void reset() {
        if (active()) ggml_qwen4_phase3_reset_session();
        history.clear();
        session = "app-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    }
    void unload() {
        if (active()) ggml_qwen4_phase3_shutdown();
        file.clear();
        history.clear();
    }
    int load(const std::string & path) {
        // Keep all eight routed experts. Filtering changes the target output.
        setenv("LLAMA_LES2_FILTER", "0", 1);
        setenv("KIRIN_DEC_EXP_CAP", "80", 1);
        setenv("KIRIN_TIER1_Q2", "0", 1);
        setenv("KIRIN_DF_Q4X4", "1", 1);
        setenv("KIRIN_DEC_NPU_LM", "1", 1);
        setenv("KIRIN_DEC_NPU_LM_CHUNKS", "4", 1);
        char reason[512] = {};
        const int rc = ggml_qwen4_phase3_init(path.c_str(), 8, reason, sizeof(reason));
        if (rc != 0) {
            LOGe("[Qwen4] init failed %{public}s", reason);
            ggml_qwen4_phase3_shutdown();
            return rc;
        }
        file = path;
        // System checkpoint policy is applied from app preferences before the first turn.
        reset();
        return 0;
    }
    bool stream(const std::string & prompt, int limit, bool thinking,
                const std::function<void(const std::string &)> & emit, std::string & stats) {
        std::string current = "<|im_start|>user\n" + content(prompt) + "<|im_end|>";
        std::string input;
        for (const auto & h : history) input += h;
        input += current;
        Turn turn{emit};
        const int rc = ggml_qwen4_phase3_chat_stream_session(file.c_str(), input.c_str(), limit,
            thinking ? 1 : 0, 2, session.c_str(), event, &turn);
        if (rc || !turn.done) {
            turn.live.phase = "stopped";
            turn.live.publish();
            return false;
        }
        stats = turn.stats;
        // Recreate the template seen by the tokenizer. The stream adds a
        // display-only newline after each thought boundary, and omits both
        // markers entirely when reasoning is off. Exact matching keeps live KV.
        std::string recorded = content(turn.answer);
        if (thinking) {
            if (recorded.compare(0, 8, "<think>\n") == 0) recorded.erase(7, 1);
            const auto close = recorded.find("</think>\n");
            if (close != std::string::npos) recorded.erase(close + 8, 1);
        } else {
            recorded.insert(0, "<think></think>");
        }
        history.push_back(current + "\n<|im_start|>assistant\n" + recorded + "<|im_end|>\n");
        if (history.size() > 12) history.erase(history.begin());
        return true;
    }
};