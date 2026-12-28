#pragma once
#include "ggml_qwen4_phase3.h"
#include "nlohmann/json.hpp"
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
    };

    static void event(const char * line, void * opaque) {
        if (!line) return;
        auto & turn = *static_cast<Turn *>(opaque);
        const auto e = nlohmann::json::parse(line, nullptr, false);
        if (!e.is_object()) return;
        const auto type = e.value("type", "");
        if (type == "token") {
            auto part = e.value("text", "");
            turn.answer += part;
            turn.emit(part);
        } else if (type == "done") {
            char summary[192];
            snprintf(summary, sizeof(summary), "Pref %.1f t/s · Dec %.1f t/s · %.2fx | Input %d · Output %d · TTFT %.0f ms",
                     e.value("prefillTps", 0.0), e.value("decodeTps", 0.0), e.value("accRate", 0.0),
                     e.value("seqLen", 0), e.value("tokens", 0), e.value("ttftMs", 0.0));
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
        ggml_qwen4_phase3_set_system_prefix_cache(0);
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
        if (rc || !turn.done) return false;
        stats = turn.stats;
        history.push_back(current + "\n<|im_start|>assistant\n" + content(turn.answer) + "<|im_end|>\n");
        if (history.size() > 12) history.erase(history.begin());
        return true;
    }
};