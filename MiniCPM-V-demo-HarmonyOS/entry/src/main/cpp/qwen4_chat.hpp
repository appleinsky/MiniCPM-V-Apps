#pragma once
#include "ggml_qwen4_phase3.h"
#include "kirin_metrics.hpp"
#include <chrono>
#include <functional>
#include <string>
#include <vector>

extern "C" void ggml_qwen4_app_set_les2(bool enabled);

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
            if (e.contains("profile") && e["profile"].is_object()) {
                const auto & p = e["profile"];
                const auto d = p.value("decPerRd", nlohmann::json::object());
                const auto u = p.value("decUfs", nlohmann::json::object());
                const auto f = p.value("prefTotal", nlohmann::json::object());
                const int rounds = p.value("rounds", 0);
                char timing[448];
                snprintf(timing, sizeof(timing),
                    " | Prefill · CPU MoE %.0f ms · I/O %.0f ms · Stage %.0f ms"
                    " | %d rounds · AR %d · Draft %.1f ms · Verify %.1f ms"
                    " | Verify · I/O %.1f ms · CPU MoE %.1f ms · UFS %.1f reads/round",
                    f.value("moeCpu", 0.), f.value("io", 0.), f.value("stg", 0.),
                    rounds, p.value("arFallbackRounds", 0), p.value("draftMsPerRd", 0.),
                    p.value("verifyMsPerRd", 0.), d.value("io", 0.), d.value("moeCpu", 0.),
                    rounds ? u.value("coldReads", 0.) / rounds : 0.);
                turn.stats += timing;
                if (p.value("dfAttempts", 0) > 0) {
                    const int accepted = p.value("dfAccepted", 0);
                    snprintf(timing, sizeof(timing),
                        " | DFlash2 · Accepted %d/%d · Anchor only %d · Suffix %d",
                        accepted, p.value("dfVerified", 0), p.value("dfAnchorOnly", 0),
                        e.value("suffixRounds", 0));
                    turn.stats += timing;
                    snprintf(timing, sizeof(timing),
                        " | MoE · Prefill %d demand + %d prefetch · Decode %d/%d resident",
                        f.value("coldReads", 0), f.value("prefReads", 0),
                        u.value("cachedExp", 0), u.value("capExp", 0));
                    turn.stats += timing;
                    snprintf(timing, sizeof(timing),
                        " | First hit %d/%d · Decode prefetch %d",
                        p.value("dfFirstHits", 0), p.value("dfAttempts", 0) - p.value("dfAnchorOnly", 0),
                        u.value("prefReads", 0));
                    turn.stats += timing;
                    const int sent = p.value("dfAttempts", 0) - p.value("dfAnchorOnly", 0);
                    snprintf(timing, sizeof(timing),
                        " | Later %d/%d · In %d · Alt %d/%d · Rows %d"
                        " | Chunk %d · Read %.3f ms · Core %.2f · LM %.2f · DF %.2f/%.2f/%.2f",
                        accepted - p.value("dfFirstHits", 0), p.value("dfVerified", 0) - sent,
                        p.value("dfInSet", 0), p.value("dfGain", 0), p.value("dfLoss", 0), p.value("verifyRows", 0),
                        e.value("prefillChunkSize", 0), u.value("avgPreadMs", 0.),
                        d.value("hc", 0.) + d.value("prj", 0.) + d.value("gdn", 0.) + d.value("qsa", 0.),
                        d.value("lm", 0.), d.value("df5L", 0.), d.value("dfLm", 0.), d.value("dfCb", 0.));
                    turn.stats += timing;
                    if (p.value("omokRounds", 0) > 0) {
                        snprintf(timing, sizeof(timing), " | OMOK %d · Next %d · EOS %d · Gates %d · Q8 %d · LM jobs %d | Prefetch used %d · Slots moved %d | Cold ready %d/%d · Merged %d",
                            p.value("omokRounds", 0), p.value("omokChains", 0), p.value("omokTail", 0),
                            p.value("omokGates", 0), p.value("omokExports", 0), p.value("omokLm", 0),
                            p.value("prefUsed", 0), p.value("moves", 0),
                            p.value("earlyCold", 0), p.value("allCold", 0), p.value("joinedCold", 0));
                        turn.stats += timing;
                        snprintf(timing,sizeof(timing),
                            " | Recall %d/%d · Pref HC %.0f · Prj %.0f · GDN %.0f · QSA %.0f · Rtr %.0f · Shared %.0f · Wait %.0f · Res %.0f · PLE %.0f · Head %.0f",
                            p.value("dfBaseSet",0),p.value("dfInSet",0),f.value("hc",0.),f.value("prj",0.),
                            f.value("gdn",0.),f.value("qsa",0.),f.value("rtr",0.),f.value("sh",0.),
                            f.value("moeNpuW",0.),f.value("res",0.),f.value("ple",0.),f.value("lm",0.));
                        turn.stats += timing;
                        snprintf(timing,sizeof(timing),
                            " | Follow %d/%d · Cut %d/%d · Look %d (+%d/-%d)",
                            p.value("laterOk",0),p.value("laterTry",0),p.value("unusedHit",0),
                            p.value("unused",0),p.value("lookTry",0),p.value("lookGain",0),p.value("lookLoss",0));
                        turn.stats += timing;
                    }
                }
            }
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
        // Keep Q8 mHC and the 12 GiB expert window. In fast mode retain
        // both dominant experts and at least six of the eight during decode.
        setenv("LLAMA_LES2_FILTER_MIN", "6", 1);
        setenv("LLAMA_LES2_FILTER_KEEP_TOP", "2", 1);
        setenv("KIRIN_LES_MAX_READ", "2", 1);
        setenv("KIRIN_LES_THREADS", "4", 1);
        setenv("KIRIN_DEC_NPU_MOE", "1", 1);
        setenv("KIRIN_DEC_MOE_PERF", "2", 1);
        setenv("KIRIN_DEC_MOE_MIN_S", "8", 1);
        setenv("KIRIN_DEC_MOE_MIN_EXP", "4", 1);
        setenv("KIRIN_DEC_MOE_MAX_EXP", "8", 1);
        setenv("KIRIN_DEC_MOE_TIER0_ONLY", "1", 1);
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
    bool stream(const std::string & prompt, int limit, bool thinking, bool les2,
                const std::function<void(const std::string &)> & emit, std::string & stats) {
        std::string current = "<|im_start|>user\n" + content(prompt) + "<|im_end|>";
        std::string input;
        for (const auto & h : history) input += h;
        input += current;
        Turn turn{emit};
        ggml_qwen4_app_set_les2(les2);
        const int rc = ggml_qwen4_phase3_chat_stream_session(file.c_str(), input.c_str(), limit,
            thinking ? 1 : 0, 2, session.c_str(), event, &turn);
        if (rc || !turn.done) {
            turn.live.phase = "stopped";
            turn.live.publish();
            return false;
        }
        stats = std::string(les2 ? "LES2" : "Top-8") + " · " + turn.stats;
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