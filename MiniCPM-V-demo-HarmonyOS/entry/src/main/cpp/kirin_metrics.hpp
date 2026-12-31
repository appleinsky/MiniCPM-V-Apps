#pragma once

#include "nlohmann/json.hpp"
#include <cstdio>
#include <mutex>
#include <string>
#include <unistd.h>

// A worker publishes counters only. Reading the snapshot never takes the
// inference engine lock (which Qwen holds for the entire generation).
struct KirinMetrics {
    std::string phase = "idle", mode = "cold";
    std::string profile;
    int input = 0, cached = 0, computed = 0, output = 0;
    double prefillMs = 0, decodeTps = 0, hit = -1, acceptance = 0;

    void publish() const {
        std::lock_guard<std::mutex> lock(mutex());
        latest() = *this;
    }
    static std::string json() {
        KirinMetrics m;
        {
            std::lock_guard<std::mutex> lock(mutex());
            m = latest();
        }
        // Same process RSS definition for both engines, including mapped pages.
        long resident = 0;
        if (FILE * f = fopen("/proc/self/statm", "r")) {
            if (fscanf(f, "%*s %ld", &resident) != 1) resident = 0;
            fclose(f);
        }
        const double rss = resident * (double)sysconf(_SC_PAGESIZE) / 1048576.0;
        return nlohmann::json{
            {"profile", m.profile}, {"phase", m.phase}, {"mode", m.mode}, {"input", m.input}, {"cached", m.cached},
            {"computed", m.computed}, {"output", m.output}, {"prefillMs", m.prefillMs},
            {"decodeTps", m.decodeTps}, {"hit", m.hit}, {"acceptance", m.acceptance}, {"rss", rss}
        }.dump();
    }

private:
    static std::mutex & mutex() { static std::mutex mu; return mu; }
    static KirinMetrics & latest() { static KirinMetrics value; return value; }
};
