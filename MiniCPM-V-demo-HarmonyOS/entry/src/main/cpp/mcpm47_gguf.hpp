#pragma once

#include "gguf.h"
#include <cstdint>
#include <string>
#include <sys/stat.h>

// The runtime reads directly from the same page-aligned GGUF for all banks.
// Standalone weights remain usable for installations predating the OBS model.
struct Mcpm47Banks {
    std::string path;
    uint64_t layers = 0, head = 0, embedding = 0, vision = 0, tokenizer = 0, markov1 = 0, markov2 = 0;

    bool inspect(const std::string & file) {
        if (file.empty()) return true;
        struct stat st{};
        if (stat(file.c_str(), &st) || !S_ISREG(st.st_mode)) return false;
        auto * ctx = gguf_init_from_file(file.c_str(), {true, nullptr});
        if (!ctx) return false;
        const uint64_t base = gguf_get_data_offset(ctx);
        const uint64_t size = st.st_size;
        uint64_t next = base;
        auto check = [&](const char * name, size_t bytes, uint64_t & off, ggml_type type = GGML_TYPE_I8) {
            const auto id = gguf_find_tensor(ctx, name);
            if (id < 0 || gguf_get_tensor_type(ctx, id) != type ||
                gguf_get_tensor_size(ctx, id) != bytes || gguf_get_tensor_offset(ctx, id) != next - base ||
                next > size || bytes > size - next) return false;
            off = next;
            next += (bytes + 4095u) & ~size_t(4095u);
            return true;
        };
        bool ok = gguf_get_version(ctx) == 3 && gguf_get_alignment(ctx) == 4096 &&
            gguf_get_n_tensors(ctx) == 7 && check("kirin.layers_dspark", 419622912, layers) &&
            check("kirin.output_w4", 128133128, head) &&
            check("token_embd.weight", 508096512, embedding, GGML_TYPE_F16) &&
            check("kirin.vision_s8", 561873408, vision) && check("kirin.tokenizer", 5808285, tokenizer) &&
            check("kirin.markov_w1", 127024128, markov1) && check("kirin.markov_w2", 32748416, markov2) &&
            next == size;
        gguf_free(ctx);
        if (ok) path = file;
        return ok;
    }

    std::string source(const std::string & dir, const char * name) const {
        return path.empty() ? dir + "/" + name : path;
    }
};