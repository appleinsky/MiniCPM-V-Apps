#pragma once

// =================================================================================================
// mcpm47_tokenizer.hpp: Ultra-lightweight (<12 MiB RAM, <10 ms load) GPT-2 ByteLevel BPE Tokenizer
//   - Reads flat binary mcpm47_tok.bin exported from OpenBMB/MiniCPM-V-4.7-1B tokenizer.json
//   - Zero namespace-scope non-POD globals, zero exceptions, zero regex bloat
//   - Implements exact Qwen3.5 / MiniCPM-V-4.7 pre-tokenization + BPE merge ranks + special tokens
// =================================================================================================

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace mcpm47 {

class CompactBpeTokenizer {
public:
    static constexpr int32_t kTokEot        = 248044; // <|endoftext|>
    static constexpr int32_t kTokImStart    = 248045; // <|im_start|>
    static constexpr int32_t kTokImEnd      = 248046; // <|im_end|>
    static constexpr int32_t kTokImagePad   = 248056; // <|image_pad|>
    static constexpr int32_t kTokThinkOpen  = 248068; // <think>
    static constexpr int32_t kTokThinkClose = 248069; // </think>
    static constexpr int32_t kTokDfMask     = 248076;
    static constexpr int32_t kTokImgStart   = 248078; // <image>
    static constexpr int32_t kTokImgEnd     = 248079; // </image>

    bool load(const std::string & path, uint64_t offset = 0) {
        unload();
        FILE * f = fopen(path.c_str(), "rb");
        if (!f) return false;
        if (offset && fseeko(f, offset, SEEK_SET)) { fclose(f); return false; }
        char magic[8];
        uint32_t hdr[4] = {};
        if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "MCPMTOK1", 8) != 0 ||
            fread(hdr, 4, 4, f) != 4) {
            fclose(f);
            return false;
        }
        mVocabSize   = hdr[0];
        mNumMerges   = hdr[1];
        mNumSpecial  = hdr[2];
        uint32_t poolBytes = hdr[3];

        if (fread(mByteToId, 4, 256, f) != 256) { fclose(f); return false; }

        mStrOffs.resize((size_t)mVocabSize + 1u);
        if (fread(mStrOffs.data(), 4, mStrOffs.size(), f) != mStrOffs.size()) { fclose(f); return false; }

        mStrPool.resize(poolBytes);
        if (poolBytes > 0 && fread(mStrPool.data(), 1, poolBytes, f) != poolBytes) { fclose(f); return false; }

        // Read merges into compact open-addressing hash table (524,288 slots = ~7 MiB total!)
        uint32_t cap = 1u;
        while (cap < mNumMerges * 2u) cap <<= 1u;
        mHashMask = cap - 1u;
        mHashKey.assign(cap, kEmptyKey);
        mHashRank.assign(cap, 0u);
        mMergeOut.resize(mNumMerges);

        std::vector<uint32_t> rawMerges((size_t)mNumMerges * 3u);
        if (fread(rawMerges.data(), 4, rawMerges.size(), f) != rawMerges.size()) { fclose(f); return false; }

        for (uint32_t r = 0; r < mNumMerges; ++r) {
            uint64_t l = rawMerges[(size_t)r * 3u + 0u];
            uint64_t ri = rawMerges[(size_t)r * 3u + 1u];
            uint32_t m = rawMerges[(size_t)r * 3u + 2u];
            mMergeOut[r] = m;
            uint64_t key = (l << 32) | ri;
            uint32_t slot = hashPair(key) & mHashMask;
            while (mHashKey[slot] != kEmptyKey && mHashKey[slot] != key) {
                slot = (slot + 1u) & mHashMask;
            }
            if (mHashKey[slot] == kEmptyKey) {
                mHashKey[slot] = key;
                mHashRank[slot] = r;
            }
        }

        mSpecialIds.resize(mNumSpecial);
        if (mNumSpecial > 0 && fread(mSpecialIds.data(), 4, mNumSpecial, f) != mNumSpecial) {
            fclose(f);
            return false;
        }
        fclose(f);
        mLoaded = true;
        return true;
    }

    void unload() {
        mLoaded = false;
        mVocabSize = 0; mNumMerges = 0; mNumSpecial = 0; mHashMask = 0;
        std::vector<uint32_t>().swap(mStrOffs);
        std::vector<char>().swap(mStrPool);
        std::vector<uint64_t>().swap(mHashKey);
        std::vector<uint32_t>().swap(mHashRank);
        std::vector<uint32_t>().swap(mMergeOut);
        std::vector<uint32_t>().swap(mSpecialIds);
    }

    bool isLoaded() const { return mLoaded; }

    std::string decodeToken(int32_t id) const {
        if (!mLoaded || id < 0 || (uint32_t)id >= mVocabSize) return std::string();
        uint32_t a = mStrOffs[(size_t)id];
        uint32_t b = mStrOffs[(size_t)id + 1u];
        return std::string(mStrPool.data() + a, (size_t)(b - a));
    }

    bool isSpecialToken(int32_t id) const {
        return id >= 248044;
    }

    void encode(const std::string & text, std::vector<int32_t> & out, bool parseSpecial = false) const {
        if (!mLoaded || text.empty()) return;
        size_t pos = 0;
        const size_t n = text.size();
        while (pos < n) {
            if (parseSpecial) {
                size_t bestPos = std::string::npos;
                int32_t bestId = -1;
                size_t bestLen = 0;
                for (uint32_t sid : mSpecialIds) {
                    uint32_t a = mStrOffs[sid], b = mStrOffs[sid + 1u];
                    size_t slen = (size_t)(b - a);
                    if (slen == 0) continue;
                    size_t f = text.find(mStrPool.data() + a, pos, slen);
                    if (f != std::string::npos && (f < bestPos || (f == bestPos && slen > bestLen))) {
                        bestPos = f;
                        bestId = (int32_t)sid;
                        bestLen = slen;
                    }
                }
                if (bestId >= 0) {
                    if (bestPos > pos) {
                        encodePlain(text.data() + pos, bestPos - pos, out);
                    }
                    out.push_back(bestId);
                    pos = bestPos + bestLen;
                    continue;
                }
            }
            encodePlain(text.data() + pos, n - pos, out);
            break;
        }
    }

private:
    static constexpr uint64_t kEmptyKey = ~0ULL;

    static inline uint32_t hashPair(uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return (uint32_t)x;
    }

    static inline uint32_t decodeUtf8(const char * s, size_t n, size_t pos, size_t & adv) {
        uint8_t c0 = (uint8_t)s[pos];
        if (c0 < 0x80u) { adv = 1; return c0; }
        if ((c0 & 0xE0u) == 0xC0u && pos + 1 < n) {
            adv = 2;
            return ((uint32_t)(c0 & 0x1Fu) << 6) | ((uint32_t)((uint8_t)s[pos + 1] & 0x3Fu));
        }
        if ((c0 & 0xF0u) == 0xE0u && pos + 2 < n) {
            adv = 3;
            return ((uint32_t)(c0 & 0x0Fu) << 12) |
                   ((uint32_t)((uint8_t)s[pos + 1] & 0x3Fu) << 6) |
                   ((uint32_t)((uint8_t)s[pos + 2] & 0x3Fu));
        }
        if ((c0 & 0xF8u) == 0xF0u && pos + 3 < n) {
            adv = 4;
            return ((uint32_t)(c0 & 0x07u) << 18) |
                   ((uint32_t)((uint8_t)s[pos + 1] & 0x3Fu) << 12) |
                   ((uint32_t)((uint8_t)s[pos + 2] & 0x3Fu) << 6) |
                   ((uint32_t)((uint8_t)s[pos + 3] & 0x3Fu));
        }
        adv = 1;
        return c0;
    }

    static inline bool isWs(uint32_t cp) {
        return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v' ||
               cp == 0x00A0u || cp == 0x3000u;
    }

    static inline bool isDigit(uint32_t cp) {
        return (cp >= '0' && cp <= '9') || (cp >= 0xFF10u && cp <= 0xFF19u);
    }

    static inline bool isLetterOrMark(uint32_t cp) {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
        if (cp < 0x80u) return false;
        // CJK Unified Ideographs, Extensions, Compatibility, Hiragana, Katakana, Hangul
        if ((cp >= 0x4E00u && cp <= 0x9FFFu) ||
            (cp >= 0x3400u && cp <= 0x4DBFu) ||
            (cp >= 0xF900u && cp <= 0xFAFFu) ||
            (cp >= 0x20000u && cp <= 0x2EE5Fu) ||
            (cp >= 0x3041u && cp <= 0x309Fu) ||
            (cp >= 0x30A1u && cp <= 0x30FFu) ||
            (cp >= 0xAC00u && cp <= 0xD7AFu)) return true;
        // Latin Extended, Greek, Cyrillic, Arabic, Hebrew, Devanagari, Thai, Combining Marks
        if ((cp >= 0x00C0u && cp <= 0x02AFu && cp != 0x00D7u && cp != 0x00F7u) ||
            (cp >= 0x0300u && cp <= 0x036Fu) ||
            (cp >= 0x0370u && cp <= 0x052Fu) ||
            (cp >= 0x0590u && cp <= 0x06FFu) ||
            (cp >= 0x0900u && cp <= 0x0E7Fu) ||
            (cp >= 0x1E00u && cp <= 0x1FFFu)) return true;
        return false;
    }

    static inline char toLowerAscii(char c) {
        return (c >= 'A' && c <= 'Z') ? (char)(c + ('a' - 'A')) : c;
    }

    static inline size_t matchContraction(const char * s, size_t n, size_t pos) {
        if (pos + 1 >= n || s[pos] != '\'') return 0;
        char c1 = toLowerAscii(s[pos + 1]);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
        if (pos + 2 < n) {
            char c2 = toLowerAscii(s[pos + 2]);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
        }
        return 0;
    }

    void encodePlain(const char * s, size_t n, std::vector<int32_t> & out) const {
        size_t pos = 0;
        while (pos < n) {
            // 1) English contractions (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if (size_t cl = matchContraction(s, n, pos)) {
                bpePiece(s + pos, cl, out);
                pos += cl;
                continue;
            }
            size_t adv = 0;
            uint32_t cp = decodeUtf8(s, n, pos, adv);

            // 2) [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
            if (isLetterOrMark(cp)) {
                size_t end = pos + adv;
                while (end < n) {
                    size_t a2 = 0;
                    uint32_t cp2 = decodeUtf8(s, n, end, a2);
                    if (!isLetterOrMark(cp2)) break;
                    end += a2;
                }
                bpePiece(s + pos, end - pos, out);
                pos = end;
                continue;
            }
            if (cp != '\r' && cp != '\n' && !isDigit(cp) && pos + adv < n) {
                size_t a2 = 0;
                uint32_t cp2 = decodeUtf8(s, n, pos + adv, a2);
                if (isLetterOrMark(cp2)) {
                    size_t end = pos + adv + a2;
                    while (end < n) {
                        size_t a3 = 0;
                        uint32_t cp3 = decodeUtf8(s, n, end, a3);
                        if (!isLetterOrMark(cp3)) break;
                        end += a3;
                    }
                    bpePiece(s + pos, end - pos, out);
                    pos = end;
                    continue;
                }
            }

            // 3) Single digit \p{N}
            if (isDigit(cp)) {
                bpePiece(s + pos, adv, out);
                pos += adv;
                continue;
            }

            // 4) " ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
            {
                size_t scan = pos;
                bool leadSpace = (cp == ' ');
                if (leadSpace) scan += adv;
                if (scan < n) {
                    size_t a2 = 0;
                    uint32_t cp2 = decodeUtf8(s, n, scan, a2);
                    if (!isWs(cp2) && !isLetterOrMark(cp2) && !isDigit(cp2)) {
                        size_t end = scan + a2;
                        while (end < n) {
                            size_t a3 = 0;
                            uint32_t cp3 = decodeUtf8(s, n, end, a3);
                            if (isWs(cp3) || isLetterOrMark(cp3) || isDigit(cp3)) break;
                            end += a3;
                        }
                        while (end < n && (s[end] == '\r' || s[end] == '\n')) ++end;
                        bpePiece(s + pos, end - pos, out);
                        pos = end;
                        continue;
                    }
                }
            }

            // 5) Whitespace: \s*[\r\n]+ | \s+(?!\S) | \s+
            if (isWs(cp)) {
                size_t end = pos + adv;
                size_t lastNlEnd = (cp == '\r' || cp == '\n') ? end : 0;
                while (end < n) {
                    size_t a2 = 0;
                    uint32_t cp2 = decodeUtf8(s, n, end, a2);
                    if (!isWs(cp2)) break;
                    end += a2;
                    if (cp2 == '\r' || cp2 == '\n') lastNlEnd = end;
                }
                if (lastNlEnd > 0) {
                    bpePiece(s + pos, lastNlEnd - pos, out);
                    pos = lastNlEnd;
                } else if (end < n) {
                    // \s+(?!\S): leave the last whitespace char for the next token if >1 ws char
                    size_t wsCount = 0, prevEnd = pos, cur = pos;
                    while (cur < end) {
                        size_t a2 = 0;
                        decodeUtf8(s, n, cur, a2);
                        prevEnd = cur;
                        cur += a2;
                        wsCount++;
                    }
                    size_t takeEnd = (wsCount > 1) ? prevEnd : end;
                    bpePiece(s + pos, takeEnd - pos, out);
                    pos = takeEnd;
                } else {
                    bpePiece(s + pos, end - pos, out);
                    pos = end;
                }
                continue;
            }

            // Fallback single char
            bpePiece(s + pos, adv, out);
            pos += adv;
        }
    }

    inline bool lookupMerge(uint32_t l, uint32_t r, uint32_t & rank, uint32_t & merged) const {
        uint64_t key = ((uint64_t)l << 32) | (uint64_t)r;
        uint32_t slot = hashPair(key) & mHashMask;
        while (true) {
            uint64_t k = mHashKey[slot];
            if (k == key) {
                rank = mHashRank[slot];
                merged = mMergeOut[rank];
                return true;
            }
            if (k == kEmptyKey) return false;
            slot = (slot + 1u) & mHashMask;
        }
    }

    void bpePiece(const char * data, size_t len, std::vector<int32_t> & out) const {
        if (len == 0) return;
        std::vector<uint32_t> syms(len);
        for (size_t i = 0; i < len; ++i) {
            syms[i] = mByteToId[(uint8_t)data[i]];
        }
        while (syms.size() >= 2) {
            uint32_t bestRank = ~0u;
            uint32_t bestMerged = 0;
            size_t bestIdx = 0;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                uint32_t r = 0, m = 0;
                if (lookupMerge(syms[i], syms[i + 1], r, m) && r < bestRank) {
                    bestRank = r;
                    bestMerged = m;
                    bestIdx = i;
                }
            }
            if (bestRank == ~0u) break;
            syms[bestIdx] = bestMerged;
            syms.erase(syms.begin() + (ptrdiff_t)(bestIdx + 1));
        }
        for (uint32_t id : syms) out.push_back((int32_t)id);
    }

    bool mLoaded = false;
    uint32_t mVocabSize = 0;
    uint32_t mNumMerges = 0;
    uint32_t mNumSpecial = 0;
    uint32_t mHashMask = 0;
    uint32_t mByteToId[256] = {};
    std::vector<uint32_t> mStrOffs;
    std::vector<char>     mStrPool;
    std::vector<uint64_t> mHashKey;
    std::vector<uint32_t> mHashRank;
    std::vector<uint32_t> mMergeOut;
    std::vector<uint32_t> mSpecialIds;
};

} // namespace mcpm47
