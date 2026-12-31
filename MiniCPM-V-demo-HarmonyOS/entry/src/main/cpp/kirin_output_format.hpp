#pragma once
#include <string>

// A clipped reply can turn an analogy into the subject of later
// rewrites. Carry only a short user-provided definition term. Reject
// markup, numbers and partial UTF-8, never mine replies.
inline std::string definitionTerm(const std::string & input) {
    if (input.size() > 256 || input.find_first_of("\r\n<>") != std::string::npos) return {};
    const auto pos = input.find("什么是");
    if (pos == std::string::npos) return {};
    const auto first = pos + sizeof("什么是") - 1;
    auto end = input.size();
    for (auto mark : {"，", "。", "？", "！", "；", "?", ",", "."}) {
        const auto next = input.find(mark, first);
        if (next < end) end = next;
    }
    const auto n = end - first;
    if (n < 6 || n > 36 || n % 3) return {};
    for (size_t i = first; i < end; i += 3) {
        const unsigned char a = input[i], b = input[i+1], c = input[i+2];
        if (a < 0xe4 || a > 0xe9 || (a == 0xe4 && b < 0xb8) ||
            (b & 0xc0) != 0x80 || (c & 0xc0) != 0x80) return {};
    }
    return input.substr(first, n);
}

// A short numeric question may have only a single target decision.
// Use this to select native weights, never to derive an answer or width.
inline bool numericRequest(const std::string & input) {
    const auto at = input.rfind("<|im_start|>user\n");
    const auto pos = at == std::string::npos ? 0 : at;
    for (const char * cue : {"只回答阿拉伯数字", "只输出阿拉伯数字", "只回答数字", "只输出数字"})
        if (input.find(cue, pos) != std::string::npos) return true;
    return false;
}
inline bool explicitReuse(const std::string & request) {
    for (const char * word : {"原文", "原样", "重复", "复述", "照抄", "引用", "逐字",
                              "再说一遍", "重发", "copy", "repeat", "quote", "verbatim"}) {
        for (size_t at = request.find(word); at != std::string::npos; at = request.find(word, at + 1)) {
            bool negated = false;
            for (const char * no : {"不要", "不用", "不必", "无需", "禁止", "省略", "避免", "别", "勿"}) {
                const size_t n = std::char_traits<char>::length(no);
                if (at >= n && !request.compare(at - n, n, no)) { negated = true; break; }
            }
            if (!negated) return true;
        }
    }
    return false;
}

// Only inspect the preceding assistant span. A topic injected in the
// previous user header is not evidence that the response stayed on topic.
// The short form is only used for matching, never as generated content.
inline bool replyMentionsTopic(const std::string & turn, const std::string & topic) {
    if (topic.empty()) return false;
    constexpr char role[] = "<|im_start|>assistant\n";
    const auto at = turn.rfind(role);
    if (at == std::string::npos) return false;
    const auto begin = at + sizeof(role) - 1;
    if (turn.find(topic, begin) != std::string::npos) return true;
    const auto pos = topic.rfind("的");
    if (pos == std::string::npos || topic.size() < pos + 9) return false;
    return turn.find(topic.substr(pos + 3), begin) != std::string::npos;
}

inline bool refersToTopic(const std::string & input) {
    if (explicitReuse(input)) return false;
    for (auto reset : {"换个话题", "换一个话题", "新话题", "另外", "改讲", "改为讲", "改成讲",
                       "不要再", "无关", "什么是", "关于", "围绕", "以“"})
        if (input.find(reset) != std::string::npos) return false;
    for (auto link : {"上面", "上述", "前面", "刚才", "这些", "这几", "把这", "将这", "接着", "继续",
                      "换成", "再换", "改写", "改成", "举个例", "再举", "再讲", "总结一下"})
        if (input.find(link) != std::string::npos) return true;
    // Only carry across a bare format request, not a named new subject.
    for (auto stem : {"出一道", "设计一道", "写一个", "来一个", "给一个"}) {
        if (input.find(stem) != 0) continue;
        const auto at = std::char_traits<char>::length(stem);
        for (auto form : {"例子", "练习", "测验", "小测验", "课堂小测验", "选择题", "判断题", "故事", "比喻"})
            if (input.find(form, at) == at) return true;
    }
    return false;
}

// -1 means free text, 0 a single unsigned integer, positive a digit count.
// Match only explicit final output instructions. No answer is extracted here.
// A prefix instruction must describe a single literal, including its
// width. Reject additional fields, transformations and conflicting widths.
inline int literalDigitWidth(const std::string & prompt) {
    if (prompt.empty() || prompt.size() > 128) return -1;
    const auto split = prompt.find_last_not_of("0123456789");
    if (split == std::string::npos || split + 1 == prompt.size()) return -1;
    const size_t width = prompt.size() - split - 1;
    if (width > 32) return -1;
    auto head = prompt.substr(0, split + 1);
    if (head.back() == ':') head.pop_back();
    else if (head.size() >= 3 && head.compare(head.size()-3, 3, "：") == 0) head.resize(head.size()-3);
    else return -1;
    for (const auto * suffix : {"，不要加标点", "，不要解释"}) {
        const auto n = std::char_traits<char>::length(suffix);
        if (head.size() >= n && head.compare(head.size()-n, n, suffix) == 0) {
            head.resize(head.size()-n);
            break;
        }
    }
    const char * cn[] = {"一","二","三","四","五","六","七","八","九","十"};
    for (const auto * prefix : {"只原样输出下面这", "请原样输出以下", "原样复制以下", "只输出以下"}) {
        if (head.rfind(prefix, 0)) continue;
        const auto spec = head.substr(std::char_traits<char>::length(prefix));
        for (const auto * field : {"位数字", "位编号"})
            if (spec == std::to_string(width) + field ||
                (width <= 10 && spec == std::string(cn[width-1]) + field)) return int(width);
    }
    return -1;
}

inline int integerFormat(const std::string & prompt) {
    const int copied = literalDigitWidth(prompt);
    if (copied > 0) return copied;
    const auto end = prompt.find_last_not_of(" \t\r\n.!?");
    if (end == std::string::npos) return -1;
    auto tail = prompt.substr(0, end + 1);
    if (tail.size() >= 3 && tail.compare(tail.size() - 3, 3, "。") == 0) tail.resize(tail.size() - 3);
    const auto pos = tail.rfind("只");
    if (pos == std::string::npos || tail.size() - pos > 60) return -1;
    // Exclude negatives and quoted examples inside other instructions.
    if (pos && tail[pos-1] != ' ' && tail[pos-1] != '\n' && tail[pos-1] != ',' &&
        tail[pos-1] != '?' && tail[pos-1] != '.' && tail[pos-1] != ':' &&
        (pos < 3 || (tail.compare(pos-3, 3, "，") && tail.compare(pos-3, 3, "？") &&
                     tail.compare(pos-3, 3, "。") && tail.compare(pos-3, 3, "：")))) return -1;
    auto fmt = tail.substr(pos);
    if (fmt.find("只输出") != 0 && fmt.find("只回答") != 0 && fmt.find("只返回") != 0) return -1;
    fmt.erase(0, std::string("只输出").size());
    // The width can belong to the question instead of the final
    // instruction. Only bind a single, explicitly named identifier.
    if (fmt == "数字" && pos <= 96) {
        const auto question = tail.substr(0, pos);
        const auto unit = question.find("位");
        if (unit != std::string::npos && unit && question.rfind("位") == unit &&
            question.find("和") == std::string::npos && question.find("与") == std::string::npos &&
            question.find("或") == std::string::npos && question.find("第") == std::string::npos) {
            const auto after = question.substr(unit);
            if (after == "位数字是什么？" || after == "位编号是什么？" ||
                after == "位数字是多少？" || after == "位编号是多少？") {
                const char * names[] = {"一","二","三","四","五","六","七","八","九","十"};
                if (unit >= 3 && (unit == 3 || (unit >= 6 && !question.compare(unit-6, 3, "的")))) {
                    for (int i = 0; i < 10; ++i)
                        if (!question.compare(unit-3, 3, names[i])) return i + 1;
                }
                if (unit == 1 || (unit >= 4 && !question.compare(unit-4, 3, "的"))) {
                    char c = question[unit-1];
                    if (c >= '1' && c <= '9') return c - '0';
                }
            }
        }
    }
    if (fmt == "一个非负整数" || (fmt == "阿拉伯数字" && tail.find("第几") != std::string::npos)) return 0;
    // Restrict an explicit replacement only when it names a single integer.
    if (fmt == "新数字" && pos < 128) {
        auto start = tail.find_first_of("0123456789");
        if (start == std::string::npos || !start || start >= pos) return -1;
        const auto stop = tail.find_first_not_of("0123456789", start);
        if (stop - start > 32 || tail.find_first_of("0123456789", stop) != std::string::npos)
            return -1;
        if ((tail.substr(stop, pos - stop) == "，" || tail.substr(stop, pos - stop) == ",") &&
            (tail[start-1] == ' ' || (start >= 3 && !tail.compare(start-3, 3, "为"))))
            return int(stop - start);
    }
    const auto unit = fmt.find("位");
    if (unit == std::string::npos || !unit || unit > 3) return -1;
    const auto field = fmt.substr(unit + std::string("位").size());
    if (field != "数字" && field != "编号" && field != "工单编号" &&
        field != "验证码" && field != "数字编号" && field != "阿拉伯数字") return -1;
    const auto n = fmt.substr(0, unit);
    const char * cn[] = {"一","二","三","四","五","六","七","八","九","十"};
    for (int i = 0; i < 10; ++i) if (n == cn[i]) return i + 1;
    if (n.size() > 2 || n[0] == '0' || n.find_first_not_of("0123456789") != std::string::npos) return -1;
    const int count = std::stoi(n);
    return count <= 32 ? count : -1;
}

// For a multiline ID lookup, put a uniquely matching source line next to
// the question. Never select a number or bypass target inference. Ambiguous
// matches, very long lines, and other tasks retain the unmodified prompt.
inline constexpr char kExcerptLead[] = "相关原文摘录：「";
inline std::string groundIdentifier(const std::string & prompt, int digits) {
    if (digits <= 0 || prompt.size() < 512) return prompt;
    const auto last = prompt.rfind('\n');
    if (last == std::string::npos || prompt.size() - last > 256) return prompt;
    const auto question = prompt.substr(last + 1);
    auto end = question.rfind("只");
    if (end == std::string::npos || question.find("编号", end) == std::string::npos) return prompt;
    const auto body = prompt.substr(0, last);
    size_t match = std::string::npos;
    for (size_t i = 0; i + 12 <= end; ++i) {
        // Four consecutive basic CJK ideographs.
        bool han = true;
        for (size_t j = i; j < i + 12; j += 3) {
            const auto lead = (unsigned char)question[j];
            if (lead < 0xe4 || lead > 0xe9 || (lead == 0xe4 && (unsigned char)question[j+1] < 0xb8)) han = false;
        }
        if (!han) continue;
        const auto phrase = question.substr(i, 12);
        const auto where = body.find(phrase);
        if (where == std::string::npos || body.find(phrase, where + 1) != std::string::npos) continue;
        const auto prev = body.rfind('\n', where);
        const size_t start = prev == std::string::npos ? 0 : prev + 1;
        if (match != std::string::npos && match != start) return prompt;
        match = start;
    }
    if (match == std::string::npos) return prompt;
    const auto finish = prompt.find('\n', match);
    if (finish - match > 256) return prompt;
    auto line = prompt.substr(match, finish - match);
    if (line.find("编号") == std::string::npos || line.find_first_of("0123456789") == std::string::npos)
        return prompt;
    return body + "\n" + kExcerptLead + line + "」\n" + question;
}

// A stop may arrive several tokens after an unmatched Markdown opener.
// Only flag an unfinished span. Keep code, numeric and punctuated tails out.
// Closing pairs, escaped stars, rules, and inline code are not evidence.
inline bool danglingStrongOpener(const std::string & line) {
    const auto end = line.find_last_not_of(" \t\r");
    if (end == std::string::npos || end < 1 || line.find("**") == std::string::npos ||
        line.find('`') != std::string::npos) return false;
    size_t start = std::string::npos;
    for (size_t i = 0; i <= end;) {
        if (line[i] == '\\') { i += 2; continue; }
        if (line[i] != '*') { ++i; continue; }
        const auto begin = i;
        while (i <= end && line[i] == '*') ++i;
        if (i - begin == 2) start = start == std::string::npos ? i : std::string::npos;
        else if (i > end) return false;
    }
    if (start == std::string::npos) return false;
    if (start > end) return true;
    const unsigned char c = line[end];
    if (c < 128) return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    for (const auto * p : {"。", "！", "？", "…", "”", "」"})
        if (end >= 2 && line.compare(end-2, 3, p) == 0) return false;
    return true;
}

inline std::string takeStreamUtf8(std::string & pending) {
    std::string out;
    size_t i = 0;
    while (i < pending.size()) {
        const unsigned char lead = pending[i];
        if (lead < 0x80) {
            out += pending[i++];
            continue;
        }
        const size_t width = lead < 0xc2 || lead > 0xf4 ? 0 :
                             lead < 0xe0 ? 2 : lead < 0xf0 ? 3 : 4;
        size_t n = 1;
        while (n < width && i + n < pending.size()) {
            const unsigned char c = pending[i + n];
            if ((c & 0xc0) != 0x80) break;
            if (n == 1 && ((lead == 0xe0 && c < 0xa0) || (lead == 0xed && c >= 0xa0) ||
                           (lead == 0xf0 && c < 0x90) || (lead == 0xf4 && c >= 0x90))) break;
            ++n;
        }
        if (n == width) out.append(pending, i, n);
        else if (n < width && i + n == pending.size()) break;
        else out += "\xef\xbf\xbd";
        i += n;
    }
    pending.erase(0, i);
    return out;
}

// A BPE piece can carry visible bytes followed by the first bytes of a
// different scalar. On the last generation slot that suffix would survive
// in KV but not in the rendered conversation. Never truncate a token.
inline bool incompleteUtf8Piece(std::string piece) {
    if (piece.empty() || (unsigned char)piece.back() < 0x80) return false;
    takeStreamUtf8(piece);
    return !piece.empty();
}

// Quoted dialogue can switch scripts mid-sentence. A trailing ASCII
// word is not evidence of completion when the quote is still open.
// Only reconsider Chinese prose, leaving code and closed quotations alone.
inline bool danglingDialogue(const std::string & line) {
    const auto end = line.find_last_not_of(" \t");
    if (end == std::string::npos || line.find_first_of("`|<>\\") != std::string::npos) return false;
    const char last = line[end];
    if (!((last >= 'a' && last <= 'z') || (last >= 'A' && last <= 'Z'))) return false;
    auto begin = line.rfind("“");
    if (begin == std::string::npos || line.find("”", begin) != std::string::npos) {
        bool inside = false;
        for (size_t i = 0; i < end; ++i) {
            if (line[i] == '"') { inside = !inside; begin = i; }
        }
        if (!inside) return false;
    }
    if (begin < 3 || line.compare(begin - 3, 3, "：") != 0) return false;
    int han = 0;
    for (size_t i = begin + 1; i + 2 < end; ++i) {
        const auto * p = reinterpret_cast<const unsigned char *>(line.data() + i);
        if (p[0] >= 0xe4 && p[0] <= 0xe9 && (p[0] != 0xe4 || p[1] >= 0xb8) &&
            (p[1] & 0xc0) == 0x80 && (p[2] & 0xc0) == 0x80) ++han;
    }
    return han >= 3;
}

inline bool unclosedExplanation(const std::string & line) {
    const auto open = line.rfind("（");
    if (open == std::string::npos || open < 6 || line.find("）", open) != std::string::npos ||
        line.find_first_of("`|") != std::string::npos || line.front() == '#') return false;
    // Full routing may also stop partway through an explanation.
    // Check the final Han character independently of the LES2 path.
    const auto * p = reinterpret_cast<const unsigned char *>(line.data() + line.size() - 3);
    const bool han = p[0] >= 0xe4 && p[0] <= 0xe9 && (p[0] > 0xe4 || p[1] >= 0xb8) &&
                     (p[1] & 0xc0) == 0x80 && (p[2] & 0xc0) == 0x80;
    return han || line.back() == '"' || line.compare(line.size()-3, 3, "”") == 0;
}

// On long LES2 prose, a lone Han ending after a clause break can be
// truncated even without a dangling conjunction. Only reconsider the stop
// on the final replay row. Preserve headings, code and ordinary list items.
inline bool unfinishedProse(const std::string & line) {
    const auto at = line.find_first_not_of(" \t");
    if (at == std::string::npos || line.size() < at + 6 ||
        line.find('`') != std::string::npos || line[at] == '#' || line[at] == '|' ||
        line[at] == '>' || (line[at] >= '0' && line[at] <= '9')) return false;
    const auto * p = reinterpret_cast<const unsigned char *>(line.data() + line.size() - 3);
    if (p[0] < 0xe4 || p[0] > 0xe9 || (p[1] & 0xc0) != 0x80 || (p[2] & 0xc0) != 0x80 ||
        (p[0] == 0xe4 && p[1] < 0xb8)) return false;
    const auto left = line.rfind("（"), right = line.rfind("）");
    if (left != std::string::npos && (right == std::string::npos || left > right)) return true;
    if (line[at] == '-' || line.compare(at, 2, "* ") == 0) return false;
    // A new paragraph can end before its first punctuation mark.
    // Require both a connective and an unfinished predicate. Never
    // apply this to a bare answer, heading, quotation or list item.
    if (line.size() >= at + 12 && line.size() <= at + 48 &&
        (!line.compare(at, 3, "但") || !line.compare(at, 6, "然而") ||
         !line.compare(at, 6, "可是") || !line.compare(at, 6, "不过"))) {
        for (const char * part : {"如", "只", "却", "仍", "并没", "并不", "还没", "正在", "试图", "想要"}) {
            const auto n = std::char_traits<char>::length(part);
            if (!line.compare(line.size() - n, n, part)) return true;
        }
    }
    // An emphasized label followed by unpunctuated prose is not a
    // standalone answer heading. Leave short field values alone.
    if (line.compare(at, 2, "**") == 0) {
        const auto label = line.find("：**", at + 2);
        if (label != std::string::npos && line.size() - label >= 5 + 18) return true;
    }
    for (const char * mark : {"，", "。", "！", "？", "；"}) {
        auto pos = line.rfind(mark);
        if (pos != std::string::npos && pos >= at + 6) return true;
    }
    return false;
}

// Short multi-clause explanations can break after a verb and a
// modifier. Review only a still-open Chinese clause, and only on the
// existing LES2 stop replay. A full target decision may still end it.
inline bool shortOpenProse(const std::string & line, size_t generated) {
    if (generated < 24 || generated >= 40 || !unfinishedProse(line)) return false;
    const auto comma = line.rfind("，");
    if (comma == std::string::npos || line.size() < comma + 15 ||
        line.find_first_of("\r\n") != std::string::npos) return false;
    const auto at = line.find_first_not_of(" \t");
    if (line[at] == '-' || line[at] == '*' || line.find("：", comma) != std::string::npos)
        return false;
    for (const char * verb : {"把", "将", "让", "被"}) {
        const auto p = line.rfind(verb);
        if (p != std::string::npos && p > comma && line.size() - p == 6) return true;
    }
    return false;
}

// A promise of an explanation can be grammatically complete, yet
// contain no answer. This only enables the bounded target recheck.
// Keep this narrow. A second sentence, a quote after a colon,
// or a line of actual content disqualifies a long introduction.
inline bool promisedBody(const std::string & text) {
    if (text.size() < 24 || text.size() > 320 ||
        text.find_first_of("\r\n") != std::string::npos) return false;
    if (text.rfind("好的，下面是", 0) && text.rfind("下面是", 0) &&
        text.rfind("以下是", 0) && text.rfind("当然，以下是", 0)) return false;
    if (text.find_first_of(":.!?") != std::string::npos) return false;
    for (const char * mark : {"。", "！", "？", "：", "；"}) {
        const auto at = text.find(mark);
        if (at != std::string::npos && at + 3 < text.size()) return false;
    }
    for (const char * kind : {"对话", "问答", "故事", "示例", "测验", "建议", "讲稿"})
        if (text.find(kind) != std::string::npos &&
            text.find("建议，") == std::string::npos) return true;
    return false;
}

inline bool introductionOnly(const std::string & text) {
    if (text.size() > 150 || text.find_first_of("\n\r0123456789") != std::string::npos)
        return false;
    if (text.rfind("好的", 0) && text.rfind("当然", 0) && text.rfind("下面", 0) &&
        text.rfind("我来", 0) && text.rfind("接下来", 0)) return false;
    const auto colon = text.find("：");
    if (colon != std::string::npos && colon + 3 < text.size()) return false;
    const auto stop = text.find("。");
    if (stop != std::string::npos && stop + 3 < text.size()) return false;
    // Repeated preambles can stop before the first body text. A bare
    // comma following an announcement is not a complete short answer.
    if (text.size() >= 3 && !text.compare(text.size()-3, 3, "，") &&
        (text.find("我们用") != std::string::npos || text.find("我用") != std::string::npos) &&
        (text.find("解释") != std::string::npos || text.find("说明") != std::string::npos ||
         text.find("介绍") != std::string::npos)) return true;
    // A short promise can omit its subject. Exclude completed changes
    // and a result supplied after the announcement.
    if (text.find("我们把") != std::string::npos || text.find("我会把") != std::string::npos ||
        text.rfind("好的，把", 0) == 0 || text.rfind("当然，把", 0) == 0) {
        for (auto action : {"改成", "换成", "变成", "编成", "整理成", "写成", "转换为"}) {
            const auto at = text.find(action);
            if (at != std::string::npos && text.compare(at + std::char_traits<char>::length(action), 3, "了"))
                return true;
        }
    }
    for (auto cue : {"我们来", "我们继续用", "我们总结", "我来解释", "我来介绍", "分几点", "以下是", "下面是",
                     "分别说明", "逐一解释", "逐项解释", "分步说明"}) {
        if (text.find(cue) != std::string::npos) return true;
    }
    return false;
}

// A multiple-choice question followed by only the first option is
// unfinished even when that option contains no internal punctuation.
// Only consider an unclosed line immediately following the question.
// A long response may announce a list of choices and stop at a
// bare marker on the next line. Do not treat a one-character answer,
// a completed list, or a value following an answer label as a heading.
inline bool strandedChoice(const std::string & text) {
    const auto promise = text.find("选项");
    const auto line = text.find_last_of("\r\n");
    if (promise == std::string::npos || line == std::string::npos ||
        promise >= line || text.size() != line + 4) return false;
    if (text.find("逐项") > promise && text.find("解释每") > promise &&
        text.find("以下") > promise && text.find("下面") > promise) return false;
    const auto tail = text.substr(line + 1);
    if (std::string("一二三四五六七八九十").find(tail) == std::string::npos) return false;
    const auto before = text.substr(promise, line - promise);
    if (before.find("？") == std::string::npos && before.find('?') == std::string::npos)
        return false;
    for (const char * mark : {"答案", "答：", "答:", "结果", "A.", "A、", "A)", "一、", "1."})
        if (before.find(mark) != std::string::npos) return false;
    return true;
}

inline bool firstOptionOnly(const std::string & text) {
    const auto line = text.find_last_of("\r\n");
    if (line == std::string::npos) return false;
    const auto at = text.find_first_not_of(" \t*-", line+1);
    if (at == std::string::npos || text[at] != 'A' ||
        (text.compare(at+1, 2, ". ") && text.compare(at+1, 2, ") ") &&
         text.compare(at+1, 3, "、") && text.compare(at+1, 3, "．"))) return false;
    const auto q = text.find_last_not_of(" \t\r\n*", line);
    if (q == std::string::npos || (text[q] != '?' && (q < 2 || text.compare(q-2, 3, "？"))))
        return false;
    const auto prev = text.find_last_of("\r\n", q);
    const auto start = prev == std::string::npos ? 0 : prev+1;
    const auto question = text.substr(start, q - start + 1);
    return question.find("哪") != std::string::npos || question.find("选择") != std::string::npos ||
           question.find("Which ") != std::string::npos;
}

// Only a review hint. Keep explicit units, finished questions, short
// numeric responses and standalone counts eligible for a normal stop.
inline bool unfinishedQuestion(const std::string & line) {
    if (line.find("，") == std::string::npos && line.find("：") == std::string::npos)
        return false;
    // A stranded adverb after a clause separator still needs a verb.
    for (const char * word : {"直接", "继续", "正在", "需要", "可以", "应该", "通过", "为了"}) {
        const auto n = std::char_traits<char>::length(word);
        if (line.size() >= n && line.compare(line.size()-n, n, word) == 0) return true;
    }
    for (const char * q : {"几", "多少"}) {
        auto at = line.rfind(q);
        if (at == std::string::npos) continue;
        const auto last = line.substr(at + std::char_traits<char>::length(q));
        if (last == "个" || last == "本" || last == "张" || last == "件" ||
            last == "位" || last == "项" || last == "条" || last == "种") return true;
    }
    return false;
}

// The stream emits U+FFFD for malformed interior bytes. Consider that
// exact rendering only for the active session, never a shared checkpoint.
// A dangling partial scalar is not proof of an identical history.
inline bool adoptRenderedPrefix(std::string & live, const std::string & prompt, bool sameSession) {
    if (!sameSession || live.empty() || prompt.compare(0, live.size(), live) == 0 ||
        prompt.find("\xef\xbf\xbd") == std::string::npos) return false;
    auto pending = live;
    auto shown = takeStreamUtf8(pending);
    if (!pending.empty() || shown.size() >= prompt.size() ||
        prompt.compare(0, shown.size(), shown) != 0) return false;
    live.swap(shown);
    return true;
}
