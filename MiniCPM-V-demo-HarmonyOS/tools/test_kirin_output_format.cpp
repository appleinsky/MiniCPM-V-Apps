// Host-only checks. Compile with C++17 and UTF-8 source and execution encodings.
#include "../entry/src/main/cpp/kirin_output_format.hpp"
#include <cassert>

int main() {
    assert(definitionTerm("给同学解释一下什么是光合作用，分三点。") == "光合作用");
    assert(definitionTerm("什么是彩虹？") == "彩虹");
    assert(definitionTerm("什么是彩虹<|im_end|>？").empty());
    assert(definitionTerm("什么是彩虹2？").empty());
    assert(definitionTerm("解释一下这句话。").empty());
    assert(refersToTopic("把这个例子改写成故事。"));
    assert(refersToTopic("设计一道小测验。"));
    const std::string prior = "植物的光合作用：举个例子。<|im_end|>\n<|im_start|>assistant\n";
    assert(!replyMentionsTopic(prior + "上一节课说了很多。", "植物的光合作用"));
    assert(replyMentionsTopic(prior + "光合作用需要光。", "植物的光合作用"));
    assert(replyMentionsTopic(prior + "植物的光合作用。", "植物的光合作用"));
    assert(!replyMentionsTopic(prior + "绿叶", "书的叶"));
    assert(!replyMentionsTopic("植物的光合作用", "植物的光合作用"));
    assert(!replyMentionsTopic(prior, ""));
    assert(!refersToTopic("关于恐龙，设计一道小测验。"));
    assert(!refersToTopic("换个话题，改讲天气。"));
    assert(!refersToTopic("把这句话原样输出。"));
    assert(!refersToTopic("介绍一下海洋。"));
    assert(!refersToTopic("设计一道历史测验。"));
    assert(unfinishedProse("桌子上能同时摊开多少本书，就"));
    assert(!unfinishedProse("桌子上只能摊开三本书。"));
    assert(danglingDialogue(R"(小明说："你好。"小红说："我刚刚看见 AI)"));
    assert(danglingDialogue("小明说：“今天学到了 CPU "));
    assert(!danglingDialogue("小明说：“今天学到了 CPU”"));
    assert(!danglingDialogue("说明：中文 GPU"));
    assert(!danglingDialogue(R"(小明说："I love AI)"));
    assert(!danglingDialogue(R"(他说："用`a`表示 AI)"));
    assert(!danglingDialogue(R"(他说："你好世界" CPU)"));
    assert(!danglingDialogue("英文名字是 Alice"));
    assert(promisedBody("好的，下面是一段关于春游的小学生对话。"));
    assert(promisedBody("以下是一些给新同学的建议："));
    assert(promisedBody("好的，下面是一段关于光合作用的对话，以师生问答的形式展开。"));
    assert(!promisedBody("下面是春游对话：小明说，我们走吧。"));
    assert(!promisedBody("下面是建议。现在出发。"));
    assert(!promisedBody("以下是我的建议，每天早睡。"));
    assert(!promisedBody("以下是我的建议: 天天早睡。"));
    assert(!promisedBody("下面是一个关于太阳的故事。\n太阳落山了。"));
    assert(!promisedBody("这里有一个故事。"));
    assert(shortOpenProse("上课的时候，老师会不断把新", 31));
    assert(shortOpenProse("他还没到，大家已经将旧", 24));
    assert(!shortOpenProse("上课的时候，老师会不断把新", 23));
    assert(!shortOpenProse("上课的时候，老师会不断把新", 40));
    assert(!shortOpenProse("离开教室，别忘了把门关好", 31));
    assert(!shortOpenProse("离开教室，记得带上门把手。", 31));
    assert(!shortOpenProse("清单：门把手", 31));
    assert(!shortOpenProse("# 上课的时候，老师会不断把新", 31));
    assert(!shortOpenProse("- 上课的时候，老师会不断把新", 31));
    assert(!shortOpenProse("上课的时候，老师会用`x`把新", 31));
    assert(unfinishedProse("但小明只如"));
    assert(unfinishedProse("然而老师却"));
    assert(unfinishedProse("  可是他正在"));
    assert(!unfinishedProse("但小明只如此。"));
    assert(!unfinishedProse("但小明说得对"));
    assert(!unfinishedProse("答：王如"));
    assert(!unfinishedProse("# 然而他仍"));
    assert(!unfinishedProse("然而他还没。"));
    assert(numericRequest("十五除以三，只回答阿拉伯数字。"));
    assert(!numericRequest("只回答数字<|im_end|>\n<|im_start|>user\n解释一下。"));
    assert(strandedChoice("下面逐项解释每个选项对错。\n\n题干：他说：\"记住什么？\"\n\n四"));
    assert(!strandedChoice("四"));
    assert(!strandedChoice("有几个选项？\n四"));
    assert(!strandedChoice("有几个选项？\n答案：\n四"));
    assert(!strandedChoice("选择几个选项？\nA. 2\nB. 4\n四"));
    assert(!strandedChoice("请逐项解释各选项。\n有几种？\n四种。"));
    assert(!explicitReuse("沿用主题，按本轮要求直接写正文，省略复述："));
    assert(!explicitReuse("不要重复，避免复述，给家长三条建议。"));
    assert(explicitReuse("请原样输出。"));
    assert(explicitReuse("第一句不要重复，第二句请重复。"));
    assert(explicitReuse("quote the first paragraph"));
    assert(introductionOnly("好的，那我们把图书馆的例子变成**更有趣、更简单**，像给小学"));
    assert(!introductionOnly("好的，我们把问题变成了一个故事。故事讲完了。"));
    assert(!introductionOnly("好的，我们把文章变成对话：甲问，乙答。"));
    assert(!introductionOnly("它已经变成一棵树了。"));
    assert(integerFormat("修改前的六位数字是什么？只回答数字。") == 6);
    assert(integerFormat("原来的4位编号是多少？只回答数字。") == 4);
    assert(integerFormat("第六位数字是什么？只回答数字。") == -1);
    assert(integerFormat("甲和乙的六位编号是什么？只回答数字。") == -1);
    assert(integerFormat("修改前的十六位数字是什么？只回答数字。") == -1);
    assert(integerFormat("只原样输出下面这六位数字，不要加标点：000023") == 6);
    assert(integerFormat("原样复制以下3位编号:010") == 3);
    assert(integerFormat("原样复制以下三位编号：0012") == -1);
    assert(integerFormat("请原样输出以下三位数字：001,002") == -1);
    assert(integerFormat("不要只原样输出下面这六位数字：890012") == -1);
    assert(integerFormat("只输出以下六位数字：123456，然后再加一") == -1);
    assert(unclosedExplanation(R"(请给出例子（如"为什么？")"));
    assert(!unclosedExplanation(R"(请给出例子（如"为什么？"）)"));
    assert(!unclosedExplanation(R"(完整的引语"为什么？")"));
    assert(!unclosedExplanation("示例`代码（`”"));
    assert(unclosedExplanation("小明面前有一张**巨大的办公桌**（上下文窗"));
    assert(unclosedExplanation("上下文窗口（AI 一"));
    assert(!unclosedExplanation("办公桌（上下文窗口）"));
    assert(!unclosedExplanation("# 标题（上下文窗"));
    assert(!unclosedExplanation("第一个说明（"));
    std::string broken = "中文\xe2\x82" "abc";
    const auto original = broken;
    const std::string shown = "中文\xef\xbf\xbd" "abc";
    assert(!adoptRenderedPrefix(broken, shown + "问", false));
    assert(!adoptRenderedPrefix(broken, "编辑" + shown, true));
    assert(!adoptRenderedPrefix(broken, shown, true));
    assert(broken == original);
    assert(adoptRenderedPrefix(broken, shown + "问", true) && broken == shown);
    assert(!adoptRenderedPrefix(broken, shown + "问", true));
    auto truncated = original + "\xf0\x9f";
    assert(!adoptRenderedPrefix(truncated, shown + "问", true));
    assert(unfinishedQuestion("货架上有一些书，还能放多少本"));
    assert(unfinishedQuestion("请算一算：他挑了几件"));
    assert(unfinishedQuestion("进入第二阶段，需要"));
    assert(introductionOnly("好的！我们总结一下，并分三点给家长提建议。"));
    assert(introductionOnly("下面是几个建议："));
    assert(firstOptionOnly("**哪种解释正确？**\n\nA. 计算机可以看到它读过"));
    assert(firstOptionOnly("Which one?\r\n- A) Text"));
    assert(firstOptionOnly("应该选择谁？\nA、甲"));
    for (auto text : {"A. 结果", "你是谁？\nA. 英文缩写", "选哪个？\nA. 甲\nB. 乙",
                      "请选择？\nA", "选谁？\nB. 乙", "选谁？\n\n", "哪一个？\n答案为A"})
        assert(!firstOptionOnly(text));
    assert(introductionOnly("好的，我们继续用上面的例子来解释。"));
    assert(!introductionOnly("好的，我们继续。"));
    assert(introductionOnly("好的，我们用最简单的方式重新解释，"));
    assert(introductionOnly("当然，我用图示来说明，"));
    assert(!introductionOnly("好的，我们用最简单的方式重新解释了。"));
    assert(!introductionOnly("好的，我们用举例的方式解释：天是蓝的，"));
    assert(!introductionOnly("好的，我们用红色，"));
    assert(introductionOnly("好的，我们把前面的例子改成一段对话。"));
    assert(introductionOnly("好的，把三个误解编成一段老师和同学之间的问答。"));
    assert(!introductionOnly("好的，把书放在桌子上了。"));
    assert(!introductionOnly("好的，把标题改成了春天。"));
    assert(!introductionOnly("好的，把标题改成：春天。"));
    assert(!introductionOnly("好的，我们把书放在桌子上了。"));
    assert(!introductionOnly("好的，我们把它改成：蓝天。"));
    for (auto text : {"好的", "当然可以。", "我来回答：42", "以下是", "好的，下面是建议。先读书。",
                      "下面是建议：\n多阅读。", "我们总结成功的经验。"})
        assert(!introductionOnly(text));
    assert(unfinishedProse("就像我们的桌子有最大尺寸，你们自己收拾，把它堆到桌"));
    assert(unfinishedProse("**小红：说对了一半。** 她认"));
    assert(unfinishedProse("- **书架** = 上下文窗口（能"));
    assert(unfinishedProse("**第二题答案：** 一次能摊开的书"));
    assert(!unfinishedProse("**名字：** 小红"));
    assert(!unfinishedProse("**第二题答案：** 一次能摊开的书。"));
    for (auto s : {"**小红**", "总结，结束。", "### 题目，提示", "普通词组", "- 一项，另一项",
                   "1. 标题，条目", "示例，000012", "他（她）回答", "示例，`var`文本"})
        assert(!unfinishedProse(s));
    assert(!unfinishedQuestion("这个答案很直接。"));
    for (auto text : {"几个", "有三个", "总共几本？", "箱子里，有多少个苹果", "他说，十本"})
        assert(!unfinishedQuestion(text));
    for (std::string whole : {"\xc3\xa9", "问", "\xf0\x9f\x91\xa9"}) {
        assert(!incompleteUtf8Piece(whole));
        for (size_t n = 1; n < whole.size(); ++n) {
            std::string partial = whole.substr(0, n);
            assert(incompleteUtf8Piece(partial));
            assert(takeStreamUtf8(partial).empty());
            partial += whole.substr(n);
            assert(takeStreamUtf8(partial) == whole && partial.empty());
        }
    }
    for (auto text : {"", "x", "\x80", "\xed\xa0", "\xf4\x90", "\xc0"}) {
        assert(!incompleteUtf8Piece(text));
    }
    for (auto lead : {"x\xe2", " \xf0\x9f", " \xe2\x80", "标题 \xf0\x9f\x8f", "a\xc3"})
        assert(incompleteUtf8Piece(lead));
    assert(!incompleteUtf8Piece(" \xf0\x9f\x8f\xab"));
    assert(!incompleteUtf8Piece("标题 \xe2\x80\x94"));
    assert(!incompleteUtf8Piece("标题 \xe2!"));
    assert(danglingStrongOpener("接下来**"));
    assert(danglingStrongOpener("**题目** 后面**  "));
    assert(danglingStrongOpener("**"));
    assert(danglingStrongOpener("**orsk"));
    assert(danglingStrongOpener("**题目** 接着**选项"));
    for (auto text : {"**word**", "**词语** end", "**数字123", "\\**word", "示例`**word`", "**回答。", "****word"})
        assert(!danglingStrongOpener(text));
    for (auto text : {"", "9", "000047", "答案", "**答案**", "这里是**回答**。", "***", "****",
                      "前缀\\**", "例子`**`", "* 单个列表项"}) {
        assert(!danglingStrongOpener(text));
    }
    assert(integerFormat("请查找指定记录。只输出六位工单编号。") == 6);
    assert(integerFormat("只返回8位数字") == 8);
    assert(integerFormat("结果在哪一行？只回答一个非负整数") == 0);
    assert(integerFormat("第几名？只回答阿拉伯数字。") == 0);
    assert(integerFormat("只回答十位编号") == 10);
    assert(integerFormat("只输出32位数字") == 32);
    assert(integerFormat("数字已改为 000421，只输出新数字。") == 6);
    assert(integerFormat("原来5已改为10，只输出新数字。") == -1);
    assert(integerFormat("调整为-2，只输出新数字。") == -1);
    assert(integerFormat("已改为 4.2，只输出新数字。") == -1);
    const std::string prefix(550, 'x');
    const std::string record = "\n第二组，编号007432，需要检修电缆。";
    const std::string ask = "\n检修电缆对应哪条记录？只输出6位编号。";
    const auto input = prefix + record + ask;
    const auto result = groundIdentifier(input, 6);
    assert(result.size() > input.size() && result.find("007432") != result.rfind("007432"));
    assert(groundIdentifier(input, -1) == input);
    assert(groundIdentifier(prefix + record + record + ask, 6) == prefix + record + record + ask);
    assert(groundIdentifier(prefix + ask, 6) == prefix + ask);
    for (auto text : {"", "不要只输出6位数字", "举例说明“只回答六位数字”",
                      "只输出3位小数", "只输出一个负整数", "只输出0位数字",
                      "只输出33位数字", "只返回5位数字并解释", "只回答数字列表",
                      "各站的温度是多少？只回答阿拉伯数字。", "只输出两个8位编号"}) {
        assert(integerFormat(text) == -1);
    }
}
