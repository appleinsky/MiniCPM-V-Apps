# MiniCPM-o 4.5 LLM 推理迁移麒麟 X90 NPU — 可行性与方案设计分析

> 目标：评估将 MiniCPM-o 4.5 的 LLM 部分（Qwen3-8B 架构）从 llama.cpp CPU 推理迁移到麒麟 X90 NPU 的可行路线。
> 参考对象：
> - `D:\HarmonyOs\cannkit_samplecode_lm_engine_cpp`（CANN LLM Engine 官方样例，含 qwen3 NPU 调优导出）
> - `D:\HarmonyOs\cann-recipes-harmony-infer`（CANN 鸿蒙推理实践库）
>
> 结论先行：**"纯文本对话加速"路线可行且工程量小；"完整 omni（含语音/视觉）"路线在当前公开 API 下不可行**，
> 卡点不在我们这边，而在引擎是否开放两个关键接口。详见 §2 与 §5。

---

## 1. 硬约束：MiniCPM-o 对 LLM 推理引擎的三个必备能力

现有 llama.cpp-omni 链路中，LLM 不是一个"文本进文本出"的黑盒，omni 流水线对它有两个深度耦合：

| # | 必备能力 | 用在哪 | 现有实现 |
|---|---|---|---|
| C1 | **逐 token 输出 hidden states**（非 logits） | TTS 模块以 LLM hidden states 为条件自回归生成音频 token | `prefill_emb_with_hidden` / `sample_with_hidden`（omni.cpp） |
| C2 | **自定义 embedding 注入 prefill**（绕过 embedding 层） | VPM 视觉 embedding、APM 音频 embedding 直接写入 LLM 的 KV 序列 | `prefill_with_emb`（omni.cpp） |
| C3 | 采样控制：强制/禁止特定 token、自定义 sampler | `<\|speak\|>`/`<\|listen\|>` 切换、双工禁止 `<\|tts_pad\|>` 等 | `sample_tts_token` 的 forbidden_token_ids / listen_prob_scale |

任何 NPU 迁移方案必须同时满足 C1+C2（单工全模态），双工还需要 C3。

## 2. 路线 A：CANN LLM Engine（libhiai_llm_engine.so）

### 2.1 它是什么

华为官方 LLM 引擎，HarmonyOS NEXT 上有现成集成样例（`CANNLLMEngineDemoNext`）：

- 集成：一个 `libhiai_llm_engine.so`（随 DDK 分发，需华为开发者账号下载）+ 两份 JSON（context/executor）+ tokenizer.json；hdc 推送模型文件；NAPI 暴露给 ArkTS。官方已调通 **Kirin X90 + Qwen3-8B**（与我们 LLM 架构完全同源：hidden 4096 / 36 层 / 8 KV heads / head_dim 128 —— `to_omc.sh` 里唯一的 Qwen3 档位正好就是 8B）。
- 编程模型：黑盒整链路——`Prompt_SetText/SetTokenIds` → `Generate(Async)` → 回调流式吐 token。KV cache、采样、detokenize 全部封装在引擎内。
- 模型转换链：HF safetensors → dopt 三段式量化（**需要 CUDA GPU**，W4A16 group-linear + embedding int8）→ ONNX（opset 12）→ omg（`--platform=kirinx90`）→ 7 个端侧文件（.omc + 权重 + embedding 表 + JSON 配置 + tokenizer）。

### 2.2 对照硬约束（致命点）

| 约束 | 公开 API 是否满足 | 证据 |
|---|---|---|
| C1 hidden states 输出 | ❌ OMC 图输出只有 `lm_logits + past_k/v`；C API 只能取文本/token id | `export_model_wrapper.py`、接口文档 |
| C2 embedding 注入 | ❌ 对外只有文本/token id 入口（底层图确实是 input_embed 输入，但 embedding 查表由引擎内部完成，不开放） | `llm_demo.cpp`、接口文档 |
| C3 采样控制 | ⚠️ 仅静态 JSON（temp/top-k/top-p/penalty/seed/stop_sequence），无禁止 token、无自定义 sampler | context.json 模板 |

另有两个次级缺口：kv_cache 仅 2048/4096 两档、batch=1 写死；运行时 LoRA 无接口。

**重要线索**：引擎官方指南 §5 宣称提供"LoRA 拓展、**多模态拓展**、投机推理、端云协同"——说明完整版引擎很可能有多模态/embedding 注入接口，但样例仓库内没有任何对应 API 文档或代码。这是整条路线的**决定性未知数**。

### 2.3 小结

- 做**纯文本加速**：完全可行，工程量小（见 §4 P1）。
- 做**完整 omni**：依赖华为开放多模态扩展接口（或允许我们自定义导出图，把 hidden states 加为图输出 + 开放 input_embed 直喂）。联系方式：hiaifoundation@huawei.com（README 明示实验室版本，需联系）。

## 3. 路线 B：ATC/OMG 转 .om + HiAI NDK 自研推理循环

cann-recipes-harmony-infer 证明的另一条路：ONNX → ATC（`--soc_version=KirinX90`）→ .om → 系统侧 `libhiai_foundation.so`（NNCore NDK，`OH_NNExecutor_RunSync`）执行；缺算子用 Ascend C 自研补齐。

- 优点：**完全自控**——图输入输出自定义，C1（hidden states 作为图输出节点）和 C2（input_embed 作为图输入节点）在 ONNX 层面都可以表达；无需华为额外授权（标准 NDK、普通签名、系统 so）。
- 缺点（工程量大、风险高）：
  - **无 LLM 框架**：decode 循环、KV cache 管理（ringbuffer 图）、采样器全要自建——等于写一个迷你推理引擎；
  - **静态 shape 限制**（harmony_acl 文档明确动态 shape 暂不支持）→ prefill 要按 16/32/64/128 分档出多张图，decode 单步一张图，KV buffer 固定大小（2048/4096）——这正是 LLM Engine 导出脚本的做法，等于把它的导出侧重做一遍；
  - 量化 matmul 自定义算子规格受限（M 仅 1/16/32/48/64，K/N 为 128 倍数）；
  - 仓内最大实践为 1.5B（GLM-Edge），**8B 在 X90 上走这条路没有任何先例数据**（模型体积、内存、加载时间、速度均未知）。
- 估算：2-4 周以上的高强度底层开发 + 量化调优，且性能收益无保障。

## 4. 路线对比与推荐

| 维度 | A：LLM Engine | B：ATC/om 自研 | C：维持 CPU（现状优化） |
|---|---|---|---|
| 纯文本聊天 | ✅ 现成 | ✅ 但自建框架 | ✅ 已可用 |
| C1 hidden states | ❌ 需华为开放 | ✅ 图输出自定义 | ✅ |
| C2 embedding 注入 | ❌ 需华为开放 | ✅ 图输入自定义 | ✅ |
| C3 采样控制 | ⚠️ 部分 | ✅ | ✅ |
| 工程量 | 小（文本）/ 取决于华为（omni） | 大（2-4 周+） | 小 |
| 性能确定性 | X90+Qwen3-8B 官方调通（无公开数字） | 完全未知 | 已知基线 |
| 前置条件 | 华为开发者账号 + DDK；量化需 CUDA GPU | Linux + CANN toolkit；无授权门槛 | 无 |

**推荐策略：三线并行、以 P1 实测数据做决策**

### P0（本周，零代码）
向华为 hiaifoundation@huawei.com 确认三件事：
1. "多模态拓展"接口是否存在/何时可用（input_embed 注入 + hidden states 输出）；
2. DDK（libhiai_llm_engine.so + dopt + omg + kirinx90 平台插件）获取门槛与许可；
3. X90 + Qwen3-8B 的官方实测性能（TTFT / tokens/s / 内存）。

### P1（1-3 天，拿到 DDK 后）：文本-only NPU 验证
不碰 omni 链路，先把 Qwen3-8B 的 NPU 性能底数测出来：
1. 转换模型：用 MiniCPM-o 4.5 的 HF 权重（注意：词表含 `<|speak|>` 等扩展 token，tokenizer/embedding 表需从我们的权重重新生成，不能用官方 Qwen3-8B 的）走 dopt→ONNX→omg 链（需要一台 CUDA 机器做量化）；
2. 按 `CANNLLMEngineDemoNext` 的模式在我们的 hap 里加一个 `NpuTextEngine`（NAPI 薄封装：loadModel/generate(onToken)/stop），接一个简单测试页；
3. 实测：TTFT、decode tokens/s、内存峰值、连续多轮稳定性，与 CPU 基线对比。
   - 若 NPU 不显著快于 CPU → 整条 NPU 路线终止，转 CPU 优化（见 P3）。
   - 若显著快 → 进入 P2 决策。

### P2（决策点）：完整 omni 的 NPU 化
- 若华为开放多模态接口 → 在 omni.cpp 中抽象 LLM 后端接口（`llm_backend`：prefill_emb / decode_step_with_hidden / sample），CPU 实现为现有 llama.cpp 路径，NPU 实现调 LLM Engine 扩展 API；VPM/APM/TTS/Token2Wav 保持 CPU ggml 不动。
- 若华为不开放 → 评估路线 B（自研 .om 推理循环），或接受"NPU 只加速纯文本、全模态走 CPU"的混合产品形态：
  **文本对话走 NPU 引擎，语音/视觉全模态走 CPU 引擎**，两个后端按输入模态切换（我们的双引擎互斥框架已经支持这种模式）。

### P3（保底，无论 NPU 成败都值得做）：CPU 路径优化
- 修复 KleidiAI 在大模型加载时的重打包卡死问题（当前已临时关闭）；
- 升级 `GGML_CPU_ARM_ARCH` 到 `armv8.6-a+dotprod+i8mm+fp16+bf16`（需确认 X90 支持 i8mm）；
- 视实测调整 n_threads / n_batch。

## 5. 风险与信息缺口清单

| # | 缺口 | 影响 | 获取途径 |
|---|---|---|---|
| 1 | 多模态扩展 API 是否存在 | 决定 omni 全链路能否上 NPU | 华为接口确认（P0） |
| 2 | X90+Qwen3-8B 实测性能 | 决定整个方向是否值得 | P1 实测 / 华为提供 |
| 3 | DDK 许可与 CUDA 量化环境 | 前置条件 | 华为开发者账号 + 一台 GPU 机器 |
| 4 | MiniCPM-o 词表扩展 token 在引擎 tokenizer 中的处理 | 转换正确性 | P1 转换时验证 |
| 5 | kv_cache 2048/4096 上限对语音长上下文的约束 | 双工场景 | 华为确认 |
| 6 | NPU 对第三方 app 的算力调度/抢占策略 | 长时间推理稳定性 | P1 压测 |

## 附：关键文件索引

- LLM Engine 样例：`cannkit_samplecode_lm_engine_cpp/CANN_LLM/CANN_LLM_Engine_Demo/CANNLLMEngineDemoNext/entry/src/main/cpp/llm_demo.cpp`（调用序列）、`CANN_LLM_Engine_Model/npu_tuned_export/npu_tuned_model/qwen3/`（NPU 调优建模代码）、`scripts_for_omc/to_omc.sh`（Qwen3_8b 配置）
- 接口文档：`CANN_LLM/CANN_LLM_Engine_Interface/CANN LLM大语言模型解决方案接口文档.md`
- ATC/NDK 路线：`cann-recipes-harmony-infer/harmony_acl/`（ACL 兼容层）、`harmony_infer/harmony_os_next/Soble/`（App 工程范式）、`docs/atc_tools_guide.md`
- 我们现有链路：`docs/architecture_zh.md`、`entry/src/main/cpp/minicpmo_napi.cpp`
