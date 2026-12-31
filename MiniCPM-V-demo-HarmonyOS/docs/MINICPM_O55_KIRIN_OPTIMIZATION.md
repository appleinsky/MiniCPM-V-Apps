# MiniCPM-o 5.5 (35B-A3B) 麒麟端侧全双工流式语音推理优化与前端集成文档

本文档系统总结 **MiniCPM-o 5.5 (35B-A3B)** 在 **Kirin 9035（HarmonyOS 手机）** 与 **Kirin X90（HarmonyOS PC）** 上的异构推理引擎极致优化、零卡顿实时全双工音频管线、原声音色保真、20Hz 音画同步机制以及 `MiniCPM-V-demo-HarmonyOS` 前端集成方案与双端真机实测结果。

---

## 1. 核心成果总览

在双芯片真机上，35B-A3B 全双工多模态语音大模型已达到 **0 卡顿、0 硬件欠载、原声音色、毫秒级热恢复、音画逐字同步** 的实时流畅对话可用状态：

| 核心实测指标 | Kirin 9035（Mate 90 Pro） | Kirin X90（鸿蒙电脑） | 优化收益 |
|---|---|---|---|
| **36s 全双工多轮对话断续次数 (`gaps`)** | **`0 次`**（优化前 `3–9 次`） | **`0 次`**（优化前 `3–5 次`） | **彻底归零** |
| **36s 全双工断续总时长 (`gap_ms`)** | **`0.0 ms`**（优化前 `3,151–6,361 ms`） | **`0.0 ms`**（优化前 `2,613–4,580 ms`） | **↓ 100%** |
| **系统音频硬件欠载 (`hw_underflow`)** | **`0`** | **`0`** | **零爆音 / 零丢帧** |
| **冷启动磁盘前缀热恢复 (`prefix_disk_hit`)** | **`498.8 ms`**（冷算 `8,173 ms`） | **`428.2 ms`**（冷算 `8,385 ms`） | **提速 16–19×** |
| **Wave-7 离线复算 RTF (`unpaced_rtf`)** | **`0.5793×`**（1.73× 实时） | **`0.5745×`**（1.74× 实时） | 稳定远低于 1.0× |
| **静默播报单元 `enc / pf / ar`** | `0.0 ms / 405–465 ms / 614–715 ms` | `0.0 ms / 402–426 ms / 590–902 ms` | 发言期算力大减负 |
| **TTS 合成（Token2Mel + CausalHiFT）** | `644–705 ms` + `330–467 ms`（8C NEON） | `402–456 ms` + `406–450 ms`（GPU HiFT） | 双端稳态 `< 1.0s` |
| **音画同步与打断精度** | 20Hz 硬件播音游标逐字同步 · 打断即停 | 同左 | 零提前刷屏 |
| **单元回归测试 (`tools/omni55`)** | **29/29 全部通过** | — | 零回归 |

---

## 2. 系统总体架构与双引擎隔离设计

### 2.1 双 `.so` 零冲突共存架构

`MiniCPM-V-demo-HarmonyOS` 原有的 `libentry.so` 绑定较早版本的 `llama.cpp-omni`（服务 MiniCPM-V 4.6/4.7、Qwen4-35B-A3B、OCR 与 VoxCPM2 TTS），而 MiniCPM-o 5.5 依赖更新的 `causal-vocoder.cpp`、`llama_set_n_expert_used` 与 `llama_model_token_embd` 接口。为保证原有全部模型能力零回归且避免动态符号冲突：

- 通过独立子 CMake（`tools/omni55/libomni55/CMakeLists.txt`）由 `entry/src/main/cpp/CMakeLists.txt` 触发构建独立原生库 **`libomni55.so`**；
- 子工程强制开启 `BUILD_SHARED_LIBS=OFF`、`CXX_VISIBILITY_PRESET hidden`、`VISIBILITY_INLINES_HIDDEN ON` 及链接参数 **`-Wl,--exclude-libs,ALL`**，仅导出 NAPI 注册入口，彻底隔离内部 `llama`/`ggml` 符号；
- 在 `entry/src/main/resources/rawfile/o55/` 内置双芯片专属 LUT24 MoE NPU 算子（`moe-lut24-9035.omc` / `moe-lut24-x90.omc`），进入全双工页面时按运行时芯片型号自动释放至 `filesDir/o55/moe-lut24.omc`。

### 2.2 五级全双工异构流水线

```mermaid
flowchart LR
    MIC["OHAudio 16kHz 采集\n(NORMAL 稳态 + 轻度回声抑制)"] --> S1["Stage 1: Whisper Encoder\n(Kirin NPU 双槽预搬运\n+ 播报静音 0ms 旁路)"]
    S1 --> S2["Stage 2: Thinker 35B-A3B\n(Dual-NPU LUT24 MoE + W8 SMMLA\n+ GDN + 1-Cycle HeadQ4\n+ ar-top3 + silentPrefill)"]
    S2 -- "Token + Hidden 流式推送" --> S3["Stage 3: Talker Q4 (4T 非自旋)\n(INT4 分组对称 + INT8 Head\n+ top_k=25 / top_p=0.85)"]
    S3 -- "25-code 声学码流" --> S4["Stage 4: Token2Mel DiT\n(CPU Inline Fused LN/AdaLN/Mish/Attn)"]
    S4 -- "Mel 频谱块" --> S5["Stage 5: CausalHiFT Vocoder\n(X90: Maleoon GPU 门控\n9035: 8C NEON DirectConv+Snake)"]
    S5 -- "[startSample, endSample)" --> RING["OHAudio 24kHz 环形播放\n(VOICE_ASSISTANT 全带宽\n+ 按轮 2.4s 缓冲 + 2.5ms 淡入淡出)"]
    S2 -. "PendingUnitText" .-> SYNC["20Hz 硬件播音游标同步器\n(io.outRead 驱动逐字揭示\n+ 打断即时冻结)"]
    RING -. "io.outRead / armedTurn" .-> SYNC
    SYNC --> UI["Omni55Page.ets\n(双 24 柱波形 + HUD + 流式气泡)"]
```

---

## 3. 核心算子与异构运行时优化（Wave-6 / Wave-7）

### 3.1 Worker 线程双流异步 NPU 流水（`ascend.hpp` / `moe.hpp`）
- **问题**：Kirin 9035 / X90 的 HiAI 800.x 上 `OH_NNExecutor_RunAsync` 存在算子执行完成但 `NN_OnRunDone` 回调不触发的固件行为。
- **方案**：在 `moe.hpp` 与 `ascend.hpp` 中采用常驻 Worker 线程配合 `kirinNpuRunSync` 构建双流乒乓执行：
  - **Whisper 编码器**：双槽权重预搬运（`whisper_dual=1`），将 prepare 耗时从 `36–38 ms` 压降至 `16–20 ms`；
  - **MoE 40 层**：UFS 异步 `pread` 与双 NPU 流执行重叠（`dual_npu=1`），并保留 X90 EL0 `dc cvac/civac` 缓存一致性。

### 3.2 2.4-bit LUT24 MoE 与原子动态负载均衡（`moe.hpp` / `pack.hpp` / `single.hpp`）
- 40 层 256 专家权重首次运行自动打包为 LUT24 紧凑格式（`moe-lut24.w24`，`10.1 GiB`，相对 L2 误差 `0.00419`），降低 UFS I/O 与 DDR 带宽压力；
- Thinker Dense、GDN、RMSNorm、FlowAttention、Conv、Snake 全面切换为无锁 `fetch_add(1)` 动态 Work-Stealing，消除大小核异构与 UFS 缺页造成的尾延迟尖刺。

### 3.3 1-Cycle 移位掩码无查表解包（`dense.hpp` / `talker.hpp` / `single.hpp`）
- 将 `HeadQ4`（磁盘映射 `head-q4.bin`，魔数 `O55H0002`）、`TalkerQ4` 与单行/双行 LUT2 核中的 `vqtbl1q_s8` 查表替换为 1 周期移位/掩码符号扩展指令序列，显著提升 NEON `vdotq_s32` 吞吐（`HeadQ4` 压至 `7.63–8.65 ms/tok`）。

### 3.4 芯片自适应 Maleoon GPU CausalHiFT 精度门控（`conv.hpp` / `maleoon.hpp` / `o55_session.hpp`）
- **Kirin X90（Maleoon 916B）**：自动开启 `q1` 精度门控，仅将重负载后期上采样卷积（`frames >= 128 && macs >= 32M`）卸载至 OpenCL GPU（`-cl-fast-relaxed-math`），轻卷积留守 CPU NEON，HiFT 稳态 `406–450 ms`；
- **Kirin 9035（Maleoon 935）**：实测 935 OpenCL HiFT 显著慢于 8 核 NEON，引擎自动关闭 `q1` 走 8C NEON `DirectConv` + 向量化 `Snake` 融合算子，HiFT 稳态 `330–467 ms`。

### 3.5 系统前缀 KV+SSM 磁盘持久化缓存（`thinker.hpp`）
- 首次加载完成 78-token 系统提示词 + 6 秒参考音频预填充后，将完整 KV + GDN SSM 状态（`~64.3 MB`）按变体与参考音频 FNV-1a 哈希原子落盘为 `o55_sys_prefix_<hash>.bin`；
- 后续重启 App 直接毫秒级热恢复（Kirin X90 **`428.2 ms`**、Kirin 9035 **`498.8 ms`**），较冷算（`8.2–8.4s`）提速 **16–19×**；通话内重置会话则直接从 RAM 副本在 `< 100 ms` 内秒级恢复。

### 3.6 非自旋 4 线程 Talker 线程池（`duplex.hpp`）
- 固定 `OMNI_TALKER_THREADS=4`、`poll=0`（条件变量休眠），避免 8 线程忙等自旋抢占 Thinker 与 Whisper 大核资源。

---

## 4. 全双工零卡顿、原声音色与音画同步专项优化

在实际端侧语音对话迭代中，先后定位并根治了 3 类直接决定用户体验的核心问题：

### 4.1 语音播报零卡顿（`gap_ms`: `3,151–6,361 ms` → `0.0 ms`）

1. **AI 播报期静音快通路（`silentBypass` + `silentPrefill`）**
   - 实测发现 6–9 秒长句回复期间，用户保持安静时每秒仍对 1s 纯静音/底噪执行 24 层 Whisper（`400–550 ms`）和 10 帧音频全量 Prefill（`700–1,138 ms`），占用 ~70% 算力并诱发热降频；
   - 启动时预编码 1 帧静音嵌入 `silentEmb`；在 AI 活跃播报且麦克风无插话语音（`< -31 dBFS` & `peak < 2200`）时，直接 0ms 旁路 Whisper，并置位 `moe->silentPrefill = true` 将静音音频 token 裁剪为内存常驻 Top-1 专家（控制位与首尾边缘层保持高覆盖），`pf` 降至 **`401–465 ms`**；一旦检测到真人插话语音立即恢复全精度通道，打断灵敏度不受影响。
2. **`ar-top3` 动态专家剪枝 + 修复跨模态路由污染（`moe.hpp`）**
   - 修复 `l.prior[e] >= 2` 在 `m=1` 文本解码阶段误注入上一帧音频 Prefill 专家的问题（严格限定 `m > 1` 生效）；
   - 新增 `ar-top3`（中间层 `1..37` 保留 Top-2 + ≥65% 路由权重，边缘层 `0/38/39` 与控制 token 保持满额 8 专家），配合 Kirin 9035 开启 `fast-threads`（6 线程 Thinker），发言单元 AR 耗时下降 **35–42%**，且保持 100% 流畅自然中文表达。
3. **去除 440ms 碎首包 + 按轮次自适应预缓冲 + 稳态 DMA（`o55_session.hpp`）**
   - 移除导致 440ms 超短首包与额外一次 DiT 图调用的 `mid-mel`（`openCodes=0`）；
   - 以每轮独立 `outTurn` 标签管理播前抖动缓冲：短句（`isFinal=true`）零等待秒播；多单元长句预聚 `2.4s`（`57,600` 采样）后再平滑起播，并设 `1.5s` 兜底重聚与 `2.5 ms`（60 采样）起播/断流/打断线性淡入淡出；
   - `OHAudio` 渲染与采集切换至 `AUDIOSTREAM_LATENCY_MODE_NORMAL`，消除多核满载下的系统音频 DMA 欠载与咔哒爆音；
   - 默认关闭激进 `earlyFlush`（采用与模型训练一致的 1.0s 节拍，手动开启 `极速 VAD` 时也在 AI 播报期自动锁定保护），并在 1.0s 采集 `530 ms` 处重叠预执行 `enc.featuresHalf()`。

### 4.2 原声音色保真与正常自然对话

1. **对齐官方 Talker 核采样（`talker.hpp`）**：在 `Talker::pick()` 实现与官方 `llama.cpp-omni/tools/omni/omni.cpp` 一致的 **`temperature=0.8` + `top_k=25` + `top_p=0.85`** 核采样，彻底根治原先 6,562 全词表无截断采样抽取长尾噪声码导致的沙哑/漂移音色；
2. **`talker-q4` 高保真 4-bit 替代 2-bit `talker-lut24`**：放弃对 0.25B 声学 Talker 损伤较大的 2-bit 量化，采用 4-bit 分组对称量化（`Q4Block4`，`head` 保留无损 INT8），兼顾 99.5% 余弦原声音色与减半 LPDDR5 并发带宽；
3. **全带宽 24 kHz 扬声器通路**：实时通话渲染从 `AUDIOSTREAM_USAGE_VOICE_COMMUNICATION`（手机端会触发 300–3,400 Hz 窄带听筒电话 DSP）切换为 **`AUDIOSTREAM_USAGE_VOICE_ASSISTANT`**，完整保留 24 kHz 高频泛音；
4. **恢复官方全双工开放域提示词**：移除基准测试专用的 `brief` 限制性提示词（此前内含「不推算、对不确定直接说不确定」导致正常对话频繁回复「不确定。」），对齐官方 `Streaming Duplex Conversation! You are a helpful assistant.`。

### 4.3 20Hz 硬件播音游标音画同步（`o55_session.hpp`）

- Thinker 解码文本按 `(generation, unit)` 缓存在 `pendingUnitTexts`，不再提前 2–3 秒刷屏；
- CausalHiFT 每渲染完一段 PCM 写入环形缓冲后，返回精确样本区间 `[startSample, endSample)` 并封装为按 UTF-8 码点切分的 `SyncedTextSpan`；
- UI 20Hz 轮询（`getTelemetryJson()`）读取硬件实时播音游标 `io.outRead`：播前不显示、发声瞬间同步弹出气泡并按已播比例逐字揭示、用户插话打断时立即冻结于当前已播出的最后一个字并加注 `⚡ 已打断`。

---

## 5. 前端集成与 ArkUI 实现要点

核心改动文件：
- 页面与路由：`entry/src/main/ets/pages/Omni55Page.ets`、`entry/src/main/resources/base/profile/main_pages.json`
- 首页入口与模型管理：`entry/src/main/ets/pages/Index.ets`（AppBar 右上角新增 `O5.5 全双工` 快捷入口）、`entry/src/main/ets/pages/ModelManager.ets`、`entry/src/main/ets/engine/ModelInfo.ets`、`entry/src/main/ets/engine/LlamaEngine.ets`、`entry/src/main/ets/entryability/EntryAbility.ets`
- Native 桥接与声明：`tools/omni55/o55_session.hpp`、`tools/omni55/o55_napi.cpp`、`entry/src/main/cpp/types/libomni55/{Index.d.ts,oh-package.json5}`、`entry/oh-package.json5`

前端关键工程实践：
1. **ArkUI `@Builder` 响应式订阅**：避免向 `@Builder` 按值传递原始类型参数（会导致首帧冻结），改为在 `@Builder` 内部通过辅助方法直接读取 `@State`（`rtf / prefillMs / ttsMs / prefixMs / micWave / aiWave / pulsePhase`），实现 20 FPS 丝滑双声道 24 柱波形与 4 格实时 HUD；
2. **原生 `SymbolGlyph` 4 键底栏**：静音（`mic_fill` / `mic_slash_fill`）、标准 1s / 极速 VAD / 打断 AI（`bolt_fill`，仅激活或可打断态高亮）、演示回放 / 通话中毫秒重置会话（`play_fill` / `arrow_clockwise`）、开始 / 结束通话（`phone_fill` / `phone_down_fill`）；
3. **防噪音假气泡与防裁切**：仅当真实说话能量 `rms > 0.014`（`> -37 dBFS`）且 `peak > 1200` 且处于非 AI 播报态时生成用户语音气泡；消息列表启用 `.clip(true)` 防止滚动边框溢出状态栏。

---

## 6. 编译、部署与验证指南

### 6.1 前置环境变量
```bash
export QWEN4_ROOT=/path/to/Qwen4_HarmonyOS
export O55_SRC=/path/to/llama.cpp-omni   # 需包含 MiniCPM-o 5.5 token2wav/causal-vocoder.cpp
```

### 6.2 安装 OHPM 依赖并构建 HAP
```bash
cd MiniCPM-V-demo-HarmonyOS
ohpm install
(cd entry && ohpm install)
# 在 DevEco Studio 或配置本地签名后执行：
hvigorw --mode module -p product=default -p module=entry@default -p buildMode=release assembleHap --no-daemon
```
构建产物将同时打包 `libs/arm64-v8a/libentry.so`、`libs/arm64-v8a/libomni55.so` 以及 `resources/rawfile/o55/moe-lut24-{9035,x90}.omc`。

### 6.3 端侧模型目录结构（`files/o55/`）
将 MiniCPM-o 5.5 权重部署至应用沙盒 `files/o55/`：
- `thinker.gguf`、`whisper.s8`、`projector.f16`、`audio.omc`
- `talker.q8`、`encoder.gguf`、`flow_matching.gguf`、`flow_extra.gguf`、`causal_hift.gguf`、`prompt_cache.gguf`
- `reference.pcm`（6s 参考音色）、`duplex.pcm`（可选，用于一键演示回放）
- `moe-lut24.omc` 将由 App 首次启动自动从 `rawfile/o55/` 按芯片型号释放，并在首次进入全双工页时自动打包 `moe-lut24.w24` 与持久化系统前缀缓存 `o55_sys_prefix_<hash>.bin`。

### 6.4 单元测试回归
```bash
cd MiniCPM-V-demo-HarmonyOS/tools/omni55
python -B -m unittest discover -v
# 预期：Ran 29 tests ... OK
```
