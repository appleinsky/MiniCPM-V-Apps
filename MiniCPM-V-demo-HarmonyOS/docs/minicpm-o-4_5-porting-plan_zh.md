q# MiniCPM-o 4.5 HarmonyOS 适配开发计划

> 目标：在 `MiniCPM-V-demo-HarmonyOS` 中接入 MiniCPM-o 4.5 全模态模型（语音理解 + 语音合成 + 视觉 + 全双工），
> 复用仓库根 `llama.cpp-omni` 子模块已实现的推理核心，完成端侧推理闭环。
>
>  已确认的边界条件：
> - 路线：**分阶段，先单工（simplex）后双工（duplex）**
> - 目标设备：**12GB+ 运存旗舰机**
> - LLM 量化：**Q4_K_M**
>
> 本文所有 API 名、文件路径均已对照子模块源码（master @ bebcf16）与本工程现有代码核实。

---

## 1. 背景与现状差距

### 1.1 MiniCPM-o 4.5 是什么

MiniCPM-o 4.5 是 9B 端侧全模态模型，`llama.cpp-omni` 将其拆为五个独立 GGUF 模块：

| 模块 | 架构 | 职责 |
|---|---|---|
| VPM | SigLip2 + Resampler | 图像 → 视觉 embedding |
| APM | Whisper + AvgPool/Projector | 16kHz 音频 → 音频 embedding |
| LLM | Qwen3-8B | 接收视觉/音频 embedding，生成文本 token（遇 `<\|speak\|>` 进入语音生成，遇 `<\|listen\|>` 回到监听） |
| TTS | LLaMA 架构 + Projector Semantic | LLM hidden states → 音频 token |
| Token2Wav | Flow Matching 声码器 | 音频 token → 24kHz 波形（滑动窗口实时合成） |

推理核心**已经完整实现**在子模块 `tools/omni/`（`omni.cpp/h`、`audition.cpp`、`vision.cpp`、`tts-condition-graph.cpp`、`token2wav/`），并自带单工参考实现 `omni-cli.cpp`、双工参考 `test/test-duplex.cpp`、WebSocket server 参考 `tools/server/server-omni.cpp`。

### 1.2 现状：三端都没有接过 MiniCPM-o

现有 demo 里的 "omni" 代码（HarmonyOS `omni_napi.cpp` / Android `omni_jni.cpp` / iOS `TtsBridge`）**全部是 VoxCPM2 独立 TTS 模型**，与 MiniCPM-o 4.5 不是同一个模型、同一条链路。HarmonyOS 将是第一个接线 MiniCPM-o 的客户端。

### 1.3 差距分析

| 能力 | 现有（V 系列 + VoxCPM2） | MiniCPM-o 4.5 需要 |
|---|---|---|
| 模型布局 | 单 gguf + mmproj（或 BaseLM+Acoustic） | 目录式 5 模块 ~10 文件（见 §2.2），下载器与清单需扩展 |
| 语音理解 | 无 | APM 音频编码 + 麦克风实时采集 + PCM 送 prefill |
| 语音合成 | 离线整段文本→WAV 文件→播放 | **流式**：`audio_output_cb_t` 逐 chunk 回调 24kHz float PCM → 边收边播 |
| 视觉 | mtmd 链路（V 系列专用） | omni 自带 `vision.cpp` + `omni_image_embed_make_*`，另一套接口 |
| 双工 | 无 | `omni_duplex_session_*` 线程模型 + 听/说切换 + 打断 |
| 桥接层 | 一次性 Promise（AsyncOp） | 长生命周期 session + 文本/音频**双通道**流式回调 |

---

## 2. 前置事实（已核实）

### 2.1 子模块侧：零修改可链接

- `tools/omni/CMakeLists.txt:12` 已定义 `add_library(omni ...)`（源码：omni/audition/vision/tts-condition-graph/token2wav，链接 ggml/llama/llama-common；非 Apple 平台 CoreML 默认 OFF，无 ObjC 依赖）。
- `tools/CMakeLists.txt` 无条件 `add_subdirectory(omni)`，现有 HarmonyOS 构建（`LLAMA_BUILD_TOOLS=ON` 路径）已会编出 `omni` 库。
- **HarmonyOS 侧只需在 `entry/src/main/cpp/CMakeLists.txt` 给 `entry` 增加 `omni` 链接，不需要改子模块任何文件。**（若确有上游 bug，走 AGENTS.md §2 的子模块提交流程。）

### 2.2 模型文件（ModelScope `OpenBMB/MiniCPM-o-4_5-gguf`，API 实测）

| 文件 | 大小 | 说明 |
|---|---|---|
| `MiniCPM-o-4_5-Q4_K_M.gguf` | 5026.7 MB | LLM（选定量化） |
| `vision/MiniCPM-o-4_5-vision-F16.gguf` | 1095.1 MB | VPM |
| `audio/MiniCPM-o-4_5-audio-F16.gguf` | 660.2 MB | APM |
| `tts/MiniCPM-o-4_5-tts-F16.gguf` | 1157.2 MB | TTS |
| `tts/MiniCPM-o-4_5-projector-F16.gguf` | 14.9 MB | TTS projector |
| `token2wav-gguf/encoder.gguf` | 151.3 MB | Token2Wav |
| `token2wav-gguf/flow_matching.gguf` | 458.3 MB | Token2Wav |
| `token2wav-gguf/flow_extra.gguf` | 13.7 MB | Token2Wav |
| `token2wav-gguf/hifigan2.gguf` | 83.2 MB | Token2Wav |
| `token2wav-gguf/prompt_cache.gguf` | 211.6 MB | Token2Wav |
| **合计** | **约 8.87 GB** | 不含 CoreML 目录与其他量化（F16/Q8_0 等不需要下载） |

下载 URL 规则：`https://www.modelscope.cn/models/OpenBMB/MiniCPM-o-4_5-gguf/resolve/master/<路径>`。
MD5/SHA 需在 M0 阶段逐文件下载后计算并写入 `ModelInfo.ets`（ModelScope API 不直接给 MD5）。

### 2.3 关键 API（`tools/omni/omni.h`）

```cpp
// 初始化（加载全部模块；duplex_mode=false 即单工）
omni_context * omni_init(common_params * params, int media_type, bool use_tts,
                         std::string tts_bin_dir, int tts_gpu_layers = -1,
                         const std::string & token2wav_device = "gpu:0",
                         bool duplex_mode = false, ...);

// 单工：prefill（文件路径式音频/图片输入；index=0 初始化系统提示词，>=1 用户输入）
bool stream_prefill(ctx, std::string aud_fname, std::string img_fname = "",
                    int index = 0, int max_slice_nums = -1, std::string text = "");
// 单工：decode（流式生成；文本走返回值/内部回调，音频走 audio_output_cb）
bool stream_decode(ctx, std::string debug_dir, int round_idx = -1);

// 流式音频输出回调（24kHz float PCM chunk，T2W 线程触发）
using audio_output_cb_t = std::function<void(const float * samples, int n_samples,
                                             int sample_rate, bool is_final)>;  // omni.h:159

// 字节式多模态输入（可替代文件路径）
omni_embed * omni_image_embed_make_with_bytes(vision_ctx *, int n_threads, const unsigned char *, int);
omni_embed * omni_audio_embed_make_with_bytes(audition_ctx *, int n_threads, audition_audio_f32 *);

// 会话管理
void omni_prepare_for_reuse(ctx);   // 不清模型重开会话
bool stop_speek(ctx);               // 打断语音输出
bool clean_kvcache(ctx);
void omni_free(ctx);

// 双工高层 API（M4 阶段）
bool     omni_duplex_session_begin(ctx, ...);
int64_t  omni_duplex_push_frame(ctx, ...);        // 立即返回，按业务节奏（如 1Hz）调用
bool     omni_duplex_wait_next_frame(ctx, ...);   // 取本帧决策与文本
void     omni_duplex_session_end(ctx);
```

注意点：
- `omni_init` 的 `tts_gpu_layers` / `token2wav_device` 默认值面向 GPU（`"gpu:0"`），**HarmonyOS 纯 CPU 必须显式传 CPU 取值**（M0 阶段验证具体参数形式）。
- `stream_prefill` 的音频/图片是**文件路径**。短期方案：PCM 写临时 WAV 到 `cacheDir` 后传路径（与 omni-cli 一致）；长期可切 `*_with_bytes` 接口。
- `omni_init` 内部已完成 index=0 的系统提示词 prefill（含参考音频 voice clone），业务侧 prefill 计数从 1 开始。

### 2.4 资源预算（12GB 旗舰机）

- 模型常驻内存：LLM 5.0GB + vision 1.1GB + audio 0.66GB + tts 1.16GB + token2wav 0.92GB ≈ **8.8GB**，加 KV cache（n_ctx 4096）与运行时缓冲，峰值预计 9.5–10.5GB。12GB 设备可行但余量很薄，必须做内存管控（§6）。
- 下载量 8.87GB，需 Wi-Fi + 磁盘剩余 ≥ 20GB 提示。
- 参考性能（官方 benchmark）：RTX 4090 TTFT <550ms、token2wav RTF 0.15x；Apple M4 Max（Metal）token2wav RTF 0.47x。**手机 CPU 无 GPU 加速，token2wav 实时性是最大未知项**（§6 风险 R1）。

---

## 3. 分阶段适配路线

### M0 准备与验证（不动 app 代码）

1. PC（mac/Linux）上构建子模块 `llama-omni-cli`，下载 §2.2 模型，跑通单工文本+音频推理：
   `llama-omni-cli -m <dir>/MiniCPM-o-4_5-Q4_K_M.gguf`（`--no-tts` 与默认各跑一次）。
2. 确认 `tts_gpu_layers` / `token2wav_device` 在纯 CPU 构建下的正确传参（读 `omni-cli.cpp` 参数解析与 `token2wav` 设备选择逻辑）。
3. 逐文件计算 10 个模型文件的 MD5，记录备用（写入 ModelInfo）。
4. 确认子模块当前 pin（bebcf16, master）与权重的 gguf 格式匹配（omni-cli 能加载即匹配）。

**验收**：omni-cli 单工语音问答在 PC 跑通；CPU 传参、MD5 清单、文件 URL 清单全部落实成文。

### M1 单工：文本 + 语音输入 → 文本输出（`use_tts=false`）

最小闭环，不加载 TTS/Token2Wav（内存降到 ~6.8GB，先行验证链路）：

- native：新增 `minicpmo_napi.cpp`（§4.2），实现 `omniInit` / `omniPrefillText` / `omniPrefillAudio` / `omniStartDecode`（仅文本通道）/ `omniReset` / `omniFree`。
- ArkTS：新增 `engine/OmniEngine.ets`（§4.4）；`AudioRecorder` 扩展流式/分段 PCM 采集，录完一段写临时 WAV 供 prefill。
- UI：聊天页加"按住说话"语音输入按钮（复用 Index.ets 消息列表与流式渲染）。
- 模型管理：ModelInfo/DownloadManager 支持目录式多文件模型（§4.5），M1 只需下载 LLM + audio 两个文件。

**验收**：真机上语音提问 → 流式文本回复；文本提问同样可用；连续 5 轮对话状态正确。

### M2 单工：+ 流式 TTS 语音输出

- `omniInit` 传 `use_tts=true`，下载补齐 tts/ + token2wav-gguf/ 共 7 个文件。
- native：`omniStartDecode` 增加第二通道——`audio_output_cb_t` 回调里拷贝 PCM 入队，经 tsfn 上推 ArkTS。
- ArkTS：`AudioPlayer` 扩展流式播放（24kHz float→int16，`AudioRenderer` 边收边写）；UI 加"朗读中"状态与打断按钮（`omniStop` → `stop_speek`）。
- **性能门槛测试**：测量真机 token2wav RTF 与首音延迟。

**验收**：语音回复可懂、无爆音；首音延迟与 RTF 记录成文；若 RTF > 1（不达实时），启用降级策略（缓冲整句再播），并在设置里提供"关闭语音输出"开关。

### M3 视觉输入

- native：`omniPrefillImage(bytes)` 走 `omni_image_embed_make_with_bytes`（或写临时文件走 `stream_prefill` 的 img_fname）。
- ArkTS：复用 `ImageCodec` 相册选图 + 降采样链路；视频帧后续可复用 `VideoFrameExtractor`。
- 下载补齐 vision/（M1/M2 若未下）。

**验收**：图文混合问答（发图后提问）正确；图片+语音混合输入正确。

### M4 双工实时通话

- native：接 `omni_duplex_session_begin/push_frame/wait_next_frame/session_end`；一个常驻 worker 线程按 ~1Hz 节奏从 ArkTS 拉 1 秒音频 chunk（+可选视频帧）push_frame，另一个循环 wait_next_frame 上推文本/决策。
- ArkTS：新增 `pages/DuplexPage.ets`（实时通话页：波形动画、听/说状态、打断按钮）；`EntryAbility` 按模型类型路由（`isOmni` → 双工页入口）。
- 防回声：播放 TTS 期间麦克风静音或 AEC 策略（参照 server 文档"mute mic while playing"）。
- KV 滑窗修剪监听（kv_cache 收缩时优雅结束会话）。

**验收**：连续实时对话 ≥1 分钟无节奏漂移；打断响应 <1s；内存无持续增长。

---

## 4. 关键模块修改清单

### 4.1 `entry/src/main/cpp/CMakeLists.txt`

- `target_link_libraries(entry ... omni)`（voxcpm2_runtime 保留）。
- include 路径已有 `tools/omni`，补 `tools/omni/token2wav`。
- 确认 `omni` 库产物形态：`add_library(omni ...)` 未指定 STATIC，随 `BUILD_SHARED_LIBS` 走。本工程子模块默认为静态则无需处理；若为动态，必须把 `omni` 加入 `LIBRARY_OUTPUT_DIRECTORY` 修复清单（与 llama/ggml/mtmd 同等待遇），否则 HAP 打包丢 `.so`。
- 首次全量编译时间将显著增加（omni + token2wav 源文件）。

### 4.2 新增 `entry/src/main/cpp/minicpmo_napi.cpp`（不动现有 `omni_napi.cpp`）

命名与现有 `initOmni/ttsGenerate/ttsFree`（VoxCPM2）错开，避免歧义。接口草案：

| NAPI 函数 | 签名（Index.d.ts） | 说明 | 线程模型 |
|---|---|---|---|
| `omniInit` | `(modelDir: string, refAudioPath: string, useTts: boolean) => Promise<string>` | 组装 5 模块路径 → `omni_init`；resolve "OK" | detached `std::thread`（加载 ~7-9GB，分钟级） |
| `omniPrefillText` | `(text: string) => Promise<number>` | `stream_prefill(ctx, "", "", idx++, -1, text)` | async_work |
| `omniPrefillAudio` | `(wavPath: string) => Promise<number>` | `stream_prefill(ctx, wavPath, "", idx++)` | async_work |
| `omniPrefillImage` | `(data: ArrayBuffer) => Promise<number>` | `omni_image_embed_make_with_bytes` 路径（M3） | async_work |
| `omniStartDecode` | `(onText: (t: string) => void, onAudio: (pcm: ArrayBuffer) => void, onDone: (cancelled: boolean) => void) => number` | `stream_decode`；文本 token + `audio_output_cb_t` PCM 双通道 | detached thread + 两个 tsfn（复用 `StreamUserPrompt` 已验证模式） |
| `omniStop` | `() => void` | `stop_speek` + 取消标志 | 同步 |
| `omniReset` | `() => Promise<number>` | `omni_prepare_for_reuse`（新会话不清模型） | async_work |
| `omniFree` | `() => void` | `omni_free` | 同步（确保无任务后调用） |

约束沿用现有约定：`audio_output_cb` 在 T2W 线程触发，**回调里只做 PCM 拷贝入 tsfn 队列，绝不触碰 napi_env**；所有 native 单例并发由 ArkTS 侧 `serial()` 链保证；接口变更遵守四处同步（`minicpmo_napi.cpp` / `napi_init.cpp` / `Index.d.ts` / `OmniEngine.ets`）。

### 4.3 `napi_init.cpp` + `types/libentry/Index.d.ts`

注册上述 8 个函数（属性描述符数组追加），`Index.d.ts` 补类型声明与返回码注释。

### 4.4 新增 `entry/src/main/ets/engine/OmniEngine.ets`

仿 `LlamaEngine` 模式：单例 + 状态机 + `serial()` 串行链。差异点：

- 状态机：`Uninitialized → LoadingModel → Ready → Prefilling → Generating(文本) / Speaking(语音) → Ready`，`Error`。
- **双通道流**：`decode()` 返回 `{ textStream: TokenStream, audioStream: PcmStream }`；TokenStream 直接复用 LlamaEngine 的 StreamImpl 模式，PcmStream 新增（queue + waiters，`next(): Promise<PcmChunk>`）。
- 会话管理：`newSession()` → `omniReset`；`interrupt()` → `omniStop`。
- 与 LlamaEngine 互斥：两个引擎共用 native 底层库，**同一时间只允许一个模型驻留**——加载 omni 前若 LlamaEngine 已加载需先 `unload`（内存也不允许双驻留）。

### 4.5 `engine/ModelInfo.ets` + `utils/DownloadManager.ets`

- ModelInfo 扩展模型描述：从"ggufPath + mmprojPath"扩展为 **`files: { remotePath, localPath, md5, sizeBytes }[]`**（保留旧字段兼容现有 4 个模型），新增条目 `minicpm-o-4_5`（10 文件，isOmni=true）。
- DownloadManager：现有"单文件多源竞速"逻辑不变，外层循环改为遍历文件清单（含子目录创建 `audio/` `tts/` `vision/` `token2wav-gguf/`）；总进度 = 已完成字节/总字节；下载前检查磁盘剩余 ≥ 20GB 并提示 8.87GB 下载量。
- 源：M 阶段先只接 ModelScope 单源（国内稳定），HF 镜像作为备选源；MD5 逐文件校验（M0 产出）。
- 沙箱目录沿用 `files/models/minicpm-o-4_5/`，README 补 `hdc file send` 侧载命令（开发期必备，8.87GB 下载很慢）。

### 4.6 `utils/AudioRecorder.ets` / `AudioPlayer.ets`

- AudioRecorder：新增"分段录制"模式——M1 按住说话录一段写 WAV（16kHz，复用现有 WAV 头逻辑）；M4 改为 1 秒定长 chunk 连续产出（duplex 节奏）。
- AudioPlayer：新增 `playStream(sampleRate=24000)`：`AudioRenderer` 持续打开，`writePcm(chunk)` 边收边播，`flush()` 结束；float32→int16 转换放在 ArkTS 或 native 侧任选（建议 native 侧转好，PCM16 直接上推，省一次 ArkTS 转换）。

### 4.7 UI 与路由

- `EntryAbility.ets`：模型类型三分流（V 系列聊天 / VoxCPM2 TTS / MiniCPM-o）。
- M1/M2：复用 `pages/Index.ets`，按引擎类型切换输入栏（加语音按钮、朗读状态）。
- M4：新增 `pages/DuplexPage.ets` + `resources/base/profile/main_pages.json` 注册。
- `module.json5`：`requestPermissions` 增加 `ohos.permission.MICROPHONE`（含 reason），运行时 `abilityAccessCtrl` 申请。

### 4.8 配置与文档

- `ModelInfo.ets` 的 omni 条目增加设备门槛标记（minRamGb=12），ModelManager 页面对低内存设备直接拦截提示。
- README_zh.md 补 omni 模型下载/侧载/机型要求章节。
- 版本与发布：遵循 AGENTS.md §5（`app.version` 只动 `build-profile.json5`，命名 `MiniCPM-V-demo-HarmonyOS-v<MAJOR.MINOR>.hap`）。

---

## 5. 线程与并发设计（native 侧）

```
ArkTS 主线程                     native worker 线程                omni 内部线程
─────────────                   ─────────────────────            ─────────────────
omniInit() ──Promise──►         detached thread:
                                  omni_init(加载 5 模块)            (TTS/T2W 线程启动)
omniStartDecode(cbs) ──►        detached thread:
                                  stream_decode()
                                    ├─ 文本 token ──► tsfn_text ──► onText (JS)
                                    └─ (omni 内部) TTS/T2W ──► audio_output_cb
                                         └─ 拷贝 PCM ──► tsfn_audio ──► onAudio (JS)
                                  结束/取消 ──► tsfn_done ──► onDone (JS)
```

- 复用 `llama_napi.cpp` 已验证的三件套：detached `std::thread` + `napi_create_threadsafe_function`（无界队列）+ 结束恰好一次 `onDone`。
- 单实例锁：`g_omni_running` 原子标志（同 `g_stream_running`）。
- 取消：`g_omni_cancel` + `stop_speek`；worker 循环每步检查。
- **禁止**在 `audio_output_cb_t`（T2W 线程上下文）里调用任何 napi API——只 `memcpy` 到堆块后 `napi_call_threadsafe_function`（blocking 模式）。

---

## 6. 风险与对策

| # | 风险 | 影响 | 对策 |
|---|---|---|---|
| R1 | **token2wav 手机 CPU 实时性未知**（M4 Max Metal RTF 0.47x，CPU-only 手机可能 >1x） | 语音输出不实时，体验受损 | M2 设性能门槛实测；不达标则：整句缓冲后播放、或 M2 降级为可选开关；后续评估 GGUF 量化 vocoder / 降采样 |
| R2 | 内存峰值 ~10GB，12GB 设备余量薄 | OOM 被杀 | M1 不载 TTS/T2W 先验证；加载期间禁后台切换；`omniReset` 替代反复 init/free；KV cache 用滑窗（子模块自带 sliding_window_*）；低内存设备拦截 |
| R3 | `stream_prefill` 文件路径式 API 与移动端沙箱 IO | 每次语音输入多一次落盘 | 短期接受（cacheDir 临时 WAV，omni-cli 同款）；性能敏感后切 `*_with_bytes` |
| R4 | `tts_gpu_layers=-1` / `token2wav_device="gpu:0"` 默认面向 GPU | CPU 下行为未验证 | M0 在 PC CPU 构建上验证正确传参（读 omni-cli 参数处理） |
| R5 | 全量编译时间大幅增加（omni+token2wav） | 开发迭代变慢 | 首次构建后台跑；增量编译不受影响；必要时拆分 .so |
| R6 | 子模块 pin（bebcf16）与权重格式漂移 | 加载失败 | M0 omni-cli 验证；需要上游修复时走 AGENTS.md §2 流程（先推 tc-mb/llama.cpp-omni:master，再 bump 指针），**不换分支** |
| R7 | 双工节奏漂移（漏发音频帧导致时序漂移） | M4 对话失步 | 静音也要发 1s 静音帧（server 文档明确要求）；push_frame 严格 1Hz |
| R8 | 8.87GB 模型分发 | 下载慢/失败 | 多文件断点续传复用现有 agent 下载；MD5 逐文件校验；README 提供 hdc 侧载 |

---

## 7. 验证方案

- **构建**：`./scripts/build_hap.sh`（native + ArkTS + 打包），首次全量编译通过；`hdc` 安装真机。
- **M1**：文本/语音提问 → 流式文本回复；5 轮多轮对话；`hilog | grep minicpm-v` 无 native 崩溃。
- **M2**：语音输出可懂度人工抽查；首音延迟、token2wav RTF 记录；打断后立即静音。
- **M3**：图片+文本、图片+语音混合问答正确。
- **M4**：1 分钟连续双工无漂移；打断响应 <1s；会话结束内存回落至基线。
- **回归**：V 系列聊天、VoxCPM2 TTS 两条旧链路功能不变（omni 接入不得影响现有模型）。

---

## 8. 工作量与里程碑建议

| 里程碑 | 内容 | 预估 |
|---|---|---|
| M0 | PC 验证 + 参数/MD5/URL 清单 | 1–2 天 |
| M1 | CMake + minicpmo_napi + OmniEngine + 录音 + 模型下载扩展 + UI 语音输入 | 5–8 天 |
| M2 | 流式 TTS 通道 + 流式播放 + 性能门槛 | 3–5 天 |
| M3 | 视觉接入 | 2–3 天 |
| M4 | 双工 session + DuplexPage + 防回声 | 5–8 天 |

关键路径：M0 的 CPU 传参验证与 M2 的 token2wav 性能实测是后续所有排期的前提，应最先做。

---

## 附：关键源码索引

- 子模块：`tools/omni/omni.h`（API :487-518、audio_output_cb :159、duplex session :563-584）、`omni-cli.cpp`（单工调用顺序、模型路径推导 :103-111）、`test/test-duplex.cpp`（双工参考）、`tools/omni/CMakeLists.txt:12`（omni 库 target）
- 本工程：`entry/src/main/cpp/CMakeLists.txt`、`llama_napi.cpp`（tsfn 线程模式 :970 起）、`omni_napi.cpp`（Promise 模式）、`napi_init.cpp`、`types/libentry/Index.d.ts`
- ArkTS：`engine/LlamaEngine.ets`（单例/serial/TokenStream 范式）、`engine/ModelInfo.ets`、`utils/DownloadManager.ets`、`utils/AudioRecorder.ets`、`utils/AudioPlayer.ets`
