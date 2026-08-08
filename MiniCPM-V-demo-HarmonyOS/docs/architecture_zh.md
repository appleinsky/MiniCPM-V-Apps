# MiniCPM-V HarmonyOS Demo — 架构设计分析

> 本文基于 `MiniCPM-V-demo-HarmonyOS/` 源码逐文件分析整理，覆盖：整体分层架构、模块职责与依赖关系、
> 核心调用链（启动 / 聊天 / 多模态 / TTS），以及 native 层如何通过 NAPI 调用 `llama.cpp-omni`
> 子模块完成端侧推理。
>
> 注：分析时本机 `llama.cpp-omni` 子模块未检出（空目录），其子模块内部结构系从
> `entry/src/main/cpp/CMakeLists.txt` 的 include 路径、链接 target 与 NAPI 源码的 `#include`
> 反推得出，已在 §6.4 单独标注。

---

## 1. 总览：三层架构

本 demo 是 MiniCPM-V 多模态大模型在 HarmonyOS NEXT 上的**纯端侧推理**应用（聊天 + 图片/视频理解 + VoxCPM2 语音合成），整体分三层：

```
┌─────────────────────────────────────────────────────────────┐
│  UI 层 (ArkUI / ArkTS)                                       │
│  pages/Index.ets · pages/ModelManager.ets · pages/TtsPage.ets│
│  components/{ChatMessageList, UserMessageItem, AiMessageItem…}│
├─────────────────────────────────────────────────────────────┤
│  引擎层 (ArkTS 单例)                                          │
│  engine/LlamaEngine.ets  ── 状态机 + 串行队列 + TokenStream   │
│  engine/TtsEngine.ets    ── VoxCPM2 TTS 同构封装              │
│  utils/{DownloadManager, ImageCodec, VideoFrameExtractor…}   │
├─────────────────────────────────────────────────────────────┤
│  native 层 (C++ / Node-API → libentry.so)                    │
│  napi_init.cpp   模块注册（18 个导出函数）                     │
│  llama_napi.cpp  LLM + 视觉推理（译自 Android llama_jni.cpp） │
│  omni_napi.cpp   VoxCPM2 TTS（译自 Android omni_jni.cpp）     │
├─────────────────────────────────────────────────────────────┤
│  llama.cpp-omni 子模块（仓库根，三端共享）                     │
│  llama / ggml / common / tools/mtmd / tools/omni/voxcpm2     │
└─────────────────────────────────────────────────────────────┘
```

关键事实：

- HarmonyOS 端是 **Android Kotlin demo 的逐行移植**：`LlamaEngine.ets` ↔ `LlamaEngine.kt`，`llama_napi.cpp` ↔ `llama_jni.cpp`（仅 ABI 层从 JNI 换成 Node-API）。状态机、推理参数、下载竞速语义、抽帧规则、MD5 清单与 iOS/Android 完全一致。
- UI 与 native 之间**只有一个边界**：`libentry.so`（18 个导出函数，见 §5.2）。ArkTS 侧通过 `import nativeEngine from 'libentry.so'` 导入。
- 所有模型推理都在端侧 CPU 上跑（`use_gpu=false`，arm64 走 KleidiAI 内核），模型文件（GGUF）运行时下载或 `hdc` 侧载到应用沙箱。

---

## 2. 目录结构与模块职责

### 2.1 ArkTS 层（`entry/src/main/ets/`）

| 文件 | 职责 |
|---|---|
| `entryability/EntryAbility.ets` | UIAbility 入口。`onCreate`：应用持久化语言 + 旧版模型文件布局迁移；`onWindowStageCreate`：读取上次选中的模型预热引擎缓存，并按模型类型（`isTts`）分流加载 `pages/Index` 或 `pages/TtsPage` |
| `pages/Index.ets` | 聊天主页。消息列表、输入栏、选图/选视频、发送/停止、流式渲染驱动 |
| `pages/ModelManager.ets` | 模型管理页。模型选择、下载（带进度条）、加载、删除 |
| `pages/TtsPage.ets` | TTS 页。文本输入、参考音频（录音/预设）选择、生成与播放 |
| `engine/LlamaEngine.ets` | **核心**（~900 行）。推理引擎单例：状态机、Promise 链串行化、TokenStream 流式接口、图像/视频 prefill、模型路径与偏好持久化、旧文件迁移、下载委托 |
| `engine/LlamaState.ets` | 状态机定义（11 个状态） |
| `engine/ModelInfo.ets` | 模型清单 `AVAILABLE_MODELS`（V-4 / V-4.6 / minicpm5-0.9b 纯文本 / voxcpm2 TTS），含 HF/ModelScope 仓库、OBS 直链、远端文件名、MD5、旧文件名映射与待清理清单 |
| `engine/TtsEngine.ets` | VoxCPM2 TTS 引擎单例，与 LlamaEngine 同一套"单例 + 串行链 + 状态机"模式 |
| `utils/DownloadManager.ets` | 无状态下载封装：HF/ModelScope/OBS 多源竞速 + 流式 MD5 校验 |
| `utils/ImageCodec.ets` | 系统相册选择 + 图片解码降采样（长边 ≤1024px）+ PNG 重编码为 `ArrayBuffer` |
| `utils/VideoFrameExtractor.ets` | 视频抽帧：≤64s 按 1fps，否则均匀采 64 帧，逐帧缩放 + PNG 编码 |
| `utils/AudioRecorder.ets` / `AudioPlayer.ets` | 16kHz PCM 录音（手写 WAV 头落盘）/ WAV 流式播放（运行时解析采样率，TTS 输出 48kHz） |
| `utils/MarkdownParser.ets` / `MarkdownEscape.ets` | AI 回复的 Markdown 解析与文本规范化 |
| `components/` | `ChatMessageList`（IDataSource，LazyForEach 增量通知）、`WelcomeCard`、`UserMessageItem`、`AiMessageItem`（Markdown + `<think>` 折叠 + 停止按钮）、`ImageSliceDialog`（切片数 1..9 滑块） |
| `data/ChatMessage.ets` | `@Observed` tagged 消息类（`kind: welcome/user/ai`） |
| `manager/LocaleManager.ets` | 中/英切换，持久化到 preferences |

### 2.2 native 层（`entry/src/main/cpp/` → `libentry.so`）

| 文件 | 职责 |
|---|---|
| `napi_init.cpp` | 纯注册层：18 个 `napi_property_descriptor` 挂到 exports；`__attribute__((constructor))` 在 .so 加载时 `napi_module_register`（模块名 `entry`） |
| `llama_napi.cpp`（1047 行） | LLM + 多模态视觉推理。模型加载、mtmd 视觉上下文、prompt 格式化、流式 token 生成、context shifting |
| `omni_napi.cpp`（355 行） | VoxCPM2 TTS 桥接：`VoxCPM2Runtime` 单例的加载 / 生成（支持音色克隆）/ 释放 |
| `hilog_log.h` | 日志适配：`LOG*` 宏 → `OH_LOG_Print`（domain `0xC0DE`，tag `minicpm-v`），并作为 `llama_log_set` 回调接管 ggml 日志 |
| `types/libentry/Index.d.ts` | ArkTS 侧类型声明；`oh-package.json5` 声明 `"name": "libentry.so"` |

**模块名契约（三处一致）**：`napi_module.nm_modname = "entry"` ↔ `oh-package.json5` 的 `"libentry.so"` ↔ ArkTS `import ... from 'libentry.so'`。接口变更需四处同步：`llama_napi.cpp` / `napi_init.cpp` / `Index.d.ts` / `LlamaEngine.ets`（`Index.d.ts` 文件头注释明确要求）。

### 2.3 依赖关系（谁 import 谁）

```
EntryAbility ──► LlamaEngine(warmCache/迁移)、LocaleManager、ModelInfo
pages/Index ──► LlamaEngine(单例)、ChatMessageList、ImageCodec、VideoFrameExtractor
pages/ModelManager ──► LlamaEngine(同一单例)         （两页共享一个引擎单例）
pages/TtsPage ──► TtsEngine、AudioRecorder、AudioPlayer
LlamaEngine ──► LlamaState、ModelInfo、DownloadManager、'libentry.so'
TtsEngine ──► 'libentry.so'（initOmni/ttsGenerate/ttsFree）+ 复用 LlamaEngine 的路径辅助
AiMessageItem ──► MarkdownParser、MarkdownEscape
```

---

## 3. 关键设计模式

### 3.1 LlamaEngine：单例 + 状态机 + 串行队列

**单例**：`LlamaEngine.getInstance(context)`，构造时同步调 `nativeEngine.init(nativeLibDir)`（`nativeLibDir = bundleCodeDir/libs/arm64`），并预建 `filesDir/models/<modelId>` 目录（方便 `hdc file send` 侧载）。Index 与 ModelManager 两页通过 `addListener` 订阅同一实例。

**状态机**（`LlamaState.ets`，11 状态，字符串判别 + 可选 errorMessage）：

```
Uninitialized → Initializing → Initialized → LoadingModel → ModelReady
ModelReady → ProcessingSystemPrompt → ModelReady
ModelReady → PrefillingImage      → ModelReady     （图片/视频 prefill）
ModelReady → ProcessingUserPrompt → Generating → ModelReady
ModelReady → UnloadingModel → Initialized
任意状态 → Error(message)
```

附加标志：`mmprojLoaded`（视觉可用）、`readyForSystemPrompt`。`setState()` 向所有 `StateListener` 广播，单个监听器异常被 catch，不影响其他监听器。

**串行化**：核心是 `private serial<T>(fn)`——把所有 native 操作追加到一条 Promise 链（`this.chain = this.chain.then(...)`），等价于 Android 的 `Dispatchers.IO.limitedParallelism(1)`。任意时刻至多一个 LLM 操作在飞行。一个刻意的细节：`sendUserPrompt` 的状态检查放在 serial 块**内部**，因此用户在图片 prefill 进行中发出的文本会排队等待，而不是被 "PrefillingImage" 状态错误丢弃。

### 3.2 TokenStream：流式 token 的 ArkTS 侧抽象

`sendUserPrompt(message, predictLength=512)` 返回：

```
TokenStream { next(): Promise<TokenChunk>; cancel(): void }
```

（ArkTS 严格模式禁用 `Symbol.asyncIterator`，故用显式 `next()`。）内部 `StreamImpl` 维护 `queue: string[]` 缓冲 + 挂起的 `next()` 解析器：native 每回调一个 token → `appendToken` → `drain()` 唤醒等待者；native 回调 `onDone(cancelled)`（恰好一次）→ 状态回 `ModelReady` → `finish()` 结束流。取消走 `stream.cancel()` → `nativeEngine.cancelGeneration()`。

### 3.3 native 层的两把异步机制及其分工

HarmonyOS 有主线程 3 秒看门狗（`THREAD_BLOCK_3S` → `APP_INPUT_BLOCK` → SIGKILL，表现为"闪退"），而一次图片 prefill（stb_image 解码 + N 切片 ViT + perceiver + 数百 token 的 `llama_decode`）在手机 CPU 上要 10–30 秒。native 层按"事件数量"选机制：

| 场景 | 机制 | 原因 |
|---|---|---|
| `prefillImage`（单完成事件） | `napi_async_work` + Promise（libuv worker 线程） | 只需一次 resolve/reject |
| `streamUserPrompt`（每 token 一个事件） | 两个 **threadsafe function**（onToken / onDone）+ detached `std::thread` | 多事件跨线程投递，tsfn 是唯一选项 |
| `initOmni` / `ttsGenerate` | detached `std::thread` + 无回调 tsfn（纯跨线程队列）+ Promise | 源码注释记录：`napi_async_work` 在这些路径上不能可靠移出主线程，3 秒看门狗仍会触发 |

native 侧自身只有 `g_stream_running` 一把原子锁保证单流；其余并发安全依赖 ArkTS 侧 `serial()` 链的约定（native 注释明确说明这一点）。

### 3.4 native 全局状态

裸指针单例（非 RAII）：`g_model` / `g_context` / `g_batch` / `g_sampler` / `g_chat_templates` / `g_ctx_vision`（`mtmd_context*`），加上会话状态（`chat_msgs`、`current_position`、`system_prompt_position`、`stop_generation_position`、`cached_token_chars` …）与原子标志（`g_cancel_generation`、`g_stream_running`）。`omni_napi.cpp` 的 `g_runtime`（`VoxCPM2Runtime*`）与这套状态**完全独立**，两者只共享 ggml/llama 底层库和异步模式。

---

## 4. 核心调用链

### 4.1 App 启动 → 模型就绪

```
EntryAbility.onCreate
  ├─ LocaleManager.applyOnAppStart()
  └─ LlamaEngine.migrateLegacyLayoutIfNeeded()   # 平铺文件迁入 per-model 目录、旧文件改名、删除不兼容旧 mmproj
EntryAbility.onWindowStageCreate
  └─ preferences 读 selected_model_id → LlamaEngine.warmCache() → loadPage(Index / TtsPage)

Index.onEngineState('Initialized')（首次）
  └─ loadDefaultModel()
      1. getSelectedModel() → ModelInfo.findModelById()
      2. fs.accessSync 检查 gguf / mmproj 是否齐全
      3. 缺失 → LlamaEngine.downloadModels(ctx, onProgress)
                └─ DownloadManager.downloadModelsForSelected()
                    · 组装源列表：HF resolve URL + ModelScope resolve URL + 可选 OBS 直链
                    · 快路径：文件已存在且流式 MD5 匹配 → 跳过
                    · 竞速：每源一个 @ohos.request.agent 任务（.r{i}.tmp），
                            第一个 progress 回调 processed>0 的源获胜，其余 stop + 删临时文件
                    · 胜者 rename 到正式路径 + MD5 复核（不匹配则删除报错）
      4. engine.loadModel(modelPath, mmprojPath)  ── serial 块内：
           · 已加载则先 unload（ModelReady → UnloadingModel → Initialized）
           · setState(LoadingModel)
           · nativeEngine.load(modelPath)              → llama_model_load_from_file
           · nativeEngine.loadMmproj(mmprojPath, sliceCap) → mtmd_init_from_file
               （失败则删除该 mmproj 以便重下，降级为纯文本继续）
           · nativeEngine.setMinicpmvVersion(mv)       # ArkTS 按模型 id 推导（4.6→46，V-4→5）
           · nativeEngine.prepare()                    # 建 context/batch/templates/sampler
           · setState(ModelReady)
```

### 4.2 发送文本消息 → 流式渲染（主链路）

```
Index.onClickSend()                                    Index.ets:468
  ├─ messageList.push(ChatMessage.user(...))           # 用户气泡上屏
  ├─ messageList.push(ChatMessage.ai('', isGenerating=true))  # 空白 AI 气泡
  ├─ stream = engine.sendUserPrompt(text, 512)         LlamaEngine.ets:480
  │    └─ serial( … ) 入队：
  │         状态检查 ModelReady → setState(ProcessingUserPrompt)
  │         → nativeEngine.streamUserPrompt(msg, predictLen, onToken, onDone)   [napi]
  │         → setState(Generating)
  │
  │   【native worker 线程】prefill → 逐 token 采样/llama_decode
  │     → UTF-8 完整 chunk 经 tsfn 投递回 JS 主线程 → onToken(token)
  │
  ├─ StreamImpl.appendToken → drain 唤醒 next()
  └─ UI 循环：while(true){ chunk = await stream.next();
                 acc += chunk.value; aiMsg.text = acc;
                 messageList.notifyChange(aiIdx); scrollToEnd(); }
       # @Observed ChatMessage + notifyChange → AiMessageItem 增量重渲染（Markdown）

native 结束 → onDone(cancelled)（恰好一次）→ setState(ModelReady) → stream.finish()
中途停止：AiMessageItem onStop → stream.cancel() → nativeEngine.cancelGeneration()
```

### 4.3 图片 / 视频消息

```
图片：Index 选图 → ImageCodec（相册选择 → 解码降采样长边≤1024 → PNG 字节）
      → 用户图片气泡上屏 → engine.prefillImage(pngBytes)      # serial 块内，状态 PrefillingImage
      → nativeEngine.prefillImage(ArrayBuffer)                # Promise，libuv worker 线程
      → 完成后 isImagePrefilled=true，之后发文本走 §4.2 主链路

视频（仅 V-4.6，native getMinicpmvVersion() ∈ {46,460,461}）：
      VideoFrameExtractor（AVMetadataExtractor 读时长 → ≤64s 按 1fps / 否则均匀 64 帧
      → AVImageGenerator 逐帧取 PixelMap → 缩放 + PNG）
      → engine.prefillVideoFrames(frames, onProgress)         # 整个循环占一个 serial 槽位
      → 循环 nativeEngine.prefillImage(frames[i])             # 期间 image_max_slice_nums 强制为 1
      → onProgress(current, total) 回报 "处理中 5/64"
```

### 4.4 TTS（VoxCPM2）

```
EntryAbility 按 selected_model.isTts 分流 → pages/TtsPage
TtsPage.onPageShow → TtsEngine.loadModel(baseLmPath, acousticPath)   # serial 块内
  → 已加载先 nativeEngine.ttsFree()
  → nativeEngine.initOmni(baseLm, acoustic)  → Promise（detached std::thread 加载 ~2.8GB 双 GGUF）
生成：engine.generate(text, cfg=2.0, timesteps=5, refWavPath, outPath)
  → nativeEngine.ttsGenerate(...)  → Promise（worker 线程 CFM 解码循环）
       · refWavPath 非空 → readWavF32 + generate_with_clone（音色克隆）
       · 否则 generate；结果 writeWavI16 以 sample_rate 写盘
播放：AudioPlayer.play(outPath)（解析 WAV 头采样率 48kHz，AudioRenderer 4KB 流式写入）
参考音频来源：AudioRecorder（麦克风 16kHz WAV）或 rawfile 预设 ref_female/ref_male.wav
```

---

## 5. native 层与 llama.cpp-omni 的对接

### 5.1 CMake 组织（`entry/src/main/cpp/CMakeLists.txt`）

- `LLAMA_SRC = ${CMAKE_CURRENT_LIST_DIR}/../../../../../llama.cpp-omni`（上溯到仓库根；可用 `-DLLAMA_SRC=` 覆盖；不存在则 `FATAL_ERROR` 提示初始化子模块）。
- `add_subdirectory(${LLAMA_SRC} build-llama)` 把整棵子模块树并入构建；`mtmd` / `voxcpm2_*` 等 target 由子模块自己的 `tools/CMakeLists.txt` 在 `LLAMA_BUILD_TOOLS=ON` 时添加，本文件不得重复添加（CMP0002）。
- 产物：`add_library(entry SHARED napi_init.cpp llama_napi.cpp omni_napi.cpp)` → `libentry.so`。
- ABI 分支：`arm64-v8a` → `GGML_SYSTEM_ARCH=ARM` + `GGML_CPU_KLEIDIAI=ON`；`x86_64` → KleidiAI OFF。**首版未开 OpenMP**（Android 开了），作为后续可选优化。
- 链接：`llama`、`llama-common`、`mtmd`、`voxcpm2_runtime`（STATIC，传递依赖 `voxcpm2_llm`/`voxcpm2_fsq`/`voxcpm2_acoustic`）、`libace_napi.z.so`、`libhilog_ndk.z.so`。
- HAP 打包修复：对 `llama`/`ggml`/`ggml-base`/`ggml-cpu`/`llama-common`/`mtmd` 强制 `LIBRARY_OUTPUT_DIRECTORY=${CMAKE_LIBRARY_OUTPUT_DIRECTORY}`，否则 hvigor 打包丢失带版本的 `.so.0` 软链，动态链接器按 SONAME 找不到库（对应 commit b76af79 / PR #34）。

### 5.2 NAPI 导出接口一览（`Index.d.ts`，18 个）

同步函数（返回 `number` 为返回码，0=成功）：

| 函数 | 签名 | 说明 |
|---|---|---|
| `init` | `(nativeLibDir: string) => void` | 注册 hilog 回调、`ggml_backend_load_all_from_path`、`llama_backend_init` |
| `load` | `(modelPath: string) => number` | `llama_model_load_from_file`（默认参数，无 GPU offload） |
| `loadMmproj` | `(mmprojPath: string, imageMaxSliceNums: number) => number` | `mtmd_init_from_file`；slice 1..9，-1=模型默认 |
| `getMinicpmvVersion` | `() => number` | 当前 mmproj 的家族版本（0/46/460/461），门控视频理解 |
| `setMinicpmvVersion` | `(version: number) => void` | ArkTS 下推版本，供 `prepare` 选 n_ctx / assistant 前缀 |
| `setImageMaxSliceNums` | `(n: number) => void` | 上游 mtmd 已移除运行时 API，native 为 no-op（兼容保留） |
| `prepare` | `() => number` | 建 context/batch/chat templates/sampler |
| `systemInfo` | `() => string` | 系统信息字符串 |
| `processSystemPrompt` | `(prompt: string) => number` | 处理系统提示词（默认不使用，对齐 iOS） |
| `fullReset` | `() => void` | 清 KV 并重建 context（"新会话"，模型不卸载） |
| `cancelGeneration` | `() => void` | 置 `g_cancel_generation` |
| `unload` | `() => void` | 释放 mtmd/context/sampler/model 全套 |
| `shutdown` | `() => void` | `llama_backend_free` |

异步 / 流式函数：

| 函数 | 签名 | 说明 |
|---|---|---|
| `streamUserPrompt` | `(prompt, predictLength, onToken: (t: string) => void, onDone: (cancelled: boolean) => void) => number` | 折叠 prefill + 逐 token 生成；返回 0 表示流启动成功；`onDone` 恰好回调一次 |
| `prefillImage` | `(data: ArrayBuffer) => Promise<number>` | 图像 prefill（PNG/JPEG 字节），libuv worker 执行；reject 码：1 无 mmproj / 2 bad buffer / 3 解码失败 / 4 tokenize 失败 / 5 eval 失败 |
| `initOmni` | `(baseLmPath, acousticPath) => Promise<string>` | VoxCPM2：加载 BaseLM + Acoustic GGUF，resolve "OK" |
| `ttsGenerate` | `(text, cfgValue, timesteps, refWavPath, outputPath) => Promise<string>` | TTS 生成 WAV，resolve "OK" |
| `ttsFree` | `() => void` | 释放 VoxCPM2Runtime |

### 5.3 推理参数汇总（`llama_napi.cpp`）

| 参数 | 值 | 说明 |
|---|---|---|
| `n_threads` / `n_threads_batch` | 4 | mtmd 侧同值，三端一致 |
| `n_ctx` | 4096（默认）/ 8192（V-4.6，version ∈ {46,460,461}） | 视频理解最多 64 帧需更大 KV 预算 |
| `n_batch` / `n_ubatch` | 2048 | 同时是 `llama_batch_init` 容量 |
| 采样 | `temp=0.7`，`top_k=0`，`top_p=1.0`，`penalty_repeat=1.0` | 即纯 temperature 采样，三端一致 |
| `image_max_slice_nums` | 默认 9（1..9，-1=模型默认） | 由 mmproj 内嵌 hparams 在 mtmd init 时生效 |
| `OVERFLOW_HEADROOM` | 4 | 距 n_ctx 4 token 即触发 context shifting |
| 每轮 n_predict | 512（ArkTS `DEFAULT_PREDICT_LENGTH`） | 只用于计算 `stop_generation_position` |
| TTS 默认 | cfg=2.0，timesteps=5，max_steps=200 | CPU 推理（`use_gpu_backend=false`） |

### 5.4 推理内部流程（`streamUserPrompt` 的 native 侧）

1. **启动**（JS 线程）：创建两个 tsfn（`tsfn_token` 绑 onToken、`tsfn_done` 绑 onDone，无界队列），`g_stream_running.exchange(true)` 保证单流，`std::thread(stream_worker).detach()`，立即返回 0。
2. **Prefill**（worker 线程）：`reset_short_term_states` → 格式化 prompt——mtmd 路径手工拼 `"<|im_start|>user\n...<|im_end|>\n"` + assistant 前缀（46/460 instruct：`"<|im_start|>assistant\n<think>\n\n</think>\n\n"`；461 thinking：`"<|im_start|>assistant\n"`；**不注入默认 system prompt**，避免英文偏见）→ `mtmd_tokenize` + `mtmd_helper_eval_chunks(logits=true)`；纯文本路径走 chat template + 按 2048 分批 `llama_decode`。`stop_generation_position = current_position + n_predict`。
3. **生成循环**：上下文将满（`current_position >= n_ctx - 4`）→ `shift_context()`（丢弃 system prompt 之后的一半 KV 并前移，保住 system prompt）；到停止位或被取消则退出。每步：`common_sampler_sample` → `common_sampler_accept` → EOG 判定 → batch 加 token + `llama_decode` → `common_token_to_piece` 追加到 `cached_token_chars` → **手写 `is_valid_utf8` 校验通过**（处理跨 token 的多字节字符）才经 tsfn 发一个 chunk。EOG 时把 assistant 回合记入会话历史。
4. **收尾**：投 `onDone(cancelled)`（恰好一次，含 prefill 失败路径）→ 释放两个 tsfn → `g_stream_running=false`。

图片 prefill（`PrefillImage`）走 `napi_async_work`：JS 线程先把 ArrayBuffer **拷贝**到 `std::vector<uint8_t>`（防 GC）→ worker 线程 `mtmd_helper_bitmap_init_from_buf`（内部 stb_image 解码）→ `mtmd_tokenize` → `mtmd_helper_eval_chunks(logits=false)` → 回调线程提交 `current_position` 并 resolve/reject。

### 5.5 VoxCPM2 TTS（`omni_napi.cpp`）

名字带 "omni" 但当前**只做语音合成输出**，不做音频理解。桥接子模块 `tools/omni/voxcpm2` 的 `VoxCPM2Runtime`：全局单例 `g_runtime` 与 LLM 侧状态完全独立；`InitOmni` 在 detached 线程加载 BaseLM + Acoustic 两个 GGUF（CPU，`use_gpu_backend=false`）；`TtsGenerate` 构造 `VoxCPM2GenerateParams{cfg_value, inference_timesteps, max_steps=200}`，有参考音频走 `generate_with_clone`（音色克隆，手写 WAV 解析 int16→float），否则 `generate`，输出手写 RIFF/WAVE 头以 `sample_rate()` 落盘。

---

## 6. 补充说明

### 6.1 跨平台一致性

| 维度 | iOS | Android | HarmonyOS |
|---|---|---|---|
| 推理参数来源 | `MTMDParams.swift` | `llama_jni.cpp` | `llama_napi.cpp` |
| n_threads / n_ctx / n_batch | 4 / 4096 / 2048 | 同 | 同 |
| 采样 | temp=0.7, top_k=0, top_p=1.0 | 同 | 同 |
| 模型清单 | `MiniCPMModelConst.swift` | `ModelInfo.kt` | `ModelInfo.ets` |
| OBS 直链 / MD5 | 严格相同 | 严格相同 | 严格相同 |

MD5 注册的模型：仅 `minicpm-v-4_6-instruct`（gguf+mmproj）与 `voxcpm2`（BaseLM+Acoustic）；`minicpm-v-4` 与 `minicpm5-0.9b` 的 MD5 为 null（下载后不校验）。

### 6.2 已知限制 / 注意事项

- **`llama.cpp-omni` 子模块分析时未检出**（空目录）：其顶层结构（`src/`+`include/`、`ggml/`、`common/`、`tools/mtmd/`、`tools/omni/voxcpm2/`、`vendor/`）系从 CMake include 路径与 NAPI `#include` 反推；`VoxCPM2Runtime` 内部实现、`mtmd_helper_eval_chunks` 细节未经本机核实。验证需先 `git submodule update --init --depth 1 --single-branch`。
- **OpenMP 未开**：可在 `entry/build-profile.json5` 改 `-DGGML_OPENMP=ON`，需确认 ohos-ndk 的 OpenMP 运行时（README §6 列为可选优化）。
- **KleidiAI 指令集**：当前 `armv8.2-a+dotprod+fp16`（最大兼容），可升级到 Android 同款 `armv8.6-a+dotprod+i8mm+fp16+bf16`。
- **`setImageMaxSliceNums` 为 no-op**：上游 master mtmd 已移除运行时 override，切片上限在 mtmd context 创建时由 mmproj hparams 决定。
- **mmproj 布局迁移**：本分支期望 `clip.projector_type=merger`（与上游标准转换产物不同）；换 mmproj 时需改文件名并把旧名加入 `STALE_MMPROJ_NAMES` 清理清单，`EntryAbility` 启动迁移会处理（见 AGENTS.md §6）。
- **调试通道**：聊天页长按图片按钮轮播 rawfile 内置测试图（`test_image.png` 等），先 `clearContext` 再 prefill，便于无相册权限下验证视觉链路。

---

## 7. 关键文件索引

- ArkTS 引擎：`entry/src/main/ets/engine/LlamaEngine.ets`（状态机/串行链/TokenStream）、`LlamaState.ets`、`ModelInfo.ets`、`TtsEngine.ets`
- 页面：`entry/src/main/ets/pages/Index.ets`（`onClickSend` :468、`loadDefaultModel` :179）、`ModelManager.ets`、`TtsPage.ets`
- native：`entry/src/main/cpp/llama_napi.cpp`（参数区 :53-62、`StreamUserPrompt` :970）、`omni_napi.cpp`、`napi_init.cpp`、`CMakeLists.txt`
- 接口声明：`entry/src/main/cpp/types/libentry/Index.d.ts`
- Android 对照：`MiniCPM-V-demo-Android/app/src/main/cpp/llama_jni.cpp` / `omni_jni.cpp`（逻辑等价）
