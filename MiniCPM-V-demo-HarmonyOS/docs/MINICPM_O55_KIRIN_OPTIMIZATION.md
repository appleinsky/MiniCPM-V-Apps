# MiniCPM-o 5.5 (35B-A3B) 麒麟全平台全双工多模态实时推理优化与前端开发文档

本文档系统记录 **MiniCPM-o 5.5 (35B-A3B)** 在 **Kirin 9050（Mate 90 Pro Max）**、**Kirin 9035（Mate 90 Pro）** 与 **Kirin X90（MatePad Edge / 鸿蒙电脑）** 三大麒麟平台上的**全双工音视频异构推理引擎极致优化**、**21 颗麒麟 AscendC SuperKernel (`.omc`) 定制融合算子**、**实时 NPU 视觉感知与多模态协议**、**HarmonyOS ArkUI 全双工前端（`Omni55Page.ets`）开发实践** 以及真机实测结果与构建部署手册。

---

## 1. 核心实测成果总览

在 12 GB 零售鸿蒙手机与鸿蒙平板/PC 上，35B-A3B 全双工语音+视觉多模态引擎均已达到**零 LMK、零 BufferQueue 泄漏、零 TTS 管线死锁、实时流畅音画同步、准确视觉感知**的可用状态：

| 核心实测指标 | Kirin 9050（Mate 90 Pro Max, 12 GB） | Kirin 9035（Mate 90 Pro, 12 GB） | Kirin X90（MatePad Edge, 24 GB+） | 关键优化收益 |
|---|---|---|---|---|
| **纯语音 36s 全双工 RTF / 卡顿** | **`0.951×`**，`gaps = 0`，`hw_underflow = 0` | 离线 `0.579×` / 真机 `gaps = 0` | 离线 `0.575×` / 真机 `gaps = 0` | **纯语音稳定 < 1.0×、零断流** |
| **开启 15fps 实时摄像头多模态 RTF** | **`1.02–1.21×`**（优化前 `1.64–2.0×`） | 实时可用（零 LMK） | 实时可用（4096 ctx） | **RTF 压降 ~35–40%** |
| **实时 NPU 视觉编码（224×224 → 16 tok）** | **`251–282 ms`**（`npu ~186–205 ms`，`cos = 0.99815`） | `vision-s8s8` + `ffn-s8s8` NPU | `vision-s8s8` + `ffn-s8s8` NPU | **较优化前 1,972 ms 提速 ~7.3×** |
| **Token2Mel DiT 稳态合成（50 帧 / 5 步）** | **`330–420 ms`**（`DitBlock4x` 20 NPU launches） | `DitNpu` + CPU Inline Fused | `DitNpu` + CPU Inline Fused | **DiT 耗时降低 ~50%，0 崩溃自愈** |
| **CausalHiFT 声码器（24 kHz PCM）** | **`115–170 ms`**（4-AIC FP8 `HiftNpu`） | `HiftNpu` ResBlock + 4T NEON | `HiftNpu` ResBlock + GPU/NEON | **声码器压至 < 0.17s** |
| **磁盘系统前缀热恢复（语音 / 视觉双模式）** | 语音 `~1.0s` / 视觉 `~0.46s` / RAM 重置 `~60–90 ms` | **`498.8 ms`**（冷算 `8.2s`） | **`428.2 ms`**（冷算 `8.4s`） | **冷启动提速 16–19×，0 额外 RAM** |
| **UI 主线程 CPU & 摄像头队列稳定性** | UI **`3.7%`**（优化前 `115–122%`），`BufferQueue` 报错 **`0`** | `BufferQueue` 报错 **`0`** | 硬件校准横竖屏预览+读取一致 | **释放大核给推理，长通话零阻塞** |
| **12 GB 手机连续多轮可用内存** | **`1.30–1.76 GB MemAvailable`**（连续 3 轮零 LMK） | 零 LMK（2560 ctx + NORMAL_PHOTO） | 充裕（4096 ctx） | **12 GB 设备稳健运行 35B+ViT+TTS** |
| **单元测试回归（`tools/omni55`）** | **29/29 全部通过（1.02s）** | 同左 | 同左 | **零回归** |

---

## 2. 系统总体架构与六级异构全双工流水线

### 2.1 双 `.so` 零冲突共存架构

为保证 `MiniCPM-V-demo-HarmonyOS` 原有 `libentry.so`（MiniCPM-V 4.6/4.7、Qwen4-35B-A3B、OCR、VoxCPM2 TTS）零回归，同时支持 MiniCPM-o 5.5 所需的最新 `llama.cpp-omni`（`llama_set_n_expert_used`、`llama_model_token_embd`、`causal-vocoder.cpp`）：

- 由 `entry/src/main/cpp/CMakeLists.txt` 拉起独立子工程 `tools/omni55/libomni55/CMakeLists.txt` 构建 **`libomni55.so`**；
- 子工程强制 `BUILD_SHARED_LIBS=OFF`、`CXX_VISIBILITY_PRESET hidden`、`VISIBILITY_INLINES_HIDDEN ON` 及 **`-Wl,--exclude-libs,ALL`**，仅暴露 `o55_napi.cpp` 的 NAPI 接口（`o55Init`、`o55StartLive`、`o55StartDemo`、`o55StopCall`、`o55Interrupt`、`o55ResetSession`、`o55SetMuted`、`o55SetEarlyFlush`、`o55SetVisionEnabled`、`o55PushCameraFrame`、`o55GetTelemetry`、`o55Shutdown`）；
- `entry/src/main/resources/rawfile/o55/` 内置三芯片全套 21 颗 `.omc` 算子包，`Omni55Page.ets` 启动时按 `chipName` 自动提取至应用沙盒 `filesDir/o55/`。

### 2.2 六级全双工多模态异构流水线

```mermaid
flowchart TB
    CAM["HarmonyOS Camera Kit\n(NORMAL_PHOTO 480x360 NV21\n15fps XComponent + 1:1 readNextImage\ngetPreviewRotation/setPreviewRotation)"] --> S0["Stage 0: 异步 NPU 视觉编码器\n(VisionEncoder: vision-s8s8 + ffn-s8s8\n224x224 -> 4x4=16 tok, ~251-282ms\n防饿死 visForceEncode + 移动预编码)"]
    MIC["OHAudio 16kHz 采集\n(NORMAL 稳态 + 20ms 回声感知打断\n+ Idle VAD 低功耗休眠)"] --> S1["Stage 1: Whisper 音频编码器\n(9050: WhisperBlock4x 4L融合\n9035/X90: 双槽 NPU 预搬运\n+ 播报静音 0ms 旁路)"]
    S0 -- "3D Canvas mRoPE\n<user_video_slot><image>" --> S2["Stage 2: Thinker 35B-A3B\n(9050: DenseBankNpu 2-Bank + MoeBankNpu 24-Slot\n9035/X90: Dual-NPU LUT24 + DenseW4/W8\n+ GDN + 1-Cycle HeadQ4 + 音/视双磁盘前缀)"]
    S1 -- "<user_audio_slot>" --> S2
    S2 -- "Token + Hidden 流式推送" --> S3["Stage 3: Talker Q4 (3-4T 非自旋)\n(INT4 分组对称 + INT8 Head\n+ 官方 top_k=25 / top_p=0.85)"]
    S3 -- "25-code 声学码流" --> S4["Stage 4: Token2Mel DiT (5-step Euler)\n(9050: DitBlock4x 4x4L 融合+阴影FP16 KV\n9035/X90: DitNpu + CPU Inline Fused\n+ 单块异常自愈)"]
    S4 -- "Mel 频谱块" --> S5["Stage 5: CausalHiFT Vocoder\n(9050: FP8 HiftNpu Conv+ResBlock\n9035/X90: HiftNpu ResBlock + NEON/GPU)"]
    S5 -- "[startSample, endSample)" --> RING["OHAudio 24kHz 环形播音\n(VOICE_ASSISTANT 全带宽\n+ 弹性预缓冲 + 2.5ms 淡入淡出)"]
    S2 -. "PendingUnitText" .-> SYNC["8Hz 硬件播音游标同步器\n(io.outRead 逐字揭示\n+ 打断即时冻结)"]
    RING -. "io.outRead / armedTurn" .-> SYNC
    SYNC --> UI["Omni55Page.ets\n(双 24 柱波形 + 4 格 HUD\n+ 15fps 悬浮画中画 + 5 键底栏)"]
```

---

## 3. 麒麟专属 NPU SuperKernel (`.omc`) 矩阵与宿主模块

`entry/src/main/resources/rawfile/o55/` 下共集成 21 颗针对 Kirin 9050 (`dav-l510`, 4-AIC)、Kirin 9035 (`dav-l311`) 与 Kirin X90 (`dav-l300`) 定制编译的 AscendC SuperKernel，全部在初始化阶段执行黄金精度校验（不达标自动安全回退）：

| 模块 | `.omc` 算子文件 | 宿主实现文件 | 适用芯片 | 核心融合边界与精度实测 |
|---|---|---|---|---|
| **Whisper 音频编码** | `whisper-block4x-9050.omc` / `audio-9050.omc` | `whisper_block4x.hpp` / `audio.hpp` | 9050（9035/X90 用 `audio.omc`） | 4 层融合 W8（LN+QKV+Attn+O+FFN），`cos0=0.9993`，`ms4L=8.7–10.0 ms`，`ION 74.0 MB` |
| **Thinker Dense 矩阵** | `dense-bank-m16-9050.omc` / `dense-bank-m48-9050.omc` | `dense_npu.hpp` / `dense.hpp` | 9050 | 2-Bank W8/WHT 融合（58 矩阵 / 26 融合组，`activeMinRows=12`），`cos16=0.99941`、`cos48=0.99937`，`ION 324.5 MB` |
| **Thinker MoE 专家** | `moe-lut24-bank-{9050,9035,x90}.omc`、`moe-lut24-{9050,9035,x90}.omc` | `moe.hpp` / `ascend.hpp` | 9050 / 9035 / X90 | 2.4-bit LUT24 40 层 256 专家，`w4_rel_l2=0.00419`；9050 `slots=24 (8 ION + 16 RAM)`，`bank_ion=390.1 MB`，热专家预加载 960 个 |
| **Vision ViT 编码器** | `vision-s8s8-{9050,9035,x90}.omc`、`ffn-s8s8-{9050,9035,x90}.omc`、`vision-block4x-9050.omc` | `vision.hpp` / `vision_block4x.hpp` | 9050 / 9035 / X90 | WHT-128 INT8 线性 + All-In-L1 融合 FFN（FC1+GELU+WHT+INT8+FC2 单次发射），`cos=0.99815`，`rel_l2=0.0609`，`ION 38.6 MB` |
| **Token2Mel DiT** | `dit-block4x-9050.omc`、`dit-mega-{9035,x90}.omc` | `dit_block4x.hpp` / `dit_npu.hpp` / `dit_ops.hpp` / `flow.hpp` | 9050 / 9035 / X90 | 9050 16 层 4×4L 全融合（20 launches/chunk，W4 36 MB 常驻 + 阴影 FP16 KV 乒乓异步），`cos=0.9990`，`ms=8.5–10 ms/4L`，`ION 59.4 MB` |
| **CausalHiFT 声码器** | `hift-conv-9050.omc`、`hift-resblock-{9035,x90}.omc` | `hift_npu.hpp` / `conv.hpp` | 9050 / 9035 / X90 | 9050 FP8 DirectConv + ResBlock（`convCos=0.99946`，`resCos=0.99999`）；9035/X90 ResBlock NPU 加速 |

---

## 4. 关键异构性能与内存优化实践

### 4.1 12 GB 零售手机 LMK 安全内存预算与零重复分配
- **先 NPU 后 CPU 初始化（`thinker.hpp` / `dense_npu.hpp`）**：在 `llama_init_from_model` 之前初始化 `DenseBankNpu`，避免约 `620 MiB` CPU `DenseW8` 重复分配；
- **12 GB LMK 安全甜点**：Kirin 9050 实机压测验证 `DenseBankNpu kMaxBanks = 2`（`324.5 MB` ION）+ `Moe slots = 24`（`8 ION + 16 RAM`）+ `maxCtx = 2560` 在连续开启 15fps 摄像头多轮压测下保持 **`1.30–1.76 GB MemAvailable`**，零 LMK（扩展到 `kMaxBanks >= 3` 或 `slots >= 28` 会在第二轮触发系统 LMK）；
- **视觉权重页面释放门限修正（`vision.hpp` / `o55_session.hpp`）**：原先 `< 1900 MB` 即调用 `madvise(MADV_DONTNEED)` 释放 `552 MB` 的 `vision.s8` 文件页，导致 12 GB 手机每帧编码都触发 `552 MB` UFS 缺页抖动（ViT 飙至 `1.9s`）。现将释放门限下调至真正的低内存水位 **`< 850 MB`**，并在用户打开视觉开关时异步预热 `prewarmPagesAsync()`，实机 ViT 耗时从 `1,200–1,972 ms` 骤降至 **`251–282 ms`**。

### 4.2 多核编排与消除屏障等待尖刺（`thinker.hpp` / `duplex.hpp` / `synth.hpp`）
- **Thinker 线程数与核心留白**：Kirin 9050 拥有 6 个快核，Thinker 由 `6T` 调优为 **`5T`**（预留 1 个快核给 Talker / Token2Mel / HiFT / CameraDaemon），Prefill/AR 屏障等待（`b=`）从 `190–289 ms` 降至 **`38–54 ms`**，`ui_talk` 从 `850–1,218 ms` 降至 **`220–380 ms`**，`ui_mel` 从 `673–748 ms` 降至 **`350–420 ms`**；
- **Talker 非自旋线程池**：`OMNI_TALKER_THREADS=3..4`、`poll=0`（条件变量阻塞），杜绝空转抢核；
- **HiFT 线程轻量化**：Kirin 9050 由 4-AIC FP8 `HiftNpu` 承担全部重卷积，CPU vocoder 仅开 `2T` 即可在 `115–170 ms` 完成整段 24 kHz 波形渲染；
- **`DenseBankNpu` 行数门限 `activeMinRows = 12`**：实测 `M = 1` 时 NPU `ex16` 填充 16 行（`~101 ms/tok`）慢于 CPU `DenseW4` SDOT（`~55–70 ms/tok`），保留 `activeMinRows = 12` 让 Prefill（`M >= 12`）走 NPU、AR Decode（`M = 1`）走 CPU W4 SDOT；
- **上下文窗口自动滚动（`o55_session.hpp`）**：开启视觉时设 `idleRollLimit = 500`、`hardRollLimit = 950`（X90 为 `950 / 2600`），将长对话 Attention 耗时稳定压制在 **`30–55 ms`**（避免 1,950 token KV 膨胀导致 Attention 飙升至 `306 ms`）。

### 4.3 MoE 稀疏路由与多模态精度护栏（`moe.hpp` / `o55_session.hpp`）
- **视觉语义零损保护**：边层（`L0 / L38 / L39`）所有 16 个视觉 patch 与视觉控制符（`<user_video_slot>`、`<image>`、`</image>`、`</user_video_slot>`）强制保留**完整 Top-8 (`protect = true`)**，中间层（`L1..37`）视觉 patch 与视觉控制符**禁止 Rank-1 缓存替换**（避免视觉语义退化导致模型回复“我看不到”）；
- **AR 解码语言质量护栏**：彻底禁止 `m = 1` AR 解码阶段执行 Rank-1 专家替换（避免长回复后半段出现语病或复读），`wantThermalAr2` 仅在真实极端热节流（`turnUnits >= 8 && emaSpeakMs > 1350 ms`）时温和介入并保持完整 Top-2 + 缓存补全至 Top-3；
- **AI 播报期静音快通路**：播报期无用户插话时，0 ms 旁路 Whisper 并将 10 个静音音频 token 裁剪为内存常驻 Top-1（`<ai_spoken_slot>` `t == m-1` 始终满额 Top-8），兼顾极速播报与高保真语义。

### 4.4 TTS 管线自愈与防溢出加固（`dit_block4x.hpp` / `o55_session.hpp`）
- **FP16 钳位与 NNRT 并发重试**：`DitBlock4xNpu::cvtF32ToF16` 对输入执行 `[-60000, 60000]` 饱和钳位与非有限值保护，防止长轮次 FP16 阴影 KV 缓存溢出为 `Inf/NaN`；并发 Thinker NPU 争用导致 `OH_NNExecutor_Run` 瞬时失败时自动等待 2 ms 重试一次并复位 `shHistLen = -1`；
- **单块异常不杀通道**：将 `melFut` 与 `vocFut` 的 `try/catch` 全部收束到 `while` 循环单帧内部；任一分块若抛异常，仅复位 `mel.begin_turn()` 并下发空 `MelWindow` 排空队列里的文字气泡、清零 `ttsPipelineBusy`，绝不 `close()` `d.speech` / `d.windows`，彻底根治 TTS 异常后界面永久卡死在“思考中”的故障。

---

## 5. 全双工实时视觉感知与防饿死协议

### 5.1 严格遵循 MiniCPM-o 5.5 Omni Video 槽位协议（`thinker.hpp` / `o55_session.hpp`）
- **3D Canvas mRoPE 拼接格式**：
  ```
  [closing...] <unit> <user_video_slot> <image> [16 vision patches] </image> </user_video_slot>
               <user_audio_slot> [10 audio tokens] </user_audio_slot> <ai_spoken_slot>
  ```
- **全非播报单元强制携带 `vis=16`**：实机对照实验证实，哪怕前 1 秒刚注入 `vis=16`，只要 Thinker 决定切入 `<speak>` 的尾静音帧出现 `vis=0`，模型就会立刻回复“我没法看到你面前的画面”。因此在视觉开启态下，**所有非播报单元均统一注入 `vis=16`**（画面静止时 0 ms 零成本复用已编码 `VisionFrame`，长静音由 Idle VAD Sleep 保持 0% 算力）。

### 5.2 消除多轮对话中的视觉帧饿死（`o55_session.hpp` / `Omni55Page.ets`）
- **Thinker 监听前按需强制刷新（`visForceEncode` + `needPostTurnVis`）**：解决先前连续说话期间 `thinkerBusy` 导致 `visFut` 被饿死 5–17 秒的问题。在 AI 播报结束/打断后的首帧、或用户说话期间当前帧超过 `1.4s` 陈旧、或距上次编码超过 `3.0s` 且有新原始帧到达时，Thinker 在执行 `step()` 前唤醒 `visFut` 立即编码最新实景帧（`~250–340 ms`）；
- **Idle VAD 休眠期镜头移动预编码**：休眠期间检测到镜头显著变化（`MAD >= 14` 且间隔 `>= 2.0s`）即在后台静默编码，用户举起手机对准物体后开口零等待；
- **中途开关视觉全路径复位**：`setVisionEnabled(true)` 立即置位 `visSpeechRefresh` 与 `needVisionSwitchReset`，关闭时在 `visFut` 内清空 `lastEncRgb`，开启首帧等待上限设为 `2.5s`（就绪即唤醒），确保“纯语音通话 → 中途开视觉 → 关 → 再开”每次都能立即感知新画面。

### 5.3 音/视双模式磁盘持久化系统前缀（`thinker.hpp` / `duplex.hpp`）
- 纯语音模式保持官方 78-token 前缀（`o55_sys_prefix_<hash>.bin`）；
- 视觉开启模式自动热切至 115-token Omni-Video 前缀（`o55_sys_prefix_vis_<hash>.bin`），显式告知模型实时摄像头画面由视频槽直传，根除“我没有权限调用摄像头”的纯文本拒答先验；
- 两种前缀**共用 Thinker 内部唯一一份 ~67 MB RAM 缓冲区**，按需从 UFS 磁盘热切（~180–460 ms），同模式重置直接走 RAM 热恢复（~60–90 ms），**零额外常驻内存开销**。

---

## 6. HarmonyOS ArkUI 前端与 Camera Kit 工程实现（`Omni55Page.ets`）

1. **8 Hz 脏检查遥测轮询与音画同步**：
   - 将轮询频率从 20 Hz 降为 **8 Hz（125 ms）** 并对每个 `@State` 做脏检查，使 `RT -10` 主线程 CPU 从 `115–122%` 降至 **`3.7%`**，`render_service` 从 `52%` 降至 `11%`；
   - 继续通过硬件播音游标 `io.outRead` 按字揭示回复气泡，打断时即时冻结并标记 `⚡ 已打断`，通话结束自动收口残余 `流式生成中` 光标。
2. **15 fps 流畅悬浮画中画 & 零 BufferQueue 泄漏**：
   - 使用 `camera.SceneMode.NORMAL_PHOTO` 避免 `NORMAL_VIDEO` 触发华为 `HGCompute.EIS_TNR` / `DYTONE` 占用 ~450 MB DMA-BUF；
   - **双流统一 `480×360` Profile**：`camPreviewOut` 与 `camAnalysisOut` 必须共享相同 `480×360` 规格（混用 `480×360 + 320×240` 在 Kirin 9050 上会触发交替灰帧条纹）；
   - `camPreviewOut` 通过 `setFrameRate` 锁定平滑 **15 fps**，降低 `CameraDaemon` 与 `isplogcat` 负载约 40%；
   - `ImageReceiver` 回调改为**严格 1:1 `readNextImage()` 排空**（每次 `imageArrival` 必调 `readNextImage()` 并在 `finally` 中 `await img.release()`，`imgBusy` 仅保护 NV21 抽帧拷贝），实时对话推帧间隔收紧至 `500–800 ms`，AI 播报结束瞬间重置 `lastCamPushMs = 0`，实现长通话 **`BufferQueue` 报错归零**。
3. **全机型摄像头显示与读取方位统一硬件校准（修复 Kirin X90 旋转异常）**：
   - 在 `await sess.commitConfig()` 之后及 `display.on('change')` 旋转监听中调用 HarmonyOS Camera Kit 官方校准接口：
     ```ts
     const displayDeg = (display.getDefaultDisplaySync().rotation % 4) * 90;
     const hwRot = refOut.getPreviewRotation(displayDeg);
     this.camPreviewOut?.setPreviewRotation(hwRot, false);
     this.camRotCode = Math.floor((((hwRot as number) + 45) % 360) / 90) % 4;
     this.camIsLandscape = (((hwRot as number) % 180) === 0);
     ```
   - `imageArrival` 动态读取 `this.camRotCode`（而非启动前静态闭包），PiP 浮窗尺寸随 `this.camIsLandscape` 自动在横屏 4:3（`156×117`）与竖屏 3:4（`104×138`）间切换，保证 **Kirin X90（MatePad Edge 横屏 2-in-1）** 与 **Kirin 9050 / 9035 手机前后摄** 的画面预览方向与 ViT 输入方向完全一致。

---

## 7. 编译、打包、部署与回归验证手册

### 7.1 环境要求与构建命令
```bash
export QWEN4_ROOT=/path/to/Qwen4_HarmonyOS
export O55_SRC=/path/to/llama.cpp-omni   # 需含 MiniCPM-o 5.5 token2wav / causal-vocoder.cpp

cd MiniCPM-V-demo-HarmonyOS
ohpm install
(cd entry && ohpm install)

# 在 DevEco Studio 或配置零售签名证书后构建 release HAP：
hvigorw --mode module -p product=default -p module=entry@default -p buildMode=release assembleHap --no-daemon
```
> 注意：请勿提交本地临时签名配置改动，发布前确保 `git diff --stat AppScope/app.json5 build-profile.json5` 为空。

### 7.2 端侧模型与权重目录（`files/o55/`）
将 MiniCPM-o 5.5 权重部署至 `/data/app/el2/100/base/<bundle>/haps/entry/files/o55/`：
- **语言与音频**：`thinker.gguf`、`whisper.s8`、`projector.f16`、`reference.pcm`、`duplex.pcm`（可选演示音频）
- **视觉编码**：`vision.s8`、`vision_golden_224.bin`（可选黄金自检）
- **语音合成**：`talker.q8`、`encoder.gguf`、`flow_matching.gguf`、`flow_extra.gguf`、`causal_hift.gguf`、`prompt_cache.gguf`
- **自动生成/自动释放资产**：芯片专属 `.omc` 由 App 从 `rawfile/o55/` 自动释放；首次运行自动打包 `moe-lut24.w24`、`head-q4.bin` 及持久化双模式前缀 `o55_sys_prefix_*.bin` / `o55_sys_prefix_vis_*.bin`。

### 7.3 回归测试与真机验收清单
1. **Python 单元回归**：
   ```bash
   python -B -m unittest discover -s MiniCPM-V-demo-HarmonyOS/tools/omni55 -v
   # 预期：Ran 29 tests ... OK
   ```
2. **真机全链路验收项**：
   - 启动自检：`ui_trace.txt` 中 `WhisperBlock4x` / `DenseOmokNpu` / `VisionNpu` / `DitBlock4x` / `HiftNpu` 全部 `PASS`，`prefix_disk_hit` 生效；
   - 实时视觉问答：开启前/后摄提问画面内容，回复准确且零“无法调用摄像头/看不到”拒答；
   - 中途开关视觉与重置：纯语音起呼 → 中途开视觉 → 关 → 再开 → 点击“重置会话”，`ui_vis_switch_reset` 与 `ui_vis_enc` 立即生效且无“思考中”卡死；
   - 长通话压测：连续开启 15fps 摄像头多轮对话，`hilog` 中 `Bufferqueue` 报错为 `0`、`ui_mel_err` 为 `0`、`MemAvailable > 1.2 GB`、零 LMK。
