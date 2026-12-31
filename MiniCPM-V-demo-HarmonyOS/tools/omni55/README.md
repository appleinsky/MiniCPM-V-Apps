# MiniCPM-o 5.5 的 Kirin 全双工推理实验

这是 HarmonyOS 独立测试入口。默认回放随引擎分发的文件。麦克风和对端播放分别由 mic 与 source 标记启用。所有模式均不读取用户聊天历史。正式 MiniCPM 首页与模型列表未改动。只在本地独立目录保存 GGUF、OMC、转换缓存、签名 HAP 和输出音频。

## 起声延迟实验

[起声和负载对照](LATENCY_RESULTS.md) 给出各版开关、固定回放和声学互播的结果。复测 m8 时，按下文准备模型、测试语音与麦克风授权，用以下参数配置接收端。另一端仍使用 `--source`。做固定回放时把 `--mic` 换成 `--repeat`。

```powershell
python -B replay_profile.py $hdc $device9035 9035 --mic --inline-dit --warm-voice --voice-onset --stage-audio
python -B replay_profile.py $hdc $deviceX90 x90 --mic --inline-dit --down-async --stage-audio
python -B latency.py "$W/9035-live.txt" "$W/9035-throughput.txt" "$W/9035-cue.txt"
```

`--voice-onset` 要求同时设置 `--warm-voice`。它在检测到有声输入后尝试提前预热。X90 的 `--down-async` 将共享专家的 Down 投影提前到路由专家执行期间。两端的 `--stage-audio` 在编码阶段并行搬运大矩阵和量化输入。去掉该参数可对照串行搬运，仍使用同一个 m8 安装包。`--short-mel` 是可单独测试的首包切分选项，改变声学窗口边界，默认关闭。不要用仅包含两次回答的失败记录计算三问平均值。

## 模型与依赖

- [上游部署说明](https://github.com/OpenSQZ/MiniCPM-V-CookBook/blob/main/deployment/llama.cpp-omni/minicpmo_5_5_llamacpp_omni.md) 提供了全双工用法。模型使用 [OpenBMB 官方 GGUF](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf/tree/002d2dcc2976b2a8619b6ee9d8fd6e9898a9557b) 的 LCO Q4_K_M、音频编码器、语音投影、Talker 及 O5 Token2Wav。
- 用单独目录检出 [llama.cpp-omni](https://github.com/tc-mb/llama.cpp-omni)，设置 O55_SRC。保留应用原有子模块。实测 master 源码归档 SHA-256 为 `a766b683d28c999b937ee52f9358211c4146b55b53ecc2d661effa9c436819b3`。构建会在 CMake 二进制目录为该版本生成 Token2Wav 适配源。移植到其他版本需重新检查缓存布局、边界及 GGML 接口。
- QWEN4_ROOT 指向含 ggml-kirin-npu 和 ascendc 的 Qwen4_HarmonyOS，本次基线为 `369c69efab7d122b5e5f7ce9bacf594bc167c1c1`。使用 DevEco Studio 的 arm64-v8a 工具链、HMS 和 OpenHarmony SDK。Python 需 numpy 与 gguf。
- Thinker 采用共享专家槽，默认按模型选八个专家，非空 `top4`、`top3` 或 `top2` 文件会切换实验路由，可能显著改变输出。9035 优先直读，失败时自动回退。X90 默认走系统缓存。创建 `buffered` 可关闭专家直读，`direct` 可在 X90 强制尝试直读。创建 `short-lookahead` 可将预读深度限制为 2。采用确定性的听说二选一和贪心文本解码。只支持这组词表和音频槽位，不含视频和工具调用。

## 准备

以下命令从本目录运行，工作目录应位于仓库外。先设置 O55_SRC、QWEN4_ROOT、WORK。Windows 使用 curl.exe 下载清单，Linux 使用 curl。

```powershell
$W = $env:WORK
curl.exe -fL 'https://huggingface.co/api/models/openbmb/MiniCPM-o-5_5-gguf/revision/002d2dcc2976b2a8619b6ee9d8fd6e9898a9557b?blobs=true' -o "$W/model.json"
python fetch.py "$W/model.json" "$W/models" audio-F16 projector-F16 tts-F16 token2wav-gguf
python fetch.py "$W/model.json" "$W/models" LCO-MiniCPM-o-5_5-Q4_K_M --modelscope
python pack.py "$W/models" "$env:O55_SRC/tools/omni/assets/test_case/duplex_omni_test_case" "$W/packed"
python talker_pack.py "$W/models/tts/MiniCPM-o-5_5-tts-F16.gguf" "$W/packed/talker.q8"
python reference.py "$W/models" "$W/packed" --count 8
python gen_ascend.py "$W/asc"
python build.py "$W/o55-signed.hap"
```

`build.py` 使用工程当前的包名和已配置的本地签名，临时替换入口和 CMake，结束时恢复文件。不要与其他构建并发。测试与普通版需使用相同签名、包名和兼容版本号才可覆盖保留数据。不要把密钥和证书复制到代码目录。

在已配置 Kirin CANN 9.2、DDK、兼容头与 OMG 的 Linux 构建机上，设置 WFP_ROOT 指向工具环境，O55_ROOT 指向生成的 asc 目录，OMG 工具位于该目录的 omg 下。分别执行下列命令。

```sh
bash "$O55_ROOT/qwen4_9035/build_9035_ops.sh" vision
bash "$O55_ROOT/qwen4_x90/build_x90_ops.sh" vision
```

保留原始构建脚本的 vision 选择器。每台设备只用对应 `qwen4_<chip>/omc/o55_audio_s8_m256.omc`，传到设备时命名为 `audio.omc`。9035 使用 FIX 写回，X90 使用 L1 中转。融合算子支持按行与按列反量化、偏置和可选 GELU，矩阵每批最多 256 行。

## Thinker W4 融合路径

固定上面的 Thinker 修订，原文件保留。先按下文验证 thinker.gguf。另建一个算子生成目录，避免覆盖音频算子的 host 注册表。用同一版本的 gguf-py 读取 LES 布局。

```powershell
python layout.py "$W/models/LCO-MiniCPM-o-5_5-Q4_K_M.gguf" "$W/index.w4"
python gen_moe.py "$W/moew"
```

将 moew 的两个生成目录上传到 Linux 构建机独立的 O55_ROOT，准备与音频算子相同的 omg 和 WFP_ROOT。两端使用不同的 K 步长和写回路径，不能混用 OMC。

```sh
bash "$O55_ROOT/qwen4_9035/build_9035_ops.sh" moe
bash "$O55_ROOT/qwen4_x90/build_x90_ops.sh" moe
```

1. 将对应的 `qwen4_<chip>/omc/o55_moe_w4_grp_p272.omc` 作为 `moe-w4.omc`，连同 `index.w4` 上传到应用 o55 目录。在同目录放非空文件 `w4` 启用该路径。第一次运行会额外写入 16,231,956,480 字节的 `moe-v1.w4`，成功同步才重命名。生成期间还需要保留原模型。停用后该缓存可单独移除。缓存仅检查文件长度，切勿在不同模型、格式或修订间复用。
2. 转换按输出行拟合有符号四位缩放，每 128 行按 K64 排列。每个专家只需一次 4 KiB 对齐的整记录读取。Gate、Up、Down 及每行比例共 387 页。跨块按层保留 9035 每层 11 个、X90 每层 22 个专家。缓存只保存权重，注册表按当前模型生命周期隔离。每块重新计算 Top-8。命中和等待计数按层内去重后的实际请求统计。
3. 默认对多行命中同一专家的请求执行 P272 分组算子，在 NPU 合并 Gate、Up、SiLU、量化、Down 与路由加权。单行请求直接从同一份权重用 CPU SDOT 计算，与该层最后一次 NPU 执行重叠。GGML 等待线程休眠。预填充只投影听说所需的 8 行对齐词表块，单步文本生成保留完整词表。单快照、128 维、标量门控的 GDN 按 16 行分片贯穿时间维。启动用两组真实权重和三个合成激活验证 CPU/NPU 相对误差。该检查无法验证原始权重的量化精度或回答质量。
4. 非空 `compact` 调低 Thinker 线程数。单独开启 `w4` 保持完整 Top-8。配合 `top2`、`top3`、`top4` 后数字表示每行保留数的下限。默认保留的专家在原始 Top-8 中的归一化权重之和至少为 0.9。参考音频、首三层、末四层、最后一行及单步解码仍用八个。开启 `reuse` 会额外保留上个音频块至少两次进入前列、且仍在本行 Top-8 内的专家。不会复用之前的概率、隐藏状态或听说决定。可用 `all-npu` 和 `nocache` 做消融。`lean` 和 `medium` 分别将阈值调到 50% 和 72%，实测存在回答错误，仅用于诊断。`concise` 改用简短中文回复指令，须和原提示分开比较。
5. 本轮连续测试放置 `w4`、`top2`、`reuse`、`compact` 和 `repeat`。同一进程回放三轮，保留权重，清空对话和时序状态并重新预填充参考音频。取回 trace.txt、trace-1.txt、trace-2.txt 与对应的 output.f32、output-1.f32、output-2.f32。先检查三份 trace 都以 done 结束，再执行下列验证。吞吐未达标时返回 1。仍需人工核对内容与语音。

```sh
python -B -m unittest test_report test_sustained
python sustained.py trace.txt trace-1.txt trace-2.txt --pcm output.f32 output-1.f32 output-2.f32
```

仅在独立回放构建中替换 GGML 与模型图源码，默认应用和外部引擎仓库文件不变。详细数据见 [W4 实测记录](W4_RESULTS.md)。

## 部署和测量

1. 使用 hdc install -r 安装测试 HAP。为测试包创建 `data/storage/el2/base/haps/entry/files/o55`。用 hdc file send -b 上传 audio.omc、packed 下的 whisper.s8、projector.f16、talker.q8、duplex.pcm、reference.pcm、input.ids 和 token2wav-gguf 下的五个 GGUF，全部平铺在 o55 下。
2. 缺少主模型分片时启动 EntryAbility 将执行分阶段测试。取回 trace.txt 和 check.f32，用 `python reference.py MODELS PACKED --compare check.f32` 检查前八块的编码与投影。该模式用固定文本和编码向量替代 Thinker 隐藏状态，测量吞吐，不用于听感或回答质量评估。
3. 使用 `python stage.py HDC DEVICE MANIFEST LCO_FILE --bundle BUNDLE` 发送 32 MiB 分片。预留足够空间同时存放分片和合并文件。重新启动 EntryAbility 完成合并，等待 trace.txt 写入 done。用相同命令追加 `--verify` 在设备上校验 SHA-256 并写入标记。仅在成功后清理本次产生的数字后缀分片，保留 thinker.gguf。切换模型前应使用新的测试目录，不能沿用标记。
4. 再次启动运行 36 秒输入，取回 trace.txt 和单声道 24 kHz 浮点 output.f32。每次启动都会覆盖上次 trace.txt。结束后可用原普通签名 HAP 覆盖安装。用 `python report.py TRACE...` 区分单阶段与完整回放。只对含 complete 且以 done 结束的回放计算端到端输入 RTF。
5. 流水线按 1 秒输入分块、30 毫秒前视，以有界队列衔接编码、Thinker、Talker、Token2Mel 和 HiFT。连续段收到前三个语音码即开始解码上一窗口。模型触发打断后按代次取消未交付的旧音频。回放不按墙钟限速，统计时从第一块开始，到全部已提交工作完成为止，包含队列等待，单列初始化与参考音频预填充。末尾 open_turn=1 表示录音先结束，尚有未结束的回答，不能当成完整播出。输入 RTF、语音合成 RTF 和首音延迟必须分开看。

## K32 专家布局和稠密投影

1. 沿用上面的已校验模型、index.w4 和音频算子。执行 `python gen_moe.py "$W/moek" --k32`，将生成目录放到独立的 O55_ROOT。沿用两条 moe 构建命令，把各自的 `omc/o55_moe_k32_grp_p272.omc` 上传成 `moe-k32.omc`。同时放置非空 `k32`、`w4`。首次运行生成同尺寸的 `moe-k32.w4`，预留至少 16,231,956,480 字节额外空间。两个布局的算子和缓存不能混用。
2. `dense` 启用 W8A8 SMMLA。模型初始化后对各矩阵两端的输出块执行标量对照，检查量化后整数内积和行序。这个检查不保证重数量化前后的输出相同。GDN 单快照路径和四查询注意力仅在匹配的图和形状下生效。按 `pf` 和 `ar` 分别记录预填充与解码。
3. `warm` 使每层槽位增加到 9035 的 16 和 X90 的 27。`overlap` 在多个 token 共享专家的权重就绪后立即提交 NPU，继续用 CPU 处理只分给一个 token 的专家。`sparse` 允许降低控制行和解码保留权重，须谨慎使用。`light` 配合 `sparse` 时仅强制首层、末两层和参考提示完整路由，音频行权重下限降为 35%。`context` 恢复判定行和逐词解码的八个专家，其他边界行至少保留 65% 权重。实际保留还会受共享和跨块命中影响。
4. 连续测试的非空标记为 `w4 top2 compact reuse dense k32 lean sparse guard overlap light warm context repeat`，另加一个对话提示标记。cv9s 使用 `voice`，av10s 和 av11s 使用 `audible`，其中 av11s 另加 `onset`。dv12s 使用 `dialog`、`onset` 和 `adaptive`。bv12s 只把 dv12s 的 `dialog` 换成 `brief`。其中 `adaptive` 在上述组合下将前置分隔符的保留权重下限从 65% 调整到 35%，依然保护音频结束标志、听说判定和逐词解码。提示内容见 thinker.hpp。清除所有提示标记时使用原始英文系统提示。开启 `onset` 后，如果新发言的说话和聆听 logit 差为正但低于 ln(2)，先继续听一块。下一块仍倾向说话就放行。已开始的发言、打断和结束不经过该门限。没有按音频块号替换发言、缓存答案或截短生成。三轮验证同上，见[逐轮数据与限制](STREAM_RESULTS.md)。

## 9050 参考实现的移植与验证

使用 [cpm_o55 的 e94a28d](https://gitcode.com/appleinsky/Qwen4_HarmonyOS/tree/e94a28de39a12cab19e64580a683091bc2cefa12/minicpm_o55_9050) 中的并行分工、数据复用与分块思路。保留 9035 和 X90 专用 AscendC 算子、OpenCL 队列及完整的实时路由。无需部署 9050 二进制。对照时先清除其他试验标记，按下面列表设置非空文件。

- hs15r 在 bv12s 上增加 `sample ditcpu q1`。全量标记为 `w4 top2 compact reuse dense k32 lean sparse guard overlap light warm context repeat brief onset adaptive sample ditcpu q1`。语音码采样每次起答固定种子 42，温度 0.8。启用 ditcpu 后，Token2Mel 符合条件的线性层最多 1048576 个权重走 CPU SMMLA，否则走音频 NPU。q1 仅在 X90 为大卷积启用第二条 OpenCL 队列。去掉 q1 即回到 CPU 卷积对照。
- hs16r 再增加 `share`。每次图执行复用 40 层路由专家的量化输入，要求共享 Gate/Up 是 Q4_K、2048×512、没有附加缩放。其他布局保留原图。trace 的 shared 统计含逐词解码，每块应为 40 × (pf.calls + ar.calls)。GPU 卷积和 CPU 声学调用见 gpu_convs 和 cpu_dit。
- 通过 `python -B sustained.py trace.txt trace-1.txt trace-2.txt --pcm output.f32 output-1.f32 output-2.f32` 检查 PCM 一致性与末秒能量。末秒可能自然停顿，需要试听确认。测试数据和未采用的消融也记录在 [STREAM_RESULTS.md](STREAM_RESULTS.md)。

## 双机复测

准备上文对应机型的算子及校验过的权重后，从本目录运行。开始前确保测试应用已停止，避免当前轮读取到下次的标记。脚本只管理独立测试目录中的开关文件，默认包名 com.huawei.canndemo。

```powershell
python -B replay_profile.py $hdc $device9035 9035 --repeat --inline-dit
python -B replay_profile.py $hdc $deviceX90 x90 --repeat --inline-dit
```

[重排后连续回放与互播报告](PAIRED_RESULTS.md) 记录 m4、m5、m6 以及旧版 m3 对照。m5 使用 `--inline-dit`，让 GGML 线程直接完成 Token2Mel 的小矩阵运算。去掉此参数可复测原来的独立线程组。9035 采集或固定回放时加 `--warm-voice` 可复测 m6 的语音权重预热。该开关默认关闭，避免首问竞争。两边的首次重排和初始化要单独计时。只有设备目录没有 moe-k32.w4 时，才会用 index.w4 和原始 GGUF 构建该文件。记录 direct_pack、convert_ms、io 行的 slow10 和 limited。勿覆盖用户预先放置的权重。

启动 EntryAbility。去掉 --repeat 即仅跑一轮。使用 `python -B replay_profile.py $hdc $device clear` 清理这些标记。9035 增加 hot，将每层专家缓存从 16 个增加到 20 个，采用 CPU HiFT，X90 增加 q1 与 share。两侧使用同一测试包。普通版应用没有回放入口，不会自动启用这些开关。

## 两台设备互播

[真机实测与口径](LIVE_RESULTS.md) 说明固定录音、实时麦克风和内存复算的区别。以下以 9035 采集、X90 发声为例。仅在参与者同意、周围无敏感谈话时使用。两台设备前台运行，保持系统音量不变。两端都先按上文部署普通版可覆盖的独立测试包和模型，确保已留存可恢复的普通版签名包。启动前停止测试应用。

```powershell
$bundle = 'com.huawei.canndemo'
$dir = 'data/storage/el2/base/haps/entry/files/o55'
python -B cue.py "$W/cue0.wav" "$W/cue1.wav" "$W/cue2.wav" "$W/cue.pcm"
& $hdc -t $deviceX90 file send -b $bundle "$W/cue.pcm" "$dir/cue.pcm"
python -B replay_profile.py $hdc $device9035 9035 --mic --inline-dit
python -B replay_profile.py $hdc $deviceX90 x90 --source
foreach ($t in $device9035,$deviceX90) { & $hdc -t $t shell "aa start -b $bundle -a EntryAbility" }
```

在采集端确认麦克风许可。等两个 trace.txt 末行均为 waiting_for_arm，120 秒内执行下条命令。首次转换权重较慢，可先启动采集端。

```powershell
python -B start_pair.py $hdc $device9035 $deviceX90
```

采集端启用 16 kHz 单声道通话录音和 24 kHz 播放。对端经扬声器播放三个单声道 PCM16 WAV 合成的 54 秒刺激，开始时间为第 1、21、41 秒。采集端仅接受系统回调。60 秒加 30 ms 前瞻后停止录音，结束推理再执行一次相同输入的不限速复算，不重复播放。麦克风模式不写输入或回答音频，逐块日志仅保留统计，回答文本置空。两台设备的 trace.txt 均以 done 结束后再拉取。m5 的 prompt 行给出话音末端和播放端起声的估计时刻。阈值和限制见实测报告。

```powershell
& $hdc -t $device9035 file recv -b $bundle "$dir/trace.txt" "$W/9035-live.txt"
& $hdc -t $device9035 file recv -b $bundle "$dir/throughput.txt" "$W/9035-throughput.txt"
& $hdc -t $deviceX90 file recv -b $bundle "$dir/trace.txt" "$W/9035-cue.txt"
python -B live_report.py "$W/9035-live.txt" "$W/9035-throughput.txt" "$W/9035-cue.txt"
```

交换设备时把 cue.pcm 发到新的播放端，互换设备变量和对应机型，另存结果。测试结束后两端各执行下列操作。若本次新建了临时 moe-k32.w4，可在恢复普通版前删除以释放约 15 GiB。只清理本次新建的测试文件，保留用户数据和预置模型。普通版包路径由本地提供。

```powershell
foreach ($t in $device9035,$deviceX90) {
    & $hdc -t $t shell "aa force-stop $bundle"
    python -B replay_profile.py $hdc $t clear
    & $hdc -t $t shell -b $bundle "cd $dir && rm -f cue.pcm"
    & $hdc -t $t install -r $ordinaryHap
}
```
