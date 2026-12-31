# Kirin 9035, X90 and 9050 on HarmonyOS

[Download the signed v2.8 test HAP](https://kirin.obs.cn-north-305.tjaicc.com/MiniCPM/software/MiniCPM-V-demo-HarmonyOS-v2.8.hap) · [SHA-256](https://kirin.obs.cn-north-305.tjaicc.com/MiniCPM/software/SHA256SUMS.txt)

The Release build uses a device-limited development profile. Other devices need a locally signed build. This client uses a single HAP. It does not need the Qwen4 host runtime HSP.

[Kirin 9035 and X90 chat measurements and reproduction steps](benchmarks/kirin-chat.md) · [Top-8 and LES2 comparison, numeric retrieval and sustained load](benchmarks/kirin-pair.md) · [Long prefill, live reads and CPU tails](benchmarks/kirin-prefill-tail.md) · [Two-row Verify, live TTFT and LES2 stop checks](benchmarks/kirin-verify-live.md) · [X90 demand reads, 9035 long prefill and 80-turn load](benchmarks/kirin-demand-load.md) · [MoE offload, verification cost and screen-off scheduling](benchmarks/kirin-scheduling.md) · [CPU/NPU balance, post-document follow-ups and Top-8 replay](benchmarks/kirin-balance.md) · [Adaptive MoE, Verify reuse and follow-up stability](benchmarks/kirin-feedback.md) · [UFS contention, verification rounds and screen-off recovery](benchmarks/kirin-verify-load.md) · [Document follow-ups, Top-8 verification and arithmetic](benchmarks/kirin-reuse.md) · [Sustained load, verification rows and screen-off tests](benchmarks/kirin-window.md) · [Long MoE, draft acceptance and live routing](benchmarks/kirin-draft-load.md) · [Kirin 9035 and X90 sustained chats, arithmetic and screen-off recovery](benchmarks/kirin-sustained-chat.md)

## Kirin 9050 release measurements, 2026-12-29

The HAP download above is the previously published build. Build this checkout in Release mode to test the changes below. The source uses the project's bundle configuration. Keep the existing app's signing identity and bundle ID for in-place upgrades.

The standalone [engine notes](https://gitcode.com/appleinsky/Qwen4_HarmonyOS/blob/9b60b7e444e3439b855e9bdb09c12580bb08d629/docs/qwen4-kirin9050-release.md) and [per-prompt results](https://gitcode.com/appleinsky/Qwen4_HarmonyOS/blob/9b60b7e444e3439b855e9bdb09c12580bb08d629/docs/benchmarks/kirin9050-qwen4-release.csv) cover the same optimizations. These historical measurements predate the multi-device build. For the fused Qwen4 engine, use the revision in `tools/prepare_qwen4.py`.

Qwen4-35B-A3B ran with Top-8 and adaptive DFlash2. Each prompt began in a fresh process with shared prefix reuse disabled and zero prefix hits. These measurements come from a signed release build on one phone. The earlier local build already included some engine optimizations. The comparison does not isolate the change since the previous Git commit.

| Workload | Input tokens | Prefill before → after | Decode before → after |
| --- | ---: | ---: | ---: |
| 5 Chinese conversations | 338 | 22.43 → 22.75 | 11.16 → 12.06 |
| 4 Python tasks | 295 | 20.03 → 20.85 | 16.56 → 16.40 |
| 3 long documents | 3598 | 122.27 → 122.75 | 12.89 → 13.10 |

Rates use tokens per second. Divide total new tokens by total time to first token for prefill. For decode, exclude the first token of each response and sum the durations inferred from the displayed rates. The 300 prefill and 30 decode targets remain open.

The code tasks included stable deduplication, longest run, interval merging and moving zeros. Only deduplication and interval merging produced identical text and token counts across both builds. Their combined decode rate rose from 17.35 to 17.74 tokens/s. Interval merging alone regressed from 18.8 to 18.3 with four extra verification rounds. All eight generated assertions passed on the new build. The numeric list fix restored a missing fourth zero. The model still added prose after the code and exceeded the summary length request.

The first draft hit rate on the five conversations fell from 43.17% to 42.70%. Of 243 later drafts, 117 were reachable and 74 matched. The new ranker corrected nine choices and displaced nine correct choices. Demand read latency fell from 2.148 to 1.847 ms while logical expert reads including prefetch rose from 43.74 to 50.54 per output token. Do not infer physical storage or memory bandwidth from these counts.

### Sample checks on the phone

Use a new conversation for each prompt and check the prefix counter. Save the full response and timing details. Compare generated assertions as written before adding independent tests.

- 新同事小林这周主动替我顶了两次午班，我想发条微信表示感谢，顺便问问他下周哪天方便，我可以替他值班。语气自然一点，不用太客气。请直接给我消息正文。
- 请用Python写一个函数longest_run，输入整数列表，返回相同元素连续出现的最大次数，空列表返回零。只给出函数和两个简单断言。
- 写一个 Python 函数 move_zeros，把整数列表里的零全放到末尾，非零元素保持原顺序，返回新列表且不修改输入。只给函数和两条可运行的 assert，分别覆盖含负数的混合输入和全零输入。

## On the phone

1. Open Model Manager in the upper right. On a fresh profile the app opens it automatically if the selected Kirin model is missing.
2. Select a model below. Tap Download over Wi-Fi and keep the app in the foreground. Leave additional space for app data and runtime caches.
3. Pause to stop after the current batch. Tap Resume to continue, including after restarting the app. The app checks the complete SHA-256 before making the file available.
4. Tap Load Model. To switch later, select the other downloaded model in Model Manager. Loading a new model starts a new conversation.

| Model | Download | Features |
|---|---|---|
| [MiniCPM-V 4.7 1B](https://kirin.obs.cn-north-305.tjaicc.com/MiniCPM/kirin-model-gguf/MiniCPM-V-4.7-1B-Kirin9050.gguf) | 1.66 GiB | Text and image input, DSpark, 1024-token context |
| [Qwen4-35B-A3B](https://kirin.obs.cn-north-305.tjaicc.com/Qwen4-35B-A3B/kirin-model-gguf/Qwen4-35B-A3B-Kirin9050-Affine.gguf) | 24.91 GiB | Text chat, adaptive DFlash2, selectable LES2 / Top-8 |

Both models use hardware-specific GGUF v3 layouts. Generic llama.cpp loaders cannot run these packed tensors. The app stores each download under `files/models/<model-id>` and reads the GGUF directly. MiniCPM's six OMCs come from the HAP. Qwen4's operators come from its GGUF. Older installations with a complete set of MiniCPM binary weights retain a startup fallback. Download and load the GGUF in Model Manager to migrate.

## Qwen4 execution modes

Tap the status line under the Qwen4 title before sending the first message. The title shows the current mode. Start a new conversation to switch modes. The choice applies for the lifetime of the engine instance and is independent of the shared prefix cache.

- **LES2** is optional. A long Chinese summarization test changed a stated event end time from 16:00 to 16:30 with this mode enabled. Prefill uses all eight routed experts. During decoding LES2 keeps the two highest-ranked experts and at least six overall. It can skip uncached experts and change generated text.
- **Top-8** is the default and keeps all eight at every step. Both modes keep Q8 mHC, adaptive DFlash2 and the 9050 decode MoE path for eligible verification batches.

After generation, tap the same status line to inspect prompt CPU MoE, I/O and staging time, draft and verification time per round, and cold expert reads. Stage timers can overlap. AR counts rounds where the adaptive controller suspended speculation. To measure uncached throughput, disable shared prefix reuse and start a fresh conversation per input. Check that Prefix shows zero reused tokens. Compare ordinary tasks separately from copying, rewriting, and warmed benchmarks. Private chat snapshots stay in memory because this client does not reopen a private session ID after restart.

## Live chat metrics

During generation, the chat header reads a native snapshot every 200 ms. It keeps the final values visible and refreshes process memory every three seconds while idle. The timer stops when the page is hidden. Tap the five metrics when the engine is ready to inspect counts and toggle cross-chat prefix reuse. Tap the status line below the title for timing details.

| Label | Measurement |
|---|---|
| Prefill | Newly computed prompt tokens per second. Reused tokens are excluded from the numerator. |
| Decode | Generated tokens after the first, per second. One-token answers show a dash. |
| Prefix | Reused prompt tokens divided by total input tokens, including the chat template. |
| RAM | Process resident set in GiB, including resident mapped pages. Accelerator allocations outside RSS are excluded. |
| Hit | Qwen4 reports MoE expert cache hits. MiniCPM reports accepted DSpark proposals divided by all DSpark proposals. A dash means no measurement yet. |

### Prefix reuse

- In a conversation, `live` reuses the already processed history. New conversations start without that history. The cross-chat switch is on by default, persists across launches and applies to both Kirin models. Disabling it preserves the current conversation.
- Qwen4 can restore matching **system** tokens from RAM (`sys_ram`) or disk (`sys_disk`) across conversations. User turns use a distinct session ID. The build adapts the pinned engine's system checkpoint threshold for the short reasoning header. Assistant history includes the tokenizer's exact thinking boundaries.
- MiniCPM keeps one RAM checkpoint for a text-only first turn of at least 528 tokens. `block_ram` requires an exact match of all first 512 token IDs. The checkpoint includes the target Gated DeltaNet state, convolution history and QSA keys and values. The final 16 draft rows are processed afresh. Disabling the switch or unloading the model releases the block. Inputs containing images bypass it.
- `cold` means no prefix matched. Switching cross-chat reuse off bypasses shared checkpoints. It does not erase existing files.

## Build

The build uses the fused source tree for Qwen4. The original 9050 overlay is historical and must stay disabled. CMake generates a separate chat translation unit under the build directory to expose LES2 selection and progress, keep conversation checkpoints in RAM and share only system prompts on disk. The external engine checkout remains unchanged.

Initialize the pinned `llama.cpp-omni` submodule as described in the repository README. Use DevEco Studio with the HarmonyOS arm64 SDK, HiAI Foundation and CANNKit. Run the following from `MiniCPM-V-demo-HarmonyOS` before configuring CMake.

```sh
python tools/prepare_qwen4.py
```

The script checks out the pinned [Qwen4 engine](https://gitcode.com/appleinsky/Qwen4_HarmonyOS/tree/369c69efab7d122b5e5f7ce9bacf594bc167c1c1) in `.kirin-qwen4`. You can also set `QWEN4_ROOT` to an existing checkout of that revision before the first CMake configure. Use your own signing profile and build the entry module in Release mode. For upgrades, keep the installed bundle ID and signing identity.

### Check the Qwen4 pipeline

The build stages CPU prefill experts in two alternating layer buffers. It selects the weights to keep for decode using route frequency and the last input token. The NPU path schedules weight tiles and activation gathers together. For odd verification batches of 3 to 11 rows, the Q4 and Q8 projections pack a duplicate input into the unused SMMLA lane and suppress the corresponding output store.

After a Release build, use the generated source directory for the following checks. On a Linux host the first check needs a C++17 compiler and pthreads. The second needs Clang with AArch64 support, LLD and QEMU user mode.

```sh
src=entry/.cxx/default/default/release/arm64-v8a/qwen4-9050
python3 tools/check_qwen4_pipeline.py "$src"
python3 tools/check_qwen4_neon.py "$src" clang++ qemu-aarch64
python3 tools/check_qwen4_mixed.py "$src" clang++ qemu-aarch64
```

The host test compares mixed Q2/Q3 staging with full decompression, varies worker completion order and checks the adaptive controller against exhaustive prefix search. It also tests target mismatches, EOS truncation and suffix accounting. The ARM test compares SMMLA with the SDOT reference across 2–12 rows, checks output guards and compares split with full NEON decompression.

For mixed routing in batches of two to twelve rows, the single-token SDOT and multi-token SMMLA kernels share the same worker queue and activation buffers. The mixed test compares their output bit for bit with separate calls for I4, Q3 and Q2. It runs tiles in reverse order and checks both ends of the output buffer. The host test checks that the pool workers see the submitting thread’s scratch storage.

### Measure speculative decoding

Tap the status text after a turn to see the timing breakdown. With DFlash2 active, the Accepted field reports draft tokens actually emitted divided by draft positions sent for verification. EOS, the initial anchor and suffix matches do not add to the numerator. The main multiplier is total generated tokens per target round, including AR rounds. To count all single-row passes, add anchor-only proposals to AR fallbacks. The MoE line includes prefill demand and prefetch reads and the final number of cached experts across layers.

First hit counts emitted first draft tokens over rounds with a neural candidate sent for verification. Later excludes the first position from both counts. It includes paid verification slots after a mismatch in the denominator. In counts rounds whose target winner appeared anywhere in the first-position shortlist. Alt shows gains and losses from adjusting the selector relative to its original ranking at the same verified position. A separate comparison runs for the first and subsequent positions, using only the verified prefix through the first mismatch. Evidence resets on every request. The target still checks every token. Report actual accepted tokens per round alongside the conditional rates.

Rows counts all target rows including AR and suffix verification. Chunk is the configured prefill limit in tokens. A cold text request without shared prefix reuse can run three 256-row tiles together when memory permits. QSA keeps its internal 512-row tiling. Read gives average demand pread time in ms. Core sums HC, projection, GDN and QSA timers. LM is the target head. DF gives draft layers, head and codebook time. These last five values use milliseconds per target round. Timers can overlap.

For the 12 GB Top-8 configuration with a nominal 80-expert window, the engine retains native I4 down projections. The decoder avoids changing target weights in response to cache timing. The CPU path with at most twelve rows reduces outputs by expert index using disjoint wave slices. This removes one source of variability, while numerical differences between kernels and batch widths remain possible.

The Decode prefetch count covers speculative expert reads. Add it to demand reads before estimating logical read volume. The displayed UFS reads per round cover demand only. The memory window on a 12 GB device can grow in steps from 80 to 84 or 92 experts per layer after prefill, subject to process RSS, swap and system memory availability. These increases reserve up to 162 or 486 MiB respectively. A layer can temporarily hold one extra slab.

To check repeat penalties with the same BPE as the app, extract the kirin.qwen4.vocab tensor from your model to a local qwen4_vocab.bin. Run the test and both controls below. The controls remove the copied-list and repeated-field exceptions separately inside the test executable. Each control must reproduce the corresponding false positive.

~~~sh
python3 tools/check_qwen4_repetition.py "$src" /path/to/qwen4_vocab.bin
python3 tools/check_qwen4_repetition.py "$src" /path/to/qwen4_vocab.bin --negative-control
python3 tools/check_qwen4_repetition.py "$src" /path/to/qwen4_vocab.bin --cycle-control
~~~

For a cold comparison, turn off cross-session prefix caching, restart between prompts, confirm Top-8 and zero cached tokens, and use the same questions on both builds. Compare total verify time and expert reads per output token as well as per round. The UFS counter counts application reads. Physical bandwidth requires separate profiling. Check resident memory alongside throughput.

Keep the read limit at two for this build. A four-prompt comparison on a 12 GB CMM-AL10 reduced the limit to one per router prediction. Total reads per output fell from 90.49 to 74.12 on the two chat questions and from 54.06 to 47.30 on the two Python questions. Demand read latency rose in both groups. Decode fell from 11.78 to 10.60 and from 18.38 to 16.62 tokens/s respectively. Expert capacity and generated text can vary between launches, so check both when repeating this experiment.

For long inputs, test direct extraction and summarization separately. Compare dates, conditions and cutoffs against the source even when direct extraction succeeds. On the same 768-token input the model can confuse a cancellation cutoff with a refund deadline. The kernel tests do not assess this failure.

### Qwen4 OMOK decode on Kirin 9050

The mobile plan follows the [CANN OMOK round](https://cann.csdn.net/6b3240d8fab7a3703e0b71ba.html) and the [reference implementation](https://gitcode.com/cann/ops-megakernel/tree/564aa249d107ff13f254f2fc3688b7a6ed615fd8/models/deepseek_v4_1_flash/mega_dsv41_flash_kernel). In particular, see the accepted prefix and next seed in `op_impl/arch35/full_dsl.py` and draft preparation in `dsl_round.py`. The original operator requires Ascend 950 with TP8. The Kirin implementation uses one private ggml backend instruction for a generation round. This is a synchronous native CPU/NPU plan. P272 expert jobs and LM chunks still issue their own accelerator commands. Backend dispatch counts cannot be interpreted as hardware launch counts.

- Text DFlash2 modes 2–4 use the plan by default with the 9050 V26 weights. Each request owns its launch closure, graph, worker, snapshot and scratch. A separate initial proposal seeds the first input. The next proposal is computed from the committed state inside the previous invocation. The app receives the visible committed tokens, the next anchor and a stop flag. Generating the next proposal before returning can delay a streaming update by one draft.
- The plan handles 1–12 live rows including adaptive AR, suffix and short final blocks. It runs all 40 layers with an in-place residual, switches residual banks at PLE, then reuses QKV scratch for the attention output projection and MoE output. The target head writes argmax results directly. No full vocabulary output tensor is allocated in this plan. CPU mHC emits the quantized activation in its producer loop. The Q4 projection shares a worker dispatch with the two GDN gates. The LM tail uses a single worker per turn.
- Verification stops on the first mismatch or accepted end token. Only committed rows advance GDN, KV, PLE, tap and history state. A predicted end token outside the accepted block gets a separate terminal pass. No padding or relaxed matching is used. The command cannot be retried once state has been mutated.
- Set `KIRIN_QWEN4_OMOK=0` before engine initialization to use the previous target graph. Disabling backend fusion, selecting the dense NPU override or failing plan construction also selects the graph path. Pure AR, MTP, vision and prefill retain their own execution paths. The controls are process environment variables, with no model format or UI preference change.

In the stats dialog, `OMOK` counts generation rounds that executed the native command. `Next` counts chained proposals including AR decisions. For an uninterrupted request with at least one round it should equal rounds minus one. `EOS` counts separate terminal passes. `Gates` counts joined GDN projections, `Q8` counts inline mHC exports (80 per generation round), and `LM jobs` counts submissions to the reusable worker. These three counters exclude the terminal pass. An absent OMOK line indicates the graph path or no generation rounds.

Run the turn, worker and AArch64 gate tests on the configured overlay. The replay uses a deterministic target to check the control flow. Check generated text separately on hardware.

```sh
python3 tools/check_qwen4_omok.py entry/.cxx/default/default/release/arm64-v8a/qwen4-9050 clang++ qemu-aarch64
```

### Check target equivalence and expert residency

On Qwen4 the target uses expert-ID order for verification even if the entire routed set is resident. Selecting a different accumulation path on cache hits can change a greedy token. The change leaves the larger Prefill dispatch in place. Target batches through 16 rows share the single-row mHC reduction, the same causal split for each attention row and the same Gated DeltaNet recurrence. On a partial commit the state tile stays in registers while replaying each decay and update in order with FP16 rounding.

DFlash2 keeps a bounded, request-local correction for first-position candidates. A failed probe after a confirmed hit can retry with a two-row block before switching to AR. Only the exact target prefix commits. First-hit counts use submitted first drafts. To measure the actual gain per round, divide accepted drafts by *all* rounds including AR and suffix rounds.

The raw expert cache shifts capacity across layers every 16 rounds within the existing budget. The latest attention prediction replaces stale pending reads and protection masks. The detail panel reports the number of prefetched experts that later served demand in Decode (Prefetch used) and the number of slot transfers (Slots moved). Count each prefetched load once. A fired read may already be in flight at demand time, so this count alone does not establish time saved. Logical reads include OS cache hits.

On Kirin 9050, submit routed experts to the Prefill NPU in fixed groups of up to 32 IDs. Fetch missing weights concurrently and wait only for the current group. The NPU still packs by routed row count within the group. After the last reduction, release the active mask before promoting the last token and frequent experts into the existing byte budget. CPU prompt reduction also uses expert-ID order. Output order is independent of fetch completion in both paths. This does not establish equivalence to a reference model.

The demand queue admits one prefetch reader with at most two Decode requests outstanding, or two readers with at most five Prefill requests outstanding. Background demotion waits for the final producer. Cold ready counts cold-route slots observed ready by the end of the resident compute wave, including any reads joined to an earlier prefetch. The denominator is the cold-route count before the final residency check. Merged counts the subset folded into the resident wave before dispatch. Both counters cover ordered CPU Decode waves. They measure completion, not physical media traffic.

DFlash2 tracks net first-position wins of the calibrated proposal over its reference within a response. Only verified rows update the score. A two-hit lead enables the alternative. Low miss pressure allows an additional confident continuation. The CPU pool separates the work ticket counter from the completion counter. The target still verifies each submitted token. OMOK shares injection weights across up to four rows while preserving per-row reduction order and reuses caller-owned QSA scratch after each parallel barrier.

An independent prompt that fits one compute chunk and has at least 96 rows uses the retained FP16 router on the exported mixer output when those weights are available. The CPU kernel reuses each pair of expert weights across six rows. The shared projection still runs on the fused NPU path. The mixer exports X to the host for this pass. Independent prompts also split expert batches at the packed row limit, allowing room for guard rows. Streamed chunks and live prefix continuations preserve the original routing and reduction order. Recomputing the router for every chunk increased time to first token and changed factual answers in a long document test. The 2 to 4 row verification kernel keeps the serial FP16 accumulation order. Early reads for wider verification blocks favor experts with multiple votes.

On the filtered draft head the first position keeps 32 candidates per partition and after merging. Later positions keep 16. Recall reports the number of verified first targets among the first 16 and among all retained candidates, in that order. Both counts use the same positions. The first-position scorer tracks a 75% conditional and 25% unary blend against the original selector. It can change future proposals when its running advantage reaches three verified hits. A proposal still requires target acceptance.

Pref HC, Prj, GDN, QSA, Rtr, Shared, Wait, Res, PLE and Head are cumulative prompt timers in milliseconds. Wait includes parallel scatter and reduction on the host. The executor can overlap stages, and fused timers can apportion time between stages.

For independent prompts the FP16 CPU router interleaves six rows of activations to reuse them across the 256 experts. The packed Q4 shared CPU kernel splits the integer dot product into two partial sums for 2 to 4 verification rows. The FP16 reduction order stays unchanged. Only current token votes count toward early expert prefetch consensus. Historical co-activation breaks ties. Demand reads in groups of at least 12 signal the consumer in waves of four.

DFlash2 can rescore six close candidates at confidence up to 0.55 with the existing next-position logits. The first position uses bounded successor evidence. Later positions use conditional scores and successor concentration. The target still verifies every draft. Follow measures accepted later proposals among reachable positions. Later uses all submitted later proposals, including rows invalidated by an earlier mismatch. Cut compares the unsubmitted next proposal with the last available target prediction after a fully accepted block. Look counts changes at reached positions and reports local wins and losses against the original choice. The last two measurements do not count as accepted tokens.

The repetition guard permits repeated single numeric fields inside an open short list through seven commas. Stutter, prose, multi-field cycles and longer loops remain guarded. Verify this with the real vocabulary and both negative controls.

Run these checks on the same overlay as the release build. The replay check requires an AArch64-capable Clang, LLD and QEMU. It includes a negative control that skips a decay.

~~~sh
src=entry/.cxx/default/default/release/arm64-v8a/qwen4-9050
python3 tools/check_qwen4_window.py "$src"
python3 tools/check_qwen4_overlap.py "$src" clang++
python3 tools/check_qwen4_candidates.py "$src" clang++
python3 tools/check_qwen4_router.py "$src" clang++ qemu-aarch64
python3 tools/check_qwen4_replay.py "$src" clang++ qemu-aarch64
~~~

## Rebuild the MiniCPM model

Use Python 3.11+ and the [matching weight exporters](https://gitcode.com/appleinsky/Qwen4_HarmonyOS/tree/9050_v47_1B/minicpm_v47_9050). The first argument contains the `exported` and `exported_v3` directories. Export the untied W4 head from `lm_head.weight`. The packer checks that head against the known good digest.

```sh
python pack_kirin_gguf.py /path/to/minicpm_v47_9050 /path/to/mcpm47_v3_output_w4.bin kirin-model-gguf
python tools/check_kirin_gguf.py kirin-model-gguf/MiniCPM-V-4.7-1B-Kirin9050.gguf
```

The checker uses the submodule's `gguf-py` reader and its Python dependencies. It checks metadata, all seven tensor layouts, physical offsets, lengths and SHA-256 digests against the generated [manifest](https://kirin.obs.cn-north-305.tjaicc.com/MiniCPM/kirin-model-gguf/manifest.json), then checks the app's release pins. When publishing a new model update the filename and size in `ModelInfo.ets` and the digest in `KirinDownload.ets` together. Use a new filename if the bytes change so installed files and partial downloads stay distinct.

## Smoke test

Verify the `KirinDownload` completion line and the `LlamaEngine` GGUF path. Ask two related questions, switch models, then restart and verify that the selected model loads from local storage. Short responses check wiring and conversation state. They do not establish sustained throughput or general accuracy. Earlier MiniCPM Python generation tests passed 7 of 13 assertions. Repetition and incorrect answers remain possible.
