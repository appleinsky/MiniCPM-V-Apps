# Kirin 9050 on HarmonyOS

[Download the signed v2.8 test HAP](https://kirin.obs.cn-north-305.tjaicc.com/MiniCPM/software/MiniCPM-V-demo-HarmonyOS-v2.8.hap) · [SHA-256](https://kirin.obs.cn-north-305.tjaicc.com/MiniCPM/software/SHA256SUMS.txt)

The Release build uses a device-limited development profile. Other devices need a locally signed build. This client uses a single HAP. It does not need the Qwen4 host runtime HSP.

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

The build requires Git on PATH. CMake applies the 9050 changes in `entry/src/main/cpp/qwen4_kirin.patch` in the build directory. The external checkout remains clean. The overlay includes direct mHC-to-GDN input staging, paired gate projections, tiled PLE convolution, single-row MoE output placement and targeted wakeups for expert reads. The 9050 uses the 96-row NPU threshold. Short CPU prompts retain the decode expert memory budget.

Initialize the pinned `llama.cpp-omni` submodule as described in the repository README. Use DevEco Studio with the HarmonyOS arm64 SDK, HiAI Foundation and CANNKit. Run the following from `MiniCPM-V-demo-HarmonyOS` before configuring CMake.

```sh
python tools/prepare_qwen4.py
```

The script checks out the pinned [Qwen4 engine](https://gitcode.com/appleinsky/Qwen4_HarmonyOS/tree/9bcaff1d4431382473c60eaa2684d6461eebc083) in `.kirin-qwen4`. You can also set `QWEN4_ROOT` to an existing checkout of that revision before the first CMake configure. Use your own signing profile and build the entry module in Release mode. For upgrades, keep the installed bundle ID and signing identity.

## Rebuild the MiniCPM model

Use Python 3.11+ and the [matching weight exporters](https://gitcode.com/appleinsky/Qwen4_HarmonyOS/tree/9050_v47_1B/minicpm_v47_9050). The first argument contains the `exported` and `exported_v3` directories. Export the untied W4 head from `lm_head.weight`. The packer checks that head against the known good digest.

```sh
python pack_kirin_gguf.py /path/to/minicpm_v47_9050 /path/to/mcpm47_v3_output_w4.bin kirin-model-gguf
python tools/check_kirin_gguf.py kirin-model-gguf/MiniCPM-V-4.7-1B-Kirin9050.gguf
```

The checker uses the submodule's `gguf-py` reader and its Python dependencies. It checks metadata, all seven tensor layouts, physical offsets, lengths and SHA-256 digests against the generated [manifest](https://kirin.obs.cn-north-305.tjaicc.com/MiniCPM/kirin-model-gguf/manifest.json), then checks the app's release pins. When publishing a new model update the filename and size in `ModelInfo.ets` and the digest in `KirinDownload.ets` together. Use a new filename if the bytes change so installed files and partial downloads stay distinct.

## Smoke test

Verify the `KirinDownload` completion line and the `LlamaEngine` GGUF path. Ask two related questions, switch models, then restart and verify that the selected model loads from local storage. Short responses check wiring and conversation state. They do not establish sustained throughput or general accuracy. Earlier MiniCPM Python generation tests passed 7 of 13 assertions. Repetition and incorrect answers remain possible.
