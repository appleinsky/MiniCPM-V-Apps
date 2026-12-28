# Kirin 9050 on HarmonyOS

[Download the signed v2.6 test HAP](https://kirin.obs.cn-north-305.tjaicc.com/MiniCPM/software/MiniCPM-V-demo-HarmonyOS-v2.6.hap) · [SHA-256](https://kirin.obs.cn-north-305.tjaicc.com/MiniCPM/software/SHA256SUMS.txt)

The Release build uses a device-limited development profile. Other devices need a locally signed build. This client uses a single HAP. It does not need the Qwen4 host runtime HSP.

## On the phone

1. Open Model Manager in the upper right. On a fresh profile the app opens it automatically if the selected Kirin model is missing.
2. Select a model below. Tap Download over Wi-Fi and keep the app in the foreground. Leave additional space for app data and runtime caches.
3. Pause to stop after the current batch. Tap Resume to continue, including after restarting the app. The app checks the complete SHA-256 before making the file available.
4. Tap Load Model. To switch later, select the other downloaded model in Model Manager. Loading a new model starts a new conversation.

| Model | Download | Features |
|---|---|---|
| [MiniCPM-V 4.7 1B](https://kirin.obs.cn-north-305.tjaicc.com/MiniCPM/kirin-model-gguf/MiniCPM-V-4.7-1B-Kirin9050.gguf) | 1.66 GiB | Text and image input, DSpark, 1024-token context |
| [Qwen4-35B-A3B](https://kirin.obs.cn-north-305.tjaicc.com/Qwen4-35B-A3B/kirin-model-gguf/Qwen4-35B-A3B-Kirin9050-Affine.gguf) | 24.91 GiB | Text chat, adaptive DFlash2, eight routed experts |

Both models use hardware-specific GGUF v3 layouts. Generic llama.cpp loaders cannot run these packed tensors. The app stores each download under `files/models/<model-id>` and reads the GGUF directly. MiniCPM's six OMCs come from the HAP. Qwen4's operators come from its GGUF. Older installations with a complete set of MiniCPM binary weights retain a startup fallback. Download and load the GGUF in Model Manager to migrate.

## Build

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
