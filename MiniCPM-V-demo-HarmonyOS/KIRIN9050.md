# Kirin 9050 inference for MiniCPM-V 4.7 1B

This experimental branch selects the NPU engine by default for new profiles. It requires HiAI Foundation, the CANNKit headers and a Kirin 9050. Build with your own local signing profile. Use the [matching exporters and operator sources](https://gitcode.com/appleinsky/Qwen4_HarmonyOS/tree/9050_v47_1B/minicpm_v47_9050) to prepare weights.

Place mcpm47_v37_layers.bin, mcpm47_v3_lm_w4.bin, mcpm47_embed_fp16.bin, mcpm47_vision_s8.bin and mcpm47_tok.bin together in files/models/minicpm-v-4_7-1b-npu inside the application sandbox. Re-export the W4 head from lm_head.weight. An optional mcpm47_v3_output_w4.bin takes precedence on upgraded devices. The six packaged operators include bank24 prefill and verification kernels. The context limit is 1024 tokens.

The last on-device Python generation check passed 7 of 13 assertions. Repetition and incorrect answers remain possible.
