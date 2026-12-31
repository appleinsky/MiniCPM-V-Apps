# Intercept only the routed branch after normalization.
set(graph_src "$ENV{O55_SRC}/src/llama-graph.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${graph_src}")
file(READ "${graph_src}" graph)
set(marker "ggml_tensor * selected_experts_mm = selected_experts;")
string(FIND "${graph}" "${marker}" pos)
if(pos LESS 0)
    message(FATAL_ERROR "Missing slot dispatch in llama-graph")
endif()
string(REPLACE "${marker}" [=[
    if (auto * fused = o55_moe_build(ctx0, cur, selected_experts, weights, il)) return fused;
    ggml_tensor * selected_experts_mm = selected_experts;]=] graph "${graph}")
string(REPLACE "ggml_tensor * res = ggml_mul_mat(ctx0, w, cur);" "ggml_tensor * res = o55_dense_build(ctx0, w, cur);" graph "${graph}")
set(gen "${CMAKE_CURRENT_BINARY_DIR}/o55-graph.cpp")
file(WRITE "${gen}" "#include \"ggml.h\"\nggml_tensor *o55_dense_build(ggml_context*,ggml_tensor*,ggml_tensor*);\nggml_tensor *o55_moe_build(ggml_context*,ggml_tensor*,ggml_tensor*,ggml_tensor*,int);\n${graph}")
set_source_files_properties("${graph_src}" TARGET_DIRECTORY llama PROPERTIES HEADER_FILE_ONLY TRUE)
target_include_directories(llama PRIVATE "$ENV{O55_SRC}/src")
target_sources(llama PRIVATE "${gen}")
# An audio prefill only needs the listen/speak logits. Project one aligned
# 8-row block and preserve llama's full logits shape. Never trim AR logits.
set(model_src "$ENV{O55_SRC}/src/models/qwen35moe.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${model_src}")
file(READ "${model_src}" model)
set(head "cur = build_lora_mm(model.output, cur, model.output_s);")
string(FIND "${model}" "${head}" pos)
if(pos LESS 0)
    message(FATAL_ERROR "Unexpected Thinker head")
endif()
string(REPLACE "${head}" [=[
    if (ubatch.n_tokens > 1 && o55_binary_head(model.output) && model.output->ne[1] == 248168 &&
        model.output_s == nullptr && cur->ne[1] == 1) {
        auto * w = model.output;
        auto * block = ggml_view_2d(ctx0, w, w->ne[0], 8, w->nb[1], 248096*w->nb[1]);
        cur = ggml_pad_ext(ctx0, ggml_mul_mat(ctx0, block, cur), 248096, 64, 0, 0, 0, 0, 0, 0);
    } else if (ubatch.n_tokens == 1 && model.output_s == nullptr && cur->ne[1] == 1) {
        if (auto * fh = o55_head_mm(ctx0, model.output, cur)) {
            cur = fh;
        } else {
            cur = build_lora_mm(model.output, cur, model.output_s);
        }
    } else {
        cur = build_lora_mm(model.output, cur, model.output_s);
    }]=] model "${model}")
set(shared_marker "ggml_tensor * ffn_shexp =\n            build_ffn(cur,\n                model.layers[il].ffn_up_shexp")
string(FIND "${model}" "${shared_marker}" pos)
if(pos LESS 0)
    message(FATAL_ERROR "Unknown shared expert graph")
endif()
string(REPLACE "${shared_marker}" [=[ggml_tensor * ffn_shexp = nullptr;
        if (!model.layers[il].ffn_gate_shexp_s && !model.layers[il].ffn_up_shexp_s && !model.layers[il].ffn_down_shexp_s) {
            ffn_shexp = o55_shared_pair(ctx0,moe_out,model.layers[il].ffn_gate_shexp,model.layers[il].ffn_up_shexp,model.layers[il].ffn_down_shexp,il);
        }
        if (!ffn_shexp) ffn_shexp =
            build_ffn(cur,
                model.layers[il].ffn_up_shexp]=] model "${model}")
string(REPLACE "beta = ggml_sigmoid(ctx0, beta);" "ggml_tensor * o55_beta_raw = beta;\n    beta = ggml_sigmoid(ctx0, beta);" model "${model}")
string(REPLACE "ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);" [=[
    if (n_seqs == 1 && cparams.n_rs_seq == 0 && head_k_dim == 128 && head_v_dim == 128 &&
        conv_kernel_size == 4 && n_seq_tokens >= 1 && n_seq_tokens <= 20) {
        auto * z_4d = ggml_reshape_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, 1);
        auto * s_dst = ggml_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(), 1, ssm_states_all->nb[1],
            mctx_cur->get_head() * hparams.n_embd_s() * ggml_element_size(ssm_states_all));
        if (auto * o55_gdn_final = o55_mega_gdn(ctx0, conv_input, conv_kernel, alpha, o55_beta_raw,
                model.layers[il].ssm_dt, model.layers[il].ssm_a, state, s_dst, z_4d,
                model.layers[il].ssm_norm, num_k_heads, num_v_heads, hparams.f_norm_rms_eps, il)) {
            cur = build_lora_mm(model.layers[il].ssm_out, o55_gdn_final, model.layers[il].ssm_out_s);
            cb(cur, "linear_attn_out", il);
            cur = ggml_reshape_2d(ctx0, cur, n_embd, n_seq_tokens * n_seqs);
            return cur;
        }
    }
    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);]=] model "${model}")
string(REPLACE "ggml_tensor * c = build_norm(lin, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);"
    "ggml_tensor * c = o55_mega_rmsnorm(ctx0, lin, model.layers[il].attn_norm, hparams.f_norm_rms_eps); if (!c) c = build_norm(lin, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);" model "${model}")
string(REPLACE "ggml_tensor * attn_post_norm = build_norm(c, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);"
    "ggml_tensor * attn_post_norm = o55_mega_rmsnorm(ctx0, c, model.layers[il].attn_post_norm, hparams.f_norm_rms_eps); if (!attn_post_norm) attn_post_norm = build_norm(c, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);" model "${model}")
set(model_gen "${CMAKE_CURRENT_BINARY_DIR}/o55-qwen35moe.cpp")
file(WRITE "${model_gen}" "#include \"ggml.h\"\nggml_tensor *o55_shared_pair(ggml_context*,ggml_tensor*,ggml_tensor*,ggml_tensor*,ggml_tensor*,int);\nbool o55_binary_head(ggml_tensor*);\nggml_tensor *o55_head_mm(ggml_context*,ggml_tensor*,ggml_tensor*);\nggml_tensor *o55_mega_rmsnorm(ggml_context*,ggml_tensor*,ggml_tensor*,float);\nggml_tensor *o55_mega_gdn(ggml_context*,ggml_tensor*,ggml_tensor*,ggml_tensor*,ggml_tensor*,ggml_tensor*,ggml_tensor*,ggml_tensor*,ggml_tensor*,ggml_tensor*,ggml_tensor*,int64_t,int64_t,float,int);\n${model}")
set_source_files_properties("${model_src}" TARGET_DIRECTORY llama PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(llama PRIVATE "${model_gen}")
set_source_files_properties("${model_gen}" TARGET_DIRECTORY llama PROPERTIES INCLUDE_DIRECTORIES "$ENV{O55_SRC}/src/models")

set(cpu_dir "$ENV{O55_SRC}/ggml/src/ggml-cpu")
set(cpu_src "${cpu_dir}/ops.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${cpu_src}" "${O55_DIR}/delta.inc")
file(READ "${cpu_src}" ops)
file(READ "${O55_DIR}/delta.inc" delta)
set(mark "float * attn_data = attn_out_base + (iv3 * n_tokens * H + iv1) * S_v;")
string(FIND "${ops}" "${mark}" pos)
if(pos LESS 0)
    message(FATAL_ERROR "Unexpected GDN state layout")
endif()
string(REPLACE "${mark}" "${mark}\n${delta}" ops "${ops}")
string(REPLACE "memcpy(s_out, s_in, S_v * S_v * sizeof(float));" "if (kda || K != 1 || S_v != 128 || n_tokens > 20 || n_tokens < 1) memcpy(s_out, s_in, S_v * S_v * sizeof(float));" ops "${ops}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${O55_DIR}/attention256.inc")
file(READ "${O55_DIR}/attention256.inc" attn)
set(fa "const bool use_split_kv_path = !use_ref")
string(FIND "${ops}" "${fa}" found)
if(found LESS 0)
    message(FATAL_ERROR "Missing attention entry")
endif()
string(REPLACE "${fa}" "${attn}\n    ${fa}" ops "${ops}")
set(cpu_gen "${CMAKE_CURRENT_BINARY_DIR}/o55-ops.cpp")
file(WRITE "${cpu_gen}" "#include <arm_neon.h>\n${ops}")
set_source_files_properties("${cpu_src}" TARGET_DIRECTORY ggml-cpu PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(ggml-cpu PRIVATE "${cpu_gen}")
set_source_files_properties("${cpu_gen}" TARGET_DIRECTORY ggml-cpu PROPERTIES INCLUDE_DIRECTORIES "${cpu_dir}")

include("${O55_DIR}/timing.cmake")

# Keep alloc-only expert buffers. Only bypass stock CPU interleaving for
# the raw quantized projections which our SMMLA packer consumes.
set(loader_src "$ENV{O55_SRC}/src/llama-model-loader.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${loader_src}")
file(READ "${loader_src}" loader)
set(marker "buft = select_weight_buft(hparams, t_meta, op, buft_list);")
string(FIND "${loader}" "${marker}" pos)
if(pos LESS 0)
    message(FATAL_ERROR "Unknown dense loader")
endif()
string(REPLACE "${marker}" [=[
            if (o55_raw_dense() && (t_meta->type == GGML_TYPE_Q4_K || t_meta->type == GGML_TYPE_Q6_K) &&
                ((t_meta->ne[1] >= 512 && t_meta->ne[1] <= 8192) || t_meta->ne[1] == 248168) && ggml_is_matrix(t_meta)) {
                buft = ggml_backend_cpu_buffer_type();
            } else {
                buft = select_weight_buft(hparams, t_meta, op, buft_list);
            }]=] loader "${loader}")
set(loader_gen "${CMAKE_CURRENT_BINARY_DIR}/o55-loader.cpp")
file(WRITE "${loader_gen}" "bool o55_raw_dense();\n${loader}")
set_source_files_properties("${loader_src}" TARGET_DIRECTORY llama PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(llama PRIVATE "${loader_gen}")
