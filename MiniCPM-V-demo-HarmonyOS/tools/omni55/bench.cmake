# The benchmark uses the external o5 engine checkout without changing the app submodule.
set(O55_SOURCE "${CMAKE_CURRENT_LIST_DIR}/bench.cpp")
set(O55_T2W "$ENV{O55_SRC}/tools/omni/token2wav")
if(NOT EXISTS "${O55_T2W}/token2wav-impl.cpp")
    message(FATAL_ERROR "Set O55_SRC to the upstream llama.cpp-omni checkout with MiniCPM-o 5.5 support")
endif()
target_include_directories(entry PRIVATE "${O55_T2W}")
set(O55_IMPL "${O55_T2W}/token2wav-impl.cpp")
set(O55_VOC "${O55_T2W}/causal-vocoder.cpp")
# The pinned app GGML predates the optional Metal FP16 tile annotation.
file(READ "${O55_IMPL}" impl)
string(REGEX REPLACE "ggml_mul_mat_set_f16_tiles\\([^;]+\\);" "(void)0;" impl "${impl}")
get_filename_component(O55_DIR "${O55_SOURCE}" DIRECTORY)
target_include_directories(entry PRIVATE "${O55_DIR}")
foreach(expr "matrix.weight, x" "w_2d, col_2d" "w, x")
    string(REPLACE "ggml_mul_mat(ctx, ${expr})" "::o55::flow_mm(ctx, ${expr})" impl "${impl}")
endforeach()
string(REPLACE "profile::record_ms(\"token2mel\", t2m_ms);" "::o55::flow_time(t2m_ms, std::chrono::duration<double,std::milli>(voc_end-voc_start).count());" impl "${impl}")
string(REPLACE "const int64_t T_total     = dt + t_cache;" [=[
    if (::o55::activeFlow && D==64 && att_cache && q_heads->nb[0]==4 &&
        q_heads->type==GGML_TYPE_F32 && k_heads->type==GGML_TYPE_F32 && v_heads->type==GGML_TYPE_F32 &&
        k_heads->nb[0]==4 && v_heads->nb[0]==4 &&
        att_cache->ne[0]==128 && att_cache->type==GGML_TYPE_F32 && att_cache->nb[0]==4 && dt+t_cache<=2048 &&
        (!internal_cache_limit_ || dt+t_cache<=fm_attn_cache_max_t_default()) &&
        (!attn_mask || (attn_mask->type==GGML_TYPE_F32 && ggml_is_contiguous(attn_mask)
            && ggml_nelements(attn_mask)==(dt+t_cache)*dt*B))) {
        auto*current=fm_attn_build_new_att_cache(ctx,k_heads,v_heads);
        auto*packed=ggml_concat(ctx,current,att_cache,1);
        if(new_att_cache)*new_att_cache=packed;
        auto*fused=::o55::FlowAttention::make(ctx,q_heads,k_heads,v_heads,att_cache,attn_mask);
        return build_linear(ctx,fused,proj_weight_,proj_bias_);
    }
    const int64_t T_total     = dt + t_cache;]=] impl "${impl}")
string(REPLACE "if (prepend && (!shared_end || source_start + frames > packed->ne[1])) {" [=[
        if (prepend && source_start == 0 && destination_start == 0 && frames > packed->ne[1]) {
            if (auto * cw = ::o55::FlowAttention::makeCacheWrite(ctx, packed->src[0], packed->src[1], previous, dst_att, frames)) {
                ggml_build_forward_expand(graph, cw);
                return;
            }
        }
        if (prepend && (!shared_end || source_start + frames > packed->ne[1])) {]=] impl "${impl}")
string(REPLACE "if (o5_direct && dt >= pad) {" [=[
    if (o5_direct && dt >= pad) {
        if (auto * fusedConv = ::o55::flow_causal_conv(ctx, weight_, bias_, cache_in, x)) {
            if (new_cache != nullptr) {
                *new_cache = ggml_view_3d(ctx, x, Cin, pad, B, x->nb[1], x->nb[2], x->nb[1] * static_cast<size_t>(dt - pad));
            }
            return fusedConv;
        }]=] impl "${impl}")
string(REPLACE "ggml_tensor * cur = ggml_norm(ctx, x, eps);" [=[
    if (auto * fusedLn = ::o55::DitFused::ln(ctx, x, weight, bias, eps)) return fusedLn;
    ggml_tensor * cur = ggml_norm(ctx, x, eps);]=] impl "${impl}")
string(REPLACE "ggml_tensor * softplus_x    = ggml_softplus(ctx, x);" [=[
    if (auto * fusedMish = ::o55::DitFused::mish(ctx, x)) return fusedMish;
    ggml_tensor * softplus_x    = ggml_softplus(ctx, x);]=] impl "${impl}")
string(REPLACE "h = ggml_gelu(ctx, h);" "h = ::o55::DitFused::gelu(ctx, h);" impl "${impl}")
string(REPLACE "ggml_tensor * x_norm1 = build_layer_norm(ctx, x, norm1_weight_, norm1_bias_, kLnEps);\n    ggml_tensor * x_mod1  = build_modulate(ctx, x_norm1, shift_msa, scale_msa);" [=[
    ggml_tensor * x_mod1 = ::o55::DitFused::lnMod(ctx, x, norm1_weight_, norm1_bias_, shift_msa, scale_msa, kLnEps);
    if (!x_mod1) { auto * x_norm1 = build_layer_norm(ctx, x, norm1_weight_, norm1_bias_, kLnEps); x_mod1 = build_modulate(ctx, x_norm1, shift_msa, scale_msa); }]=] impl "${impl}")
string(REPLACE "ggml_tensor * x_norm3             = build_layer_norm(ctx, x, norm3_weight_, norm3_bias_, kLnEps);\n    ggml_tensor * x_mod3              = build_modulate(ctx, x_norm3, shift_conv, scale_conv);" [=[
    ggml_tensor * x_mod3 = ::o55::DitFused::lnMod(ctx, x, norm3_weight_, norm3_bias_, shift_conv, scale_conv, kLnEps);
    if (!x_mod3) { auto * x_norm3 = build_layer_norm(ctx, x, norm3_weight_, norm3_bias_, kLnEps); x_mod3 = build_modulate(ctx, x_norm3, shift_conv, scale_conv); }]=] impl "${impl}")
string(REPLACE "ggml_tensor * x_norm2     = build_layer_norm(ctx, x, norm2_weight_, norm2_bias_, kLnEps);\n    ggml_tensor * x_mod2      = build_modulate(ctx, x_norm2, shift_mlp, scale_mlp);" [=[
    ggml_tensor * x_mod2 = ::o55::DitFused::lnMod(ctx, x, norm2_weight_, norm2_bias_, shift_mlp, scale_mlp, kLnEps);
    if (!x_mod2) { auto * x_norm2 = build_layer_norm(ctx, x, norm2_weight_, norm2_bias_, kLnEps); x_mod2 = build_modulate(ctx, x_norm2, shift_mlp, scale_mlp); }]=] impl "${impl}")
string(REPLACE "ggml_tensor * x_attn_gated = ggml_mul(ctx, x_attn, gate_msa);\n    x                          = ggml_add(ctx, x, x_attn_gated);" "x = ::o55::DitFused::resGate(ctx, x, x_attn, gate_msa);" impl "${impl}")
string(REPLACE "ggml_tensor * x_conv_gated        = ggml_mul(ctx, x_conv, gate_conv);\n    x                                 = ggml_add(ctx, x, x_conv_gated);" "x = ::o55::DitFused::resGate(ctx, x, x_conv, gate_conv);" impl "${impl}")
string(REPLACE "ggml_tensor * x_mlp_gated = ggml_mul(ctx, x_mlp, gate_mlp);\n    x                         = ggml_add(ctx, x, x_mlp_gated);" "x = ::o55::DitFused::resGate(ctx, x, x_mlp, gate_mlp);" impl "${impl}")

set(impl "#include \"attention.hpp\"\n${impl}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${O55_IMPL}")
file(READ "${O55_VOC}" voc)
string(REPLACE "x = pad_time(ctx, x, left, right);" [=[x = pad_time(ctx, x, left, right);
    if (auto *direct = ::o55::Conv::make(ctx,x,w,b,stride,dilation)) return direct;]=] voc "${voc}")
string(REPLACE "hg2_snake::hg_snake_build_graph(ctx, x, tensor(prefix + \".activations1.\" + suffix + \".alpha\"))"
    "([&]{ auto *_a = tensor(prefix + \".activations1.\" + suffix + \".alpha\"); auto *_s = ::o55::Snake::make(ctx, x, _a); return _s ? _s : hg2_snake::hg_snake_build_graph(ctx, x, _a); })()" voc "${voc}")
string(REPLACE "hg2_snake::hg_snake_build_graph(ctx, h, tensor(prefix + \".activations2.\" + suffix + \".alpha\"))"
    "([&]{ auto *_a = tensor(prefix + \".activations2.\" + suffix + \".alpha\"); auto *_s = ::o55::Snake::make(ctx, h, _a); return _s ? _s : hg2_snake::hg_snake_build_graph(ctx, h, _a); })()" voc "${voc}")
string(REPLACE "ggml_tensor * y = ggml_mul_mat(ctx, columns, weights);" [=[
    if (::o55::activeFlow && weights->ne[0] % 128 == 0 && weights->ne[1] % 128 == 0) {
        auto * matrix = ::o55::flow_mm(ctx, weights, columns);
        auto * sum = ggml_add(ctx, matrix, ggml_reshape_2d(ctx, b, b->ne[0], 1));
        return ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_transpose(ctx, sum)), columns->ne[1], w->ne[2], 1);
    }
    ggml_tensor * y = ggml_mul_mat(ctx, columns, weights);]=] voc "${voc}")
string(REGEX REPLACE "auto \\* expanded = ggml_repeat_4d\\(ctx, columns,[^;]+;[^;]+;[^;]+;" [=[
    auto * weight = ggml_reshape_2d(ctx, w, kernel, 512);
    auto * matrix = ::o55::flow_mm(ctx, weight, ggml_reshape_2d(ctx, columns, kernel, frames));
    x = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_transpose(ctx, matrix)), frames, 512, 1);]=] voc "${voc}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${O55_VOC}")
# Process the 50 fresh mel frames as one block. Keep 39 mel and 36
# excitation history frames. Change only the bounded runner's private buffers.
string(FIND "${voc}" "mel = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 55, 80);" cut)
if(cut LESS 0)
    message(FATAL_ERROR "Unexpected bounded HiFT layout")
endif()
string(SUBSTRING "${voc}" 0 ${cut} first)
string(SUBSTRING "${voc}" ${cut} -1 runner)
string(REPLACE "kBlockFrames" "50" runner "${runner}")
string(REGEX REPLACE "([^a-zA-Z0-9_])55([^0-9])" "\\189\\2" runner "${runner}")
string(REGEX REPLACE "([^a-zA-Z0-9_])52([^0-9])" "\\186\\2" runner "${runner}")
string(REPLACE "received - f0_start > 27" "received - f0_start > 61" runner "${runner}")
set(voc "${first}${runner}")
set(O55_VOC "${CMAKE_CURRENT_BINARY_DIR}/o55-voc.cpp")
file(WRITE "${O55_VOC}" "#include \"conv.hpp\"\n${voc}")
string(REPLACE "constexpr int kDefaultThreads = 8;" "constexpr int kDefaultThreads = 6;" impl "${impl}")
string(REPLACE "static constexpr size_t kTempGraphs = 6;" "static constexpr size_t kTempGraphs = 16;" impl "${impl}")
string(REPLACE "if (c.n_timesteps != o5_->steps) {" "if (o5_->steps <= 0 || o5_->steps > c.n_timesteps) {" impl "${impl}")
set(O55_PORT "${CMAKE_CURRENT_BINARY_DIR}/o55-port.cpp")
file(WRITE "${O55_PORT}" "${impl}")
target_sources(entry PRIVATE "${O55_SOURCE}" "${O55_VOC}" "${O55_PORT}" "${O55_T2W}/token2wav.cpp")
set_source_files_properties("${O55_SOURCE}" "${O55_VOC}" "${O55_PORT}" "${O55_T2W}/token2wav.cpp" PROPERTIES COMPILE_OPTIONS "-O3;-march=armv8.2-a+dotprod+fp16+i8mm;-fexceptions")