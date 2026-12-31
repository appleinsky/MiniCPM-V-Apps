# GGML worker zero runs on the calling thread in this non-OpenMP build.
# Track only the Thinker. Exclude the audio and speech graph runners.
set(cpu_loop "${cpu_dir}/ggml-cpu.c")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${cpu_loop}")
file(READ "${cpu_loop}" cpu)
set(start_marker "const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);")
set(end_marker "if (node_n + 1 < cgraph->n_nodes) {\n            ggml_barrier(state->threadpool);\n        }")
foreach(marker IN ITEMS "${start_marker}" "${end_marker}")
    string(FIND "${cpu}" "${marker}" pos)
    if(pos LESS 0)
        message(FATAL_ERROR "Unsupported graph execution loop")
    endif()
endforeach()
string(REPLACE "${start_marker}" "struct o55_times *tm = state->ith ? NULL : measure_o55;\n        const int64_t begin_us = tm ? ggml_time_us() : 0;\n        ${start_marker}" cpu "${cpu}")
string(REPLACE "${end_marker}" [=[
        const int64_t ready_us = tm ? ggml_time_us() : 0;
        if (node_n + 1 < cgraph->n_nodes) {
            ggml_barrier(state->threadpool);
        }
        if (tm) {
            const int64_t end_us = ggml_time_us();
            tm->wait += end_us-ready_us;
            tm->nodes++;
            const int64_t cost = end_us-begin_us;
            switch (node->op) {
                case GGML_OP_MUL_MAT:
                    if (node->ne[0] == 248168) tm->head += cost;
                    else if (node->src[0]->ne[0] >= 512) tm->mm += cost;
                    else tm->attention += cost;
                    break;
                case GGML_OP_FLASH_ATTN_EXT: tm->attention += cost; break;
                case GGML_OP_GATED_DELTA_NET: tm->gdn += cost; break;
                case GGML_OP_CUSTOM:
                    if (node->ne[0] == 248168) tm->head += cost;
                    else if (node->src[5]) tm->gdn += cost;
                    else if (node->src[2]) tm->moe += cost;
                    else if (node->src[1]) tm->other += cost;
                    else tm->mm += cost;
                    break;
                default: tm->other += cost; break;
            }
        }]=] cpu "${cpu}")
# Keep the fast path for short barriers. Let another runnable thread make
# progress on a contested core when a graph worker is descheduled.
string(REPLACE [=[while (atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed) == n_passed) {
        ggml_thread_cpu_relax();]=] [=[int o55_spins = 0;
    while (atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed) == n_passed) {
        if (++o55_spins == 256) {
            sched_yield();
            o55_spins = 0;
        } else {
            ggml_thread_cpu_relax();
        }]=] cpu "${cpu}")
set(loop_gen "${CMAKE_CURRENT_BINARY_DIR}/o55-loop.c")
file(WRITE "${loop_gen}" "#include \"${O55_DIR}/timing.h\"\nstatic _Thread_local struct o55_times *measure_o55;\nvoid o55_measure(struct o55_times *arg){measure_o55=arg;}\n${cpu}")
set_source_files_properties("${cpu_loop}" TARGET_DIRECTORY ggml-cpu PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(ggml-cpu PRIVATE "${loop_gen}")
set_source_files_properties("${loop_gen}" TARGET_DIRECTORY ggml-cpu PROPERTIES INCLUDE_DIRECTORIES "${cpu_dir}")