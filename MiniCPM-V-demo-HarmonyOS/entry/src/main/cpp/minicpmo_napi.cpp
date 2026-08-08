// HarmonyOS NAPI bridge for MiniCPM-o 4.5 omni inference (llama.cpp-omni
// tools/omni).  Distinct from omni_napi.cpp, which wraps the standalone
// VoxCPM2 TTS model — this file drives the full omni pipeline
// (LLM + APM audio-in + VPM vision + TTS + Token2Wav) through omni_init /
// stream_prefill / stream_decode.
//
// Threading model mirrors the proven patterns in llama_napi.cpp /
// omni_napi.cpp:
//   * mcoInit / mcoPrefill / mcoReset — detached std::thread + tsfn-resolved
//     Promise (model load takes minutes on-device; napi_async_work trips the
//     3 s main-thread watchdog).
//   * mcoStartDecode — detached worker thread running stream_decode plus a
//     text-reader thread draining ctx->text_queue (same consumption pattern
//     as tools/server/server-omni.cpp).  Two tsfns push text fragments and
//     TTS PCM chunks back to the JS thread; onDone fires exactly once.
//   * ctx->audio_output_cb fires on the T2W thread — it only memcpy's PCM
//     into a heap event and posts it via tsfn, never touching napi_env.
//
// Concurrency: the ArkTS OmniEngine serializes all calls through its
// serial() chain, so native only guards the decode stream with
// g_decode_running.

#include "napi/native_api.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "hilog_log.h"

#include "common.h"   // common_params, common_init
#include "omni.h"     // omni_context, omni_init, stream_prefill, stream_decode, ...

// =============================================================================
// Global state
// =============================================================================

static omni_context *      g_omni           = nullptr;
static common_params *     g_params         = nullptr;  // heap: omni_init stores the pointer in ctx->params
static std::atomic<bool>   g_decode_running { false };
static std::atomic<bool>   g_cancel         { false };
static int                 g_round          = 0;

// Audio (TTS PCM) channel.  audio_output_cb runs on the T2W thread; it picks
// up the current tsfn under this mutex.  The pointer is cleared before the
// tsfn is released at decode teardown.
static std::mutex                  g_audio_mtx;
static napi_threadsafe_function    g_audio_tsfn = nullptr;
static std::atomic<bool>           g_audio_final { false };
static std::mutex                  g_audio_wait_mtx;
static std::condition_variable     g_audio_wait_cv;

// =============================================================================
// Small helpers
// =============================================================================

static std::string mco_get_string(napi_env env, napi_value v) {
    size_t len = 0;
    napi_get_value_string_utf8(env, v, nullptr, 0, &len);
    std::string s(len, '\0');
    if (len > 0) napi_get_value_string_utf8(env, v, &s[0], len + 1, &len);
    return s;
}

static napi_value mco_make_int(napi_env env, int v) {
    napi_value out = nullptr;
    napi_create_int32(env, v, &out);
    return out;
}

static napi_value mco_undefined(napi_env env) {
    napi_value u = nullptr;
    napi_get_undefined(env, &u);
    return u;
}

static std::string parent_dir(const std::string & path) {
    size_t p = path.find_last_of("/\\");
    return p == std::string::npos ? "." : path.substr(0, p);
}

static bool file_exists(const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    if (f) { fclose(f); return true; }
    return false;
}

// =============================================================================
// Generic Promise worker (init / prefill / reset)
// =============================================================================

struct McoOp {
    napi_threadsafe_function tsfn     = nullptr;
    napi_deferred            deferred = nullptr;

    // inputs
    std::string llmPath;
    std::string visionPath;
    std::string audioPath;
    std::string ttsPath;
    std::string refAudioPath;
    std::string outputDir;
    std::string wavPath;
    std::string imgPath;
    std::string text;
    bool        useTts    = false;
    int         mediaType = 1;

    // outputs
    int         rc = 0;
    std::string errorMsg;
};

static void McoResolveCallback(napi_env env, napi_value /*js_cb*/, void * context, void * data) {
    if (env == nullptr || context == nullptr || data == nullptr) {
        if (context != nullptr) delete static_cast<napi_deferred *>(context);
        if (data != nullptr) delete static_cast<McoOp *>(data);
        return;
    }
    McoOp * op = static_cast<McoOp *>(data);
    auto * deferred = static_cast<napi_deferred *>(context);
    if (op->rc == 0) {
        napi_resolve_deferred(env, *deferred, mco_make_int(env, 0));
    } else {
        napi_value err;
        napi_create_string_utf8(env, op->errorMsg.empty() ? "unknown native error" : op->errorMsg.c_str(),
                                NAPI_AUTO_LENGTH, &err);
        napi_reject_deferred(env, *deferred, err);
    }
    delete deferred;
    delete op;
}

static napi_value mco_make_promise(napi_env env, napi_deferred deferred,
                                   void (*worker)(McoOp *), McoOp * op) {
    auto * deferredOnHeap = new napi_deferred(deferred);
    napi_value tsfn_name;
    napi_create_string_utf8(env, "miniCpmOAsyncOp", NAPI_AUTO_LENGTH, &tsfn_name);
    napi_status st = napi_create_threadsafe_function(
        env, nullptr, nullptr, tsfn_name,
        0, 1, nullptr, nullptr, deferredOnHeap,
        McoResolveCallback, &op->tsfn);
    if (st != napi_ok) {
        LOGe("mco_make_promise: napi_create_threadsafe_function failed (%{public}d)", (int) st);
        delete deferredOnHeap;
        delete op;
        napi_reject_deferred(env, deferred, mco_make_int(env, 3));
        return nullptr;
    }
    std::thread(worker, op).detach();
    return nullptr;
}

// =============================================================================
// mcoInit — load LLM + APM (+ VPM + TTS/Token2Wav) and init system prompt
// =============================================================================

static void McoInitWorker(McoOp * op) {
    try {
        if (g_omni) {
            op->errorMsg = "omni context already loaded, call mcoFree first";
            op->rc = 2;
            goto done;
        }
        if (!file_exists(op->llmPath))  { op->errorMsg = "LLM gguf not found: " + op->llmPath;  op->rc = 1; goto done; }
        if (!file_exists(op->audioPath)){ op->errorMsg = "audio gguf not found: " + op->audioPath; op->rc = 1; goto done; }
        if (op->mediaType == 2 && !file_exists(op->visionPath)) {
            op->errorMsg = "vision gguf not found: " + op->visionPath; op->rc = 1; goto done;
        }
        if (op->useTts && !file_exists(op->ttsPath)) {
            op->errorMsg = "tts gguf not found: " + op->ttsPath; op->rc = 1; goto done;
        }

        {
            // omni_init stores the params POINTER in ctx->params (omni.cpp:
            // "ctx_omni->params = params") and every later prefill/decode
            // dereferences it — a stack-local params would dangle as soon as
            // this worker returns (latent UAF; crashes on HarmonyOS musl).
            auto * params = new common_params();
            params->model.path = op->llmPath;
            if (op->mediaType == 2) params->vpm_model = op->visionPath;
            params->apm_model = op->audioPath;
            if (op->useTts) params->tts_model = op->ttsPath;
            params->n_ctx        = 4096;
            params->n_gpu_layers = 0;  // CPU only on-device
            params->cpuparams.n_threads       = 4;  // align with the V demo
            params->cpuparams_batch.n_threads = 4;

            common_init();

            // tts_bin_dir = <modelDir>/tts ; token2wav dir is derived by
            // omni_init as parent(tts_bin_dir) + "/token2wav-gguf".
            std::string tts_bin_dir = op->useTts ? parent_dir(op->ttsPath) : std::string();

            // token2wav_device="cpu": non-CUDA builds force the vocoder to CPU
            // internally and the token2mel falls back to CPU on failure.
            omni_context * ctx = omni_init(params, op->mediaType, op->useTts,
                                           tts_bin_dir, /*tts_gpu_layers=*/-1,
                                           /*token2wav_device=*/"cpu",
                                           /*duplex_mode=*/false);
            if (ctx == nullptr) {
                op->errorMsg = "omni_init failed (see hilog for details)";
                op->rc = 1;
                delete params;
                goto done;
            }
            ctx->async           = true;
            ctx->ref_audio_path  = op->refAudioPath;
            ctx->base_output_dir = op->outputDir;
            ctx->audio_output_cb = [](const float * samples, int n, int sr, bool is_final) {
                // Runs on the T2W thread — no napi_env access here.
                if (is_final) {
                    g_audio_final.store(true);
                    g_audio_wait_cv.notify_all();
                }
                napi_threadsafe_function tsfn;
                {
                    std::lock_guard<std::mutex> lock(g_audio_mtx);
                    tsfn = g_audio_tsfn;
                }
                if (tsfn == nullptr) return;
                if (n <= 0 && !is_final) return;
                auto * evt = new std::vector<int16_t>();
                evt->reserve(n > 0 ? n : 1);
                for (int i = 0; i < n; ++i) {
                    float c = samples[i] > 1.0f ? 1.0f : (samples[i] < -1.0f ? -1.0f : samples[i]);
                    evt->push_back((int16_t) (c * 32767.0f));
                }
                if (is_final) evt->clear();  // final marker = empty buffer
                napi_call_threadsafe_function(tsfn, evt, napi_tsfn_blocking);
            };

            // index=0 system-prompt init (embeds ref audio for voice cloning
            // when TTS is on) and starts llm/tts/t2w threads (async=true).
            if (!ctx->system_prompt_initialized) {
                if (!stream_prefill(ctx, "", "", 0)) {
                    op->errorMsg = "stream_prefill(index=0) system init failed";
                    op->rc = 1;
                    omni_free(ctx);
                    delete params;
                    goto done;
                }
            }
            g_params = params;
            g_omni  = ctx;
            g_round = 0;
        }
    } catch (const std::exception & e) {
        op->errorMsg = std::string("exception: ") + e.what();
        op->rc = 1;
    } catch (...) {
        op->errorMsg = "unknown exception";
        op->rc = 1;
    }

done:
    napi_call_threadsafe_function(op->tsfn, (void *) op, napi_tsfn_blocking);
    napi_release_threadsafe_function(op->tsfn, napi_tsfn_release);
}

napi_value McoInit(napi_env env, napi_callback_info info) {
    size_t argc = 8;
    napi_value argv[8];
    napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);

    napi_value promise;
    napi_deferred deferred;
    napi_create_promise(env, &deferred, &promise);

    if (argc < 8) {
        napi_reject_deferred(env, deferred, mco_make_int(env, 1));
        return promise;
    }

    auto * op        = new McoOp;
    op->llmPath      = mco_get_string(env, argv[0]);
    op->visionPath   = mco_get_string(env, argv[1]);
    op->audioPath    = mco_get_string(env, argv[2]);
    op->ttsPath      = mco_get_string(env, argv[3]);
    op->refAudioPath = mco_get_string(env, argv[4]);
    op->outputDir    = mco_get_string(env, argv[5]);
    bool useTts = false;
    napi_get_value_bool(env, argv[6], &useTts);
    op->useTts = useTts;
    int32_t mt = 1;
    napi_get_value_int32(env, argv[7], &mt);
    op->mediaType = mt;

    LOGi("McoInit: llm=%{public}s mediaType=%{public}d useTts=%{public}d",
         op->llmPath.c_str(), op->mediaType, (int) op->useTts);

    mco_make_promise(env, deferred, McoInitWorker, op);
    return promise;
}

// =============================================================================
// mcoPrefill — one user turn: optional audio wav + optional image + optional
// text.  Runs stream_prefill (async queue mode) on a worker thread because
// APM/VPM encoding is seconds-scale on-device.
// =============================================================================

static void McoPrefillWorker(McoOp * op) {
    try {
        if (!g_omni) { op->errorMsg = "omni not initialized"; op->rc = 1; goto done; }
        if (g_decode_running.load()) { op->errorMsg = "decode in flight"; op->rc = 2; goto done; }
        // index=0 marks the start of a new round (waits for the previous
        // round's TTS and clears stale queues); system_prompt_initialized
        // inside omni prevents re-running the system prompt.
        if (!stream_prefill(g_omni, op->wavPath, op->imgPath, 0, -1, op->text)) {
            op->errorMsg = "stream_prefill failed";
            op->rc = 1;
            goto done;
        }
    } catch (const std::exception & e) {
        op->errorMsg = std::string("exception: ") + e.what();
        op->rc = 1;
    } catch (...) {
        op->errorMsg = "unknown exception";
        op->rc = 1;
    }

done:
    napi_call_threadsafe_function(op->tsfn, (void *) op, napi_tsfn_blocking);
    napi_release_threadsafe_function(op->tsfn, napi_tsfn_release);
}

napi_value McoPrefill(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value argv[3];
    napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);

    napi_value promise;
    napi_deferred deferred;
    napi_create_promise(env, &deferred, &promise);

    if (argc < 3 || !g_omni) {
        napi_reject_deferred(env, deferred, mco_make_int(env, 1));
        return promise;
    }

    auto * op   = new McoOp;
    op->wavPath = mco_get_string(env, argv[0]);
    op->imgPath = mco_get_string(env, argv[1]);
    op->text    = mco_get_string(env, argv[2]);

    mco_make_promise(env, deferred, McoPrefillWorker, op);
    return promise;
}

// =============================================================================
// mcoStartDecode — stream_decode with text + audio streaming callbacks
// =============================================================================

struct McoTextEvent { std::string text; };

struct McoDecodeCtx {
    napi_threadsafe_function tsfn_text = nullptr;
    napi_threadsafe_function tsfn_audio = nullptr;
    napi_threadsafe_function tsfn_done = nullptr;
    std::string debugDir;
    int         round = 0;
};

static void McoTextJsCallback(napi_env env, napi_value js_cb, void * /*context*/, void * data) {
    auto * evt = static_cast<McoTextEvent *>(data);
    if (env != nullptr && js_cb != nullptr) {
        napi_value arg;
        napi_create_string_utf8(env, evt->text.c_str(), NAPI_AUTO_LENGTH, &arg);
        napi_value undef;
        napi_get_undefined(env, &undef);
        napi_call_function(env, undef, js_cb, 1, &arg, nullptr);
    }
    delete evt;
}

static void McoAudioJsCallback(napi_env env, napi_value js_cb, void * /*context*/, void * data) {
    auto * pcm = static_cast<std::vector<int16_t> *>(data);
    if (env != nullptr && js_cb != nullptr) {
        void * bufData = nullptr;
        napi_value buf;
        size_t bytes = pcm->size() * sizeof(int16_t);
        if (napi_create_arraybuffer(env, bytes, &bufData, &buf) == napi_ok) {
            if (bytes > 0) memcpy(bufData, pcm->data(), bytes);
            napi_value undef;
            napi_get_undefined(env, &undef);
            napi_call_function(env, undef, js_cb, 1, &buf, nullptr);
        }
    }
    delete pcm;
}

static void McoDoneJsCallback(napi_env env, napi_value js_cb, void * /*context*/, void * data) {
    auto * cancelled = static_cast<bool *>(data);
    if (env != nullptr && js_cb != nullptr) {
        napi_value arg;
        napi_get_boolean(env, *cancelled, &arg);
        napi_value undef;
        napi_get_undefined(env, &undef);
        napi_call_function(env, undef, js_cb, 1, &arg, nullptr);
    }
    delete cancelled;
}

// Drains ctx->text_queue (filled by the llm thread during stream_decode),
// same consumption pattern as tools/server/server-omni.cpp.
static void mco_text_reader(McoDecodeCtx * dctx) {
    omni_context * ctx = g_omni;
    if (!ctx) return;
    std::unique_lock<std::mutex> lock(ctx->text_mtx);
    while (true) {
        ctx->text_cv.wait(lock, [&] {
            return !ctx->text_queue.empty() || ctx->text_done_flag || g_cancel.load();
        });
        while (!ctx->text_queue.empty()) {
            std::string frag = std::move(ctx->text_queue.front());
            ctx->text_queue.pop_front();
            lock.unlock();
            auto * evt = new McoTextEvent { frag };
            napi_call_threadsafe_function(dctx->tsfn_text, evt, napi_tsfn_blocking);
            lock.lock();
        }
        if (ctx->text_done_flag || g_cancel.load()) break;
    }
}

static void mco_decode_worker(McoDecodeCtx * dctx) {
    bool ok = false;
    std::thread reader(mco_text_reader, dctx);
    try {
        ok = stream_decode(g_omni, dctx->debugDir, dctx->round);
    } catch (const std::exception & e) {
        LOGe("mco_decode_worker: exception %{public}s", e.what());
    } catch (...) {
        LOGe("mco_decode_worker: unknown exception");
    }
    // unblock the reader no matter how decode ended
    if (g_omni) {
        {
            std::lock_guard<std::mutex> lock(g_omni->text_mtx);
            g_omni->text_done_flag = true;
        }
        g_omni->text_cv.notify_all();
    }
    reader.join();

    // TTS keeps synthesizing after the LLM finishes; wait for the final PCM
    // chunk (or cancel / timeout) before closing the stream.
    if (ok && g_omni && g_omni->use_tts && !g_cancel.load()) {
        std::unique_lock<std::mutex> lock(g_audio_wait_mtx);
        g_audio_wait_cv.wait_for(lock, std::chrono::seconds(120), [] {
            return g_audio_final.load() || g_cancel.load();
        });
    }

    bool cancelled = g_cancel.load();

    {
        std::lock_guard<std::mutex> lock(g_audio_mtx);
        g_audio_tsfn = nullptr;
    }

    auto * doneFlag = new bool(cancelled);
    napi_call_threadsafe_function(dctx->tsfn_done, doneFlag, napi_tsfn_blocking);

    napi_release_threadsafe_function(dctx->tsfn_text,  napi_tsfn_release);
    napi_release_threadsafe_function(dctx->tsfn_done,  napi_tsfn_release);
    if (dctx->tsfn_audio) {
        napi_release_threadsafe_function(dctx->tsfn_audio, napi_tsfn_release);
    }
    delete dctx;
    g_decode_running.store(false);
}

napi_value McoStartDecode(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value argv[3];
    napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
    if (argc < 3) {
        LOGe("McoStartDecode: expected 3 args (onText, onAudio, onDone)");
        return mco_make_int(env, 1);
    }
    if (!g_omni) {
        LOGe("McoStartDecode: omni not initialized");
        return mco_make_int(env, 1);
    }
    if (g_decode_running.exchange(true)) {
        LOGe("McoStartDecode: another decode is already running");
        return mco_make_int(env, 2);
    }
    g_cancel.store(false);
    g_audio_final.store(false);

    auto * dctx = new McoDecodeCtx;
    dctx->debugDir = g_omni->base_output_dir;
    dctx->round    = g_round++;

    napi_value name_text, name_audio, name_done;
    napi_create_string_utf8(env, "miniCpmOText",  NAPI_AUTO_LENGTH, &name_text);
    napi_create_string_utf8(env, "miniCpmOAudio", NAPI_AUTO_LENGTH, &name_audio);
    napi_create_string_utf8(env, "miniCpmODone",  NAPI_AUTO_LENGTH, &name_done);

    napi_status st;
    st = napi_create_threadsafe_function(env, argv[0], nullptr, name_text,
                                         0, 1, nullptr, nullptr, nullptr,
                                         McoTextJsCallback, &dctx->tsfn_text);
    if (st != napi_ok) { delete dctx; g_decode_running.store(false); return mco_make_int(env, 3); }

    // argv[1] (onAudio) is optional — VoxCPM2-style text-only turns pass null.
    napi_valuetype vt;
    napi_typeof(env, argv[1], &vt);
    if (vt == napi_function) {
        st = napi_create_threadsafe_function(env, argv[1], nullptr, name_audio,
                                             0, 1, nullptr, nullptr, nullptr,
                                             McoAudioJsCallback, &dctx->tsfn_audio);
        if (st != napi_ok) {
            napi_release_threadsafe_function(dctx->tsfn_text, napi_tsfn_release);
            delete dctx; g_decode_running.store(false);
            return mco_make_int(env, 4);
        }
        {
            std::lock_guard<std::mutex> lock(g_audio_mtx);
            g_audio_tsfn = dctx->tsfn_audio;
        }
    }

    st = napi_create_threadsafe_function(env, argv[2], nullptr, name_done,
                                         0, 1, nullptr, nullptr, nullptr,
                                         McoDoneJsCallback, &dctx->tsfn_done);
    if (st != napi_ok) {
        {
            std::lock_guard<std::mutex> lock(g_audio_mtx);
            g_audio_tsfn = nullptr;
        }
        napi_release_threadsafe_function(dctx->tsfn_text, napi_tsfn_release);
        if (dctx->tsfn_audio) napi_release_threadsafe_function(dctx->tsfn_audio, napi_tsfn_release);
        delete dctx; g_decode_running.store(false);
        return mco_make_int(env, 5);
    }

    std::thread(mco_decode_worker, dctx).detach();
    return mco_make_int(env, 0);
}

// =============================================================================
// mcoStop — best-effort interrupt of the current decode / TTS playback
// =============================================================================

napi_value McoStop(napi_env env, napi_callback_info /*info*/) {
    g_cancel.store(true);
    if (g_omni) {
        stop_speek(g_omni);
        g_omni->text_cv.notify_all();
    }
    g_audio_wait_cv.notify_all();
    return mco_undefined(env);
}

// =============================================================================
// mcoReset — start a fresh chat session without reloading the models
// =============================================================================

static void McoResetWorker(McoOp * op) {
    try {
        if (!g_omni) { op->errorMsg = "omni not initialized"; op->rc = 1; goto done; }
        if (g_decode_running.load()) { op->errorMsg = "decode in flight"; op->rc = 2; goto done; }
        // Stop/join inference threads and clear queues.  Upstream restarts
        // the whole process per session (llama-omni-server full_reinit);
        // on-device we cannot afford a model reload, so instead do a full
        // KV wipe and re-run the index=0 system-prompt init, which is also
        // the only path that restarts llm_thread.
        omni_prepare_for_reuse(g_omni);
        llama_memory_t mem = llama_get_memory(g_omni->ctx_llama);
        if (mem) llama_memory_seq_rm(mem, 0, 0, -1);
        g_omni->n_past = 0;
        g_omni->n_keep = 0;
        sliding_window_reset(g_omni);
        g_omni->system_preserve_length = 0;
        g_omni->system_prompt_initialized = false;
        g_omni->async = true;
        if (!stream_prefill(g_omni, "", "", 0)) {
            op->errorMsg = "session re-init failed";
            op->rc = 1;
            goto done;
        }
        g_round = 0;
    } catch (const std::exception & e) {
        op->errorMsg = std::string("exception: ") + e.what();
        op->rc = 1;
    } catch (...) {
        op->errorMsg = "unknown exception";
        op->rc = 1;
    }

done:
    napi_call_threadsafe_function(op->tsfn, (void *) op, napi_tsfn_blocking);
    napi_release_threadsafe_function(op->tsfn, napi_tsfn_release);
}

napi_value McoReset(napi_env env, napi_callback_info /*info*/) {
    napi_value promise;
    napi_deferred deferred;
    napi_create_promise(env, &deferred, &promise);
    if (!g_omni) {
        napi_reject_deferred(env, deferred, mco_make_int(env, 1));
        return promise;
    }
    mco_make_promise(env, deferred, McoResetWorker, new McoOp);
    return promise;
}

// =============================================================================
// mcoFree — tear down the omni context entirely
// =============================================================================

napi_value McoFree(napi_env env, napi_callback_info /*info*/) {
    if (g_omni) {
        omni_context * ctx = g_omni;
        g_omni = nullptr;  // stop new calls immediately
        if (ctx->async) {
            omni_stop_threads(ctx);
            if (ctx->llm_thread.joinable()) ctx->llm_thread.join();
            if (ctx->use_tts && ctx->tts_thread.joinable()) ctx->tts_thread.join();
            if (ctx->use_tts && ctx->t2w_thread.joinable()) ctx->t2w_thread.join();
        }
        omni_free(ctx);
    }
    if (g_params) {
        delete g_params;
        g_params = nullptr;
    }
    return mco_undefined(env);
}
