#include "o55_session.hpp"
#include "napi/native_api.h"
#include <string>

namespace {

o55::O55InteractiveSession &session() {
    static o55::O55InteractiveSession inst;
    return inst;
}

std::string getStringArg(napi_env env, napi_value val) {
    size_t len = 0;
    if (napi_get_value_string_utf8(env, val, nullptr, 0, &len) != napi_ok) return "";
    std::string s(len, '\0');
    napi_get_value_string_utf8(env, val, &s[0], len + 1, &len);
    return s;
}

napi_value makeString(napi_env env, const std::string &s) {
    napi_value out = nullptr;
    napi_create_string_utf8(env, s.c_str(), s.size(), &out);
    return out;
}

napi_value makeInt(napi_env env, int32_t v) {
    napi_value out = nullptr;
    napi_create_int32(env, v, &out);
    return out;
}

struct InitWork {
    napi_async_work work = nullptr;
    napi_deferred deferred = nullptr;
    std::string dir;
    bool ok = false;
    std::string err;
};

napi_value O55GetChipInfo(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1]{};
    napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
    std::string dir = argc >= 1 ? getStringArg(env, argv[0]) : "";
    return makeString(env, session().getChipInfo(dir));
}

napi_value O55Init(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1]{};
    napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
    auto *w = new InitWork();
    w->dir = argc >= 1 ? getStringArg(env, argv[0]) : "";

    napi_value promise = nullptr;
    napi_create_promise(env, &w->deferred, &promise);
    napi_value name = makeString(env, "o55Init");
    napi_create_async_work(
        env, nullptr, name,
        [](napi_env, void *data) {
            auto *p = static_cast<InitWork *>(data);
            p->ok = session().init(p->dir, p->err);
        },
        [](napi_env env, napi_status, void *data) {
            auto *p = static_cast<InitWork *>(data);
            if (p->ok) {
                napi_resolve_deferred(env, p->deferred, makeString(env, "OK"));
            } else {
                napi_reject_deferred(env, p->deferred, makeString(env, p->err.empty() ? "init failed" : p->err));
            }
            napi_delete_async_work(env, p->work);
            delete p;
        },
        w, &w->work);
    napi_queue_async_work(env, w->work);
    return promise;
}

napi_value O55StartLive(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1]{};
    napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
    bool ef = false;
    if (argc >= 1) napi_get_value_bool(env, argv[0], &ef);
    return makeInt(env, session().startCall(true, ef));
}

napi_value O55StartDemo(napi_env env, napi_callback_info) {
    return makeInt(env, session().startCall(false, false));
}

napi_value O55StopCall(napi_env, napi_callback_info) {
    session().stopCall();
    return nullptr;
}

napi_value O55SetMuted(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1]{};
    napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
    bool m = false;
    if (argc >= 1) napi_get_value_bool(env, argv[0], &m);
    session().setMuted(m);
    return nullptr;
}

napi_value O55SetEarlyFlush(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1]{};
    napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
    bool e = false;
    if (argc >= 1) napi_get_value_bool(env, argv[0], &e);
    session().setEarlyFlush(e);
    return nullptr;
}

napi_value O55SetVisionEnabled(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1]{};
    napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
    bool en = false;
    if (argc >= 1) napi_get_value_bool(env, argv[0], &en);
    session().setVisionEnabled(en);
    return nullptr;
}

napi_value O55PushCameraFrame(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value argv[4]{};
    napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
    if (argc < 4) return nullptr;
    void *data = nullptr;
    size_t len = 0;
    bool isAb = false, isTa = false;
    napi_is_arraybuffer(env, argv[0], &isAb);
    napi_is_typedarray(env, argv[0], &isTa);
    if (isAb) {
        if (napi_get_arraybuffer_info(env, argv[0], &data, &len) != napi_ok) return nullptr;
    } else if (isTa) {
        napi_typedarray_type ttype;
        napi_value ab = nullptr;
        size_t byteOff = 0;
        if (napi_get_typedarray_info(env, argv[0], &ttype, &len, &data, &ab, &byteOff) != napi_ok) return nullptr;
    } else {
        return nullptr;
    }
    int32_t w = 0, h = 0, fmt = 0;
    napi_get_value_int32(env, argv[1], &w);
    napi_get_value_int32(env, argv[2], &h);
    napi_get_value_int32(env, argv[3], &fmt);
    session().pushCameraFrame(static_cast<const uint8_t *>(data), len, w, h, fmt);
    return nullptr;
}

napi_value O55Interrupt(napi_env, napi_callback_info) {
    session().interrupt();
    return nullptr;
}

napi_value O55ResetSession(napi_env, napi_callback_info) {
    session().resetSession();
    return nullptr;
}

napi_value O55GetTelemetry(napi_env env, napi_callback_info) {
    return makeString(env, session().getTelemetryJson());
}

napi_value O55Shutdown(napi_env, napi_callback_info) {
    session().shutdown();
    return nullptr;
}

EXTERN_C_START
static napi_value RegisterOmni55Exports(napi_env env, napi_value exports) {
    napi_property_descriptor desc[] = {
        { "o55GetChipInfo",   nullptr, O55GetChipInfo,   nullptr, nullptr, nullptr, napi_default, nullptr },
        { "o55Init",          nullptr, O55Init,          nullptr, nullptr, nullptr, napi_default, nullptr },
        { "o55StartLive",     nullptr, O55StartLive,     nullptr, nullptr, nullptr, napi_default, nullptr },
        { "o55StartDemo",     nullptr, O55StartDemo,     nullptr, nullptr, nullptr, napi_default, nullptr },
        { "o55StopCall",      nullptr, O55StopCall,      nullptr, nullptr, nullptr, napi_default, nullptr },
        { "o55SetMuted",      nullptr, O55SetMuted,      nullptr, nullptr, nullptr, napi_default, nullptr },
        { "o55SetEarlyFlush",    nullptr, O55SetEarlyFlush,    nullptr, nullptr, nullptr, napi_default, nullptr },
        { "o55SetVisionEnabled", nullptr, O55SetVisionEnabled, nullptr, nullptr, nullptr, napi_default, nullptr },
        { "o55PushCameraFrame",  nullptr, O55PushCameraFrame,  nullptr, nullptr, nullptr, napi_default, nullptr },
        { "o55Interrupt",     nullptr, O55Interrupt,     nullptr, nullptr, nullptr, napi_default, nullptr },
        { "o55ResetSession",  nullptr, O55ResetSession,  nullptr, nullptr, nullptr, napi_default, nullptr },
        { "o55GetTelemetry",  nullptr, O55GetTelemetry,  nullptr, nullptr, nullptr, napi_default, nullptr },
        { "o55Shutdown",      nullptr, O55Shutdown,      nullptr, nullptr, nullptr, napi_default, nullptr },
    };
    napi_define_properties(env, exports, sizeof(desc) / sizeof(desc[0]), desc);
    return exports;
}
EXTERN_C_END

static napi_module omni55Module = {
    .nm_version       = 1,
    .nm_flags         = 0,
    .nm_filename      = nullptr,
    .nm_register_func = RegisterOmni55Exports,
    .nm_modname       = "omni55",
    .nm_priv          = nullptr,
    .reserved         = { 0 },
};

} // namespace

extern "C" __attribute__((visibility("default"), constructor)) void RegisterOmni55Module(void) {
    napi_module_register(&omni55Module);
}
