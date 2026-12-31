#include "napi/native_api.h"

extern napi_value RunAudio55(napi_env, napi_callback_info);
static napi_value init(napi_env env,napi_value exports){
    napi_property_descriptor f={"runAudio55",nullptr,RunAudio55,nullptr,nullptr,nullptr,napi_default,nullptr};
    return napi_define_properties(env,exports,1,&f)==napi_ok?exports:nullptr;
}
static napi_module module={1,0,nullptr,init,"entry",nullptr,{nullptr}};
extern "C" __attribute__((constructor)) void RegisterOmni55(){napi_module_register(&module);}