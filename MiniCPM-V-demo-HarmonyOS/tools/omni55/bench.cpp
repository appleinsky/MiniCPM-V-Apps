#include "pack.hpp"
#include "duplex.hpp"
#include "assemble.hpp"
#include "napi/native_api.h"
#include <thread>
#include <atomic>
namespace {
std::atomic<FILE*> trace{nullptr};
void logError(ggml_log_level level,const char*msg,void*){
    if(auto f=trace.load();f&&level==GGML_LOG_LEVEL_ERROR)fprintf(f,"backend %s",msg);
}
void logAbort(const char*msg){
    if(auto f=trace.load())fprintf(f,"ggml abort %s\n",msg);
}
std::atomic<bool> busy{false};
void bench(const std::string&dir){
    using namespace o55;
    auto f=fopen((dir+"/trace.txt").c_str(),"w");
    if(!f){busy=false;return;}
    setvbuf(f,nullptr,_IONBF,0);
    trace=f;ggml_set_abort_callback(logAbort);
    llama_log_set(logError,nullptr);ggml_log_set(logError,nullptr);
    try{
        fprintf(f,"start pid=%d\n",getpid());
        auto arm=[&]{
            fprintf(f,"waiting_for_arm\n");
            for(int i=0;i<2400;i++){
                if(bytes(dir+"/arm")>0){unlink((dir+"/arm").c_str());return;}
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            throw std::runtime_error("arm timeout");
        };
        if(bytes(dir+"/source")>0){
            LiveIO peer;
            arm();peer.cue(f,dir);fprintf(f,"done\n");
            trace=nullptr;fclose(f);busy=false;return;
        }
        bool microphone=bytes(dir+"/mic")>0;
        kirin_npu::pinThreadToKirinComputeCoreIdx(0);
        std::vector<int16_t> pcm;
        if(!microphone)pcm=File(dir+"/duplex.pcm").all<int16_t>();
        auto e=std::make_unique<Encoder>();
        double t=now();e->init(dir);
        fprintf(f,"ready gpu=%s init=%.2f\n",e->gpu.name.c_str(),now()-t);
        if(assemble(f,dir)){
            if(bytes(dir+"/verified.sha256")>0){
                auto proof=File(dir+"/verified.sha256").all<char>();
                require(std::string(proof.begin(),proof.end())=="37106645fba1ff19914e2b7cd626a23f2786b597ca827900c03202fa19a6cf8f","GGUF checksum");
                if(bytes(dir+"/w4")>0)convert(f,dir);
                auto pipeline=std::make_unique<Duplex>(f,dir,*e);
                pipeline->init(bytes(dir+"/top4")>0?4:bytes(dir+"/top3")>0?3:bytes(dir+"/top2")>0?2:8);
                if(microphone){
                    LiveIO stream;
                    pipeline->privateAudio=true;
                    arm();
                    stream.start(pipeline->generation);
                    fprintf(f,"live_start=1 rate=16000 units=%d\n",LiveIO::seconds);
                    pipeline->live=&stream;
                    pipeline->run(stream.input,LiveIO::seconds);
                    pipeline->live=nullptr;
                    File log(dir+"/throughput.txt","w");
                    setvbuf(log.f,nullptr,_IONBF,0);
                    fprintf(log.f,"start pass=1 pid=%d\n",getpid());
                    fprintf(f,"throughput=1\n");
                    pipeline->reset(log.f,1);
                    pipeline->run(stream.input,LiveIO::seconds);
                    fprintf(log.f,"done\n");
                    pipeline->f=f;
                }else{
                pcm.resize(36*16000+480);
                pipeline->run(pcm,36);
                if(bytes(dir+"/repeat")>0){
                    for(int i=1;i<=2;i++){
                        File log(dir+"/trace-"+std::to_string(i)+".txt","w");
                        setvbuf(log.f,nullptr,_IONBF,0);
                        fprintf(log.f,"start pass=%d pid=%d\n",i,getpid());
                        fprintf(f,"repeat=%d pid=%d\n",i,getpid());
                        pipeline->reset(log.f,i);
                        pipeline->run(pcm,36);
                        fprintf(log.f,"done\n");
                    }
                    pipeline->f=f;
                }
                }
            }
        }else{
        require(!microphone,"missing model");
        File dump(dir+"/check.f32","wb");
        F emb(20480),sp(7680);
        for(size_t i=0;i*16000+16480<=pcm.size();i++){
            e->step(pcm.data()+i*16000,pcm.size()-i*16000,emb.data());
            // Probe only. The actual speech projector consumes Thinker hidden
            // states, not encoder embeddings. Never report this as audio output.
            t=now();e->gpu.condition(emb.data(),sp.data(),10);
            auto &p=e->npu.p;p.proj=now()-t;
            if(i<8){
                fwrite(emb.data(),4,emb.size(),dump.f);fwrite(sp.data(),4,sp.size(),dump.f);fflush(dump.f);
            }
            require(std::all_of(emb.begin(),emb.end(),[](float x){return std::isfinite(x);}),"nonfinite embedding");
            fprintf(f,"unit=%zu audio=%.3f mel=%.3f stage=%.3f quant=%.3f npu=%.3f unpack=%.3f attn=%.3f projector=%.3f\n",
                i,p.wall,p.mel,p.stage,p.quant,p.run,p.unpack,p.attn,p.proj);
        }
        waveprobe(f,dir,*e,emb);
        }
        fprintf(f,"done\n");
    }catch(const std::exception&e){fprintf(f,"error %s\n",e.what());}
    trace=nullptr;fclose(f);busy=false;
}
}
napi_value RunAudio55(napi_env env,napi_callback_info info){
    size_t n=1; napi_value arg;
    if(napi_get_cb_info(env,info,&n,&arg,nullptr,nullptr)==napi_ok&&n==1){
        char path[1024];size_t len;
        if(napi_get_value_string_utf8(env,arg,path,sizeof(path),&len)==napi_ok&&len>0&&!busy.exchange(true)){
            std::thread(bench,std::string(path)+"/o55").detach();
        }
    }
    return nullptr;
}
