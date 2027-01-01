#pragma once
#include "flow.hpp"
#include "token2wav-impl.h"
#include "causal-vocoder.h"
#include <future>
#include <deque>
namespace o55 {
// One mel window may wait behind HiFT. The two graph runners never share
// GGML, convolution cache, NNRT execution buffers or scratch storage.
struct MelWindow{
    F mel;
    int index;
    unsigned generation;
    bool first,final;
};
struct Synth{
    Npu melDevice,vocDevice;
    omni::flow::Token2Mel mel;
    omni::vocoder::CausalHiFTModel model;
    std::unique_ptr<omni::vocoder::BoundedVocoderRunner>voc;
    std::vector<int32_t> pending;
    bool first=true,turnReady=true;
    int melSteps=5;
    void init(const std::string&dir){
        using namespace omni::flow;
        // Token2Mel runs single-domain CPU SMMLA MegaKernels and CausalHiFT runs HiftNpu + 4T NEON:
        // skip allocating two dead audio.omc NPU executors (~80-120 MB ION saved on 12 GB phones!).
        auto cfg=T2WConfig::deployment_defaults(T2WVersion::O5);
        if(bytes(dir+"/mel-steps3")>0)cfg.n_timesteps=3;
        else if(bytes(dir+"/mel-steps4")>0)cfg.n_timesteps=4;
        melSteps=cfg.n_timesteps;
        int melThreads=kirin_npu::isKirin9050()?4:6;
        require(mel.load_model(dir+"/encoder.gguf",dir+"/flow_matching.gguf",
            dir+"/flow_extra.gguf","cpu",melThreads,"",cfg),"load Token2Mel");
        // 4T NEON on 9035/X90; 2T on Kirin 9050 (4-AIC FP8 HiftNpu handles all convs in ~50 ms -> zero CPU clash!)
        int vocThreads=kirin_npu::isKirin9050()?2:4;
        require(model.load(dir+"/causal_hift.gguf","cpu",vocThreads),"load HiFT");
        voc=std::make_unique<omni::vocoder::BoundedVocoderRunner>(model);
        require(mel.start_stream_with_prompt_cache_gguf(dir+"/prompt_cache.gguf"),"voice cache");
        turnReady=true;
    }
    // Warm the largest steady-state graph FIRST so galloc reaches its permanent
    // high-water mark without later clearing temp_graphs, then warm opening sizes.
    void prewarm(Flow&flow,int openCodes){
        Flow::Binding binding(flow);
        std::vector<int32_t> dummy(28,0);
        F out;
        for(int k=0;k<3;k++){
            flow.reset();
            require(mel.push_tokens(dummy.data(),28,false,out),"prewarm steady");
        }
        turnReady=false;
        const int opens[]={openCodes>0?openCodes:25,22,28};
        for(int n:opens){
            require(mel.begin_turn(),"prewarm reset");
            flow.reset();
            require(mel.push_tokens(dummy.data(),n,false,out),"prewarm open");
            if(openCodes>0&&n==openCodes){
                flow.reset();
                require(mel.push_tokens(dummy.data(),n,false,out),"prewarm open2");
            }
        }
        require(mel.begin_turn(),"prewarm final reset");
        turnReady=true;
    }
    // Pre-pack all CausalHiFT ResBlocks & DirectConvs (including steady-state ups.2) during init
    // so Turn-1 TTFA never pays ~480-500 ms of lazy FP8/FP16 weight packing!
    void prewarmVoc(Flow&vocFlow){
        if(!voc||!vocFlow.hiftNpu||!vocFlow.hiftNpu->ready)return;
        Flow::Binding binding(vocFlow);
        voc->reset();
        F dummyMel(50*80,0.f),dummyPcm;
        vocFlow.reset();
        (void)voc->stream(dummyMel,false,dummyPcm);
        (void)voc->stream(dummyMel,false,dummyPcm);
        voc->reset();
        vocFlow.reset();
    }
    template<class Publish>void feed(Flow&flow,const std::vector<int32_t>&codes,int index,unsigned generation,
                                   bool begin,bool end,Publish publish){
        if(begin){
            if(!turnReady)require(mel.begin_turn(),"reset mel cache");
            turnReady=false;pending.clear();first=true;
        }
        pending.insert(pending.end(),codes.begin(),codes.end());
        auto send=[&](int n,bool final){
            MelWindow block{{},index,generation,first,final};
            flow.reset();
            require(mel.push_tokens(n?pending.data():nullptr,n,final,block.mel),"mel window");
            if(flow.error)std::rethrow_exception(flow.error);
            publish(std::move(block));first=false;
        };
        // Retry an initially short packet without reinitializing the turn
        // or discarding its codes. The normal three-code lookahead stays.
        while(pending.size()>=((first&&!end)||begin?10:28)){
            int n=std::min<int>(28,pending.size());
            send(n,false);
            pending.erase(pending.begin(),pending.begin()+n-3);
        }
        if(end){
            send(pending.size(),true);pending.clear();
            // Eagerly reset mel turn cache right after turn ends so the next
            // turn's opening packet pays 0 ms for prompt_cache reload.
            require(mel.begin_turn(),"eager reset mel cache");
            turnReady=true;
        }
    }
    F render(Flow&flow,const MelWindow&block,bool filePadding=true){
        if(block.first)voc->reset();
        F pcm;flow.reset();
        require(voc->stream(block.mel,block.final,pcm),"HiFT stream");
        if(flow.error)std::rethrow_exception(flow.error);
        // Standalone fixtures align their waveform to the vocoder history.
        // Live output already had silence during the input/compute interval.
        if(filePadding&&block.first&&!block.final&&!pcm.empty())pcm.insert(pcm.begin(),3840,0.f);
        return pcm;
    }
};
}