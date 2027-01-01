#pragma once
#include "thinker.hpp"
#include "speech.hpp"
#include "vision.hpp"
#include <deque>
#include <future>
#include "live.hpp"
namespace o55 {
// One producer, one consumer. Closing also unblocks a producer if its
// consumer failed. Do not drop arbitrary PCM or language model frames.
template<class T, size_t Cap = 2>class Pipe{
    std::mutex mu;
    std::condition_variable cv;
    std::deque<T> q;
    bool closed=false;
public:
    void reopen(){
        std::lock_guard<std::mutex> g(mu);
        require(closed&&q.empty(),"unfinished stream");
        closed=false;
    }
    void close(){std::lock_guard<std::mutex>g(mu);closed=true;cv.notify_all();}
    void clear(){std::lock_guard<std::mutex>g(mu);q.clear();cv.notify_all();}
    void clearAndClose(){std::lock_guard<std::mutex>g(mu);q.clear();closed=true;cv.notify_all();}
    // A warming request must never delay inference or displace real codes.
    void hint(T t){
        std::lock_guard<std::mutex>g(mu);
        if(!closed&&q.empty()){q.push_back(std::move(t));cv.notify_one();}
    }
    void push(T t){
        std::unique_lock<std::mutex>g(mu);
        cv.wait(g,[&]{return q.size()<Cap||closed;});
        require(!closed,"pipeline closed");q.push_back(std::move(t));cv.notify_all();
    }
    bool pop(T&t){
        std::unique_lock<std::mutex>g(mu);
        cv.wait(g,[&]{return !q.empty()||closed;});
        if(q.empty())return false;
        t=std::move(q.front());q.pop_front();cv.notify_all();return true;
    }
};
struct TalkEvent{
    enum Kind{Token,Finish} kind=Token;
    int index=0;
    unsigned generation=0;
    int32_t id=0;
    bool final=false;
    F hidden;
};
struct CodeUnit{
    int index;
    unsigned generation;
    bool first,final;
    std::vector<int32_t> codes;
    bool warm=false;
    bool resetTurn=false;
};
struct Duplex{
    FILE*f;
    std::string dir;
    Encoder&enc;
    Thinker brain;
    std::unique_ptr<Talker>voice=std::make_unique<Talker>();
    // Release graphs before their callback userdata and cached weights.
    std::unique_ptr<Flow> melFlow,vocFlow;
    std::unique_ptr<HiftNpu> hiftNpu;
    std::unique_ptr<DitNpu> ditNpu;
    std::unique_ptr<DitBlock4xNpu> dit4x;
    std::unique_ptr<VisionEncoder> vision;
    // Non-spinning 4T compute team dedicated to async VisionEncoder so it never collides with Whisper!
    Team visionTeam{4,false,true};
    Synth synthesis;
    Pipe<MelWindow> windows;
    static int talkerThreads(){
        const char*e=getenv("OMNI_TALKER_THREADS");
        int def=kirin_npu::isKirin9050()?3:4;
        int n=e?atoi(e):def;
        return std::clamp(n,1,8);
    }
    static bool talkerSpin(){
        const char*e=getenv("OMNI_TALKER_POLL");
        return e&&atoi(e)!=0;
    }
    // Pin 4 non-spinning Talker threads to fast compute cores so HarmonyOS never
    // banishes Talker onto slow efficiency cores (c0..c3, 5x slower: 240ms -> 1215ms!).
    Team talkTeam{talkerThreads(),talkerSpin(),true};
    Pipe<std::pair<F,double>> inputs;
    Pipe<Reply> replies;
    Pipe<TalkEvent,64> talkEvents;
    Pipe<CodeUnit> speech;
    std::atomic<unsigned>generation{0};
    double start=0,firstPcm=-1;
    long samples=0;
    F ref;
    int pass=0;
    LiveIO *live=nullptr;
    // Count the union of the five stages, not the sum of overlapping
    // workers. Include blocked downstream pushes, exclude empty input waits.
    struct Activity{
        std::mutex mu;
        double active=0,begin=0;
        int busy=0;
        struct Span{
            Activity &a;
            explicit Span(Activity&v):a(v){
                std::lock_guard<std::mutex> g(a.mu);
                if(!a.busy++)a.begin=now();
            }
            ~Span(){
                std::lock_guard<std::mutex> g(a.mu);
                if(!--a.busy)a.active+=now()-a.begin;
            }
        };
    } activity;
    bool privateAudio=false,warmVoice=false,earlyVoice=false,fastStart=false,streamTalk=false,earlyFlush=false;
    int openCodes=0;
    Duplex(FILE*file,const std::string&root,Encoder&e):f(file),dir(root),enc(e){}
    void init(int experts){
        using namespace omni::flow;
        auto t=now();
        fprintf(f,"loading thinker experts=%d\n",experts);
        brain.init(dir,experts,f);
        if(brain.moe){
            brain.moe->verify(f);
            brain.moe->loadHotProfile(dir,f);
        }
        if(projections&&brain.dense.useW4&&kirin_npu::isKirin9050()&&!brain.dense.denseNpu){
            brain.dense.denseNpu=std::make_unique<DenseBankNpu>();
            if(!brain.dense.denseNpu->init(dir,f)){
                brain.dense.denseNpu.reset();
            }
        }
        fprintf(f,"model=%.1f\n",now()-t);
        vision=std::make_unique<VisionEncoder>();
        if(bytes(dir+"/no-vision-npu")<=0&&vision->init(dir,visionTeam,f)){
            brain.omniVision=true;
        }
        enc.npu.parallelStage=bytes(dir+"/stage-audio")>0;
        auto pcm=File(dir+"/reference.pcm").all<int16_t>();
        pcm.resize(6*16000+480);
        t=now();
        if(!brain.tryLoadDiskPrefix(f,dir,pcm)){
            ref.resize(6*20480);
            for(int i=0;i<6;i++)enc.step(pcm.data()+i*16000,pcm.size()-i*16000,ref.data()+i*20480);
            enc.past=enc.chunk=0;enc.peak=-10;
            brain.prime(ref);
            brain.savePrefix(f);
            brain.saveDiskPrefix(f,dir,pcm);
        }else{
            enc.past=enc.chunk=0;enc.peak=-10;
        }
        if(projections&&pass==0){
            require(!brain.dense.weights.empty(),"missing dense hook");
            for(auto &kv:brain.dense.weights)kv.second.checkTile();
        }
        fprintf(f,"packed_matrices=%zu\n",brain.dense.weights.size());
        if(brain.dense.denseNpu&&brain.dense.denseNpu->ready){
            if(brain.moe)brain.dense.denseNpu->packAllRegistered(brain.moe->team);
            if(brain.dense.denseNpu->activeMinRows<=1){
                for(const auto &kv:brain.dense.denseNpu->entries){
                    if(kv.second&&kv.second->bank>=0){
                        brain.dense.weights.erase(const_cast<ggml_tensor*>(kv.first));
                    }
                }
            }
            fprintf(f,"dense_npu_packed=%d fused=%d banks=%d ion=%.1fMB pack=%.1fms act=%u wht=%d gdn_d=%u cos16=%.5f cos48=%.5f cpu_dense=%zu\n",
                    brain.dense.denseNpu->packedCount,brain.dense.denseNpu->fusedGroups,
                    brain.dense.denseNpu->nBanks,brain.dense.denseNpu->ionMb,brain.dense.denseNpu->packMs,
                    brain.dense.denseNpu->activeActMode,int(brain.dense.denseNpu->activeUseWht),
                    brain.dense.denseNpu->gdnDecomp,brain.dense.denseNpu->verifyCos16,brain.dense.denseNpu->verifyCos48,
                    brain.dense.weights.size());
        }
        fprintf(f,"prime=%.1f\n",now()-t);
        t=now();
        auto head=std::async(std::launch::async,[&]{
            if(!brain.moe)return;
            if(brain.dense.useHeadQ4&&brain.moe->headTensor){
                brain.dense.headQ4.ensureAndMap(dir,brain.moe->headTensor,brain.moe->team);
            }
            if(brain.dense.useHeadQ4&&brain.dense.headQ4.mapped){
                const volatile uint8_t *base=static_cast<const volatile uint8_t*>(brain.dense.headQ4.mapped);
                for(size_t i=0;i<HeadQ4::kTotalBytes;i+=4096)(void)base[i];
                return;
            }
            if(kirin_npu::isKirinX90())return;
            if(!brain.moe->head)return;
            // Audio decisions use only eight output rows. Prefault the
            // text head while the voice models load, before random UFS IO.
            auto &m=*brain.moe;
            const volatile uint8_t *base=m.head;
            for(size_t i=0;i<m.headBytes;i+=4096)(void)base[i];
        });
        voice->init(dir);
        synthesis.init(dir);
        melFlow=std::make_unique<Flow>(synthesis.melDevice);
        vocFlow=std::make_unique<Flow>(synthesis.vocDevice);
        melFlow->cpuDit=bytes(dir+"/ditcpu")>0;
        ditNpu=std::make_unique<DitNpu>();
        dit4x=std::make_unique<DitBlock4xNpu>();
        if(kirin_npu::isKirin9050()&&bytes(dir+"/no-dit4x")<=0&&
           dit4x->initOmc(dir+"/dit-block4x.omc",f)&&dit4x->bindAndVerify(gDit4xBound,f)){
            melFlow->dit4x=dit4x.get();
        }else if(bytes(dir+"/dit-npu")>0&&ditNpu->init(dir+"/dit-mega.omc",f)){
            melFlow->ditNpu=ditNpu.get();
        }
        hiftNpu=std::make_unique<HiftNpu>();
        if(bytes(dir+"/no-hift-npu")<=0&&hiftNpu->init(dir+"/hift-resblock.omc",f)){
            vocFlow->hiftNpu=hiftNpu.get();
        }
        if(!vocFlow->hiftNpu&&bytes(dir+"/q1")>0){enc.gpu.enableHift();vocFlow->vocGpu=&enc.gpu;}
        melFlow->inlineDit=bytes(dir+"/inline-dit")>0;
        vocFlow->cpuDit=melFlow->cpuDit;
        vocFlow->inlineDit=melFlow->inlineDit;
        warmVoice=kirin_npu::isKirin9035()&&bytes(dir+"/warm-voice")>0;
        earlyVoice=warmVoice&&bytes(dir+"/voice-onset")>0;
        fastStart=bytes(dir+"/short-mel")>0;
        openCodes=fastStart?14:(bytes(dir+"/mid-mel")>0?18:0);
        streamTalk=bytes(dir+"/stream-talk")>0;
        earlyFlush=bytes(dir+"/early-flush")>0;
        double tWarm=now();
        synthesis.prewarm(*melFlow,openCodes);
        synthesis.prewarmVoc(*vocFlow);
        double warmMs=now()-tWarm;
        head.get();
        // Drop clean file-backed mmap pages of thinker.gguf for all 250 already-packed DenseW8
        // matrices and the Q6_K lm_head (now served from head-q4.bin) -> reclaims ~1.5 GB of
        // Linux page cache on 12 GB phones so HarmonyOS stops swapping our live heap to zRAM!
        {
            auto dropMmap = [](const ggml_tensor *tw) {
                if (!tw || !tw->data) return;
                const size_t nb = ggml_nbytes(tw);
                if (nb < 65536) return;
                const uintptr_t p0 = (reinterpret_cast<uintptr_t>(tw->data) + 4095u) & ~uintptr_t(4095u);
                const uintptr_t p1 = (reinterpret_cast<uintptr_t>(tw->data) + nb) & ~uintptr_t(4095u);
                if (p1 > p0) (void)madvise(reinterpret_cast<void *>(p0), size_t(p1 - p0), MADV_DONTNEED);
            };
            for (const auto &kv : brain.dense.weights) dropMmap(kv.first);
            if (brain.dense.denseNpu) {
                for (const auto &kv : brain.dense.denseNpu->entries) dropMmap(kv.first);
            }
            if (brain.dense.useHeadQ4 && brain.dense.headQ4.mapped && brain.moe && brain.moe->headTensor) {
                dropMmap(brain.moe->headTensor);
            }
        }
        fprintf(f,"voice_onset=%d short_mel=%d open_codes=%d async_down=%d stream_talk=%d talker_q4=%d talker_lut24=%d talker_t=%d talker_poll=%d dense_w4=%d head_q4=%d ar_top4=%d dual_npu=%d whisper_dual=%d dit_npu=%d hift_npu=%d gpu_hift=%d vision_npu=%d vision_cos=%.4f mel_steps=%d early_flush=%d mel_prewarm=%.1f\n",
            earlyVoice,fastStart,openCodes,brain.moe&&brain.moe->overlapDown,streamTalk,
            !voice->blocks[0].qkv.q4b.empty(),!voice->blocks[0].up.lut2b.empty(),
            talkerThreads(),int(talkerSpin()),brain.dense.useW4,brain.dense.useHeadQ4,
            brain.moe&&brain.moe->arTop4,brain.moe&&brain.moe->dualNpu,int(enc.npu.dualSlot),
            int(melFlow->dit4x!=nullptr||melFlow->ditNpu!=nullptr),int(vocFlow->hiftNpu!=nullptr),int(vocFlow->vocGpu!=nullptr),
            int(vision&&vision->ready),vision?vision->goldenCos:0.0,
            synthesis.melSteps,earlyFlush,warmMs);
        fprintf(f,"synth_init=%.1f\n",now()-t);
    }
    void ensureRef(){
        if(!ref.empty())return;
        auto pcm=File(dir+"/reference.pcm").all<int16_t>();
        pcm.resize(6*16000+480);
        ref.resize(6*20480);
        enc.past=enc.chunk=0;enc.peak=-10;
        for(int i=0;i<6;i++)enc.step(pcm.data()+i*16000,pcm.size()-i*16000,ref.data()+i*20480);
        enc.past=enc.chunk=0;enc.peak=-10;
    }
    void restartBrain(FILE*log,bool forVision){
        if(!brain.restart(log,ref,forVision)){
            ensureRef();
            brain.restart(log,ref,forVision);
        }
    }
    // Called only after all four consumers have drained and joined.
    // Reuse model weights and the hot expert cache, never KV or audio history.
    void reset(FILE*log,int index,bool forVision=false){
        f=log;pass=index;
        inputs.reopen();replies.reopen();talkEvents.reopen();speech.reopen();windows.reopen();
        generation=0;voice->past=0;firstPcm=-1;samples=0;
        enc.past=enc.chunk=0;enc.peak=-10;
        auto t=now();restartBrain(f,forVision);
        if(brain.dense.useHeadQ4)brain.dense.headQ4.adviseWillNeedAsync(0.0);
        fprintf(f,"packed_matrices=%zu\n",brain.dense.weights.size());
        if(brain.dense.denseNpu&&brain.dense.denseNpu->ready){
            if(brain.moe)brain.dense.denseNpu->packAllRegistered(brain.moe->team);
            if(brain.dense.denseNpu->activeMinRows<=1){
                for(const auto &kv:brain.dense.denseNpu->entries){
                    if(kv.second&&kv.second->bank>=0){
                        brain.dense.weights.erase(const_cast<ggml_tensor*>(kv.first));
                    }
                }
            }
            fprintf(f,"dense_npu_packed=%d fused=%d banks=%d ion=%.1fMB pack=%.1fms act=%u wht=%d gdn_d=%u cos16=%.5f cos48=%.5f cpu_dense=%zu\n",
                    brain.dense.denseNpu->packedCount,brain.dense.denseNpu->fusedGroups,
                    brain.dense.denseNpu->nBanks,brain.dense.denseNpu->ionMb,brain.dense.denseNpu->packMs,
                    brain.dense.denseNpu->activeActMode,int(brain.dense.denseNpu->activeUseWht),
                    brain.dense.denseNpu->gdnDecomp,brain.dense.denseNpu->verifyCos16,brain.dense.denseNpu->verifyCos48,
                    brain.dense.weights.size());
        }
        fprintf(f,"prime=%.1f\n",now()-t);
    }
    void talk(){
        if(streamTalk){
            TalkEvent ev;
            bool fresh=true,unitOpen=false;
            unsigned last=0;
            while(talkEvents.pop(ev)){
                Activity::Span span(activity);
                if(ev.generation!=generation.load()){unitOpen=false;voice->past=0;continue;}
                if(ev.generation!=last){fresh=true;unitOpen=false;voice->past=0;last=ev.generation;}
                if(ev.kind==TalkEvent::Token){
                    if(!unitOpen){
                        if(voice->past+48>4096){voice->past=0;fresh=true;}
                        if(fresh)voice->rng.seed(42);
                        unitOpen=true;
                    }
                    voice->feedToken(talkTeam,enc,ev.id,ev.hidden.data());
                }else{
                    if(!unitOpen){
                        if(voice->past+48>4096){voice->past=0;fresh=true;}
                        if(fresh)voice->rng.seed(42);
                        unitOpen=true;
                    }
                    auto t=now();
                    size_t sent=0;
                    CodeUnit c{ev.index,ev.generation,fresh,ev.final,{}};
                    voice->finishUnit(talkTeam,fresh,ev.final,generation,ev.generation,[&](int id){
                        c.codes.push_back(id);
                        if(openCodes>0&&fresh&&!ev.final&&int(c.codes.size())==openCodes&&!sent){
                            sent=c.codes.size();
                            speech.push({ev.index,ev.generation,true,false,std::move(c.codes)});
                            c.first=false;c.codes.clear();
                        }else if(!fresh&&c.codes.size()==3&&!sent){
                            speech.push({ev.index,ev.generation,false,false,std::move(c.codes)});
                            c.codes.clear();sent=3;
                        }
                    });
                    unitOpen=false;
                    if(generation.load()!=ev.generation)continue;
                    fprintf(f,"talk=%d codes=%zu ms=%.2f\n",ev.index,c.codes.size()+sent,now()-t);
                    speech.push(std::move(c));fresh=ev.final;
                }
            }
            return;
        }
        Reply r;
        bool fresh=true;
        unsigned last=0;
        while(replies.pop(r)){
            Activity::Span span(activity);
            if(r.generation!=generation.load())continue;
            if(r.generation!=last){fresh=true;voice->past=0;last=r.generation;}
            auto t=now();
            size_t sent=0;
            CodeUnit c{r.index,r.generation,fresh,r.final,{}};
            voice->speak(talkTeam,enc,r.ids.data(),r.hidden.data(),r.ids.size(),r.final,
                         generation,r.generation,[&](int id){
                c.codes.push_back(id);
                // The first three codes complete the previous 25-code window.
                // Let the vocoder run while the remaining 22 are generated.
                if(openCodes>0&&fresh&&!r.final&&int(c.codes.size())==openCodes&&!sent){
                    // Preserve the normal three-code acoustic lookahead.
                    sent=c.codes.size();
                    speech.push({r.index,r.generation,true,false,std::move(c.codes)});
                    c.first=false;c.codes.clear();
                }else if(!fresh&&c.codes.size()==3&&!sent){
                    speech.push({r.index,r.generation,false,false,std::move(c.codes)});
                    c.codes.clear();sent=3;
                }
            });
            if(generation.load()!=r.generation)continue;
            fprintf(f,"talk=%d codes=%zu ms=%.2f\n",r.index,c.codes.size()+sent,now()-t);
            speech.push(std::move(c));fresh=r.final;
        }
    }
    void acoustics(){
        Flow&flow=*melFlow;Flow::Binding binding(flow);
        CodeUnit c;
        while(speech.pop(c)){
            Activity::Span span(activity);
            if(generation.load()!=c.generation)continue;
            double t=now();
            if(c.warm){
                // The acoustic thread owns this cache. Revisit at most one
                // byte per page while Thinker generates its first text unit.
                // The Talker matrices are immutable after initialization.
                size_t bytesRead=0;
                auto touch=[&](const std::vector<int8_t>&w){
                    auto ptr=static_cast<const volatile int8_t*>(w.data());
                    for(size_t i=0;i<w.size();i+=4096)(void)ptr[i];
                    bytesRead+=w.size();
                };
                for(const auto &l:voice->blocks){
                    bytesRead+=l.qkv.touch()+l.out.touch()+l.up.touch()+l.down.touch();
                }
                for(const auto &item:flow.weights){
                    if(generation.load()!=c.generation||now()-t>600)break;
                    touch(item.second.w);
                }
                fprintf(f,"voice_warm=%d mib=%.1f ms=%.2f\n",c.index,bytesRead/1048576.,now()-t);
                continue;
            }
            synthesis.feed(flow,c.codes,c.index,c.generation,c.first,c.final,[&](MelWindow b){
                double tnow=now();
                fprintf(f,"mel=%d frames=%zu ms=%.2f cpu_dit=%d npu=%u inline=%u dit=%.1f attn=%.1f\n",
                        b.index,b.mel.size()/80,tnow-t,flow.cpuCalls,flow.count,flow.inlineCalls,
                        flow.ditMs,flow.attnMs);
                t=tnow;
                if(generation.load()==b.generation)windows.push(std::move(b));
            });
        }
    }
    void synth(){
        Flow&flow=*vocFlow;Flow::Binding binding(flow);
        MelWindow c;
        std::unique_ptr<File> fp;
        if(!privateAudio)fp=std::make_unique<File>(dir+(pass?"/output-"+std::to_string(pass)+".f32":"/output.f32"),"wb");
        while(windows.pop(c)){
            Activity::Span span(activity);
            if(generation.load()!=c.generation)continue;
            auto t=now();
            auto pcm=synthesis.render(flow,c,!privateAudio);
            if(generation.load()!=c.generation)continue;
            if(live&&c.first)live->wantOnset=true;
            double energy=0;for(float x:pcm)energy+=x*x;
            require(std::isfinite(energy),"non-finite PCM");
            if(!pcm.empty()){
                if(firstPcm<0)firstPcm=now()-start;
                samples+=pcm.size();
                if(live)live->push(pcm,c.generation);
                if(fp)require(fwrite(pcm.data(),4,pcm.size(),fp->f)==pcm.size(),"output PCM");
            }
            fprintf(f,"synth=%d samples=%zu rms=%.6f ms=%.2f at=%.2f gpu_convs=%u gpu=%.1f snake=%.1f\n",c.index,pcm.size(),
                std::sqrt(energy/std::max<size_t>(1,pcm.size())),now()-t,now()-start,flow.gpuConvs,flow.gpuMs,flow.snakeMs);
        }
    }
    void run(const std::vector<int16_t>&pcm,int count){
        require(count>0&&count<=LiveIO::seconds&&pcm.size()>=count*16000+480,"input samples");
        auto close=[&]{inputs.close();replies.close();talkEvents.close();speech.close();windows.close();};
        auto worker=[&](auto fn){
            return std::async(std::launch::async,[&,fn]{
                try{kirin_npu::pinThreadToKirinComputeCores();fn();}
                catch(const std::exception&e){fprintf(f,"pipeline error %s\n",e.what());close();throw;}
            });
        };
        activity.active=0;
        start=live?live->t0:now();
        auto voc=worker([&]{synth();});
        auto acoustic=worker([&]{acoustics();windows.close();});
        auto talker=worker([&]{talk();speech.close();});
        auto listen=worker([&]{
            bool heardSpeech=false;
            std::vector<int16_t> padBuf(16480);
            for(int i=0;i<count;i++){
                bool halfDone=false;
                const int16_t *chunkPtr=pcm.data()+i*16000;
                size_t chunkAvail=pcm.size()-i*16000;
                if(live){
                    if(earlyFlush&&i+1<count){
                        size_t got=live->waitForBlock(i,true,heardSpeech);
                        size_t evalN=std::min<size_t>(16000,got);
                        double e=0;int peak=0;
                        for(size_t j=0;j<evalN;j++){
                            int v=pcm[i*16000+j];
                            peak=std::max(peak,std::abs(v));e+=double(v)*v;
                        }
                        fprintf(f,"mic=%d rms=%.7f peak=%d at=%.2f early=%zu\n",i,sqrt(e/std::max<size_t>(1,evalN))/32768,peak,now()-start,got);
                        if(got<16480){
                            memcpy(padBuf.data(),pcm.data()+i*16000,got*2);
                            memset(padBuf.data()+got,0,(16480-got)*2);
                            chunkPtr=padBuf.data();chunkAvail=16480;
                        }
                    }else{
                        live->waitFor(i*16000+8480);
                        enc.featuresHalf(pcm.data()+i*16000);
                        halfDone=true;
                        live->waitFor((i+1)*16000+480);
                        double e=0;int peak=0;
                        for(int j=0;j<16000;j++){
                            int v=pcm[i*16000+j];
                            peak=std::max(peak,std::abs(v));e+=double(v)*v;
                        }
                        fprintf(f,"mic=%d rms=%.7f peak=%d at=%.2f\n",i,sqrt(e/16000)/32768,peak,now()-start);
                        if(i+1==count)live->stopMic(f);
                    }
                }
                Activity::Span span(activity);
                F emb(20480);
                enc.step(chunkPtr,chunkAvail,emb.data(),halfDone);
                const auto &pr=enc.npu.p;
                fprintf(f,"encoder=%d parallel=%d prepare=%.2f nnrt=%.2f attention=%.2f unpack=%.2f\n",
                    i,enc.npu.parallelStage,pr.stage+pr.quant,pr.run,pr.attn,pr.unpack);
                inputs.push({std::move(emb),enc.npu.p.wall});
            }
            inputs.close();
        });
        try{
            bool speaking=false;int lastWarm=-10;
            for(int i=0;i<count;i++){
                std::pair<F,double> a;
                require(inputs.pop(a),"audio input failed");
                Activity::Span span(activity);
                requested=reads=slow=directBytes=0;
                if(brain.moe)brain.moe->limited=0;
                if(brain.moe)brain.moe->p={};
                brain.times[0]={};brain.times[1]={};
                // This hint only touches resident voice weights. The model
                // still consumes every block and makes every listen decision.
                if(earlyVoice&&!speaking&&i-lastWarm>=8){
                    double power=0;
                    for(int j=0;j<16000;j++){double v=pcm[i*16000+j];power+=v*v;}
                    if(power>16000.*130*130){
                        speech.hint({i,generation.load(),false,false,{},true});
                        lastWarm=i;
                    }
                }
                const unsigned unitGen=generation.load();
                auto r=brain.step(a.first,i,speaking,[&]{
                    if(warmVoice&&(!earlyVoice||i-lastWarm>=8))
                        speech.hint({i,unitGen,false,false,{},true});
                },[&](int32_t tokId,const float*hPtr){
                    if(streamTalk)talkEvents.push({TalkEvent::Token,i,unitGen,tokId,false,F(hPtr,hPtr+2048)});
                });
                for(int j=0;j<2;j++){
                    auto &a=brain.times[j];
                    if(!a.calls)continue;
                    double wall=j?r.decode:r.prefill;
                    fprintf(f,"%s=%d calls=%lld nodes=%lld dense=%.2f gdn=%.2f attn=%.2f moe=%.2f other=%.2f head=%.2f barrier=%.2f outside=%.2f\n",
                        j?"ar":"pf",i,(long long)a.calls,(long long)a.nodes,a.mm*.001,a.gdn*.001,
                        a.attention*.001,a.moe*.001,a.other*.001,a.head*.001,a.wait*.001,
                        wall-(a.mm+a.gdn+a.attention+a.moe+a.other+a.head)*.001);
                }
                if(brain.moe){
                    auto &p=brain.moe->p;
                    require(p.groups>0&&p.waves>0,"MoE hook inactive");
                    fprintf(f,"moe=%d hits=%d unique=%d routes=%d total=%d waves=%d stage=%.2f exec=%.2f cpu=%d tail=%.2f shared=%d\n",
                        i,p.hits,p.unique,p.routes,p.total,p.waves,p.stage,p.exec,p.cpu,p.tail,p.shared);
                }
                fprintf(f,"io=%d requested_mib=%.1f direct_mib=%.1f calls=%llu slow10=%llu limited=%d\n",i,requested.load()/1048576.,directBytes.load()/1048576.,
                        (unsigned long long)reads.load(),(unsigned long long)slow.load(),brain.moe?brain.moe->limited:0);
                fprintf(f,"frame=%d audio=%.2f prefill=%.2f decode=%.2f listen=%d interrupt=%d final=%d tokens=%zu margin=%.4f deferred=%d at=%.2f text=%s\n",
                     i,a.second,r.prefill,r.decode,r.listen,r.interrupt,r.final,r.ids.size(),r.margin,r.deferred,now()-start,privateAudio?"":r.text.c_str());
                if(r.interrupt||(r.listen&&speaking)){++generation;speaking=false;}
                if(!r.listen&&!r.interrupt){
                    r.generation=unitGen;speaking=!r.final;
                    if(streamTalk)talkEvents.push({TalkEvent::Finish,i,unitGen,0,r.final,{}});
                    else replies.push(std::move(r));
                }
            }
            replies.close();talkEvents.close();listen.get();talker.get();acoustic.get();voc.get();
            double elapsed=now()-start;
            fprintf(f,"busy_ms=%.2f active_rtf=%.5f\n",activity.active,activity.active/(1000*count));
            if(live){
                live->drain(f);
                fprintf(f,"paced_ms=%.1f drain_ms=%.1f\n",elapsed,now()-start);
            }
            fprintf(f,"complete units=%d ms=%.1f first_pcm=%.1f samples=%ld input_rtf=%.4f open_turn=%d\n",
                count,elapsed,firstPcm,samples,elapsed/(1000*count),speaking);
        }catch(...){close();throw;}
    }
};
}