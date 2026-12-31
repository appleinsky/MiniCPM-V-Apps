#pragma once
#include "ascend.hpp"
#include <ohaudio/native_audiostreambuilder.h>
#include <thread>
#include <atomic>

namespace o55 {
// One session per foreground benchmark. Only PCM from callbacks enters
// the capture buffer. Never feed the peer stimulus to the encoder here.
struct LiveIO {
    static constexpr int seconds=60, rate=16000, outRate=24000;
    using Pcm=std::vector<int16_t>;
    Pcm input,output;
    std::atomic<size_t> have{0},queued{0},sent{0};
    std::atomic<bool> bad{false};
    std::atomic<unsigned>*current=nullptr;
    std::vector<unsigned> generation;
    // Playback flags are published together with output via queued.release.
    // A callback only records timestamps, never allocates or writes a file.
    std::vector<uint8_t> onset;
    bool wantOnset=false;
    double replyAt[60]{};
    size_t replies=0;
    OH_AudioCapturer* mic=nullptr;
    OH_AudioRenderer* speaker=nullptr;
    double t0=0,firstOut=-1,lastOut=-1,lastIn=0,maxGap=0,rawEnd=0;
    size_t callbacks=0,skipped=0,overlap=0;
    LiveIO()=default;
    LiveIO(const LiveIO&)=delete;
    static void check(OH_AudioStream_Result r,const char*what){
        if(r!=0)throw std::runtime_error(std::string(what)+" "+std::to_string(int(r)));
    }
    struct Config {
        OH_AudioStreamBuilder*b=nullptr;
        Config(bool record){
            check(OH_AudioStreamBuilder_Create(&b,record?AUDIOSTREAM_TYPE_CAPTURER:AUDIOSTREAM_TYPE_RENDERER),"stream");
        }
        void set(int hz){
            check(OH_AudioStreamBuilder_SetSamplingRate(b,hz),"rate");
            check(OH_AudioStreamBuilder_SetChannelCount(b,1),"mono");
            check(OH_AudioStreamBuilder_SetSampleFormat(b,AUDIOSTREAM_SAMPLE_S16LE),"s16");
            check(OH_AudioStreamBuilder_SetEncodingType(b,AUDIOSTREAM_ENCODING_TYPE_RAW),"raw");
            (void)OH_AudioStreamBuilder_SetLatencyMode(b,AUDIOSTREAM_LATENCY_MODE_FAST);
        }
        ~Config(){if(b)OH_AudioStreamBuilder_Destroy(b);}
    };
    static void capture(OH_AudioCapturer*,void*arg,void*data,int32_t bytes){
        auto &s=*(LiveIO*)arg;
        size_t pos=s.have.load(std::memory_order_relaxed);
        if(pos==s.input.size())return;
        if(!data||bytes<=0||bytes%2){s.bad=true;return;}
        auto t=now();
        if(s.callbacks++)s.maxGap=std::max(s.maxGap,t-s.lastIn);
        s.lastIn=t;
        size_t n=std::min(size_t(bytes/2),s.input.size()-pos);
        memcpy(s.input.data()+pos,data,n*2);
        if(pos+n==s.input.size())s.rawEnd=t-s.t0;
        s.have.store(pos+n,std::memory_order_release);
    }
    static OH_AudioData_Callback_Result render(OH_AudioRenderer*,void*arg,void*data,int32_t bytes){
        auto &s=*(LiveIO*)arg;
        if(!data||bytes<=0||bytes%2){s.bad=true;return AUDIO_DATA_CALLBACK_RESULT_INVALID;}
        memset(data,0,bytes);
        auto a=s.sent.load(std::memory_order_relaxed),b=s.queued.load(std::memory_order_acquire);
        if(a<b){
            unsigned g=s.current?s.current->load():0;
            int n=0;
            while(a<b&&n<bytes/2){
                if(!s.current||s.generation[a]==g){
                    if(s.current&&s.onset[a]&&s.replies<60)
                        s.replyAt[s.replies++]=now()-s.t0+1000.*n/outRate;
                    ((int16_t*)data)[n++]=s.output[a];
                }
                else ++s.skipped;
                ++a;
            }
            if(n){
                s.lastOut=now()-s.t0;
                if(s.firstOut<0)s.firstOut=s.lastOut;
                if(s.have.load()<s.input.size())s.overlap+=n;
            }
            s.sent.store(a,std::memory_order_release);
        }
        return AUDIO_DATA_CALLBACK_RESULT_VALID;
    }
    void openSpeaker(bool conversation){
        Config c(false);c.set(outRate);
        check(OH_AudioStreamBuilder_SetRendererInfo(c.b,conversation?AUDIOSTREAM_USAGE_VOICE_COMMUNICATION:AUDIOSTREAM_USAGE_MUSIC),"usage");
        check(OH_AudioStreamBuilder_SetRendererWriteDataCallback(c.b,render,this),"write callback");
        check(OH_AudioStreamBuilder_GenerateRenderer(c.b,&speaker),"renderer");
    }
    void start(std::atomic<unsigned>&token){
        input.resize(seconds*rate+480);
        output.resize((seconds+10)*outRate);
        onset.resize(output.size());generation.resize(output.size());current=&token;
        openSpeaker(true);
        Config c(true);c.set(rate);
        check(OH_AudioStreamBuilder_SetCapturerInfo(c.b,AUDIOSTREAM_SOURCE_TYPE_VOICE_COMMUNICATION),"source");
        check(OH_AudioStreamBuilder_SetCapturerReadDataCallback(c.b,capture,this),"read callback");
        check(OH_AudioStreamBuilder_GenerateCapturer(c.b,&mic),"capturer");
        t0=now();
        check(OH_AudioRenderer_Start(speaker),"start renderer");
        check(OH_AudioCapturer_Start(mic),"start mic");
    }
    void waitFor(size_t n){
        while(have.load(std::memory_order_acquire)<n){
            require(!bad&&now()-t0<seconds*1000+7000,"microphone stalled");
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    }
    // VAD-triggered sub-second early flush: if user speech finished inside this 1s
    // block and >=160ms trailing silence is observed (between 320ms..840ms), return
    // immediately so Whisper+Thinker launch 200-700ms earlier without waiting for 1.03s.
    size_t waitForBlock(int block,bool earlyFlush,bool&heardSpeech){
        const size_t base=size_t(block)*rate;
        const size_t full=base+rate+480;
        if(!earlyFlush){waitFor(full);return rate+480;}
        int quietFrames=0;
        size_t checked=base;
        while(true){
            size_t cur=have.load(std::memory_order_acquire);
            require(!bad&&now()-t0<seconds*1000+7000,"microphone stalled");
            while(checked+320<=cur&&checked+320<=full){
                double e=0;
                for(size_t j=0;j<320;++j){double v=input[checked+j];e+=v*v;}
                if(e>320.0*95.0*95.0){heardSpeech=true;quietFrames=0;}
                else if(heardSpeech){++quietFrames;}
                checked+=320;
            }
            if(cur>=full)return rate+480;
            if(heardSpeech&&quietFrames>=8&&checked>=base+2560&&checked<=base+13440){
                heardSpeech=false;
                return checked-base;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    }
    void push(const F&pcm,unsigned g){
        auto offset=queued.load();
        require(offset+pcm.size()<=output.size(),"audio queue limit");
        for(float value:pcm){
            output[offset]=int16_t(std::clamp(value,-1.f,1.f)*32767);
            if(wantOnset&&std::abs(int(output[offset]))>=328){
                onset[offset]=1;wantOnset=false;
            }
            generation[offset++]=g;
        }
        queued.store(offset,std::memory_order_release);
    }
    void stopMic(FILE*f){
        if(!mic)return;
        uint32_t over=0;
        auto rc=OH_AudioCapturer_GetOverflowCount(mic,&over);
        OH_AudioCapturer_Stop(mic);OH_AudioCapturer_Release(mic);mic=nullptr;
        if(f)fprintf(f,"capture=%zu callbacks=%zu end_ms=%.2f gap_ms=%.2f overflow=%d\n",have.load(),callbacks,rawEnd,maxGap,rc?-1:int(over));
    }
    void drain(FILE*f){
        auto until=now()+1000.*(queued.load()-sent.load())/outRate+5000;
        while(sent.load()!=queued.load()){
            require(!bad&&now()<until,"renderer stalled");
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(160));
        uint32_t under=0;
        auto rc=OH_AudioRenderer_GetUnderflowCount(speaker,&under);
        OH_AudioRenderer_Stop(speaker);OH_AudioRenderer_Release(speaker);speaker=nullptr;
        if(current&&have.load()==input.size()){
            // Three acoustic prompt windows in the paired-device test.
            // Only inspect the bounded input after capture has stopped.
            for(int turn=0;turn<3;turn++){
                size_t begin=turn*20*rate,end=begin+7*rate,last=0;
                for(size_t pos=begin;pos<end;pos+=320){
                    double e=0;
                    for(int i=0;i<320;i++){double x=input[pos+i];e+=x*x;}
                    if(e>320.*82*82)last=pos+320;
                }
                double tail=last?rawEnd-1000.*(input.size()-last)/rate:-1;
                fprintf(f,"prompt=%d end_est=%.2f onset_ms=%.2f replies=%zu\n",
                    turn,tail,replies==3?replyAt[turn]:-1,replies);
            }
        }
        fprintf(f,"render=%zu cancelled=%zu overlap=%zu first_ms=%.2f last_ms=%.2f underflow=%d\n",
                sent.load()-skipped,skipped,overlap,firstOut,lastOut,rc?-1:int(under));
    }
    void cue(FILE*f,const std::string&dir){
        output=File(dir+"/cue.pcm").all<int16_t>();
        require(output.size()<=seconds*outRate,"cue too long");
        openSpeaker(false);queued=output.size();t0=now();
        check(OH_AudioRenderer_Start(speaker),"start cue");
        fprintf(f,"cue_start=%zu\n",output.size());
        drain(f);
    }
    ~LiveIO(){
        stopMic(nullptr);
        if(speaker){OH_AudioRenderer_Stop(speaker);OH_AudioRenderer_Release(speaker);}
        std::fill(input.begin(),input.end(),0);
    }
};
}
