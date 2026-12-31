#include "flow.hpp"
#pragma once
#include "talker.hpp"
#include "synth.hpp"
namespace o55 {
inline void waveprobe(FILE*f,const std::string&dir,Encoder&e,const F&emb){
    auto voice=std::make_unique<Talker>();
    auto start=now();voice->init(dir);
    fprintf(f,"talker ready elapsed=%.1f\n",now()-start);
    // Timing fixture only. These are not hidden states from the 35B Thinker.
    // Never play these codes to a user as a generated model answer.
    auto tokens=File(dir+"/input.ids").all<int32_t>();
    require(tokens.size()>=24,"input token fixture");
    std::atomic<unsigned> generation{0};
    std::vector<int32_t> codes;
    for(int i=0;i<27;i++){
        size_t old=codes.size();auto t=now();
        voice->speak(e.npu.team,e.gpu,tokens.data()+6*(i%4),emb.data(),6,false,generation,0,[&](int id){
            codes.push_back(id);
        });
        fprintf(f,"talker=%d codes=%zu elapsed=%.3f\n",i,codes.size()-old,now()-t);
    }
    require(codes.size()>=53,"not enough audio codes");
    kirin_npu::pinThreadToKirinComputeCores();
    auto engine=std::make_unique<Synth>();
    start=now();engine->init(dir);
    fprintf(f,"vocoder ready elapsed=%.1f\n",now()-start);
    std::mutex mu;
    std::condition_variable cv;
    std::deque<MelWindow> work;
    bool closed=false;
    auto finish=[&]{std::lock_guard<std::mutex>g(mu);closed=true;cv.notify_all();};
    long samples=0;
    start=now();
    auto task=std::async(std::launch::async,[&]{
        try{
            Flow flow(engine->vocDevice);Flow::Binding binding(flow);
            for(;;){
                std::unique_lock<std::mutex>g(mu);
                cv.wait(g,[&]{return closed||!work.empty();});
                if(work.empty())break;
                auto b=std::move(work.front());work.pop_front();cv.notify_all();g.unlock();
                double t=now();auto pcm=engine->render(flow,b);
                samples+=pcm.size();
                double energy=0;for(float x:pcm)energy+=x*x;
                require(std::isfinite(energy)&&pcm.size()==24000,"vocoder output");
                fprintf(f,"window=%d pcm=%zu voc=%.3f at=%.3f rms=%.6f sr=24000\n",b.index,
                    pcm.size(),now()-t,now()-start,std::sqrt(energy/pcm.size()));
            }
        }catch(...){finish();throw;}
    });
    try{
        Flow flow(engine->melDevice);Flow::Binding binding(flow);
        for(size_t pos=0;pos+28<=codes.size();pos+=25){
            double t=now();
            std::vector<int32_t> input(codes.begin()+pos+(pos?3:0),codes.begin()+pos+28);
            engine->feed(flow,input,pos/25,0,!pos,false,[&](MelWindow b){
                fprintf(f,"flow=%u linear=%.1f pack=%.1f mel=%.1f\n",flow.count,flow.compute,flow.pack,now()-t);
                std::unique_lock<std::mutex>g(mu);
                cv.wait(g,[&]{return closed||work.empty();});
                require(!closed,"vocoder stopped");
                work.push_back(std::move(b));cv.notify_all();
            });
        }
    }catch(...){finish();task.get();throw;}
    finish();task.get();
    double wall=now()-start;
    fprintf(f,"t2w_wall=%.3f samples=%ld rtf=%.5f\n",wall,samples,wall*24/samples);
}
}
