#pragma once
#include "kirin_superkernels.hpp"
#include <arm_neon.h>
#include "cpu.hpp"
#include <memory>
#include <stdexcept>
#include <vector>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <chrono>
#include <algorithm>
namespace o55 {
using F=std::vector<float>;
inline double now(){return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();}
inline void require(bool ok,const char *msg){if(!ok)throw std::runtime_error(msg);}
struct File {
    FILE *f;
    explicit File(const std::string &path,const char*mode="rb"):f(fopen(path.c_str(),mode)){
        if(!f)throw std::runtime_error("open "+path);
    }
    File(const File&)=delete;
    ~File(){fclose(f);}
    void read(void*dst,size_t n){require(fread(dst,1,n,f)==n,"truncated model");}
    template<class T>std::vector<T> all(){
        fseek(f,0,SEEK_END);long len=ftell(f);rewind(f);
        require(len>0&&len%sizeof(T)==0&&len<(1L<<30),"invalid file size");
        std::vector<T> v(len/sizeof(T));read(v.data(),len);return v;
    }
};
struct Linear{
    int k=0,n=0;bool rotate=true;
    std::vector<int8_t> w;
    F scale,bias;
    void load(File &f,int K,int N){
        f.read(&k,4);f.read(&n,4);
        require(k==K&&n==N&&k*n<=4194304,"linear shape");
        w.resize(n*k);scale.resize(n);bias.resize(n);
        f.read(w.data(),w.size());f.read(scale.data(),4*n);f.read(bias.data(),4*n);
    }
};
struct Norm{
    float scale[1024],bias[1024];
    void load(File&f){f.read(scale,sizeof(scale));f.read(bias,sizeof(bias));}
    void runRow(const float*in,float*out)const{
        float32x4_t a=vdupq_n_f32(0),b=a;
        for(int j=0;j<1024;j+=4)a=vaddq_f32(a,vld1q_f32(in+j));
        float mean=vaddvq_f32(a)*(1.f/1024.f);
        float32x4_t vm=vdupq_n_f32(mean);
        for(int j=0;j<1024;j+=4){
            auto d=vsubq_f32(vld1q_f32(in+j),vm);b=vfmaq_f32(b,d,d);
        }
        float32x4_t vinv=vdupq_n_f32(1.f/std::sqrt(vaddvq_f32(b)*(1.f/1024.f)+1e-5f));
        for(int j=0;j<1024;j+=4){
            auto d=vmulq_f32(vsubq_f32(vld1q_f32(in+j),vm),vinv);
            vst1q_f32(out+j,vfmaq_f32(vld1q_f32(bias+j),d,vld1q_f32(scale+j)));
        }
    }
    void run(const float*in,float*out)const{
        for(int m=0;m<50;m++)runRow(in+m*1024,out+m*1024);
    }
    void run(Team&team,const float*in,float*out)const{
        team.run(50,8,[&](int lo,int hi){
            for(int m=lo;m<hi;m++)runRow(in+m*1024,out+m*1024);
        });
    }
};
struct Layer{
    Norm n1,n2;
    Linear qkv,out,up,down;
    void load(File &f){
        n1.load(f);qkv.load(f,1024,3072);out.load(f,1024,1024);
        n2.load(f);up.load(f,1024,4096);down.load(f,4096,1024);
    }
};
struct Profile{
    double mel=0,stage=0,quant=0,run=0,unpack=0,attn=0,proj=0,wall=0;
};
#include <mutex>
#include <condition_variable>
#include <thread>
struct Npu {
    struct Slot {
        OH_NNExecutor *ex=nullptr;
        NN_Tensor *in[6]{},*out=nullptr;
        void *addr[7]{};
        const Linear *staged=nullptr;
        std::mutex mu;
        std::condition_variable cv;
        std::thread worker;
        bool stop=false,hasJob=false,done=true,asyncReady=false;
        OH_NN_ReturnCode rc=OH_NN_SUCCESS;
        size_t jobUsed[6]{};
        size_t jobWritten=0;
        bool init(size_t dev,const std::string &omc,bool tryAsync){
            ex=kirin_npu::loadSuperKernelOmc(dev,omc);
            if(!ex)return false;
            size_t total=0;
            const size_t minimum[]={256*4096,256*4,4194304,4096*4,4096*4,64,256*4096*2};
            for(int i=0;i<=6;i++){
                auto &t=i==6?out:in[i];
                t=kirin_npu::allocSuperKernelTensor(dev,ex,i%6,i<6,total);
                size_t bytes=0;
                if(!t||OH_NNTensor_GetSize(t,&bytes)!=OH_NN_SUCCESS||bytes<minimum[i])return false;
                addr[i]=OH_NNTensor_GetDataBuffer(t);
                if(!addr[i])return false;
            }
            if(tryAsync){
                asyncReady=true;
                worker=std::thread([this]{
                    kirin_npu::pinThreadToKirinComputeCores();
                    for(;;){
                        size_t u[6],w=0;
                        {
                            std::unique_lock<std::mutex> g(mu);
                            cv.wait(g,[&]{return stop||hasJob;});
                            if(stop)return;
                            memcpy(u,jobUsed,sizeof(u));
                            w=jobWritten;
                            hasJob=false;
                        }
                        OH_NN_ReturnCode st=kirin_npu::kirinNpuRunSync(ex,in,6,&out,1,0,u,&w);
                        {
                            std::lock_guard<std::mutex> g(mu);
                            rc=st;done=true;
                        }
                        cv.notify_one();
                    }
                });
            }
            return true;
        }
        ~Slot(){
            if(worker.joinable()){
                {std::lock_guard<std::mutex> g(mu);stop=true;}
                cv.notify_all();
                worker.join();
            }
            for(auto &t:in)if(t)OH_NNTensor_Destroy(&t);
            if(out)OH_NNTensor_Destroy(&out);
            if(ex)OH_NNExecutor_Destroy(&ex);
        }
        void submitAsync(const size_t used[6],size_t outBytes){
            {
                std::lock_guard<std::mutex> g(mu);
                memcpy(jobUsed,used,sizeof(jobUsed));
                jobWritten=outBytes;
                done=false;hasJob=true;rc=OH_NN_SUCCESS;
            }
            cv.notify_one();
        }
        void waitDone(){
            {std::unique_lock<std::mutex> g(mu);cv.wait(g,[&]{return done;});}
            require(rc==OH_NN_SUCCESS,"NPU async execution");
        }
    };
    Slot slots[2];
    int curSlot=0;
    bool dualSlot=false;
    Team team{kirin_npu::isKirinX90()?8:7};
    Profile p;
    bool parallelStage=false;
    Npu()=default;
    Npu(const Npu&)=delete;
    void init(const std::string&omc){
        const size_t *ds=nullptr;uint32_t cnt=0;
        require(OH_NNDevice_GetAllDevicesID(&ds,&cnt)==OH_NN_SUCCESS&&cnt,"no NNRT");
        require(slots[0].init(ds[0],omc,true),"load audio.omc");
        dualSlot=slots[0].asyncReady&&slots[1].init(ds[0],omc,true)&&slots[1].asyncReady;
    }
    void stageWeights(Slot &s,const Linear &l){
        if(s.staged==&l)return;
        if(parallelStage&&l.w.size()>=524288){
            constexpr size_t tile=256*1024;
            const int copies=int((l.w.size()+tile-1)/tile);
            team.run(copies,1,[&](int job,int){
                size_t off=tile*job;
                kirin_npu::memcpyNtArm64((uint8_t*)s.addr[2]+off,l.w.data()+off,
                    std::min(tile,l.w.size()-off));
            });
        }else{
            kirin_npu::memcpyNtArm64(s.addr[2],l.w.data(),l.w.size());
        }
        memcpy(s.addr[3],l.scale.data(),4*l.n);
        memcpy(s.addr[4],l.bias.data(),4*l.n);
        s.staged=&l;
    }
    void linear(const Linear &l,const float *x,float*y,int rows,bool gelu=false,bool add=false,const Linear *nextW=nullptr){
        require(rows>=1&&rows<=256,"audio rows");
        Slot &s=slots[curSlot];
        auto t=now();
        const bool needW=(s.staged!=&l);
        const bool share=needW&&parallelStage&&l.w.size()>=524288;
        if(needW&&!share){
            kirin_npu::memcpyNtArm64(s.addr[2],l.w.data(),l.w.size());
            memcpy(s.addr[3],l.scale.data(),4*l.n);
            memcpy(s.addr[4],l.bias.data(),4*l.n);
            s.staged=&l;
        }else if(needW){
            memcpy(s.addr[3],l.scale.data(),4*l.n);
            memcpy(s.addr[4],l.bias.data(),4*l.n);
            s.staged=&l;
        }
        int meta[16]={rows,l.n,l.k,1,gelu?1:0,l.n};
        memcpy(s.addr[5],meta,sizeof(meta));
        p.stage+=now()-t;t=now();
        auto quantize=[&](int lo,int hi){
          alignas(64) float tmp[4096];
          for(int m=lo;m<hi;m++){
            const float *row=x+m*l.k;
            if(l.rotate&&l.k%512==0){
                memcpy(tmp,row,l.k*4);kirin_npu::fastWht512_NEON(tmp,l.k);row=tmp;
            }
            kirin_npu::quantizeVecToI8_NEON(row,(int8_t*)s.addr[0]+4096*m,((float*)s.addr[1])[m],l.k);
          }
        };
        if(share){
            // The source weight and activation are disjoint. Dispatch both in
            // one epoch. The team join fences every store before NNRT reads.
            const int count=(rows+2)/3;
            constexpr size_t tile=256*1024;
            const int copies=int((l.w.size()+tile-1)/tile);
            team.run(copies+count,1,[&](int job,int){
                if(job<copies){
                    size_t off=tile*job;
                    kirin_npu::memcpyNtArm64((uint8_t*)s.addr[2]+off,l.w.data()+off,
                        std::min(tile,l.w.size()-off));
                }else{
                    int r=(job-copies)*3;
                    quantize(r,std::min(r+3,rows));
                }
            });
        }else if(!l.rotate&&rows*l.k<=131072)quantize(0,rows);
        else team.run(rows,3,quantize);
        p.quant+=now()-t;t=now();
        // Row stride is 4096 even when the logical width is smaller.
        const size_t used[]={size_t(rows)*4096,size_t(rows)*4,l.w.size(),size_t(l.n)*4,size_t(l.n)*4,64};
        const size_t written=size_t(rows)*l.n*2;
        if(dualSlot&&nextW){
            // True RunAsync double-buffered weight pre-staging: hide next matrix's
            // 1-4 MB ION weight copy behind current NPU execution!
            s.submitAsync(used,written);
            stageWeights(slots[curSlot^1],*nextW);
            s.waitDone();
            curSlot^=1;
        }else{
            require(kirin_npu::kirinNpuRunSync(s.ex,s.in,6,&s.out,1,0,used,&written)==OH_NN_SUCCESS,"NPU execution");
        }
        p.run+=now()-t;t=now();
        auto *v=(const __fp16*)s.addr[6];
        auto unpackRange=[&](int lo,int hi){
            int s0=lo*l.n, e0=hi*l.n;
            for(int i=s0;i<e0;i+=8){
                auto h=vld1q_f16(v+i);
                auto a=vcvt_f32_f16(vget_low_f16(h)), b=vcvt_f32_f16(vget_high_f16(h));
                if(add){a=vaddq_f32(a,vld1q_f32(y+i));b=vaddq_f32(b,vld1q_f32(y+i+4));}
                vst1q_f32(y+i,a);vst1q_f32(y+i+4,b);
            }
        };
        if(rows*l.n>=65536)team.run(rows,8,unpackRange);
        else unpackRange(0,rows);
        p.unpack+=now()-t;
    }
};
}
