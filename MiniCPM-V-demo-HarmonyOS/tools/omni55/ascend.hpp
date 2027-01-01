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
#include <sys/stat.h>

// Kirin 9050 (dav-l510, 4-AIC) All-In-L1 Fused FFN SuperKernel executor (o55_ffn_s8s8_9050.omc):
//   FC1(xIn*W1 + b1) -> Act(GELU_tanh/ReLU) -> ZeroPad(activeN1) -> On-Chip WHT-128/512
//   -> Per-Row INT8 NZ Quant (100% L1-resident, ZERO intermediate DDR!) -> FC2(h*W2 + b2) -> yOut FP16.
// Reusable by BOTH Whisper Audio Encoder (1024->4096->1024 GELU WHT-512, 1024->2048->2048 ReLU WHT-512)
// and ViT Vision Encoder (1152->4352(4304)->1152 GELU WHT-128).
struct FfnNpu {
    static constexpr int kMCap = 256;
    static constexpr int kXRows = 256;
    static constexpr int kK1Max = 1152;
    static constexpr int kN1Max = 4352;
    static constexpr int kN2Max = 2048;
    static constexpr size_t kWCap = 5013504u; // 1152 * 4352
    static constexpr size_t kWsBytes = 614400u; // 600 KiB SLC-resident workspace

    OH_NNExecutor *ex = nullptr;
    NN_Tensor *in[9]{};
    NN_Tensor *out[2]{};
    void *addr[11]{};
    const void *stagedW1 = nullptr;
    const void *stagedW2 = nullptr;
    bool ready = false;
    size_t ionBytes = 0;
    int32_t epoch = 1;

    std::mutex mu;
    std::condition_variable cv;
    std::thread worker;
    bool stop = false, hasJob = false, done = true, asyncReady = false;
    OH_NN_ReturnCode rc = OH_NN_SUCCESS;
    size_t jobUsed[9]{};
    size_t jobWritten[2]{};
    uint32_t jobSkipMask = 0u;

    int32_t nextEpoch() {
        int32_t e = epoch;
        epoch += 4;
        return e;
    }

    bool init(size_t dev, const std::string &omcPath, size_t &totalIon, bool tryAsync = true) {
        struct stat st{};
        if (omcPath.empty() || stat(omcPath.c_str(), &st) != 0 || st.st_size < 1024) return false;
        ex = kirin_npu::loadSuperKernelOmc(dev, omcPath);
        if (!ex) return false;
        const size_t minB[11] = {
            size_t(kXRows) * kK1Max,    // 0: xIn  [256, 1152] int8
            size_t(kMCap) * 4u,         // 1: xSc  [256] fp32
            kWCap,                      // 2: w1I8 [5013504] int8
            size_t(kN1Max) * 4u,        // 3: d1F  [4352] fp32
            size_t(kN1Max) * 4u,        // 4: b1F  [4352] fp32
            kWCap,                      // 5: w2I8 [5013504] int8
            size_t(kN2Max) * 4u,        // 6: d2F  [2048] fp32
            size_t(kN2Max) * 4u,        // 7: b2F  [2048] fp32
            64u,                        // 8: meta [16] int32
            size_t(kMCap) * kN2Max * 2u,// 9: yOut [256, 2048] fp16
            kWsBytes                    // 10: ws  [614400] int8 (zeroed once)
        };
        size_t myIon = 0;
        for (int i = 0; i < 11; ++i) {
            NN_Tensor *&t = (i >= 9) ? out[i - 9] : in[i];
            t = kirin_npu::allocSuperKernelTensor(dev, ex, i < 9 ? i : (i - 9), i < 9, myIon);
            size_t sz = 0;
            if (!t || OH_NNTensor_GetSize(t, &sz) != OH_NN_SUCCESS || sz < minB[i]) {
                cleanup();
                return false;
            }
            addr[i] = OH_NNTensor_GetDataBuffer(t);
            if (!addr[i]) {
                cleanup();
                return false;
            }
        }
        memset(addr[10], 0, kWsBytes);
        epoch = 1;
        ionBytes = myIon;
        totalIon += myIon;
        if (tryAsync) {
            asyncReady = true;
            worker = std::thread([this] {
                kirin_npu::pinThreadToKirinComputeCores();
                for (;;) {
                    size_t u[9], w[2] = {0, 0};
                    uint32_t sm = 0u;
                    {
                        std::unique_lock<std::mutex> g(mu);
                        cv.wait(g, [&] { return stop || hasJob; });
                        if (stop) return;
                        memcpy(u, jobUsed, sizeof(u));
                        w[0] = jobWritten[0]; w[1] = jobWritten[1];
                        sm = jobSkipMask;
                        hasJob = false;
                    }
                    OH_NN_ReturnCode stCode = kirin_npu::kirinNpuRunSync(ex, in, 9, out, 2, sm, u, w);
                    {
                        std::lock_guard<std::mutex> g(mu);
                        rc = stCode;
                        done = true;
                    }
                    cv.notify_one();
                }
            });
        }
        ready = true;
        return true;
    }

    void cleanup() {
        ready = false;
        if (worker.joinable()) {
            { std::lock_guard<std::mutex> g(mu); stop = true; }
            cv.notify_all();
            worker.join();
        }
        for (auto &t : in) if (t) OH_NNTensor_Destroy(&t);
        for (auto &t : out) if (t) OH_NNTensor_Destroy(&t);
        if (ex) OH_NNExecutor_Destroy(&ex);
        stagedW1 = nullptr;
        stagedW2 = nullptr;
    }
    ~FfnNpu() { cleanup(); }

    void stageWeights(Team &team,
                      const int8_t *w1, const float *d1, const float *b1, int K1, int N1,
                      const int8_t *w2, const float *d2, const float *b2, int N2,
                      bool parallel = true) {
        if (stagedW1 == w1 && stagedW2 == w2) return;
        const size_t sz1 = size_t(K1) * size_t(N1);
        const size_t sz2 = size_t(N1) * size_t(N2);
        const bool parClean = kirin_npu::kirinNeedsManualDmaSync() && kirin_npu::kirinX90HasEl0Dc();
        if (parallel && (sz1 + sz2) >= 524288u) {
            constexpr size_t kTile = 256u * 1024u;
            const int c1 = int((sz1 + kTile - 1u) / kTile);
            const int c2 = int((sz2 + kTile - 1u) / kTile);
            team.run(c1 + c2, 1, [&](int job, int) {
                if (job < c1) {
                    size_t off = size_t(job) * kTile;
                    size_t len = std::min(kTile, sz1 - off);
                    uint8_t *dst = static_cast<uint8_t *>(addr[2]) + off;
                    kirin_npu::memcpyNtArm64(dst, reinterpret_cast<const uint8_t *>(w1) + off, len);
                    if (parClean) kirin_npu::kirinX90CleanRange(dst, len);
                } else {
                    size_t off = size_t(job - c1) * kTile;
                    size_t len = std::min(kTile, sz2 - off);
                    uint8_t *dst = static_cast<uint8_t *>(addr[5]) + off;
                    kirin_npu::memcpyNtArm64(dst, reinterpret_cast<const uint8_t *>(w2) + off, len);
                    if (parClean) kirin_npu::kirinX90CleanRange(dst, len);
                }
            });
        } else {
            kirin_npu::memcpyNtArm64(addr[2], w1, sz1);
            kirin_npu::memcpyNtArm64(addr[5], w2, sz2);
            if (parClean) {
                kirin_npu::kirinX90CleanRange(addr[2], sz1);
                kirin_npu::kirinX90CleanRange(addr[5], sz2);
            }
        }
        memcpy(addr[3], d1, size_t(N1) * 4u);
        memcpy(addr[4], b1, size_t(N1) * 4u);
        memcpy(addr[6], d2, size_t(N2) * 4u);
        memcpy(addr[7], b2, size_t(N2) * 4u);
        if (parClean) {
            kirin_npu::kirinX90CleanRange(addr[3], size_t(N1) * 4u);
            kirin_npu::kirinX90CleanRange(addr[4], size_t(N1) * 4u);
            kirin_npu::kirinX90CleanRange(addr[6], size_t(N2) * 4u);
            kirin_npu::kirinX90CleanRange(addr[7], size_t(N2) * 4u);
        }
        stagedW1 = w1;
        stagedW2 = w2;
    }

    void submitAsync(const size_t used[9], size_t outBytes, uint32_t skipMask = 0u) {
        {
            std::lock_guard<std::mutex> g(mu);
            memcpy(jobUsed, used, sizeof(jobUsed));
            jobWritten[0] = outBytes;
            jobWritten[1] = 0u;
            jobSkipMask = skipMask;
            done = false;
            hasJob = true;
            rc = OH_NN_SUCCESS;
        }
        cv.notify_one();
    }

    void waitDone() {
        { std::unique_lock<std::mutex> g(mu); cv.wait(g, [&] { return done; }); }
        require(rc == OH_NN_SUCCESS, "FfnNpu async execution");
    }

    void runSync(const size_t used[9], size_t outBytes, uint32_t skipMask = 0u) {
        size_t w[2] = {outBytes, 0u};
        require(kirin_npu::kirinNpuRunSync(ex, in, 9, out, 2, skipMask, used, w) == OH_NN_SUCCESS,
                "FfnNpu sync execution");
    }
};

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
        uint32_t jobSkipMask=0u;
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
                        uint32_t sm=0u;
                        {
                            std::unique_lock<std::mutex> g(mu);
                            cv.wait(g,[&]{return stop||hasJob;});
                            if(stop)return;
                            memcpy(u,jobUsed,sizeof(u));
                            w=jobWritten;
                            sm=jobSkipMask;
                            hasJob=false;
                        }
                        OH_NN_ReturnCode st=kirin_npu::kirinNpuRunSync(ex,in,6,&out,1,sm,u,&w);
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
        void release(){
            if(worker.joinable()){
                {std::lock_guard<std::mutex> g(mu);stop=true;}
                cv.notify_all();
                worker.join();
            }
            for(auto &t:in)if(t){OH_NNTensor_Destroy(&t);t=nullptr;}
            if(out){OH_NNTensor_Destroy(&out);out=nullptr;}
            if(ex){OH_NNExecutor_Destroy(&ex);ex=nullptr;}
            for(auto &a:addr)a=nullptr;
            staged=nullptr;asyncReady=false;stop=false;hasJob=false;done=true;
        }
        ~Slot(){ release(); }
        void submitAsync(const size_t used[6],size_t outBytes,uint32_t skipMask=0u){
            {
                std::lock_guard<std::mutex> g(mu);
                memcpy(jobUsed,used,sizeof(jobUsed));
                jobWritten=outBytes;
                jobSkipMask=skipMask;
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
    FfnNpu ffn;
    int curSlot=0;
    bool dualSlot=false;
    Team team{kirin_npu::isKirinX90()?8:(kirin_npu::isKirin9050()?6:7), !kirin_npu::isKirin9050(), true};
    Profile p;
    bool parallelStage=false;
    Npu()=default;
    Npu(const Npu&)=delete;
    void init(const std::string&omc,const std::string&ffnOmc=""){
        const size_t *ds=nullptr;uint32_t cnt=0;
        require(OH_NNDevice_GetAllDevicesID(&ds,&cnt)==OH_NN_SUCCESS&&cnt,"no NNRT");
        require(slots[0].init(ds[0],omc,true),"load audio.omc");
        dualSlot=slots[0].asyncReady&&slots[1].init(ds[0],omc,true)&&slots[1].asyncReady;
        if(!ffnOmc.empty()){
            size_t ffnIon=0;
            (void)ffn.init(ds[0],ffnOmc,ffnIon,true);
        }
    }
    void releaseSlot1(){
        if(dualSlot){
            slots[1].release();
            dualSlot=false;
            curSlot=0;
        }
    }
    void stageWeights(Slot &s,const Linear &l){
        if(s.staged==&l)return;
        const bool parClean=kirin_npu::kirinNeedsManualDmaSync()&&kirin_npu::kirinX90HasEl0Dc();
        if(parallelStage&&l.w.size()>=524288){
            constexpr size_t tile=256*1024;
            const int copies=int((l.w.size()+tile-1)/tile);
            team.run(copies,1,[&](int job,int){
                size_t off=tile*job;
                size_t len=std::min(tile,l.w.size()-off);
                uint8_t *dst=(uint8_t*)s.addr[2]+off;
                kirin_npu::memcpyNtArm64(dst,l.w.data()+off,len);
                if(parClean)kirin_npu::kirinX90CleanRange(dst,len);
            });
        }else{
            kirin_npu::memcpyNtArm64(s.addr[2],l.w.data(),l.w.size());
            if(parClean)kirin_npu::kirinX90CleanRange(s.addr[2],l.w.size());
        }
        memcpy(s.addr[3],l.scale.data(),4*l.n);
        memcpy(s.addr[4],l.bias.data(),4*l.n);
        if(parClean){
            kirin_npu::kirinX90CleanRange(s.addr[3],size_t(l.n)*4);
            kirin_npu::kirinX90CleanRange(s.addr[4],size_t(l.n)*4);
        }
        s.staged=&l;
    }
    void linear(const Linear &l,const float *x,float*y,int rows,bool gelu=false,bool add=false,const Linear *nextW=nullptr,const Linear *ffnW1=nullptr,const Linear *ffnW2=nullptr){
        require(rows>=1&&rows<=256,"audio rows");
        Slot &s=slots[curSlot];
        auto t=now();
        const bool parClean=kirin_npu::kirinNeedsManualDmaSync()&&kirin_npu::kirinX90HasEl0Dc();
        const bool needW=(s.staged!=&l);
        const bool share=needW&&parallelStage&&l.w.size()>=524288;
        if(needW&&!share){
            kirin_npu::memcpyNtArm64(s.addr[2],l.w.data(),l.w.size());
            memcpy(s.addr[3],l.scale.data(),4*l.n);
            memcpy(s.addr[4],l.bias.data(),4*l.n);
            if(parClean){
                kirin_npu::kirinX90CleanRange(s.addr[2],l.w.size());
                kirin_npu::kirinX90CleanRange(s.addr[3],size_t(l.n)*4);
                kirin_npu::kirinX90CleanRange(s.addr[4],size_t(l.n)*4);
            }
            s.staged=&l;
        }else if(needW){
            memcpy(s.addr[3],l.scale.data(),4*l.n);
            memcpy(s.addr[4],l.bias.data(),4*l.n);
            if(parClean){
                kirin_npu::kirinX90CleanRange(s.addr[3],size_t(l.n)*4);
                kirin_npu::kirinX90CleanRange(s.addr[4],size_t(l.n)*4);
            }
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
                    size_t len=std::min(tile,l.w.size()-off);
                    uint8_t *dst=(uint8_t*)s.addr[2]+off;
                    kirin_npu::memcpyNtArm64(dst,l.w.data()+off,len);
                    if(parClean)kirin_npu::kirinX90CleanRange(dst,len);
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
        // On X90, weights/scales/bias (inputs 2,3,4) were already cleaned in parallel during staging.
        const uint32_t skipMask=parClean?((1u<<2)|(1u<<3)|(1u<<4)):0u;
        if(ffnW1&&ffnW2&&ffn.ready&&s.asyncReady){
            // Overlap next FFN's 8MB (FC1+FC2) weight staging behind current NPU execution!
            s.submitAsync(used,written,skipMask);
            ffn.stageWeights(team,ffnW1->w.data(),ffnW1->scale.data(),ffnW1->bias.data(),ffnW1->k,ffnW1->n,
                             ffnW2->w.data(),ffnW2->scale.data(),ffnW2->bias.data(),ffnW2->n,true);
            s.waitDone();
        }else if(dualSlot&&nextW){
            // True RunAsync double-buffered weight pre-staging: hide next matrix's
            // 1-4 MB ION weight copy behind current NPU execution!
            s.submitAsync(used,written,skipMask);
            stageWeights(slots[curSlot^1],*nextW);
            s.waitDone();
            curSlot^=1;
        }else{
            require(kirin_npu::kirinNpuRunSync(s.ex,s.in,6,&s.out,1,skipMask,used,&written)==OH_NN_SUCCESS,"NPU execution");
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
    void fusedFfn(const Linear &w1,const Linear &w2,const float *x,float *y,int rows,
                  int actMode,bool add=false,const Linear *nextW=nullptr){
        require(ffn.ready&&rows>=1&&rows<=FfnNpu::kMCap&&w1.k<=FfnNpu::kK1Max&&w1.n==w2.k&&w1.n<=FfnNpu::kN1Max&&w2.n<=FfnNpu::kN2Max,"ffn shape");
        auto t=now();
        ffn.stageWeights(team,w1.w.data(),w1.scale.data(),w1.bias.data(),w1.k,w1.n,
                         w2.w.data(),w2.scale.data(),w2.bias.data(),w2.n,true);
        int32_t meta[16]{};
        meta[0]=rows; meta[1]=w1.k; meta[2]=w1.n; meta[3]=w2.n;
        meta[4]=w1.n; meta[5]=actMode; meta[6]=512; meta[7]=w2.n;
        meta[8]=ffn.nextEpoch();
        memcpy(ffn.addr[8],meta,sizeof(meta));
        p.stage+=now()-t;t=now();
        team.run(rows,3,[&](int lo,int hi){
            alignas(64) float tmp[FfnNpu::kK1Max];
            auto *xDst=static_cast<int8_t*>(ffn.addr[0]);
            auto *scDst=static_cast<float*>(ffn.addr[1]);
            for(int m=lo;m<hi;m++){
                const float *row=x+size_t(m)*w1.k;
                if(w1.rotate&&w1.k%512==0){
                    memcpy(tmp,row,size_t(w1.k)*4);
                    kirin_npu::fastWht512_NEON(tmp,w1.k);
                    row=tmp;
                }
                kirin_npu::quantizeVecToI8_NEON(row,xDst+size_t(m)*FfnNpu::kK1Max,scDst[m],w1.k);
            }
        });
        p.quant+=now()-t;t=now();
        const size_t used[9]={
            size_t(std::min(FfnNpu::kXRows,((rows+31)&~31)))*FfnNpu::kK1Max,
            size_t(FfnNpu::kMCap)*4u,
            w1.w.size(), size_t(w1.n)*4u, size_t(w1.n)*4u,
            w2.w.size(), size_t(w2.n)*4u, size_t(w2.n)*4u,
            sizeof(meta)
        };
        const size_t written=size_t(rows)*size_t(w2.n)*2u;
        if(ffn.asyncReady&&nextW){
            ffn.submitAsync(used,written,0u);
            stageWeights(slots[curSlot],*nextW);
            ffn.waitDone();
        }else{
            ffn.runSync(used,written,0u);
        }
        p.run+=now()-t;t=now();
        auto *v=(const __fp16*)ffn.addr[9];
        auto unpackRange=[&](int lo,int hi){
            int s0=lo*w2.n, e0=hi*w2.n;
            for(int i=s0;i<e0;i+=8){
                auto h=vld1q_f16(v+i);
                auto a=vcvt_f32_f16(vget_low_f16(h)), b=vcvt_f32_f16(vget_high_f16(h));
                if(add){a=vaddq_f32(a,vld1q_f32(y+i));b=vaddq_f32(b,vld1q_f32(y+i+4));}
                vst1q_f32(y+i,a);vst1q_f32(y+i+4,b);
            }
        };
        if(rows*w2.n>=65536)team.run(rows,8,unpackRange);
        else unpackRange(0,rows);
        p.unpack+=now()-t;
    }
};
}
