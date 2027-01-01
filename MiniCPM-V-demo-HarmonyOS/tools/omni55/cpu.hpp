#pragma once
#include "kirin_superkernels.hpp"
#include <atomic>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <vector>
#include <functional>

namespace o55 {
// Vectorized 4-wide NEON expf (~1e-7 relative error, IEEE-safe clamping).
static inline float32x4_t fastExp4(float32x4_t x){
    x=vmaxq_f32(x,vdupq_n_f32(-88.3762626647949f));
    x=vminq_f32(x,vdupq_n_f32(88.3762626647949f));
    const float32x4_t log2e=vdupq_n_f32(1.44269504088896341f);
    float32x4_t fx=vrndnq_f32(vmulq_f32(x,log2e));
    float32x4_t r=vfmsq_f32(x,fx,vdupq_n_f32(0.693359375f));
    r=vfmaq_f32(r,fx,vdupq_n_f32(2.12194440e-4f));
    float32x4_t p=vdupq_n_f32(1.9875691500e-4f);
    p=vfmaq_f32(vdupq_n_f32(1.3981999507e-3f),p,r);
    p=vfmaq_f32(vdupq_n_f32(8.3334519073e-3f),p,r);
    p=vfmaq_f32(vdupq_n_f32(4.1665795894e-2f),p,r);
    p=vfmaq_f32(vdupq_n_f32(1.6666665459e-1f),p,r);
    p=vfmaq_f32(vdupq_n_f32(5.0000001201e-1f),p,r);
    p=vfmaq_f32(vaddq_f32(r,vdupq_n_f32(1.f)),p,vmulq_f32(r,r));
    int32x4_t emm0=vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx),vdupq_n_s32(127)),23);
    return vmulq_f32(p,vreinterpretq_f32_s32(emm0));
}

// Persistent workers with configurable hybrid short-spin (spin=true) or pure
// non-spinning sleep (spin=false, poll=0) for background TTS Talker threads.
class Team {
    std::vector<std::thread> workers;
    std::mutex lock;
    std::condition_variable ready,done;
    std::atomic<unsigned> epoch{0};
    std::atomic<bool> quit{false};
    std::atomic<int> active{0};
    int limit=0,step=0,parallel=0;
    bool spinMode=true;
    std::atomic<bool> burstSpin{false};
    std::atomic<int> next{0};
    std::function<void(int,int)> fn;
    void drain(){
        for(;;){
            int i=next.fetch_add(step,std::memory_order_relaxed);
            if(i>=limit)break;
            fn(i,std::min(i+step,limit));
        }
    }
public:
    struct BurstGuard {
        Team &t;
        explicit BurstGuard(Team &team):t(team){t.burstSpin.store(true,std::memory_order_relaxed);}
        ~BurstGuard(){t.burstSpin.store(false,std::memory_order_relaxed);}
    };
    explicit Team(int n=6,bool spin=true,bool pin=true):spinMode(spin){
        for(int i=1;i<n;i++)workers.emplace_back([this,i,spin,pin](){
            if(pin)kirin_npu::pinThreadToKirinComputeCoreIdx(i);
            unsigned seen=0;
            for(;;){
                const bool doSpin=spin||burstSpin.load(std::memory_order_relaxed);
                if(doSpin){
                    const int maxSpins=spin?512:48;
                    int spins=0;
                    while(epoch.load(std::memory_order_acquire)==seen&&!quit.load(std::memory_order_relaxed)){
                        if(++spins>=maxSpins||(!spin&&!burstSpin.load(std::memory_order_relaxed))){
                            std::unique_lock<std::mutex> g(lock);
                            ready.wait(g,[&]{return quit.load(std::memory_order_relaxed)||epoch.load(std::memory_order_acquire)!=seen;});
                            break;
                        }
                        asm volatile("yield");
                    }
                }else{
                    std::unique_lock<std::mutex> g(lock);
                    ready.wait(g,[&]{return quit.load(std::memory_order_relaxed)||epoch.load(std::memory_order_acquire)!=seen;});
                }
                if(quit.load(std::memory_order_relaxed))return;
                seen=epoch.load(std::memory_order_acquire);
                if(i<parallel)drain();
                if(active.fetch_sub(1,std::memory_order_acq_rel)==1){
                    std::lock_guard<std::mutex> g(lock);
                    done.notify_one();
                }
            }
        });
    }
    ~Team(){
        {std::lock_guard<std::mutex> g(lock);quit.store(true,std::memory_order_release);}
        ready.notify_all();
        for(auto &w:workers)w.join();
    }
    template<class Work>void start(int n,int tile,Work work,int lanes=64){
        {
            std::lock_guard<std::mutex> g(lock);
            parallel=lanes;limit=n;step=tile;fn=work;
            next.store(0,std::memory_order_relaxed);
            active.store(int(workers.size()),std::memory_order_relaxed);
            epoch.fetch_add(1,std::memory_order_release);
        }
        ready.notify_all();
    }
    // Help with the weight prefix only. Leave the following CPU experts
    // running on workers while the caller submits the prepared NPU wave.
    void assistPrefix(int end){
        int j=next.load(std::memory_order_relaxed);
        while(j<end){
            if(next.compare_exchange_weak(j,j+step,std::memory_order_relaxed)){
                fn(j,std::min(j+step,limit));
                j=next.load(std::memory_order_relaxed);
            }
        }
    }
    void wait(){
        drain();
        const bool doSpin=spinMode||burstSpin.load(std::memory_order_relaxed);
        if(doSpin){
            const int maxSpins=spinMode?512:48;
            int spins=0;
            while(active.load(std::memory_order_acquire)>0){
                if(++spins>=maxSpins){
                    std::unique_lock<std::mutex> g(lock);
                    done.wait(g,[&]{return active.load(std::memory_order_acquire)==0;});
                    break;
                }
                asm volatile("yield");
            }
        }else{
            std::unique_lock<std::mutex> g(lock);
            done.wait(g,[&]{return active.load(std::memory_order_acquire)==0;});
        }
        fn={};
    }
    template<class Work>void run(int n,int tile,Work work){
        start(n,tile,work);wait();
    }
};

class CpuKV {
    // Head-major FP16 cache; native ARMv8.2 8-wide FP16 Q*K and P*V (widened to
    // FP32 every 64 steps for full precision across n<=1500) + vectorized fastExp4.
    std::vector<__fp16> data=std::vector<__fp16>(24*16*1500*128);
    static inline void softmax(float *a,int n,float mx){
        float32x4_t vmx=vdupq_n_f32(mx),vsum=vdupq_n_f32(0);
        int t=0;
        for(;t+4<=n;t+=4){
            auto e=fastExp4(vsubq_f32(vld1q_f32(a+t),vmx));
            vst1q_f32(a+t,e);vsum=vaddq_f32(vsum,e);
        }
        float sum=vaddvq_f32(vsum);
        for(;t<n;t++){a[t]=expf(a[t]-mx);sum+=a[t];}
        float inv=1.f/sum;
        float32x4_t vinv=vdupq_n_f32(inv);
        for(t=0;t+4<=n;t+=4)vst1q_f32(a+t,vmulq_f32(vld1q_f32(a+t),vinv));
        for(;t<n;t++)a[t]*=inv;
    }
public:
    void release(){ data.clear(); data.shrink_to_fit(); }
    void attend(Team&team,int layer,int past,const float *qkv,float*y){
        auto *kv=data.data()+layer*16*1500*128;
        team.run(16,1,[&](int a,int b){
            for(int h=a;h<b;h++)for(int row=0;row<50;row++){
                auto *dst=kv+(h*1500+past+row)*128;
                auto *src=qkv+row*3072+h*64+1024;
                for(int j=0;j<64;j+=8){
                    vst1q_f16(dst+j,vcombine_f16(vcvt_f16_f32(vld1q_f32(src+j)),vcvt_f16_f32(vld1q_f32(src+j+4))));
                    vst1q_f16(dst+64+j,vcombine_f16(vcvt_f16_f32(vld1q_f32(src+1024+j)),vcvt_f16_f32(vld1q_f32(src+1024+j+4))));
                }
            }
        });
        const int n=past+50;
        // 50 queries = 13 tiles of up to 4 queries per head (16 * 13 = 208 tiles)
        team.run(16*13,2,[&](int lo,int hi){
            alignas(64) float sc[4][1504];
            alignas(64) __fp16 sch[4][1504];
            for(int task=lo;task<hi;task++){
                int h=task/13,q0=4*(task%13),nq=std::min(4,50-q0);
                float16x8_t qh[4][8];
                for(int r=0;r<4;r++){
                    const float *qp=qkv+(q0+(r<nq?r:0))*3072+64*h;
                    for(int j=0;j<8;j++){
                        // Pre-scale Q by 1/sqrt(64)=0.125 so Q*K stays well within FP16 range.
                        auto a0=vmulq_n_f32(vld1q_f32(qp+j*8),0.125f);
                        auto a1=vmulq_n_f32(vld1q_f32(qp+j*8+4),0.125f);
                        qh[r][j]=vcombine_f16(vcvt_f16_f32(a0),vcvt_f16_f32(a1));
                    }
                }
                auto *base=kv+h*1500*128;
                float peak[4]={-1e30f,-1e30f,-1e30f,-1e30f};
                for(int t=0;t<n;t++){
                    if(t+4<n)__builtin_prefetch(base+(t+4)*128,0,1);
                    auto *k=base+t*128;
                    float16x8_t d0[4]{},d1[4]{};
#pragma unroll
                    for(int j=0;j<8;j+=2){
                        auto k0=vld1q_f16(k+j*8),k1=vld1q_f16(k+(j+1)*8);
#pragma unroll
                        for(int r=0;r<4;r++){
                            d0[r]=vfmaq_f16(d0[r],k0,qh[r][j]);
                            d1[r]=vfmaq_f16(d1[r],k1,qh[r][j+1]);
                        }
                    }
#pragma unroll
                    for(int r=0;r<4;r++){
                        auto sumh=vaddq_f16(d0[r],d1[r]);
                        float s=vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(sumh)),vcvt_f32_f16(vget_high_f16(sumh))));
                        sc[r][t]=s;if(s>peak[r])peak[r]=s;
                    }
                }
                for(int r=0;r<nq;r++){
                    softmax(sc[r],n,peak[r]);
                    int t=0;
                    for(;t+8<=n;t+=8)vst1q_f16(sch[r]+t,vcombine_f16(vcvt_f16_f32(vld1q_f32(sc[r]+t)),vcvt_f16_f32(vld1q_f32(sc[r]+t+4))));
                    for(;t<n;t++)sch[r][t]=__fp16(sc[r][t]);
                }
                for(int r=nq;r<4;r++)memset(sch[r],0,size_t(n)*2);
                // Native 8-wide FP16 P*V, widened to FP32 every 64 steps.
                for(int j=0;j<64;j+=32){
                    float32x4_t acc[4][8]{};
                    for(int t0=0;t0<n;t0+=64){
                        int t1=std::min(n,t0+64);
                        float16x8_t hacc[4][4]{};
                        for(int t=t0;t<t1;t++){
                            auto *p=base+128*t+64+j;
                            auto v0=vld1q_f16(p),v1=vld1q_f16(p+8),v2=vld1q_f16(p+16),v3=vld1q_f16(p+24);
#pragma unroll
                            for(int r=0;r<4;r++){
                                float16x8_t w=vdupq_n_f16(sch[r][t]);
                                hacc[r][0]=vfmaq_f16(hacc[r][0],v0,w);
                                hacc[r][1]=vfmaq_f16(hacc[r][1],v1,w);
                                hacc[r][2]=vfmaq_f16(hacc[r][2],v2,w);
                                hacc[r][3]=vfmaq_f16(hacc[r][3],v3,w);
                            }
                        }
#pragma unroll
                        for(int r=0;r<4;r++){
#pragma unroll
                            for(int u=0;u<4;u++){
                                acc[r][2*u]  =vaddq_f32(acc[r][2*u],  vcvt_f32_f16(vget_low_f16(hacc[r][u])));
                                acc[r][2*u+1]=vaddq_f32(acc[r][2*u+1],vcvt_f32_f16(vget_high_f16(hacc[r][u])));
                            }
                        }
                    }
                    for(int r=0;r<nq;r++){
                        auto *o=y+(q0+r)*1024+64*h+j;
#pragma unroll
                        for(int u=0;u<8;u++)vst1q_f32(o+4*u,acc[r][u]);
                    }
                }
            }
        });
    }
};
}
