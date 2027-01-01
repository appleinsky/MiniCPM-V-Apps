#pragma once
#include "audio.hpp"
#include <array>
#include <random>

namespace o55 {
// Single-step Talker, standard GGUF interleaved RoPE. Embedding lookup is
// file-backed so the full 248144 x 768 vocabulary does not occupy RAM.
// Contiguous 4-row x 32-K group-32 INT4 block (72 bytes, single hardware-prefetch stream).
struct Q4Block4 {
    __fp16 s[4];
    uint8_t p[4][16];
};
static_assert(sizeof(Q4Block4) == 72, "Q4Block4 size");

// Contiguous 4-row x 32-K group-32 2-bit Lloyd-Max LUT block (40 bytes, 3.2x smaller than INT8).
// Uses Qwen4's symmetric 4-level LUT {-6, -2, +2, +6} with closed-form L2-optimal per-group scale.
struct Lut2Block4 {
    __fp16 s[4];
    uint8_t p[4][8];
};
static_assert(sizeof(Lut2Block4) == 40, "Lut2Block4 size");

struct Mat {
    int n=0,k=0;
    F scale;
    std::vector<int8_t>w;
    std::vector<Q4Block4>q4b;
    std::vector<Lut2Block4>lut2b;
    void load(File&f,int rows,int cols){
        f.read(&n,4);f.read(&k,4);require(n==rows&&k==cols,"talker matrix shape");
        scale.resize(n);w.resize(size_t(n)*k);
        f.read(scale.data(),n*4);f.read(w.data(),w.size());
    }
    void initLut2(){
        require(k%32==0&&n%4==0&&!w.empty(),"talker lut2 shape");
        const int ng=k/32;
        static constexpr float kLut[4]={-6.f,-2.f,2.f,6.f};
        lut2b.resize(size_t(n/4)*ng);
        for(int i4=0;i4<n/4;i4++){
            Lut2Block4 *dst=lut2b.data()+size_t(i4)*ng;
            for(int g=0;g<ng;g++){
                for(int r=0;r<4;r++){
                    const int8_t *src=w.data()+size_t(i4*4+r)*k+g*32;
                    float sumAbs=0.f;
                    for(int t=0;t<32;t++)sumAbs+=std::fabs(float(src[t]));
                    float gs=(sumAbs>0.f)?(sumAbs/(32.f*3.2f)):0.f;
                    uint8_t idx[32]{};
                    for(int it=0;it<2&&gs>0.f;it++){
                        float num=0.f,den=0.f;
                        const float thr=4.f*gs;
                        for(int t=0;t<32;t++){
                            float v=float(src[t]);
                            uint8_t q=v<0.f?(v<-thr?0u:1u):(v>thr?3u:2u);
                            idx[t]=q;
                            num+=v*kLut[q];
                            den+=kLut[q]*kLut[q];
                        }
                        if(den>0.f)gs=num/den;
                    }
                    dst[g].s[r]=__fp16(gs*(1.f/16.f));
                    uint8_t *p=dst[g].p[r];
                    for(int t=0;t<8;t++)
                        p[t]=uint8_t(idx[t]|(idx[t+8]<<2)|(idx[t+16]<<4)|(idx[t+24]<<6));
                }
            }
        }
        std::vector<int8_t>().swap(w);
    }
    void initQ4(){
        require(k%32==0&&n%4==0&&!w.empty(),"talker q4 shape");
        const int ng=k/32;
        q4b.resize(size_t(n/4)*ng);
        for(int i4=0;i4<n/4;i4++){
            Q4Block4 *dst=q4b.data()+size_t(i4)*ng;
            for(int g=0;g<ng;g++){
                for(int r=0;r<4;r++){
                    const int8_t *src=w.data()+size_t(i4*4+r)*k+g*32;
                    int amax=0;
                    for(int t=0;t<32;t++){int v=std::abs(int(src[t]));if(v>amax)amax=v;}
                    float gs=amax?(float(amax)/(7.f*16.f)):0.f;
                    float inv=amax?(7.f/float(amax)):0.f;
                    dst[g].s[r]=__fp16(gs);
                    uint8_t *p=dst[g].p[r];
                    for(int t=0;t<16;t++){
                        int q0=std::max(-8,std::min(7,int(std::lrintf(src[t]*inv))));
                        int q1=std::max(-8,std::min(7,int(std::lrintf(src[t+16]*inv))));
                        p[t]=uint8_t((q0&0x0F)|((q1&0x0F)<<4));
                    }
                }
            }
        }
        std::vector<int8_t>().swap(w);
    }
    size_t touch()const{
        if(!lut2b.empty()){
            const size_t nbytes=lut2b.size()*sizeof(Lut2Block4);
            auto ptr=reinterpret_cast<const volatile uint8_t*>(lut2b.data());
            for(size_t i=0;i<nbytes;i+=4096)(void)ptr[i];
            return nbytes;
        }
        if(!q4b.empty()){
            const size_t nbytes=q4b.size()*sizeof(Q4Block4);
            auto ptr=reinterpret_cast<const volatile uint8_t*>(q4b.data());
            for(size_t i=0;i<nbytes;i+=4096)(void)ptr[i];
            return nbytes;
        }
        auto ptr=static_cast<const volatile int8_t*>(w.data());
        for(size_t i=0;i<w.size();i+=4096)(void)ptr[i];
        return w.size();
    }
    // The text conditioning span is known in advance. Reuse each cache line
    // across up to four rows while retaining per-token activation scales.
    void batch(Team&team,const float*x,float*y,int rows)const{
        alignas(64) int8_t q[4][3072]{};
        float d[4]{};
        for(int r=0;r<rows;r++)kirin_npu::quantizeVecToI8_NEON(x+k*r,q[r],d[r],k);
        if(!lut2b.empty()){
            const int ng=k/32;
            team.run(n/4,n>2048?24:8,[&](int a4,int b4){
                const uint8x8_t m0C=vdup_n_u8(0x0Cu),m30=vdup_n_u8(0x30u),mC0=vdup_n_u8(0xC0u);
                const int8x16_t v96=vdupq_n_s8(96);
                for(int i4=a4;i4<b4;i4++){
                    const Lut2Block4 *blk=lut2b.data()+size_t(i4)*ng;
                    float32x4_t fsum[4]{};
                    for(int g=0;g<ng;g++,blk++){
                        __builtin_prefetch(blk+4,0,0);
                        float32x4_t gs=vcvt_f32_f16(vld1_f16(blk->s));
                        int j=g*32;
                        auto unpack=[&](const uint8_t *p,int8x16_t &lo,int8x16_t &hi){
                            uint8x8_t b=vld1_u8(p);
                            uint8x16_t u0=vcombine_u8(vshl_n_u8(b,6),vshl_n_u8(vand_u8(b,m0C),4));
                            uint8x16_t u1=vcombine_u8(vshl_n_u8(vand_u8(b,m30),2),vand_u8(b,mC0));
                            lo=vsubq_s8(vreinterpretq_s8_u8(u0),v96);
                            hi=vsubq_s8(vreinterpretq_s8_u8(u1),v96);
                        };
                        int8x16_t lo0,hi0,lo1,hi1,lo2,hi2,lo3,hi3;
                        unpack(blk->p[0],lo0,hi0);unpack(blk->p[1],lo1,hi1);
                        unpack(blk->p[2],lo2,hi2);unpack(blk->p[3],lo3,hi3);
#pragma unroll
                        for(int r=0;r<4;r++){
                            auto a0=vld1q_s8(q[r]+j),a1=vld1q_s8(q[r]+j+16);
                            auto u0=vdotq_s32(vdotq_s32(vdupq_n_s32(0),lo0,a0),hi0,a1);
                            auto u1=vdotq_s32(vdotq_s32(vdupq_n_s32(0),lo1,a0),hi1,a1);
                            auto u2=vdotq_s32(vdotq_s32(vdupq_n_s32(0),lo2,a0),hi2,a1);
                            auto u3=vdotq_s32(vdotq_s32(vdupq_n_s32(0),lo3,a0),hi3,a1);
                            int32x4_t p0123=vpaddq_s32(vpaddq_s32(u0,u1),vpaddq_s32(u2,u3));
                            fsum[r]=vfmaq_f32(fsum[r],vcvtq_f32_s32(p0123),gs);
                        }
                    }
                    float32x4_t vs=vld1q_f32(scale.data()+i4*4);
                    for(int r=0;r<rows;r++)vst1q_f32(y+r*n+i4*4,vmulq_n_f32(vmulq_f32(fsum[r],vs),d[r]));
                }
            });
            return;
        }
        if(!q4b.empty()){
            const int ng=k/32;
            team.run(n/4,n>2048?24:8,[&](int a4,int b4){
                const int8x16_t mF0=vdupq_n_s8(-16);
                for(int i4=a4;i4<b4;i4++){
                    const Q4Block4 *blk=q4b.data()+size_t(i4)*ng;
                    float32x4_t fsum[4]{};
                    for(int g=0;g<ng;g++,blk++){
                        __builtin_prefetch(blk+4,0,0);
                        float32x4_t gs=vcvt_f32_f16(vld1_f16(blk->s));
                        int j=g*32;
                        auto pk0=vld1q_s8((const int8_t*)blk->p[0]),pk1=vld1q_s8((const int8_t*)blk->p[1]);
                        auto pk2=vld1q_s8((const int8_t*)blk->p[2]),pk3=vld1q_s8((const int8_t*)blk->p[3]);
                        int8x16_t lo0=vshlq_n_s8(pk0,4),hi0=vandq_s8(pk0,mF0);
                        int8x16_t lo1=vshlq_n_s8(pk1,4),hi1=vandq_s8(pk1,mF0);
                        int8x16_t lo2=vshlq_n_s8(pk2,4),hi2=vandq_s8(pk2,mF0);
                        int8x16_t lo3=vshlq_n_s8(pk3,4),hi3=vandq_s8(pk3,mF0);
#pragma unroll
                        for(int r=0;r<4;r++){
                            auto a0=vld1q_s8(q[r]+j),a1=vld1q_s8(q[r]+j+16);
                            auto u0=vdotq_s32(vdotq_s32(vdupq_n_s32(0),lo0,a0),hi0,a1);
                            auto u1=vdotq_s32(vdotq_s32(vdupq_n_s32(0),lo1,a0),hi1,a1);
                            auto u2=vdotq_s32(vdotq_s32(vdupq_n_s32(0),lo2,a0),hi2,a1);
                            auto u3=vdotq_s32(vdotq_s32(vdupq_n_s32(0),lo3,a0),hi3,a1);
                            int32x4_t p0123=vpaddq_s32(vpaddq_s32(u0,u1),vpaddq_s32(u2,u3));
                            fsum[r]=vfmaq_f32(fsum[r],vcvtq_f32_s32(p0123),gs);
                        }
                    }
                    float32x4_t vs=vld1q_f32(scale.data()+i4*4);
                    for(int r=0;r<rows;r++)vst1q_f32(y+r*n+i4*4,vmulq_n_f32(vmulq_f32(fsum[r],vs),d[r]));
                }
            });
            return;
        }
        team.run(n,n>2048?96:32,[&](int a,int b){
            for(int i=a;i<b;i++){
                auto *v=w.data()+i*k;
                int32x4_t u[4]{},s[4]{};
                for(int j=0;j<k;j+=32){
                    auto l=vld1q_s8(v+j),h=vld1q_s8(v+j+16);
#pragma unroll
                    for(int r=0;r<4;r++){
                        u[r]=vdotq_s32(u[r],l,vld1q_s8(q[r]+j));
                        s[r]=vdotq_s32(s[r],h,vld1q_s8(q[r]+j+16));
                    }
                }
                for(int r=0;r<rows;r++)y[r*n+i]=vaddvq_s32(vaddq_s32(u[r],s[r]))*d[r]*scale[i];
            }
        });
    }
    void run(Team&team,const float*x,float*y)const{
        alignas(64) int8_t q[3072];
        float d;
        kirin_npu::quantizeVecToI8_NEON(x,q,d,k);
        if(!lut2b.empty()){
            const int ng=k/32;
            team.run(n/4,n>2048?32:16,[&](int a4,int b4){
                const uint8x8_t m0C=vdup_n_u8(0x0Cu),m30=vdup_n_u8(0x30u),mC0=vdup_n_u8(0xC0u);
                const int8x16_t v96=vdupq_n_s8(96);
                for(int i4=a4;i4<b4;i4++){
                    const Lut2Block4 *blk=lut2b.data()+size_t(i4)*ng;
                    float32x4_t fsum=vdupq_n_f32(0);
                    for(int g=0;g<ng;g++,blk++){
                        __builtin_prefetch(blk+4,0,0);
                        int j=g*32;
                        auto a0=vld1q_s8(q+j),a1=vld1q_s8(q+j+16);
                        auto dotRow=[&](const uint8_t *p)->int32x4_t{
                            uint8x8_t b=vld1_u8(p);
                            uint8x16_t u0=vcombine_u8(vshl_n_u8(b,6),vshl_n_u8(vand_u8(b,m0C),4));
                            uint8x16_t u1=vcombine_u8(vshl_n_u8(vand_u8(b,m30),2),vand_u8(b,mC0));
                            return vdotq_s32(vdotq_s32(vdupq_n_s32(0),vsubq_s8(vreinterpretq_s8_u8(u0),v96),a0),
                                             vsubq_s8(vreinterpretq_s8_u8(u1),v96),a1);
                        };
                        auto u0=dotRow(blk->p[0]),u1=dotRow(blk->p[1]);
                        auto u2=dotRow(blk->p[2]),u3=dotRow(blk->p[3]);
                        int32x4_t p0123=vpaddq_s32(vpaddq_s32(u0,u1),vpaddq_s32(u2,u3));
                        fsum=vfmaq_f32(fsum,vcvtq_f32_s32(p0123),vcvt_f32_f16(vld1_f16(blk->s)));
                    }
                    vst1q_f32(y+i4*4,vmulq_f32(vmulq_n_f32(fsum,d),vld1q_f32(scale.data()+i4*4)));
                }
            });
            return;
        }
        if(!q4b.empty()){
            const int ng=k/32;
            team.run(n/4,n>2048?32:16,[&](int a4,int b4){
                const int8x16_t mF0=vdupq_n_s8(-16);
                for(int i4=a4;i4<b4;i4++){
                    const Q4Block4 *blk=q4b.data()+size_t(i4)*ng;
                    float32x4_t fsum=vdupq_n_f32(0);
                    for(int g=0;g<ng;g++,blk++){
                        __builtin_prefetch(blk+4,0,0);
                        int j=g*32;
                        auto a0=vld1q_s8(q+j),a1=vld1q_s8(q+j+16);
                        auto pk0=vld1q_s8((const int8_t*)blk->p[0]),pk1=vld1q_s8((const int8_t*)blk->p[1]);
                        auto pk2=vld1q_s8((const int8_t*)blk->p[2]),pk3=vld1q_s8((const int8_t*)blk->p[3]);
                        auto u0=vdotq_s32(vdotq_s32(vdupq_n_s32(0),vshlq_n_s8(pk0,4),a0),vandq_s8(pk0,mF0),a1);
                        auto u1=vdotq_s32(vdotq_s32(vdupq_n_s32(0),vshlq_n_s8(pk1,4),a0),vandq_s8(pk1,mF0),a1);
                        auto u2=vdotq_s32(vdotq_s32(vdupq_n_s32(0),vshlq_n_s8(pk2,4),a0),vandq_s8(pk2,mF0),a1);
                        auto u3=vdotq_s32(vdotq_s32(vdupq_n_s32(0),vshlq_n_s8(pk3,4),a0),vandq_s8(pk3,mF0),a1);
                        int32x4_t p0123=vpaddq_s32(vpaddq_s32(u0,u1),vpaddq_s32(u2,u3));
                        fsum=vfmaq_f32(fsum,vcvtq_f32_s32(p0123),vcvt_f32_f16(vld1_f16(blk->s)));
                    }
                    vst1q_f32(y+i4*4,vmulq_f32(vmulq_n_f32(fsum,d),vld1q_f32(scale.data()+i4*4)));
                }
            });
            return;
        }
        team.run(n,n>2048?128:64,[&](int a,int b){
            // Four-output SDOT: reuses each activation load across 4 weight rows,
            // falling back to 2-row for tail (e.g. head n=6562).
            int i=a;
            for(;i+4<=b;i+=4){
                auto *v0=w.data()+size_t(i)*k,*v1=v0+k,*v2=v1+k,*v3=v2+k;
                int32x4_t r0=vdupq_n_s32(0),r1=r0,r2=r0,r3=r0;
                int32x4_t s0=r0,s1=r0,s2=r0,s3=r0;
                for(int j=0;j<k;j+=32){
                    __builtin_prefetch(v0+j+192,0,0);
                    __builtin_prefetch(v1+j+192,0,0);
                    __builtin_prefetch(v2+j+192,0,0);
                    __builtin_prefetch(v3+j+192,0,0);
                    auto a0=vld1q_s8(q+j),a1=vld1q_s8(q+j+16);
                    r0=vdotq_s32(r0,vld1q_s8(v0+j),a0);s0=vdotq_s32(s0,vld1q_s8(v0+j+16),a1);
                    r1=vdotq_s32(r1,vld1q_s8(v1+j),a0);s1=vdotq_s32(s1,vld1q_s8(v1+j+16),a1);
                    r2=vdotq_s32(r2,vld1q_s8(v2+j),a0);s2=vdotq_s32(s2,vld1q_s8(v2+j+16),a1);
                    r3=vdotq_s32(r3,vld1q_s8(v3+j),a0);s3=vdotq_s32(s3,vld1q_s8(v3+j+16),a1);
                }
                y[i]  =vaddvq_s32(vaddq_s32(r0,s0))*d*scale[i];
                y[i+1]=vaddvq_s32(vaddq_s32(r1,s1))*d*scale[i+1];
                y[i+2]=vaddvq_s32(vaddq_s32(r2,s2))*d*scale[i+2];
                y[i+3]=vaddvq_s32(vaddq_s32(r3,s3))*d*scale[i+3];
            }
            for(;i+2<=b;i+=2){
                auto *v=w.data()+size_t(i)*k;
                int32x4_t left[2]{},right[2]{};
                for(int j=0;j<k;j+=32){
                    auto a0=vld1q_s8(q+j),a1=vld1q_s8(q+j+16);
                    left[0]=vdotq_s32(left[0],vld1q_s8(v+j),a0);
                    left[1]=vdotq_s32(left[1],vld1q_s8(v+j+16),a1);
                    right[0]=vdotq_s32(right[0],vld1q_s8(v+k+j),a0);
                    right[1]=vdotq_s32(right[1],vld1q_s8(v+k+j+16),a1);
                }
                y[i]=vaddvq_s32(vaddq_s32(left[0],left[1]))*d*scale[i];
                y[i+1]=vaddvq_s32(vaddq_s32(right[0],right[1]))*d*scale[i+1];
            }
        });
    }
};
struct Talker {
    struct Block {
        float n1[768],n2[768];
        Mat qkv,out,up,down;
        std::vector<__fp16> cache;
    };
    Block blocks[20];
    Mat head;
    float ln[768],last[768],logits[6562],invFreq[32]{};
    std::vector<__fp16> codes;
    std::unique_ptr<File> file;
    long textOff=0;
    int past=0;
    std::mt19937 rng;
    bool sample=false;
    int pick(){
        const int best=int(std::max_element(logits,logits+6562)-logits);
        if(!sample)return best;
        // Official MiniCPM-o 5.5 Talker sampling (llama.cpp-omni/tools/omni/omni.cpp):
        // temperature=0.8 (scale 1.25) + top_k=25 + top_p=0.85 nucleus sampling.
        // Without top_k/top_p, unclipped 6562-way softmax draws garbage tail codes
        // that corrupt vocal timbre and prosody.
        static constexpr int kTopK=25;
        static constexpr float kTopP=0.85f;
        const float peak=logits[best];
        std::array<std::pair<float,int>,kTopK> top{};
        int nTop=0;
        for(int i=0;i<6562;i++){
            float v=logits[i];
            if(nTop<kTopK){
                top[nTop++]={v,i};
                if(nTop==kTopK)std::sort(top.begin(),top.end(),[](auto&a,auto&b){return a.first>b.first;});
            }else if(v>top[kTopK-1].first){
                top[kTopK-1]={v,i};
                for(int j=kTopK-1;j>0&&top[j].first>top[j-1].first;--j)std::swap(top[j],top[j-1]);
            }
        }
        if(nTop<kTopK)std::sort(top.begin(),top.begin()+nTop,[](auto&a,auto&b){return a.first>b.first;});
        float probs[kTopK]{},sumAll=0.f;
        for(int i=0;i<nTop;i++){probs[i]=expf((top[i].first-peak)*1.25f);sumAll+=probs[i];}
        if(!(sumAll>0.f))return best;
        int keep=1;
        float cum=probs[0]/sumAll,keepSum=probs[0];
        for(int i=1;i<nTop&&cum<kTopP;i++){
            cum+=probs[i]/sumAll;
            keepSum+=probs[i];
            ++keep;
        }
        float draw=std::uniform_real_distribution<float>(0.f,keepSum)(rng);
        for(int i=0;i<keep;i++)if((draw-=probs[i])<=0.f)return top[i].second;
        return top[0].second;
    }
    void init(const std::string&dir){
        for(int k=0;k<32;k++)invFreq[k]=powf(10000.f,-float(k)/32.f);
        sample=bytes(dir+"/sample")>0;
        const bool useLut24=bytes(dir+"/talker-lut24")>0;
        const bool useQ4=useLut24||bytes(dir+"/talker-q4")>0;
        file.reset(new File(dir+"/talker.q8"));
        auto &f=*file;
        char magic[8];f.read(magic,8);require(!memcmp(magic,"O55T0001",8),"talker format");
        for(auto &l:blocks){
            f.read(l.n1,sizeof(l.n1));f.read(l.n2,sizeof(l.n2));
            l.qkv.load(f,2304,768);l.out.load(f,768,768);
            l.up.load(f,6144,768);l.down.load(f,768,3072);
            if(useLut24){l.qkv.initQ4();l.out.initQ4();l.up.initLut2();l.down.initQ4();}
            else if(useQ4){l.qkv.initQ4();l.out.initQ4();l.up.initQ4();l.down.initQ4();}
            l.cache.reserve(4096*1536);
        }
        f.read(ln,sizeof(ln));head.load(f,6562,768);
        codes.resize(6562*768);
        f.read(codes.data(),codes.size()*2);
        textOff=ftell(f.f);
        fseek(f.f,0,SEEK_END);require(ftell(f.f)==textOff+248144L*1536,"embedding length");
    }
    void text(int id,float*x){
        require(id>=0&&id<248144,"text token");
        __fp16 h[768];
        require(!fseek(file->f,textOff+id*1536L,SEEK_SET),"embedding offset");
        file->read(h,sizeof(h));for(int i=0;i<768;i++)x[i]=h[i];
    }
    static void rms(const float*x,const float*w,float*y){
        auto u=vdupq_n_f32(0);
        for(int i=0;i<768;i+=4){auto v=vld1q_f32(x+i);u=vfmaq_f32(u,v,v);}
        float a=1.f/std::sqrt(1e-6f+vaddvq_f32(u)/768);
        for(int j=0;j<768;j++)y[j]=x[j]*a*w[j];
    }
    static void attn(Team&team,Block&l,int pos,const float*q,float*y){
        auto*kv=l.cache.data();
        const int n=pos+1;
        auto runHeads=[&](int h0,int h1){
            alignas(64) float p[4096];
            for(int h=h0;h<h1;h++){
                float peak=-1e30f;
                for(int t=0;t<n;t++){
                    auto *key=kv+t*1536+h*64;
                    auto a=vdupq_n_f32(0),b=a;
                    for(int k=0;k<64;k+=8){
                        auto kv8=vld1q_f16(key+k);
                        a=vfmaq_f32(a,vcvt_f32_f16(vget_low_f16(kv8)),vld1q_f32(q+h*64+k));
                        b=vfmaq_f32(b,vcvt_f32_f16(vget_high_f16(kv8)),vld1q_f32(q+h*64+k+4));
                    }
                    p[t]=vaddvq_f32(vaddq_f32(a,b))*.125f;if(p[t]>peak)peak=p[t];
                }
                float32x4_t vm=vdupq_n_f32(peak),vsum=vdupq_n_f32(0);
                int t=0;
                for(;t+4<=n;t+=4){
                    auto e=fastExp4(vsubq_f32(vld1q_f32(p+t),vm));
                    vst1q_f32(p+t,e);vsum=vaddq_f32(vsum,e);
                }
                float sum=vaddvq_f32(vsum);
                for(;t<n;t++){p[t]=expf(p[t]-peak);sum+=p[t];}
                float inv=1.f/sum;
                for(int j=0;j<64;j+=16){
                    float32x4_t a[4]{};
                    for(int t=0;t<n;t++){
                        auto *v=kv+t*1536+768+h*64+j;
                        auto v0=vld1q_f16(v),v1=vld1q_f16(v+8);
                        float pt=p[t];
                        a[0]=vfmaq_n_f32(a[0],vcvt_f32_f16(vget_low_f16(v0)),pt);
                        a[1]=vfmaq_n_f32(a[1],vcvt_f32_f16(vget_high_f16(v0)),pt);
                        a[2]=vfmaq_n_f32(a[2],vcvt_f32_f16(vget_low_f16(v1)),pt);
                        a[3]=vfmaq_n_f32(a[3],vcvt_f32_f16(vget_high_f16(v1)),pt);
                    }
                    for(int z=0;z<4;z++)vst1q_f32(y+h*64+j+z*4,vmulq_n_f32(a[z],inv));
                }
            }
        };
        if(n>=32)team.run(12,2,runHeads);
        else runHeads(0,12);
    }
    void condition(Team&team,float*x,int count){
        require(count>0&&count<=4&&past+count<=4096,"Talker prefill");
        float a[4*768],b[4*768],gate[4*6144],qkv[4*2304],c[4][32],s[4][32];
        for(int r=0;r<count;r++)for(int k=0;k<32;k++){
            float angle=(past+r)*invFreq[k];
            c[r][k]=cosf(angle);s[r][k]=sinf(angle);
        }
        for(auto&l:blocks){
            for(int r=0;r<count;r++)rms(x+768*r,l.n1,a+768*r);
            l.qkv.batch(team,a,qkv,count);
            l.cache.resize(1536*(past+count));
            for(int r=0;r<count;r++){
                auto*q=qkv+2304*r;
                for(int i=0;i<1536;i+=2){
                    int k=(i/2)%32;
                    float u=q[i],v=q[i+1];
                    q[i]=u*c[r][k]-v*s[r][k];q[i+1]=u*s[r][k]+v*c[r][k];
                }
                for(int i=0;i<1536;i++)l.cache[1536*(past+r)+i]=q[i+768];
                attn(team,l,past+r,q,a+r*768);
            }
            l.out.batch(team,a,b,count);
            for(int i=0;i<count*768;i++)x[i]+=b[i];
            for(int r=0;r<count;r++)rms(x+768*r,l.n2,a+768*r);
            l.up.batch(team,a,gate,count);
            team.run(count*3072,384,[&](int lo,int hi){
                for(int i=lo;i<hi;i++){
                    int k=i+(i/3072)*3072;
                    gate[k]=gate[k]*gate[k+3072]/(1.f+expf(-gate[k]));
                }
            });
            for(int r=1;r<count;r++)memcpy(gate+r*3072,gate+r*6144,3072*4);
            l.down.batch(team,gate,b,count);
            for(int i=0;i<count*768;i++)x[i]+=b[i];
        }
        rms(x+(count-1)*768,ln,last);past+=count;
    }
    void step(Team&team,float*x){
        require(past<4096,"talker context");
        float a[768],b[768],gate[6144],qkv[2304],c[32],s[32];
        for(int k=0;k<32;k++){
            float angle=past*invFreq[k];
            c[k]=cosf(angle);s[k]=sinf(angle);
        }
        for(auto &l:blocks){
            rms(x,l.n1,a);l.qkv.run(team,a,qkv);
            for(int i=0;i<1536;i+=2){
                int k=(i/2)%32;
                float u=qkv[i],v=qkv[i+1];
                qkv[i]=u*c[k]-v*s[k];qkv[i+1]=u*s[k]+v*c[k];
            }
            l.cache.resize(1536*(past+1));
            for(int i=0;i<1536;i++)l.cache[1536*past+i]=qkv[i+768];
            attn(team,l,past,qkv,a);l.out.run(team,a,b);
            for(int i=0;i<768;i++)x[i]+=b[i];
            rms(x,l.n2,a);l.up.run(team,a,gate);
            for(int k=0;k<3072;k+=4){
                auto g=vld1q_f32(gate+k),u=vld1q_f32(gate+3072+k);
                auto silu=vdivq_f32(g,vaddq_f32(vdupq_n_f32(1.f),fastExp4(vnegq_f32(g))));
                vst1q_f32(gate+k,vmulq_f32(silu,u));
            }
            l.down.run(team,gate,b);
            for(int i=0;i<768;i++)x[i]+=b[i];
        }
        rms(x,ln,last);past++;
    }
    // Streaming token-by-token conditioning while Thinker is still decoding.
    // Runs 100% on CPU (zero CPU<->GPU OpenCL launch/sync overhead).
    void feedToken(Team&team,const Encoder&enc,int id,const float*hidden){
        Team::BurstGuard bg(team);
        float proj[768],row[768];
        enc.conditionCpu(team,hidden,proj,1);
        text(id,row);
        float sum=0;
        for(int j=0;j<768;j++)sum+=proj[j]*proj[j];
        float inv=1.f/std::sqrt(sum+1e-8f);
        for(int j=0;j<768;j++)row[j]+=proj[j]*inv;
        step(team,row);
    }
    template<class Publish>
    void finishUnit(Team&team,bool first,bool final,
                    const std::atomic<unsigned>&generation,unsigned current,Publish publish){
        Team::BurstGuard bg(team);
        float span[2*768],x[768];
        int tail=0;
        if(final){text(248101,span+tail*768);tail++;}
        text(248100,span+tail*768);tail++;
        if(generation.load()!=current){past=0;return;}
        if(tail==1)step(team,span);
        else condition(team,span,2);
        std::vector<int> recent;
        for(int t=0;t<25;t++){
            if(generation.load()!=current){past=0;return;}
            head.run(team,last,logits);
            for(int k=std::max(0,t-16);k<t;k++){
                int id=recent[k];
                if(std::find(recent.begin()+k+1,recent.end(),id)==recent.end())
                    logits[id]*=logits[id]<0?1.05f:1.f/1.05f;
            }
            if(!final&&(!first||t<18))logits[6561]=-INFINITY;
            int code=pick();
            if(code==6561)break;
            if(generation.load()!=current){past=0;return;}
            publish(code);recent.push_back(code);
            if(final&&t==24)break;
            for(int i=0;i<768;i++)x[i]=codes[code*768+i];
            step(team,x);
        }
        if(final)past=0;
    }
    // A continuing speaking unit uses 25 codes plus one stop decision.
    // First and last units can terminate early. Cancellation drops KV.
    template<class Publish>
    void speak(Team&team, const Encoder&enc,const int*ids,const float*hidden,int n,bool final,
               const std::atomic<unsigned>&generation,unsigned current,Publish publish){
        Team::BurstGuard bg(team);
        require(n>=0&&n<=20,"text span");
        if(past+n+28>4096)past=0;
        bool first=!past;
        if(first)rng.seed(42);
        float x[768],projection[20*768],span[22*768];
        if(n)enc.conditionCpu(team,hidden,projection,n);
        for(int i=0;i<n;i++){
            float *row=span+i*768;
            text(ids[i],row);
            float sum=0;
            for(int j=0;j<768;j++)sum+=projection[i*768+j]*projection[i*768+j];
            float inv=1.f/std::sqrt(sum+1e-8f);
            for(int j=0;j<768;j++)row[j]+=projection[i*768+j]*inv;
        }
        if(final){text(248101,span+n*768);n++;}
        text(248100,span+n*768);n++;
        for(int i=0;i<n;i+=4){
            if(generation.load()!=current){past=0;return;}
            if(n-i==1)step(team,span+i*768);
            else condition(team,span+i*768,std::min(4,n-i));
        }
        std::vector<int> recent;
        for(int t=0;t<25;t++){
            if(generation.load()!=current){past=0;return;}
            head.run(team,last,logits);
            for(int k=std::max(0,t-16);k<t;k++){
                int id=recent[k];
                if(std::find(recent.begin()+k+1,recent.end(),id)==recent.end())
                    logits[id]*=logits[id]<0?1.05f:1.f/1.05f;
            }
            if(!final&&(!first||t<18))logits[6561]=-INFINITY;
            int code=pick();
            if(code==6561)break;
            if(generation.load()!=current){past=0;return;}
            publish(code);recent.push_back(code);
            if(final&&t==24)break;
            for(int i=0;i<768;i++)x[i]=codes[code*768+i];
            step(team,x);
        }
        if(final)past=0;
    }
};
}
