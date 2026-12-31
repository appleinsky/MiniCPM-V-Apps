#pragma once
#include "pack.hpp"
namespace o55 {
// Single routed rows do not need MTILE padding or an NNRT transfer.
// Split activation pairs once per K block. Block K in 256-element (16 KB)
// L1D-resident strips with 8-row register tiling so every weight line hits
// L1D sequentially without 16 KB set-conflict misses or stack spills.
template<int K,int N,bool K32>
inline void singleLinear(const uint8_t*w,const float*scale,const int8_t*x,float xs,float*y){
    alignas(64) int8_t pairs[K];
    for(int i=0;i<K;i+=32){
        auto v=vld2q_s8(x+i);
        vst1q_s8(pairs+i,v.val[0]);vst1q_s8(pairs+i+16,v.val[1]);
    }
    const auto mask=vdupq_n_s8(-16);
    const int rowStride=K32?16:32;
    const int qOff=K32?2048:16;
    for(int row=0;row<N;row+=128){
        alignas(64) int32_t sum[128]{};
        for(int i0=0;i0<K;i0+=256){
            for(int r0=0;r0<128;r0+=8){
                int32x4_t acc[8];
#pragma unroll
                for(int r=0;r<8;r++)acc[r]=vdupq_n_s32(0);
                for(int i=i0;i<i0+256;i+=64){
                    auto base=w+i*64+r0*rowStride;
                    __builtin_prefetch(base+4096,0,1);
                    auto a=vld1q_s8(pairs+i),b=vld1q_s8(pairs+i+16);
                    auto c=vld1q_s8(pairs+i+32),d=vld1q_s8(pairs+i+48);
#pragma unroll
                    for(int r=0;r<8;r++){
                        auto ptr=base+r*rowStride;
                        auto p=vld1q_s8((const int8_t*)ptr),q=vld1q_s8((const int8_t*)ptr+qOff);
                        auto t=vdotq_s32(acc[r],a,vshlq_n_s8(p,4));
                        t=vdotq_s32(t,b,vandq_s8(p,mask));
                        t=vdotq_s32(t,c,vshlq_n_s8(q,4));
                        acc[r]=vdotq_s32(t,d,vandq_s8(q,mask));
                    }
                }
#pragma unroll
                for(int r=0;r<8;r++)sum[r0+r]+=vaddvq_s32(acc[r]);
            }
        }
        for(int r=0;r<128;r++)y[row+r]=float(sum[r]/16)*scale[row+r]*xs;
        w+=128*K/2;
    }
}
// Process two tokens sharing the same expert in a single weight pass:
// unpacks each W4 byte once and shares both nibbles across x0 and x1,
// using the same 16 KB L1D-resident K-blocking as singleLinear.
template<int K,int N,bool K32>
inline void pairLinear(const uint8_t*w,const float*scale,
                       const int8_t*x0,float xs0,const int8_t*x1,float xs1,
                       float*y0,float*y1){
    alignas(64) int8_t p0[K],p1[K];
    for(int i=0;i<K;i+=32){
        auto v0=vld2q_s8(x0+i),v1=vld2q_s8(x1+i);
        vst1q_s8(p0+i,v0.val[0]);vst1q_s8(p0+i+16,v0.val[1]);
        vst1q_s8(p1+i,v1.val[0]);vst1q_s8(p1+i+16,v1.val[1]);
    }
    const auto mask=vdupq_n_s8(-16);
    const int rowStride=K32?16:32;
    const int qOff=K32?2048:16;
    for(int row=0;row<N;row+=128){
        alignas(64) int32_t sum0[128]{},sum1[128]{};
        for(int i0=0;i0<K;i0+=256){
            for(int r0=0;r0<128;r0+=4){
                int32x4_t acc0[4],acc1[4];
#pragma unroll
                for(int r=0;r<4;r++){acc0[r]=vdupq_n_s32(0);acc1[r]=vdupq_n_s32(0);}
                for(int i=i0;i<i0+256;i+=64){
                    auto base=w+i*64+r0*rowStride;
                    auto a0=vld1q_s8(p0+i),b0=vld1q_s8(p0+i+16),c0=vld1q_s8(p0+i+32),d0=vld1q_s8(p0+i+48);
                    auto a1=vld1q_s8(p1+i),b1=vld1q_s8(p1+i+16),c1=vld1q_s8(p1+i+32),d1=vld1q_s8(p1+i+48);
#pragma unroll
                    for(int r=0;r<4;r++){
                        auto ptr=base+r*rowStride;
                        auto p=vld1q_s8((const int8_t*)ptr),q=vld1q_s8((const int8_t*)ptr+qOff);
                        auto pl=vshlq_n_s8(p,4),ph=vandq_s8(p,mask);
                        auto ql=vshlq_n_s8(q,4),qh=vandq_s8(q,mask);
                        acc0[r]=vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(acc0[r],a0,pl),b0,ph),c0,ql),d0,qh);
                        acc1[r]=vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(acc1[r],a1,pl),b1,ph),c1,ql),d1,qh);
                    }
                }
#pragma unroll
                for(int r=0;r<4;r++){
                    sum0[r0+r]+=vaddvq_s32(acc0[r]);
                    sum1[r0+r]+=vaddvq_s32(acc1[r]);
                }
            }
        }
        for(int r=0;r<128;r++){
            float s=scale[row+r];
            y0[row+r]=float(sum0[r]/16)*s*xs0;
            y1[row+r]=float(sum1[r]/16)*s*xs1;
        }
        w+=128*K/2;
    }
}
template<bool K32>inline void singleExpert(const uint8_t*data,const int8_t*x,float sc,float rw,float*y){
    alignas(64) float gu[1024];
    singleLinear<2048,1024,K32>(data,(const float*)(data+guSize),x,sc,gu);
    for(int i=0;i<512;i++)gu[i]=gu[i]*gu[i+512]/(1+std::exp(-gu[i]));
    alignas(64) int8_t q[512];
    float hs;
    kirin_npu::quantizeVecToI8_NEON(gu,q,hs,512);
    singleLinear<512,2048,K32>(data+guSize+4096,(const float*)(data+recordSize-8192),q,hs*rw,y);
    for(int i=0;i<2048;i++)y[i]=float((__fp16)y[i]);
}
template<bool K32>inline void pairExpert(const uint8_t*data,
                                        const int8_t*x0,float sc0,float rw0,float*y0,
                                        const int8_t*x1,float sc1,float rw1,float*y1){
    alignas(64) float gu0[1024],gu1[1024];
    pairLinear<2048,1024,K32>(data,(const float*)(data+guSize),x0,sc0,x1,sc1,gu0,gu1);
    for(int i=0;i<512;i++){
        gu0[i]=gu0[i]*gu0[i+512]/(1+std::exp(-gu0[i]));
        gu1[i]=gu1[i]*gu1[i+512]/(1+std::exp(-gu1[i]));
    }
    alignas(64) int8_t q0[512],q1[512];
    float hs0,hs1;
    kirin_npu::quantizeVecToI8_NEON(gu0,q0,hs0,512);
    kirin_npu::quantizeVecToI8_NEON(gu1,q1,hs1,512);
    pairLinear<512,2048,K32>(data+guSize+4096,(const float*)(data+recordSize-8192),
                             q0,hs0*rw0,q1,hs1*rw1,y0,y1);
    for(int i=0;i<2048;i++){y0[i]=float((__fp16)y0[i]);y1[i]=float((__fp16)y1[i]);}
}
// Bit-exact 2-bit LUT {-6, -2, +2, +6} matvec matching qwen4_moe_lut24_grp_p272.omc.
// Pre-deinterleaves activation by stride-4 via vld4q_s8 and unpacks 64 weights
// from 16 bytes with ZERO vqtbl1q_s8 permute stalls via exact x16 two's-complement
// {-96, -32, +32, +96} shift/mask/sub arithmetic + 4 vdotq_s32 in 16 KB L1D blocks.
template<int K,int N>
inline void singleLinearLut2(const uint8_t*w,const float*scale,const int8_t*x,float xs,float*y){
    alignas(64) int8_t quads[K];
    for(int i=0;i<K;i+=64){
        auto v=vld4q_s8(x+i);
        vst1q_s8(quads+i,v.val[0]);vst1q_s8(quads+i+16,v.val[1]);
        vst1q_s8(quads+i+32,v.val[2]);vst1q_s8(quads+i+48,v.val[3]);
    }
    const uint8x16_t m0C=vdupq_n_u8(0x0Cu),m30=vdupq_n_u8(0x30u),mC0=vdupq_n_u8(0xC0u);
    const int8x16_t v96=vdupq_n_s8(96);
    for(int row=0;row<N;row+=128){
        alignas(64) int32_t sum[128]{};
        for(int i0=0;i0<K;i0+=512){
            for(int r0=0;r0<128;r0+=8){
                int32x4_t acc[8];
#pragma unroll
                for(int r=0;r<8;r++)acc[r]=vdupq_n_s32(0);
                for(int i=i0;i<i0+512;i+=64){
                    auto base=w+(i/64)*2048+r0*16;
                    __builtin_prefetch(base+2048,0,1);
                    auto a0=vld1q_s8(quads+i),a1=vld1q_s8(quads+i+16);
                    auto a2=vld1q_s8(quads+i+32),a3=vld1q_s8(quads+i+48);
#pragma unroll
                    for(int r=0;r<8;r++){
                        uint8x16_t raw=vld1q_u8(base+r*16);
                        int8x16_t w0=vsubq_s8(vreinterpretq_s8_u8(vshlq_n_u8(raw,6)),v96);
                        int8x16_t w1=vsubq_s8(vreinterpretq_s8_u8(vshlq_n_u8(vandq_u8(raw,m0C),4)),v96);
                        int8x16_t w2=vsubq_s8(vreinterpretq_s8_u8(vshlq_n_u8(vandq_u8(raw,m30),2)),v96);
                        int8x16_t w3=vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw,mC0)),v96);
                        auto t=vdotq_s32(acc[r],a0,w0);
                        t=vdotq_s32(t,a1,w1);
                        t=vdotq_s32(t,a2,w2);
                        acc[r]=vdotq_s32(t,a3,w3);
                    }
                }
#pragma unroll
                for(int r=0;r<8;r++)sum[r0+r]+=vaddvq_s32(acc[r]);
            }
        }
        for(int r=0;r<128;r++)y[row+r]=float(sum[r]/16)*scale[row+r]*xs;
        w+=128*K/4;
    }
}
inline void singleExpertLut24(const uint8_t*data,const int8_t*x,float sc,float rw,float*y){
    alignas(64) float gu[1024];
    singleLinearLut2<2048,1024>(data,(const float*)(data+lut24GuSize),x,sc,gu);
    for(int i=0;i<512;i++)gu[i]=gu[i]*gu[i+512]/(1+std::exp(-gu[i]));
    alignas(64) int8_t q[512];
    float hs;
    kirin_npu::quantizeVecToI8_NEON(gu,q,hs,512);
    singleLinear<512,2048,false>(data+lut24GuSize+4096,(const float*)(data+lut24RecordSize-8192),q,hs*rw,y);
    for(int i=0;i<2048;i++)y[i]=float((__fp16)y[i]);
}
// Process two tokens sharing the same LUT24 expert in a single weight pass:
// unpacks each 2-bit LUT byte ONCE via vqtbl1q_s8 and shares across x0 and x1.
template<int K,int N>
inline void pairLinearLut2(const uint8_t*w,const float*scale,
                           const int8_t*x0,float xs0,const int8_t*x1,float xs1,
                           float*y0,float*y1){
    alignas(64) int8_t q0[K],q1[K];
    for(int i=0;i<K;i+=64){
        auto v0=vld4q_s8(x0+i),v1=vld4q_s8(x1+i);
        vst1q_s8(q0+i,v0.val[0]);vst1q_s8(q0+i+16,v0.val[1]);
        vst1q_s8(q0+i+32,v0.val[2]);vst1q_s8(q0+i+48,v0.val[3]);
        vst1q_s8(q1+i,v1.val[0]);vst1q_s8(q1+i+16,v1.val[1]);
        vst1q_s8(q1+i+32,v1.val[2]);vst1q_s8(q1+i+48,v1.val[3]);
    }
    const uint8x16_t m0C=vdupq_n_u8(0x0Cu),m30=vdupq_n_u8(0x30u),mC0=vdupq_n_u8(0xC0u);
    const int8x16_t v96=vdupq_n_s8(96);
    for(int row=0;row<N;row+=128){
        alignas(64) int32_t sum0[128]{},sum1[128]{};
        for(int i0=0;i0<K;i0+=512){
            for(int r0=0;r0<128;r0+=4){
                int32x4_t acc0[4],acc1[4];
#pragma unroll
                for(int r=0;r<4;r++){acc0[r]=vdupq_n_s32(0);acc1[r]=vdupq_n_s32(0);}
                for(int i=i0;i<i0+512;i+=64){
                    auto base=w+(i/64)*2048+r0*16;
                    __builtin_prefetch(base+2048,0,1);
                    auto a0=vld1q_s8(q0+i),a1=vld1q_s8(q0+i+16),a2=vld1q_s8(q0+i+32),a3=vld1q_s8(q0+i+48);
                    auto b0=vld1q_s8(q1+i),b1=vld1q_s8(q1+i+16),b2=vld1q_s8(q1+i+32),b3=vld1q_s8(q1+i+48);
#pragma unroll
                    for(int r=0;r<4;r++){
                        uint8x16_t raw=vld1q_u8(base+r*16);
                        int8x16_t w0=vsubq_s8(vreinterpretq_s8_u8(vshlq_n_u8(raw,6)),v96);
                        int8x16_t w1=vsubq_s8(vreinterpretq_s8_u8(vshlq_n_u8(vandq_u8(raw,m0C),4)),v96);
                        int8x16_t w2=vsubq_s8(vreinterpretq_s8_u8(vshlq_n_u8(vandq_u8(raw,m30),2)),v96);
                        int8x16_t w3=vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw,mC0)),v96);
                        acc0[r]=vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(acc0[r],a0,w0),a1,w1),a2,w2),a3,w3);
                        acc1[r]=vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(acc1[r],b0,w0),b1,w1),b2,w2),b3,w3);
                    }
                }
#pragma unroll
                for(int r=0;r<4;r++){
                    sum0[r0+r]+=vaddvq_s32(acc0[r]);
                    sum1[r0+r]+=vaddvq_s32(acc1[r]);
                }
            }
        }
        for(int r=0;r<128;r++){
            float s=scale[row+r];
            y0[row+r]=float(sum0[r]/16)*s*xs0;
            y1[row+r]=float(sum1[r]/16)*s*xs1;
        }
        w+=128*K/4;
    }
}
inline void pairExpertLut24(const uint8_t*data,
                            const int8_t*x0,float sc0,float rw0,float*y0,
                            const int8_t*x1,float sc1,float rw1,float*y1){
    alignas(64) float gu0[1024],gu1[1024];
    pairLinearLut2<2048,1024>(data,(const float*)(data+lut24GuSize),x0,sc0,x1,sc1,gu0,gu1);
    for(int i=0;i<512;i++){
        gu0[i]=gu0[i]*gu0[i+512]/(1+std::exp(-gu0[i]));
        gu1[i]=gu1[i]*gu1[i+512]/(1+std::exp(-gu1[i]));
    }
    alignas(64) int8_t q0[512],q1[512];
    float hs0,hs1;
    kirin_npu::quantizeVecToI8_NEON(gu0,q0,hs0,512);
    kirin_npu::quantizeVecToI8_NEON(gu1,q1,hs1,512);
    pairLinear<512,2048,false>(data+lut24GuSize+4096,(const float*)(data+lut24RecordSize-8192),
                               q0,hs0*rw0,q1,hs1*rw1,y0,y1);
    for(int i=0;i<2048;i++){y0[i]=float((__fp16)y0[i]);y1[i]=float((__fp16)y1[i]);}
}
}