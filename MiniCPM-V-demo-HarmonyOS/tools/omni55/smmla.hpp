#pragma once
#include <arm_neon.h>
namespace o55 {
    template<int Pairs>inline void smmlaTile(const int8_t*data,const float*scales,int k,int n,const int8_t*activ,const float*scale,float*y,int first,int last,int rows){
        for(int col=first;col<last;col+=8){
            auto w=data+col*k;
            int32x4_t acc[Pairs][4]{};
            for(int i=0;i<k;i+=8,w+=64){
                auto b0=vld1q_s8(w),b1=vld1q_s8(w+16),b2=vld1q_s8(w+32),b3=vld1q_s8(w+48);
#pragma unroll
                for(int j=0;j<Pairs;j++){
                    auto a=vld1q_s8(activ+j*2*k+2*i);
                    acc[j][0]=vmmlaq_s32(acc[j][0],a,b0);
                    acc[j][1]=vmmlaq_s32(acc[j][1],a,b1);
                    acc[j][2]=vmmlaq_s32(acc[j][2],a,b2);
                    acc[j][3]=vmmlaq_s32(acc[j][3],a,b3);
                }
            }
            for(int j=0;j<Pairs&&2*j<rows;j++){
                auto dst=y+2*j*n+col;
                for(int l=0;l<2;l++){
                    auto b=vld1q_f32(scales+col+4*l);
                    auto lo=vreinterpretq_s64_s32(acc[j][2*l]);
                    auto hi=vreinterpretq_s64_s32(acc[j][2*l+1]);
                    auto even=vcvtq_f32_s32(vreinterpretq_s32_s64(vzip1q_s64(lo,hi)));
                    auto odd=vcvtq_f32_s32(vreinterpretq_s32_s64(vzip2q_s64(lo,hi)));
                    if(2*j<rows)vst1q_f32(dst+4*l,vmulq_n_f32(vmulq_f32(even,b),scale[2*j]));
                    if(2*j+1<rows)vst1q_f32(dst+4*l+n,vmulq_n_f32(vmulq_f32(odd,b),scale[2*j+1]));
                }
            }
        }
    }
}
