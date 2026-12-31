#pragma once
#include "moe.hpp"
#include "smmla.hpp"
#include <unordered_map>
#include <sys/mman.h>

extern "C" {
void quantize_row_q8_K(const float *x, void *y, int64_t k);
void ggml_vec_dot_q6_K_q8_K(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
}

namespace o55 {
// Contiguous 8-column x 32-K group-32 signed INT4 block (144 bytes vs 256 bytes W8).
// Layout: s[8] (__fp16 group scales), p[8][16] where p[r][0..7] packs k0..k7 (lo) and
// k8..k15 (hi), and p[r][8..15] packs k16..k23 (lo) and k24..k31 (hi).
// Feeds BOTH m>1 SMMLA (vmmlaq_s32) directly and m=1 SDOT (vdotq_s32) with zero transpose!
struct W4Block8 {
    __fp16 s[8];
    uint8_t p[8][16];
};
static_assert(sizeof(W4Block8) == 144, "W4Block8 size");

// Pack eight output rows together in SMMLA order (INT8 or group-32 INT4).
struct DenseW8 {
    int k=0,n=0;
    const float *sharedInput=nullptr;
    std::atomic<int> qPair{0},qDone{0},column{0},finished{0};
    alignas(64) int8_t qBuf[20*4096]{};
    float qScale[20]{};
    std::unique_ptr<int8_t[]> data;
    std::unique_ptr<W4Block8[]> w4;
    F scales;
    void init(ggml_tensor*w,Team&team,bool useW4=false){
        k=w->ne[0];n=w->ne[1];
        scales.resize(n);
        auto unpack=ggml_get_type_traits(w->type)->to_float;
        if(useW4 && (k%32==0) && (n%8==0)){
            const int ng=k/32;
            w4.reset(new W4Block8[size_t(n/8)*ng]);
            team.run(n/8,4,[&](int lo,int hi){
                alignas(64) float vals[8][4096];
                for(int c8=lo;c8<hi;c8++){
                    for(int r=0;r<8;r++){
                        unpack((const char*)w->data+(c8*8+r)*w->nb[1],vals[r],k);
                        float rmax=0.f;
                        for(int i=0;i<k;i++){float v=std::fabs(vals[r][i]);if(v>rmax)rmax=v;}
                        scales[c8*8+r]=rmax>0.f?(rmax/127.f):0.f;
                    }
                    W4Block8 *dst=w4.get()+size_t(c8)*ng;
                    for(int g=0;g<ng;g++){
                        for(int r=0;r<8;r++){
                            const float *src=vals[r]+g*32;
                            float rsc=scales[c8*8+r];
                            float gmax=0.f;
                            for(int t=0;t<32;t++){float v=std::fabs(src[t]);if(v>gmax)gmax=v;}
                            float gs=(gmax>0.f&&rsc>0.f)?(gmax/(7.f*rsc)):0.f;
                            float inv=(gmax>0.f)?(7.f/gmax):0.f;
                            dst[g].s[r]=__fp16(gs);
                            uint8_t *p=dst[g].p[r];
                            for(int t=0;t<8;t++){
                                int q0=std::max(-8,std::min(7,int(std::lrintf(src[t]*inv))));
                                int q1=std::max(-8,std::min(7,int(std::lrintf(src[t+8]*inv))));
                                p[t]=uint8_t(((q0+8)&0x0F)|(((q1+8)&0x0F)<<4));
                            }
                            for(int t=0;t<8;t++){
                                int q0=std::max(-8,std::min(7,int(std::lrintf(src[t+16]*inv))));
                                int q1=std::max(-8,std::min(7,int(std::lrintf(src[t+24]*inv))));
                                p[t+8]=uint8_t(((q0+8)&0x0F)|(((q1+8)&0x0F)<<4));
                            }
                        }
                    }
                }
            });
            return;
        }
        data.reset(new int8_t[size_t(n)*k]);
        team.run(n,16,[&](int lo,int hi){
            alignas(64) float values[4096];
            alignas(64) int8_t row[4096];
            for(int r=lo;r<hi;r++){
                unpack((const char*)w->data+r*w->nb[1],values,k);
                kirin_npu::quantizeVecToI8_NEON(values,row,scales[r],k);
                auto out=data.get()+r/8*(8*k)+(r%8)*8;
                for(int i=0;i<k;i+=8)memcpy(out+i*8,row+i,8);
            }
        });
    }
    template<int Pairs>void tile(const int8_t*activ,const float*scale,float*y,int first,int last,int rows)const{
        smmlaTile<Pairs>(data.get(),scales.data(),k,n,activ,scale,y,first,last,rows);
    }
    // 4-bit SMMLA prefill: unpacks W4Block8 directly into 8x8 int8 registers for vmmlaq_s32.
    template<int Pairs>void tileW4(const int8_t*activ,const float*scale,float*y,int first,int last,int rows)const{
        const int ng=k/32;
        const float *sc=scales.data();
        const uint8x16_t mask=vdupq_n_u8(0x0F);
        const int8x16_t bias=vdupq_n_s8(8);
        for(int col=first;col<last;col+=8){
            const W4Block8 *blk=w4.get()+size_t(col/8)*ng;
            float32x4_t f0[Pairs*2]{},f1[Pairs*2]{};
            for(int g=0;g<ng;g++,blk++){
                __builtin_prefetch(blk+2,0,0);
                int32x4_t c0[Pairs]{},c1[Pairs]{},c2[Pairs]{},c3[Pairs]{};
                // Unpack 4 row-pairs (0,1), (2,3), (4,5), (6,7) across k0..k7, k8..k15, k16..k23, k24..k31
                uint8x16_t pk01_a=vcombine_u8(vld1_u8(blk->p[0]),vld1_u8(blk->p[1]));
                uint8x16_t pk23_a=vcombine_u8(vld1_u8(blk->p[2]),vld1_u8(blk->p[3]));
                uint8x16_t pk45_a=vcombine_u8(vld1_u8(blk->p[4]),vld1_u8(blk->p[5]));
                uint8x16_t pk67_a=vcombine_u8(vld1_u8(blk->p[6]),vld1_u8(blk->p[7]));
                uint8x16_t pk01_b=vcombine_u8(vld1_u8(blk->p[0]+8),vld1_u8(blk->p[1]+8));
                uint8x16_t pk23_b=vcombine_u8(vld1_u8(blk->p[2]+8),vld1_u8(blk->p[3]+8));
                uint8x16_t pk45_b=vcombine_u8(vld1_u8(blk->p[4]+8),vld1_u8(blk->p[5]+8));
                uint8x16_t pk67_b=vcombine_u8(vld1_u8(blk->p[6]+8),vld1_u8(blk->p[7]+8));
                int8x16_t w00=vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pk01_a,mask)),bias);
                int8x16_t w10=vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pk23_a,mask)),bias);
                int8x16_t w20=vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pk45_a,mask)),bias);
                int8x16_t w30=vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pk67_a,mask)),bias);
                int8x16_t w01=vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(pk01_a,4)),bias);
                int8x16_t w11=vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(pk23_a,4)),bias);
                int8x16_t w21=vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(pk45_a,4)),bias);
                int8x16_t w31=vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(pk67_a,4)),bias);
                int8x16_t w02=vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pk01_b,mask)),bias);
                int8x16_t w12=vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pk23_b,mask)),bias);
                int8x16_t w22=vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pk45_b,mask)),bias);
                int8x16_t w32=vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pk67_b,mask)),bias);
                int8x16_t w03=vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(pk01_b,4)),bias);
                int8x16_t w13=vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(pk23_b,4)),bias);
                int8x16_t w23=vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(pk45_b,4)),bias);
                int8x16_t w33=vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(pk67_b,4)),bias);
                const int off=g*64;
#pragma unroll
                for(int p=0;p<Pairs;p++){
                    const int8_t *ap=activ+p*2*k+off;
                    int8x16_t a0=vld1q_s8(ap),a1=vld1q_s8(ap+16),a2=vld1q_s8(ap+32),a3=vld1q_s8(ap+48);
                    c0[p]=vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(c0[p],a0,w00),a1,w01),a2,w02),a3,w03);
                    c1[p]=vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(c1[p],a0,w10),a1,w11),a2,w12),a3,w13);
                    c2[p]=vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(c2[p],a0,w20),a1,w21),a2,w22),a3,w23);
                    c3[p]=vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(c3[p],a0,w30),a1,w31),a2,w32),a3,w33);
                }
                float16x8_t hs=vld1q_f16(blk->s);
                float32x4_t gs0=vcvt_f32_f16(vget_low_f16(hs)),gs1=vcvt_f32_f16(vget_high_f16(hs));
#pragma unroll
                for(int p=0;p<Pairs;p++){
                    int32x4_t r0_lo=vcombine_s32(vget_low_s32(c0[p]),vget_low_s32(c1[p]));
                    int32x4_t r0_hi=vcombine_s32(vget_low_s32(c2[p]),vget_low_s32(c3[p]));
                    int32x4_t r1_lo=vcombine_s32(vget_high_s32(c0[p]),vget_high_s32(c1[p]));
                    int32x4_t r1_hi=vcombine_s32(vget_high_s32(c2[p]),vget_high_s32(c3[p]));
                    f0[2*p]  =vfmaq_f32(f0[2*p],  vcvtq_f32_s32(r0_lo),gs0);
                    f1[2*p]  =vfmaq_f32(f1[2*p],  vcvtq_f32_s32(r0_hi),gs1);
                    f0[2*p+1]=vfmaq_f32(f0[2*p+1],vcvtq_f32_s32(r1_lo),gs0);
                    f1[2*p+1]=vfmaq_f32(f1[2*p+1],vcvtq_f32_s32(r1_hi),gs1);
                }
            }
            float32x4_t vs0=vld1q_f32(sc+col),vs1=vld1q_f32(sc+col+4);
            for(int r=0;r<rows;r++){
                vst1q_f32(y+r*n+col,  vmulq_n_f32(vmulq_f32(f0[r],vs0),scale[r]));
                vst1q_f32(y+r*n+col+4,vmulq_n_f32(vmulq_f32(f1[r],vs1),scale[r]));
            }
        }
    }
    // Single-stream 4-bit SDOT matvec for m=1 AR decode (expects x packed as [k0..k7,k16..k23 | k8..k15,k24..k31]).
    void vec1W4(const int8_t*x,float s0,float*y,int first,int last)const{
        const int ng=k/32;
        const float *sc=scales.data();
        const uint8x16_t mask=vdupq_n_u8(0x0F);
        const int8x16_t bias=vdupq_n_s8(8);
        for(int col=first;col<last;col+=8){
            const W4Block8 *blk=w4.get()+size_t(col/8)*ng;
            float32x4_t f0=vdupq_n_f32(0),f1=vdupq_n_f32(0);
            for(int g=0;g<ng;g++,blk++){
                __builtin_prefetch(blk+3,0,0);
                int8x16_t a0=vld1q_s8(x+g*32),a1=vld1q_s8(x+g*32+16);
                auto dotRow=[&](int r)->int32x4_t{
                    uint8x16_t pk=vld1q_u8(blk->p[r]);
                    int8x16_t lo=vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pk,mask)),bias);
                    int8x16_t hi=vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(pk,4)),bias);
                    return vdotq_s32(vdotq_s32(vdupq_n_s32(0),lo,a0),hi,a1);
                };
                int32x4_t u0=dotRow(0),u1=dotRow(1),u2=dotRow(2),u3=dotRow(3);
                int32x4_t u4=dotRow(4),u5=dotRow(5),u6=dotRow(6),u7=dotRow(7);
                int32x4_t d0123=vpaddq_s32(vpaddq_s32(u0,u1),vpaddq_s32(u2,u3));
                int32x4_t d4567=vpaddq_s32(vpaddq_s32(u4,u5),vpaddq_s32(u6,u7));
                float16x8_t hs=vld1q_f16(blk->s);
                f0=vfmaq_f32(f0,vcvtq_f32_s32(d0123),vcvt_f32_f16(vget_low_f16(hs)));
                f1=vfmaq_f32(f1,vcvtq_f32_s32(d4567),vcvt_f32_f16(vget_high_f16(hs)));
            }
            vst1q_f32(y+col,  vmulq_n_f32(vmulq_f32(f0,vld1q_f32(sc+col)),  s0));
            vst1q_f32(y+col+4,vmulq_n_f32(vmulq_f32(f1,vld1q_f32(sc+col+4)),s0));
        }
    }
    // Bit-exact m=1 matvec directly on the SMMLA [col/8][k/8][8x8] weight layout.
    void vec1(const int8_t*x,float s0,float*y,int first,int last)const{
        const float*sc=scales.data();
        for(int col=first;col<last;col+=8){
            auto w=data.get()+size_t(col)*k;
            int32x4_t c0=vdupq_n_s32(0),c1=c0,c2=c0,c3=c0;
            int32x4_t d0=c0,d1=c0,d2=c0,d3=c0;
            int i=0;
            for(;i+16<=k;i+=16,w+=128){
                __builtin_prefetch(w+384,0,0);
                auto x0=vld1_s8(x+i),x1=vld1_s8(x+i+8);
                auto a0=vcombine_s8(x0,x0),a1=vcombine_s8(x1,x1);
                c0=vdotq_s32(c0,a0,vld1q_s8(w));
                c1=vdotq_s32(c1,a0,vld1q_s8(w+16));
                c2=vdotq_s32(c2,a0,vld1q_s8(w+32));
                c3=vdotq_s32(c3,a0,vld1q_s8(w+48));
                d0=vdotq_s32(d0,a1,vld1q_s8(w+64));
                d1=vdotq_s32(d1,a1,vld1q_s8(w+80));
                d2=vdotq_s32(d2,a1,vld1q_s8(w+96));
                d3=vdotq_s32(d3,a1,vld1q_s8(w+112));
            }
            c0=vaddq_s32(c0,d0);c1=vaddq_s32(c1,d1);c2=vaddq_s32(c2,d2);c3=vaddq_s32(c3,d3);
            for(;i<k;i+=8,w+=64){
                auto x0=vld1_s8(x+i);
                auto a0=vcombine_s8(x0,x0);
                c0=vdotq_s32(c0,a0,vld1q_s8(w));
                c1=vdotq_s32(c1,a0,vld1q_s8(w+16));
                c2=vdotq_s32(c2,a0,vld1q_s8(w+32));
                c3=vdotq_s32(c3,a0,vld1q_s8(w+48));
            }
            auto lo=vcvtq_f32_s32(vpaddq_s32(c0,c1));
            auto hi=vcvtq_f32_s32(vpaddq_s32(c2,c3));
            vst1q_f32(y+col,vmulq_n_f32(vmulq_f32(lo,vld1q_f32(sc+col)),s0));
            vst1q_f32(y+col+4,vmulq_n_f32(vmulq_f32(hi,vld1q_f32(sc+col+4)),s0));
        }
    }
    void checkTile()const{
        std::vector<int8_t> a(10*k),v1(k);
        F out(10*n),out1(n);
        const float coeff[]={.1f,.07f,.09f,.04f,.06f,.08f,.11f,.12f,.02f,.03f};
        for(size_t i=0;i<a.size();i++)a[i]=int((i*71+i/19)%229)-114;
        if(w4){
            for(int g=0;g<k/32;g++){
                int8_t tmp[32];
                for(int t=0;t<32;t++)tmp[t]=a[((g*32+t)/8)*16+(t%8)];
                memcpy(v1.data()+g*32,   tmp,   8);
                memcpy(v1.data()+g*32+8, tmp+16,8);
                memcpy(v1.data()+g*32+16,tmp+8, 8);
                memcpy(v1.data()+g*32+24,tmp+24,8);
            }
            for(int block:{0,n-8}){
                tileW4<5>(a.data(),coeff,out.data(),block,block+8,10);
                vec1W4(v1.data(),coeff[0],out1.data(),block,block+8);
                for(int col=block;col<block+8;col++)
                    require(std::fabs(out[col]-out1[col])<=1e-3f*(1.f+std::fabs(out[col])),"W4 SMMLA/SDOT mismatch");
            }
            return;
        }
        for(int i=0;i<k;i++)v1[i]=a[(i/8)*16+(i%8)];
        for(int block:{0,n-8}){
            tile<5>(a.data(),coeff,out.data(),block,block+8,10);
            vec1(v1.data(),coeff[0],out1.data(),block,block+8);
            for(int row=0;row<10;row++)for(int col=block;col<block+8;col++){
                int total=0;
                for(int i=0;i<k;i++){
                    int ai=(row/2)*2*k+(i/8)*16+(row%2)*8+i%8;
                    int wi=block*k+(i/8)*64+(col%8)*8+i%8;
                    total+=int(a[ai])*int(data[wi]);
                }
                float expected=float(total)*scales[col]*coeff[row];
                require(out[row*n+col]==expected,"SMMLA verification");
                if(row==0)require(out1[col]==expected,"SDOT m=1 verification");
            }
        }
    }
    static void run(ggml_tensor*dst,int ith,int nth,void*context){
        auto &self=*(DenseW8*)context;
        int k=self.k,n=self.n,m=ggml_nrows(dst);
        const float*src=self.sharedInput?self.sharedInput:(const float*)dst->src[0]->data;
        if(m==1){
            if(ith==0){
                if(self.w4){
                    alignas(64) int8_t tmp[4096];
                    kirin_npu::quantizeVecToI8_NEON(src,tmp,self.qScale[0],k);
                    for(int g=0;g<k;g+=32){
                        vst1q_s8(self.qBuf+g,   vcombine_s8(vld1_s8(tmp+g),  vld1_s8(tmp+g+16)));
                        vst1q_s8(self.qBuf+g+16,vcombine_s8(vld1_s8(tmp+g+8),vld1_s8(tmp+g+24)));
                    }
                }else{
                    kirin_npu::quantizeVecToI8_NEON(src,self.qBuf,self.qScale[0],k);
                }
                self.qDone.store(1,std::memory_order_release);
            }else{
                while(self.qDone.load(std::memory_order_acquire)==0)asm volatile("yield");
            }
            // Fine-grained atomic work-stealing (16 cols = 2 blocks) eliminates big/little core tail stalls.
            const int width=16;
            int first=self.column.fetch_add(width,std::memory_order_relaxed);
            while(first<n){
                if(self.w4)self.vec1W4(self.qBuf,self.qScale[0],(float*)dst->data,first,std::min(n,first+width));
                else self.vec1(self.qBuf,self.qScale[0],(float*)dst->data,first,std::min(n,first+width));
                first=self.column.fetch_add(width,std::memory_order_relaxed);
            }
        }else{
            const int pairs=(m+1)/2;
            alignas(64) int8_t row[2][4096];
            for(;;){
                int p=self.qPair.fetch_add(1,std::memory_order_relaxed);
                if(p>=pairs)break;
                int r=p*2;
                for(int j=0;j<2;j++){
                    if(r+j<m)kirin_npu::quantizeVecToI8_NEON(src+(r+j)*k,row[j],self.qScale[r+j],k);
                    else memset(row[j],0,k);
                }
                for(int i=0;i<k;i+=8)
                    vst1q_s8(self.qBuf+r*k+i*2,vcombine_s8(vld1_s8(row[0]+i),vld1_s8(row[1]+i)));
                self.qDone.fetch_add(1,std::memory_order_release);
            }
            while(self.qDone.load(std::memory_order_acquire)<pairs)asm volatile("yield");
            const int width=32;
            int first=self.column.fetch_add(width,std::memory_order_relaxed);
            while(first<n){
                int last=std::min(n,first+width);
                for(int t=0;t<m;t+=10){
                    int rows=std::min(10,m-t);
                    auto out=(float*)dst->data+t*n;
                    if(self.w4){
                        if(rows<=2)self.tileW4<1>(self.qBuf+t*k,self.qScale+t,out,first,last,rows);
                        else if(rows<=4)self.tileW4<2>(self.qBuf+t*k,self.qScale+t,out,first,last,rows);
                        else if(rows<=6)self.tileW4<3>(self.qBuf+t*k,self.qScale+t,out,first,last,rows);
                        else if(rows<=8)self.tileW4<4>(self.qBuf+t*k,self.qScale+t,out,first,last,rows);
                        else self.tileW4<5>(self.qBuf+t*k,self.qScale+t,out,first,last,rows);
                    }else{
                        if(rows<=2)self.tile<1>(self.qBuf+t*k,self.qScale+t,out,first,last,rows);
                        else if(rows<=4)self.tile<2>(self.qBuf+t*k,self.qScale+t,out,first,last,rows);
                        else if(rows<=6)self.tile<3>(self.qBuf+t*k,self.qScale+t,out,first,last,rows);
                        else if(rows<=8)self.tile<4>(self.qBuf+t*k,self.qScale+t,out,first,last,rows);
                        else self.tile<5>(self.qBuf+t*k,self.qScale+t,out,first,last,rows);
                    }
                }
                first=self.column.fetch_add(width,std::memory_order_relaxed);
            }
        }
        if(self.finished.fetch_add(1,std::memory_order_acq_rel)+1==nth){
            self.qPair.store(0,std::memory_order_relaxed);
            self.qDone.store(0,std::memory_order_relaxed);
            self.column.store(0,std::memory_order_relaxed);
            self.finished.store(0,std::memory_order_relaxed);
        }
    }
};
// Zero-extra-RAM mmapped Q4Block4 LM Head (~285 MB vs 417 MB Q6_K, -132 MB page cache).
// Packed once to <dir>/head-q4.bin (248044 active rows rounded to 248048 = 62012 x 4-row blocks).
struct HeadQ4 {
    struct Blk4 { __fp16 s[4]; uint8_t p[4][16]; };
    static_assert(sizeof(Blk4) == 72, "HeadQ4::Blk4 size");
    static constexpr int kRows = 248044;
    static constexpr int kGroups4 = (kRows + 3) / 4; // 62011
    static constexpr int kNg = 2048 / 32;            // 64
    static constexpr size_t kScaleBytes = size_t(kGroups4) * 4 * sizeof(float);
    static constexpr size_t kBlkBytes = size_t(kGroups4) * kNg * sizeof(Blk4);
    static constexpr size_t kTotalBytes = 64 + kScaleBytes + kBlkBytes;
    int fd = -1;
    void *mapped = nullptr;
    const float *scales = nullptr;
    const Blk4 *blks = nullptr;
    ~HeadQ4() { closeMap(); }
    void closeMap() {
        if (mapped && mapped != MAP_FAILED) munmap(mapped, kTotalBytes);
        mapped = nullptr; scales = nullptr; blks = nullptr;
        if (fd >= 0) { close(fd); fd = -1; }
    }
    bool ensureAndMap(const std::string &dir, const ggml_tensor *w, Team &team) {
        if (blks) return true;
        if (dir.empty() || !w || !w->data || w->type != GGML_TYPE_Q6_K || w->ne[0] != 2048 || w->ne[1] != 248168)
            return false;
        std::string path = dir + "/head-q4.bin";
        auto tryOpen = [&]() -> bool {
            int f = open(path.c_str(), O_RDONLY | O_CLOEXEC);
            if (f < 0) return false;
            struct stat st{};
            if (fstat(f, &st) != 0 || size_t(st.st_size) != kTotalBytes) { close(f); return false; }
            void *m = mmap(nullptr, kTotalBytes, PROT_READ, MAP_SHARED, f, 0);
            if (m == MAP_FAILED) { close(f); return false; }
            if (memcmp(m, "O55H0002", 8) != 0) { munmap(m, kTotalBytes); close(f); return false; }
            fd = f; mapped = m;
            scales = reinterpret_cast<const float *>(static_cast<const char *>(m) + 64);
            blks = reinterpret_cast<const Blk4 *>(static_cast<const char *>(m) + 64 + kScaleBytes);
            return true;
        };
        if (tryOpen()) return true;
        // Convert once from Q6_K to head-q4.bin via atomic tmp -> rename (~3s on 8 cores).
        std::string tmp = path + ".tmp";
        int outFd = open(tmp.c_str(), O_CREAT | O_TRUNC | O_RDWR | O_CLOEXEC, 0644);
        if (outFd < 0) return false;
        if (ftruncate(outFd, off_t(kTotalBytes)) != 0) { close(outFd); unlink(tmp.c_str()); return false; }
        void *wm = mmap(nullptr, kTotalBytes, PROT_READ | PROT_WRITE, MAP_SHARED, outFd, 0);
        if (wm == MAP_FAILED) { close(outFd); unlink(tmp.c_str()); return false; }
        memset(wm, 0, 64);
        auto *scOut = reinterpret_cast<float *>(static_cast<char *>(wm) + 64);
        auto *blkOut = reinterpret_cast<Blk4 *>(static_cast<char *>(wm) + 64 + kScaleBytes);
        auto unpack = ggml_get_type_traits(w->type)->to_float;
        const size_t rowStride = w->nb[1];
        const char *base = static_cast<const char *>(w->data);
        team.run(kGroups4, 64, [&](int lo, int hi) {
            alignas(64) float vals[4][2048];
            for (int g4 = lo; g4 < hi; ++g4) {
                for (int r = 0; r < 4; ++r) {
                    int row = g4 * 4 + r;
                    if (row < kRows) {
                        unpack(base + size_t(row) * rowStride, vals[r], 2048);
                        float rmax = 0.f;
                        for (int j = 0; j < 2048; ++j) { float v = std::fabs(vals[r][j]); if (v > rmax) rmax = v; }
                        scOut[g4 * 4 + r] = rmax > 0.f ? (rmax / 127.f) : 0.f;
                    } else {
                        memset(vals[r], 0, sizeof(vals[r]));
                        scOut[g4 * 4 + r] = 0.f;
                    }
                }
                Blk4 *dst = blkOut + size_t(g4) * kNg;
                for (int g = 0; g < kNg; ++g) {
                    for (int r = 0; r < 4; ++r) {
                        const float *src = vals[r] + g * 32;
                        float rsc = scOut[g4 * 4 + r];
                        float gmax = 0.f;
                        for (int t = 0; t < 32; ++t) { float v = std::fabs(src[t]); if (v > gmax) gmax = v; }
                        float gs = (gmax > 0.f && rsc > 0.f) ? (gmax / (7.f * 16.f * rsc)) : 0.f;
                        float inv = gmax > 0.f ? (7.f / gmax) : 0.f;
                        dst[g].s[r] = __fp16(gs);
                        uint8_t *p = dst[g].p[r];
                        for (int t = 0; t < 16; ++t) {
                            int q0 = std::max(-8, std::min(7, int(std::lrintf(src[t] * inv))));
                            int q1 = std::max(-8, std::min(7, int(std::lrintf(src[t + 16] * inv))));
                            p[t] = uint8_t((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                        }
                    }
                }
            }
        });
        memcpy(wm, "O55H0002", 8);
        msync(wm, kTotalBytes, MS_SYNC);
        munmap(wm, kTotalBytes);
        close(outFd);
        if (rename(tmp.c_str(), path.c_str()) != 0) { unlink(tmp.c_str()); return false; }
        return tryOpen();
    }
    void run(Team &team, const float *x, float *out) const {
        alignas(64) int8_t q[2048];
        float d;
        kirin_npu::quantizeVecToI8_NEON(x, q, d, 2048);
        team.run(kGroups4, 32, [&](int a4, int b4) {
            const int8x16_t mF0 = vdupq_n_s8(-16);
            for (int g4 = a4; g4 < b4; ++g4) {
                const Blk4 *blk = blks + size_t(g4) * kNg;
                float32x4_t fsum = vdupq_n_f32(0);
                for (int g = 0; g < kNg; ++g, ++blk) {
                    __builtin_prefetch(blk + 4, 0, 0);
                    int j = g * 32;
                    auto a0 = vld1q_s8(q + j), a1 = vld1q_s8(q + j + 16);
                    auto pk0 = vld1q_s8(reinterpret_cast<const int8_t *>(blk->p[0]));
                    auto pk1 = vld1q_s8(reinterpret_cast<const int8_t *>(blk->p[1]));
                    auto pk2 = vld1q_s8(reinterpret_cast<const int8_t *>(blk->p[2]));
                    auto pk3 = vld1q_s8(reinterpret_cast<const int8_t *>(blk->p[3]));
                    // 1-cycle shift/mask sign-extend (Kirin 9050 v6.3 trick: 2 ops instead of 4!)
                    auto u0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshlq_n_s8(pk0, 4), a0), vandq_s8(pk0, mF0), a1);
                    auto u1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshlq_n_s8(pk1, 4), a0), vandq_s8(pk1, mF0), a1);
                    auto u2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshlq_n_s8(pk2, 4), a0), vandq_s8(pk2, mF0), a1);
                    auto u3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshlq_n_s8(pk3, 4), a0), vandq_s8(pk3, mF0), a1);
                    int32x4_t p0123 = vpaddq_s32(vpaddq_s32(u0, u1), vpaddq_s32(u2, u3));
                    fsum = vfmaq_f32(fsum, vcvtq_f32_s32(p0123), vcvt_f32_f16(vld1_f16(blk->s)));
                }
                vst1q_f32(out + g4 * 4, vmulq_f32(vmulq_n_f32(fsum, d), vld1q_f32(scales + g4 * 4)));
            }
        });
    }
};
struct Projections;
inline Projections* projections=nullptr;
struct Projections{
    std::unordered_map<ggml_tensor*,DenseW8> weights;
    bool useW4=false;
    bool useHeadQ4=false;
    std::string headDir;
    HeadQ4 headQ4;
    ~Projections(){if(projections==this)projections=nullptr;}
};
// Zero-extra-RAM 8-core LM Head matvec using activeMoe->team (Q4Block4 mmap if enabled, else bit-exact Q6_K).
struct FastHead {
    static void run(ggml_tensor*dst,int ith,int nth,void*arg){
        if(ith)return;
        auto *w=static_cast<const ggml_tensor*>(arg);
        auto *x=dst->src[0];
        const int n=int(w->ne[1]),k=int(w->ne[0]);
        const size_t rowStride=w->nb[1];
        const char *base=(const char*)w->data;
        float *out=(float*)dst->data;
        alignas(64) uint8_t q8k[4096];
        quantize_row_q8_K((const float*)x->data,q8k,k);
        const int activeN=std::min(n,248044);
        if(projections&&projections->useHeadQ4&&projections->headQ4.ensureAndMap(projections->headDir,w,activeMoe->team)){
            projections->headQ4.run(activeMoe->team,(const float*)x->data,out);
        }else{
            activeMoe->team.run(activeN,64,[&](int lo,int hi){
                for(int r=lo;r<hi;r++){
                    if(r+4<hi)__builtin_prefetch(base+size_t(r+4)*rowStride,0,0);
                    ggml_vec_dot_q6_K_q8_K(k,out+r,0,base+size_t(r)*rowStride,0,q8k,0,1);
                }
            });
        }
        for(int r=activeN;r<n;r++)out[r]=-1e30f;
        for(int id:{248102,248103,248104,248114,248116,248143}){
            if(id<n)ggml_vec_dot_q6_K_q8_K(k,out+id,0,base+size_t(id)*rowStride,0,q8k,0,1);
        }
    }
};
}
ggml_tensor*o55_dense_build(ggml_context*ctx,ggml_tensor*w,ggml_tensor*x){
    using namespace o55;
    if(!projections||!activeMoe||!w->data||w->op!=GGML_OP_NONE||
       !(w->type==GGML_TYPE_Q4_K||w->type==GGML_TYPE_Q6_K)||
       w->ne[0]<512||w->ne[0]>4096||w->ne[1]<512||w->ne[1]>8192||
       w->ne[1]%16||!ggml_is_matrix(w)||!ggml_is_contiguous(w)||
       ggml_nrows(x)>20||x->type!=GGML_TYPE_F32||x->ne[0]!=w->ne[0]||!ggml_is_contiguous(x))
        return ggml_mul_mat(ctx,w,x);
    auto&l=projections->weights[w];
    if(!l.data&&!l.w4)l.init(w,activeMoe->team,projections->useW4&&w->type==GGML_TYPE_Q4_K);
    ggml_tensor*args[]={x};
    return ggml_custom_4d(ctx,GGML_TYPE_F32,l.n,x->ne[1],x->ne[2],x->ne[3],
                          args,1,DenseW8::run,GGML_N_TASKS_MAX,&l);
}
ggml_tensor*o55_head_mm(ggml_context*ctx,ggml_tensor*w,ggml_tensor*x){
    using namespace o55;
    if(!activeMoe||!w||!x||!w->data||w->type!=GGML_TYPE_Q6_K||x->type!=GGML_TYPE_F32||
       w->ne[0]!=2048||w->ne[1]!=248168||ggml_nrows(x)!=1||!ggml_is_contiguous(x))
        return nullptr;
    ggml_tensor*args[]={x};
    auto*node=ggml_custom_4d(ctx,GGML_TYPE_F32,w->ne[1],x->ne[1],x->ne[2],x->ne[3],
                             args,1,FastHead::run,1,w);
    ggml_set_name(node,"o55.head_q6k");
    return node;
}
bool o55_raw_dense(){return o55::projections!=nullptr;}

// The explicit dependency on the routed result is the completion fence.
// Keep the standard graph for any other weight layout or execution mode.
ggml_tensor*o55_shared_pair(ggml_context*ctx,ggml_tensor*moe,ggml_tensor*gate,ggml_tensor*up,ggml_tensor*down,int il){
    using namespace o55;
    if(!projections||!activeMoe||!activeMoe->pairEnabled||il<0||il>=40||
       moe->op!=GGML_OP_CUSTOM||!moe->src[2]||moe->ne[1]>20)return nullptr;
    for(auto w:{gate,up})if(!w||!w->data||w->op!=GGML_OP_NONE||w->type!=GGML_TYPE_Q4_K||
            w->ne[0]!=2048||w->ne[1]!=512||!ggml_is_matrix(w)||!ggml_is_contiguous(w))return nullptr;
    if(!down||down->op!=GGML_OP_NONE||!down->data||down->ne[0]!=512||down->ne[1]!=2048||
       !(down->type==GGML_TYPE_Q4_K||down->type==GGML_TYPE_Q6_K)||
       !ggml_is_matrix(down)||!ggml_is_contiguous(down))return nullptr;
    auto &g=projections->weights[gate],&u=projections->weights[up];
    if(!g.data)g.init(gate,activeMoe->team,false);
    if(!u.data)u.init(up,activeMoe->team,false);
    auto &l=activeMoe->layers[il];
    l.gate=g.data.get();l.up=u.data.get();
    l.gs=g.scales.data();l.us=u.scales.data();
    auto &proj=projections->weights[down];
    if(!proj.data)proj.init(down,activeMoe->team,false);
    proj.sharedInput=l.activation;
    ggml_tensor*args[]={moe};
    if(activeMoe->overlapDown){
        l.down=proj.data.get();l.ds=proj.scales.data();
        return ggml_custom_4d(ctx,GGML_TYPE_F32,2048,moe->ne[1],1,1,args,1,
                              Moe::collectDown,GGML_N_TASKS_MAX,activeMoe);
    }
    auto out=ggml_custom_4d(ctx,GGML_TYPE_F32,2048,moe->ne[1],1,1,args,1,DenseW8::run,GGML_N_TASKS_MAX,&proj);
    return out;
}
