#pragma once
#include "moe.hpp"
#include "dense_npu.hpp"
#include "smmla.hpp"
#include <unordered_map>
#include <sys/mman.h>

extern "C" {
void quantize_row_q8_K(const float *x, void *y, int64_t k);
void ggml_vec_dot_q6_K_q8_K(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
}

namespace o55 {
// SMMLA-native paired 8-column x 32-K group-32 two's-complement INT4 block (144 bytes vs 256 bytes W8).
// Layout: s[8] (__fp16 group scales pre-divided by 16), p[4][32] where p[rp][0..15] packs row pair
// (2*rp, 2*rp+1) for k0..k15 (lo nibble = k0..k7, hi nibble = k8..k15), and p[rp][16..31] packs
// k16..k31 (lo = k16..k23, hi = k24..k31). Unpacks with 1-cycle shift/mask (ZERO vcombine, ZERO vsub)
// and feeds BOTH m>1 SMMLA (vmmlaq_s32) and m=1 SDOT (vdotq_s32) with ZERO activation permutation!
struct W4Block8 {
    __fp16 s[8];
    uint8_t p[4][32];
};
static_assert(sizeof(W4Block8) == 144, "W4Block8 size");

// Single shared quantization scratch across all DenseW8 matrices (~200 KB total vs 20 MB per-matrix!).
struct DenseScratch {
    alignas(64) int8_t qBuf[40*4096];
    alignas(64) int8_t qDup[2*4096];
    float qScale[40];
};
inline DenseScratch &denseScratch() {
    static DenseScratch s{};
    return s;
}

// Pack eight output rows together in SMMLA order (INT8 or SMMLA-native 1-cycle group-32 INT4).
struct DenseW8 {
    int k=0,n=0;
    const float *sharedInput=nullptr;
    std::atomic<int> qPair{0},qDone{0},column{0},finished{0};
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
                            float gs=(gmax>0.f&&rsc>0.f)?(gmax/(7.f*16.f*rsc)):0.f;
                            float inv=(gmax>0.f)?(7.f/gmax):0.f;
                            dst[g].s[r]=__fp16(gs);
                            uint8_t *p0=dst[g].p[r>>1]+((r&1)?8:0);
                            uint8_t *p1=p0+16;
                            for(int t=0;t<8;t++){
                                int q0=std::max(-8,std::min(7,int(std::lrintf(src[t]*inv))));
                                int q1=std::max(-8,std::min(7,int(std::lrintf(src[t+8]*inv))));
                                p0[t]=uint8_t((q0&0x0F)|((q1&0x0F)<<4));
                            }
                            for(int t=0;t<8;t++){
                                int q0=std::max(-8,std::min(7,int(std::lrintf(src[t+16]*inv))));
                                int q1=std::max(-8,std::min(7,int(std::lrintf(src[t+24]*inv))));
                                p1[t]=uint8_t((q0&0x0F)|((q1&0x0F)<<4));
                            }
                        }
                    }
                }
            });
            // Release now-unused mmap pages of thinker.gguf for this packed tensor (interior pages only).
            {
                const uintptr_t ps = 4096u;
                uintptr_t lo = (uintptr_t(w->data) + ps - 1u) & ~(ps - 1u);
                uintptr_t hi = (uintptr_t(w->data) + ggml_nbytes(w)) & ~(ps - 1u);
                if (hi > lo) madvise((void*)lo, hi - lo, MADV_DONTNEED);
            }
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
        {
            const uintptr_t ps = 4096u;
            uintptr_t lo = (uintptr_t(w->data) + ps - 1u) & ~(ps - 1u);
            uintptr_t hi = (uintptr_t(w->data) + ggml_nbytes(w)) & ~(ps - 1u);
            if (hi > lo) madvise((void*)lo, hi - lo, MADV_DONTNEED);
        }
    }
    template<int Pairs>void tile(const int8_t*activ,const float*scale,float*y,int first,int last,int rows)const{
        smmlaTile<Pairs>(data.get(),scales.data(),k,n,activ,scale,y,first,last,rows);
    }
    // L1D-blocked 1-cycle two's-complement 4-bit SMMLA prefill for one 8-column strip:
    // Unpacks each W4Block8 row-pair ONCE and reuses across up to Pairs=4 (8 rows!) in <= 27 V-regs
    // (zero stack spills!), while caller loops col outer so the 9-18 KB 8-col W4 strip stays 100% L1D-hot!
    template<int Pairs>void tileW4Col8(const int8_t*activ,const float*scale,float*y,int col,int rows)const{
        const int ng=k/32;
        const float *sc=scales.data();
        const int8x16_t mF0=vdupq_n_s8(-16);
        const W4Block8 *blk=w4.get()+size_t(col/8)*ng;
        float32x4_t f0[Pairs*2]{},f1[Pairs*2]{};
        for(int g=0;g<ng;g++,blk++){
            __builtin_prefetch(blk+4,0,0);
            const int off=g*64;
            float16x8_t hs=vld1q_f16(blk->s);
            auto evalHalf=[&](int rpA,int rpB,float32x4_t gs,float32x4_t acc[Pairs*2]){
                int8x16_t pkA0=vld1q_s8((const int8_t*)blk->p[rpA]);
                int8x16_t pkA1=vld1q_s8((const int8_t*)(blk->p[rpA]+16));
                int8x16_t w0=vshlq_n_s8(pkA0,4),w1=vandq_s8(pkA0,mF0);
                int8x16_t w2=vshlq_n_s8(pkA1,4),w3=vandq_s8(pkA1,mF0);
                int32x4_t c0[Pairs];
#pragma unroll
                for(int p=0;p<Pairs;p++){
                    const int8_t *ap=activ+p*2*k+off;
                    int32x4_t c=vmmlaq_s32(vdupq_n_s32(0),vld1q_s8(ap),w0);
                    c=vmmlaq_s32(c,vld1q_s8(ap+16),w1);
                    c=vmmlaq_s32(c,vld1q_s8(ap+32),w2);
                    c0[p]=vmmlaq_s32(c,vld1q_s8(ap+48),w3);
                }
                int8x16_t pkB0=vld1q_s8((const int8_t*)blk->p[rpB]);
                int8x16_t pkB1=vld1q_s8((const int8_t*)(blk->p[rpB]+16));
                w0=vshlq_n_s8(pkB0,4);w1=vandq_s8(pkB0,mF0);
                w2=vshlq_n_s8(pkB1,4);w3=vandq_s8(pkB1,mF0);
#pragma unroll
                for(int p=0;p<Pairs;p++){
                    const int8_t *ap=activ+p*2*k+off;
                    int32x4_t c1=vmmlaq_s32(vdupq_n_s32(0),vld1q_s8(ap),w0);
                    c1=vmmlaq_s32(c1,vld1q_s8(ap+16),w1);
                    c1=vmmlaq_s32(c1,vld1q_s8(ap+32),w2);
                    c1=vmmlaq_s32(c1,vld1q_s8(ap+48),w3);
                    acc[2*p]  =vfmaq_f32(acc[2*p],  vcvtq_f32_s32(vcombine_s32(vget_low_s32(c0[p]), vget_low_s32(c1))), gs);
                    acc[2*p+1]=vfmaq_f32(acc[2*p+1],vcvtq_f32_s32(vcombine_s32(vget_high_s32(c0[p]),vget_high_s32(c1))),gs);
                }
            };
            evalHalf(0,1,vcvt_f32_f16(vget_low_f16(hs)),f0);
            evalHalf(2,3,vcvt_f32_f16(vget_high_f16(hs)),f1);
        }
        float32x4_t vs0=vld1q_f32(sc+col),vs1=vld1q_f32(sc+col+4);
        for(int r=0;r<rows;r++){
            vst1q_f32(y+r*n+col,  vmulq_n_f32(vmulq_f32(f0[r],vs0),scale[r]));
            vst1q_f32(y+r*n+col+4,vmulq_n_f32(vmulq_f32(f1[r],vs1),scale[r]));
        }
    }
    // 1-cycle two's-complement 4-bit SDOT matvec for m=1 AR decode (pre-duplicated qDup eliminates
    // 16k+ vcombine_s8/matrix; 2x K-group unrolled for peak LPDDR BW).
    void vec1W4Dup(const int8_t*qDup,float s0,float*y,int first,int last)const{
        const int ng=k/32;
        const float *sc=scales.data();
        const int8x16_t mF0=vdupq_n_s8(-16);
        for(int col=first;col<last;col+=8){
            const W4Block8 *blk=w4.get()+size_t(col/8)*ng;
            float32x4_t f0=vdupq_n_f32(0),f1=vdupq_n_f32(0);
            float32x4_t f2=vdupq_n_f32(0),f3=vdupq_n_f32(0);
            int g=0;
            for(;g+2<=ng;g+=2,blk+=2){
                __builtin_prefetch(blk+6,0,0);
                __builtin_prefetch(blk+7,0,0);
                const int8_t *xp0=qDup+g*64;
                int8x16_t a0=vld1q_s8(xp0),a1=vld1q_s8(xp0+16),a2=vld1q_s8(xp0+32),a3=vld1q_s8(xp0+48);
                auto dotPair=[&](const W4Block8 *b,int rp,int8x16_t p0,int8x16_t p1,int8x16_t p2,int8x16_t p3)->int32x4_t{
                    int8x16_t pkA=vld1q_s8((const int8_t*)b->p[rp]);
                    int8x16_t pkB=vld1q_s8((const int8_t*)(b->p[rp]+16));
                    int32x4_t c=vdotq_s32(vdupq_n_s32(0),vshlq_n_s8(pkA,4),p0);
                    c=vdotq_s32(c,vandq_s8(pkA,mF0),p1);
                    c=vdotq_s32(c,vshlq_n_s8(pkB,4),p2);
                    return vdotq_s32(c,vandq_s8(pkB,mF0),p3);
                };
                int32x4_t c0=dotPair(blk,0,a0,a1,a2,a3),c1=dotPair(blk,1,a0,a1,a2,a3);
                int32x4_t c2=dotPair(blk,2,a0,a1,a2,a3),c3=dotPair(blk,3,a0,a1,a2,a3);
                float16x8_t hs0=vld1q_f16(blk->s);
                f0=vfmaq_f32(f0,vcvtq_f32_s32(vpaddq_s32(c0,c1)),vcvt_f32_f16(vget_low_f16(hs0)));
                f1=vfmaq_f32(f1,vcvtq_f32_s32(vpaddq_s32(c2,c3)),vcvt_f32_f16(vget_high_f16(hs0)));

                const int8_t *xp1=xp0+64;
                int8x16_t b0=vld1q_s8(xp1),b1=vld1q_s8(xp1+16),b2=vld1q_s8(xp1+32),b3=vld1q_s8(xp1+48);
                int32x4_t d0=dotPair(blk+1,0,b0,b1,b2,b3),d1=dotPair(blk+1,1,b0,b1,b2,b3);
                int32x4_t d2=dotPair(blk+1,2,b0,b1,b2,b3),d3=dotPair(blk+1,3,b0,b1,b2,b3);
                float16x8_t hs1=vld1q_f16((blk+1)->s);
                f2=vfmaq_f32(f2,vcvtq_f32_s32(vpaddq_s32(d0,d1)),vcvt_f32_f16(vget_low_f16(hs1)));
                f3=vfmaq_f32(f3,vcvtq_f32_s32(vpaddq_s32(d2,d3)),vcvt_f32_f16(vget_high_f16(hs1)));
            }
            f0=vaddq_f32(f0,f2); f1=vaddq_f32(f1,f3);
            for(;g<ng;g++,blk++){
                const int8_t *xp=qDup+g*64;
                int8x16_t a0=vld1q_s8(xp),a1=vld1q_s8(xp+16),a2=vld1q_s8(xp+32),a3=vld1q_s8(xp+48);
                auto dotPair=[&](int rp)->int32x4_t{
                    int8x16_t pkA=vld1q_s8((const int8_t*)blk->p[rp]);
                    int8x16_t pkB=vld1q_s8((const int8_t*)(blk->p[rp]+16));
                    int32x4_t c=vdotq_s32(vdupq_n_s32(0),vshlq_n_s8(pkA,4),a0);
                    c=vdotq_s32(c,vandq_s8(pkA,mF0),a1);
                    c=vdotq_s32(c,vshlq_n_s8(pkB,4),a2);
                    return vdotq_s32(c,vandq_s8(pkB,mF0),a3);
                };
                int32x4_t c0=dotPair(0),c1=dotPair(1),c2=dotPair(2),c3=dotPair(3);
                float16x8_t hs=vld1q_f16(blk->s);
                f0=vfmaq_f32(f0,vcvtq_f32_s32(vpaddq_s32(c0,c1)),vcvt_f32_f16(vget_low_f16(hs)));
                f1=vfmaq_f32(f1,vcvtq_f32_s32(vpaddq_s32(c2,c3)),vcvt_f32_f16(vget_high_f16(hs)));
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
            std::vector<int8_t> v1d(2*k);
            for(int i=0;i<k;i++)v1[i]=a[(i/8)*16+(i%8)];
            for(int i=0;i<k;i+=8){
                int8x8_t x0=vld1_s8(v1.data()+i);
                vst1q_s8(v1d.data()+i*2,vcombine_s8(x0,x0));
            }
            for(int block:{0,n-8}){
                tileW4Col8<4>(a.data(),coeff,out.data(),block,8);
                vec1W4Dup(v1d.data(),coeff[0],out1.data(),block,block+8);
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
        auto &scr=denseScratch();
        int k=self.k,n=self.n,m=ggml_nrows(dst);
        const float*src=self.sharedInput?self.sharedInput:(const float*)dst->src[0]->data;
        if(m==1){
            if(ith==0){
                kirin_npu::quantizeVecToI8_NEON(src,scr.qBuf,scr.qScale[0],k);
                if(self.w4){
                    for(int i=0;i<k;i+=8){
                        int8x8_t x0=vld1_s8(scr.qBuf+i);
                        vst1q_s8(scr.qDup+i*2,vcombine_s8(x0,x0));
                    }
                }
                self.qDone.store(1,std::memory_order_release);
            }else{
                while(self.qDone.load(std::memory_order_acquire)==0)asm volatile("yield");
            }
            const int width=(n>=1024)?32:16;
            int first=self.column.fetch_add(width,std::memory_order_relaxed);
            while(first<n){
                if(self.w4)self.vec1W4Dup(scr.qDup,scr.qScale[0],(float*)dst->data,first,std::min(n,first+width));
                else self.vec1(scr.qBuf,scr.qScale[0],(float*)dst->data,first,std::min(n,first+width));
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
                    if(r+j<m)kirin_npu::quantizeVecToI8_NEON(src+(r+j)*k,row[j],scr.qScale[r+j],k);
                    else memset(row[j],0,k);
                }
                for(int i=0;i<k;i+=8)
                    vst1q_s8(scr.qBuf+r*k+i*2,vcombine_s8(vld1_s8(row[0]+i),vld1_s8(row[1]+i)));
                self.qDone.fetch_add(1,std::memory_order_release);
            }
            while(self.qDone.load(std::memory_order_acquire)<pairs)asm volatile("yield");
            const int width=32;
            int first=self.column.fetch_add(width,std::memory_order_relaxed);
            while(first<n){
                int last=std::min(n,first+width);
                if(self.w4){
                    // L1D-blocked outer-col loop: each 8-col W4 strip (9-18 KB) stays 100% in L1D
                    // across all 8-row (Pairs=4) chunks, cutting LPDDR reads 4-9x on m=15..36!
                    for(int col=first;col<last;col+=8){
                        for(int t=0;t<m;t+=8){
                            int rows=std::min(8,m-t);
                            auto out=(float*)dst->data+t*n;
                            if(rows<=2)self.tileW4Col8<1>(scr.qBuf+t*k,scr.qScale+t,out,col,rows);
                            else if(rows<=4)self.tileW4Col8<2>(scr.qBuf+t*k,scr.qScale+t,out,col,rows);
                            else if(rows<=6)self.tileW4Col8<3>(scr.qBuf+t*k,scr.qScale+t,out,col,rows);
                            else self.tileW4Col8<4>(scr.qBuf+t*k,scr.qScale+t,out,col,rows);
                        }
                    }
                }else for(int t=0;t<m;t+=10){
                    int rows=std::min(10,m-t);
                    auto out=(float*)dst->data+t*n;
                    if(rows<=2)self.tile<1>(scr.qBuf+t*k,scr.qScale+t,out,first,last,rows);
                    else if(rows<=4)self.tile<2>(scr.qBuf+t*k,scr.qScale+t,out,first,last,rows);
                    else if(rows<=6)self.tile<3>(scr.qBuf+t*k,scr.qScale+t,out,first,last,rows);
                    else if(rows<=8)self.tile<4>(scr.qBuf+t*k,scr.qScale+t,out,first,last,rows);
                    else self.tile<5>(scr.qBuf+t*k,scr.qScale+t,out,first,last,rows);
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
    std::atomic<bool> advising{false};
    double lastAdviseMs = -1e9;
    ~HeadQ4() {
        while (advising.load(std::memory_order_acquire)) std::this_thread::yield();
        closeMap();
    }
    void adviseWillNeedAsync(double minIntervalMs = 5000.0) {
        if (!mapped || mapped == MAP_FAILED) return;
        double t = now();
        if (t - lastAdviseMs < minIntervalMs) return;
        bool expected = false;
        if (!advising.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) return;
        lastAdviseMs = t;
        void *ptr = mapped;
        std::thread([this, ptr]() {
            madvise(ptr, kTotalBytes, MADV_WILLNEED);
            advising.store(false, std::memory_order_release);
        }).detach();
    }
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
            madvise(m, kTotalBytes, MADV_WILLNEED);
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
    void runRange(const int8_t *q, float d, float *out, int a4, int b4) const {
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
                auto u0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshlq_n_s8(pk0, 4), a0), vandq_s8(pk0, mF0), a1);
                auto u1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshlq_n_s8(pk1, 4), a0), vandq_s8(pk1, mF0), a1);
                auto u2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshlq_n_s8(pk2, 4), a0), vandq_s8(pk2, mF0), a1);
                auto u3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshlq_n_s8(pk3, 4), a0), vandq_s8(pk3, mF0), a1);
                int32x4_t p0123 = vpaddq_s32(vpaddq_s32(u0, u1), vpaddq_s32(u2, u3));
                fsum = vfmaq_f32(fsum, vcvtq_f32_s32(p0123), vcvt_f32_f16(vld1_f16(blk->s)));
            }
            vst1q_f32(out + g4 * 4, vmulq_f32(vmulq_n_f32(fsum, d), vld1q_f32(scales + g4 * 4)));
        }
    }
    void run(Team &team, const float *x, float *out) const {
        alignas(64) int8_t q[2048];
        float d;
        kirin_npu::quantizeVecToI8_NEON(x, q, d, 2048);
        team.run(kGroups4, 32, [&](int a4, int b4) { runRange(q, d, out, a4, b4); });
    }
};
struct Projections;
inline Projections* projections=nullptr;
struct Projections{
    std::unordered_map<ggml_tensor*,DenseW8> weights;
    std::unique_ptr<DenseBankNpu> denseNpu;
    bool useW4=false;
    bool useHeadQ4=false;
    std::string headDir;
    HeadQ4 headQ4;
    ~Projections(){if(projections==this)projections=nullptr;}
};
// Zero-extra-RAM LM Head running DIRECTLY on existing GGML workers (no idle GGML spin-barrier
// + no second threadpool wakeup!): lock-free fetch_add work-stealing on Q4Block4 mmap or Q6_K.
struct FastHead {
    struct State {
        alignas(64) int8_t q[2048]{};
        alignas(64) uint8_t q8k[4096]{};
        float d = 0.f;
        bool useQ4 = false;
        std::atomic<int> ready{0}, cur{0}, fin{0};
    };
    static State &state() {
        static State s;
        return s;
    }
    static void run(ggml_tensor*dst,int ith,int nth,void*arg){
        auto &st = state();
        auto *w = static_cast<const ggml_tensor*>(arg);
        auto *x = dst->src[0];
        const int n = int(w->ne[1]), k = int(w->ne[0]);
        const size_t rowStride = w->nb[1];
        const char *base = (const char*)w->data;
        float *out = (float*)dst->data;
        const int activeN = std::min(n, 248044);
        if (ith == 0) {
            st.useQ4 = (projections && projections->useHeadQ4 &&
                        projections->headQ4.ensureAndMap(projections->headDir, w, activeMoe->team));
            if (st.useQ4) {
                kirin_npu::quantizeVecToI8_NEON((const float*)x->data, st.q, st.d, 2048);
            }
            quantize_row_q8_K((const float*)x->data, st.q8k, k);
            st.ready.store(1, std::memory_order_release);
        } else {
            while (st.ready.load(std::memory_order_acquire) == 0) asm volatile("yield");
        }
        if (st.useQ4) {
            const int total = HeadQ4::kGroups4;
            for (;;) {
                int lo = st.cur.fetch_add(64, std::memory_order_relaxed);
                if (lo >= total) break;
                projections->headQ4.runRange(st.q, st.d, out, lo, std::min(total, lo + 64));
            }
        } else {
            for (;;) {
                int lo = st.cur.fetch_add(128, std::memory_order_relaxed);
                if (lo >= activeN) break;
                int hi = std::min(activeN, lo + 128);
                for (int r = lo; r < hi; r++) {
                    if (r + 4 < hi) __builtin_prefetch(base + size_t(r + 4) * rowStride, 0, 0);
                    ggml_vec_dot_q6_K_q8_K(k, out + r, 0, base + size_t(r) * rowStride, 0, st.q8k, 0, 1);
                }
            }
        }
        if (ith == 0) {
            for (int r = activeN; r < n; r++) out[r] = -1e30f;
            for (int id : {248102, 248103, 248104, 248114, 248116, 248143}) {
                if (id < n) ggml_vec_dot_q6_K_q8_K(k, out + id, 0, base + size_t(id) * rowStride, 0, st.q8k, 0, 1);
            }
        }
        if (st.fin.fetch_add(1, std::memory_order_acq_rel) + 1 == nth) {
            st.ready.store(0, std::memory_order_relaxed);
            st.cur.store(0, std::memory_order_relaxed);
            st.fin.store(0, std::memory_order_relaxed);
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
       ggml_nrows(x)>40||x->type!=GGML_TYPE_F32||x->ne[0]!=w->ne[0]||!ggml_is_contiguous(x))
        return ggml_mul_mat(ctx,w,x);
    if(projections->denseNpu&&projections->denseNpu->ready){
        if(auto*ent=projections->denseNpu->registerOrGet(w,x)){
            if(ggml_nrows(x)>=projections->denseNpu->activeMinRows){
                ggml_tensor*args[]={x};
                return ggml_custom_4d(ctx,GGML_TYPE_F32,ent->n,x->ne[1],x->ne[2],x->ne[3],
                                      args,1,DenseBankNpu::run,GGML_N_TASKS_MAX,ent);
            }
        }
    }
    auto&l=projections->weights[w];
    // On Kirin 9050 (DenseOmokNpu handles Prefill), pack all Q4_K + large Q6_K as W4Block8 for fast m=1 AR & low RAM.
    // On Kirin 9035 (12 GB, CPU Prefill), pack only huge n>=4096 Q4_K projections (in_proj_qkv/z) as W4Block8 (-330 MB
    // AnonRSS preventing Camera-ON LMK) while keeping all out_proj/wo/wk/wv + Q6_K at full-speed DenseW8 SMMLA!
    const bool useW4Here = projections->useW4 && (
        kirin_npu::isKirin9035()
            ? (w->type==GGML_TYPE_Q4_K && w->ne[1]>=4096)
            : (w->type==GGML_TYPE_Q4_K || (kirin_npu::isKirin9050() && w->type==GGML_TYPE_Q6_K && w->ne[0]>=1024 && w->ne[1]>=1024)));
    if(!l.data&&!l.w4)l.init(w,activeMoe->team,useW4Here);
    ggml_tensor*args[]={x};
    return ggml_custom_4d(ctx,GGML_TYPE_F32,l.n,x->ne[1],x->ne[2],x->ne[3],
                          args,1,DenseW8::run,GGML_N_TASKS_MAX,&l);
}
ggml_tensor*o55_head_mm(ggml_context*ctx,ggml_tensor*w,ggml_tensor*x){
    using namespace o55;
    if(!activeMoe||!w||!x||!w->data||w->type!=GGML_TYPE_Q6_K||x->type!=GGML_TYPE_F32||
       w->ne[0]!=2048||w->ne[1]!=248168||ggml_nrows(x)!=1||!ggml_is_contiguous(x))
        return nullptr;
    if(!activeMoe->headTensor)activeMoe->headTensor=w;
    ggml_tensor*args[]={x};
    auto*node=ggml_custom_4d(ctx,GGML_TYPE_F32,w->ne[1],x->ne[1],x->ne[2],x->ne[3],
                             args,1,FastHead::run,GGML_N_TASKS_MAX,w);
    ggml_set_name(node,"o55.head_q6k");
    return node;
}
bool o55_raw_dense(){return o55::projections!=nullptr;}

// The explicit dependency on the routed result is the completion fence.
// Keep the standard graph for any other weight layout or execution mode.
ggml_tensor*o55_shared_pair(ggml_context*ctx,ggml_tensor*moe,ggml_tensor*gate,ggml_tensor*up,ggml_tensor*down,int il){
    using namespace o55;
    if(!projections||!activeMoe||!activeMoe->pairEnabled||il<0||il>=40||
       moe->op!=GGML_OP_CUSTOM||!moe->src[2]||moe->ne[1]>40)return nullptr;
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
    proj.sharedInput=activeMoe->sharedAct;
    ggml_tensor*args[]={moe};
    if(activeMoe->overlapDown){
        l.down=proj.data.get();l.ds=proj.scales.data();
        return ggml_custom_4d(ctx,GGML_TYPE_F32,2048,moe->ne[1],1,1,args,1,
                              Moe::collectDown,GGML_N_TASKS_MAX,activeMoe);
    }
    auto out=ggml_custom_4d(ctx,GGML_TYPE_F32,2048,moe->ne[1],1,1,args,1,DenseW8::run,GGML_N_TASKS_MAX,&proj);
    return out;
}
