#pragma once
#include "flow.hpp"
namespace o55 {
// HiFT inputs are [frames, channels], stride 1, with dilation applied to
// time. Consume these rows directly instead of expanding a K x time matrix.
// Keep an 8-channel tile live across time, widening partial sums every
// 16 input channels to avoid long FP16 reduction chains.
struct Conv{
    static void run(ggml_tensor*dst,int ith,int nth,void*userdata){
        auto &ctx=*static_cast<Flow::DirectConvCtx*>(userdata);
        auto &flow=*ctx.flow;
        auto x=dst->src[0],w=dst->src[1],bias=dst->src[2];
        const int taps=w->ne[0],cin=w->ne[1],frames=dst->ne[0],cout=dst->ne[1];
        const int dilation=taps==1?1:(x->ne[0]-frames)/(taps-1);
        const size_t xStride=x->nb[1]/4;
        const size_t inElems=size_t(xStride)*(cin-1)+frames+(taps-1)*dilation;
        // Cooperatively convert float32 input to FP16 ONCE (eliminates cout/8x
        // redundant conversions and halves input DRAM bandwidth).
        const float *in=(const float*)x->data;
        __fp16 *xh=flow.convHalf.data();
        const size_t chunk=((inElems/8+nth-1)/nth)*8;
        const size_t b0=std::min(inElems,size_t(ith)*chunk);
        const size_t b1=std::min(inElems,b0+chunk);
        size_t i0=b0;
        for(;i0+8<=b1;i0+=8)
            vst1q_f16(xh+i0,vcombine_f16(vcvt_f16_f32(vld1q_f32(in+i0)),vcvt_f16_f32(vld1q_f32(in+i0+4))));
        for(;i0<b1;i0++)xh[i0]=in[i0];
        flow.convPackDone.fetch_add(1,std::memory_order_release);
        while(flow.convPackDone.load(std::memory_order_acquire)<nth)asm volatile("yield");
        auto *p=ctx.w;
        auto *out=(float*)dst->data;
        const float *bp=(const float*)bias->data;
        const int tiles=(frames+127)/128;
        const int totalBlocks=(cout/8)*tiles;
        for(;;){
            int block=flow.convJob.fetch_add(1,std::memory_order_relaxed);
            if(block>=totalBlocks)break;
            int col=8*(block/tiles),start=(block%tiles)*128,end=std::min(frames,start+128);
            auto *wb=p+size_t(col)*cin*taps;
            int t=start;
            // Fast 8x16 path: 2x weight reuse per load, zero tail branches.
            for(;t+16<=end;t+=16){
                float32x4_t lo0[8],hi0[8],lo1[8],hi1[8];
#pragma unroll
                for(int i=0;i<8;i++)lo0[i]=hi0[i]=lo1[i]=hi1[i]=vdupq_n_f32(bp[col+i]);
                for(int c=0;c<cin;c+=16){
                    float16x8_t a0[8]{},a1[8]{};
                    for(int k=c;k<c+16;k++){
                        const __fp16 *row=xh+size_t(k)*xStride+t;
                        for(int j=0;j<taps;j++){
                            auto h=vld1q_f16(wb+(k*taps+j)*8);
                            const __fp16 *v=row+j*dilation;
                            auto b0v=vld1q_f16(v),b1v=vld1q_f16(v+8);
                            a0[0]=vfmaq_laneq_f16(a0[0],b0v,h,0);a1[0]=vfmaq_laneq_f16(a1[0],b1v,h,0);
                            a0[1]=vfmaq_laneq_f16(a0[1],b0v,h,1);a1[1]=vfmaq_laneq_f16(a1[1],b1v,h,1);
                            a0[2]=vfmaq_laneq_f16(a0[2],b0v,h,2);a1[2]=vfmaq_laneq_f16(a1[2],b1v,h,2);
                            a0[3]=vfmaq_laneq_f16(a0[3],b0v,h,3);a1[3]=vfmaq_laneq_f16(a1[3],b1v,h,3);
                            a0[4]=vfmaq_laneq_f16(a0[4],b0v,h,4);a1[4]=vfmaq_laneq_f16(a1[4],b1v,h,4);
                            a0[5]=vfmaq_laneq_f16(a0[5],b0v,h,5);a1[5]=vfmaq_laneq_f16(a1[5],b1v,h,5);
                            a0[6]=vfmaq_laneq_f16(a0[6],b0v,h,6);a1[6]=vfmaq_laneq_f16(a1[6],b1v,h,6);
                            a0[7]=vfmaq_laneq_f16(a0[7],b0v,h,7);a1[7]=vfmaq_laneq_f16(a1[7],b1v,h,7);
                        }
                    }
#pragma unroll
                    for(int r=0;r<8;r++){
                        lo0[r]=vaddq_f32(lo0[r],vcvt_f32_f16(vget_low_f16(a0[r])));
                        hi0[r]=vaddq_f32(hi0[r],vcvt_f32_f16(vget_high_f16(a0[r])));
                        lo1[r]=vaddq_f32(lo1[r],vcvt_f32_f16(vget_low_f16(a1[r])));
                        hi1[r]=vaddq_f32(hi1[r],vcvt_f32_f16(vget_high_f16(a1[r])));
                    }
                }
#pragma unroll
                for(int r=0;r<8;r++){
                    float *dstR=out+size_t(col+r)*frames+t;
                    vst1q_f32(dstR,lo0[r]);vst1q_f32(dstR+4,hi0[r]);
                    vst1q_f32(dstR+8,lo1[r]);vst1q_f32(dstR+12,hi1[r]);
                }
            }
            for(;t<end;t+=8){
                const int count=std::min(8,end-t);
                float32x4_t lo[8],hi[8];
#pragma unroll
                for(int i=0;i<8;i++)lo[i]=hi[i]=vdupq_n_f32(bp[col+i]);
                for(int c=0;c<cin;c+=16){
                    float16x8_t a[8]{};
                    for(int k=c;k<c+16;k++){
                        const __fp16 *row=xh+size_t(k)*xStride+t;
                        for(int j=0;j<taps;j++){
                            auto h=vld1q_f16(wb+(k*taps+j)*8);
                            const __fp16 *v=row+j*dilation;
                            __fp16 tmp[8]{};
                            if(count<8){memcpy(tmp,v,count*2);v=tmp;}
                            auto b=vld1q_f16(v);
                            a[0]=vfmaq_laneq_f16(a[0],b,h,0);
                            a[1]=vfmaq_laneq_f16(a[1],b,h,1);
                            a[2]=vfmaq_laneq_f16(a[2],b,h,2);
                            a[3]=vfmaq_laneq_f16(a[3],b,h,3);
                            a[4]=vfmaq_laneq_f16(a[4],b,h,4);
                            a[5]=vfmaq_laneq_f16(a[5],b,h,5);
                            a[6]=vfmaq_laneq_f16(a[6],b,h,6);
                            a[7]=vfmaq_laneq_f16(a[7],b,h,7);
                        }
                    }
#pragma unroll
                    for(int r=0;r<8;r++){
                        lo[r]=vaddq_f32(lo[r],vcvt_f32_f16(vget_low_f16(a[r])));
                        hi[r]=vaddq_f32(hi[r],vcvt_f32_f16(vget_high_f16(a[r])));
                    }
                }
                for(int r=0;r<8;r++){
                    float tmp[8];vst1q_f32(tmp,lo[r]);vst1q_f32(tmp+4,hi[r]);
                    memcpy(out+size_t(col+r)*frames+t,tmp,count*4);
                }
            }
        }
        if(flow.convFin.fetch_add(1,std::memory_order_acq_rel)+1==nth){
            flow.convPackDone.store(0,std::memory_order_relaxed);
            flow.convJob.store(0,std::memory_order_relaxed);
            flow.convFin.store(0,std::memory_order_relaxed);
        }
    }
    static ggml_tensor*make(ggml_context*ctx,ggml_tensor*x,ggml_tensor*w,ggml_tensor*b,int stride,int dilation){
        if(!activeFlow||stride!=1||dilation<1||w->type!=GGML_TYPE_F32||x->type!=GGML_TYPE_F32||
           !w->data||!ggml_is_contiguous(w)||x->nb[0]!=4||w->ne[1]%16||w->ne[2]%8||
           x->ne[2]!=1||x->ne[3]!=1||x->ne[1]!=w->ne[1]||!b||b->type!=GGML_TYPE_F32||
           ggml_nelements(b)!=w->ne[2])return nullptr;
        int frames=x->ne[0]-(w->ne[0]-1)*dilation,cin=w->ne[1],n=w->ne[2],k=cin*w->ne[0];
        if(frames<=0)return nullptr;
        if(activeFlow->hiftNpu&&activeFlow->hiftNpu->ready){
            if(auto*npuNode=activeFlow->hiftNpu->makeDirectConv(ctx,x,w,b,stride,dilation))return npuNode;
        }
        // Precision GPU CausalHiFT threshold (inspired by Kirin 9050 v6.3):
        // offload only heavy late-stage upsampling convs to Maleoon GPU, keeping
        // small early-stage convs on 8-core NEON to eliminate OpenCL launch overhead & DDR contention.
        const int minFrames=(activeFlow->vocGpu&&activeFlow->vocGpu->isLightHift())?256:128;
        const int64_t minMacs=(activeFlow->vocGpu&&activeFlow->vocGpu->isLightHift())?48000000LL:32000000LL;
        bool useGpu=activeFlow->vocGpu&&frames>=minFrames&&n<=4096&&x->nb[1]%4==0&&ggml_is_contiguous(b)&&
            ggml_nbytes(x)<=Maleoon::vocBytes&&size_t(frames)*n*4<=Maleoon::vocBytes&&
            int64_t(k)*n*frames>=minMacs;
        if(!useGpu&&(k*n>=131072&&k<=4096&&k%128==0&&n%128==0))return nullptr;
        auto&cache=activeFlow->convs[w->data];
        if(cache.empty()){
            cache.resize(k*n);
            auto src=(const float*)w->data;
            for(int col=0;col<n;col+=8)for(int j=0;j<k;j++)for(int i=0;i<8;i++)
                cache[col*k+8*j+i]=src[(col+i)*k+j];
        }
        ggml_tensor*args[]={x,w,b};
        if(useGpu){
            auto*node=ggml_custom_4d(ctx,GGML_TYPE_F32,frames,n,1,1,args,3,Flow::run,GGML_N_TASKS_MAX,activeFlow);
            ggml_set_name(node,"o55.gpu_conv");return node;
        }
        size_t need=size_t(x->nb[1]/4)*size_t(cin)+16;
        if(activeFlow->convHalf.size()<need)activeFlow->convHalf.resize(need);
        auto &c=activeFlow->directConvs[w->data];c.flow=activeFlow;c.w=cache.data();
        auto*node=ggml_custom_4d(ctx,GGML_TYPE_F32,frames,n,1,1,args,3,run,GGML_N_TASKS_MAX,&c);
        ggml_set_name(node,"o55.direct_conv");
        return node;
    }
};

// Single-pass NEON vectorized Snake activation: y = x + sin^2(a * x) / (a + 1e-9).
// Replaces 7 GGML graph nodes (6x DRAM bandwidth + scalar sinf) per residual layer.
struct Snake{
    static inline float32x4_t fastSin4(float32x4_t x){
        // Cody-Waite range reduction by pi/2 -> quadrant q, r in [-pi/4, pi/4].
        const float32x4_t invPi2=vdupq_n_f32(0.636619772367581343f);
        float32x4_t qf=vrndnq_f32(vmulq_f32(x,invPi2));
        int32x4_t q=vcvtq_s32_f32(qf);
        float32x4_t r=vfmsq_f32(x,qf,vdupq_n_f32(1.5703125f));
        r=vfmsq_f32(r,qf,vdupq_n_f32(4.837512969970703125e-4f));
        r=vfmsq_f32(r,qf,vdupq_n_f32(7.549789948768648e-8f));
        float32x4_t r2=vmulq_f32(r,r);
        // sin(r) = r + r^3 * (-1/6 + r^2*(1/120 + r^2*(-1/5040 + r^2/362880)))
        float32x4_t ps=vdupq_n_f32(2.755731922398589e-6f);
        ps=vfmaq_f32(vdupq_n_f32(-1.984126984126984e-4f),ps,r2);
        ps=vfmaq_f32(vdupq_n_f32(8.333333333333333e-3f),ps,r2);
        ps=vfmaq_f32(vdupq_n_f32(-1.6666666666666666e-1f),ps,r2);
        float32x4_t s=vfmaq_f32(r,vmulq_f32(r,r2),ps);
        // cos(r) = 1 + r^2 * (-1/2 + r^2*(1/24 + r^2*(-1/720 + r^2/40320)))
        float32x4_t pc=vdupq_n_f32(2.480158730158730e-5f);
        pc=vfmaq_f32(vdupq_n_f32(-1.388888888888889e-3f),pc,r2);
        pc=vfmaq_f32(vdupq_n_f32(4.166666666666667e-2f),pc,r2);
        pc=vfmaq_f32(vdupq_n_f32(-5.0e-1f),pc,r2);
        float32x4_t c=vfmaq_f32(vdupq_n_f32(1.f),r2,pc);
        // Select sin vs cos based on (q & 1), flip sign based on (q & 2).
        uint32x4_t useCos=vtstq_u32(vreinterpretq_u32_s32(q),vdupq_n_u32(1));
        float32x4_t val=vbslq_f32(useCos,c,s);
        uint32x4_t neg=vshlq_n_u32(vandq_u32(vreinterpretq_u32_s32(q),vdupq_n_u32(2)),30);
        return vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(val),neg));
    }
    static void run(ggml_tensor*dst,int ith,int nth,void*arg)noexcept{
        double t0=ith?0.:now();
        auto x=dst->src[0],alpha=dst->src[1];
        const int frames=int(x->ne[0]),ch=int(x->ne[1]);
        const size_t xStride=x->nb[1]/4,yStride=dst->nb[1]/4;
        const float *a=(const float*)alpha->data;
        auto *flow=static_cast<Flow*>(arg);
        for(;;){
            int c=flow?flow->snakeJob.fetch_add(1,std::memory_order_relaxed):ith;
            if(c>=ch)break;
            if(!flow)ith+=nth;
            const float ac=a[c],inv=1.f/(ac+1e-9f);
            const float32x4_t va=vdupq_n_f32(ac),vinv=vdupq_n_f32(inv);
            const float *src=(const float*)x->data+size_t(c)*xStride;
            float *out=(float*)dst->data+size_t(c)*yStride;
            int t=0;
            for(;t+4<=frames;t+=4){
                float32x4_t xv=vld1q_f32(src+t);
                float32x4_t sv=fastSin4(vmulq_f32(xv,va));
                vst1q_f32(out+t,vfmaq_f32(xv,vmulq_f32(sv,sv),vinv));
            }
            for(;t<frames;t++){
                float s=sinf(src[t]*ac);
                out[t]=src[t]+s*s*inv;
            }
        }
        if(flow&&flow->snakeFin.fetch_add(1,std::memory_order_acq_rel)+1==nth){
            flow->snakeJob.store(0,std::memory_order_relaxed);
            flow->snakeFin.store(0,std::memory_order_relaxed);
        }
        if(!ith&&flow)flow->snakeMs+=now()-t0;
    }
    static ggml_tensor*make(ggml_context*ctx,ggml_tensor*x,ggml_tensor*alpha){
        if(!activeFlow||!x||!alpha||x->type!=GGML_TYPE_F32||alpha->type!=GGML_TYPE_F32||
           x->nb[0]!=4||x->ne[2]!=1||x->ne[3]!=1||alpha->ne[0]!=x->ne[1])return nullptr;
        ggml_tensor*args[]={x,alpha};
        auto*node=ggml_custom_4d(ctx,GGML_TYPE_F32,x->ne[0],x->ne[1],1,1,args,2,run,GGML_N_TASKS_MAX,activeFlow);
        ggml_set_name(node,"o55.snake");
        return node;
    }
};
}