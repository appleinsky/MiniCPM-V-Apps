#pragma once
#include "ascend.hpp"
#include "dit_block4x.hpp"
#include "dit_npu.hpp"
#include "hift_npu.hpp"
#include "maleoon.hpp"
#include "smmla.hpp"
#include "ggml.h"
#include <unordered_map>
#include <type_traits>
namespace o55 {
// Created and destroyed with the CPU ggml session. Only the graph construction
// thread needs TLS. Compute tasks receive the session pointer through userdata.
struct Flow;
inline thread_local Flow *activeFlow=nullptr;
struct Flow{
    Npu& npu;
    Maleoon* vocGpu=nullptr;
    HiftNpu* hiftNpu=nullptr;
    DitNpu* ditNpu=nullptr;
    DitBlock4xNpu* dit4x=nullptr;
    unsigned gpuConvs=0;
    std::unordered_map<const void*,std::vector<__fp16>> convs;
    std::unordered_map<const void*,Linear> weights;
    std::unordered_map<const void*,Linear> convLinear;
    struct DirectConvCtx { Flow *flow=nullptr; const __fp16 *w=nullptr; };
    std::unordered_map<const void*,DirectConvCtx> directConvs;
    std::vector<__fp16> convHalf;
    std::atomic<int> convPackDone{0},convJob{0},convFin{0};
    std::atomic<int> snakeJob{0},snakeFin{0};
    std::atomic<int> attnJob{0},attnFin{0};
    std::atomic<int> cacheJob{0},cacheFin{0};
    std::atomic<int> elemJob{0},elemFin{0};
    double compute=0,pack=0,mel=0,voc=0,ditMs=0,attnMs=0,gpuMs=0,cpuConvMs=0,snakeMs=0;
    unsigned count=0;
    std::exception_ptr error;
    std::mutex lock;
    std::condition_variable finished;
    int pending=0;
    // Cached GGML graphs retain Flow* and packed convolution pointers.
    // Bind only the graph-building TLS for the duration of each worker.
    explicit Flow(Npu&n):npu(n){}
    struct Binding{
        explicit Binding(Flow&flow){require(!activeFlow,"nested flow");activeFlow=&flow;}
        ~Binding(){activeFlow=nullptr;}
        Binding(const Binding&)=delete;
    };
    Flow(const Flow&)=delete;
    void reset(){compute=pack=mel=voc=ditMs=attnMs=gpuMs=cpuConvMs=snakeMs=0;count=gpuConvs=inlineCalls=0;cpuCalls=0;if(hiftNpu)hiftNpu->resetStats();if(ditNpu)ditNpu->resetStats();if(dit4x)dit4x->resetStats();}
    // For small DiT calls avoid NNRT queue contention with Thinker.
    // Like cpm_o55, pack on load, then share one dynamic quantization
    // across all output tiles. The GGUF model and Euler steps are unchanged.
    bool cpuDit=false;
    int cpuCalls=0;
    std::vector<int8_t> act;
    void projectCpu(const Linear&l,const float*x,float*y,int rows){
        const int n=l.n,k=l.k;
        act.resize(size_t((rows+7)/8)*8*k);
        float scale[128]{};
        auto pack=[&](int start,int end){
            alignas(64) int8_t a[2][4096];
            for(int r=start*2;r<end*2;r+=2){
                for(int i=0;i<2;i++){
                    if(r+i<rows)kirin_npu::quantizeVecToI8_NEON(x+(r+i)*k,a[i],scale[r+i],k);
                    else memset(a[i],0,k);
                }
                for(int j=0;j<k;j+=8)
                    vst1q_s8(act.data()+r*k+2*j,vcombine_s8(vld1_s8(a[0]+j),vld1_s8(a[1]+j)));
            }
        };
        if(rows*k<65536)pack(0,(rows+1)/2);
        else npu.team.run((rows+1)/2,4,pack);
        const int blocks=n/64;
        npu.team.run(blocks*((rows+7)/8),1,[&](int p,int){
            int m=8*(p/blocks),col=64*(p%blocks);
            int h=std::min(rows-m,8);
            auto dst=y+m*n;
            smmlaTile<4>(l.w.data(),l.scale.data(),k,n,act.data()+m*k,scale+m,dst,col,col+64,h);
            for(int r=0;r<h;r++)for(int i=col;i<col+64;i+=4){
                auto ptr=dst+r*n+i;
                vst1q_f32(ptr,vcvt_f32_f16(vcvt_f16_f32(vld1q_f32(ptr))));
            }
        });
        ++cpuCalls;
    }
    Linear& cached(ggml_tensor*w){
        auto &l=weights[w->data];
        if(l.k){require(l.k==w->ne[0]&&l.n==w->ne[1],"flow weight lifetime");return l;}
        double t=now();
        l.rotate=false;l.k=w->ne[0];l.n=w->ne[1];l.w.resize(l.k*l.n);l.scale.resize(l.n);l.bias.resize(l.n);
        npu.team.run(l.n,16,[&](int lo,int hi){
            alignas(64) float row[4096];
            alignas(64) int8_t q[4096];
            for(int i=lo;i<hi;++i){
                if(w->type==GGML_TYPE_F32)memcpy(row,(float*)w->data+i*l.k,l.k*4);
                else for(int j=0;j<l.k;j++)row[j]=((__fp16*)w->data)[i*l.k+j];
                if(l.rotate&&l.k%512==0)kirin_npu::fastWht512_NEON(row,l.k);
                kirin_npu::quantizeVecToI8_NEON(row,q,l.scale[i],l.k);
                if(cpuDit&&l.k*l.n<=4194304){
                    auto dst=l.w.data()+(i/8)*8*l.k+(i%8)*8;
                    for(int j=0;j<l.k;j+=8)memcpy(dst+j*8,q+j,8);
                }else for(int j=0;j<l.k;j+=32)
                    memcpy(l.w.data()+i/128*128*l.k+j*128+i%128*32,q+j,32);
            }
        });
        pack+=now()-t;
        return l;
    }
    // Pack a causal conv1d weight [K, Cin, Cout] into tap-major [Cin, K, Cout]
    // SMMLA order so causalConv reads [cache_in, x] directly with zero im2col/concat.
    Linear& cachedConv(ggml_tensor*w){
        auto &l=convLinear[w->data];
        const int K=int(w->ne[0]),Cin=int(w->ne[1]),Cout=int(w->ne[2]);
        const int k=K*Cin,n=Cout;
        if(l.k){require(l.k==k&&l.n==n,"conv weight lifetime");return l;}
        double t=now();
        l.rotate=false;l.k=k;l.n=n;l.w.resize(size_t(k)*n);l.scale.resize(n);l.bias.resize(n);
        npu.team.run(n,16,[&](int lo,int hi){
            alignas(64) float row[4096];
            alignas(64) int8_t q[4096];
            for(int r=lo;r<hi;++r){
                for(int c=0;c<Cin;++c)for(int tap=0;tap<K;++tap){
                    size_t srcIdx=(size_t(r)*Cin+c)*K+tap;
                    row[tap*Cin+c]=(w->type==GGML_TYPE_F32)?((const float*)w->data)[srcIdx]:float(((__fp16*)w->data)[srcIdx]);
                }
                kirin_npu::quantizeVecToI8_NEON(row,q,l.scale[r],k);
                auto dst=l.w.data()+(r/8)*8*k+(r%8)*8;
                for(int j=0;j<k;j+=8)memcpy(dst+j*8,q+j,8);
            }
        });
        pack+=now()-t;
        return l;
    }
    // Fused causal conv1d (K=3): reads cache_in [Cin, pad, B] and x [Cin, dt, B]
    // directly without permute/concat/im2col, runs SMMLA + fused bias add.
    struct ConvOp {
        Flow *flow=nullptr;
        const Linear *matrix=nullptr;
        int K=0,Cin=0,Cout=0;
        std::atomic<int> qPair{0},qDone{0},job{0},fin{0};
    };
    std::unordered_map<const void*,ConvOp> convOps;
    static void causalConv(ggml_tensor*dst,int ith,int nth,void*arg)noexcept{
        auto &op=*static_cast<ConvOp*>(arg);
        auto &flow=*op.flow;
        const auto &l=*op.matrix;
        double t0=ith?0.:now();
        if(!ith){++flow.cpuCalls;++flow.inlineCalls;}
        const auto *cache=dst->src[0],*x=dst->src[1];
        const float *bias=(dst->src[2])?static_cast<const float*>(dst->src[2]->data):nullptr;
        const int Cin=op.Cin,K=op.K,pad=K-1,dt=int(x->ne[1]),B=int(x->ne[2]);
        const int rows=dt*B;
        float *out=static_cast<float*>(dst->data);
        auto framePtr=[&](int b,int u)->const float*{
            if(u<pad)return reinterpret_cast<const float*>(
                static_cast<const char*>(cache->data)+size_t(b)*cache->nb[2]+size_t(u)*cache->nb[1]);
            return reinterpret_cast<const float*>(
                static_cast<const char*>(x->data)+size_t(b)*x->nb[2]+size_t(u-pad)*x->nb[1]);
        };
        const int pairs=(rows+1)/2;
        alignas(64) float tmp[4096];
        alignas(64) int8_t pair[2][4096];
        for(;;){
            int p=op.qPair.fetch_add(1,std::memory_order_relaxed);
            if(p>=pairs)break;
            int r=p*2;
            for(int i=0;i<2;i++){
                if(r+i<rows){
                    int bi=(r+i)/dt,ti=(r+i)%dt;
                    for(int tap=0;tap<K;tap++)memcpy(tmp+tap*Cin,framePtr(bi,ti+tap),size_t(Cin)*4);
                    kirin_npu::quantizeVecToI8_NEON(tmp,pair[i],flow.ditScale[r+i],l.k);
                }else memset(pair[i],0,l.k);
            }
            int8_t *dstA=flow.ditAct.data()+size_t(r)*l.k;
            for(int j=0;j<l.k;j+=8)
                vst1q_s8(dstA+2*j,vcombine_s8(vld1_s8(pair[0]+j),vld1_s8(pair[1]+j)));
            op.qDone.fetch_add(1,std::memory_order_release);
        }
        while(op.qDone.load(std::memory_order_acquire)<pairs)asm volatile("yield");
        const int tiles=(rows+7)/8;
        const int colStep=(l.n<=512)?64:128;
        const int colParts=l.n/colStep;
        const int totalJobs=tiles*colParts;
        for(;;){
            int job=op.job.fetch_add(1,std::memory_order_relaxed);
            if(job>=totalJobs)break;
            int m=(job/colParts)*8,h=std::min(8,rows-m);
            int lo=(job%colParts)*colStep,hi=lo+colStep;
            const int8_t *actPtr=flow.ditAct.data()+size_t(m)*l.k;
            const float *scPtr=flow.ditScale+m;
            auto run=[&](auto np){
                smmlaTile<decltype(np)::value>(l.w.data(),l.scale.data(),l.k,l.n,actPtr,scPtr,
                    out+m*l.n,lo,hi,h);
            };
            if(h<=2)run(std::integral_constant<int,1>{});
            else if(h<=4)run(std::integral_constant<int,2>{});
            else if(h<=6)run(std::integral_constant<int,3>{});
            else run(std::integral_constant<int,4>{});
            if(bias){
                for(int r=m;r<m+h;r++)for(int i=lo;i<hi;i+=4){
                    auto p=out+r*l.n+i;
                    vst1q_f32(p,vaddq_f32(vld1q_f32(p),vld1q_f32(bias+i)));
                }
            }
        }
        if(op.fin.fetch_add(1,std::memory_order_acq_rel)+1==nth){
            op.qPair.store(0,std::memory_order_relaxed);
            op.qDone.store(0,std::memory_order_relaxed);
            op.job.store(0,std::memory_order_relaxed);
            op.fin.store(0,std::memory_order_relaxed);
        }
        if(!ith)flow.ditMs+=now()-t0;
    }
    // Execute directly on the current GGML workers. Cooperatively quantize
    // activations once across workers, then dynamically claim (row, col) tiles.
    struct DitOp {
        Flow *flow=nullptr;
        const Linear *matrix=nullptr;
        std::atomic<int> qPair{0},qDone{0},job{0},fin{0};
    };
    std::unordered_map<const void*,DitOp> ditOps;
    std::vector<int8_t> ditAct;
    float ditScale[256]{};
    bool inlineDit=false;
    unsigned inlineCalls=0;
    std::atomic<int> gpuPackDone{0};
    static void dit(ggml_tensor*dst,int ith,int nth,void*arg)noexcept{
        auto &op=*static_cast<DitOp*>(arg);
        auto &flow=*op.flow;
        const auto &l=*op.matrix;
        double t0=ith?0.:now();
        if(!ith){++flow.cpuCalls;++flow.inlineCalls;}
        const auto *src=static_cast<const float*>(dst->src[1]->data);
        const float *bias=(dst->src[2])?static_cast<const float*>(dst->src[2]->data):nullptr;
        auto *out=static_cast<float*>(dst->data);
        const int rows=ggml_nrows(dst);
        if(rows<=256){
            // Fast path: cooperatively quantize each row pair ONCE, then claim
            // fine-grained (rowTile, colTile) work dynamically across all workers.
            const int pairs=(rows+1)/2;
            alignas(64) int8_t pair[2][4096];
            for(;;){
                int p=op.qPair.fetch_add(1,std::memory_order_relaxed);
                if(p>=pairs)break;
                int r=p*2;
                for(int i=0;i<2;i++){
                    if(r+i<rows)kirin_npu::quantizeVecToI8_NEON(src+(r+i)*l.k,pair[i],flow.ditScale[r+i],l.k);
                    else memset(pair[i],0,l.k);
                }
                int8_t *dstA=flow.ditAct.data()+size_t(r)*l.k;
                for(int j=0;j<l.k;j+=8)
                    vst1q_s8(dstA+2*j,vcombine_s8(vld1_s8(pair[0]+j),vld1_s8(pair[1]+j)));
                op.qDone.fetch_add(1,std::memory_order_release);
            }
            while(op.qDone.load(std::memory_order_acquire)<pairs)asm volatile("yield");
            const int tiles=(rows+7)/8;
            const int colStep=(l.n<=512)?64:128;
            const int colParts=l.n/colStep;
            const int totalJobs=tiles*colParts;
            for(;;){
                int job=op.job.fetch_add(1,std::memory_order_relaxed);
                if(job>=totalJobs)break;
                int m=(job/colParts)*8,h=std::min(8,rows-m);
                int lo=(job%colParts)*colStep,hi=lo+colStep;
                const int8_t *actPtr=flow.ditAct.data()+size_t(m)*l.k;
                const float *scPtr=flow.ditScale+m;
                auto run=[&](auto np){
                    smmlaTile<decltype(np)::value>(l.w.data(),l.scale.data(),l.k,l.n,actPtr,scPtr,
                        out+m*l.n,lo,hi,h);
                };
                if(h<=2)run(std::integral_constant<int,1>{});
                else if(h<=4)run(std::integral_constant<int,2>{});
                else if(h<=6)run(std::integral_constant<int,3>{});
                else run(std::integral_constant<int,4>{});
                if(bias){
                    for(int r=m;r<m+h;r++)for(int i=lo;i<hi;i+=4){
                        auto p=out+r*l.n+i;
                        vst1q_f32(p,vaddq_f32(vld1q_f32(p),vld1q_f32(bias+i)));
                    }
                }
            }
            if(op.fin.fetch_add(1,std::memory_order_acq_rel)+1==nth){
                op.qPair.store(0,std::memory_order_relaxed);
                op.qDone.store(0,std::memory_order_relaxed);
                op.job.store(0,std::memory_order_relaxed);
                op.fin.store(0,std::memory_order_relaxed);
            }
            if(!ith)flow.ditMs+=now()-t0;
            return;
        }
        const int tiles=(rows+7)/8;
        int parts=std::min(l.n/64,(nth+tiles-1)/tiles);
        alignas(64) int8_t packed[8*4096],pair[2][4096];
        for(int job=ith;job<tiles*parts;job+=nth){
            int m=(job/parts)*8,h=std::min(8,rows-m),part=job%parts;
            int lo=64*((l.n/64)*part/parts);
            int hi=64*((l.n/64)*(part+1)/parts);
            float scale[8]{};
            for(int r=0;r<h;r+=2){
                for(int i=0;i<2;i++){
                    if(r+i<h)kirin_npu::quantizeVecToI8_NEON(src+(m+r+i)*l.k,pair[i],scale[r+i],l.k);
                    else memset(pair[i],0,l.k);
                }
                for(int j=0;j<l.k;j+=8)
                    vst1q_s8(packed+r*l.k+2*j,vcombine_s8(vld1_s8(pair[0]+j),vld1_s8(pair[1]+j)));
            }
            auto run=[&](auto np){
                smmlaTile<decltype(np)::value>(l.w.data(),l.scale.data(),l.k,l.n,packed,scale,
                    out+m*l.n,lo,hi,h);
            };
            if(h<=2)run(std::integral_constant<int,1>{});
            else if(h<=4)run(std::integral_constant<int,2>{});
            else if(h<=6)run(std::integral_constant<int,3>{});
            else run(std::integral_constant<int,4>{});
            if(bias){
                for(int r=m;r<m+h;r++)for(int i=lo;i<hi;i+=4){
                    auto p=out+r*l.n+i;
                    vst1q_f32(p,vaddq_f32(vld1q_f32(p),vld1q_f32(bias+i)));
                }
            }
        }
        if(!ith)flow.ditMs+=now()-t0;
    }
    static void run(ggml_tensor*dst,int ith,int nth,void*arg) noexcept{
        auto&s=*(Flow*)arg;
        // For GPU HiFT convolutions, parallelize FP32->FP16 input packing across
        // all GGML workers before thread 0 submits to the OpenCL command queue.
        if(dst->src[2]&&s.vocGpu&&!s.error){
            auto x=dst->src[0],w=dst->src[1];
            int taps=w->ne[0],frames=dst->ne[0],cin=w->ne[1],cout=w->ne[2];
            int dil=taps==1?1:(x->ne[0]-frames)/(taps-1);
            int stride=x->nb[1]/4;
            size_t inElems=size_t(stride)*(cin-1)+frames+(taps-1)*dil;
            if(inElems*4<=Maleoon::vocBytes){
                const float*src=(const float*)x->data;
                __fp16*halfBuf=s.vocGpu->hiftHalfBuf();
                size_t chunk=((inElems/8+nth-1)/nth)*8;
                size_t b0=std::min(inElems,size_t(ith)*chunk);
                size_t b1=std::min(inElems,b0+chunk);
                size_t i0=b0;
                for(;i0+8<=b1;i0+=8){
                    auto v=vcombine_f16(vcvt_f16_f32(vld1q_f32(src+i0)),vcvt_f16_f32(vld1q_f32(src+i0+4)));
                    vst1q_f16(halfBuf+i0,v);
                }
                for(;i0<b1;i0++)halfBuf[i0]=src[i0];
                if(ith){
                    s.gpuPackDone.fetch_add(1,std::memory_order_release);
                    std::unique_lock<std::mutex> g(s.lock);
                    s.finished.wait(g,[&]{return s.pending>0;});
                    --s.pending;return;
                }
                while(s.gpuPackDone.load(std::memory_order_acquire)<nth-1)asm volatile("yield");
                s.gpuPackDone.store(0,std::memory_order_relaxed);
                try{
                    double t0=now();
                    s.vocGpu->hiftDispatch(s.convs.at(w->data).data(),(float*)dst->src[2]->data,
                                           (float*)dst->data,inElems,stride,frames,cin,cout,taps,dil);
                    s.gpuMs+=now()-t0;
                    ++s.gpuConvs;
                }catch(...){s.error=std::current_exception();memset(dst->data,0,ggml_nbytes(dst));}
                {std::lock_guard<std::mutex> g(s.lock);s.pending=nth-1;}
                s.finished.notify_all();
                return;
            }
        }
        if(ith){
            std::unique_lock<std::mutex> g(s.lock);
            s.finished.wait(g,[&]{return s.pending>0;});
            --s.pending;return;
        }
        execute(s,dst);
        {std::lock_guard<std::mutex> g(s.lock);s.pending=nth-1;}
        s.finished.notify_all();
    }
    static void execute(Flow&s,ggml_tensor*dst) noexcept{
        if(!s.error)try{
            if(dst->src[2]&&s.vocGpu){
                auto x=dst->src[0],w=dst->src[1];
                int taps=w->ne[0],frames=dst->ne[0];
                int dil=taps==1?1:(x->ne[0]-frames)/(taps-1);
                s.vocGpu->hift((float*)x->data,s.convs.at(w->data).data(),(float*)dst->src[2]->data,
                               (float*)dst->data,x->nb[1]/4,frames,w->ne[1],w->ne[2],taps,dil);
                ++s.gpuConvs;
                return;
            }
            auto& l=s.cached(dst->src[0]);
            auto x=(const float*)dst->src[1]->data;
            auto y=(float*)dst->data;
            const int m=ggml_nrows(dst);
            double t=now();
            if(s.cpuDit&&l.k*l.n<=4194304){
                for(int i=0;i<m;i+=128)s.projectCpu(l,x+i*l.k,y+i*l.n,std::min(128,m-i));
            }else for(int i=0;i<m;i+=256){
                s.npu.linear(l,x+i*l.k,y+i*l.n,std::min(m-i,256));
                ++s.count;
            }
            s.compute+=now()-t;
            return;
        }catch(...){s.error=std::current_exception();}
        memset(dst->data,0,ggml_nbytes(dst));
    }
};
inline ggml_tensor* flow_mm_bias(ggml_context*ctx,ggml_tensor*w,ggml_tensor*x,ggml_tensor*bias){
    const int64_t k=w->ne[0],n=w->ne[1];
    auto base=w->view_src?w->view_src:w;
    if(!activeFlow||base->op!=GGML_OP_NONE||!w->data||
       (w->type!=GGML_TYPE_F32&&w->type!=GGML_TYPE_F16)||x->type!=GGML_TYPE_F32||
       k%128||n%128||k>4096||n>4096||k*n>4194304||k*n<131072||
       w->ne[2]!=1||w->ne[3]!=1||x->ne[0]!=k||ggml_nrows(x)<8||
       !ggml_is_contiguous(w)||!ggml_is_contiguous(x)||
       (bias&&(bias->type!=GGML_TYPE_F32||!ggml_is_contiguous(bias)||ggml_nelements(bias)!=n)))
        return nullptr;
    if(activeFlow->cpuDit&&activeFlow->inlineDit&&k*n<=4194304){
        const auto &l=activeFlow->cached(w);
        if(activeFlow->ditAct.size()<256u*4096u)activeFlow->ditAct.resize(256u*4096u);
        auto &op=activeFlow->ditOps[w->data];
        op.flow=activeFlow;op.matrix=&l;
        ggml_tensor *args[]={w,x,bias};
        return ggml_custom_4d(ctx,GGML_TYPE_F32,n,x->ne[1],x->ne[2],x->ne[3],args,bias?3:2,
                              Flow::dit,GGML_N_TASKS_MAX,&op);
    }
    return nullptr;
}
inline ggml_tensor* flow_mm(ggml_context*ctx,ggml_tensor*w,ggml_tensor*x){
    const int64_t k=w->ne[0],n=w->ne[1];
    auto base=w->view_src?w->view_src:w;
    if(!activeFlow||base->op!=GGML_OP_NONE||!w->data||
       (w->type!=GGML_TYPE_F32&&w->type!=GGML_TYPE_F16)||x->type!=GGML_TYPE_F32||
       k%128||n%128||k>4096||n>4096||k*n>4194304||k*n<131072||
       w->ne[2]!=1||w->ne[3]!=1||x->ne[0]!=k||ggml_nrows(x)<8||
       !ggml_is_contiguous(w)||!ggml_is_contiguous(x))return ggml_mul_mat(ctx,w,x);
    if(activeFlow->ditNpu&&activeFlow->ditNpu->ready){
        if(auto*npuLin=activeFlow->ditNpu->makeLinear(ctx,w,x))return npuLin;
    }
    if(auto *fused=flow_mm_bias(ctx,w,x,nullptr))return fused;
    ggml_tensor *args[]={w,x};
    return ggml_custom_4d(ctx,GGML_TYPE_F32,n,x->ne[1],x->ne[2],x->ne[3],args,2,Flow::run,GGML_N_TASKS_MAX,activeFlow);
}
inline ggml_tensor* flow_causal_conv(ggml_context*ctx,ggml_tensor*w,ggml_tensor*bias,
                                     ggml_tensor*cache_in,ggml_tensor*x){
    if(!activeFlow||!activeFlow->cpuDit||!activeFlow->inlineDit||!w||!cache_in||!x||
       w->op!=GGML_OP_NONE||!w->data||(w->type!=GGML_TYPE_F32&&w->type!=GGML_TYPE_F16)||
       cache_in->type!=GGML_TYPE_F32||x->type!=GGML_TYPE_F32||
       cache_in->nb[0]!=4||x->nb[0]!=4||!ggml_is_contiguous(w)||
       (bias&&(bias->type!=GGML_TYPE_F32||!ggml_is_contiguous(bias))))
        return nullptr;
    const int64_t K=w->ne[0],Cin=w->ne[1],Cout=w->ne[2];
    const int64_t k=K*Cin,n=Cout,dt=x->ne[1],B=x->ne[2];
    if(K<2||K>7||Cin!=x->ne[0]||cache_in->ne[0]!=Cin||cache_in->ne[1]!=K-1||cache_in->ne[2]!=B||
       k%128||n%128||k>4096||n>4096||k*n>1048576||dt*B<8||dt*B>256)
        return nullptr;
    if(activeFlow->ditNpu&&activeFlow->ditNpu->ready){
        if(auto*npuConv=activeFlow->ditNpu->makeCausalConv(ctx,w,bias,cache_in,x))return npuConv;
    }
    const auto &l=activeFlow->cachedConv(w);
    if(activeFlow->ditAct.size()<256u*4096u)activeFlow->ditAct.resize(256u*4096u);
    auto &op=activeFlow->convOps[w->data];
    op.flow=activeFlow;op.matrix=&l;op.K=int(K);op.Cin=int(Cin);op.Cout=int(Cout);
    ggml_tensor *args[]={cache_in,x,bias};
    return ggml_custom_4d(ctx,GGML_TYPE_F32,Cout,dt,B,1,args,bias?3:2,
                          Flow::causalConv,GGML_N_TASKS_MAX,&op);
}
inline void flow_time(double mel,double voc){
    if(activeFlow){activeFlow->mel+=mel;activeFlow->voc+=voc;}
}
inline ggml_tensor* flow_dit_mlp(
    ggml_context*ctx,ggml_tensor*x,ggml_tensor*w1,ggml_tensor*b1,ggml_tensor*w2,ggml_tensor*b2){
    if(!activeFlow||!activeFlow->ditNpu||!activeFlow->ditNpu->ready)return nullptr;
    return activeFlow->ditNpu->makeMlp(ctx,x,w1,b1,w2,b2);
}
template<typename LookupFn>
inline ggml_tensor* flow_hift_resblock(
    ggml_context*ctx,ggml_tensor*x,LookupFn&&getTensor,const std::string&prefix,
    const std::array<int64_t,3>&histFirst,const std::array<int64_t,3>&histSecond,
    const std::array<int64_t,4>&start,const std::array<int64_t,3>&middle){
    if(!activeFlow||!activeFlow->hiftNpu||!activeFlow->hiftNpu->ready)return nullptr;
    return activeFlow->hiftNpu->makeResBlockImpl(
        ctx,x,std::forward<LookupFn>(getTensor),prefix,histFirst,histSecond,start,middle);
}
}