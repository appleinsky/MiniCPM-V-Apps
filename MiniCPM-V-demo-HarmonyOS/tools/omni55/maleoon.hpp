#pragma once
#include <dlfcn.h>
#include <unordered_map>
#include <string>
#include <stdexcept>
#include <vector>
#include <cstdint>

namespace o55 {
// Only the current chunk traverses the CPU/GPU boundary. Cache keys/values
// per head to let adjacent work items read consecutive time steps.
static constexpr auto kernels = R"CLC(
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
__kernel void append(__global const float *qkv, __global half *kv, int start) {
    int i=get_global_id(0), x=i%1024, row=i/1024;
    int d=start + ((x/64)*1500+row)*128+(x%64);
    kv[d]=convert_half(qkv[row*3072+1024+x]);
    kv[d+64]=convert_half(qkv[row*3072+2048+x]);
}
// Compute four queries against four keys per work item. The old version
// fetched a 64-element key per logit and serialized the full V reduction.
__kernel void score(__global const float *qkv,__global const half *kv,
                    __global float *s,int base,int len) {
    int id=get_global_id(0), nb=(len+3)/4;
    int h=id/(13*nb), q=(id/nb%13)*4, t=(id%nb)*4;
    if(h>=16)return;
    __global const float* x=qkv+q*3072+h*64;
    kv+=base+h*1500*128+t*128;
    float4 a=0,b=0,c=0,d=0;
    for(int j=0;j<64;j+=4){
        float4 q0=vload4(0,x+j),q1=vload4(0,x+j+3072);
        float4 q2=q<48?vload4(0,x+j+6144):q0,q3=q<48?vload4(0,x+j+9216):q1;
        float4 k0=convert_float4(vload4(0,kv+j)),k1=convert_float4(vload4(0,kv+j+128));
        float4 k2=convert_float4(vload4(0,kv+j+256)),k3=convert_float4(vload4(0,kv+j+384));
        a+=(float4)(dot(q0,k0),dot(q0,k1),dot(q0,k2),dot(q0,k3));
        b+=(float4)(dot(q1,k0),dot(q1,k1),dot(q1,k2),dot(q1,k3));
        c+=(float4)(dot(q2,k0),dot(q2,k1),dot(q2,k2),dot(q2,k3));
        d+=(float4)(dot(q3,k0),dot(q3,k1),dot(q3,k2),dot(q3,k3));
    }
    s+=(h*52+q)*1504+t;
    vstore4(a*.125f,0,s);vstore4(b*.125f,0,s+1504);
    vstore4(c*.125f,0,s+3008);vstore4(d*.125f,0,s+4512);
}
__kernel void norm(__global float *s,int len) {
    int i=get_local_id(0);
    __local float t[64];
    s+=get_group_id(0)*1504;
    float v=-1.e30f;
    for(int j=i;j<len;j+=64)v=fmax(v,s[j]);
    t[i]=v;
    for(int j=32;j;j>>=1){
        barrier(CLK_LOCAL_MEM_FENCE);
        if(i<j)t[i]=fmax(t[i],t[i+j]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float peak=t[0];
    v=0;
    for(int j=i;j<len;j+=64){
        float a=native_exp(s[j]-peak);s[j]=a;v+=a;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    t[i]=v;
    for(int j=32;j;j>>=1){
        barrier(CLK_LOCAL_MEM_FENCE);
        if(i<j)t[i]+=t[i+j];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for(int j=i;j<len;j+=64)s[j]/=t[0];
}
__kernel void reduce_v(__global const float *s,__global const half *kv,
                       __global float *y,int base,int len){
    int id=get_global_id(0),h=id/(13*16),q=(id/16%13)*4, col=(id%16)*4;
    kv+=base+h*1500*128+64+col;
    s+=(h*52+q)*1504;
    float4 a=0,b=0,c=0,d=0;
    for(int i=0;i<len;i++){
        float4 v=convert_float4(vload4(0,kv+128*i));
        a=fma(v,(float4)(s[i]),a);b=fma(v,(float4)(s[i+1504]),b);
        c=fma(v,(float4)(s[i+3008]),c);d=fma(v,(float4)(s[i+4512]),d);
    }
    y+=q*1024+h*64+col;
    vstore4(a,0,y);vstore4(b,0,y+1024);
    vstore4(c,0,y+2048);vstore4(d,0,y+3072);
}
// Speech conditioning MLP. One workgroup handles one output channel and token.
__kernel void project(__global const float *x, __global const half *w,
                      __global const float *bias, __global float *y,int k) {
    int row=get_group_id(0), col=row%768, i=get_local_id(0);
    float4 a=(float4)(0.f);
    for(int j=i*4;j<k;j+=256)
        a=fma(vload4(0,x+(row/768)*k+j),vload_half4(0,w+col*k+j),a);
    __local float s[64];
    s[i]=a.x+a.y+a.z+a.w;
    for(int j=32;j;j>>=1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if(i<j)s[i]+=s[i+j];
    }
    if(i==0){float v=s[0]+bias[col];y[row]=k==2048?fmax(v,0.f):v;}
}

// cpm_o55 / Maleoon: broadcast a weight tile over adjacent time positions.
// GGML stores time contiguously. Vectorize time instead of transposing
// every residual layer. Preserve the CPU's 16-channel FP16 partial sums.
__kernel void hift_q1(__global const half *x,__global const half *w,
                      __global const float *bias,__global float *y,
                      int stride,int frames,int cin,int cout,int taps,int dil){
    int col=get_global_id(0)*4,t=get_global_id(1)*8;
    if(col>=cout || t>=frames)return;
    int off=(col&~7)*cin*taps+(col&4);
    float8 a=(float8)bias[col],b=(float8)bias[col+1],c=(float8)bias[col+2],d=(float8)bias[col+3];
    int first=min(t,frames-8);
    for(int base=0;base<cin;base+=16){
        half8 r0=0,r1=0,r2=0,r3=0;
        for(int i=base;i<base+16;i++){
            for(int k=0;k<taps;k++){
                half8 v=vload8(0,x+i*stride+first+k*dil);
                half4 h=vload4(0,w+off+(i*taps+k)*8);
                r0=fma(v,(half8)h.s0,r0);r1=fma(v,(half8)h.s1,r1);
                r2=fma(v,(half8)h.s2,r2);r3=fma(v,(half8)h.s3,r3);
            }
        }
        a+=convert_float8(r0);b+=convert_float8(r1);
        c+=convert_float8(r2);d+=convert_float8(r3);
    }
    y+=col*frames;
    if(t==first){
        vstore8(a,0,y+t);vstore8(b,0,y+frames+t);
        vstore8(c,0,y+frames*2+t);vstore8(d,0,y+frames*3+t);
    }else{
        int j=t-first;
        #define ST(idx,fld) if(j<=idx){y[first+idx]=a.fld;y[first+idx+frames]=b.fld;y[first+idx+frames*2]=c.fld;y[first+idx+frames*3]=d.fld;}
        ST(0,s0);ST(1,s1);ST(2,s2);ST(3,s3);ST(4,s4);ST(5,s5);ST(6,s6);ST(7,s7);
        #undef ST
    }
}
// Low-register variant for Maleoon 935: 2 output channels x 4 time steps
// with zero private arrays to prevent VGPR spilling on narrower register files.
__kernel void hift_q1_s(__global const half *x,__global const half *w,
                        __global const float *bias,__global float *y,
                        int stride,int frames,int cin,int cout,int taps,int dil){
    int col=get_global_id(0)*2,t=get_global_id(1)*4;
    if(col>=cout || t>=frames)return;
    int off=(col&~7)*cin*taps+(col&6);
    float4 a=(float4)bias[col],b=(float4)bias[col+1];
    int first=min(t,frames-4);
    for(int base=0;base<cin;base+=16){
        half4 r0=0,r1=0;
        for(int i=base;i<base+16;i++){
            for(int k=0;k<taps;k++){
                half4 v=vload4(0,x+i*stride+first+k*dil);
                half2 h=vload2(0,w+off+(i*taps+k)*8);
                r0=fma(v,(half4)h.s0,r0);
                r1=fma(v,(half4)h.s1,r1);
            }
        }
        a+=convert_float4(r0);
        b+=convert_float4(r1);
    }
    y+=col*frames;
    if(t==first){
        vstore4(a,0,y+t);
        vstore4(b,0,y+frames+t);
    }else{
        int j=t-first;
        if(j<=0){y[first+0]=a.s0;y[frames+first+0]=b.s0;}
        if(j<=1){y[first+1]=a.s1;y[frames+first+1]=b.s1;}
        if(j<=2){y[first+2]=a.s2;y[frames+first+2]=b.s2;}
        if(j<=3){y[first+3]=a.s3;y[frames+first+3]=b.s3;}
    }
}
)CLC";

class Maleoon {
    using ptr=void*;
    using U=uint32_t;
    using B=uint64_t;
    ptr lib=nullptr, ctx=nullptr, q=nullptr, prog=nullptr, dev=nullptr;
    ptr append=nullptr, score=nullptr,norm=nullptr,reduce=nullptr,logits=nullptr, project=nullptr;
    ptr x=nullptr, kv=nullptr, y=nullptr, p0=nullptr, p1=nullptr, p2=nullptr, w[2]{}, b[2]{};
    std::vector<ptr> buffers;
    std::vector<__fp16> halfInput;
    ptr vocQueue=nullptr,conv=nullptr,vin=nullptr,vout=nullptr,vb=nullptr;
    bool lightHift=false;
    struct PackedConv{ptr w=nullptr,b=nullptr;std::vector<float> bias;};
    std::unordered_map<const void*,PackedConv> convWeights;
#define CLAPI(F,R,...) R (*F)(__VA_ARGS__)=nullptr
    CLAPI(GetPlatformIDs,int,U,ptr*,U*);
    CLAPI(GetDeviceIDs,int,ptr,B,U,ptr*,U*);
    CLAPI(GetDeviceInfo,int,ptr,U,size_t,void*,size_t*);
    CLAPI(CreateContext,ptr,const intptr_t*,U,const ptr*,ptr,ptr,int*);
    CLAPI(CreateCommandQueue,ptr,ptr,ptr,B,int*);
    CLAPI(CreateProgramWithSource,ptr,ptr,U,const char**,const size_t*,int*);
    CLAPI(BuildProgram,int,ptr,U,const ptr*,const char*,ptr,ptr);
    CLAPI(GetProgramBuildInfo,int,ptr,ptr,U,size_t,ptr,size_t*);
    CLAPI(CreateKernel,ptr,ptr,const char*,int*);
    CLAPI(CreateBuffer,ptr,ptr,B,size_t,ptr,int*);
    CLAPI(SetKernelArg,int,ptr,U,size_t,const void*);
    CLAPI(EnqueueNDRangeKernel,int,ptr,ptr,U,const size_t*,const size_t*,const size_t*,U,const ptr*,ptr*);
    CLAPI(EnqueueWriteBuffer,int,ptr,ptr,U,size_t,size_t,const void*,U,const ptr*,ptr*);
    CLAPI(EnqueueReadBuffer,int,ptr,ptr,U,size_t,size_t,ptr,U,const ptr*,ptr*);
    CLAPI(ReleaseMemObject,int,ptr);
    CLAPI(Finish,int,ptr);
    CLAPI(ReleaseKernel,int,ptr);
    CLAPI(ReleaseProgram,int,ptr);
    CLAPI(ReleaseCommandQueue,int,ptr);
    CLAPI(ReleaseContext,int,ptr);
#undef CLAPI
    void check(int r){if(r)throw std::runtime_error("OpenCL error "+std::to_string(r));}
    ptr buf(size_t n,ptr src=nullptr){
        int r;ptr v=CreateBuffer(ctx,src?36:1,n,src,&r);check(r);buffers.push_back(v);return v;
    }
    template<typename... T>void launch(ptr k,size_t count,T... args){
        unsigned i=0;
        (check(SetKernelArg(k,i++,sizeof(T),&args)),...);
        size_t block=64, size=count*64;
        check(EnqueueNDRangeKernel(q,k,1,nullptr,&size,&block,0,nullptr,nullptr));
    }
public:
    std::string name;
    void init(unsigned char* data) {
        lib=dlopen("libOpenCL.so",RTLD_NOW);
        if(!lib)lib=dlopen("/vendor/lib64/libOpenCL.so",RTLD_NOW);
        if(!lib)throw std::runtime_error("OpenCL library unavailable");
#define LOAD(f) if(!(f=(decltype(f))dlsym(lib,"cl" #f)))throw std::runtime_error("missing " #f)
        LOAD(GetPlatformIDs);LOAD(GetDeviceIDs);LOAD(GetDeviceInfo);LOAD(CreateContext);
        LOAD(CreateCommandQueue);LOAD(CreateProgramWithSource);LOAD(BuildProgram);LOAD(GetProgramBuildInfo);
        LOAD(CreateKernel);LOAD(CreateBuffer);LOAD(SetKernelArg);LOAD(EnqueueNDRangeKernel);
        LOAD(EnqueueWriteBuffer);LOAD(EnqueueReadBuffer);LOAD(ReleaseMemObject);LOAD(ReleaseKernel);
        LOAD(Finish);LOAD(ReleaseProgram);LOAD(ReleaseCommandQueue);LOAD(ReleaseContext);
#undef LOAD
        ptr plat;
        check(GetPlatformIDs(1,&plat,nullptr));check(GetDeviceIDs(plat,4,1,&dev,nullptr));
        char text[2048]{};
        check(GetDeviceInfo(dev,0x102b,sizeof(text),text,nullptr));name=text;
        int r;
        ctx=CreateContext(nullptr,1,&dev,nullptr,nullptr,&r);check(r);
        q=CreateCommandQueue(ctx,dev,0,&r);check(r);
        auto src=kernels;prog=CreateProgramWithSource(ctx,1,&src,nullptr,&r);check(r);
        if(BuildProgram(prog,1,&dev,"-cl-std=CL1.2 -cl-fast-relaxed-math",nullptr,nullptr)){
            GetProgramBuildInfo(prog,dev,0x1183,sizeof(text)-1,text,nullptr);
            throw std::runtime_error(std::string("OpenCL build ")+text);
        }
        append=CreateKernel(prog,"append",&r);check(r);
        score=CreateKernel(prog,"score",&r);check(r);
        norm=CreateKernel(prog,"norm",&r);check(r);
        reduce=CreateKernel(prog,"reduce_v",&r);check(r);

        project=CreateKernel(prog,"project",&r);check(r);
        
        p0=buf(20*2048*4);p1=buf(20*768*4);p2=buf(20*768*4);
        for(int j=0;j<2;j++){
            size_t nw=768*(j?768:2048)*2;
            w[j]=buf(nw,data);data+=nw;b[j]=buf(768*4,data);data+=768*4;
        }
    }
    void attend(int layer,int past,const float *in,float *out){
        if(!kv){logits=buf(16*52*1504*4);kv=buf(24*1500*2048*2);x=buf(52*3072*4);y=buf(52*1024*4);}
        int base=layer*1500*2048;
        check(EnqueueWriteBuffer(q,x,1,0,50*3072*4,in,0,nullptr,nullptr));
        launch(append,50*16,x,kv,base+past*128);
        int len=past+50;
        launch(score,(16*13*((len+3)/4)+63)/64,x,kv,logits,base,len);
        launch(norm,16*52,logits,len);
        launch(reduce,16*13*16/64,logits,kv,y,base,len);
        check(EnqueueReadBuffer(q,y,1,0,50*1024*4,out,0,nullptr,nullptr));
    }
    void condition(const float* input,float *output,int n) {
        if(n<1||n>20)throw std::out_of_range("projector tokens");
        try{
        check(EnqueueWriteBuffer(q,p0,0,0,n*2048*4,input,0,nullptr,nullptr));
        launch(project,n*768,p0,w[0],b[0],p1,2048);
        launch(project,n*768,p1,w[1],b[1],p2,768);
        check(EnqueueReadBuffer(q,p2,1,0,n*768*4,output,0,nullptr,nullptr));
        }catch(...){Finish(q);throw;}
    }
    void enableHift(){
        int status;
        vocQueue=CreateCommandQueue(ctx,dev,0,&status);check(status);
        lightHift=(name.find("935")!=std::string::npos);
        conv=CreateKernel(prog,lightHift?"hift_q1_s":"hift_q1",&status);check(status);
        halfInput.resize(vocBytes/4);
        vin=buf(vocBytes/2);vout=buf(vocBytes);vb=buf(4096*4);
    }
    static constexpr size_t vocBytes=8u<<20;
    bool isLightHift()const{return lightHift;}
    __fp16* hiftHalfBuf(){return halfInput.data();}
    void hiftDispatch(const void*weights,const float*bias,float*dst,
                      size_t inElems,int stride,int frames,int cin,int cout,int taps,int dilation){
        size_t outBytes=size_t(frames)*cout*4;
        if(inElems*4>vocBytes||outBytes>vocBytes||cout>4096)throw std::runtime_error("HiFT shape");
        auto &packed=convWeights[weights];
        if(!packed.w){
            packed.w=buf(size_t(taps)*cin*cout*2,const_cast<void*>(weights));
            packed.b=buf(cout*4,const_cast<float*>(bias));
            packed.bias.assign(bias,bias+cout);
        }
        bool cached=packed.bias.size()==size_t(cout)&&!memcmp(packed.bias.data(),bias,cout*4);

        unsigned i=0;
        auto arg=[&](auto a){check(SetKernelArg(conv,i++,sizeof(a),&a));};
        arg(vin);arg(packed.w);arg(cached?packed.b:vb);arg(vout);arg(stride);arg(frames);
        arg(cin);arg(cout);arg(taps);arg(dilation);
        size_t local[2],global[2];
        if(lightHift){
            local[0]=4;local[1]=16;
            global[0]=size_t(((cout/2)+3)/4)*4;
            global[1]=size_t(((frames+3)/4+15)/16)*16;
        }else{
            local[0]=2;local[1]=32;
            global[0]=size_t(cout/4);
            global[1]=size_t((frames+255)/256)*32;
        }
        // In-order queue. Hold GGML inputs through the single blocking
        // readback, including the driver error path.
        try{
            check(EnqueueWriteBuffer(vocQueue,vin,0,0,inElems*2,halfInput.data(),0,nullptr,nullptr));
            if(!cached)check(EnqueueWriteBuffer(vocQueue,vb,0,0,cout*4,bias,0,nullptr,nullptr));
            check(EnqueueNDRangeKernel(vocQueue,conv,2,nullptr,global,local,0,nullptr,nullptr));
            check(EnqueueReadBuffer(vocQueue,vout,1,0,outBytes,dst,0,nullptr,nullptr));
        }catch(...){Finish(vocQueue);throw;}
    }
    void hift(const float*src,const void*weights,const float*bias,float*dst,
              int stride,int frames,int cin,int cout,int taps,int dilation){
        size_t inElems=size_t(stride)*(cin-1)+frames+(taps-1)*dilation;
        if(inElems*4>vocBytes)throw std::runtime_error("HiFT shape");
        size_t i0=0;
        for(;i0+8<=inElems;i0+=8){
            auto v=vcombine_f16(vcvt_f16_f32(vld1q_f32(src+i0)),vcvt_f16_f32(vld1q_f32(src+i0+4)));
            vst1q_f16(halfInput.data()+i0,v);
        }
        for(;i0<inElems;i0++)halfInput[i0]=src[i0];
        hiftDispatch(weights,bias,dst,inElems,stride,frames,cin,cout,taps,dilation);
    }
    ~Maleoon(){
        if(conv)ReleaseKernel(conv);
        if(vocQueue)ReleaseCommandQueue(vocQueue);
        for(auto v:buffers)ReleaseMemObject(v);
        for(auto k:{append,score,norm,reduce,project})if(k)ReleaseKernel(k);
        if(prog)ReleaseProgram(prog);
        if(q)ReleaseCommandQueue(q);
        if(ctx)ReleaseContext(ctx);
        if(lib)dlclose(lib);
    }
};
}
