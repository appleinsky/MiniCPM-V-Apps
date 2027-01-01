#pragma once
#include "ascend.hpp"
#include "whisper_block4x.hpp"
#include "maleoon.hpp"
namespace o55 {
struct Encoder {
    Npu npu;
    WhisperBlock4xNpu whisperB4;
    CpuKV cpu;
    Maleoon gpu;
    Linear conv1,conv2,p1,p2;
    // Host-resident Talker speech projector (2048->768->768 FP16, 4.3 MB) so Talker runs
    // 100% on CPU with ZERO CPU<->GPU OpenCL switching or blocking readbacks!
    std::vector<__fp16> projW0,projW1;
    F projB0,projB1;
    F bands=F(80*201),pos=F(1500*1024),dft=F(201*2*400);
    F x=F(50*1024),a=F(104*3072),b=F(104*4096),mel=F(104*80);
    Layer layer[24];
    Norm post;
    int past=0,chunk=0;
    int16_t tail[520]{};
    float peak=-10;
    float halfRowMax[104]{};
    void init(const std::string &dir, FILE *log = nullptr){
        npu.init(dir+"/audio.omc", dir+"/ffn-s8s8.omc");
        auto proj=File(dir+"/projector.f16").all<unsigned char>();
        require(proj.size()==4331520,"wrong speech projector");
        {
            const unsigned char *p=proj.data();
            projW0.resize(768*2048); memcpy(projW0.data(),p,projW0.size()*2); p+=projW0.size()*2;
            projB0.resize(768);      memcpy(projB0.data(),p,768*4);           p+=768*4;
            projW1.resize(768*768);  memcpy(projW1.data(),p,projW1.size()*2); p+=projW1.size()*2;
            projB1.resize(768);      memcpy(projB1.data(),p,768*4);
        }
        gpu.init(proj.data());
        File f(dir+"/whisper.s8");char magic[8];f.read(magic,8);
        require(!memcmp(magic,"O55A0001",8),"encoder format");
        f.read(bands.data(),bands.size()*4);f.read(pos.data(),pos.size()*4);
        conv1.load(f,256,1024);conv2.load(f,3072,1024);
        for(auto &l:layer)l.load(f);
        post.load(f);p1.load(f,1024,2048);p2.load(f,2048,2048);
        for(int k=0;k<201;k++)for(int i=0;i<400;i++){
            double ang=2*M_PI*i/400;
            float hann=(.5-.5*std::cos(ang))/32768.;
            dft[k*800+i]=std::cos(ang*k)*hann;
            dft[k*800+i+400]=std::sin(ang*k)*hann;
        }
        if(whisperB4.init(dir,layer,npu,cpu,log)){
            cpu.release();
            npu.ffn.cleanup();
            npu.releaseSlot1();
        } else if(npu.ffn.ready){
            // Self-verify Fused FFN (GELU WHT-512 + ReLU WHT-512) against 2-call baseline on real weights!
            F tx(50*1024), ref1(50*1024), got1(50*1024), ref2(50*2048), got2(50*2048);
            for(size_t i=0;i<tx.size();++i)tx[i]=0.35f*std::sin(float(i)*0.0137f)+0.2f*std::cos(float(i)*0.0073f);
            auto cosSim=[](const F&u,const F&v){
                double dot=0,nu=0,nv=0;
                for(size_t i=0;i<u.size();++i){dot+=double(u[i])*v[i];nu+=double(u[i])*u[i];nv+=double(v[i])*v[i];}
                return dot/std::sqrt(std::max(nu*nv,1e-18));
            };
            double t0=now();
            npu.linear(layer[0].up,tx.data(),b.data(),50,true,false);
            npu.linear(layer[0].down,b.data(),ref1.data(),50,false,false);
            double ms2g=now()-t0;
            t0=now();
            npu.fusedFfn(layer[0].up,layer[0].down,tx.data(),got1.data(),50,1,false);
            double msFg=now()-t0;
            double cosG=cosSim(ref1,got1);

            t0=now();
            npu.linear(p1,tx.data(),b.data(),50,false,false);
            for(int j=0;j<50*2048;++j)b[j]=std::max(0.f,b[j]);
            npu.linear(p2,b.data(),ref2.data(),50,false,false);
            double ms2r=now()-t0;
            t0=now();
            npu.fusedFfn(p1,p2,tx.data(),got2.data(),50,2,false);
            double msFr=now()-t0;
            double cosR=cosSim(ref2,got2);
            const bool ok=(cosG>=0.99&&cosR>=0.99);
            if(log){
                fprintf(log,"[WhisperFfn] verify %s gelu_cos=%.6f (fused=%.2fms vs 2call=%.2fms) relu_cos=%.6f (fused=%.2fms vs 2call=%.2fms) ion=%.1fMB\n",
                        ok?"PASS":"FAIL",cosG,msFg,ms2g,cosR,msFr,ms2r,npu.ffn.ionBytes/(1024.0*1024.0));
                if(!ok){
                    fprintf(log,"[WhisperFfn] diag ref1=[%.3f,%.3f,%.3f,%.3f] got1=[%.3f,%.3f,%.3f,%.3f] row0_cos=%.4f row32_cos=%.4f\n",
                            ref1[0],ref1[1],ref1[2],ref1[3],got1[0],got1[1],got1[2],got1[3],
                            cosSim(F(ref1.begin(),ref1.begin()+1024),F(got1.begin(),got1.begin()+1024)),
                            cosSim(F(ref1.begin()+32*1024,ref1.begin()+33*1024),F(got1.begin()+32*1024,got1.begin()+33*1024)));
                }
                fflush(log);
            }
            if(!ok)npu.ffn.ready=false;
        }
    }
    // PCM contains 16000 current samples and 480 lookahead samples.
    // Retain 20 ms of previous frames plus the 12.5 ms STFT half-window.
    void featuresRange(const int16_t*pcm,int start,int end,int prefix,float*rowMax){
        npu.team.run(end-start,8,[&](int lo,int hi){
            alignas(64) float s[400],pwr[201];
            for(int t=start+lo;t<start+hi;t++){
                for(int i=0;i<400;i++){
                    int j=(t-prefix)*160+i-200;
                    s[i]=j>=0?pcm[j]:chunk?tail[520+j]:pcm[-j];
                }
                for(int k=0;k<201;k++){
                    auto re=vdupq_n_f32(0),im=re;
                    const auto *w=&dft[800*k];
                    for(int i=0;i<400;i+=4){
                        auto val=vld1q_f32(s+i);
                        re=vfmaq_f32(re,val,vld1q_f32(w+i));im=vfmaq_f32(im,val,vld1q_f32(w+400+i));
                    }
                    float u=vaddvq_f32(re),v=vaddvq_f32(im);pwr[k]=u*u+v*v;
                }
                float localMax=-10.f;
                for(int j=0;j<80;j++){
                    const float *w=bands.data()+201*j;
                    auto acc=vdupq_n_f32(0);
                    for(int k=0;k<200;k+=4)acc=vfmaq_f32(acc,vld1q_f32(w+k),vld1q_f32(pwr+k));
                    float l=log10f(std::max(1e-10f,vaddvq_f32(acc)+pwr[200]*w[200]));
                    if(l>localMax)localMax=l;
                    mel[t*80+j]=l;
                }
                rowMax[t]=localMax;
            }
        });
    }
    // Live mode calls this at t=530 ms (8480 samples ready) while mic records the 2nd half.
    void featuresHalf(const int16_t*pcm){
        int prefix=chunk?2:0;
        featuresRange(pcm,0,50,prefix,halfRowMax);
    }
    void features(const int16_t*pcm,bool halfDone=false){
        int prefix=chunk?2:0, count=102+prefix;
        float rowMax[104]{};
        if(halfDone){
            memcpy(rowMax,halfRowMax,50*sizeof(float));
            featuresRange(pcm,50,count,prefix,rowMax);
        }else{
            featuresRange(pcm,0,count,prefix,rowMax);
        }
        for(int t=0;t<count;t++)if(rowMax[t]>peak)peak=rowMax[t];
        float floor=chunk<4?-10.f:peak-8;
        for(int i=0;i<count*80;i++)mel[i]=.25f*(std::max(floor,mel[i])+4);
        memcpy(tail,pcm+16000-520,sizeof(tail));
    }
    void step(const int16_t*pcm,size_t samples,float*out,bool halfDone=false){
        require(samples>=16480,"insufficient lookahead");
        auto &p=npu.p;
        p={};double begin=now();
        features(pcm,halfDone);p.mel=now()-begin;
        int frames=chunk?104:102;
        std::fill_n(a.data(),frames*256,0.f);
        for(int i=0;i<frames;i++)for(int j=-1;j<=1;j++)
            if(i+j>=0&&i+j<frames)memcpy(&a[i*256+(j+1)*80],&mel[(i+j)*80],80*4);
        for(int i=0;i<frames;i+=64)npu.linear(conv1,&a[i*256],&b[i*1024],std::min(64,frames-i),true);
        // Only evaluate the 50 retained stride-2 convolution outputs.
        for(int i=0;i<50;i++){
            int left=2*i+(chunk?2:0)-1;
            if(left<0){
                std::fill_n(a.data(),1024,0.f);memcpy(&a[1024],b.data(),2048*4);
            }else memcpy(&a[i*3072],&b[left*1024],3072*4);
        }
        npu.linear(conv2,a.data(),x.data(),50,true,false,&layer[0].qkv);
        if(past==1500)past=0;
        for(int j=0;j<50*1024;j++)x[j]+=pos[past*1024+j];
        if(whisperB4.ready){
            double tb=now();
            whisperB4.runAll24(50,past,x.data());
            p.run+=now()-tb;
        }else for(int i=0;i<24;i++){
            auto &l=layer[i];
            l.n1.run(npu.team,x.data(),a.data());
            npu.linear(l.qkv,a.data(),b.data(),50,false,false,&l.out);
            double t=now();cpu.attend(npu.team,i,past,b.data(),a.data());p.attn+=now()-t;
            if(npu.ffn.ready){
                npu.linear(l.out,a.data(),x.data(),50,false,true,nullptr,&l.up,&l.down);
                l.n2.run(npu.team,x.data(),a.data());
                const Linear *nextL=(i+1<24)?&layer[i+1].qkv:&conv1;
                npu.fusedFfn(l.up,l.down,a.data(),x.data(),50,1,true,nextL);
            }else{
                npu.linear(l.out,a.data(),x.data(),50,false,true,&l.up);
                l.n2.run(npu.team,x.data(),a.data());
                npu.linear(l.up,a.data(),b.data(),50,true,false,&l.down);
                const Linear *nextL=(i+1<24)?&layer[i+1].qkv:&p1;
                npu.linear(l.down,b.data(),x.data(),50,false,true,nextL);
            }
        }
        post.run(npu.team,x.data(),a.data());
        const float *projOut=a.data();
        if(npu.ffn.ready){
            npu.fusedFfn(p1,p2,a.data(),b.data(),50,2,false,nullptr);
            projOut=b.data();
        }else{
            npu.linear(p1,a.data(),b.data(),50,false,false,&p2);
            for(int j=0;j<50*2048;j++)b[j]=std::max(0.f,b[j]);
            npu.linear(p2,b.data(),a.data(),50);
        }
        for(int i=0;i<10;i++)for(int k=0;k<2048;k++){
            float sum=0;
            for(int j=0;j<5;j++)sum+=projOut[(i*5+j)*2048+k];
            out[i*2048+k]=sum*.2f;
        }
        past+=50;chunk++;
        p.wall=now()-begin;
    }
    // Pure-CPU NEON Talker speech projector (2048->768 ReLU -> 768), exact match to Maleoon::project.
    void conditionCpu(Team&team,const float*input,float*output,int n)const{
        require(n>=1&&n<=20&&!projW0.empty(),"cpu projector");
        alignas(64) float mid[20*768];
        auto gemv=[&](const float*x,const __fp16*w,const float*b,float*y,int k,bool relu){
            team.run(768,32,[&](int r0,int r1){
                for(int col=r0;col<r1;col+=4){
                    const __fp16 *w0=w+size_t(col)*k,*w1=w0+k,*w2=w1+k,*w3=w2+k;
                    for(int row=0;row<n;row++){
                        const float *xp=x+size_t(row)*k;
                        float32x4_t a0=vdupq_n_f32(0),a1=a0,a2=a0,a3=a0;
                        float32x4_t b0=a0,b1=a0,b2=a0,b3=a0;
                        for(int j=0;j<k;j+=8){
                            float32x4_t x0=vld1q_f32(xp+j),x1=vld1q_f32(xp+j+4);
                            float16x8_t h0=vld1q_f16(w0+j),h1=vld1q_f16(w1+j);
                            float16x8_t h2=vld1q_f16(w2+j),h3=vld1q_f16(w3+j);
                            a0=vfmaq_f32(a0,x0,vcvt_f32_f16(vget_low_f16(h0)));
                            b0=vfmaq_f32(b0,x1,vcvt_f32_f16(vget_high_f16(h0)));
                            a1=vfmaq_f32(a1,x0,vcvt_f32_f16(vget_low_f16(h1)));
                            b1=vfmaq_f32(b1,x1,vcvt_f32_f16(vget_high_f16(h1)));
                            a2=vfmaq_f32(a2,x0,vcvt_f32_f16(vget_low_f16(h2)));
                            b2=vfmaq_f32(b2,x1,vcvt_f32_f16(vget_high_f16(h2)));
                            a3=vfmaq_f32(a3,x0,vcvt_f32_f16(vget_low_f16(h3)));
                            b3=vfmaq_f32(b3,x1,vcvt_f32_f16(vget_high_f16(h3)));
                        }
                        float v[4]={
                            vaddvq_f32(vaddq_f32(a0,b0))+b[col],
                            vaddvq_f32(vaddq_f32(a1,b1))+b[col+1],
                            vaddvq_f32(vaddq_f32(a2,b2))+b[col+2],
                            vaddvq_f32(vaddq_f32(a3,b3))+b[col+3],
                        };
                        for(int t=0;t<4;t++)y[row*768+col+t]=relu?std::max(v[t],0.f):v[t];
                    }
                }
            });
        };
        gemv(input,projW0.data(),projB0.data(),mid,2048,true);
        gemv(mid,projW1.data(),projB1.data(),output,768,false);
    }
};
}
