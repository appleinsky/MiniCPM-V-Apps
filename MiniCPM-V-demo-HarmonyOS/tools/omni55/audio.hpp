#pragma once
#include "ascend.hpp"
#include "maleoon.hpp"
namespace o55 {
struct Encoder {
    Npu npu;
    CpuKV cpu;
    Maleoon gpu;
    Linear conv1,conv2,p1,p2;
    F bands=F(80*201),pos=F(1500*1024),dft=F(201*2*400);
    F x=F(50*1024),a=F(104*3072),b=F(104*4096),mel=F(104*80);
    Layer layer[24];
    Norm post;
    int past=0,chunk=0;
    int16_t tail[520]{};
    float peak=-10;
    float halfRowMax[104]{};
    void init(const std::string &dir){
        npu.init(dir+"/audio.omc");
        auto proj=File(dir+"/projector.f16").all<unsigned char>();
        require(proj.size()==4331520,"wrong speech projector");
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
        for(int i=0;i<24;i++){
            auto &l=layer[i];
            l.n1.run(npu.team,x.data(),a.data());
            npu.linear(l.qkv,a.data(),b.data(),50,false,false,&l.out);
            double t=now();cpu.attend(npu.team,i,past,b.data(),a.data());p.attn+=now()-t;
            npu.linear(l.out,a.data(),x.data(),50,false,true,&l.up);
            l.n2.run(npu.team,x.data(),a.data());
            npu.linear(l.up,a.data(),b.data(),50,true,false,&l.down);
            const Linear *nextL=(i+1<24)?&layer[i+1].qkv:&p1;
            npu.linear(l.down,b.data(),x.data(),50,false,true,nextL);
        }
        post.run(npu.team,x.data(),a.data());
        npu.linear(p1,a.data(),b.data(),50,false,false,&p2);
        for(int j=0;j<50*2048;j++)b[j]=std::max(0.f,b[j]);
        npu.linear(p2,b.data(),a.data(),50);
        for(int i=0;i<10;i++)for(int k=0;k<2048;k++){
            float sum=0;
            for(int j=0;j<5;j++)sum+=a[(i*5+j)*2048+k];
            out[i*2048+k]=sum*.2f;
        }
        past+=50;chunk++;
        p.wall=now()-begin;
    }
};
}
