#pragma once
#include "ascend.hpp"
#include "assemble.hpp"
#include "ggml.h"
#include <unistd.h>
#include <fcntl.h>
namespace o55 {
constexpr int guSize=1<<20, dnSize=1<<19;
constexpr int recordSize=guSize+4096+dnSize+8192;
constexpr long packedSize=10240L*recordSize;

// LUT24 format (2-bit LUT Gate/Up + 4-bit K64 Down) matching qwen4_moe_lut24_grp_p272.omc
// on both Kirin 9035 and Kirin X90: 1,060,864 B = 259 * 4096 B (exact O_DIRECT alignment!).
constexpr int lut24GuSize=1<<19, lut24DnSize=1<<19;
constexpr int lut24RecordSize=lut24GuSize+4096+lut24DnSize+8192;
constexpr long lut24PackedSize=10240L*lut24RecordSize;

// Signed 2-bit symmetric LUT {-6, -2, +2, +6} (qt0Lo = 0x0602FEFAu).
// Stores [N/128][K/64][128 rows][16 B], 4 consecutive 2-bit codes per byte.
inline void packRowsLut2(const float*x,int n,int k,uint8_t*w,float*d){
    static constexpr float kLevels[4]={-6.f,-2.f,2.f,6.f};
    for(int r=0;r<n;r++,x+=k){
        auto sum=vdupq_n_f32(0);
        for(int i=0;i<k;i+=4){auto a=vld1q_f32(x+i);sum=vfmaq_f32(sum,a,a);}
        float rms=std::sqrt(vaddvq_f32(sum)/k);
        float scale=std::max(1e-12f,rms*0.28f);
        // 2-step Lloyd-Max least-squares refinement for optimal {-6,-2,+2,+6} scale
        for(int iter=0;iter<2;iter++){
            float inv=1.f/scale,dot=0.f,norm=0.f;
            for(int i=0;i<k;i++){
                float v=x[i]*inv;
                int c=(v<-4.f)?0:(v<0.f?1:(v<4.f?2:3));
                float q=kLevels[c];
                dot+=q*x[i];norm+=q*q;
            }
            scale=std::max(1e-12f,dot/std::max(1.f,norm));
        }
        d[r]=scale;
        float inv=1.f/scale;
        for(int i=0;i<k;i+=64){
            auto dst=w+(r/128)*(128*k/4)+(i/64)*2048+(r%128)*16;
            for(int j=0;j<64;j+=4){
                uint8_t packed=0;
                for(int u=0;u<4;u++){
                    float v=x[i+j+u]*inv;
                    uint8_t c=(v<-4.f)?0u:(v<0.f?1u:(v<4.f?2u:3u));
                    packed|=uint8_t(c<<(2*u));
                }
                dst[j/4]=packed;
            }
        }
    }
}

// Signed, symmetric W4. Fit a scale for each output channel, then store
// adjacent input pairs in low/high nibble order. Both SoCs split K64 to K32.
inline void packRows(const float*x,int n,int k,uint8_t*w,float*d,bool k32){
    const auto lo=vdupq_n_s32(-8),hi=vdupq_n_s32(7);
    for(int r=0;r<n;r++,x+=k){
        auto sum=vdupq_n_f32(0);
        for(int i=0;i<k;i+=4){
            auto a=vld1q_f32(x+i);sum=vfmaq_f32(sum,a,a);
        }
        float scale=std::max(1e-12f,std::sqrt(vaddvq_f32(sum)/k)*0.34f);
        auto quant=[&](float32x4_t a,float inv){
            return vminq_s32(hi,vmaxq_s32(lo,vcvtnq_s32_f32(vmulq_n_f32(a,inv))));
        };
        float inv=1/scale;
        auto dot=vdupq_n_f32(0),norm=dot;
        for(int i=0;i<k;i+=4){
            auto a=vld1q_f32(x+i),q=vcvtq_f32_s32(quant(a,inv));
            dot=vfmaq_f32(dot,q,a);norm=vfmaq_f32(norm,q,q);
        }
        scale=vaddvq_f32(dot)/std::max(1.f,vaddvq_f32(norm));d[r]=scale;
        inv=scale>0?1/scale:0;
        for(int i=0;i<k;i+=64){
            auto dst=w+(r/128)*128*k/2+(i/64)*4096+(r%128)*(k32?16:32);
            for(int j=0;j<64;j+=16){
                const float*p=x+i+j;
                auto halves=[&](const float*t){
                    return vmovn_s16(vcombine_s16(vmovn_s32(quant(vld1q_f32(t),inv)),vmovn_s32(quant(vld1q_f32(t+4),inv))));
                };
                auto a=vreinterpretq_u8_s8(vcombine_s8(halves(p),halves(p+8)));
                auto b=vandq_u8(a,vdupq_n_u8(15));
                vst1_u8(dst+(k32?(j/32)*2048+(j%32)/2:j/2),vorr_u8(vget_low_u8(vuzp1q_u8(b,b)),vshl_n_u8(vget_low_u8(vuzp2q_u8(b,b)),4)));
            }
        }
    }
}
inline void convert(FILE*log,const std::string&dir){
    bool lut24=bytes(dir+"/lut24")>0;
    bool k32=!lut24&&bytes(dir+"/k32")>0;
    const int curGuSz=lut24?lut24GuSize:guSize;
    const int curDnSz=lut24?lut24DnSize:dnSize;
    const int curRecSz=lut24?lut24RecordSize:recordSize;
    const long curPackedSz=lut24?lut24PackedSize:packedSize;
    const auto path=dir+(lut24?"/moe-lut24.w24":(k32?"/moe-k32.w4":"/moe-v1.w4")),tmp=path+".partial";
    if(bytes(path)==curPackedSz)return;
    const auto ix=File(dir+"/index.w4").all<uint64_t>();
    require(ix.size()==81&&!memcmp(ix.data(),"O55W4v01",8),"layout");
    File src(dir+"/thinker.gguf"),out(tmp,"wb");
    Team team((kirin_npu::isKirinX90()||kirin_npu::isKirin9050())?8:4);
    double start=now();
    bool directTarget=!kirin_npu::isKirinX90()&&bytes(dir+"/buffered")<=0;
    if(directTarget){
        // Hint only. Some device filesystems do not support preallocation.
        int rc=posix_fallocate(fileno(out.f),0,curPackedSz);
        fprintf(log,"reserve_rc=%d\n",rc);
    }
    // Avoid filling the page cache with 15 GiB of throwaway dirty pages.
    // Only the packing stream uses this flag. Readers are opened separately.
    int output=fileno(out.f);
    bool directWrite=false;
#ifdef O_DIRECT
    if(directTarget){
        int flags=fcntl(output,F_GETFL);
        directWrite=flags>=0&&fcntl(output,F_SETFL,flags|O_DIRECT)==0;
    }
#endif
    fprintf(log,"direct_pack=%d lut24=%d\n",int(directWrite),int(lut24));
    for(int layer=0;layer<40;layer++){
        long base=ix[1+2*layer],stride=ix[2+2*layer];
        require((stride==2039808||stride==1769472)&&base>=0&&base<=21166751744L-stride*256,"index");
        std::atomic<bool> ok{true};
        team.run(256,4,[&](int a,int b){
            std::vector<uint8_t> raw(stride),scratch(curRecSz+4095);
            auto packed=reinterpret_cast<uint8_t*>((uintptr_t(scratch.data())+4095)&~uintptr_t(4095));
            F values(1<<20);
            for(int e=a;e<b;e++){
                if(pread(fileno(src.f),raw.data(),stride,base+stride*e)!=stride){ok=false;return;}
                for(int j=0;j<3;j++){
                    bool down=j==2;
                    auto type=down&&stride==2039808?GGML_TYPE_Q6_K:GGML_TYPE_Q4_K;
                    ggml_get_type_traits(type)->to_float(raw.data()+589824*j,values.data(),1<<20);
                    auto w=packed+(down?curGuSz+4096:j*(curGuSz/2));
                    auto d=(float*)(packed+(down?curRecSz-8192:curGuSz+j*2048));
                    if(lut24&&!down)packRowsLut2(values.data(),512,2048,w,d);
                    else packRows(values.data(),down?2048:512,down?512:2048,w,d,k32);
                }
                const off_t pos=(256L*layer+e)*curRecSz;
                if(pwrite(output,packed,curRecSz,pos)!=curRecSz){
                    // A filesystem can accept F_SETFL but reject direct writes.
                    if(!directWrite){ok=false;return;}
                    int fd=open(tmp.c_str(),O_WRONLY|O_CLOEXEC);
                    if(fd<0){ok=false;return;}
                    bool written=pwrite(fd,packed,curRecSz,pos)==curRecSz;
                    close(fd);
                    if(!written){ok=false;return;}
                }
            }
        });
        require(ok,"expert conversion IO");
        if(directTarget){
            // Source expert rows are not used again after this layer. Keep
            // dense weights available during the subsequent warm-up.
            posix_fadvise(fileno(src.f),base,stride*256,POSIX_FADV_DONTNEED);
        }
        fprintf(log,"packed=%d elapsed_ms=%.0f\n",layer+1,now()-start);
    }
    require(fsync(fileno(out.f))==0&&bytes(tmp)==curPackedSz&&rename(tmp.c_str(),path.c_str())==0,"commit experts");
    if(directTarget)posix_fadvise(fileno(out.f),0,curPackedSz,POSIX_FADV_DONTNEED);
    fprintf(log,"convert_ms=%.1f\n",now()-start);
}
}