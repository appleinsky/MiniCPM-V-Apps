// O55 full-attention layers. Four adjacent queries share each K/V read.
// Keep the model's mask and scale. Accumulation and softmax stay FP32.
const ggml_tensor *o55mask=dst->src[3];
float o55args[3];
memcpy(o55args,dst->op_params,sizeof(o55args));
if (!use_ref && DK==256 && DV==256 && neq3==1 && nek3==1 && nev3==1 &&
    neq1>=2 && neq1<=20 && nek1==nev1 && nek1<=2048 && neq2%nek2==0 && neq2%nev2==0 &&
    q->type==GGML_TYPE_F32 && k->type==GGML_TYPE_F16 && v->type==GGML_TYPE_F16 &&
    dst->type==GGML_TYPE_F32 && !dst->src[4] && o55args[1]==0 && o55args[2]==0 &&
    o55mask && o55mask->type==GGML_TYPE_F16 && o55mask->nb[0]==2 &&
    o55mask->ne[0]>=nek1 && o55mask->ne[1]>=neq1) {
    const int groups=(neq1+3)/4;
    for(int group=ith;group<groups*neq2;group+=nth){
        int h=group/groups,t0=(group%groups)*4,rows=std::min<int>(4,neq1-t0);
        const char *keys=(const char*)k->data+(h/(neq2/nek2))*nbk2;
        const char *vals=(const char*)v->data+(h/(neq2/nev2))*nbv2;
        const float *query[4];
        const __fp16 *mask[4];
        alignas(64) float scores[4][2048];
        float peak[4]={-INFINITY,-INFINITY,-INFINITY,-INFINITY};
        for(int t=0;t<rows;t++){
            query[t]=(const float*)((const char*)q->data+(t0+t)*nbq1+h*nbq2);
            mask[t]=(const __fp16*)((const char*)o55mask->data+(t0+t)*o55mask->nb[1]+(h%o55mask->ne[2])*o55mask->nb[2]);
        }
        int count=nek1;
        while(count>0){
            bool visible=false;
            for(int t=0;t<rows;t++)visible|=mask[t][count-1]!=-INFINITY;
            if(visible)break;
            --count;
        }
        for(int j=0;j<count;j++){
            auto key=(const __fp16*)(keys+j*nbk1);
            float32x4_t dot[4][2]{};
            for(int i=0;i<256;i+=8){
                auto pair=vld1q_f16(key+i);
                auto a=vcvt_f32_f16(vget_low_f16(pair)),b=vcvt_f32_f16(vget_high_f16(pair));
#pragma unroll
                for(int t=0;t<4;t++)if(t<rows){
                    dot[t][0]=vfmaq_f32(dot[t][0],a,vld1q_f32(query[t]+i));
                    dot[t][1]=vfmaq_f32(dot[t][1],b,vld1q_f32(query[t]+i+4));
                }
            }
            for(int t=0;t<rows;t++){
                float s=vaddvq_f32(vaddq_f32(dot[t][0],dot[t][1]))*o55args[0]+mask[t][j];
                scores[t][j]=s;peak[t]=std::max(peak[t],s);
            }
        }
        for(int t=0;t<rows;t++){
            float total=0;
            for(int j=0;j<count;j++){
                float z=peak[t]==-INFINITY?0.f:expf(scores[t][j]-peak[t]);
                scores[t][j]=z;total+=z;
            }
            peak[t]=total>0?1.f/total:0.f;
        }
        for(int i=0;i<256;i+=16){
            float32x4_t acc[4][4]{};
            for(int j=0;j<count;j++){
                auto p=(const __fp16*)(vals+j*nbv1)+i;
                auto x=vld1q_f16(p),y=vld1q_f16(p+8);
                float32x4_t vs[]={vcvt_f32_f16(vget_low_f16(x)),vcvt_f32_f16(vget_high_f16(x)),
                                  vcvt_f32_f16(vget_low_f16(y)),vcvt_f32_f16(vget_high_f16(y))};
#pragma unroll
                for(int t=0;t<4;t++)if(t<rows){
#pragma unroll
                    for(int r=0;r<4;r++)acc[t][r]=vfmaq_n_f32(acc[t][r],vs[r],scores[t][j]);
                }
            }
            for(int t=0;t<rows;t++){
                auto out=(float*)((char*)dst->data+h*nb1+(t0+t)*nb2)+i;
                for(int r=0;r<4;r++)vst1q_f32(out+r*4,vmulq_n_f32(acc[t][r],peak[t]));
            }
        }
    }
    return;
}