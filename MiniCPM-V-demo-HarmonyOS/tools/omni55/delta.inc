// O55 single-snapshot GDN. Keep a 2 x 128 state tile in L1 through
// a whole audio block. Match ggml's four NEON FP32 dot accumulators.
if (!kda && K == 1 && S_v == 128 && n_tokens <= 40 && n_tokens >= 1) {
    const float *q[40], *k[40], *v[40];
    float decay[40], beta[40];
    for (int t=0;t<n_tokens;t++) {
        q[t]=(const float*)((const char*)src_q->data+iq3*nbq3+t*nbq2+iq1*nbq1);
        k[t]=(const float*)((const char*)src_k->data+ik3*nbk3+t*nbk2+ik1*nbk1);
        v[t]=(const float*)((const char*)src_v->data+iv3*nbv3+t*nbv2+iv1*nbv1);
        beta[t]=*(const float*)((const char*)src_beta->data+iv3*nbb3+t*nbb2+iv1*nbb1);
        decay[t]=expf(*(const float*)((const char*)src_g->data+iv3*nbg3+t*nbg2+iv1*nbg1));
    }
    auto reduce4=[](float32x4_t* a) {
        return vaddvq_f32(vaddq_f32(vaddq_f32(a[0],a[2]),vaddq_f32(a[1],a[3])));
    };
    // Carry K[t+1] dot-products while the updated state is still in
    // registers. Only the initial K needs a separate sweep over state.
    for(int j=0;j<128;j+=2){
        float *row=s_out+j*128;
        const float *prior=s_in+j*128;
        float32x4_t keydot[2][4]{};
        for(int i=0;i<128;i+=16){
#pragma unroll
            for(int z=0;z<4;z++){
                int h=i+4*z;
                auto key=vld1q_f32(k[0]+h);
#pragma unroll
                for(int r=0;r<2;r++)
                    keydot[r][z]=vfmaq_f32(keydot[r][z],vld1q_f32(prior+128*r+h),key);
            }
        }
        for(int t=0;t<n_tokens;t++){
            float update[2];
#pragma unroll
            for(int r=0;r<2;r++)
                update[r]=(v[t][j+r]-reduce4(keydot[r])*decay[t])*beta[t];
            float32x4_t score[2][4]{};
#pragma unroll
            for(int r=0;r<2;r++)
                for(int z=0;z<4;z++)keydot[r][z]=vdupq_n_f32(0);
            const float *next=t+1<n_tokens?k[t+1]:nullptr;
            for(int i=0;i<128;i+=16){
#pragma unroll
                for(int z=0;z<4;z++){
                    int h=i+4*z;
                    auto query=vld1q_f32(q[t]+h),key=vld1q_f32(k[t]+h);
                    auto look=next?vld1q_f32(next+h):vdupq_n_f32(0);
#pragma unroll
                    for(int r=0;r<2;r++){
                        auto a=vmulq_n_f32(vld1q_f32(prior+128*r+h),decay[t]);
                        a=vfmaq_n_f32(a,key,update[r]);
                        vst1q_f32(row+128*r+h,a);
                        score[r][z]=vfmaq_f32(score[r][z],a,query);
                        if(next)keydot[r][z]=vfmaq_f32(keydot[r][z],a,look);
                    }
                }
            }
            prior=row;
#pragma unroll
            for(int r=0;r<2;r++)
                attn_data[t*H*128+j+r]=reduce4(score[r])*scale;
        }
    }
    continue;
}
