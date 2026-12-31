#pragma once
#include "single.hpp"
#include "smmla.hpp"
#include "ufs.hpp"
#include <array>
#include <type_traits>

extern "C" void ggml_vec_swiglu_f32(int,float*,const float*,const float*);
namespace o55 {
struct Moe;
inline Moe *activeMoe=nullptr;
struct Moe {
    struct Layer {
        int index;
        const int8_t *gate=nullptr,*up=nullptr;
        const float *gs=nullptr,*us=nullptr;
        const int8_t *down=nullptr;
        const float *ds=nullptr;
        alignas(64) int8_t q[20*2048]{};
        float activation[20*512]{},result[20*1024]{},scale[20]{};
        int resident[256];
        float heat[256]{};
        uint8_t prior[256]{};
        Layer(){std::fill_n(resident,256,-1);}
    } layers[40];
    struct Profile {
        int shared=0,hits=0,unique=0,waves=0,groups=0,routes=0,total=0,cpu=0;
        double stage=0,exec=0,tail=0;
    } p;
    struct Group {
        int id=0,n=0;
        bool miss=false;
        uint8_t* data=nullptr;
        int tok[20];
        float w[20];
    };
    struct StreamSlot {
        OH_NNExecutor *ex=nullptr;
        NN_Tensor *in[9]{},*out=nullptr;
        uint8_t *buf[10]{};
        int tok[272]{};
        int rows=0;
        size_t jobUsed[9]{};
        size_t written=0;
        std::mutex mu;
        std::condition_variable cv;
        std::thread worker;
        bool stop=false,hasJob=false,done=true,asyncReady=false;
        OH_NN_ReturnCode rc=OH_NN_SUCCESS;
        bool init(size_t dev,const std::string &omc,int curGuSz,int curDnSz,bool tryAsync){
            ex=kirin_npu::loadSuperKernelOmc(dev,omc);
            if(!ex)return false;
            size_t sum=0;
            const size_t minimum[]={272*2048,272*4,size_t(32)*curGuSz,32*4096,size_t(32)*curDnSz,32*8192,272*4,512,64,272*4096};
            for(int i=0;i<=9;i++){
                auto &t=i==9?out:in[i];
                t=kirin_npu::allocSuperKernelTensor(dev,ex,i%9,i<9,sum);
                size_t n=0;
                if(!t||OH_NNTensor_GetSize(t,&n)!=OH_NN_SUCCESS||n<minimum[i])return false;
                buf[i]=(uint8_t*)OH_NNTensor_GetDataBuffer(t);
                if(!buf[i])return false;
            }
            if(tryAsync){
                asyncReady=true;
                worker=std::thread([this]{
                    kirin_npu::pinThreadToKirinComputeCores();
                    for(;;){
                        size_t u[9],w=0;
                        {
                            std::unique_lock<std::mutex> g(mu);
                            cv.wait(g,[&]{return stop||hasJob;});
                            if(stop)return;
                            memcpy(u,jobUsed,sizeof(u));
                            w=written;
                            hasJob=false;
                        }
                        OH_NN_ReturnCode st=kirin_npu::kirinNpuRunSync(ex,in,9,&out,1,0,u,&w);
                        {
                            std::lock_guard<std::mutex> g(mu);
                            rc=st;done=true;
                        }
                        cv.notify_one();
                    }
                });
            }
            return true;
        }
        ~StreamSlot(){
            if(worker.joinable()){
                {std::lock_guard<std::mutex> g(mu);stop=true;}
                cv.notify_all();
                worker.join();
            }
            for(auto &t:in)if(t)OH_NNTensor_Destroy(&t);
            if(out)OH_NNTensor_Destroy(&out);
            if(ex)OH_NNExecutor_Destroy(&ex);
        }
        void stageOne(int j,const uint8_t *ptr,int guSz,int dnSz,int recSz){
            kirin_npu::memcpyNtArm64(buf[2]+size_t(j)*guSz,ptr,guSz);
            memcpy(buf[3]+j*4096,ptr+guSz,4096);
            kirin_npu::memcpyNtArm64(buf[4]+size_t(j)*dnSz,ptr+guSz+4096,dnSz);
            memcpy(buf[5]+j*8192,ptr+recSz-8192,8192);
        }
        void prepMeta(Group *g,int n,const int8_t *x,const float *sc,bool isLut24){
            rows=0;
            auto meta=(int*)buf[7];
            memset(meta,0,512);
            for(int j=0;j<n;j++){
                auto &a=g[j];
                meta[4*j]=rows;meta[4*j+1]=a.n;
                for(int i=0;i<a.n;i++,rows++){
                    int t=tok[rows]=a.tok[i];
                    memcpy(buf[0]+2048*rows,x+2048*t,2048);
                    ((float*)buf[1])[rows]=sc[t];((float*)buf[6])[rows]=a.w[i];
                }
            }
            memset(buf[0]+2048*rows,0,16*2048);
            memset(buf[1]+4*rows,0,64);memset(buf[6]+4*rows,0,64);
            memset(buf[8],0,64);((int*)buf[8])[0]=n;((int*)buf[8])[1]=1;
            if(isLut24)((uint32_t*)buf[8])[2]=0x0602FEFAu;
        }
        bool submitAsync(int n,int guSz,int dnSz){
            const size_t used[]={size_t(rows+16)*2048,size_t(rows+16)*4,size_t(n)*guSz,size_t(n)*4096,
                                 size_t(n)*dnSz,size_t(n)*8192,size_t(rows+16)*4,512,64};
            size_t outBytes=size_t(rows)*4096;
            if(!asyncReady){
                OH_NN_ReturnCode st=kirin_npu::kirinNpuRunSync(ex,in,9,&out,1,0,used,&outBytes);
                {std::lock_guard<std::mutex> g(mu);done=true;rc=st;}
                return st==OH_NN_SUCCESS;
            }
            {
                std::lock_guard<std::mutex> g(mu);
                memcpy(jobUsed,used,sizeof(jobUsed));
                written=outBytes;
                done=false;hasJob=true;rc=OH_NN_SUCCESS;
            }
            cv.notify_one();
            return true;
        }
        bool waitAndScatter(float *y){
            {std::unique_lock<std::mutex> g(mu);cv.wait(g,[&]{return done;});}
            if(rc!=OH_NN_SUCCESS)return false;
            for(int i=0;i<rows;i++){
                auto dst=y+tok[i]*2048;
                auto src=(const __fp16*)buf[9]+i*2048;
                for(int j=0;j<2048;j+=8){
                    auto v=vld1q_f16(src+j);
                    vst1q_f32(dst+j,vaddq_f32(vld1q_f32(dst+j),vcvt_f32_f16(vget_low_f16(v))));
                    vst1q_f32(dst+j+4,vaddq_f32(vld1q_f32(dst+j+4),vcvt_f32_f16(vget_high_f16(v))));
                }
            }
            return true;
        }
    };
    StreamSlot st[2];
    bool dualNpu=false;
    OH_NNExecutor* ex=nullptr;
    NN_Tensor* in[9]{},*out=nullptr;
    uint8_t* buf[10]{};
    uint8_t* pool=nullptr;
    Team team{8};
    std::mutex lock;
    std::condition_variable finished;
    int pending=0;
    bool hybrid=true;
    bool contextGuard=false,adaptive=false;
    bool guard=false, overlap=false, sparse=false, light=false;
    std::atomic<int> waiting{0};
    std::mutex readyLock;
    std::condition_variable staged;
    decltype(&singleExpert<false>) single=&singleExpert<false>;
    decltype(&pairExpert<false>) pairFn=&pairExpert<false>;
    float mass=.90f;
    bool reuse=false;
    bool cpuPairOffload=false;
    bool lut24=false;
    bool arTop4=false,arTop3=false,arTop2=false;
    std::atomic<bool> silentPrefill{false};
    int curGuSz=guSize,curDnSz=dnSize,curRecSz=recordSize;
    F partial=F(320*2048);
    std::atomic<bool> failedRead{false};
    int fd=-1,dfd=-1,slots=0,budget=8;
    bool priming=true;
    int backoff=0,limited=0;
    int lanes()const{return backoff?5:8;}
    std::atomic<const char*> error{nullptr};
    static constexpr int cap=32;
    Moe()=default;
    Moe(const Moe&)=delete;
    ~Moe(){
        if(activeMoe==this)activeMoe=nullptr;
        if(fd>=0)close(fd);
        if(dfd>=0)close(dfd);
        free(pool);
    }
    void init(const std::string&dir,int k){
        pairEnabled=bytes(dir+"/share")>0;
        overlapDown=pairEnabled&&bytes(dir+"/down-async")>0;
        adaptive=bytes(dir+"/adaptive")>0;
        contextGuard=bytes(dir+"/context")>0;
        light=bytes(dir+"/light")>0;
        sparse=bytes(dir+"/sparse")>0;
        guard=bytes(dir+"/guard")>0;
        overlap=bytes(dir+"/overlap")>0;
        reuse=bytes(dir+"/reuse")>0;
        if(bytes(dir+"/lean")>0)mass=.50f;
        else if(bytes(dir+"/medium")>0)mass=.72f;
        budget=k;hybrid=bytes(dir+"/all-npu")<=0;
        lut24=bytes(dir+"/lut24")>0;
        arTop4=bytes(dir+"/ar-top4")>0;
        arTop3=bytes(dir+"/ar-top3")>0;
        arTop2=bytes(dir+"/ar-top2")>0;
        bool k32=!lut24&&bytes(dir+"/k32")>0;
        curGuSz=lut24?lut24GuSize:guSize;
        curDnSz=lut24?lut24DnSize:dnSize;
        curRecSz=lut24?lut24RecordSize:recordSize;
        if(lut24){single=&singleExpertLut24;pairFn=&pairExpertLut24;}
        else if(k32){single=&singleExpert<true>;pairFn=&pairExpert<true>;}
        cpuPairOffload=kirin_npu::isKirinX90()&&hybrid&&bytes(dir+"/pair-cpu")>0;
        auto path=dir+(lut24?"/moe-lut24.w24":(k32?"/moe-k32.w4":"/moe-v1.w4"));
        const long needSz=lut24?lut24PackedSize:packedSize;
        fd=open(path.c_str(),O_RDONLY|O_CLOEXEC);
        require(fd>=0&&bytes(path)==needSz,"packed experts");
        posix_fadvise(fd,0,0,POSIX_FADV_RANDOM);
#ifdef O_DIRECT
        if(bytes(dir+"/buffered")<=0&&(!kirin_npu::isKirinX90()||bytes(dir+"/direct")>0))
            dfd=open(path.c_str(),O_RDONLY|O_CLOEXEC|O_DIRECT);
#endif
        const size_t *ds=nullptr;uint32_t cnt=0;
        require(OH_NNDevice_GetAllDevicesID(&ds,&cnt)==OH_NN_SUCCESS&&cnt,"no NNRT");
        const std::string omcPath=dir+(lut24?"/moe-lut24.omc":(k32?"/moe-k32.omc":"/moe-w4.omc"));
        const bool wantDual=bytes(dir+"/dual-npu")>0;
        require(st[0].init(ds[0],omcPath,curGuSz,curDnSz,wantDual),"load MoE operator");
        ex=st[0].ex;out=st[0].out;
        for(int i=0;i<9;i++)in[i]=st[0].in[i];
        for(int i=0;i<10;i++)buf[i]=st[0].buf[i];
        if(wantDual&&st[0].asyncReady){
            dualNpu=st[1].init(ds[0],omcPath,curGuSz,curDnSz,true)&&st[1].asyncReady;
        }
        slots=kirin_npu::isKirinX90()?22:11;
        if(bytes(dir+"/warm")>0)slots=kirin_npu::isKirinX90()?(lut24?72:48):(lut24?24:16);
        if(!kirin_npu::isKirinX90()&&bytes(dir+"/hot")>0)
            slots=lut24?(bytes(dir+"/dense-w4")>0?44:30):20;
        if(bytes(dir+"/nocache")>0)slots=0;
        require(!posix_memalign((void**)&pool,4096,size_t(slots*40+160)*curRecSz),"MoE cache");
        for(int i=0;i<40;i++)layers[i].index=i;
        activeMoe=this;
    }
    void fetch(int record,uint8_t*ptr){
        auto start=now();
        const long off=long(record)*curRecSz;
        if(dfd>=0&&pread(dfd,ptr,curRecSz,off)==curRecSz)directBytes+=curRecSz;
        else if(pread(fd,ptr,curRecSz,off)!=curRecSz){failedRead=true;return;}
        requested+=curRecSz;reads++;
        if(now()-start>=10)slow++;
    }
    // Freeze admission for the whole layer before launching either wave.
    // Hot misses are read into their final slots, without a second copy.
    void assign(Layer&l,Group*g,int n,const int*map){
        int count=0;
        for(int s:l.resident)count+=s>=0;
        for(int j=0;j<n;j++){
            int id=g[j].id;
            int &slot=l.resident[id];
            g[j].miss=slot<0;
            if(slot>=0)p.hits++;
            else if(count<slots)slot=count++;
            else if(slots){
                int victim=-1;
                for(int e=0;e<256;e++)if(l.resident[e]>=0&&map[e]<0&&
                     (victim<0||l.heat[e]<l.heat[victim]))victim=e;
                if(victim>=0&&l.heat[id]>l.heat[victim]*1.08f){
                    slot=l.resident[victim];l.resident[victim]=-1;
                }
            }
            g[j].data=pool+size_t(slot>=0?l.index*slots+slot:40*slots+j)*curRecSz;
        }
    }
    void stage(int j,const uint8_t*ptr){
        kirin_npu::memcpyNtArm64(buf[2]+size_t(j)*curGuSz,ptr,curGuSz);
        memcpy(buf[3]+j*4096,ptr+curGuSz,4096);
        kirin_npu::memcpyNtArm64(buf[4]+size_t(j)*curDnSz,ptr+curGuSz+4096,curDnSz);
        memcpy(buf[5]+j*8192,ptr+curRecSz-8192,8192);
    }
    int order[160];
    void prioritize(Group*g,int n,int offset=0){
        int lo=0,hi=n;
        for(int i=0;i<n;i++)order[offset+(g[i].miss?lo++:--hi)]=i;
    }
    void startReadsSlot(int si,int layer,Group*g,int n,bool doStage=false){
        prioritize(g,n);
        team.start(n,1,[this,si,g,layer,doStage](int pos,int){
            int i=order[pos];
            if(g[i].miss)fetch(layer*256+g[i].id,g[i].data);
            if(doStage&&!failedRead)st[si].stageOne(i,g[i].data,curGuSz,curDnSz,curRecSz);
        },lanes());
    }
    void startReads(int layer,Group*g,int n,bool first=false){
        startReadsSlot(0,layer,g,n,first);
    }
    void doSingle(int layer,Group*g,int i,const int8_t*q,const float*sc){
        auto &a=g[i];
        if(a.miss)fetch(layer*256+a.id,a.data);
        if(failedRead)return;
        if(a.n==2){
            int t0=a.tok[0],t1=a.tok[1];
            pairFn(a.data,q+t0*2048,sc[t0],a.w[0],partial.data()+4096*i,
                          q+t1*2048,sc[t1],a.w[1],partial.data()+4096*i+2048);
        }else{
            int t=a.tok[0];
            single(a.data,q+t*2048,sc[t],a.w[0],partial.data()+4096*i);
        }
    }
    void startSingles(int layer,Group*g,int n,const int8_t*q,const float*sc){
        prioritize(g,n);p.cpu+=n;
        team.start(n,1,[=](int pos,int){doSingle(layer,g,order[pos],q,sc);},lanes());
    }
    void pipelineSlot(int si,int layer,Group*g,int n,int singles,const int8_t*q,const float*sc){
        prioritize(g,n);prioritize(g+n,singles,n);p.cpu+=singles;
        waiting=n;
        team.start(n+singles,1,[=](int pos,int){
            int i=order[pos];
            if(pos>=n){doSingle(layer,g+n,i,q,sc);return;}
            if(g[i].miss)fetch(layer*256+g[i].id,g[i].data);
            if(!failedRead)st[si].stageOne(i,g[i].data,curGuSz,curDnSz,curRecSz);
            if(waiting.fetch_sub(1)==1){
                std::lock_guard<std::mutex> guard(readyLock);
                staged.notify_one();
            }
        },lanes());
        team.assistPrefix(n);
    }
    void pipeline(int layer,Group*g,int n,int singles,const int8_t*q,const float*sc){
        pipelineSlot(0,layer,g,n,singles,q,sc);
    }
    void reduceSingles(Group*g,int n,float*y){
        auto start=now();
        team.wait();
        if(failedRead){error="single expert read";return;}
        for(int i=0;i<n;i++){
            for(int k=0;k<g[i].n;k++){
                auto dst=y+2048*g[i].tok[k];
                auto src=partial.data()+4096*i+2048*k;
                for(int j=0;j<2048;j+=4)vst1q_f32(dst+j,vaddq_f32(vld1q_f32(dst+j),vld1q_f32(src+j)));
            }
        }
        p.tail+=now()-start;
    }
    void wave(Layer&l,Group*g,int n,int next,bool first,int singles,const int8_t*x,const float*sc,float*y){
        double start=now();
        int tok[160],rows=0;
        auto meta=(int*)buf[7];
        memset(meta,0,512);
        for(int j=0;j<n;j++){
            auto &a=g[j];
            meta[4*j]=rows;meta[4*j+1]=a.n;
            for(int i=0;i<a.n;i++,rows++){
                int t=tok[rows]=a.tok[i];
                memcpy(buf[0]+2048*rows,x+2048*t,2048);
                ((float*)buf[1])[rows]=sc[t];((float*)buf[6])[rows]=a.w[i];
            }
        }
        memset(buf[0]+2048*rows,0,16*2048);
        memset(buf[1]+4*rows,0,64);memset(buf[6]+4*rows,0,64);
        memset(buf[8],0,64);((int*)buf[8])[0]=n;((int*)buf[8])[1]=1;
        if(lut24)((uint32_t*)buf[8])[2]=0x0602FEFAu;
        const bool joined=overlap&&first&&singles>0;
        if(joined){
            std::unique_lock<std::mutex> guard(readyLock);
            staged.wait(guard,[&]{return waiting.load()==0;});
        }else team.wait();
        if(failedRead){
            if(joined)team.wait();
            error="packed expert read";return;
        }
        if(!first)team.run(n,1,[&](int j,int){stage(j,g[j].data);});
        if(error.load())return;
        p.stage+=now()-start;start=now();
        const size_t used[]={size_t(rows+16)*2048,size_t(rows+16)*4,size_t(n)*curGuSz,size_t(n)*4096,
                             size_t(n)*curDnSz,size_t(n)*8192,size_t(rows+16)*4,512,64};
        size_t written=size_t(rows)*4096;
        if(next)startReads(l.index,g+n,next);
        else if(singles&&!joined)startSingles(l.index,g+n,singles,x,sc);
        if(kirin_npu::kirinNpuRunSync(ex,in,9,&out,1,0,used,&written)!=OH_NN_SUCCESS){
            error="MoE dispatch";
        }
        p.exec+=now()-start;p.waves++;
        for(int i=0;i<rows;i++){
            auto dst=y+tok[i]*2048;
            auto src=(const __fp16*)buf[9]+i*2048;
            for(int j=0;j<2048;j+=8){
                auto v=vld1q_f16(src+j);
                vst1q_f32(dst+j,vaddq_f32(vld1q_f32(dst+j),vcvt_f32_f16(vget_low_f16(v))));
                vst1q_f32(dst+j+4,vaddq_f32(vld1q_f32(dst+j+4),vcvt_f32_f16(vget_high_f16(v))));
            }
        }
        if(error.load()&&next)team.wait();
        if(singles)reduceSingles(g+n,singles,y);
    }
    // Compare both hardware paths on the same stored weights, including an
    // unaligned second group and a partial last NPU tile. Outside replay time.
    void verify(FILE*f){
        Group g[2];
        alignas(64) int8_t x[3*2048];
        for(int i=0;i<3*2048;i++)x[i]=int((i*57+i/13)%251)-125;
        float scales[]={.004f,.008f,.002f};
        F y(3*2048),ref(2048);
        for(int i=0;i<2;i++){
            auto &a=g[i];a.id=1+17*i;a.data=pool+size_t(40*slots+i)*curRecSz;
            a.miss=true;a.n=i?2:1;
            for(int j=0;j<a.n;j++){a.tok[j]=i+j;a.w[j]=.125f*(1+i+j);}
        }
        startReads(0,g,2,true);wave(layers[0],g,2,0,true,0,x,scales,y.data());
        require(!error.load(),"MoE self-test IO");
        double peak=0;
        for(auto &a:g)for(int j=0;j<a.n;j++){
            int t=a.tok[j];
            single(a.data,x+t*2048,scales[t],a.w[j],ref.data());
            double e=0,d=0;
            for(int i=0;i<2048;i++){
                double r=ref[i],v=y[t*2048+i]-r;
                e+=v*v;d+=r*r;
            }
            require(d>0&&std::isfinite(e)&&std::isfinite(d),"MoE nonfinite self-test");
            peak=std::max(peak,std::sqrt(e/d));
        }
        fprintf(f,"w4_test_rel_l2=%.7f slots=%d floor=%d mass=%.2f reuse=%d hybrid=%d lut24=%d dual_npu=%d\n",
                peak,slots,budget,mass,reuse,hybrid,int(lut24),int(dualNpu));
        require(peak<.035,"CPU and NPU expert mismatch");
        // Verify bit-exact equivalence between pairExpert and singleExpert (both W4 and LUT24).
        F py0(2048),py1(2048),sy0(2048),sy1(2048);
        pairFn(g[1].data,x+2048,scales[1],g[1].w[0],py0.data(),x+4096,scales[2],g[1].w[1],py1.data());
        single(g[1].data,x+2048,scales[1],g[1].w[0],sy0.data());
        single(g[1].data,x+4096,scales[2],g[1].w[1],sy1.data());
        require(!memcmp(py0.data(),sy0.data(),2048*4)&&!memcmp(py1.data(),sy1.data(),2048*4),"pairExpert mismatch");
    }
    // Shared gate/up consume the exact post-RMSNorm Q8 rows used for
    // routed W4 experts. Use spare GGML workers during UFS & NNRT work.
    const uint8_t *head=nullptr;
    const ggml_tensor *headTensor=nullptr;
    size_t headBytes=0;
    bool pairEnabled=false, pairReady=false;
    std::atomic<int> pairCol{0},tilesDone{0};
    bool overlapDown=false;
    F downResult=F(20*2048);
    void share(Layer&l,int m,const int8_t*q,const float*sc,int nth){
        if(!l.gate)return;
        ++p.shared;
        for(int r=0;r<m;r+=2){
            l.scale[r]=sc[r];l.scale[r+1]=r+1<m?sc[r+1]:0;
            for(int j=0;j<2048;j+=8){
                auto a=vld1_s8(q+2048*r+j);
                auto b=r+1<m?vld1_s8(q+2048*(r+1)+j):vdup_n_s8(0);
                vst1q_s8(l.q+2048*r+2*j,vcombine_s8(a,b));
            }
        }
        tilesDone=0;pairCol=0;
        if(nth==1){pairWork(l,m);return;}
        {std::lock_guard<std::mutex> g(lock);pairReady=true;}
        finished.notify_all();
    }
    void pairWork(Layer&l,int m){
        // One worker owns both branches for the same columns. Complete the
        // activation before the existing routed-MoE completion barrier.
        for(;;){
            int first=pairCol.fetch_add(32,std::memory_order_relaxed);
            if(first>=512)break;
            for(int r=0;r<m;r+=10){
                int h=std::min(10,m-r);
                auto a=l.q+r*2048;
                auto dst=l.result+r*1024;
                for(int u=0;u<2;u++){
                    auto w=u?l.up:l.gate;
                    auto sc=u?l.us:l.gs;
                    auto out=dst+512*u;
                    if(h<=2)smmlaTile<1>(w,sc,2048,1024,a,l.scale+r,out,first,first+32,h);
                    else if(h<=6)smmlaTile<3>(w,sc,2048,1024,a,l.scale+r,out,first,first+32,h);
                    else smmlaTile<5>(w,sc,2048,1024,a,l.scale+r,out,first,first+32,h);
                }
                for(int j=0;j<h;j++){
                    auto x=dst+j*1024+first;
                    ggml_vec_swiglu_f32(32,l.activation+512*(r+j)+first,x,x+512);
                }
            }
            if(overlapDown&&tilesDone.fetch_add(1,std::memory_order_acq_rel)==15)finishDown(l,m);
        }
    }
    // The last finished gate tile owns the entire down projection. Its
    // acquire observes every producer's activation stores. The existing
    // graph barrier publishes the result to the next GGML node.
    void finishDown(Layer &l,int m){
        alignas(64) int8_t packed[20*512],pair[2][512];
        float sc[20]{};
        for(int r=0;r<m;r+=2){
            for(int j=0;j<2;j++){
                if(r+j<m)kirin_npu::quantizeVecToI8_NEON(l.activation+512*(r+j),pair[j],sc[r+j],512);
                else memset(pair[j],0,512);
            }
            for(int j=0;j<512;j+=8)
                vst1q_s8(packed+512*r+2*j,vcombine_s8(vld1_s8(pair[0]+j),vld1_s8(pair[1]+j)));
        }
        for(int r=0;r<m;r+=10){
            int h=std::min(m-r,10);
            auto run=[&](auto count){
                smmlaTile<decltype(count)::value>(l.down,l.ds,512,2048,packed+512*r,sc+r,
                    downResult.data()+2048*r,0,2048,h);
            };
            if(h<=2)run(std::integral_constant<int,1>{});
            else if(h<=4)run(std::integral_constant<int,2>{});
            else if(h<=6)run(std::integral_constant<int,3>{});
            else if(h<=8)run(std::integral_constant<int,4>{});
            else run(std::integral_constant<int,5>{});
        }
    }
    static void collectDown(ggml_tensor*dst,int ith,int nth,void*arg){
        auto &s=*static_cast<Moe*>(arg);
        for(int i=ith;i<dst->ne[1];i+=nth)
            memcpy((float*)dst->data+2048*i,s.downResult.data()+2048*i,2048*sizeof(float));
    }
    void compute(ggml_tensor*dst,Layer&l,int nth){
        auto x=dst->src[0],ids=dst->src[1],w=dst->src[2];
        int m=x->ne[1],k=ids->ne[0];
        require(x->nb[0]==4&&ids->nb[0]==4&&w->nb[1]==4,"MoE strides");
        require(m>0&&m<=20&&k==8&&m==ids->ne[1]&&w->ne[1]==k&&w->ne[2]==m,"MoE shape");
        alignas(64) int8_t q[2048*20];
        float sc[20];
        Group groups[160];
        int map[256],n=0;
        std::fill_n(map,256,-1);
        for(auto &h:l.heat)h*=m>1?.70f:.95f;
        // Only reuse a route if it is in the current row's actual top eight.
        // Plan shared reads deterministically, independent of eviction history.
        bool shared[256]{};
        uint8_t current[256]{};
        for(int t=0;t<m;t++){
            auto id=(int*)((char*)ids->data+t*ids->nb[1]);
            for(int j=0;j<budget;j++){
                require(id[j]>=0&&id[j]<256,"bad expert id");shared[id[j]]=true;++current[id[j]];
            }
        }
        for(int t=0;t<m;t++){
            kirin_npu::quantizeVecToI8_NEON((float*)((char*)x->data+t*x->nb[1]),q+2048*t,sc[t],2048);
            auto id=(int*)((char*)ids->data+t*ids->nb[1]);
            auto weight=(float*)((char*)w->data+t*w->nb[2]);
            // Never prune the reference prompt or the protected edge layers.
            // Sparse mode also trims control and AR unless contextGuard is set.
            bool edge=light?(l.index==0||l.index>=38):(l.index<3||l.index>=36);
            bool protect=priming||edge||(!sparse&&(m==1||t==m-1));
            // An audio step ends with ten audio embeddings, then two
            // control tokens. Retain high coverage at the slot boundaries.
            bool boundary=t<m-12||t>=m-2;
            float floor=guard&&boundary?std::max(.80f,mass):mass;
            if(sparse){
                if(m==1||t==m-1)floor=light ? .70f : .80f;
                else if(!boundary)floor=light ? .35f : .40f;
                else if(light)floor=.55f;
            }
            // For ambiguous audio retain additional weight on the
            // control rows. Full AR routing avoids propagating truncation
            // errors into the next spoken unit.
            const bool fastSilentPf=silentPrefill.load(std::memory_order_relaxed)&&m>1&&!priming&&!edge;
            if(contextGuard){
                if(m==1){
                    if(arTop2){protect=false;floor=edge?.75f:.45f;}
                    else if(arTop3&&!edge){protect=false;floor=.65f;}
                    else if(arTop4&&!edge){protect=false;floor=.80f;}
                    else protect=true;
                }else if(fastSilentPf){
                    // During AI speech with quiet mic (no user barge-in), trim audio prefill
                    // tokens to top-1 (RAM-resident) while keeping control token sharp.
                    protect=false;
                    floor=(t==m-1)?.65f:.25f;
                }else if(t==m-1)protect=true;
                else if(adaptive&&light&&sparse){
                    if(t<m-12)floor=.35f;
                    else if(t<m-2)floor=.65f;
                }else if(boundary)floor=std::max(floor,.65f);
            }
            int keep=protect?k:(fastSilentPf?(t==m-1?2:1):(m==1&&arTop2?(edge?4:2):(m==1&&arTop3?2:(m==1&&arTop4?4:budget))));
            float sum=0,retained=0;
            bool keepId[8]{};
            for(int i=0;i<k;i++){
                require(id[i]>=0&&id[i]<256&&std::isfinite(weight[i]),"bad route");
                int e=id[i];
                // Revalidate last block's repeated high ranks against current top-8.
                // Only reuse prior audio-prefill routes during active m>1 prefill (not m=1 text AR or silent speech).
                keepId[i]=i<keep||(!fastSilentPf&&(shared[e]||(m>1&&reuse&&l.prior[e]>=2)));
                sum+=weight[i];if(keepId[i])retained+=weight[i];
            }
            for(int j=0;j<k&&retained<sum*floor;j++)if(!keepId[j]){
                keepId[j]=true;retained+=weight[j];
            }
            require(retained>0,"empty route");
            for(int i=0;i<k;i++)if(keepId[i]){
                p.routes++;
                int e=id[i];
                if(map[e]<0){
                    map[e]=n;groups[n++].id=e;
                }
                auto &a=groups[map[e]];
                require(a.n<20,"duplicate route");
                a.tok[a.n]=t;a.w[a.n++]=weight[i]*(sum/retained);
                l.heat[e]+=weight[i];
            }
            p.total+=k;
        }
        share(l,m,q,sc,nth);
        if(m>1&&!priming)memcpy(l.prior,current,sizeof(current));
        p.unique+=n;p.groups++;
        int multi=n;
        if(hybrid){
            auto end=std::partition(groups,groups+n,[](const Group&g){return g.n>1;});
            multi=int(end-groups);
        }
        if(dfd>=0&&!priming){
            // Each distinct expert costs one read even if many tokens
            // choose it. Bias admission towards recurring audio routes.
            if(m>1)for(int j=0;j<n;j++)l.heat[groups[j].id]+=.30f;
            if(backoff)++limited;
        }
        assign(l,groups,n,map);
        // On X90 (1-AIC NPU + 12 fast cores), offload resident n==2 experts to CPU pairExpert
        // so idle CPU cores execute them in parallel with the NPU wave (zero extra wall time).
        if(cpuPairOffload&&m>1&&!priming&&multi>6){
            int curSingles=n-multi;
            int maxOffload=std::max(0,12-curSingles);
            int moved=0;
            for(int i=multi-1;i>=0&&moved<maxOffload&&multi>4;--i){
                if(groups[i].n==2&&!groups[i].miss){
                    std::swap(groups[i],groups[multi-1]);
                    --multi;++moved;
                }
            }
        }
        float*y=(float*)dst->data;
        if(!multi){
            startSingles(l.index,groups,n,q,sc);reduceSingles(groups,n,y);return;
        }
        const int batch=std::min(cap,multi);
        // OMOK dual-stream split-wave: when multi fits in <= cap and has both
        // resident hits (>=4) and UFS misses (>=2), stage & execute hits on NPU
        // immediately (0 ms IO wait) while background workers fetch & stage misses
        // into Stream 1 + run CPU singles in parallel!
        if(multi>0&&multi<=cap&&!priming){
            auto hitEnd=std::partition(groups,groups+multi,[](const Group&g){return !g.miss;});
            int nHits=int(hitEnd-groups),nMiss=multi-nHits;
            if(nHits>=4&&nMiss>=2){
                if(dualNpu){
                    double t0=now();
                    startReadsSlot(0,l.index,groups,nHits,true);
                    st[0].prepMeta(groups,nHits,q,sc,lut24);
                    team.wait();
                    if(failedRead){error="packed expert read";return;}
                    p.stage+=now()-t0;
                    double tExec=now();
                    if(!st[0].submitAsync(nHits,curGuSz,curDnSz)){error="MoE async0";return;}
                    p.waves++;
                    // Overlap Stream 1 UFS fetch + ION staging + CPU singles with Stream 0 NPU execution!
                    const int nSingles=n-multi;
                    const bool usePipe=overlap&&nSingles>0;
                    if(usePipe)pipelineSlot(1,l.index,groups+nHits,nMiss,nSingles,q,sc);
                    else startReadsSlot(1,l.index,groups+nHits,nMiss,true);
                    st[1].prepMeta(groups+nHits,nMiss,q,sc,lut24);
                    if(usePipe){
                        std::unique_lock<std::mutex> guard(readyLock);
                        staged.wait(guard,[&]{return waiting.load()==0;});
                    }else team.wait();
                    if(failedRead){
                        if(usePipe)team.wait();
                        st[0].waitAndScatter(y);
                        error="packed expert read";return;
                    }
                    if(nSingles&&!usePipe)startSingles(l.index,groups+multi,nSingles,q,sc);
                    if(!st[1].submitAsync(nMiss,curGuSz,curDnSz)){
                        st[0].waitAndScatter(y);error="MoE async1";return;
                    }
                    p.waves++;
                    bool ok0=st[0].waitAndScatter(y);
                    bool ok1=st[1].waitAndScatter(y);
                    p.exec+=now()-tExec;
                    if(!ok0||!ok1){error="MoE async wait";if(nSingles)team.wait();return;}
                    if(nSingles)reduceSingles(groups+multi,nSingles,y);
                    return;
                }
                double issue=now();
                startReads(l.index,groups,nHits,true);
                p.stage+=now()-issue;
                wave(l,groups,nHits,nMiss,true,0,q,sc,y);
                if(!error.load())wave(l,groups+nHits,nMiss,0,false,n-multi,q,sc,y);
                return;
            }
        }
        // Dual-stream ping-pong multi-wave (multi > cap): overlap Wave k+1 fetch+stage
        // into st[(k+1)&1] with Wave k NPU execution on st[k&1]!
        if(dualNpu&&multi>cap&&!priming){
            double t0=now();
            startReadsSlot(0,l.index,groups,batch,true);
            st[0].prepMeta(groups,batch,q,sc,lut24);
            team.wait();
            if(failedRead){error="packed expert read";return;}
            p.stage+=now()-t0;
            double tExec=now();
            if(!st[0].submitAsync(batch,curGuSz,curDnSz)){error="MoE async multi0";return;}
            p.waves++;
            int activeSlot=0;
            const int nSingles=n-multi;
            for(int j=batch;j<multi;j+=batch){
                int curN=std::min(batch,multi-j);
                int nextSlot=activeSlot^1;
                bool isLast=(j+curN>=multi);
                bool usePipe=isLast&&overlap&&nSingles>0;
                if(usePipe)pipelineSlot(nextSlot,l.index,groups+j,curN,nSingles,q,sc);
                else startReadsSlot(nextSlot,l.index,groups+j,curN,true);
                st[nextSlot].prepMeta(groups+j,curN,q,sc,lut24);
                if(usePipe){
                    std::unique_lock<std::mutex> guard(readyLock);
                    staged.wait(guard,[&]{return waiting.load()==0;});
                }else team.wait();
                if(failedRead){
                    if(usePipe)team.wait();
                    st[activeSlot].waitAndScatter(y);
                    error="packed expert read";return;
                }
                if(isLast&&nSingles&&!usePipe)startSingles(l.index,groups+multi,nSingles,q,sc);
                if(!st[nextSlot].submitAsync(curN,curGuSz,curDnSz)){
                    st[activeSlot].waitAndScatter(y);error="MoE async multi";return;
                }
                p.waves++;
                if(!st[activeSlot].waitAndScatter(y)){
                    st[nextSlot].waitAndScatter(y);error="MoE async wait";if(isLast&&nSingles)team.wait();return;
                }
                activeSlot=nextSlot;
            }
            if(!st[activeSlot].waitAndScatter(y)){error="MoE async wait";if(nSingles)team.wait();return;}
            p.exec+=now()-tExec;
            if(nSingles)reduceSingles(groups+multi,nSingles,y);
            return;
        }
        double issue=now();
        if(overlap&&multi==batch&&n>multi)pipeline(l.index,groups,multi,n-multi,q,sc);
        else startReads(l.index,groups,batch,true);
        p.stage+=now()-issue;
        for(int j=0;j<multi;j+=batch){
            int next=std::clamp(multi-j-batch,0,batch);
            wave(l,groups+j,std::min(batch,multi-j),next,j==0,next?0:n-multi,q,sc,y);
            if(error.load())break;
        }
    }
    // GGML invokes every worker even for a one-task custom op. Do not let
    // the rest spin at the graph barrier while waiting on UFS and NNRT.
    static void run(ggml_tensor*dst,int ith,int nth,void*arg)noexcept{
        auto &self=*activeMoe;
        if(ith){
            std::unique_lock<std::mutex> g(self.lock);
            self.finished.wait(g,[&]{return self.pairReady||self.pending>0;});
            if(self.pairReady){
                g.unlock();
                self.pairWork(*(Layer*)arg,dst->ne[1]);
                g.lock();
                self.finished.wait(g,[&]{return self.pending>0;});
            }
            if(!--self.pending)self.pairReady=false;
            return;
        }
        memset(dst->data,0,ggml_nbytes(dst));
        if(!self.error.load()){
            try{
                auto prev=slow.load(std::memory_order_relaxed);
                self.compute(dst,*(Layer*)arg,nth);
                if(self.dfd>=0&&!self.priming){
                    auto stalls=slow.load(std::memory_order_relaxed)-prev;
                    if(stalls>=3)self.backoff=12;
                    else if(self.backoff)--self.backoff;
                }
            }
            catch(const std::exception&){self.error="MoE computation failed";}
        }
        {std::lock_guard<std::mutex> g(self.lock);self.pending=nth-1;}
        self.finished.notify_all();
    }
};
}
ggml_tensor *o55_moe_build(ggml_context*ctx,ggml_tensor*x,ggml_tensor*ids,ggml_tensor*w,int il){
    auto m=o55::activeMoe;
    if(!m||il<0||il>=40||x->ne[0]!=2048||x->type!=GGML_TYPE_F32||w->type!=GGML_TYPE_F32||
       ids->type!=GGML_TYPE_I32||ids->ne[0]!=8)return nullptr;
    ggml_tensor*args[]={x,ids,w};
    return ggml_custom_4d(ctx,GGML_TYPE_F32,2048,x->ne[1],1,1,args,3,o55::Moe::run,GGML_N_TASKS_MAX,&m->layers[il]);
}
bool o55_binary_head(ggml_tensor*w){
    auto m=o55::activeMoe;
    if(!m)return false;
    if(w&&w->data&&w->ne[1]==248168&&ggml_is_contiguous(w)){
        if(!m->headTensor)m->headTensor=w;
        if(m->priming&&!m->head){m->head=(const uint8_t*)w->data;m->headBytes=ggml_nbytes(w);}
    }
    return true;
}
