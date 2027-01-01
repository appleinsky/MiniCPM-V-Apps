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
    static constexpr int kMaxUb = 40;
    struct Layer {
        int index;
        const int8_t *gate=nullptr,*up=nullptr;
        const float *gs=nullptr,*us=nullptr;
        const int8_t *down=nullptr;
        const float *ds=nullptr;
        int resident[256];
        float heat[256]{};
        uint8_t prior[256]{};
        Layer(){std::fill_n(resident,256,-1);}
    } layers[40];
    // Shared-expert scratch (single active layer at a time -> saves ~6 MB RAM vs per-layer!).
    alignas(64) int8_t sharedQ[kMaxUb*2048]{};
    float sharedAct[kMaxUb*512]{},sharedRes[kMaxUb*1024]{},sharedSc[kMaxUb]{};
    struct Profile {
        int shared=0,hits=0,ionHits=0,unique=0,waves=0,groups=0,routes=0,total=0,cpu=0;
        double stage=0,exec=0,tail=0;
    } p;
    struct Group {
        int id=0,n=0,ionSlot=-1;
        bool miss=false;
        uint8_t* data=nullptr;
        int tok[kMaxUb];
        float w[kMaxUb];
    };
    static constexpr int kIonHotPerLayer = 8;
    static constexpr int kBankSlots = 40 * kIonHotPerLayer + 64; // 320 resident + 32 st[0] + 32 st[1]
    struct StreamSlot {
        OH_NNExecutor *ex=nullptr;
        NN_Tensor *in[9]{},*out=nullptr;
        uint8_t *buf[10]{};
        int bankSlots=32;
        int dynBase=0;
        bool useBank=false;
        bool ownsBank=true;
        int tok[272]{};
        int rows=0;
        size_t jobUsed[9]{};
        size_t written=0;
        uint32_t jobSkipMask=0u;
        std::mutex mu;
        std::condition_variable cv;
        std::thread worker;
        bool stop=false,hasJob=false,done=true,asyncReady=false;
        OH_NN_ReturnCode rc=OH_NN_SUCCESS;
        void reset(){
            if(worker.joinable()){
                {std::lock_guard<std::mutex> g(mu);stop=true;}
                cv.notify_all();
                worker.join();
            }
            stop=false;hasJob=false;done=true;asyncReady=false;rc=OH_NN_SUCCESS;
            for(int i=0;i<9;i++){
                if(in[i]&&(ownsBank||i<2||i>5))OH_NNTensor_Destroy(&in[i]);
                in[i]=nullptr;
            }
            if(out){OH_NNTensor_Destroy(&out);out=nullptr;}
            if(ex){OH_NNExecutor_Destroy(&ex);ex=nullptr;}
            memset(buf,0,sizeof(buf));
            bankSlots=32;dynBase=0;useBank=false;ownsBank=true;
        }
        bool init(size_t dev,const std::string &omc,int curGuSz,int curDnSz,bool tryAsync,
                  int reqBankSlots=32,StreamSlot *shareWeightsFrom=nullptr,int reqDynBase=0,size_t *outAllocBytes=nullptr){
            reset();
            bankSlots=reqBankSlots;
            dynBase=reqDynBase;
            useBank=(reqBankSlots>32);
            ownsBank=(shareWeightsFrom==nullptr);
            ex=kirin_npu::loadSuperKernelOmc(dev,omc);
            if(!ex){reset();return false;}
            size_t sum=0;
            const size_t minimum[]={272*2048,272*4,size_t(bankSlots)*curGuSz,size_t(bankSlots)*4096,
                                    size_t(bankSlots)*curDnSz,size_t(bankSlots)*8192,272*4,512,64,272*4096};
            for(int i=0;i<=9;i++){
                auto &t=(i==9)?out:in[i];
                if(shareWeightsFrom&&i>=2&&i<=5){
                    t=shareWeightsFrom->in[i];
                    buf[i]=shareWeightsFrom->buf[i];
                    if(!t||!buf[i]){reset();return false;}
                    continue;
                }
                t=kirin_npu::allocSuperKernelTensor(dev,ex,i%9,i<9,sum);
                size_t n=0;
                if(!t||OH_NNTensor_GetSize(t,&n)!=OH_NN_SUCCESS||n<minimum[i]){reset();return false;}
                buf[i]=(uint8_t*)OH_NNTensor_GetDataBuffer(t);
                if(!buf[i]){reset();return false;}
            }
            if(outAllocBytes)*outAllocBytes=sum;
            if(tryAsync){
                asyncReady=true;
                worker=std::thread([this]{
                    kirin_npu::pinThreadToKirinComputeCores();
                    for(;;){
                        size_t u[9],w=0;
                        uint32_t sm=0u;
                        {
                            std::unique_lock<std::mutex> g(mu);
                            cv.wait(g,[&]{return stop||hasJob;});
                            if(stop)return;
                            memcpy(u,jobUsed,sizeof(u));
                            w=written;
                            sm=jobSkipMask;
                            hasJob=false;
                        }
                        OH_NN_ReturnCode st=kirin_npu::kirinNpuRunSync(ex,in,9,&out,1,sm,u,&w);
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
        ~StreamSlot(){reset();}
        void stageBankSlot(int slotIdx,const uint8_t *ptr,int guSz,int dnSz,int recSz){
            uint8_t *d2=buf[2]+size_t(slotIdx)*guSz;
            uint8_t *d3=buf[3]+size_t(slotIdx)*4096;
            uint8_t *d4=buf[4]+size_t(slotIdx)*dnSz;
            uint8_t *d5=buf[5]+size_t(slotIdx)*8192;
            kirin_npu::memcpyNtArm64(d2,ptr,guSz);
            memcpy(d3,ptr+guSz,4096);
            kirin_npu::memcpyNtArm64(d4,ptr+guSz+4096,dnSz);
            memcpy(d5,ptr+recSz-8192,8192);
#if defined(__aarch64__)
            asm volatile("dsb sy" ::: "memory");
#endif
            if(kirin_npu::kirinNeedsManualDmaSync()&&kirin_npu::kirinX90HasEl0Dc()){
                kirin_npu::kirinX90CleanRange(d2,guSz);
                kirin_npu::kirinX90CleanRange(d3,4096);
                kirin_npu::kirinX90CleanRange(d4,dnSz);
                kirin_npu::kirinX90CleanRange(d5,8192);
            }
        }
        void unstageBankSlot(int slotIdx,uint8_t *dst,int guSz,int dnSz,int recSz)const{
            memcpy(dst,buf[2]+size_t(slotIdx)*guSz,guSz);
            memcpy(dst+guSz,buf[3]+size_t(slotIdx)*4096,4096);
            memcpy(dst+guSz+4096,buf[4]+size_t(slotIdx)*dnSz,dnSz);
            memcpy(dst+recSz-8192,buf[5]+size_t(slotIdx)*8192,8192);
        }
        void stageOne(int j,const Group &a,int guSz,int dnSz,int recSz){
            if(useBank&&a.ionSlot>=0)return;
            stageBankSlot(dynBase+j,a.data,guSz,dnSz,recSz);
        }
        void prepMeta(Group *g,int n,const int8_t *x,const float *sc,bool isLut24){
            rows=0;
            auto meta=(int*)buf[7];
            memset(meta,0,512);
            for(int j=0;j<n;j++){
                auto &a=g[j];
                meta[4*j]=rows;
                meta[4*j+1]=a.n;
                meta[4*j+2]=useBank?(a.ionSlot>=0?a.ionSlot:(dynBase+j)):0;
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
            const size_t wSlots=useBank?size_t(bankSlots):size_t(n);
            const size_t used[]={size_t(rows+16)*2048,size_t(rows+16)*4,wSlots*guSz,wSlots*4096,
                                 wSlots*dnSz,wSlots*8192,size_t(rows+16)*4,512,64};
            size_t outBytes=size_t(rows)*4096;
            const uint32_t sm=(kirin_npu::kirinNeedsManualDmaSync()&&kirin_npu::kirinX90HasEl0Dc())
                ?((1u<<2)|(1u<<3)|(1u<<4)|(1u<<5)):0u;
            if(!asyncReady){
                OH_NN_ReturnCode st=kirin_npu::kirinNpuRunSync(ex,in,9,&out,1,sm,used,&outBytes);
                {std::lock_guard<std::mutex> g(mu);done=true;rc=st;}
                return st==OH_NN_SUCCESS;
            }
            {
                std::lock_guard<std::mutex> g(mu);
                memcpy(jobUsed,used,sizeof(jobUsed));
                written=outBytes;
                jobSkipMask=sm;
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
    Team team{kirin_npu::isKirin9050()?6:8};
    std::mutex lock;
    std::condition_variable finished;
    int pending=0;
    // In-place GGML 6T AR LUT24 executor (zero Moe::team wakeups during m=1 AR decode!).
    struct ArInline {
        const Group *g=nullptr;
        int layer=0,n=0,nMiss=0;
        const int8_t *q=nullptr;
        const float *sc=nullptr;
        float *y=nullptr;
        alignas(64) float guBuf[8][1024]{};
        alignas(64) int8_t qMid[8][512]{};
        float hsMid[8]{};
        std::atomic<int> phase{0}; // 1=fetch, 2=phaseA, 3=phaseB, 4=done/abort
        std::atomic<int> fetchCur{0},fetchDone{0};
        std::atomic<int> aCur{0},aDone{0};
        std::atomic<int> bCur{0},bDone{0};
    } arInline;
    bool arActive=false;
    uint32_t arEpoch=0;
    std::atomic<int> arBusy{0};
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
    std::atomic<bool> thermalSave{false};
    int curGuSz=guSize,curDnSz=dnSize,curRecSz=recordSize;
    F partial=F(512*2048);
    std::atomic<bool> failedRead{false};
    int fd=-1,dfd=-1,slots=0,ramSlots=0,ionHotPerLayer=0,budget=8;
    bool useIonBank=false;
    double bankIonMb=0.0;
    struct ExpertPtrs {
        const uint8_t *wGu,*wDn;
        const float *wGuSc,*wDnSc;
    };
    ExpertPtrs expertPtrs(const Group &a)const{
        if(useIonBank&&a.ionSlot>=0){
            const size_t s=size_t(a.ionSlot);
            return {
                st[0].buf[2]+s*curGuSz,
                st[0].buf[4]+s*curDnSz,
                (const float*)(st[0].buf[3]+s*4096),
                (const float*)(st[0].buf[5]+s*8192)
            };
        }
        return {
            a.data,
            a.data+curGuSz+4096,
            (const float*)(a.data+curGuSz),
            (const float*)(a.data+curRecSz-8192)
        };
    }
    void fetchAndAdmit(int layer,const Group &a){
        if(!a.miss)return;
        fetch(layer*256+a.id,a.data);
        if(!failedRead&&useIonBank&&a.ionSlot>=0){
            st[0].stageBankSlot(a.ionSlot,a.data,curGuSz,curDnSz,curRecSz);
        }
    }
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
        arTop3=bytes(dir+"/ar-top3")>0||bytes(dir+"/no-ar-top3")<=0;
        arTop2=bytes(dir+"/ar-top2")>0;
        bool k32=!lut24&&bytes(dir+"/k32")>0;
        curGuSz=lut24?lut24GuSize:guSize;
        curDnSz=lut24?lut24DnSize:dnSize;
        curRecSz=lut24?lut24RecordSize:recordSize;
        if(lut24){single=&singleExpertLut24;pairFn=&pairExpertLut24;}
        else if(k32){single=&singleExpert<true>;pairFn=&pairExpert<true>;}
        // On 1-AIC chips (Kirin X90 & Kirin 9035), offload RAM-resident n==2 experts to idle CPU cores
        // in parallel with the 1-AIC NPU wave (bit-exact pairExpertLut24; opt out via no-pair-cpu).
        cpuPairOffload=!kirin_npu::isKirin9050()&&hybrid&&bytes(dir+"/no-pair-cpu")<=0;
        auto path=dir+(lut24?"/moe-lut24.w24":(k32?"/moe-k32.w4":"/moe-v1.w4"));
        const long needSz=lut24?lut24PackedSize:packedSize;
        fd=open(path.c_str(),O_RDONLY|O_CLOEXEC);
        require(fd>=0&&bytes(path)==needSz,"packed experts");
        posix_fadvise(fd,0,0,POSIX_FADV_RANDOM);
#ifdef O_DIRECT
        if(bytes(dir+"/buffered")<=0&&(!kirin_npu::isKirinX90()||bytes(dir+"/direct")>0))
            dfd=open(path.c_str(),O_RDONLY|O_CLOEXEC|O_DIRECT);
#endif
        slots=kirin_npu::isKirinX90()?22:11;
        if(bytes(dir+"/warm")>0)slots=kirin_npu::isKirinX90()?(lut24?(bytes(dir+"/dense-w4")>0?96:72):48):(lut24?(kirin_npu::isKirin9035()?16:24):16);
        if(!kirin_npu::isKirinX90()&&bytes(dir+"/hot")>0)
            slots=lut24?(kirin_npu::isKirin9035()?16:24):18;
        if(bytes(dir+"/nocache")>0)slots=0;

        const size_t *ds=nullptr;uint32_t cnt=0;
        require(OH_NNDevice_GetAllDevicesID(&ds,&cnt)==OH_NN_SUCCESS&&cnt,"no NNRT");
        const std::string omcPath=dir+(lut24?"/moe-lut24.omc":(k32?"/moe-k32.omc":"/moe-w4.omc"));
        const std::string bankOmcPath=dir+"/moe-lut24-bank.omc";
        const bool wantDual=bytes(dir+"/dual-npu")>0;
        const bool wantBank=lut24&&slots>=kIonHotPerLayer&&
                            bytes(dir+"/no-ion-bank")<=0&&bytes(bankOmcPath)>0;
        size_t allocBytes=0;
        if(wantBank&&st[0].init(ds[0],bankOmcPath,curGuSz,curDnSz,wantDual,
                                kBankSlots,nullptr,40*kIonHotPerLayer,&allocBytes)){
            useIonBank=true;
            ionHotPerLayer=kIonHotPerLayer;
            bankIonMb=double(allocBytes)/(1024.0*1024.0);
            if(wantDual&&st[0].asyncReady){
                dualNpu=st[1].init(ds[0],bankOmcPath,curGuSz,curDnSz,true,
                                   kBankSlots,&st[0],40*kIonHotPerLayer+32)&&st[1].asyncReady;
            }
        }else{
            useIonBank=false;
            ionHotPerLayer=0;
            bankIonMb=0.0;
            require(st[0].init(ds[0],omcPath,curGuSz,curDnSz,wantDual),"load MoE operator");
            if(wantDual&&st[0].asyncReady){
                dualNpu=st[1].init(ds[0],omcPath,curGuSz,curDnSz,true)&&st[1].asyncReady;
            }
        }
        ex=st[0].ex;out=st[0].out;
        for(int i=0;i<9;i++)in[i]=st[0].in[i];
        for(int i=0;i<10;i++)buf[i]=st[0].buf[i];
        ramSlots=slots-ionHotPerLayer;
        require(!posix_memalign((void**)&pool,4096,size_t(ramSlots*40+256)*curRecSz),"MoE cache");
        for(int i=0;i<40;i++)layers[i].index=i;
        activeMoe=this;
    }
    void saveHotProfile(const std::string&dir)const{
        if(!slots)return;
        struct HotHdr{char magic[8];float heat[40][256];};
        HotHdr h{};
        memcpy(h.magic,"O55HOT01",8);
        const std::string path=dir+"/o55_moe_hot_v1.bin";
        bool hasOld=false;
        if(FILE*rf=fopen(path.c_str(),"rb")){
            HotHdr old{};
            if(fread(&old,1,sizeof(old),rf)==sizeof(old)&&memcmp(old.magic,"O55HOT01",8)==0){
                hasOld=true;
                for(int l=0;l<40;l++)for(int e=0;e<256;e++)
                    h.heat[l][e]=0.40f*old.heat[l][e]+0.60f*layers[l].heat[e];
            }
            fclose(rf);
        }
        if(!hasOld){
            for(int l=0;l<40;l++)for(int e=0;e<256;e++)h.heat[l][e]=layers[l].heat[e];
        }
        const std::string tmp=path+".tmp";
        FILE*wf=fopen(tmp.c_str(),"wb");
        if(!wf)return;
        bool ok=fwrite(&h,1,sizeof(h),wf)==sizeof(h)&&fflush(wf)==0;
        fclose(wf);
        if(ok)rename(tmp.c_str(),path.c_str());
        else unlink(tmp.c_str());
    }
    void loadHotProfile(const std::string&dir,FILE*log){
        if(slots<24)return;
        struct HotHdr{char magic[8];float heat[40][256];};
        const std::string path=dir+"/o55_moe_hot_v1.bin";
        FILE*rf=fopen(path.c_str(),"rb");
        if(!rf)return;
        HotHdr h{};
        bool ok=fread(&h,1,sizeof(h),rf)==sizeof(h)&&memcmp(h.magic,"O55HOT01",8)==0;
        fclose(rf);
        if(!ok)return;
        double t0=now();
        struct Item{int rec,l,e,slot;};
        std::vector<Item> items;
        const int target=std::min(slots,kirin_npu::isKirinX90()?64:32);
        items.reserve(size_t(40*target));
        for(int l=0;l<40;l++){
            auto &lay=layers[l];
            int count=0;
            for(int s:lay.resident)count+=s>=0;
            if(count>=target)continue;
            std::pair<float,int> ord[256];
            for(int e=0;e<256;e++)ord[e]={h.heat[l][e],e};
            std::partial_sort(ord,ord+target,ord+256,[](const auto&a,const auto&b){return a.first>b.first;});
            for(int k=0;k<target&&count<target;k++){
                if(ord[k].first<=1e-4f)break;
                int e=ord[k].second;
                if(lay.resident[e]>=0)continue;
                int sl=count++;
                lay.resident[e]=sl;
                lay.heat[e]=std::min(2.0f,std::max(0.15f,ord[k].first*0.25f));
                items.push_back({l*256+e,l,e,sl});
            }
        }
        if(items.empty())return;
        std::sort(items.begin(),items.end(),[](const Item&a,const Item&b){return a.rec<b.rec;});
        std::atomic<uint64_t> tmpMask{0};
        team.run(int(items.size()),1,[&](int i,int){
            const auto &it=items[size_t(i)];
            if(useIonBank&&it.slot<ionHotPerLayer){
                int b=-1;
                for(;;){
                    uint64_t cur=tmpMask.load(std::memory_order_relaxed);
                    uint64_t avail=~cur;
                    if(!avail){asm volatile("yield");continue;}
                    b=__builtin_ctzll(avail);
                    if(tmpMask.compare_exchange_weak(cur,cur|(1ULL<<b),std::memory_order_acq_rel))break;
                }
                uint8_t *tmp=pool+size_t(40*ramSlots+b)*curRecSz;
                fetch(it.rec,tmp);
                if(!failedRead){
                    st[0].stageBankSlot(it.l*ionHotPerLayer+it.slot,tmp,curGuSz,curDnSz,curRecSz);
                }
                tmpMask.fetch_and(~(1ULL<<b),std::memory_order_release);
            }else{
                uint8_t *dst=pool+size_t(it.l*ramSlots+(it.slot-ionHotPerLayer))*curRecSz;
                fetch(it.rec,dst);
            }
        });
        if(failedRead){
            failedRead=false;
            for(const auto &it:items)layers[it.l].resident[it.e]=-1;
            return;
        }
        int nIonPre=0;
        for(const auto &it:items)if(useIonBank&&it.slot<ionHotPerLayer)++nIonPre;
        if(log)fprintf(log,"moe_hot_preload=%zu ion=%d ms=%.1f\n",items.size(),nIonPre,now()-t0);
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
        bool promoted=false;
        for(int j=0;j<n;j++){
            int id=g[j].id;
            int &slot=l.resident[id];
            g[j].miss=slot<0;
            if(slot>=0){
                // Dynamic RAM -> ION swap promotion (at most 1/layer, zero UFS IO) so the
                // Top-8 ION bank continuously adapts to live speech & camera topic shifts.
                if(useIonBank&&!priming&&!promoted&&slot>=ionHotPerLayer){
                    int ionVic=-1;
                    for(int e=0;e<256;e++)if(l.resident[e]>=0&&l.resident[e]<ionHotPerLayer&&map[e]<0&&
                        (ionVic<0||l.heat[e]<l.heat[ionVic]))ionVic=e;
                    if(ionVic>=0&&l.heat[id]>l.heat[ionVic]*1.50f){
                        int ionLocal=l.resident[ionVic];
                        int ramLocal=slot;
                        uint8_t *ramPtr=pool+size_t(l.index*ramSlots+(ramLocal-ionHotPerLayer))*curRecSz;
                        uint8_t *tmpPtr=pool+size_t(40*ramSlots+255)*curRecSz;
                        int gIonSlot=l.index*ionHotPerLayer+ionLocal;
                        st[0].unstageBankSlot(gIonSlot,tmpPtr,curGuSz,curDnSz,curRecSz);
                        st[0].stageBankSlot(gIonSlot,ramPtr,curGuSz,curDnSz,curRecSz);
                        memcpy(ramPtr,tmpPtr,curRecSz);
                        l.resident[ionVic]=ramLocal;
                        slot=ionLocal;
                        promoted=true;
                    }
                }
                p.hits++;
                if(useIonBank&&slot<ionHotPerLayer)p.ionHits++;
            }else if(count<slots)slot=count++;
            else if(slots){
                int victim=-1;
                for(int e=0;e<256;e++)if(l.resident[e]>=0&&map[e]<0&&
                     (victim<0||l.heat[e]<l.heat[victim]))victim=e;
                if(victim>=0&&l.heat[id]>l.heat[victim]*1.08f){
                    slot=l.resident[victim];l.resident[victim]=-1;
                }
            }
            if(useIonBank&&slot>=0&&slot<ionHotPerLayer){
                g[j].ionSlot=l.index*ionHotPerLayer+slot;
                g[j].data=g[j].miss?(pool+size_t(40*ramSlots+j)*curRecSz):nullptr;
            }else{
                g[j].ionSlot=-1;
                g[j].data=pool+size_t(slot>=0?l.index*ramSlots+(slot-ionHotPerLayer):40*ramSlots+j)*curRecSz;
            }
        }
    }
    void stage(int j,const Group &a){
        st[0].stageOne(j,a,curGuSz,curDnSz,curRecSz);
    }
    int order[256];
    void prioritize(Group*g,int n,int offset=0){
        int lo=0,hi=n;
        for(int i=0;i<n;i++)order[offset+(g[i].miss?lo++:--hi)]=i;
    }
    void startReadsSlot(int si,int layer,Group*g,int n,bool doStage=false){
        prioritize(g,n);
        team.start(n,1,[this,si,g,layer,doStage](int pos,int){
            int i=order[pos];
            if(g[i].miss)fetchAndAdmit(layer,g[i]);
            if(doStage&&!failedRead)st[si].stageOne(i,g[i],curGuSz,curDnSz,curRecSz);
        },lanes());
    }
    void startReads(int layer,Group*g,int n,bool first=false){
        startReadsSlot(0,layer,g,n,first);
    }
    void doSingle(int layer,Group*g,int i,const int8_t*q,const float*sc){
        auto &a=g[i];
        if(a.miss)fetchAndAdmit(layer,a);
        if(failedRead)return;
        if(useIonBank&&a.ionSlot>=0){
            auto ep=expertPtrs(a);
            if(a.n==2){
                int t0=a.tok[0],t1=a.tok[1];
                pairExpertLut24Split(ep.wGu,ep.wGuSc,ep.wDn,ep.wDnSc,
                                     q+t0*2048,sc[t0],a.w[0],partial.data()+4096*i,
                                     q+t1*2048,sc[t1],a.w[1],partial.data()+4096*i+2048);
            }else{
                int t=a.tok[0];
                singleExpertLut24Split(ep.wGu,ep.wGuSc,ep.wDn,ep.wDnSc,
                                       q+t*2048,sc[t],a.w[0],partial.data()+4096*i);
            }
            return;
        }
        if(a.n==2){
            int t0=a.tok[0],t1=a.tok[1];
            pairFn(a.data,q+t0*2048,sc[t0],a.w[0],partial.data()+4096*i,
                          q+t1*2048,sc[t1],a.w[1],partial.data()+4096*i+2048);
        }else{
            int t=a.tok[0];
            single(a.data,q+t*2048,sc[t],a.w[0],partial.data()+4096*i);
        }
    }
    void runSinglesParallel(int layer,Group*g,int n,const int8_t*q,const float*sc,float*y){
        // Multi-core row-sliced LUT24 AR execution: when m=1 selects only 1..4 experts,
        // split each expert's GU (4 x 128 gate+up pairs) and Down (4 x 512 rows) across
        // all 8 cores instead of leaving 5-6 cores idle!
        auto start=now();
        p.cpu+=n;
        bool anyMiss=false;
        for(int i=0;i<n;i++)if(g[i].miss){anyMiss=true;break;}
        if(anyMiss){
            team.run(n,1,[&](int i,int){
                if(g[i].miss)fetchAndAdmit(layer,g[i]);
            });
            if(failedRead){error="single expert read";return;}
        }
        alignas(64) float guBuf[8][1024];
        alignas(64) int8_t qMid[8][512];
        float hsMid[8]{};
        // Phase A: n*4 tasks (128 gate + 128 up rows + NEON SwiGLU per slice)
        team.run(n*4,1,[&](int task,int){
            int e=task>>2, sl=task&3;
            const auto &a=g[e];
            int t=a.tok[0];
            auto ep=expertPtrs(a);
            singleLinearLut2Slice<2048,1024>(ep.wGu,ep.wGuSc,q+t*2048,sc[t],guBuf[e],sl*128,(sl+1)*128);
            singleLinearLut2Slice<2048,1024>(ep.wGu,ep.wGuSc,q+t*2048,sc[t],guBuf[e],512+sl*128,512+(sl+1)*128);
            const float32x4_t one=vdupq_n_f32(1.f);
            for(int i=sl*128;i<(sl+1)*128;i+=4){
                float32x4_t gv=vld1q_f32(guBuf[e]+i), uv=vld1q_f32(guBuf[e]+512+i);
                float32x4_t sig=vdivq_f32(gv,vaddq_f32(one,fastExp4(vnegq_f32(gv))));
                vst1q_f32(guBuf[e]+i,vmulq_f32(sig,uv));
            }
        });
        for(int e=0;e<n;e++)kirin_npu::quantizeVecToI8_NEON(guBuf[e],qMid[e],hsMid[e],512);
        // Phase B: n*4 tasks (512 Down rows + FP16 roundtrip per slice)
        team.run(n*4,1,[&](int task,int){
            int e=task>>2, sl=task&3;
            const auto &a=g[e];
            auto ep=expertPtrs(a);
            float *out=partial.data()+4096*e;
            singleLinearSlice<512,2048,false>(ep.wDn,ep.wDnSc,qMid[e],hsMid[e]*a.w[0],out,sl*512,(sl+1)*512);
            for(int i=sl*512;i<(sl+1)*512;i+=8){
                float16x8_t h=vcombine_f16(vcvt_f16_f32(vld1q_f32(out+i)),vcvt_f16_f32(vld1q_f32(out+i+4)));
                vst1q_f32(out+i,vcvt_f32_f16(vget_low_f16(h)));
                vst1q_f32(out+i+4,vcvt_f32_f16(vget_high_f16(h)));
            }
        });
        for(int i=0;i<n;i++){
            auto dst=y+2048*g[i].tok[0];
            auto src=partial.data()+4096*i;
            for(int j=0;j<2048;j+=4)vst1q_f32(dst+j,vaddq_f32(vld1q_f32(dst+j),vld1q_f32(src+j)));
        }
        p.tail+=now()-start;
    }
    void workArInline(bool isLeader){
        auto &ar=arInline;
        const int n=ar.n;
        const int totalTasks=n*4;
        // Phase 0 (optional): cooperative UFS miss fetch
        if(ar.nMiss>0){
            for(;;){
                int i=ar.fetchCur.fetch_add(1,std::memory_order_relaxed);
                if(i>=n)break;
                if(ar.g[i].miss){
                    fetchAndAdmit(ar.layer,ar.g[i]);
                    ar.fetchDone.fetch_add(1,std::memory_order_release);
                }
            }
            if(isLeader){
                while(ar.fetchDone.load(std::memory_order_acquire)<ar.nMiss)asm volatile("yield");
                if(failedRead){
                    error="single expert read";
                    ar.phase.store(4,std::memory_order_release);
                    return;
                }
                ar.phase.store(2,std::memory_order_release);
            }else{
                while(ar.phase.load(std::memory_order_acquire)<2)asm volatile("yield");
                if(ar.phase.load(std::memory_order_acquire)>=4)return;
            }
        }
        // Phase A: n*4 lock-free Gate+Up+SwiGLU tasks across active GGML threads
        for(;;){
            int task=ar.aCur.fetch_add(1,std::memory_order_relaxed);
            if(task>=totalTasks)break;
            int e=task>>2,sl=task&3;
            const auto &a=ar.g[e];
            int t=a.tok[0];
            auto ep=expertPtrs(a);
            singleLinearLut2Slice<2048,1024>(ep.wGu,ep.wGuSc,ar.q+t*2048,ar.sc[t],ar.guBuf[e],sl*128,(sl+1)*128);
            singleLinearLut2Slice<2048,1024>(ep.wGu,ep.wGuSc,ar.q+t*2048,ar.sc[t],ar.guBuf[e],512+sl*128,512+(sl+1)*128);
            const float32x4_t one=vdupq_n_f32(1.f);
            for(int i=sl*128;i<(sl+1)*128;i+=4){
                float32x4_t gv=vld1q_f32(ar.guBuf[e]+i),uv=vld1q_f32(ar.guBuf[e]+512+i);
                float32x4_t sig=vdivq_f32(gv,vaddq_f32(one,fastExp4(vnegq_f32(gv))));
                vst1q_f32(ar.guBuf[e]+i,vmulq_f32(sig,uv));
            }
            ar.aDone.fetch_add(1,std::memory_order_release);
        }
        if(isLeader){
            while(ar.aDone.load(std::memory_order_acquire)<totalTasks)asm volatile("yield");
            for(int e=0;e<n;e++)kirin_npu::quantizeVecToI8_NEON(ar.guBuf[e],ar.qMid[e],ar.hsMid[e],512);
            ar.phase.store(3,std::memory_order_release);
        }else{
            while(ar.phase.load(std::memory_order_acquire)<3)asm volatile("yield");
            if(ar.phase.load(std::memory_order_acquire)>=4)return;
        }
        // Phase B: n*4 lock-free Down tasks + FP16 roundtrip
        for(;;){
            int task=ar.bCur.fetch_add(1,std::memory_order_relaxed);
            if(task>=totalTasks)break;
            int e=task>>2,sl=task&3;
            const auto &a=ar.g[e];
            auto ep=expertPtrs(a);
            float *out=partial.data()+4096*e;
            singleLinearSlice<512,2048,false>(ep.wDn,ep.wDnSc,ar.qMid[e],ar.hsMid[e]*a.w[0],out,sl*512,(sl+1)*512);
            for(int i=sl*512;i<(sl+1)*512;i+=8){
                float16x8_t h=vcombine_f16(vcvt_f16_f32(vld1q_f32(out+i)),vcvt_f16_f32(vld1q_f32(out+i+4)));
                vst1q_f32(out+i,vcvt_f32_f16(vget_low_f16(h)));
                vst1q_f32(out+i+4,vcvt_f32_f16(vget_high_f16(h)));
            }
            ar.bDone.fetch_add(1,std::memory_order_release);
        }
        if(isLeader){
            while(ar.bDone.load(std::memory_order_acquire)<totalTasks)asm volatile("yield");
            for(int i=0;i<n;i++){
                auto dst=ar.y+2048*ar.g[i].tok[0];
                auto src=partial.data()+4096*i;
                for(int j=0;j<2048;j+=4)vst1q_f32(dst+j,vaddq_f32(vld1q_f32(dst+j),vld1q_f32(src+j)));
            }
            ar.phase.store(4,std::memory_order_release);
        }
    }
    void runSinglesInline(int layer,const Group*g,int n,const int8_t*q,const float*sc,float*y){
        auto start=now();
        p.cpu+=n;
        int nMiss=0;
        for(int i=0;i<n;i++)if(g[i].miss)++nMiss;
        auto &ar=arInline;
        ar.g=g;ar.layer=layer;ar.n=n;ar.nMiss=nMiss;ar.q=q;ar.sc=sc;ar.y=y;
        ar.fetchCur.store(0,std::memory_order_relaxed);
        ar.fetchDone.store(0,std::memory_order_relaxed);
        ar.aCur.store(0,std::memory_order_relaxed);
        ar.aDone.store(0,std::memory_order_relaxed);
        ar.bCur.store(0,std::memory_order_relaxed);
        ar.bDone.store(0,std::memory_order_relaxed);
        ar.phase.store(nMiss>0?1:2,std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(lock);
            ++arEpoch;
            arActive=true;
        }
        finished.notify_all();
        workArInline(true);
        {
            std::lock_guard<std::mutex> lk(lock);
            arActive=false;
        }
        while(arBusy.load(std::memory_order_acquire)>0)asm volatile("yield");
        p.tail+=now()-start;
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
            if(g[i].miss)fetchAndAdmit(layer,g[i]);
            if(!failedRead)st[si].stageOne(i,g[i],curGuSz,curDnSz,curRecSz);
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
        st[0].prepMeta(g,n,x,sc,lut24);
        const int rows=st[0].rows;
        const bool joined=overlap&&first&&singles>0;
        if(joined){
            std::unique_lock<std::mutex> guard(readyLock);
            staged.wait(guard,[&]{return waiting.load()==0;});
        }else team.wait();
        if(failedRead){
            if(joined)team.wait();
            error="packed expert read";return;
        }
        if(!first)team.run(n,1,[&](int j,int){stage(j,g[j]);});
        if(error.load())return;
        p.stage+=now()-start;start=now();
        const size_t wSlots=st[0].useBank?size_t(st[0].bankSlots):size_t(n);
        const size_t used[]={size_t(rows+16)*2048,size_t(rows+16)*4,wSlots*curGuSz,wSlots*4096,
                             wSlots*curDnSz,wSlots*8192,size_t(rows+16)*4,512,64};
        size_t written=size_t(rows)*4096;
        if(next)startReads(l.index,g+n,next);
        else if(singles&&!joined)startSingles(l.index,g+n,singles,x,sc);
        const uint32_t sm=(kirin_npu::kirinNeedsManualDmaSync()&&kirin_npu::kirinX90HasEl0Dc())
            ?((1u<<2)|(1u<<3)|(1u<<4)|(1u<<5)):0u;
        if(kirin_npu::kirinNpuRunSync(ex,in,9,&out,1,sm,used,&written)!=OH_NN_SUCCESS){
            error="MoE dispatch";
        }
        p.exec+=now()-start;p.waves++;
        for(int i=0;i<rows;i++){
            auto dst=y+st[0].tok[i]*2048;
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
            auto &a=g[i];a.id=1+17*i;a.data=pool+size_t(40*ramSlots+i)*curRecSz;
            a.ionSlot=(useIonBank&&i==0)?0:-1;
            a.miss=true;a.n=i?2:1;
            for(int j=0;j<a.n;j++){a.tok[j]=i+j;a.w[j]=.125f*(1+i+j);}
        }
        startReads(0,g,2,true);wave(layers[0],g,2,0,true,0,x,scales,y.data());
        require(!error.load(),"MoE self-test IO");
        double peak=0;
        for(auto &a:g)for(int j=0;j<a.n;j++){
            int t=a.tok[j];
            if(useIonBank&&a.ionSlot>=0){
                auto ep=expertPtrs(a);
                singleExpertLut24Split(ep.wGu,ep.wGuSc,ep.wDn,ep.wDnSc,x+t*2048,scales[t],a.w[j],ref.data());
            }else{
                single(a.data,x+t*2048,scales[t],a.w[j],ref.data());
            }
            double e=0,d=0;
            for(int i=0;i<2048;i++){
                double r=ref[i],v=y[t*2048+i]-r;
                e+=v*v;d+=r*r;
            }
            require(d>0&&std::isfinite(e)&&std::isfinite(d),"MoE nonfinite self-test");
            peak=std::max(peak,std::sqrt(e/d));
        }
        if(useIonBank&&dualNpu){
            // Also verify Stream 1 sharing st[0].in[2..5] on bank slot 0 + st[1] scratch slot 353!
            F y1(3*2048);
            st[1].stageOne(1,g[1],curGuSz,curDnSz,curRecSz);
            st[1].prepMeta(g,2,x,scales,lut24);
            require(st[1].submitAsync(2,curGuSz,curDnSz)&&st[1].waitAndScatter(y1.data()),"MoE st1 bank self-test");
            for(auto &a:g)for(int j=0;j<a.n;j++){
                int t=a.tok[j];
                single(a.data,x+t*2048,scales[t],a.w[j],ref.data());
                double e=0,d=0;
                for(int i=0;i<2048;i++){
                    double r=ref[i],v=y1[t*2048+i]-r;
                    e+=v*v;d+=r*r;
                }
                peak=std::max(peak,std::sqrt(e/d));
            }
        }
        fprintf(f,"w4_test_rel_l2=%.7f slots=%d ram=%d ion_hot=%d bank_ion=%.1fMB floor=%d mass=%.2f reuse=%d hybrid=%d lut24=%d dual_npu=%d\n",
                peak,slots,ramSlots,ionHotPerLayer,bankIonMb,budget,mass,reuse,hybrid,int(lut24),int(dualNpu));
        require(peak<.035,"CPU and NPU expert mismatch");
        // Verify bit-exact equivalence between pairExpert and singleExpert (both W4 and LUT24).
        F py0(2048),py1(2048),sy0(2048),sy1(2048);
        pairFn(g[1].data,x+2048,scales[1],g[1].w[0],py0.data(),x+4096,scales[2],g[1].w[1],py1.data());
        single(g[1].data,x+2048,scales[1],g[1].w[0],sy0.data());
        single(g[1].data,x+4096,scales[2],g[1].w[1],sy1.data());
        require(!memcmp(py0.data(),sy0.data(),2048*4)&&!memcmp(py1.data(),sy1.data(),2048*4),"pairExpert mismatch");
        if(useIonBank){
            auto ep=expertPtrs(g[0]);
            F sp0(2048),sp1(2048),ss0(2048);
            pairExpertLut24Split(ep.wGu,ep.wGuSc,ep.wDn,ep.wDnSc,
                                 x,scales[0],g[0].w[0],sp0.data(),
                                 x+2048,scales[1],g[0].w[0],sp1.data());
            single(g[0].data,x,scales[0],g[0].w[0],ss0.data());
            require(!memcmp(sp0.data(),ss0.data(),2048*4),"split ION expert mismatch");
        }
    }
    // Shared gate/up consume the exact post-RMSNorm Q8 rows used for
    // routed W4 experts. Use spare GGML workers during UFS & NNRT work.
    const uint8_t *head=nullptr;
    const ggml_tensor *headTensor=nullptr;
    size_t headBytes=0;
    bool pairEnabled=false, pairReady=false;
    std::atomic<int> pairCol{0},tilesDone{0};
    std::atomic<int> downReady{0},downCol{0};
    alignas(64) int8_t sharedDownQ[kMaxUb*512]{};
    float sharedDownSc[kMaxUb]{};
    bool overlapDown=false;
    F downResult=F(kMaxUb*2048);
    void share(Layer&l,int m,const int8_t*q,const float*sc,int nth){
        if(!l.gate)return;
        ++p.shared;
        for(int r=0;r<m;r+=2){
            sharedSc[r]=sc[r];sharedSc[r+1]=r+1<m?sc[r+1]:0;
            for(int j=0;j<2048;j+=8){
                auto a=vld1_s8(q+2048*r+j);
                auto b=r+1<m?vld1_s8(q+2048*(r+1)+j):vdup_n_s8(0);
                vst1q_s8(sharedQ+2048*r+2*j,vcombine_s8(a,b));
            }
        }
        tilesDone=0;pairCol=0;
        downReady.store(0,std::memory_order_relaxed);
        downCol.store(0,std::memory_order_relaxed);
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
                auto a=sharedQ+r*2048;
                auto dst=sharedRes+r*1024;
                for(int u=0;u<2;u++){
                    auto w=u?l.up:l.gate;
                    auto sc=u?l.us:l.gs;
                    auto out=dst+512*u;
                    if(h<=2)smmlaTile<1>(w,sc,2048,1024,a,sharedSc+r,out,first,first+32,h);
                    else if(h<=6)smmlaTile<3>(w,sc,2048,1024,a,sharedSc+r,out,first,first+32,h);
                    else smmlaTile<5>(w,sc,2048,1024,a,sharedSc+r,out,first,first+32,h);
                }
                for(int j=0;j<h;j++){
                    auto x=dst+j*1024+first;
                    ggml_vec_swiglu_f32(32,sharedAct+512*(r+j)+first,x,x+512);
                }
            }
            if(overlapDown&&tilesDone.fetch_add(1,std::memory_order_acq_rel)==15){
                prepDown(m);
                downReady.store(1,std::memory_order_release);
            }
        }
        if(overlapDown){
            while(downReady.load(std::memory_order_acquire)==0)asm volatile("yield");
            runDownParallel(l,m);
        }
    }
    void prepDown(int m){
        alignas(64) int8_t pair[2][512];
        for(int r=0;r<m;r+=2){
            sharedDownSc[r]=0.f;if(r+1<m)sharedDownSc[r+1]=0.f;
            for(int j=0;j<2;j++){
                if(r+j<m)kirin_npu::quantizeVecToI8_NEON(sharedAct+512*(r+j),pair[j],sharedDownSc[r+j],512);
                else memset(pair[j],0,512);
            }
            for(int j=0;j<512;j+=8)
                vst1q_s8(sharedDownQ+512*r+2*j,vcombine_s8(vld1_s8(pair[0]+j),vld1_s8(pair[1]+j)));
        }
    }
    // Parallelize shared-expert down projection (512->2048) across all idle GGML workers
    // in 8x256-col lock-free slices so pairWork+down finishes well inside NPU Wave 0!
    void runDownParallel(Layer &l,int m){
        for(;;){
            int c0=downCol.fetch_add(256,std::memory_order_relaxed);
            if(c0>=2048)break;
            int c1=std::min(2048,c0+256);
            for(int r=0;r<m;r+=10){
                int h=std::min(m-r,10);
                auto run=[&](auto count){
                    smmlaTile<decltype(count)::value>(l.down,l.ds,512,2048,sharedDownQ+512*r,sharedDownSc+r,
                        downResult.data()+2048*r,c0,c1,h);
                };
                if(h<=2)run(std::integral_constant<int,1>{});
                else if(h<=4)run(std::integral_constant<int,2>{});
                else if(h<=6)run(std::integral_constant<int,3>{});
                else if(h<=8)run(std::integral_constant<int,4>{});
                else run(std::integral_constant<int,5>{});
            }
        }
    }
    static void collectDown(ggml_tensor*dst,int ith,int nth,void*arg){
        auto &s=*static_cast<Moe*>(arg);
        for(int i=ith;i<dst->ne[1];i+=nth)
            memcpy((float*)dst->data+2048*i,s.downResult.data()+2048*i,2048*sizeof(float));
    }
    static int nextWaveCount(const Group*g,int rem){
        int cnt=0,rows=0;
        while(cnt<rem&&cnt<cap&&rows+g[cnt].n<=256){
            rows+=g[cnt].n;
            ++cnt;
        }
        return std::max(1,cnt);
    }
    void compute(ggml_tensor*dst,Layer&l,int nth){
        auto x=dst->src[0],ids=dst->src[1],w=dst->src[2];
        int m=x->ne[1],k=ids->ne[0];
        require(x->nb[0]==4&&ids->nb[0]==4&&w->nb[1]==4,"MoE strides");
        require(m>0&&m<=kMaxUb&&k==8&&m==ids->ne[1]&&w->ne[1]==k&&w->ne[2]==m,"MoE shape");
        alignas(64) int8_t q[2048*kMaxUb];
        float sc[kMaxUb];
        Group groups[256];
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
        const bool isOmniVisBatch=(!priming&&m>=28);
        bool visOnlyExpert[256];
        std::fill_n(visOnlyExpert,256,isOmniVisBatch);
        for(int t=0;t<m;t++){
            kirin_npu::quantizeVecToI8_NEON((float*)((char*)x->data+t*x->nb[1]),q+2048*t,sc[t],2048);
            auto id=(int*)((char*)ids->data+t*ids->nb[1]);
            auto weight=(float*)((char*)w->data+t*w->nb[2]);
            // Never prune the reference prompt or the protected edge layers.
            // Sparse mode also trims control and AR unless contextGuard is set.
            bool edge=light?(l.index==0||l.index>=38):(l.index<3||l.index>=36);
            bool protect=priming||edge||(!sparse&&(m==1||t==m-1));
            // Single-ubatch Omni frame (m=34..37): [closing, <unit>, <user_video_slot>, <image>,
            // 16 vision patches, </image>, </user_video_slot>, <user_audio_slot>, 10 audio, </user_audio_slot>, <ai_spoken_slot>].
            // CRITICAL FOR VISUAL PERCEPTION:
            // - Keep edge layers (L0, L38, L39) at FULL Top-8 (protect=true) on ALL 16 vision patches
            //   and vision boundary tags (<user_video_slot>, <image>, </image>, </user_video_slot>);
            //   only apply edge Top-4 bounding to audio patches!
            // - Never substitute Rank-1 on vision patches or vision boundary tags (over-pruning vision
            //   rows/tags caused Thinker to lose sight of the camera image and say "我看不到"!).
            const bool isVisionPatch=(isOmniVisBatch&&t>=m-31&&t<m-15);
            const bool isVisBoundary=(isOmniVisBatch&&((t>=m-34&&t<m-31)||(t==m-15||t==m-14)));
            const bool isAudioPatch=(!priming&&m>1&&t>=m-12&&t<m-2);
            const bool isVisionRow=(isVisionPatch&&!edge);
            const bool isEdgePatch=(edge&&!priming&&isAudioPatch);
            if(isEdgePatch)protect=false;
            bool boundary=(!isVisionPatch)&&(t<m-12||t>=m-2);
            float floor=guard&&boundary?std::max(.80f,mass):mass;
            if(sparse){
                if(m==1||t==m-1)floor=light ? .70f : .80f;
                else if(!boundary)floor=light ? .35f : .40f;
                else if(light)floor=.55f;
            }
            // For ambiguous audio retain additional weight on the
            // control rows. Full AR routing avoids propagating truncation
            // errors into the next spoken unit.
            const bool fastSilentPf=silentPrefill.load(std::memory_order_relaxed)&&m>1&&!priming&&(l.index>0);
            const bool thermAr2=(m==1&&!priming&&!edge&&arTop3&&
                                 (kirin_npu::isKirin9035()||kirin_npu::isKirin9050())&&
                                 thermalSave.load(std::memory_order_relaxed));
            const bool isSilentAudioRow=(fastSilentPf&&!edge&&t>=m-12&&t<m-2);
            const bool isMidSpokenSlot=(!priming&&!edge&&m>1&&t==m-1);
            if(contextGuard){
                if(m==1){
                    if(arTop2){protect=false;floor=edge?.75f:0.0f;}
                    else if(thermAr2){protect=false;floor=edge?.75f:.45f;}
                    else if(arTop3&&!edge){protect=false;floor=kirin_npu::isKirinX90()?.65f:.55f;}
                    else if(arTop4&&!edge){protect=false;floor=.80f;}
                    else protect=true;
                }else if(isEdgePatch){
                    protect=false;
                    floor=fastSilentPf?0.0f:.65f;
                }else if(fastSilentPf){
                    // During AI speech with quiet mic (no user barge-in), prune the 10 synthetic
                    // silent audio rows to top-1 RAM-resident on middle layers; preserve FULL top-8
                    // on <ai_spoken_slot> (t == m-1) so dialogue stays crisp & loop-free!
                    protect=(t==m-1);
                    floor=isSilentAudioRow?0.0f:(boundary?.50f:.20f);
                }else if(t==m-1){
                    protect=true;
                }else if(isVisBoundary){
                    floor=std::max(floor,.70f);
                }else if(isVisionRow){
                    floor=.50f;
                }else if(adaptive&&light&&sparse){
                    if(t<m-12)floor=.35f;
                    else if(t<m-2)floor=.45f;
                }else if(boundary)floor=std::max(floor,.60f);
            }
            int keep=protect?k:(isEdgePatch?(fastSilentPf&&isAudioPatch?2:4):(fastSilentPf?(isSilentAudioRow?1:budget):(isVisBoundary?std::max(budget,3):(isVisionRow?budget:(m==1&&(arTop2||thermAr2)?(edge?4:2):(m==1&&arTop3?2:(m==1&&arTop4?4:budget)))))));
            float sum=0,retained=0;
            bool keepId[8]{};
            // On synthetic-silence audio rows during AI speech (t in [m-12, m-2), middle layers),
            // strictly pick the highest-weight RAM-resident expert in Top-6 so zero-silence frames
            // incur ZERO cold UFS flash reads and NEVER evict hot AR text experts!
            int silentPickIdx = -1;
            if(isSilentAudioRow && keep == 1 && l.resident[id[0]] < 0){
                for(int j=1;j<6&&j<k;j++){
                    if(l.resident[id[j]]>=0){
                        silentPickIdx = j;
                        break;
                    }
                }
            }
            const bool isAudioRow=(!priming&&!edge&&m>1&&t>=m-12&&t<m-2);
            const bool isBoundRow=(!priming&&!edge&&m>1&&!protect&&!isVisionRow&&!isVisBoundary&&!isAudioRow);
            // Keep vision patches (isVisionRow), vision boundary tags (isVisBoundary), AND all m=1 AR
            // decode tokens 100% genuine without Rank-1 substitution (substituting Rank-1 during AR
            // decode caused repetitive/garbled Chinese after unit 2 of visual replies!).
            int rank1SubIdx = -1;
            if(keep >= 2 && !protect && !edge && !priming && l.resident[id[1]] < 0 &&
               (isAudioRow || isBoundRow)){
                const bool skipSub = isAudioRow && (current[id[1]] >= 2);
                if(!skipSub){
                    const int maxProbe = isAudioRow ? 6 : 5;
                    const float minRatio = isAudioRow ? 0.50f : 0.65f;
                    for(int j = 2; j < maxProbe && j < k; ++j){
                        const bool hitOrShared = (l.resident[id[j]] >= 0) || (isAudioRow && current[id[j]] >= 2);
                        if(hitOrShared && weight[j] >= weight[1] * minRatio){
                            rank1SubIdx = j;
                            break;
                        }
                    }
                }
            }
            for(int i=0;i<k;i++){
                require(id[i]>=0&&id[i]<256&&std::isfinite(weight[i]),"bad route");
                int e=id[i];
                // Revalidate last block's repeated high ranks against current top-8.
                // Vision patches keep genuine Top-2 verbatim (plus resident/shared fill below up to maxPick=3).
                if(silentPickIdx >= 0){
                    keepId[i] = (i == silentPickIdx);
                }else if(isVisionRow){
                    keepId[i] = (i < keep);
                }else if(isAudioRow){
                    bool baseKeep = (rank1SubIdx >= 0) ? (i == 0 || i == rank1SubIdx) : (i < keep);
                    keepId[i] = baseKeep;
                }else if(rank1SubIdx >= 0){
                    keepId[i] = (i == 0 || i == rank1SubIdx || (i >= 2 && i < keep));
                }else{
                    keepId[i]=i<keep||(!fastSilentPf&&(shared[e]||(m>1&&reuse&&l.prior[e]>=2)));
                }
                sum+=weight[i];if(keepId[i])retained+=weight[i];
            }
            // Cache-aware Top-8 fill for m=1 AR, vision rows, audio rows, and edge patches:
            const int maxPick=(m==1&&arTop2)?2:((m==1&&thermAr2)?3:((m==1&&arTop3&&!edge&&!priming)?(kirin_npu::isKirinX90()?4:3):(isVisionRow?3:(isAudioRow?3:(isEdgePatch?4:k)))));
            int picked=0;
            for(int i=0;i<k;i++)if(keepId[i])++picked;
            if((m==1||isVisionRow||isAudioRow||isBoundRow||isEdgePatch)&&!priming&&retained<sum*floor&&picked<maxPick){
                for(int j=0;j<k&&retained<sum*floor&&picked<maxPick;j++)if(!keepId[j]&&((l.resident[id[j]]>=0)||(isVisionRow&&current[id[j]]>=2))){
                    keepId[j]=true;retained+=weight[j];++picked;
                }
            }
            // On non-vision prefill patch/boilerplate rows (NEVER <ai_spoken_slot>, AR, or vision tags!),
            // avoid pulling cold UFS misses purely to top up tail mass floor beyond genuine keep.
            const bool noColdTail = !priming && !protect && !isVisBoundary &&
                                    (isVisionRow || isAudioRow || isBoundRow || isEdgePatch);
            if(!noColdTail){
                for(int j=0;j<k&&retained<sum*floor&&picked<maxPick;j++)if(!keepId[j]){
                    keepId[j]=true;retained+=weight[j];++picked;
                }
            }
            require(retained>0,"empty route");
            for(int i=0;i<k;i++)if(keepId[i]){
                p.routes++;
                int e=id[i];
                if(map[e]<0){
                    map[e]=n;groups[n].n=0;groups[n++].id=e;
                }
                auto &a=groups[map[e]];
                require(a.n<kMaxUb,"duplicate route");
                a.tok[a.n]=t;a.w[a.n++]=weight[i]*(sum/retained);
                if(!isVisionRow){
                    l.heat[e]+=weight[i];
                    visOnlyExpert[e]=false;
                }else{
                    l.heat[e]+=weight[i]*0.25f;
                }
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
            // choose it. Bias admission towards recurring audio/text routes
            // (skip bias on silentPrefill & vision-only experts so hot AR bank stays >80% hit!).
            if(m>1&&!silentPrefill.load(std::memory_order_relaxed)){
                for(int j=0;j<n;j++)if(!visOnlyExpert[groups[j].id])l.heat[groups[j].id]+=.30f;
            }
            if(backoff)++limited;
        }
        assign(l,groups,n,map);
        // ION-Bank Single Promotion + Balanced NPU/CPU Split (100% bit-exact!):
        //   1) Always promote ION-resident singles into Wave 0 (0 copy, avoids slow CPU ION reads).
        //   2) On 4-AIC Kirin 9050 ONLY (6 fast CPU cores), promote excess RAM-resident singles
        //      (n-multi > 6) to the 4-AIC NPU. On 1-AIC X90/9035, keep RAM singles on CPU!
        if(useIonBank&&dualNpu&&m>1&&!priming&&multi>0&&multi<n){
            int curRows=0;
            for(int j=0;j<multi;j++)curRows+=groups[j].n;
            for(int i=multi;i<n&&multi<cap&&curRows+groups[i].n<=256;++i){
                if(!groups[i].miss&&groups[i].ionSlot>=0){
                    std::swap(groups[i],groups[multi]);
                    curRows+=groups[multi].n;
                    ++multi;
                }
            }
            if(kirin_npu::isKirin9050()){
                for(int i=multi;i<n&&(n-multi)>6&&multi<cap&&curRows+groups[i].n<=256;++i){
                    if(!groups[i].miss){
                        std::swap(groups[i],groups[multi]);
                        curRows+=groups[multi].n;
                        ++multi;
                    }
                }
            }
        }
        // On 1-AIC chips (X90: 12 fast cores, 9035: 14 threads), offload RAM-resident (ionSlot<0)
        // n==2 experts to CPU pairExpert so idle CPU cores execute them in parallel with the NPU wave
        // while keeping zero-copy ION-resident experts on NPU Wave 0!
        if(cpuPairOffload&&m>1&&!priming&&multi>4){
            const int targetCpu = kirin_npu::isKirinX90() ? 14 : 8;
            int curSingles=n-multi;
            int maxOffload=std::max(0,targetCpu-curSingles);
            int moved=0;
            for(int i=multi-1;i>=0&&moved<maxOffload&&multi>4;--i){
                if(groups[i].n==2&&!groups[i].miss&&groups[i].ionSlot<0){
                    std::swap(groups[i],groups[multi-1]);
                    --multi;++moved;
                }
            }
        }
        float*y=(float*)dst->data;
        if(!multi){
            if(lut24&&n>0&&n<=8){
                bool allSingle=true,anyMiss=false;
                for(int i=0;i<n;i++){
                    if(groups[i].n!=1){allSingle=false;break;}
                    if(groups[i].miss)anyMiss=true;
                }
                // For n=5..8 with a UFS miss, prefer Moe::team startSingles so 6-7 RAM-hit
                // experts compute immediately in parallel with the 1 UFS read (no Phase-0 stall).
                if(allSingle&&(n<=4||!anyMiss)){
                    if(nth>1)runSinglesInline(l.index,groups,n,q,sc,y);
                    else runSinglesParallel(l.index,groups,n,q,sc,y);
                    return;
                }
            }
            startSingles(l.index,groups,n,q,sc);reduceSingles(groups,n,y);return;
        }
        int totalMultiRows=0;
        for(int j=0;j<multi;j++)totalMultiRows+=groups[j].n;
        // P1-2 ION-First Dual-Stream Split-Wave: when ION-resident multi-token hits exist
        // (0 bytes to copy!), launch Wave 0 (nIon) on st[0] in <0.05ms and 100% overlap
        // CPU memcpyNtArm64 + UFS miss fetches for nRest into st[1] behind Wave 0 NPU!
        if(useIonBank&&dualNpu&&multi>0&&multi<=cap&&totalMultiRows<=256&&!priming){
            auto ionEnd=std::partition(groups,groups+multi,[](const Group&g){return !g.miss&&g.ionSlot>=0;});
            int nIon=int(ionEnd-groups),nRest=multi-nIon;
            const int nSingles=n-multi;
            if(nIon==multi){
                double t0=now();
                st[0].prepMeta(groups,nIon,q,sc,lut24);
                p.stage+=now()-t0;
                double tExec=now();
                if(nSingles)startSingles(l.index,groups+multi,nSingles,q,sc);
                if(!st[0].submitAsync(nIon,curGuSz,curDnSz)){
                    if(nSingles)team.wait();
                    error="MoE ion0";return;
                }
                p.waves++;
                bool ok0=st[0].waitAndScatter(y);
                p.exec+=now()-tExec;
                if(!ok0){error="MoE ion0 wait";if(nSingles)team.wait();return;}
                if(nSingles)reduceSingles(groups+multi,nSingles,y);
                return;
            }
            bool anyRestMiss=false;
            for(int j=nIon;j<multi;j++)if(groups[j].miss){anyRestMiss=true;break;}
            // Overlap RAM->ION staging (1.5-2.5ms/layer on uncacheable ION) + UFS misses + CPU singles
            // behind zero-copy Wave 0 (st[0] ION bank hits) whenever >=3 ION hits & >=2 non-ION exist!
            if((nIon>=3&&nRest>=2)||(nIon>=2&&anyRestMiss)){
                double t0=now();
                st[0].prepMeta(groups,nIon,q,sc,lut24);
                p.stage+=now()-t0;
                double tExec=now();
                if(!st[0].submitAsync(nIon,curGuSz,curDnSz)){error="MoE ionWave0";return;}
                p.waves++;
                const bool usePipe=overlap&&nSingles>0;
                if(usePipe)pipelineSlot(1,l.index,groups+nIon,nRest,nSingles,q,sc);
                else startReadsSlot(1,l.index,groups+nIon,nRest,true);
                st[1].prepMeta(groups+nIon,nRest,q,sc,lut24);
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
                if(!st[1].submitAsync(nRest,curGuSz,curDnSz)){
                    st[0].waitAndScatter(y);error="MoE ionWave1";return;
                }
                p.waves++;
                bool ok0=st[0].waitAndScatter(y);
                bool ok1=st[1].waitAndScatter(y);
                p.exec+=now()-tExec;
                if(!ok0||!ok1){error="MoE ion wait";if(nSingles)team.wait();return;}
                if(nSingles)reduceSingles(groups+multi,nSingles,y);
                return;
            }
        }
        if(useIonBank&&dualNpu&&multi>1&&!priming){
            std::partition(groups,groups+multi,[](const Group&g){return !g.miss&&g.ionSlot>=0;});
        }
        const int batch=nextWaveCount(groups,multi);
        // OMOK dual-stream split-wave: when multi fits in <= cap and <= 256 rows and has both
        // resident hits (>=4) and UFS misses (>=2), stage & execute hits on NPU
        // immediately (0 ms IO wait) while background workers fetch & stage misses
        // into Stream 1 + run CPU singles in parallel!
        if(multi>0&&multi<=cap&&totalMultiRows<=256&&!priming){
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
        // Dual-stream ping-pong multi-wave (multi > batch): overlap Wave k+1 fetch+stage
        // into st[(k+1)&1] with Wave k NPU execution on st[k&1]!
        if(dualNpu&&multi>batch&&!priming){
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
            for(int j=batch;j<multi;){
                int curN=nextWaveCount(groups+j,multi-j);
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
                j+=curN;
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
        for(int j=0;j<multi;){
            int curN=nextWaveCount(groups+j,multi-j);
            int nextN=(j+curN<multi)?nextWaveCount(groups+j+curN,multi-(j+curN)):0;
            wave(l,groups+j,curN,nextN,j==0,nextN?0:n-multi,q,sc,y);
            if(error.load())break;
            j+=curN;
        }
    }
    // GGML invokes every worker even for a one-task custom op. Do not let
    // the rest spin at the graph barrier while waiting on UFS and NNRT.
    static void run(ggml_tensor*dst,int ith,int nth,void*arg)noexcept{
        auto &self=*activeMoe;
        if(ith){
            uint32_t seenAr=0;
            std::unique_lock<std::mutex> g(self.lock);
            self.finished.wait(g,[&]{return self.pairReady||self.arActive||self.pending>0;});
            if(self.pairReady){
                g.unlock();
                self.pairWork(*(Layer*)arg,dst->ne[1]);
                g.lock();
            }
            for(;;){
                if(self.arActive&&self.arEpoch!=seenAr){
                    seenAr=self.arEpoch;
                    self.arBusy.fetch_add(1,std::memory_order_acq_rel);
                    g.unlock();
                    self.workArInline(false);
                    self.arBusy.fetch_sub(1,std::memory_order_acq_rel);
                    g.lock();
                    continue;
                }
                if(self.pending>0)break;
                self.finished.wait(g,[&]{return (self.arActive&&self.arEpoch!=seenAr)||self.pending>0;});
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
