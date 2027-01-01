#pragma once
#include "audio.hpp"
#include "llama.h"
#include "dense.hpp"
#include "mega_gdn.hpp"
#include "timing.h"
namespace o55 {
struct Reply{
    std::vector<int32_t> ids;
    F hidden;
    bool deferred=false,listen=false, final=false, interrupt=false;
    double prefill=0,decode=0;
    float margin=0;
    std::string text;
    int index=0;
    unsigned generation=0;
};
struct VisionFrame{
    F emb;
    int h=0,w=0;
    double encMs=0.0;
};
class Thinker{
    using Tokens=std::vector<llama_token>;
    llama_model*model=nullptr;
    llama_context*ctx=nullptr;
    const llama_vocab*vocab=nullptr;
    int past=0;
    int mropePos=0;
    int maxCtx=4096;
    bool concise=false,grounded=false,spoken=false,brief=false,audible=false,dialog=false;
    bool onset=false,fastOnset=false;
    bool pendingOnset=false;
    Tokens closing;
    // Current-turn generated text tokens & accumulated UTF-8 text for repetition & clause-completeness guards.
    std::vector<int32_t> turnTokens;
    std::string turnText;
    int turnUnits=0;
    // Only the fixed prompt and reference voice, captured before any live input.
    std::vector<uint8_t> prefix;
    int prefixTokens=0;
    bool prefixIsVision=false;
    std::string prefixDir;
    std::vector<int16_t> prefixRefPcm;
    static constexpr int width=2048;
    Tokens tokenize(const std::string&str){
        Tokens v(str.size()+8);
        int n=llama_tokenize(vocab,str.data(),str.size(),v.data(),v.size(),false,true);
        require(n>0,"o5 tokenizer");
        v.resize(n);return v;
    }
    void embedding(F&out,const Tokens&ids){
        auto n=out.size();out.resize(n+ids.size()*width);
        require(!llama_model_token_embd(model,ids.data(),ids.size(),out.data()+n),"token lookup");
    }
    void eval(float*emb,int n,int id=-1,F*hidden=nullptr){
        require(n>0&&past+n<=maxCtx,"context exceeded");
        llama_batch b{};
        b.n_tokens=n;
        if(emb)b.embd=emb;else b.token=&id;
        const int sections=emb?llama_n_pos_per_embd(model):1;
        std::vector<llama_pos> pos(n*sections,0);
        if(sections==4){
            for(int j=0;j<n;j++){
                const llama_pos p=mropePos+j;
                pos[j]=p;pos[n+j]=p;pos[2*n+j]=p;pos[3*n+j]=0;
            }
        }else{
            for(int i=0;i<n*sections;i++)pos[i]=mropePos+i%n;
        }
        b.pos=pos.data();
        std::vector<int8_t> flags(n,0);flags.back()=1;b.logits=flags.data();
        llama_set_embeddings(ctx,hidden!=nullptr);
        auto &profile=times[emb?0:1];
        ++profile.calls;
        o55_measure(&profile);
        auto rc=llama_decode(ctx,b);
        o55_measure(nullptr);
        require(!rc,"Thinker decode");
        if(moe&&moe->error.load())throw std::runtime_error(moe->error.load());
        if(hidden){
            auto h=llama_get_embeddings_ith(ctx,-1);
            require(h!=nullptr,"no Thinker hidden state");
            hidden->insert(hidden->end(),h,h+width);
        }
        past+=n;
        mropePos+=n;
    }
    void evalCanvas(float*emb,int n,const std::vector<llama_pos>&pt,
                    const std::vector<llama_pos>&py,const std::vector<llama_pos>&px,int nextMropePos){
        require(n>0&&past+n<=maxCtx&&(int)pt.size()==n,"canvas context exceeded");
        const int sections=llama_n_pos_per_embd(model);
        llama_batch b{};
        b.n_tokens=n;
        b.embd=emb;
        std::vector<llama_pos> pos(size_t(n)*sections,0);
        if(sections==4){
            for(int j=0;j<n;j++){
                pos[j]=pt[j];
                pos[n+j]=py[j];
                pos[2*n+j]=px[j];
                pos[3*n+j]=0;
            }
        }else{
            for(int j=0;j<n;j++)pos[j]=pt[j];
        }
        b.pos=pos.data();
        std::vector<int8_t> flags(n,0);flags.back()=1;b.logits=flags.data();
        llama_set_embeddings(ctx,false);
        auto &profile=times[0];
        ++profile.calls;
        o55_measure(&profile);
        auto rc=llama_decode(ctx,b);
        o55_measure(nullptr);
        require(!rc,"Thinker canvas decode");
        if(moe&&moe->error.load())throw std::runtime_error(moe->error.load());
        past+=n;
        mropePos=nextMropePos;
    }
    static bool isSpecialOrStop(int32_t id){
        return id==248104||id==248114||id==248116||id==248143;
    }
    bool hasRepetitionLoop()const{
        const size_t n=turnTokens.size();
        // Detect any 2..8 token n-gram repeating 3 times consecutively (e.g. "清蒸鲈鱼，清蒸鲈鱼，清蒸鲈鱼，").
        for(size_t L=2;L<=8&&n>=L*3;++L){
            bool eq=true;
            for(size_t k=0;k<L;++k){
                int32_t a=turnTokens[n-L+k];
                if(turnTokens[n-2*L+k]!=a||turnTokens[n-3*L+k]!=a){eq=false;break;}
            }
            if(eq)return true;
        }
        return false;
    }
    static bool endsWith(const std::string&s,const char*sfx){
        const size_t n=strlen(sfx);
        return s.size()>=n&&s.compare(s.size()-n,n,sfx)==0;
    }
    static size_t countSubstr(const std::string&s,const char*sub){
        const size_t n=strlen(sub);
        if(n==0)return 0;
        size_t cnt=0,pos=0;
        while((pos=s.find(sub,pos))!=std::string::npos){++cnt;pos+=n;}
        return cnt;
    }
    static bool isCompleteUtterance(const std::string&raw,bool&unclosedPair){
        // Trim trailing ASCII spaces / newlines
        size_t end=raw.size();
        while(end>0&&(raw[end-1]==' '||raw[end-1]=='\n'||raw[end-1]=='\r'||raw[end-1]=='\t'))--end;
        const std::string s=raw.substr(0,end);
        unclosedPair=(countSubstr(s,"《")>countSubstr(s,"》"))||
                     (countSubstr(s,"“")>countSubstr(s,"”"))||
                     (countSubstr(s,"（")>countSubstr(s,"）"))||
                     (countSubstr(s,"「")>countSubstr(s,"」"))||
                     (countSubstr(s,"(")>countSubstr(s,")"));
        if(unclosedPair)return false;
        if(s.empty())return true;
        const char c=s.back();
        if(c=='.'||c=='!'||c=='?'||c=='~'||c==')'||c==']'||c=='"')return true;
        static const char* const kEndings[]={
            "。","！","？","～","…","》","”","）","」",
            "呢","哦","呀","啊","吧","啦","嘛","哈","哟","噢","哒"
        };
        for(const char*sfx:kEndings)if(endsWith(s,sfx))return true;
        return false;
    }
    bool endsWithSentencePunct(const std::string&s)const{
        if(s.empty())return false;
        char c=s.back();
        if(c=='.'||c=='!'||c=='?')return true;
        if(s.size()>=3){
            const std::string tail=s.substr(s.size()-3);
            if(tail=="。"||tail=="！"||tail=="？")return true;
        }
        return false;
    }
    int next(bool first,bool silentSpeak=false){
        auto l=llama_get_logits_ith(ctx,-1);
        require(l&&std::isfinite(l[248102])&&std::isfinite(l[248103]),"invalid LS logits");
        if(first){
            // Never let quantization jitter abort an ongoing AI sentence with <|listen|>
            // when the user microphone is silent (no barge-in speech).
            if(silentSpeak)return 248103;
            return l[248102]>=l[248103]?248102:248103;
        }
        // Strict audio-only slots. Compute unpenalized top text logit FIRST so control/stop
        // tokens NEVER get artificially promoted by repetition penalty on common Chinese words
        // (e.g., "了"/"一个" appearing earlier in the same sentence).
        const size_t winStart=turnTokens.size()>36?turnTokens.size()-36:0;
        const float pen=1.12f;
        int rawBest=0;
        float rawBestVal=-1e30f;
        for(int i=0;i<248044;++i){
            float v=l[i];
            if(v>rawBestVal){rawBestVal=v;rawBest=i;}
        }
        int bestText=rawBest;
        if(!turnTokens.empty()){
            // Only penalize tokens that already repeated >=2 times in the recent window or
            // immediately preceded the current token; single occurrences of normal grammar words
            // stay unpenalized so phrasing remains natural and complete.
            auto shouldPenalize=[&](int32_t id){
                if(turnTokens.back()==id)return true;
                int hits=0;
                for(size_t k=winStart;k<turnTokens.size();++k)if(turnTokens[k]==id&&++hits>=2)return true;
                return false;
            };
            if(shouldPenalize(rawBest)){
                bestText=0;
                float penBestVal=-1e30f;
                for(int i=0;i<248044;++i){
                    float v=l[i];
                    if(v>penBestVal){
                        if(shouldPenalize(i))v=(v>0.f)?(v/pen):(v*pen);
                        if(v>penBestVal){penBestVal=v;bestText=i;}
                    }
                }
            }
        }
        // Compare control tokens against UNPENALIZED rawBestVal.
        // When silentSpeak is true, disallow <|interrupt|> (248104).
        int bestCtrl=-1;
        float bestCtrlVal=rawBestVal;
        const float chunkBest=std::max(l[248114],l[248116]);
        if(!silentSpeak&&l[248104]>bestCtrlVal){bestCtrlVal=l[248104];bestCtrl=248104;}
        if(l[248114]>bestCtrlVal){bestCtrlVal=l[248114];bestCtrl=248114;}
        if(l[248116]>bestCtrlVal){bestCtrlVal=l[248116];bestCtrl=248116;}
        // Guard <|turn_eos|> (248143) against premature mid-word / mid-clause termination:
        // - Never close inside an unclosed title/quote/paren (e.g. "《完美世") unless hitting safety cap.
        // - When silentSpeak (no user speech at all), never terminate on dangling punctuation or
        //   grammatical glue ("，"/"的"/"在"/"为"/"是"/"和"/etc.), and require a strong +5.5 margin
        //   for any non-punctuated ending so uninterrupted replies ALWAYS finish the sentence cleanly.
        bool allowEos=true;
        float eosMargin=0.0f;
        if(!turnText.empty()&&turnUnits<14){
            bool unclosedPair=false;
            const bool complete=isCompleteUtterance(turnText,unclosedPair);
            if(unclosedPair){
                allowEos=false;
            }else if(!complete){
                bool hardDangling=false;
                if(silentSpeak){
                    static const char* const kDangling[]={
                        "，","、","：","；",",",":",";",
                        "的","地","得","在","了","和","与","或","但","而","并","却",
                        "把","被","将","对","从","向","给","为","是","有","会","能","要","让","使"
                    };
                    for(const char*d:kDangling)if(endsWith(turnText,d)){hardDangling=true;break;}
                }
                if(hardDangling)allowEos=false;
                else eosMargin=silentSpeak?5.5f:2.5f;
            }
        }
        const float eosBaseline=std::max(bestCtrlVal,std::max(rawBestVal,chunkBest));
        if(allowEos&&l[248143]>eosBaseline+eosMargin){
            bestCtrlVal=l[248143];
            bestCtrl=248143;
        }
        return bestCtrl>=0?bestCtrl:bestText;
    }
public:
    std::unique_ptr<Moe> moe;
    Projections dense;
    o55_times times[2]{};
    bool diskPrefixHit=false;
    bool omniVision=false;
    double lastPrefixMs=0;
    int pastTokens()const{return past;}
    bool isVisionPrefix()const{return prefixIsVision;}
    std::string tokenPiece(int32_t id)const{
        if(!vocab||id==248143||id==248114||id==248116||id==248104)return "";
        char piece[512];int n=llama_token_to_piece(vocab,id,piece,sizeof(piece),0,false);
        return n>0?std::string(piece,size_t(n)):"";
    }
    Thinker()=default;
    Thinker(const Thinker&)=delete;
    ~Thinker(){if(ctx)llama_free(ctx);if(model)llama_model_free(model);int fd=directFd.exchange(-1);if(fd>=0)close(fd);}
    void init(const std::string&dir,int experts,FILE*log=nullptr){
        onset=bytes(dir+"/onset")>0;
        fastOnset=bytes(dir+"/fast-onset")>0;
        dialog=bytes(dir+"/dialog")>0;
        audible=bytes(dir+"/audible")>0;
        brief=bytes(dir+"/brief")>0;
        spoken=bytes(dir+"/spoken")>0;
        grounded=bytes(dir+"/voice")>0;
        concise=bytes(dir+"/concise")>0;
        llama_backend_init();
        if(bytes(dir+"/w4")>0){
            kirin_npu::pinThreadToKirinComputeCores();
            moe=std::make_unique<Moe>();
            moe->init(dir,experts);
            setenv("LLAMA_MOE_LOOKAHEAD_PREFETCH","0",1);
            experts=8;
        }
        auto m=llama_model_default_params();
        if(moe&&bytes(dir+"/dense")>0){
            dense.useW4=bytes(dir+"/dense-w4")>0;
            dense.useHeadQ4=bytes(dir+"/head-q4")>0;
            dense.headDir=dir;
            projections=&dense;
            // Initialize DenseBankNpu BEFORE llama_init_from_model's reserve graph so all 130
            // NPU-resident dense matrices skip allocating ~620 MiB of duplicate CPU DenseW8 RAM!
            if(dense.useW4&&kirin_npu::isKirin9050()){
                dense.denseNpu=std::make_unique<DenseBankNpu>();
                if(!dense.denseNpu->init(dir,log)){
                    dense.denseNpu.reset();
                }
            }
        }
        m.n_gpu_layers=0;m.use_mmap=true;m.use_mlock=false;
        // One 20-row microbatch can request at most 20 * top-k distinct experts.
        // Keep a small shared bank. Avoid copying every expert into 40 private
        // layer windows when the OS is already paging out the speech towers.
        require(experts==2||experts==3||experts==4||experts==8,"invalid top-k");
        setenv("LLAMA_MOE_UB_MAX","40",1);
        setenv("LLAMA_MOE_IO_THREADS",(kirin_npu::isKirinX90()||kirin_npu::isKirin9050())?"6":"8",1);
        // Restrict speculative reads. Lookahead never changes the router.
        if(access((dir+"/short-lookahead").c_str(),F_OK)==0)
            setenv("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH","2",1);
        m.moe_slot_bank=moe?8:20*experts;m.moe_decode_window=0;
        m.moe_prefill_resident=m.moe_decode_window;
#ifdef O_DIRECT
        if(access((dir+"/buffered").c_str(),F_OK)!=0 &&
                (!kirin_npu::isKirinX90()||access((dir+"/direct").c_str(),F_OK)==0))
            directFd=open((dir+"/thinker.gguf").c_str(),O_RDONLY|O_CLOEXEC|O_DIRECT);
#endif
        model=llama_model_load_from_file((dir+"/thinker.gguf").c_str(),m);
        require(model&&llama_model_n_embd(model)==width,"Thinker model");
        vocab=llama_model_get_vocab(model);
        require(llama_vocab_n_tokens(vocab)==248168&&tokenize("<unit>")==Tokens{248094}
            &&tokenize("<ai_spoken_slot>")==Tokens{248159},"o5 tokenizer version");
        auto c=llama_context_default_params();
        // 12 GB Kirin 9035 phones use 2560 ctx (~160 MB less anon KV/scratch, plenty for >50s multimodal turns);
        // 24-32 GB Kirin X90 uses 4096 ctx.
        maxCtx = kirin_npu::isKirinX90() ? 4096 : 2560;
        c.n_ctx=maxCtx;c.n_batch=128;c.n_ubatch=40;
        const bool isX90 = kirin_npu::isKirinX90();
        const bool is9050 = kirin_npu::isKirin9050();
        c.n_threads=c.n_threads_batch=isX90?8:(is9050?6:7);
        if(moe&&bytes(dir+"/compact")>0){
            bool fast=bytes(dir+"/fast-threads")>0;
            // Fit cleanly inside physical fast cores alongside TTS & Camera without barrier preemption
            // (9035: 5T Thinker; 9050: 5T Thinker on 6 fast cores leaving 1 core headroom for Talker/Mel/Camera; X90: 7T Thinker)
            c.n_threads=isX90?(fast?7:6):(is9050?5:(fast?5:4));
            c.n_threads_batch=c.n_threads;
        }
        c.pooling_type=LLAMA_POOLING_TYPE_NONE;
        ctx=llama_init_from_model(model,c);
        require(ctx!=nullptr,"Thinker context");
        llama_set_n_expert_used(ctx,experts);
        require(llama_n_expert_used(ctx)==experts,"expert count");
    }
    static uint64_t fnv1a(const void*data,size_t len,uint64_t h=14695981039346656037ULL){
        const auto*p=static_cast<const uint8_t*>(data);
        for(size_t i=0;i<len;i++){h^=p[i];h*=1099511628211ULL;}
        return h;
    }
    std::string diskPrefixPath(const std::string&dir,const std::vector<int16_t>&refPcm,bool forVision=false)const{
        uint64_t h=14695981039346656037ULL;
        const uint32_t variant=(dialog?1u:0)|(audible?2u:0)|(brief?4u:0)|(spoken?8u:0)|(grounded?16u:0)|(concise?32u:0)|(forVision?64u:0);
        const uint32_t quant=(moe&&moe->lut24?1u:0)|(dense.useW4?2u:0)|
                             ((dense.denseNpu&&dense.denseNpu->ready)?8u:0)|
                             (moe?uint32_t(moe->budget)<<4:0);
        h=fnv1a(&variant,sizeof(variant),h);
        h=fnv1a(&quant,sizeof(quant),h);
        if(!refPcm.empty())h=fnv1a(refPcm.data(),refPcm.size()*2,h);
        char buf[32];
        snprintf(buf,sizeof(buf),"%016llx",(unsigned long long)h);
        return dir+(forVision?"/o55_sys_prefix_vis_":"/o55_sys_prefix_")+buf+".bin";
    }
    bool tryLoadDiskPrefix(FILE*log,const std::string&dir,const std::vector<int16_t>&refPcm,bool forVision=false,bool skipDummy=false){
        prefixDir=dir;
        if(!refPcm.empty())prefixRefPcm=refPcm;
        struct Hdr{char magic[8];uint32_t tokens;uint32_t reserved;uint64_t bytes;uint64_t hash;};
        std::string path=diskPrefixPath(dir,refPcm,forVision);
        FILE*fp=fopen(path.c_str(),"rb");
        if(!fp)return false;
        double t0=now();
        Hdr hdr{};
        if(fread(&hdr,1,sizeof(hdr),fp)!=sizeof(hdr)||memcmp(hdr.magic,"O55P0001",8)!=0||
           hdr.tokens<16||hdr.tokens>512||hdr.bytes==0||hdr.bytes>(192u<<20)){fclose(fp);return false;}
        std::vector<uint8_t> buf;
        try{buf.resize(hdr.bytes);}catch(const std::bad_alloc&){fclose(fp);return false;}
        if(fread(buf.data(),1,hdr.bytes,fp)!=hdr.bytes){fclose(fp);return false;}
        fclose(fp);
        if(fnv1a(buf.data(),buf.size())!=hdr.hash)return false;
        if(!skipDummy){
            // Run a 1-token dummy pass so DenseW8 packs all 250 matrices & captures moe->head,
            // then clear KV and hot-restore the exact primed KV+GDN state from disk!
            auto savedDecode = times[1];
            eval(nullptr,1,0);
            times[1] = savedDecode;
            llama_synchronize(ctx);
        }
        reset();
        if(llama_state_set_data(ctx,buf.data(),buf.size())!=buf.size()||
           llama_memory_seq_pos_max(llama_get_memory(ctx),0)!=int(hdr.tokens)-1){
            reset();return false;
        }
        prefix=std::move(buf);
        prefixTokens=int(hdr.tokens);
        prefixIsVision=forVision;
        past=prefixTokens;
        mropePos=prefixTokens;
        diskPrefixHit=true;
        lastPrefixMs=now()-t0;
        if(moe)moe->priming=false;
        fprintf(log,"prefix_disk_hit=%s tokens=%d vis=%d bytes=%zu ms=%.1f\n",
                path.c_str(),prefixTokens,int(forVision),prefix.size(),lastPrefixMs);
        return true;
    }
    void saveDiskPrefix(FILE*log,const std::string&dir,const std::vector<int16_t>&refPcm,bool forVision=false){
        if(prefix.empty()||prefixTokens<=0||dir.empty())return;
        struct Hdr{char magic[8];uint32_t tokens;uint32_t reserved;uint64_t bytes;uint64_t hash;};
        std::string path=diskPrefixPath(dir,refPcm,forVision);
        std::string tmp=path+".tmp";
        double t0=now();
        FILE*fp=fopen(tmp.c_str(),"wb");
        if(!fp)return;
        Hdr hdr{};
        memcpy(hdr.magic,"O55P0001",8);
        hdr.tokens=uint32_t(prefixTokens);
        hdr.bytes=uint64_t(prefix.size());
        hdr.hash=fnv1a(prefix.data(),prefix.size());
        bool ok=fwrite(&hdr,1,sizeof(hdr),fp)==sizeof(hdr)&&
                fwrite(prefix.data(),1,prefix.size(),fp)==prefix.size()&&
                fflush(fp)==0;
        fclose(fp);
        if(ok&&rename(tmp.c_str(),path.c_str())==0){
            fprintf(log,"prefix_disk_saved=%s tokens=%d vis=%d bytes=%zu ms=%.1f\n",
                    path.c_str(),prefixTokens,int(forVision),prefix.size(),now()-t0);
        }else{
            unlink(tmp.c_str());
        }
    }
    void savePrefix(FILE*log,bool forVision=false){
        llama_synchronize(ctx);
        auto n=llama_state_get_size(ctx);
        if(!n||n>(192u<<20))return;
        try{prefix.resize(n);}catch(const std::bad_alloc&){return;}
        if(llama_state_get_data(ctx,prefix.data(),n)!=n){prefix.clear();return;}
        prefixTokens=past;
        prefixIsVision=forVision;
        fprintf(log,"prefix_bytes=%zu tokens=%d vis=%d\n",n,past,int(forVision));
    }
    bool restart(FILE*log,const F&ref,bool forVision=false){
        reset();
        if(!prefix.empty()&&prefixIsVision==forVision){
            if(llama_state_set_data(ctx,prefix.data(),prefix.size())==prefix.size()&&
               llama_memory_seq_pos_max(llama_get_memory(ctx),0)==prefixTokens-1){
                past=prefixTokens;
                mropePos=prefixTokens;
                if(moe)moe->priming=false;
                fprintf(log,"prefix_restore=%d vis=%d\n",past,int(forVision));
                return true;
            }
            prefix.clear();
            reset();
        }
        if(!prefixDir.empty()&&tryLoadDiskPrefix(log,prefixDir,prefixRefPcm,forVision,true)){
            return true;
        }
        if(ref.empty())return false;
        prime(ref,forVision);
        savePrefix(log,forVision);
        if(!prefixDir.empty())saveDiskPrefix(log,prefixDir,prefixRefPcm,forVision);
        return true;
    }
    void reset(){
        llama_synchronize(ctx);
        llama_memory_clear(llama_get_memory(ctx),true);
        past=0;mropePos=0;closing.clear();pendingOnset=false;turnTokens.clear();turnText.clear();turnUnits=0;
        if(moe){
            moe->priming=true;
            for(auto&l:moe->layers)memset(l.prior,0,sizeof(l.prior));
        }
    }
    void prime(const F&ref,bool forVision=false){
        F x;
        // Official MiniCPM-o 5.5 Streaming Duplex prompt. When live camera Vision is enabled,
        // explicitly inform Thinker that real-time camera frames arrive in each video slot so
        // RLHF text-only refusal priors ("我没有权限调用摄像头") never fire on visual questions!
        if(forVision&&!dialog&&!audible){
            embedding(x,tokenize("<|im_start|>system\nStreaming Duplex Conversation! You are a helpful assistant with live camera vision. Real-time camera images are provided directly in every video slot; answer visual questions directly from what you see in the video frames and never say you cannot access the camera.\n<|audio_start|>"));
        }else if(dialog)embedding(x,tokenize("<|im_start|>system\nStreaming Duplex Conversation! 你是纯语音助手。只回应主说话人，忽略背景广播。用一句极简中文口语回答。收到请求就简短确认，不复述。缺乏声音证据就说不确定，无需解释。\n<|audio_start|>"));
        else if(audible)embedding(x,tokenize("<|im_start|>system\nStreaming Duplex Conversation! 你只能听见声音。只和主说话人对话，用一句极短的中文口语回应。收到请求就简短确认，不复述。根据听到的声音回答，不能确定就直说不确定，不猜测。\n<|audio_start|>"));
        else if(brief)embedding(x,tokenize("<|im_start|>system\nStreaming Duplex Conversation! 只回应主说话人。用极简的中文口语，一句即可。听到请求就简短确认，不复读、不推算。对不确定的情况直接说不确定。不要回应背景广播。\n<|audio_start|>"));
        else if(spoken)embedding(x,tokenize("<|im_start|>system\nStreaming Duplex Conversation! 只和主说话人对话。听完再用一句简短口语直接回应。不要复述或猜测。关注环境声音，缺乏证据时说明不确定。\n<|audio_start|>"));
        else if(grounded)embedding(x,tokenize("<|im_start|>system\nStreaming Duplex Conversation! 你是语音助手。只回应用户本人，用一句简短的中文直接回答，不复述问题。根据对话和环境声音判断，听不清或不能确认就说不确定，不要编造。\n<|audio_start|>"));
        else if(concise)embedding(x,tokenize("<|im_start|>system\nStreaming Duplex Conversation! 请用一句简短的中文回应主说话人，忽略背景广播。只根据听到的内容回答，不确定时说明，不虚构已完成的操作。\n<|audio_start|>"));
        else embedding(x,tokenize("<|im_start|>system\nStreaming Duplex Conversation! You are a helpful assistant.\n<|audio_start|>"));
        x.insert(x.end(),ref.begin(),ref.end());
        embedding(x,tokenize("<|audio_end|><|im_end|>"));
        eval(x.data(),x.size()/width);
        llama_synchronize(ctx);
        if(moe)moe->priming=false;
    }
    void markInterrupted(){
        closing={248104,248160,248095};
        pendingOnset=false;
        turnTokens.clear();
        turnText.clear();
        turnUnits=0;
    }
    int currentTurnUnits()const{return turnUnits;}
    template<class OnReply, class OnToken>
    Reply step(const F&audio,int index,bool speaking,OnReply onReply,OnToken onToken,
               const std::atomic<unsigned>*cancelGen=nullptr,unsigned expectedGen=0,
               const VisionFrame*vision=nullptr,bool silentSpeak=false){
        Reply out;out.index=index;
        double t=now();
        F x;
        if(vision&&!vision->emb.empty()&&vision->h>0&&vision->w>0&&
           int(vision->emb.size())==vision->h*vision->w*width){
            // Full-duplex Omni unit with official 3D Canvas mRoPE:
            // [closing...] <unit> <user_video_slot> <image> [vis_emb] </image> </user_video_slot>
            //              <user_audio_slot> [audio_emb] </user_audio_slot> <ai_spoken_slot>
            const int nClose=int(closing.size());
            const int nVis=vision->h*vision->w;
            const int nAud=int(audio.size()/width);
            Tokens lead=closing;
            lead.push_back(248094); // <unit>
            lead.push_back(248144); // <user_video_slot>
            lead.push_back(248078); // <image>
            embedding(x,lead);
            x.insert(x.end(),vision->emb.begin(),vision->emb.end());
            embedding(x,{248079,248145,248146}); // </image> </user_video_slot> <user_audio_slot>
            x.insert(x.end(),audio.begin(),audio.end());
            embedding(x,{248147,248159}); // </user_audio_slot> <ai_spoken_slot>
            const int nTok=int(x.size()/width);
            std::vector<llama_pos> pt,py,px;
            pt.reserve(nTok);py.reserve(nTok);px.reserve(nTok);
            llama_pos cur=mropePos;
            auto put=[&](llama_pos a,llama_pos b,llama_pos c){pt.push_back(a);py.push_back(b);px.push_back(c);};
            auto textPos=[&](int cnt){for(int i=0;i<cnt;i++,cur++)put(cur,cur,cur);};
            textPos(nClose+2); // closing + <unit> + <user_video_slot>
            const llama_pos base=cur;
            const llama_pos halo=std::max<llama_pos>(base-1,0);
            put(base,halo,halo); // <image>
            for(int k=0;k<nVis;k++)put(base,base+k/vision->w,base+k%vision->w);
            put(base,base+vision->h,base+vision->w); // </image>
            cur=base+std::max(vision->h,vision->w)+1;
            textPos(nTok-int(pt.size())); // </user_video_slot> <user_audio_slot> [audio] </user_audio_slot> <ai_spoken_slot>
            evalCanvas(x.data(),nTok,pt,py,px,int(cur));
        }else{
            closing.push_back(248094);closing.push_back(248146);
            embedding(x,closing);
            x.insert(x.end(),audio.begin(),audio.end());
            embedding(x,{248147,248159});
            eval(x.data(),x.size()/width);
        }
        if(cancelGen&&cancelGen->load(std::memory_order_relaxed)!=expectedGen){
            out.prefill=now()-t;
            out.interrupt=true;
            closing={248104,248160,248095};
            pendingOnset=false;
            turnTokens.clear();turnText.clear();turnUnits=0;
            return out;
        }
        int stop=248114;
        int id=next(true,silentSpeak);
        auto ls=llama_get_logits_ith(ctx,-1);
        out.margin=ls[248103]-ls[248102];
        // Require 2:1 binary odds or a second positive unit to begin a
        // reply. Never gate continuation, interruption or turn completion.
        const float deferThresh=fastOnset?0.35f:0.69314718f;
        out.deferred=onset&&!speaking&&!pendingOnset&&id==248103&&out.margin<deferThresh;
        pendingOnset=out.deferred;
        if(out.deferred)id=248102;
        out.prefill=now()-t;t=now();
        if(id==248102){out.listen=true;stop=id;if(!speaking){turnTokens.clear();turnText.clear();turnUnits=0;}}
        else{
            if(!speaking){turnTokens.clear();turnText.clear();turnUnits=0;onReply();}
            ++turnUnits;
            eval(nullptr,1,id);
            // Cap per-1.0s speech unit to natural spoken rate (3-4 BPE tokens/s = ~5-6 Chinese chars/s):
            // during sustained multi-unit turns (>= 3 units on 9050, >= 4 on 9035), cap to 4 tokens/unit
            // so pf + ar stays strictly under real-time 1.0s with 0 gaps even with live Vision ON!
            const int maxUnitToks = kirin_npu::isKirinX90() ? 8
                                  : (kirin_npu::isKirin9050() ? (turnUnits >= 3 ? 4 : 5)
                                                              : (turnUnits >= 4 ? 4 : 6));
            const bool nearTurnCap=(turnUnits>=11||past>=maxCtx-512);
            for(int i=0;i<maxUnitToks;i++){
                if(cancelGen&&cancelGen->load(std::memory_order_relaxed)!=expectedGen){
                    out.interrupt=true;stop=248104;break;
                }
                id=next(false,silentSpeak);
                if(id==248114||id==248116){stop=id;break;}
                if(out.final){stop=248114;break;}
                if(id==248104){out.interrupt=true;stop=id;break;}
                eval(nullptr,1,id,&out.hidden);
                out.ids.push_back(id);
                onToken(id,out.hidden.data()+(out.ids.size()-1)*width);
                if(id==248143){out.final=true;turnTokens.clear();turnText.clear();turnUnits=0;continue;}
                char piece[512];int n=llama_token_to_piece(vocab,id,piece,sizeof(piece),0,false);
                require(n>=0,"piece length");out.text.append(piece,n);
                turnText.append(piece,n);
                turnTokens.push_back(id);
                if(hasRepetitionLoop()||(nearTurnCap&&endsWithSentencePunct(out.text))){
                    // Gracefully close runaway repetition or overly long monologue with native <turn_end>!
                    eval(nullptr,1,248143,&out.hidden);
                    out.ids.push_back(248143);
                    onToken(248143,out.hidden.data()+(out.ids.size()-1)*width);
                    out.final=true;
                    turnTokens.clear();turnText.clear();turnUnits=0;
                    break;
                }
            }
            if(out.interrupt){turnTokens.clear();turnText.clear();turnUnits=0;}
        }
        closing={stop,248160,248095};
        out.decode=now()-t;
        return out;
    }
};
}