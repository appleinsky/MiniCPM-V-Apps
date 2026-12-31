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
class Thinker{
    using Tokens=std::vector<llama_token>;
    llama_model*model=nullptr;
    llama_context*ctx=nullptr;
    const llama_vocab*vocab=nullptr;
    int past=0;
    bool concise=false,grounded=false,spoken=false,brief=false,audible=false,dialog=false;
    bool onset=false,fastOnset=false;
    bool pendingOnset=false;
    Tokens closing;
    // Only the fixed prompt and reference voice, captured before any live input.
    std::vector<uint8_t> prefix;
    int prefixTokens=0;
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
        require(n>0&&past+n<=2048,"context exceeded");
        llama_batch b{};
        b.n_tokens=n;
        if(emb)b.embd=emb;else b.token=&id;
        const int sections=emb?llama_n_pos_per_embd(model):1;
        std::vector<llama_pos> pos(n*sections);
        for(int i=0;i<n*sections;i++)pos[i]=past+i%n;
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
    }
    int next(bool first){
        auto l=llama_get_logits_ith(ctx,-1);
        require(l&&std::isfinite(l[248102])&&std::isfinite(l[248103]),"invalid LS logits");
        if(first)return l[248102]>=l[248103]?248102:248103;
        // Strict audio-only slots. Control delimiters are inserted by the host.
        int best=int(std::max_element(l,l+248044)-l);
        for(int i:{248104,248114,248116,248143})if(l[i]>l[best])best=i;
        return best;
    }
public:
    std::unique_ptr<Moe> moe;
    Projections dense;
    o55_times times[2]{};
    bool diskPrefixHit=false;
    double lastPrefixMs=0;
    int pastTokens()const{return past;}
    std::string tokenPiece(int32_t id)const{
        if(!vocab||id==248143||id==248114||id==248116||id==248104)return "";
        char piece[512];int n=llama_token_to_piece(vocab,id,piece,sizeof(piece),0,false);
        return n>0?std::string(piece,size_t(n)):"";
    }
    Thinker()=default;
    Thinker(const Thinker&)=delete;
    ~Thinker(){if(ctx)llama_free(ctx);if(model)llama_model_free(model);int fd=directFd.exchange(-1);if(fd>=0)close(fd);}
    void init(const std::string&dir,int experts){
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
        }
        m.n_gpu_layers=0;m.use_mmap=true;m.use_mlock=false;
        // One 20-row microbatch can request at most 20 * top-k distinct experts.
        // Keep a small shared bank. Avoid copying every expert into 40 private
        // layer windows when the OS is already paging out the speech towers.
        require(experts==2||experts==3||experts==4||experts==8,"invalid top-k");
        setenv("LLAMA_MOE_UB_MAX","20",1);
        setenv("LLAMA_MOE_IO_THREADS",kirin_npu::isKirinX90()?"6":"8",1);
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
        c.n_ctx=2048;c.n_batch=128;c.n_ubatch=20;
        c.n_threads=c.n_threads_batch=kirin_npu::isKirinX90()?8:7;
        if(moe&&bytes(dir+"/compact")>0){
            bool fast=bytes(dir+"/fast-threads")>0;
            c.n_threads=kirin_npu::isKirinX90()?(fast?8:6):(fast?6:4);
            c.n_threads_batch=kirin_npu::isKirinX90()?(fast?8:6):(fast?6:5);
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
    std::string diskPrefixPath(const std::string&dir,const std::vector<int16_t>&refPcm)const{
        uint64_t h=14695981039346656037ULL;
        const uint32_t variant=(dialog?1u:0)|(audible?2u:0)|(brief?4u:0)|(spoken?8u:0)|(grounded?16u:0)|(concise?32u:0);
        const uint32_t quant=(moe&&moe->lut24?1u:0)|(dense.useW4?2u:0)|(moe?uint32_t(moe->budget)<<4:0);
        h=fnv1a(&variant,sizeof(variant),h);
        h=fnv1a(&quant,sizeof(quant),h);
        if(!refPcm.empty())h=fnv1a(refPcm.data(),refPcm.size()*2,h);
        char buf[32];
        snprintf(buf,sizeof(buf),"%016llx",(unsigned long long)h);
        return dir+"/o55_sys_prefix_"+buf+".bin";
    }
    bool tryLoadDiskPrefix(FILE*log,const std::string&dir,const std::vector<int16_t>&refPcm){
        struct Hdr{char magic[8];uint32_t tokens;uint32_t reserved;uint64_t bytes;uint64_t hash;};
        std::string path=diskPrefixPath(dir,refPcm);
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
        // Run a 1-token dummy pass so DenseW8 packs all 250 matrices & captures moe->head,
        // then clear KV and hot-restore the exact primed KV+GDN state from disk!
        auto savedDecode = times[1];
        eval(nullptr,1,0);
        times[1] = savedDecode;
        llama_synchronize(ctx);
        reset();
        if(llama_state_set_data(ctx,buf.data(),buf.size())!=buf.size()||
           llama_memory_seq_pos_max(llama_get_memory(ctx),0)!=int(hdr.tokens)-1){
            reset();return false;
        }
        prefix=std::move(buf);
        prefixTokens=int(hdr.tokens);
        past=prefixTokens;
        diskPrefixHit=true;
        lastPrefixMs=now()-t0;
        if(moe)moe->priming=false;
        fprintf(log,"prefix_disk_hit=%s tokens=%d bytes=%zu ms=%.1f\n",
                path.c_str(),prefixTokens,prefix.size(),lastPrefixMs);
        return true;
    }
    void saveDiskPrefix(FILE*log,const std::string&dir,const std::vector<int16_t>&refPcm){
        if(prefix.empty()||prefixTokens<=0)return;
        struct Hdr{char magic[8];uint32_t tokens;uint32_t reserved;uint64_t bytes;uint64_t hash;};
        std::string path=diskPrefixPath(dir,refPcm);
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
            fprintf(log,"prefix_disk_saved=%s tokens=%d bytes=%zu ms=%.1f\n",
                    path.c_str(),prefixTokens,prefix.size(),now()-t0);
        }else{
            unlink(tmp.c_str());
        }
    }
    void savePrefix(FILE*log){
        llama_synchronize(ctx);
        auto n=llama_state_get_size(ctx);
        if(!n||n>(192u<<20))return;
        try{prefix.resize(n);}catch(const std::bad_alloc&){return;}
        if(llama_state_get_data(ctx,prefix.data(),n)!=n){prefix.clear();return;}
        prefixTokens=past;
        fprintf(log,"prefix_bytes=%zu tokens=%d\n",n,past);
    }
    void restart(FILE*log,const F&ref){
        reset();
        if(!prefix.empty()){
            if(llama_state_set_data(ctx,prefix.data(),prefix.size())==prefix.size()&&
               llama_memory_seq_pos_max(llama_get_memory(ctx),0)==prefixTokens-1){
                past=prefixTokens;
                if(moe)moe->priming=false;
                fprintf(log,"prefix_restore=%d\n",past);
                return;
            }
            prefix.clear();
            reset();
        }
        prime(ref);
    }
    void reset(){
        llama_synchronize(ctx);
        llama_memory_clear(llama_get_memory(ctx),true);
        past=0;closing.clear();pendingOnset=false;
        if(moe){
            moe->priming=true;
            for(auto&l:moe->layers)memset(l.prior,0,sizeof(l.prior));
        }
    }
    void prime(const F&ref){
        F x;
        if(dialog)embedding(x,tokenize("<|im_start|>system\nStreaming Duplex Conversation! 你是纯语音助手。只回应主说话人，忽略背景广播。用一句极简中文口语回答。收到请求就简短确认，不复述。缺乏声音证据就说不确定，无需解释。\n<|audio_start|>"));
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
    template<class OnReply, class OnToken>
    Reply step(const F&audio,int index,bool speaking,OnReply onReply,OnToken onToken){
        Reply out;out.index=index;
        double t=now();
        F x;
        closing.push_back(248094);closing.push_back(248146);
        embedding(x,closing);
        x.insert(x.end(),audio.begin(),audio.end());
        embedding(x,{248147,248159});
        eval(x.data(),x.size()/width);
        int stop=248114;
        int id=next(true);
        auto ls=llama_get_logits_ith(ctx,-1);
        out.margin=ls[248103]-ls[248102];
        // Require 2:1 binary odds or a second positive unit to begin a
        // reply. Never gate continuation, interruption or turn completion.
        const float deferThresh=fastOnset?0.35f:0.69314718f;
        out.deferred=onset&&!speaking&&!pendingOnset&&id==248103&&out.margin<deferThresh;
        pendingOnset=out.deferred;
        if(out.deferred)id=248102;
        out.prefill=now()-t;t=now();
        if(id==248102){out.listen=true;stop=id;}
        else{
            if(!speaking)onReply();
            eval(nullptr,1,id);
            for(int i=0;i<18;i++){
                id=next(false);
                if(id==248114||id==248116){stop=id;break;}
                if(id==248104){out.interrupt=true;stop=id;break;}
                eval(nullptr,1,id,&out.hidden);
                out.ids.push_back(id);
                onToken(id,out.hidden.data()+(out.ids.size()-1)*width);
                if(id==248143){out.final=true;continue;}
                char piece[512];int n=llama_token_to_piece(vocab,id,piece,sizeof(piece),0,false);
                require(n>=0,"piece length");out.text.append(piece,n);
            }
        }
        closing={stop,248160,248095};
        out.decode=now()-t;
        return out;
    }
};
}