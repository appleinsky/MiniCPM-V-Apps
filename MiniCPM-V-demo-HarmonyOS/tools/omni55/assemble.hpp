#pragma once
#include "ascend.hpp"
#include <sys/stat.h>
#include <unistd.h>
namespace o55 {
inline long bytes(const std::string&path){
    struct stat st{};
    return stat(path.c_str(),&st)==0?st.st_size:-1;
}
// HDC app-file transfers can create files but cannot append to an existing
// sandbox file. Only the app can join the chunks. Keep them until SHA passes.
inline bool assemble(FILE*f,const std::string&dir){
    constexpr long total=21166751744L, step=32L<<20;
    const std::string final=dir+"/thinker.gguf", temp=dir+"/thinker.assembling";
    if(bytes(final)>=0){
        require(bytes(final)==total,"incomplete thinker.gguf");
        return true;
    }
    for(long i=0;i<total;i+=step)
        if(bytes(dir+"/thinker."+std::to_string(i))!=std::min(total-i,step))return false;
    fprintf(f,"assembling %ld\n",total);
    {
        File out(temp,"wb");
        std::vector<unsigned char> part(2<<20);
        for(long i=0;i<total;i+=step){
            File in(dir+"/thinker."+std::to_string(i));
            for(long j=i;j<std::min(total,i+step);j+=part.size()){
                auto n=std::min<long>(part.size(),total-j);
                in.read(part.data(),n);
                require(fwrite(part.data(),1,n,out.f)==n,"write thinker");
            }
            if(i%(1L<<30)==0)fprintf(f,"assembled=%ld\n",i);
        }
        require(!fflush(out.f)&&!fsync(fileno(out.f)),"flush thinker");
    }
    require(bytes(temp)==total&&rename(temp.c_str(),final.c_str())==0,"finish thinker");
    fprintf(f,"verify sha256 before running\n");
    return true;
}
}