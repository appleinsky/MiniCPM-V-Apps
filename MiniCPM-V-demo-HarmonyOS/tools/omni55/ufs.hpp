#pragma once
#include <fcntl.h>
#include <sys/uio.h>
#include <cerrno>
#include <unistd.h>
#include <sys/stat.h>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <ctime>
#include <cstdint>
// Only force-included in llama-moe-slot.cpp. The expert IDs are gathered
// from many non-adjacent regions. Avoid kernel sequential readahead for
// this fd, without changing reads of vocabulary, dense weights or audio.
namespace o55 {
inline std::atomic<uint64_t> requested{0},reads{0},slow{0};
inline std::atomic<uint64_t> directBytes{0};
inline std::atomic<int> directFd{-1};
struct Scratch{
    void*data=nullptr;
    int checked=-1;
    bool same=false;
    ~Scratch(){free(data);}
    ssize_t direct(int fd,const iovec*vec,int n,off_t pos){
        int handle=directFd.load(std::memory_order_relaxed);
        if(handle<0||pos<0||n<=0)return -1;
        if(checked!=fd){
            struct stat a{},b{};
            same=!fstat(fd,&a)&&!fstat(handle,&b)&&a.st_dev==b.st_dev&&a.st_ino==b.st_ino;
            checked=fd;
        }
        if(!same)return -1;
        size_t head=size_t(pos)%4096;
        size_t bytes=0;
        constexpr size_t limit=4u<<20;
        for(int i=0;i<n;i++){
            if(vec[i].iov_len>limit-bytes)return -1;
            bytes+=vec[i].iov_len;
        }
        if(!bytes||bytes+head>limit)return -1;
        const auto aligned=(head+bytes+4095)&~size_t(4095);
        if(!data&&posix_memalign(&data,4096,limit)!=0)return -1;
        ssize_t got=::pread(handle,data,aligned,pos-off_t(head));
        if(got<ssize_t(head+bytes))return -1;
        for(int i=0;i<n;i++){
            memcpy(vec[i].iov_base,(char*)data+head,vec[i].iov_len);
            head+=vec[i].iov_len;
        }
        directBytes.fetch_add(bytes,std::memory_order_relaxed);
        return bytes;
    }
};
inline ssize_t expert_read(int fd,const iovec*vec,int n,off_t pos){
    thread_local int last=-1;
    if(last!=fd){
        posix_fadvise(fd,0,0,POSIX_FADV_RANDOM);
        last=fd;
    }
    timespec a{},b{};
    clock_gettime(CLOCK_MONOTONIC,&a);
    thread_local Scratch scratch;
    ssize_t got=scratch.direct(fd,vec,n,pos);
    if(got<0)got=::preadv(fd,vec,n,pos);
    const int err=errno;
    clock_gettime(CLOCK_MONOTONIC,&b);
    if(got>0)requested.fetch_add(got,std::memory_order_relaxed);
    reads.fetch_add(1,std::memory_order_relaxed);
    if((b.tv_sec-a.tv_sec)*1000000000LL+b.tv_nsec-a.tv_nsec>=10000000LL)
        slow.fetch_add(1,std::memory_order_relaxed);
    errno=err;
    return got;
}
}
#ifdef O55_EXPERT_FILE
#define preadv o55::expert_read
#endif