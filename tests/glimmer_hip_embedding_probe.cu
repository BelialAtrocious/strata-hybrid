// Check every BF16 bit through the actual device decoder, then compare the
// gathered, normalized rows with the previous short and long input paths.
#include "hip/glimmer_hip_embed.cuh"
#include "hip/glimmer_hip_kernels.cuh"
#include "glimmer_gguf.hpp"
#include <cmath>
#include <stdexcept>

using namespace strata::glimmer;
static void check(hipError_t status) {
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
struct Buffer {
    uint8_t* ptr = nullptr;
    explicit Buffer(size_t bytes) { check(hipMalloc(&ptr, bytes)); }
    ~Buffer() { (void)hipFree(ptr); }
    template<class T> T* as() { return reinterpret_cast<T*>(ptr); }
};
__global__ void decode(const uint32_t* index, size_t words, size_t start, size_t count, uint16_t* dest) {
    const unsigned g = blockIdx.x * 64 + threadIdx.x;
    if (g < count) embed::unpack<false>(index, index + words, start + g, g, dest);
}
static size_t verify(const uint8_t* src, size_t bytes, int width, int vocab) {
    std::vector<uint32_t> index;
    size_t used = embed::layout(src, bytes, index);
    if (!used || index.size() != bytes/512+1) throw std::runtime_error("Bad index size");
    Buffer device(used), decoded(8 << 20);
    std::vector<uint8_t> temp(8 << 20);
    size_t pos = index.size()*4, raw = 0;
    check(hipMemcpy(device.ptr, index.data(), pos, hipMemcpyHostToDevice));
    for (size_t i = 0; i+1 < index.size();) {
        const size_t first = i, last = std::min(i + temp.size()/512, index.size()-1);
        size_t n = 0;
        for (; i < last; ++i) {
            n += embed::pack(src + 512*i, temp.data()+n, index[i]);
            if (index[i] & embed::kRaw) ++raw;
            if (n + pos != 4*(index.size()+size_t(index[i+1] & ~embed::kRaw))) throw std::runtime_error("Bad index entry");
        }
        if (n + pos > used) throw std::runtime_error("Index overrun");
        check(hipMemcpy(device.ptr + pos, temp.data(), n, hipMemcpyHostToDevice));
        pos += n;
        decode<<<unsigned(i-first+63)/64,64>>>(device.as<uint32_t>(), index.size(), first, i-first, decoded.as<uint16_t>());
        check(hipGetLastError());
        check(hipMemcpy(temp.data(), decoded.ptr, (i-first)*512, hipMemcpyDeviceToHost));
        if (std::memcmp(temp.data(), src+first*512, (i-first)*512)) throw std::runtime_error("BF16 decoding mismatch");
    }
    if (used != pos) throw std::runtime_error("Index underrun");
    std::printf("PASS exact BF16 values=%zu groups=%zu raw=%zu original=%zu packed=%zu\n", bytes/2, index.size()-1, raw, bytes, used);
    if (!width) return used;
    constexpr float eps = 1.e-5f;
    hipStream_t stream = nullptr;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    for (int t : {1,2,17,64,65,512,1536}) {
        std::vector<int32_t> ids(t);
        std::vector<float> host(size_t(t)*width), got(host.size());
        Buffer did(t*4), result(host.size()*4), ref(host.size()*4), plain(host.size()*2);
        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        if (t<=64) embed::gather<false><<<t,512,0,stream>>>(device.as<uint32_t>(),did.as<int32_t>(),result.as<float>(),width,vocab,eps);
        else embed::gather<true><<<t,512,0,stream>>>(device.as<uint32_t>(),did.as<int32_t>(),result.as<float>(),width,vocab,eps);
        check(hipStreamEndCapture(stream,&graph));
        check(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));
        for (int r : {0,1,2}) {
            std::vector<uint16_t> bf(host.size());
            std::vector<int32_t> local(t);
            for (int j=0;j<t;++j) {
                int id=(j*32771+r*17)%vocab;
                if (j==t-1) id=r==0 ? 0 : r==1 ? vocab-1 : -1;
                else if (j==t-2 && r==2) id=vocab;
                ids[j]=id;
                local[j]=j;
                if (id < 0 || id >= vocab) continue;
                std::memcpy(bf.data()+size_t(j)*width,src+size_t(id)*width*2,width*2);
            }
            check(hipMemcpy(did.ptr,ids.data(),t*4,hipMemcpyHostToDevice));
            check(hipGraphLaunch(exec,stream));
            check(hipStreamSynchronize(stream));
            check(hipMemcpy(got.data(),result.ptr,host.size()*4,hipMemcpyDeviceToHost));
            if (t<=64) {
                check(hipMemcpy(did.ptr,local.data(),t*4,hipMemcpyHostToDevice));
                check(hipMemcpy(plain.ptr,bf.data(),bf.size()*2,hipMemcpyHostToDevice));
                kernels::launch_gather_embed_f32(plain.ptr,30,did.as<int32_t>(),ref.as<float>(),t,width,t,stream,true,eps);
                check(hipStreamSynchronize(stream));
                check(hipMemcpy(host.data(),ref.ptr,host.size()*4,hipMemcpyDeviceToHost));
            } else {
                for (int j=0;j<t;++j) {
                    double sum=0;
                    const size_t begin=size_t(j)*width;
                    for (size_t i=begin;i<begin+width;++i) {
                        uint32_t bits=uint32_t(bf[i])<<16;
                        std::memcpy(&host[i],&bits,4);
                        sum+=double(host[i])*host[i];
                    }
                    const float inv=1.f/std::sqrt(float(sum/width)+eps);
                    for (size_t i=begin;i<begin+width;++i) host[i]*=inv;
                }
            }
            size_t diff=0;
            double mx=0;
            for(size_t i=0;i<host.size();++i) if(got[i]!=host[i] || !std::isfinite(got[i])) {
                ++diff;mx=std::max(mx,std::abs(double(host[i])-got[i]));
            }
            std::printf("%s T=%d replay=%d normalized values=%zu mismatches=%zu max_abs=%.9g\n",diff?"FAIL":"PASS",t,r,host.size(),diff,mx);
            if(diff)throw std::runtime_error("Embedding normalization changed");
        }
        check(hipGraphExecDestroy(exec));check(hipGraphDestroy(graph));
    }
    check(hipStreamDestroy(stream));
    return used;
}
int main(int argc,char**argv) {
    if(argc!=2)return 2;
    try {
        std::vector<uint16_t> all(65536);
        for (size_t i=0;i<all.size();++i)all[i]=uint16_t(i);
        verify(reinterpret_cast<const uint8_t*>(all.data()),all.size()*2,0,0);
        // Exercise every possible escape value in a compressible block, as
        // well as consecutive boundaries and the final short block of a grid.
        std::vector<uint16_t> mixed(257*256, uint16_t(121u << 7));
        for (unsigned i=0;i<=256;++i) for (unsigned j=0;j<64;++j)
            mixed[256*i+3*j]=uint16_t((i<<7) | j | ((j&1)<<15));
        verify(reinterpret_cast<const uint8_t*>(mixed.data()),mixed.size()*2,0,0);
        auto reader=GgufReader::open(argv[1]);
        const GgufTensorInfo* ti=nullptr;
        auto src=reader.tensor_data_ptr("token_embd.weight",&ti);
        if(!src || !ti || ti->qtype!=30 || ti->dims.size()!=2 || !ti->dims[0] || ti->dims[0]>8192 ||
           ti->dims[0]%256 || ti->dims[1]<2 || ti->dims[1]>1048576)throw std::runtime_error("Requires BF16 embeddings, H <= 8192 divisible by 256");
        size_t free=0,total=0;check(hipMemGetInfo(&free,&total));
        const size_t n=ti->dims[0]*ti->dims[1]*2;
        if(free<n+n/128+(3ull<<30))throw std::runtime_error("Not enough free GPU memory for test");
        verify(src,n,int(ti->dims[0]),int(ti->dims[1]));
        return 0;
    } catch(const std::exception& e) { std::fprintf(stderr,"FAIL: %s\n",e.what());return 1; }
}
