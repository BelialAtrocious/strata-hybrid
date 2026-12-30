// Opt-in HIP 7.2 numerical diagnostic. Links the pinned native Glimmer quant object.
// Reads a small sample of each weight type; never writes the supplied GGUF.
#include "hip/glimmer_hip_quant.cuh"
#include "glimmer_gguf.hpp"
#include "glimmer_host_dequant.hpp"
#include <cmath>
#include <chrono>
#include <cstdio>
#include <set>
#include <stdexcept>
#include <vector>

using namespace strata::glimmer;
static void check(hipError_t rc) {
    if (rc != hipSuccess) throw std::runtime_error(hipGetErrorString(rc));
}
struct Device {
    void* ptr = nullptr;
    explicit Device(size_t bytes) { check(hipMalloc(&ptr, bytes)); }
    ~Device() { if (ptr) (void)hipFree(ptr); }
    template<class T> T* as() { return static_cast<T*>(ptr); }
};
static double relative_rmse(const std::vector<float>& got, const std::vector<float>& expected) {
    double err=0, norm=0;
    for (size_t i=0;i<got.size();++i) {
        if (!std::isfinite(got[i])) return INFINITY;
        const double delta=got[i]-expected[i];err+=delta*delta;norm+=double(expected[i])*expected[i];
    }
    return std::sqrt(err/std::max(norm,1e-30));
}
int main(int argc,char** argv) {
    if (argc<2 || argc>3 || (argc==3 && std::string(argv[2])!="--benchmark")) {
        std::fprintf(stderr,"Usage: glimmer_hip_quant_probe MODEL.gguf [--benchmark]\n");return 2;
    }
    const bool benchmark=argc==3;
    try {
        hipDeviceProp_t device{};check(hipGetDeviceProperties(&device,0));
        std::printf("Device: %s (%s)\n",device.name,device.gcnArchName);std::fflush(stdout);
        { Device health(4096);check(hipMemset(health.ptr,0,4096));check(hipDeviceSynchronize()); }
        std::printf("HIP allocation/memset/sync health PASS\n");std::fflush(stdout);
        if(std::string(argv[1])=="--health-only")return 0;
        auto reader=GgufReader::open(argv[1]);
        std::set<int> seen;int failed=0;
        for (const auto& tensor:reader.shard(0).tensors()) {
            const int qt=tensor.qtype;
            if (tensor.dims.size()!=2 || qt==0 || qt==1 || qt==30 || seen.count(qt)) continue;
            const int K=int(tensor.dims[0]), rows=std::min<int>(32,int(tensor.dims[1]));
            if (rows!=32 || K%256) continue;
            seen.insert(qt);
            std::printf("Testing %s qt=%d K=%d\n",tensor.name.c_str(),qt,K);std::fflush(stdout);
            const size_t rb=qtype_row_bytes(qt,K);
            std::vector<uint8_t> raw(rb*rows);
            reader.read_tensor_slice(0,tensor,0,raw.data(),raw.size());
            std::vector<float> weights(size_t(rows)*K);
            for(int n=0;n<rows;++n) if(!dequant_row(qt,raw.data()+n*rb,weights.data()+size_t(n)*K,K))
                throw std::runtime_error("Host dequant unsupported");
            const int Tmax=15;
            std::vector<float> x(size_t(Tmax)*K);
            for(size_t i=0;i<x.size();++i)x[i]=float(std::sin(double(i)*.17)+.5*std::cos(double(i)*.013));
            Device dx(x.size()*4),dq(size_t(Tmax)*(K/32)*36);
            check(hipMemcpy(dx.ptr,x.data(),x.size()*4,hipMemcpyHostToDevice));
            check(hipDeviceSynchronize());
            glimmer_quantize_q8_1(dx.as<float>(),dq.ptr,K,Tmax,nullptr);
            check(hipGetLastError());check(hipDeviceSynchronize());
            std::vector<uint8_t> q(size_t(Tmax)*(K/32)*36);
            check(hipMemcpy(q.data(),dq.ptr,q.size(),hipMemcpyDeviceToHost));
            for(int t=0;t<Tmax;++t)for(int k=0;k<K;++k){
                const uint8_t* b=q.data()+(size_t(t)*(K/32)+k/32)*36;
                x[size_t(t)*K+k]=fp16_bits_to_f32(rd_u16_le(b))*static_cast<int8_t>(b[4+k%32]);
            }
            std::vector<float> reference(size_t(Tmax)*rows);
            for(int t=0;t<Tmax;++t)for(int n=0;n<rows;++n){
                double sum=0;for(int k=0;k<K;++k)sum+=double(x[size_t(t)*K+k])*weights[size_t(n)*K+k];
                reference[size_t(t)*rows+n]=float(sum);
            }
            if(qt==12) {
                // Q4_K's affine offset uses Q8_1's stored FP16 sum of the
                // original activations, not sum(d_fp16 * qs). Account for
                // that specified dot-product contract without relaxing the
                // numerical tolerance or changing the host weight dequant.
                const auto dequant_reference=reference;
                for(int t=0;t<Tmax;++t)for(int n=0;n<rows;++n) {
                    double correction=0;
                    for(int b=0;b<K/32;++b) {
                        const uint8_t* w=raw.data()+n*rb+(b/8)*144;
                        uint8_t scale=0,minimum=0;
                        decode_k4_scale_min(b%8,w+4,scale,minimum);
                        double reconstructed_sum=0;
                        for(int k=0;k<32;++k)reconstructed_sum+=x[size_t(t)*K+b*32+k];
                        const uint8_t* qb=q.data()+(size_t(t)*(K/32)+b)*36;
                        const float stored_sum=fp16_bits_to_f32(rd_u16_le(qb+2));
                        correction-=double(fp16_bits_to_f32(rd_u16_le(w+2)))*minimum*(stored_sum-reconstructed_sum);
                    }
                    reference[size_t(t)*rows+n]+=float(correction);
                }
                std::printf("Q4_K stored-sum reference adjustment rel_rmse=%.7f\n",relative_rmse(reference,dequant_reference));
            }
            for(int N:{32,512,1024,2048,8192}){
                std::vector<uint8_t> tiled(rb*N);
                for(int n=0;n<N;++n)std::memcpy(tiled.data()+n*rb,raw.data()+(n%rows)*rb,rb);
                Device dw(tiled.size()),dy(size_t(Tmax)*N*4),dh(size_t(rows)*K*2);
                check(hipMemcpy(dw.ptr,tiled.data(),tiled.size(),hipMemcpyHostToDevice));
                for(int repack:{0,1}){
                    const int rqt=glimmer_repack_target_qtype(qt);
                    if(repack && !rqt)continue;
                    Device dr(repack?glimmer_repack_row_bytes(rqt,K)*N:1);
                    if(repack && !glimmer_repack_iq_gpu(qt,dw.ptr,rqt,dr.ptr,K,N,nullptr))throw std::runtime_error("Repack failed");
                    const int test_qt=repack?rqt:qt;void* test_w=repack?dr.ptr:dw.ptr;
                    if(N==32){
                        if(!glimmer_dequant_tile_fp16(test_qt,test_w,dh.as<__half>(),0,rows,K,nullptr))throw std::runtime_error("Tile dequant failed");
                        std::vector<uint16_t> halfs(size_t(rows)*K);std::vector<float> got(halfs.size());
                        check(hipMemcpy(halfs.data(),dh.ptr,halfs.size()*2,hipMemcpyDeviceToHost));
                        for(size_t i=0;i<got.size();++i)got[i]=fp16_bits_to_f32(halfs[i]);
                        const double error=relative_rmse(got,weights);
                        std::printf("qt=%d repack=%d tile rel_rmse=%.7f %s\n",qt,repack,error,error<.001?"PASS":"FAIL");
                        if(!(error<.001))++failed;
                    }
                    for(int T:{1,2,4,15}){
                        if(!glimmer_gemv_q8_1(test_qt,test_w,dq.ptr,dy.as<float>(),K,N,T,nullptr))throw std::runtime_error("GEMV failed");
                        std::vector<float> got(size_t(T)*N),expected(got.size());
                        check(hipMemcpy(got.data(),dy.ptr,got.size()*4,hipMemcpyDeviceToHost));
                        for(int t=0;t<T;++t)for(int n=0;n<N;++n)expected[size_t(t)*N+n]=reference[size_t(t)*rows+n%rows];
                        const double error=relative_rmse(got,expected);
                        std::printf("qt=%d repack=%d K=%d N=%d T=%d gemv rel_rmse=%.7f %s\n",qt,repack,K,N,T,error,error<.005?"PASS":"FAIL");
                        if(!(error<.005))++failed;
                        if(T==1 && !repack && (N==32 || N==2048)) {
                            for(int n=0;n<4;++n)std::printf("  row=%d got=%.8g expected=%.8g\n",n,got[n],expected[n]);
                        }
                        if(benchmark && N==8192 && T==1 && error<.005) {
                            hipEvent_t begin,end;check(hipEventCreate(&begin));check(hipEventCreate(&end));
                            check(hipEventRecord(begin));
                            constexpr int rounds=64;
                            const auto wall_begin=std::chrono::steady_clock::now();
                            for(int i=0;i<rounds;++i)
                                if(!glimmer_gemv_q8_1(test_qt,test_w,dq.ptr,dy.as<float>(),K,N,T,nullptr))throw std::runtime_error("Timed GEMV failed");
                            check(hipEventRecord(end));check(hipEventSynchronize(end));
                            const double wall_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-wall_begin).count()/rounds;
                            float ms=0;check(hipEventElapsedTime(&ms,begin,end));
                            check(hipEventDestroy(begin));check(hipEventDestroy(end));
                            const bool event_valid=std::isfinite(ms) && ms>=0;
                            std::printf("qt=%d repack=%d K=%d N=%d T=%d event_ms=%.6f event_valid=%d synchronized_wall_ms=%.6f rounds=%d\n",qt,repack,K,N,T,ms/rounds,int(event_valid),wall_ms,rounds);
                        }
                    }
                }
            }
            std::fflush(stdout);
        }
        std::printf("Weight types tested=%zu failed=%d\n",seen.size(),failed);
        return failed?1:0;
    }catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 2;}
}
