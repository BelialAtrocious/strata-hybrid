// Opt-in HIP 7.2 numerical diagnostic. Links the pinned native Glimmer quant object.
// Reads a small sample of each weight type; never writes the supplied GGUF.
#ifdef PROBE_PROMPT_INT8
#define STRATA_USE_HIP 1
#include "hip/glimmer_rdna2_i8.cuh"
#endif
#include "hip/glimmer_hip_quant.cuh"
#include "glimmer_gguf.hpp"
#include "glimmer_host_dequant.hpp"
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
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
#ifndef PROBE_PROMPT_INT8
// Exercise mixed gate/up kernels with the actual layer widths, including a
// partial final workgroup. Replay a captured graph with two different inputs.
struct SampleRows {
    int qt;
    size_t row_bytes;
    std::vector<uint8_t> raw;
    std::vector<float> reference;
};
static void mixed_graphs(const SampleRows& gate,const SampleRows& up,int K,int N,int T,
                         const std::vector<uint8_t>& activations) {
    constexpr int rows=32;
    const size_t input_bytes=size_t(K/32)*36;
    Device wg(gate.row_bytes*N),wu(up.row_bytes*N),dx(T*input_bytes),dy((T*N+8)*sizeof(float));
    auto upload=[&](const SampleRows& src,Device& dst){
        std::vector<uint8_t> raw(src.row_bytes*N);
        for(int i=0;i<N;++i)std::memcpy(raw.data()+i*src.row_bytes,src.raw.data()+(i%rows)*src.row_bytes,src.row_bytes);
        check(hipMemcpy(dst.ptr,raw.data(),raw.size(),hipMemcpyHostToDevice));
    };
    upload(gate,wg);upload(up,wu);
    hipStream_t stream=nullptr;
    check(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
    auto run=[&](){
        if(!glimmer_gemv_ffn_swiglu_q8_1(gate.qt,wg.ptr,up.qt,wu.ptr,dx.ptr,dy.as<float>(),K,N,T,stream))
            throw std::runtime_error("Mixed GEMV failed");
    };
    check(hipMemcpy(dx.ptr,activations.data(),T*input_bytes,hipMemcpyHostToDevice));
    run();check(hipStreamSynchronize(stream));
    hipGraph_t graph=nullptr;
    hipGraphExec_t exec=nullptr;
    check(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));
    run();check(hipStreamEndCapture(stream,&graph));
    check(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    for(int t:{1,0}){
        std::vector<float> got(T*N+8,1234.5f),expected(T*N);
        check(hipMemcpy(dx.ptr,activations.data()+t*input_bytes,T*input_bytes,hipMemcpyHostToDevice));
        check(hipMemcpy(dy.ptr,got.data(),got.size()*sizeof(float),hipMemcpyHostToDevice));
        check(hipGraphLaunch(exec,stream));check(hipStreamSynchronize(stream));
        check(hipMemcpy(got.data(),dy.ptr,got.size()*sizeof(float),hipMemcpyDeviceToHost));
        for(int i=T*N;i<T*N+8;++i)if(got[i]!=1234.5f)throw std::runtime_error("SwiGLU tail overwritten");
        got.resize(T*N);
        for(int i=0;i<T*N;++i){
            const int idx=(t+i/N)*rows+(i%N)%rows;
            const double g=gate.reference[idx];
            expected[i]=static_cast<float>(g/(1.0+std::exp(-g))*up.reference[idx]);
        }
        const double error=relative_rmse(got,expected);
        std::printf("gate=%d up=%d K=%d N=%d T=%d replay=%d rel_rmse=%.8g %s\n",gate.qt,up.qt,K,N,T,t,error,error<.0001?"PASS":"FAIL");
        if(!(error<.0001))throw std::runtime_error("Mixed graph output mismatch");
    }
    check(hipGraphExecDestroy(exec));check(hipGraphDestroy(graph));check(hipStreamDestroy(stream));
}
#endif
int main(int argc,char** argv) {
    const bool benchmark=argc==3 && std::string(argv[2])=="--benchmark";
    bool mixed=false;
#ifndef PROBE_PROMPT_INT8
    mixed=argc==3 && std::string(argv[2])=="--mixed-graphs";
    std::map<int,std::vector<SampleRows>> samples;
    int pairs=0;
#endif
    if (argc<2 || argc>3 || (argc==3 && !benchmark && !mixed)) {
        std::fprintf(stderr,"Usage: glimmer_hip_quant_probe MODEL.gguf [--benchmark|--mixed-graphs]\n");return 2;
    }
    try {
        hipDeviceProp_t device{};check(hipGetDeviceProperties(&device,0));
        std::printf("Device: %s (%s)\n",device.name,device.gcnArchName);std::fflush(stdout);
        { Device health(4096);check(hipMemset(health.ptr,0,4096));check(hipDeviceSynchronize()); }
        std::printf("HIP allocation/memset/sync health PASS\n");std::fflush(stdout);
        if(std::string(argv[1])=="--health-only")return 0;
        auto reader=GgufReader::open(argv[1]);
#ifdef PROBE_PROMPT_INT8
        const int Tmax=1536;
        const int batches[]={17,31,32,64,65,116,512,1536}, repacks[]={0};
        std::set<int> q4_inputs;
#else
        const int Tmax=15;
        const int widths[]={32,512,1024,2048,8192}, batches[]={1,2,4,15}, repacks[]={0,1};
#endif
        std::set<int> seen;int failed=0;
        for (const auto& tensor:reader.shard(0).tensors()) {
            const int qt=tensor.qtype;
            if (tensor.dims.size()!=2 || qt==0 || qt==1 || qt==30) continue;
            const int K=int(tensor.dims[0]), rows=std::min<int>(32,int(tensor.dims[1]));
            if (rows!=32 || K%256) continue;
#ifdef PROBE_PROMPT_INT8
            if(!rdna2::prompt::supported(qt,K,64))continue;
            if(qt==12 ? !q4_inputs.insert(K).second : seen.count(qt)!=0)continue;
            std::vector<int> widths={64,256};
            if(qt==12){
                widths.insert(widths.end(),{128,192});
                const int actual=int(tensor.dims[1]);
                if(actual>256 && actual<=8192 && actual%64==0)widths.push_back(actual);
            }
#else
            if(!mixed && seen.count(qt))continue;
            if(mixed){
                if(qt!=8 && qt!=10 && qt!=11 && qt!=12 && qt!=16 && qt!=17 && qt!=18 && qt!=19 &&
                   qt!=21 && qt!=22 && qt!=23 && qt!=29 && qt!=42)continue;
                const auto& group=samples[K];
                if(std::any_of(group.begin(),group.end(),[&](const SampleRows& a){return a.qt==qt;}))continue;
            }
#endif
            seen.insert(qt);
            std::printf("Testing %s qt=%d K=%d\n",tensor.name.c_str(),qt,K);std::fflush(stdout);
            const size_t rb=qtype_row_bytes(qt,K);
            std::vector<uint8_t> raw(rb*rows);
            reader.read_tensor_slice(0,tensor,0,raw.data(),raw.size());
            std::vector<float> weights(size_t(rows)*K);
            for(int n=0;n<rows;++n) if(!dequant_row(qt,raw.data()+n*rb,weights.data()+size_t(n)*K,K))
                throw std::runtime_error("Host dequant unsupported");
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
#ifndef PROBE_PROMPT_INT8
            if(mixed){
                SampleRows current{qt,rb,std::move(raw),std::move(reference)};
                for(int T:{1,2})for(int N:{256,512,1031,K==6656?19968:6656}){
                    mixed_graphs(current,current,K,N,T,q);
                    ++pairs;
                    for(const auto& prev:samples[K]){
                        mixed_graphs(prev,current,K,N,T,q);
                        mixed_graphs(current,prev,K,N,T,q);
                        pairs+=2;
                    }
                }
                samples[K].push_back(std::move(current));
                continue;
            }
#endif
            for(int N:widths){
                std::vector<uint8_t> tiled(rb*N);
                for(int n=0;n<N;++n)std::memcpy(tiled.data()+n*rb,raw.data()+(n%rows)*rb,rb);
                Device dw(tiled.size()),dy(size_t(Tmax)*N*4),dh(size_t(rows)*K*2);
                check(hipMemcpy(dw.ptr,tiled.data(),tiled.size(),hipMemcpyHostToDevice));
                for(int repack:repacks){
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
                    for(int T:batches){
#ifdef PROBE_PROMPT_INT8
                        check(hipMemset(dy.ptr,0xff,size_t(T)*N*sizeof(float)));
                        rdna2::prompt::launch(test_qt,test_w,dq.ptr,dy.as<float>(),K,N,T,nullptr);
                        check(hipGetLastError());
#else
                        if(!glimmer_gemv_q8_1(test_qt,test_w,dq.ptr,dy.as<float>(),K,N,T,nullptr))throw std::runtime_error("GEMV failed");
#endif
                        std::vector<float> got(size_t(T)*N),expected(got.size());
                        check(hipMemcpy(got.data(),dy.ptr,got.size()*4,hipMemcpyDeviceToHost));
                        for(int t=0;t<T;++t)for(int n=0;n<N;++n)expected[size_t(t)*N+n]=reference[size_t(t)*rows+n%rows];
                        const double error=relative_rmse(got,expected);
                        std::printf("qt=%d repack=%d K=%d N=%d T=%d gemv rel_rmse=%.7f %s\n",qt,repack,K,N,T,error,error<.005?"PASS":"FAIL");
                        if(!(error<.005)){
                            ++failed;
                            size_t invalid=0,first=got.size(),worst=0;
                            for(size_t i=0;i<got.size();++i){
                                if(!std::isfinite(got[i])){if(!invalid)first=i;++invalid;}
                                else if(std::abs(got[i]-expected[i])>std::abs(got[worst]-expected[worst]))worst=i;
                            }
                            const size_t i=invalid?first:worst;
                            uint32_t bits=0;std::memcpy(&bits,&got[i],sizeof(bits));
                            std::fprintf(stderr,"Invalid outputs=%zu example t=%zu n=%zu got=%.8g (0x%08x) expected=%.8g\n",
                                         invalid,i/N,i%N,got[i],bits,expected[i]);
                        }
#ifdef PROBE_PROMPT_INT8
                        // In an earlier build, a long, narrow Q4_K projection
                        // could differ between launches, even after a stream sync.
                        if(qt==12 && T==Tmax && error<.005){
                            hipStream_t stream=nullptr;
                            check(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
                            std::vector<float> replay(got.size());
                            const size_t bytes=replay.size()*sizeof(float);
                            for(int run=0;run<4;++run){
                                check(hipMemsetAsync(dy.ptr,run%2 ? 0x55 : 0xff,bytes,stream));
                                rdna2::prompt::launch(qt,test_w,dq.ptr,dy.as<float>(),K,N,T,stream);
                                check(hipGetLastError());check(hipStreamSynchronize(stream));
                                check(hipMemcpy(replay.data(),dy.ptr,bytes,hipMemcpyDeviceToHost));
                                if(std::memcmp(got.data(),replay.data(),bytes)!=0)
                                    throw std::runtime_error("Q4_K prompt projection changed on repeat");
                            }
                            check(hipStreamDestroy(stream));
                            std::printf("Q4_K K=%d N=%d T=%d repeats=4 exact PASS\n",K,N,T);
                        }
#endif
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
#ifndef PROBE_PROMPT_INT8
        if(mixed){
            std::printf("Mixed graph cases=%d replays=%d\n",pairs,pairs*2);
            if(!pairs)return 1;
        }
#endif
        std::printf("Weight types tested=%zu failed=%d\n",seen.size(),failed);
        return failed||seen.empty()?1:0;
    }catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 2;}
}
