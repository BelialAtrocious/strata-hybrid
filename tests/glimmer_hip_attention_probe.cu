// Opt-in, model-free q8 attention test. CPU reference reads the SAME quantized cache.
// Exercises linear/ring addressing, multiple query rows, split counts and poisoned scratch.
// --graphs also reuses captured kernels across position/query changes and repeated launches.
#include "hip/glimmer_hip_kernels.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <tuple>
#include <vector>

using namespace strata::glimmer;
namespace k = strata::glimmer::kernels;

static void check(hipError_t rc) {
    if (rc != hipSuccess) {
        std::fprintf(stderr, "HIP failure: %s\n", hipGetErrorString(rc));
        std::exit(2);
    }
}
template<class T> static T* alloc(size_t count) {
    T* p = nullptr;
    check(hipMalloc(&p, count * sizeof(T)));
    return p;
}
static int slot(int pos, int cap) { return cap > 0 ? pos % cap : pos; }

int main(int argc, char** argv) {
    if (argc > 2 || (argc == 2 && std::strcmp(argv[1], "--graphs") != 0)) {
        std::fprintf(stderr, "Usage: attention-probe [--graphs]\n");
        return 2;
    }
    const bool test_graphs = argc == 2;
    constexpr int heads = 32, kvheads = 2, width = 128, stride = 272, max_t = 16, max_splits = 64;
    constexpr int capacity = 8192;
    const float scale = 1.0f / std::sqrt(float(width));
    std::vector<int8_t> ck(capacity * stride), cv(capacity * stride);
    // Scales and quantized values are independently varied by slot/head/group.
    for (int p = 0; p < capacity; ++p) {
        for (int i = 0; i < kvheads * width; ++i) {
            ck[p*stride+i] = int8_t((p*17+i*23+(p*i)%53)%255-127);
            cv[p*stride+i] = int8_t((p*31+i*11+(p*i)%47)%255-127);
        }
        for (int g = 0; g < 8; ++g) {
            const __half ks = __float2half_rn(.004f + .001f*((p+g*3)%17));
            const __half vs = __float2half_rn(.003f + .001f*((p*3+g)%19));
            std::memcpy(ck.data()+p*stride+256+g*2, &ks, 2);
            std::memcpy(cv.data()+p*stride+256+g*2, &vs, 2);
        }
    }
    auto dequant = [](const std::vector<int8_t>& cache, int p, int h, int d) {
        const int i = h*width+d;
        __half s;
        std::memcpy(&s, cache.data()+p*stride+256+(i/32)*2, 2);
        return double(cache[p*stride+i]) * __half2float(s);
    };
    auto* dk = alloc<int8_t>(ck.size());
    auto* dv = alloc<int8_t>(cv.size());
    auto* dq = alloc<float>(max_t*heads*width);
    auto* dout = alloc<float>(max_t*heads*width);
    auto* po = alloc<float>(max_t*heads*max_splits*width);
    auto* pm = alloc<float>(max_t*heads*max_splits);
    auto* pl = alloc<float>(max_t*heads*max_splits);
    auto* dp = alloc<int>(1);
    check(hipMemcpy(dk, ck.data(), ck.size(), hipMemcpyHostToDevice));
    check(hipMemcpy(dv, cv.data(), cv.size(), hipMemcpyHostToDevice));
    hipStream_t stream = nullptr;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    // Same graph exec is replayed with changing device positions/query contents, like the engine.
    std::map<std::tuple<int, int, int>, hipGraphExec_t> graphs;
    int tests = 0, failures = 0;
    double worst = 0;
    // SWA 2048 with 4096 ring matches the model's compact-ring headroom arrangement.
    for (int sw : {0, 2048, 4096}) {
        const int cap = sw == 0 ? 0 : sw == 2048 ? 4096 : 4352;
        for (int pos : {15, 2047, 2048, 4095, 4096, 4471}) {
            for (int t : {1, 2, 4, 8, 16}) {
                const size_t count = size_t(t)*heads*width;
                std::vector<float> q(count), got(count);
                std::vector<double> reference(count);
                for (size_t i = 0; i < count; ++i)
                    q[i] = float(std::sin(double(i*13+pos)*.071) * (pos == 4471 ? 5.0 : .7));
                check(hipMemcpy(dq, q.data(), count*sizeof(float), hipMemcpyHostToDevice));
                check(hipMemcpy(dp, &pos, sizeof(pos), hipMemcpyHostToDevice));
                for (int r = 0; r < t; ++r) {
                    const int end = pos+r+1, begin = sw > 0 ? std::max(0, end-sw) : 0;
                    for (int h = 0; h < heads; ++h) {
                        const int kh = h/16;
                        std::vector<double> scores(end-begin);
                        double mx = -INFINITY, denom = 0;
                        for (int p = begin; p < end; ++p) {
                            double dot = 0;
                            for (int d = 0; d < width; ++d)
                                dot += double(q[(r*heads+h)*width+d])*dequant(ck, slot(p,cap), kh, d);
                            scores[p-begin] = dot*scale;
                            mx = std::max(mx, scores[p-begin]);
                        }
                        for (auto& s : scores) { s = std::exp(s-mx); denom += s; }
                        for (int p = begin; p < end; ++p)
                            for (int d = 0; d < width; ++d)
                                reference[(r*heads+h)*width+d] += scores[p-begin]*dequant(cv,slot(p,cap),kh,d)/denom;
                    }
                }
                for (int splits : {0, 1, 8, 32, 64}) {
                    auto launch = [&]() {
                        if (splits == 0) {
                            k::k_gqa_attention_q8_w<<<dim3(heads,t),256,0,stream>>>(
                                dq,dk,dv,dout,dp,heads,kvheads,width,sw,cap,true,scale);
                        } else {
                            k::k_gqa_attention_q8_split_s1<2,false><<<dim3(kvheads,(t+1)/2,splits),256,0,stream>>>(
                                dq,dk,dv,po,pm,pl,dp,t,heads,kvheads,width,sw,cap,true,scale,splits);
                            k::launch_gqa_split_reduce(po,pm,pl,dout,t,heads,width,splits,splits,stream);
                        }
                        check(hipGetLastError());
                    };
                    for (int mode = 0; mode < (test_graphs ? 3 : 1); ++mode) {
                        check(hipMemsetAsync(dout,0xff,count*sizeof(float),stream));
                        if (splits > 0) {
                            check(hipMemsetAsync(po,0xff,size_t(t)*heads*splits*width*sizeof(float),stream));
                            check(hipMemsetAsync(pm,0xff,size_t(t)*heads*splits*sizeof(float),stream));
                            check(hipMemsetAsync(pl,0xff,size_t(t)*heads*splits*sizeof(float),stream));
                        }
                        if (mode == 0) launch();
                        else {
                            auto& exec = graphs[std::make_tuple(sw,t,splits)];
                            if (!exec) {
                                // Finish poisoning before capture; only the actual attention work is captured.
                                check(hipStreamSynchronize(stream));
                                hipGraph_t graph = nullptr;
                                check(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));
                                launch();
                                check(hipStreamEndCapture(stream,&graph));
                                check(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));
                                check(hipGraphDestroy(graph));
                            }
                            check(hipGraphLaunch(exec,stream));
                        }
                        check(hipStreamSynchronize(stream));
                        check(hipMemcpy(got.data(),dout,count*sizeof(float),hipMemcpyDeviceToHost));
                        double err = 0, norm = 0, max_abs = 0;
                        bool finite = true;
                        for (size_t i = 0; i < count; ++i) {
                            finite = finite && std::isfinite(got[i]);
                            const double delta = double(got[i])-reference[i];
                            err += delta*delta; norm += reference[i]*reference[i];
                            max_abs = std::max(max_abs,std::abs(delta));
                        }
                        const double rmse = std::sqrt(err/std::max(norm,1e-30));
                        worst = std::max(worst,rmse);
                        const bool pass = finite && rmse < 3e-4 && max_abs < 3e-4;
                        ++tests; if (!pass) ++failures;
                        std::printf("sw=%d cap=%d pos=%d T=%d splits=%d mode=%d rel_rmse=%.8g max_abs=%.8g %s\n",
                                    sw,cap,pos,t,splits,mode,rmse,max_abs,pass?"PASS":"FAIL");
                        std::fflush(stdout);
                    }
                }
            }
        }
    }
    for (const auto& entry : graphs) check(hipGraphExecDestroy(entry.second));
    check(hipStreamDestroy(stream));
    for (void* p : {static_cast<void*>(dk),static_cast<void*>(dv),static_cast<void*>(dq),
                   static_cast<void*>(dout),static_cast<void*>(po),static_cast<void*>(pm),
                   static_cast<void*>(pl),static_cast<void*>(dp)}) check(hipFree(p));
    std::printf("Attention checks=%d failures=%d worst_relative_rmse=%.8g\n",tests,failures,worst);
    return failures ? 1 : 0;
}
