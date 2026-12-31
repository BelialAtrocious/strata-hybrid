// Opt-in, model-free q8 attention test. CPU reference reads the SAME quantized cache.
// Exercises linear/ring addressing, multiple query rows, split counts and poisoned scratch.
// --graphs also reuses captured kernels across position/query changes and repeated launches.
#include "hip/glimmer_hip_kernels.cuh"
#if defined(PROBE_PROMPT_DOT2) || defined(PROBE_Q8_DECODE)
#include "hip/glimmer_hip_prompt_attn_rdna2.cuh"
#endif
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <tuple>
#include <vector>

#if defined(PROBE_Q8_DECODE) && defined(GLIMMER_JOIN_Q8_GATE)
#define PROBE_GATE_MERGE 1
#endif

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
static double operand(double x) {
#ifdef PROBE_PROMPT_DOT2
    // Dot2 rounds Q, probability tiles and dequantized V before multiplication.
    return double(__half2float(__float2half_rn(float(x))));
#else
    return x;
#endif
}

int main(int argc, char** argv) {
    const bool prefill = argc == 2 && std::strcmp(argv[1], "--prefill") == 0;
    if (argc > 2 || (argc == 2 && !prefill && std::strcmp(argv[1], "--graphs") != 0)) {
        std::fprintf(stderr, "Usage: attention-probe [--graphs | --prefill]\n");
        return 2;
    }
    const bool test_graphs = argc == 2 && !prefill;
    constexpr int heads = 32, kvheads = 2, width = 128, stride = 272, max_t = 16, max_splits = 64;
#ifdef PROBE_Q8_DECODE
    if (prefill || !hip_pa::device_ok()) {
        std::fprintf(stderr,"Use --graphs on gfx103x for the Q8 decode probe.\n");return 2;
    }
    constexpr int capacity = 131072;
#elif defined(PROBE_PROMPT_DOT2)
    if (!prefill || !hip_pa::device_ok()) {
        std::fprintf(stderr,"Use --prefill on gfx103x for the dot2 probe.\n");return 2;
    }
    constexpr int capacity = 131072;
#else
    constexpr int capacity = 8192;
#endif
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
    // Decode the immutable reference cache once. A signed byte times a binary16
    // scale fits exactly in binary32. Keep dot products and sums in binary64.
    std::vector<float> keys(size_t(kvheads)*capacity*width), values(keys.size());
    for (int h = 0; h < kvheads; ++h) {
        for (int p = 0; p < capacity; ++p) {
            for (int d = 0; d < width; ++d) {
                const size_t i = (size_t(h)*capacity+p)*width+d;
                keys[i] = float(dequant(ck,p,h,d));
                values[i] = float(operand(dequant(cv,p,h,d)));
            }
        }
    }
    auto* dk = alloc<int8_t>(ck.size());
    auto* dv = alloc<int8_t>(cv.size());
#ifdef PROBE_PROMPT_DOT2
    const int rows = 2048;
    auto* scratch = alloc<char>(hip_pa::scratch_bytes(rows,kvheads));
#else
    const int rows = prefill ? 1024 : max_t;
#endif
    auto* dq = alloc<float>(rows*heads*width);
    auto* dout = alloc<float>(rows*heads*width);
#ifdef PROBE_GATE_MERGE
    auto* gate = alloc<float>(rows*heads*width);
    auto* fused = alloc<k::Q81BlockRaw>(rows*heads*width/32);
    auto* separate = alloc<k::Q81BlockRaw>(rows*heads*width/32);
#endif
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
#ifdef PROBE_Q8_DECODE
    const int lengths[] = {1,2,3,4}, windows[] = {0,2048,4096};
    const int positions[] = {0,2,15,63,64,65,2047,2048,4095,4096,4471,7188,126405};
#elif defined(PROBE_PROMPT_DOT2)
    const int lengths[] = {17,116,512,1024,1536,2048}, windows[] = {0,2048};
    const int positions[] = {15,2048,4096,4471,8500,16384,48000,120000};
#else
    const auto lengths = prefill ? std::vector<int>{17, 116, 256, 512, 1024} : std::vector<int>{1, 2, 4, 8, 16};
    const int windows[] = {0,2048,4096}, positions[] = {15,2047,2048,4095,4096,4471};
#endif
    for (int sw : windows) {
        const int cap = sw == 0 ? 0 : sw == 2048 ? 4096 : (prefill ? 5120 : 4352);
        for (int pos : positions) {
            for (int t : lengths) {
                if (prefill && pos>=16384 && t!=512 && t!=1536) continue;
#ifdef PROBE_PROMPT_DOT2
                if (pos==8500 && t!=1536) continue;
#endif
                const size_t count = size_t(t)*heads*width;
                std::vector<float> q(count), got(count);
                std::vector<double> reference(count);
                for (size_t i = 0; i < count; ++i)
                    q[i] = float(std::sin(double(i*13+pos)*.071) * (pos == 4471 ? 5.0 : .7));
                check(hipMemcpy(dq, q.data(), count*sizeof(float), hipMemcpyHostToDevice));
                check(hipMemcpy(dp, &pos, sizeof(pos), hipMemcpyHostToDevice));
#ifdef PROBE_GATE_MERGE
                // Exercise the same aligned vec4 gate and Q8_1 quantization as W_o.
                // Include near-zero and saturated sigmoid inputs and vary them on replay.
                for (size_t i = 0; i < count; ++i)
                    got[i] = float(std::cos(double(i*19+pos)*.09) * (i%7 ? 3 : 60));
                check(hipMemcpy(gate, got.data(), count*sizeof(float), hipMemcpyHostToDevice));
                std::vector<unsigned char> packed(count/32*sizeof(k::Q81BlockRaw)), baseline(packed.size());
#endif
                for (int r = 0; r < t; ++r) {
                    // Check complete head vectors at tile boundaries and the partial last tile.
                    if (prefill && r != 0 && r != 3 && r != 4 && r != t/2 && r != t-1) continue;
                    const int end = pos+r+1, begin = sw > 0 ? std::max(0, end-sw) : 0;
                    for (int h = 0; h < heads; ++h) {
                        const int kh = h/16;
                        std::vector<double> scores(end-begin);
                        double mx = -INFINITY, denom = 0;
                        const size_t offset = size_t(kh)*capacity;
                        double query[width];
                        for (int d = 0; d < width; ++d) query[d] = operand(q[(r*heads+h)*width+d]);
                        for (int p = begin; p < end; ++p) {
                            double dot = 0;
                            const float* key = keys.data()+(offset+slot(p,cap))*width;
                            for (int d = 0; d < width; ++d)
                                dot += query[d]*key[d];
                            scores[p-begin] = dot*scale;
                            mx = std::max(mx, scores[p-begin]);
                        }
#ifdef PROBE_PROMPT_DOT2
                        // Round each probability at its online maximum, then rescale
                        // to the final maximum. All reference sums stay in double.
                        double running = -INFINITY;
                        for (int lo=0;lo<end-begin;lo+=32) {
                            const int hi=std::min(lo+32,end-begin);
                            for (int j=lo;j<hi;++j) running=std::max(running,scores[j]);
                            const double rescale=std::exp(running-mx);
                            for (int j=lo;j<hi;++j) {
                                scores[j]=operand(std::exp(scores[j]-running))*rescale;
                                denom+=scores[j];
                            }
                        }
#else
                        for (auto& s : scores) { s = std::exp(s-mx); denom += s; }
#endif
                        for (int p = begin; p < end; ++p) {
                            const float* value = values.data()+(offset+slot(p,cap))*width;
                            for (int d = 0; d < width; ++d)
                                reference[(r*heads+h)*width+d] += scores[p-begin]*value[d]/denom;
                        }
                    }
                }
#ifdef PROBE_GATE_MERGE
                for (int splits : {1, 3, 8, 31, 32, 33, 63, 64}) {
#else
                for (int splits : {0, 1, 8, 32, 64}) {
#endif
#ifdef PROBE_Q8_DECODE
                    if (!splits || (pos>16384 && splits<32)) continue;
#endif
                    if (prefill && splits != 0) continue;
                    auto launch = [&]() {
                        if (prefill) {
#ifdef PROBE_PROMPT_DOT2
                            if (!hip_pa::launch(1,dq,dk,dv,dout,dp,t,heads,kvheads,width,sw,cap,scale,scratch,stream))
                                std::abort();
#else
                            k::k_gqa_flash_prefill_q8<<<dim3((t+3)/4,2*kvheads),256,0,stream>>>(
                                dq,dk,dv,dout,dp,t,heads,kvheads,width,sw,cap,scale);
#endif
                        } else if (splits == 0) {
                            k::k_gqa_attention_q8_w<<<dim3(heads,t),256,0,stream>>>(
                                dq,dk,dv,dout,dp,heads,kvheads,width,sw,cap,true,scale);
                        } else {
#ifdef PROBE_Q8_DECODE
                            k::decode_q8_w32<<<dim3(8,splits,t),128,0,stream>>>(dq,dk,dv,po,pm,pl,dp,sw,cap,scale,splits);
                            k::join_q8_w32<<<32*t,128,0,stream>>>(po,pm,pl,dout,splits);
#ifdef PROBE_GATE_MERGE
                            k::launch_attn_gate_quant_q8_1(dout,gate,separate,int(count),stream);
                            k::join_q8_w32<<<32*t,128,0,stream>>>(po,pm,pl,nullptr,splits,gate,fused);
#endif
#else
                            k::k_gqa_attention_q8_split_s1<2,false><<<dim3(kvheads,(t+1)/2,splits),256,0,stream>>>(
                                dq,dk,dv,po,pm,pl,dp,t,heads,kvheads,width,sw,cap,true,scale,splits);
                            k::launch_gqa_split_reduce(po,pm,pl,dout,t,heads,width,splits,splits,stream);
#endif
                        }
                        check(hipGetLastError());
                    };
                    for (int mode = 0; mode < (test_graphs ? 3 : 1); ++mode) {
                        check(hipMemsetAsync(dout,0xff,count*sizeof(float),stream));
#ifdef PROBE_GATE_MERGE
                        check(hipMemsetAsync(fused,0x55,packed.size(),stream));
                        check(hipMemsetAsync(separate,0xaa,packed.size(),stream));
#endif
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
                            const int r = int(i / (heads * width));
                            if (prefill && r != 0 && r != 3 && r != 4 && r != t/2 && r != t-1) continue;
                            const double delta = double(got[i])-reference[i];
                            err += delta*delta; norm += reference[i]*reference[i];
                            max_abs = std::max(max_abs,std::abs(delta));
                        }
                        const double rmse = std::sqrt(err/std::max(norm,1e-30));
                        worst = std::max(worst,rmse);
                        bool pass = finite && rmse < 3e-4 && max_abs < 3e-4;
#ifdef PROBE_PROMPT_DOT2
                        // The CPU comparison samples complete vectors at selected rows.
                        // Check every row against two more launches with fresh scratch.
                        std::vector<float> repeat(count);
                        for (int iteration=0;iteration<2;++iteration) {
                            check(hipMemsetAsync(dout,0xff,count*sizeof(float),stream));
                            check(hipMemsetAsync(scratch,iteration ? 0xaa : 0x55,hip_pa::scratch_bytes(rows,kvheads),stream));
                            launch();
                            check(hipStreamSynchronize(stream));
                            check(hipMemcpy(repeat.data(),dout,count*sizeof(float),hipMemcpyDeviceToHost));
                            if (std::memcmp(got.data(),repeat.data(),count*sizeof(float))!=0) {
                                std::fprintf(stderr,"Prefill drift at sw=%d pos=%d T=%d repeat=%d\n",sw,pos,t,iteration);
                                pass=false;
                            }
                        }
#endif
#ifdef PROBE_GATE_MERGE
                        check(hipMemcpy(packed.data(),fused,packed.size(),hipMemcpyDeviceToHost));
                        check(hipMemcpy(baseline.data(),separate,baseline.size(),hipMemcpyDeviceToHost));
                        if (packed != baseline) {
                            std::fprintf(stderr, "Packed Q8_1 mismatch at sw=%d pos=%d T=%d splits=%d mode=%d\n",
                                         sw,pos,t,splits,mode);
                            pass = false;
                        }
#endif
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
#ifdef PROBE_PROMPT_DOT2
    check(hipFree(scratch));
#endif
#ifdef PROBE_GATE_MERGE
    check(hipFree(gate));
    check(hipFree(fused));
    check(hipFree(separate));
#endif
    for (void* p : {static_cast<void*>(dk),static_cast<void*>(dv),static_cast<void*>(dq),
                   static_cast<void*>(dout),static_cast<void*>(po),static_cast<void*>(pm),
                   static_cast<void*>(pl),static_cast<void*>(dp)}) check(hipFree(p));
    std::printf("Attention checks=%d failures=%d worst_relative_rmse=%.8g\n",tests,failures,worst);
    return failures ? 1 : 0;
}
