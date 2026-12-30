// Opt-in, tiny CPU-verified test of the pinned native Wave32 reduction primitive.
#include "hip/glimmer_hip_compat.hpp"
#include <vector>

using namespace strata::glimmer;
template<bool AllLanes>
__global__ void reduce_probe(const float* input, float* out, int tokens) {
    const int lane=threadIdx.x&31, wave=threadIdx.x>>5;
    __shared__ float partial[8][3];
    for(int j=0;j<3;++j)if(j<tokens) {
        const float sum=hip_dev::wsum32(input[j*256+threadIdx.x]);
        if constexpr(AllLanes)out[j*256+threadIdx.x]=sum;
        if(lane==0)partial[wave][j]=sum;
    }
    __syncthreads();
    if(wave==0 && lane<tokens) {
        float sum=0;
        for(int w=0;w<8;++w)sum+=partial[w][lane];
        out[768+lane]=sum;
    }
}
int main() {
    float *out=nullptr,*input=nullptr;
    auto rc=hipMalloc(&out,771*sizeof(float));
    if(rc!=hipSuccess){std::fprintf(stderr,"%s\n",hipGetErrorString(rc));return 2;}
    std::vector<float> values(768);
    for(size_t i=0;i<values.size();++i)values[i]=std::sin(double(i)*.17)+.5*std::cos(double(i)*.013);
    rc=hipMalloc(&input,values.size()*sizeof(float));
    if(rc==hipSuccess)rc=hipMemcpy(input,values.data(),values.size()*sizeof(float),hipMemcpyHostToDevice);
    if(rc!=hipSuccess){std::fprintf(stderr,"%s\n",hipGetErrorString(rc));return 2;}
    int failures=0;
    for(bool all_lanes:{false,true})
    for(int tokens:{1,2,3}) {
        if(all_lanes)reduce_probe<true><<<1,256>>>(input,out,tokens);
        else reduce_probe<false><<<1,256>>>(input,out,tokens);
        std::vector<float> got(771);
        rc=hipMemcpy(got.data(),out,got.size()*sizeof(float),hipMemcpyDeviceToHost);
        if(rc!=hipSuccess){std::fprintf(stderr,"%s\n",hipGetErrorString(rc));return 2;}
        for(int j=0;j<tokens;++j) {
            if(all_lanes)for(int i=0;i<256;++i) {
                double expected=0;
                for(int k=0;k<32;++k)expected+=values[j*256+(i/32)*32+k];
                if(std::abs(got[j*256+i]-expected)>1e-4) {
                    if(failures<10)std::printf("tokens=%d j=%d thread=%d got=%g expected=%g\n",tokens,j,i,got[j*256+i],expected);
                    ++failures;
                }
            }
            double expected=0;
            for(int k=0;k<256;++k)expected+=values[j*256+k];
            std::printf("all_lanes=%d tokens=%d j=%d block sum=%g expected=%g\n",int(all_lanes),tokens,j,got[768+j],expected);
            if(std::abs(got[768+j]-expected)>1e-4)++failures;
        }
    }
    (void)hipFree(out);(void)hipFree(input);
    std::printf("Reduction failures=%d\n",failures);
    return failures?1:0;
}
