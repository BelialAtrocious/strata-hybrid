// Build with HIP C++20 and -I<engine>/src/glimmer -I<engine>/include.
#include <cstring>
#define STRATA_USE_HIP 1
#include "hip/glimmer_hip_wmma.cuh"
#include <vector>
#include <cmath>
#include <cstdio>
#define CHECK(x) do { if ((x)!=hipSuccess) return 2; } while(0)
int main() {
    for (int m : {64, 127, 256, 301}) {
        for (int k : {16, 512, 6656, 19968}) {
            const int n=193, pitch=n+17;
            std::vector<__half> a(m*k), b(n*k);
            std::vector<float> c(m*pitch, -99);
            for (int i=0;i<m*k;++i) a[i]=__float2half((i%37-18)/64.f);
            for (int i=0;i<n*k;++i) b[i]=__float2half((i%43-21)/64.f);
            __half *da, *db; float* dc;
            CHECK(hipMalloc(&da,a.size()*2)); CHECK(hipMalloc(&db,b.size()*2)); CHECK(hipMalloc(&dc,c.size()*4));
            CHECK(hipMemcpy(da,a.data(),a.size()*2,hipMemcpyHostToDevice));
            CHECK(hipMemcpy(db,b.data(),b.size()*2,hipMemcpyHostToDevice));
            CHECK(hipMemcpy(dc,c.data(),c.size()*4,hipMemcpyHostToDevice));
            if(!strata::glimmer::hip_wmma::gemm_f16(da,db,dc,m,n,k,pitch,.5f,nullptr,false))return 3;
            CHECK(hipMemcpy(c.data(),dc,c.size()*4,hipMemcpyDeviceToHost));
            for (int i=0;i<m;++i) for (int j=0;j<pitch;++j) {
                if(j<n && i!=m-1 && j!=n-1 && (i*pitch+j)%137) continue;
                float expected=0;
                if(j<n) for(int l=0;l<k;++l) expected+=((i*k+l)%37-18)*((j*k+l)%43-21)/8192.f;
                else expected=-99;
                if(c[i*pitch+j]!=expected){std::printf("FAIL %d %d %d %d %f %f\n",m,k,i,j,c[i*pitch+j],expected); return 1;}
            }
            CHECK(hipFree(da)); CHECK(hipFree(db)); CHECK(hipFree(dc));
        }
    }
    std::puts("PASS: 16 prompt GEMM shapes, edge tiles and pitch guards");
}
