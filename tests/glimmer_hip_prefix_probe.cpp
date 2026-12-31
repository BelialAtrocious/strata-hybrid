#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "glimmer_hip_prefix.hpp"
#include "glimmer_hip_pacing.hpp"
#include <cassert>
#include <random>
#include <limits>
#include <cstdio>
#include <numeric>
using namespace strata::glimmer;
using namespace prefix;

static void telemetry() {
    using namespace pacing;
    std::vector<unsigned char> bytes(32+2*1324+260,0);
    auto* p=bytes.data();
    auto set=[&](int i,auto a){std::memcpy(p+i,&a,sizeof(a));};
    for(auto [i,v]:std::vector<std::pair<int,uint32_t>>{{0,0x4d41484d},{4,0x20000},{8,32},{12,2},{16,1324},{20,100},{24,1},{28,260}})set(i,v);
    constexpr int e=32+1324;
    set(e+1320,0xb0);set(e+1300,97.25f);std::memcpy(p+e+1324,"VEN_1002&DEV_73BF&",18);
    assert(parse(p,bytes.size(),100).hot==98);
    for(int i=0;i<int(bytes.size());++i)assert(!parse(p,i,100).stamp);
    assert(!parse(p,bytes.size(),104).stamp && !parse(p,bytes.size(),97).stamp);
    for(int i:{0,4,8,12,16,24,28,e+1316,e+1320,e+1324}){
        auto v=field(p+i);set(i,0xfffffffeu);assert(!parse(p,bytes.size(),100).stamp);set(i,v);
    }
    for(float v:{0.f,200.f,std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN()}){
        set(e+1300,v);assert(!parse(p,bytes.size(),100).stamp);
    }
    Feedback f;
    f.update({1,60});assert(f.duty==100);
    f.update({2,102});int slow=f.duty;assert(slow<100);
    f.update({2,102});assert(f.duty==slow);
    assert(f.update({3,106})>1 && f.duty==30);
    for(int i=4;i<=400;++i)f.update({uint32_t(i),80});assert(f.duty==100);
    f.update({});assert(f.duty==30 && f.fallback);f.update({402,55});assert(f.duty==30);
    std::puts("PASS monitor layout, wrong GPU, bad readings, stale timestamps and feedback");
}

static void transfers() {
    int cases=0;
    std::mt19937 rng(0x9376);
    const std::vector<uint8_t> layers={1,0,1,1,0};
    for(int window:{4,17,64,2048})for(int ring:{window+1,window+13,window*2}) {
        int cap=ring*4+7;
        for(int trial=0;trial<140;++trial){
            const int end=window+rng()%(cap-window);
            const int oldest=std::max(end-ring,0);
            const int low=oldest?oldest+window-1:1;
            const int matched=low+rng()%(end+1-low);
            size_t rb=7;
            Snapshot s;s.end=end;s.oldest=oldest;
            if(trial%2)s.tokens.reset(new int32_t[end]);
            const size_t bytes=2*rb*((end-oldest)*3+(s.tokens?end*2:0));
            s.data.reset(new unsigned char[bytes]);
            std::vector<uint8_t> real(cap*rb*layers.size()*2),replayed(real.size(),0),expect(replayed);
            const auto ptr=[&](int l,int v){return size_t(l*2+v)*cap*rb;};
            for(size_t i=0;i<real.size();++i)real[i]=uint8_t(i%251+1);
            size_t saved=0;
            spans(s,0,window,ring,rb,layers,[&](int l,int v,uint8_t* h,size_t off,size_t n){
                assert(h==s.data.get()+saved && saved+n<=bytes && off+n<=(layers[l]?ring:cap)*rb);
                std::memcpy(h,real.data()+ptr(l,v)+off,n);saved+=n;
            });
            assert(saved==bytes);
            spans(s,matched,window,ring,rb,layers,[&](int l,int v,uint8_t* h,size_t off,size_t n){
                assert(h>=s.data.get() && h+n<=s.data.get()+bytes && off+n<=(layers[l]?ring:cap)*rb);
                std::memcpy(replayed.data()+ptr(l,v)+off,h,n);
            });
            for(int l=0;l<int(layers.size());++l)for(int v=0;v<2;++v){
                if(!layers[l]&&!s.tokens)continue;
                for(int t=layers[l]?std::max(0,matched+1-window):0;t<matched;++t){
                    const size_t pos=ptr(l,v)+(layers[l]?t%ring:t)*rb;
                    for(int i=0;i<int(rb);++i)expect[pos+i]=real[pos+i];
                }
            }
            assert(replayed==expect);++cases;
        }
    }
    std::printf("PASS %d exact ring/global byte comparisons\n",cases);
}

static void branches(){
    constexpr uint64_t mem=12ull*1024*MiB;
    Ids ids(1024);std::iota(ids.begin(),ids.end(),0);
    Ids other=ids;other[21]=7001;Ids third=ids;third[22]=99;
    Cache c;c.init(1,mem,1,1,128,272);
    auto save=[](const Snapshot& e){e.data[0]=42;};
    assert(!c.store(&ids,1025,0,nullptr,mem,save));
    assert(!c.store(&ids,1024,0,nullptr,mem,save));
    assert(!c.store(&ids,1024,897,nullptr,0,save));
    assert(!c.store(&ids,1024,898,nullptr,mem,save));
    assert(c.store(&ids,1024,810,nullptr,mem,save));
    auto hit=c.best(ids,0,0);assert(hit.n==1023 && hit.source && hit.source->data[0]==42);
    assert(!c.store(&other,1024,810,hit.source,mem,save));
    assert(hit.source->data[0]==42 && c.best(other,0,0).n==0);
    assert(c.store(&other,1024,810,nullptr,mem,save));assert(!c.best(ids,0,0).source);
    assert(c.bytes()<MiB && c.bytes()>500000);
    assert(c.store(nullptr,512,290,nullptr,mem,save));
    assert(c.best(ids,416,0).n==0 && c.best(ids,417,0).n==417 && c.best(ids,700,0).n==512);
    assert(!c.best(ids,750,750).source);c.keep_live(511);assert(c.best(ids,700,0).n==0);
    assert(c.best(other,0,0).n==1023);c.clear();assert(!c.bytes() && c.best(other,0,0).n==0);
    c.init(2,mem,1,1,128,300);assert(c.store(&ids,1024,810,nullptr,mem,save));
    assert(c.store(&other,1024,810,nullptr,mem,save));
    auto keep=c.best(ids,0,0);assert(c.store(&third,1024,810,keep.source,mem,save));
    assert(keep.source->tokens[22]==22 && c.best(other,0,0).n==0);
    assert(c.best(ids,0,0).n==1023 && c.best(third,0,0).n==1023);
    c.init(1,1024*MiB,1,1,128,272);assert(!c.capacity());
    std::puts("PASS budget, allocation guard, LRU, protected restore and divergent prefixes");
}
static void coverage(){
    constexpr uint64_t mem=16ull*1024*MiB;
    for (int len : {8192,8193,16448,32768,65536,126403,131072}) {
        Cache c;c.init(2048,mem,8,40,2048,4);
        int last=0;
        // Smaller test rows exercise the actual matching predicates without gigabytes of test allocations.
        for(int pos=1536;pos<len;pos+=1536) {
            if(!c.want_anchor(pos,len,4096,1536))continue;
            assert(pos>last && pos+2048<len);
            assert(c.store(nullptr,pos,std::max(0,pos-4096),nullptr,mem,[](const Snapshot& s){s.data[0]=1;}));
            assert(!c.want_anchor(pos,len,4096,1536));last=pos;
        }
        Ids ids(len);std::iota(ids.begin(),ids.end(),0);
        if(len==16448)for(int pos=1;pos<=13824;++pos)assert(c.best(ids,pos,0).n==pos);
        assert(c.bytes()<=c.capacity()/2);
        c.keep_live(0);assert(!c.best(ids,len-1,0).source);
    }
    std::puts("PASS coverage and branch pruning through 131072");
}
int main(){telemetry();branches();transfers();coverage();return 0;}
