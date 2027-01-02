// Ported from lkqmoe 0.5.6 (commit 93edcc1).
// Standalone mailbox bridge (production path of the WebUI launcher since 2026-09-27).
// One shared CPU dispatcher polls mapped host mailboxes. Stream mem-ops replace
// CUDA host callbacks; all graph dependencies remain explicit and stream ordered.
// Each slot must be used serially; destroy its graphs before closing the plan.
#include <cuda_runtime_api.h>
#include <cuda.h>
#include <immintrin.h>
#include <linux/mempolicy.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <sched.h>
#include "xtier_engine.h"
#include "xtier_mailbox.h"
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <condition_variable>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
constexpr int MAX_SLOT_M=24; // decode tokens per slot (DSpark verifies 6 a request: up to four requests in one slot)
thread_local std::string error;
// XTIER_ROUTE_TRACE=<file> (research, default off): the dispatcher thread appends one record per CPU
// decode call: TraceHead (realtime ns at start, wall/gate/down ns, layer = bridge creation order, m, k,
// expert groups or -1, active tokens) followed by the m*k int32 route ids as the GPU sent them.
struct TraceHead {uint64_t t_ns;uint32_t wall_ns,gate_ns,down_ns;uint16_t layer;uint8_t m,k;int16_t groups;uint8_t active,pad;uint32_t seq;};
static_assert(sizeof(TraceHead)==32,"trace record header");
std::FILE *trace_file() {
    static std::FILE *f=[]()->std::FILE* {
        const char *p=std::getenv("XTIER_ROUTE_TRACE");
        if(!p||!*p)return nullptr;
        std::FILE *t=std::fopen(p,"ab");
        if(!t){std::fprintf(stderr,"[xtier] route trace %s: cannot open\n",p);return nullptr;}
        std::setvbuf(t,nullptr,_IOFBF,1<<22);
        std::fprintf(stderr,"[xtier] route trace -> %s\n",p);
        return t;
    }();
    return f;
}
std::atomic<int> bridge_count{0};
void check(cudaError_t rc){if(rc!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(rc));}
void driver(CUresult rc) {
    if(rc!=CUDA_SUCCESS){const char *s=nullptr;cuGetErrorString(rc,&s);throw std::runtime_error(s?s:"CUDA driver error");}
}
struct Bridge;
struct Slot;
struct G2Layer;
class Dispatcher {
    std::mutex mutex;
    std::vector<Slot*> slots;
    std::atomic<bool> quit{false};
    std::thread worker,watchdog;
    std::atomic<int64_t> busy_since{0}; // steady-clock ns while a CPU call runs, else 0
public:
    Dispatcher();
    ~Dispatcher();
    void add(Slot *s);
    void remove(Slot *s);
};
std::shared_ptr<Dispatcher> get_dispatcher();
struct Slot {
    Bridge *owner;
    cudaStream_t stream;
    int m,k,H; // H: hidden size of the owning plan
    bool shadow;
    void *storage=nullptr;
    uint32_t *mailbox=nullptr;
    int64_t pending_since=0; // watchdog only: first time the request was seen unserved
    CUdeviceptr device_mailbox=0;
    uint16_t *x=nullptr;
    int32_t *ids=nullptr;
    float *routing=nullptr,*out=nullptr,*reference=nullptr;
    int32_t *orig=nullptr; // expert pool: the routes as routed (ids holds -1 for the GPU-resident ones)
    char *device_storage=nullptr; // device-visible alias of storage for kernel-side staging
    Slot *next_slot=nullptr; // cached next-layer slot with same (stream, m, k) for L3 pre-stash
    std::vector<uint16_t> cx; std::vector<int32_t> cids; std::vector<float> croute,cout; // compaction scratch
    Slot(Bridge*b,cudaStream_t st,int rows,int topk,bool sh,int hidden):owner(b),stream(st),m(rows),k(topk),H(hidden),shadow(sh) {
        auto align=[](size_t n){return (n+255)&~size_t(255);};
        size_t xbytes=align(size_t(m)*H*2),ibytes=align(m*k*4),rbytes=align(m*k*4),obytes=align(size_t(m)*H*4);
        check(cudaHostAlloc(&storage,xbytes+ibytes+rbytes+2*obytes+ibytes,cudaHostAllocMapped));
        auto *p=static_cast<char*>(storage);
        x=reinterpret_cast<uint16_t*>(p);p+=xbytes;ids=reinterpret_cast<int32_t*>(p);p+=ibytes;
        routing=reinterpret_cast<float*>(p);p+=rbytes;out=reinterpret_cast<float*>(p);p+=obytes;
        reference=reinterpret_cast<float*>(p);p+=obytes;
        orig=reinterpret_cast<int32_t*>(p);std::fill(orig,orig+m*k,-1);
        try {
            check(cudaHostAlloc(reinterpret_cast<void**>(&mailbox),256,cudaHostAllocMapped));
            __atomic_store_n(mailbox,0,__ATOMIC_RELEASE);
            void *device=nullptr;check(cudaHostGetDevicePointer(&device,mailbox,0));
            device_mailbox=reinterpret_cast<CUdeviceptr>(device);
            check(cudaHostGetDevicePointer(&device,storage,0));device_storage=static_cast<char*>(device);
        } catch(...) {if(mailbox)cudaFreeHost(mailbox);cudaFreeHost(storage);throw;}
    }
    ~Slot(){if(mailbox)cudaFreeHost(mailbox);if(storage)cudaFreeHost(storage);}
};
struct Bridge {
    void *plan;
    int H=0;
    int index=bridge_count.fetch_add(1); // creation order = CPU MoE layer order (route trace)
    std::shared_ptr<Dispatcher> dispatcher;
    std::vector<std::unique_ptr<Slot>> slots;
    std::mutex slot_mutex,stats_mutex;
    std::atomic<int> failed{0};
    // calls, elements, sum_delta2, sum_ref2, max_abs, max_call_rel_l2, nonfinite
    std::array<double,7> stats{};
    // Per M=1..MAX_SLOT_M: calls, execute wall us, gate+barrier us, down+barrier us.
    std::array<double,4*MAX_SLOT_M> timing{};
    // XTier cache expert pool (xtier_mailbox_pool_enable): the packing kernel also stores the original routes;
    // calls, distinct experts, distinct experts served by the GPU pool (written by the dispatcher).
    std::atomic<int> pool{0};
    std::array<double,3> pool_stats{};
    int pool_layer=-1;   // index in the pool manager (adaptive residency), -1 = not attached
    G2Layer *g2=nullptr; // second GPU as a hot expert pool (kept until the process exits)
    explicit Bridge(void *p):plan(xtier_retain(p)) {
        if(!plan)throw std::runtime_error(xtier_last_error());
        int shape[4];
        if(xtier_shape(plan,shape)<0){xtier_destroy(plan);throw std::runtime_error(xtier_last_error());}
        H=shape[0];
        try {dispatcher=get_dispatcher();}catch(...){xtier_destroy(plan);throw;}
    }
    ~Bridge(){for(auto &s:slots)dispatcher->remove(s.get());slots.clear();dispatcher.reset();xtier_destroy(plan);}
    Slot* find(cudaStream_t stream,int m,int k,bool shadow) {
        for(auto &s:slots)if(s->stream==stream&&s->m==m&&s->k==k&&s->shadow==shadow)return s.get();
        cudaStreamCaptureStatus status;check(cudaStreamIsCapturing(stream,&status));
        if(status!=cudaStreamCaptureStatusNone)throw std::runtime_error("Prepare this stream/shape before graph capture");
        slots.push_back(std::make_unique<Slot>(this,stream,m,k,shadow,H));
        try {dispatcher->add(slots.back().get());}
        catch(...) {slots.pop_back();throw;}
        return slots.back().get();
    }
};
// ---- XTier cache expert pool, adaptive residency (xtier_mailbox_pool_attach / _start; XTIER_CACHE_ADAPT) ---------
// The dispatcher counts every pool layer's routes (decayed counts). Every `every` decode windows the policy
// thread swaps the most-routed non-resident experts in for the least-routed residents (gain > min_gain, at
// most budget*every per round over all layers, best gain first), like Strata's adaptive tier
// (github.com/Niko1221/Strata, MIT; this is an independent implementation).
// A swap is a command in a mapped ring: the GPU's commit kernel (first node of every decode window, see
// pool.py) removes the old expert from the device residency table and acknowledges (applied); the policy
// thread waits on the host for that acknowledgement, then enqueues the upload of the new expert from the
// pinned NUMA shards on the copy stream, followed by a write of `landed`; the next commit publishes the new
// expert. No decode kernel ever reads a slot that is being written, and both halves of a call see one table.
// Nothing on the copy stream ever waits for the decode stream: a device-wide synchronize (sglang does them)
// only waits for copies already in flight.
struct PoolCmd {int32_t layer,in,out,slot;};
constexpr uint32_t POOL_RING=4096;
struct PoolLayer {
    Bridge *bridge=nullptr;
    int layer=0,S=0,E=0,H=0,I=0,group=16,wdiv=2;
    bool s2b=false;
    bool elastic=false;               // XTIER_CACHE_ELASTIC: S slots of address space, the first `active` mapped
    int base=0;                       // slots mapped for good (the planner's / XTIER_CACHE_SLOTS count)
    std::atomic<int> active{0};       // slots the policy may fill: base + the elastic cache's extra ones
    char *arena[4]{};                 // device: w13, w2, s13, s2 slots (xtier shard layout)
    int nodes=0;                      // xtier worker nodes (each holds 1/nodes of every expert's rows)
    const char *shard[16][6]{};       // host (pinned): per worker node, gate, up, gate scales, up scales, down, down scales
    std::vector<int> resident;        // slot -> expert (-1 empty), as decided (copies may be in flight)
    std::vector<int> slot_of;         // expert -> slot, as decided
    std::vector<uint32_t> busy;       // slot -> seq of its in-flight copy (0 = none)
    std::vector<float> usage;         // decayed route counts
    std::vector<uint8_t> doorkeeper;  // W-TinyLFU 1-bit doorkeeper (one-hit wonder filter)
    std::vector<uint8_t> sketch;      // W-TinyLFU 3-bit aging frequency counter (0..7)
    std::vector<long> slot_until;     // slot cooldown deadline (in policy rounds)
    std::vector<int> seed_rank;       // expert -> rank in ranking profile (-1 if unset)
    std::vector<int> seed_order;      // ranking profile order (best first)
    double cpu_us_ema=250.0;          // EMA of CPU wall latency on this layer (us)
    // Lock-free seqlock snapshot of top-K non-GPU-resident experts for interruptible L3 pre-stash
    std::atomic<uint32_t> prestash_seq{0};
    int32_t prestash_ids[16]{};
    int prestash_n=0;
    const std::atomic<int32_t> *g2_table=nullptr;   // second GPU: experts it holds are not worth a slot here
};
class PoolManager {
public:
    struct StageRing {
        static constexpr int SLABS=8;
        void *raw=nullptr;
        size_t total_bytes=0,slab_bytes=0;
        cudaEvent_t ev[SLABS]{};
        bool used[SLABS]{};
        int cursor=0;
        bool tried=false,ready=false;
        static unsigned long gpu_local_node_mask(int device) {
            char bus[64]{};
            if(cudaDeviceGetPCIBusId(bus,sizeof(bus),device)!=cudaSuccess)return 0;
            for(char *c=bus;*c;++c)*c=char(std::tolower(static_cast<unsigned char>(*c)));
            int gpu_node=-1;
            std::string p=std::string("/sys/bus/pci/devices/")+bus+"/numa_node";
            if(std::FILE *f=std::fopen(p.c_str(),"r")){if(std::fscanf(f,"%d",&gpu_node)!=1)gpu_node=-1;std::fclose(f);}
            if(gpu_node<0||gpu_node>=64)return 0;
            unsigned long mask=0;
            std::string dp="/sys/devices/system/node/node"+std::to_string(gpu_node)+"/distance";
            if(std::FILE *f=std::fopen(dp.c_str(),"r")) {
                int idx=0,dist=0;
                while(idx<64&&std::fscanf(f,"%d",&dist)==1){if(dist>0&&dist<=12)mask|=(1ul<<idx);idx++;}
                std::fclose(f);
            }
            if(!mask)mask=(1ul<<gpu_node);
            if((mask&1ul)&&(mask&~1ul))mask&=~1ul;   // protect NUMA node 0 when other local-socket nodes exist
            return mask;
        }
        static size_t up256(size_t n){return (n+255)&~size_t(255);}
        static size_t layer_need(const PoolLayer &L) {
            const size_t H=L.H,I=L.I;
            return up256(2*I*(H/L.wdiv))+up256(H*(I/L.wdiv))+up256(2*I*(H/L.group))+up256(H*(I/L.group));
        }
        bool ensure(size_t max_need,int device) {
            if(ready)return max_need<=slab_bytes;
            if(tried)return false;
            tried=true;
            if(!max_need)return false;
            const size_t page=size_t(sysconf(_SC_PAGESIZE));
            slab_bytes=(max_need+page-1)/page*page;
            constexpr size_t HUGE=size_t(2)<<20;
            total_bytes=(slab_bytes*SLABS+HUGE-1)/HUGE*HUGE;
            void *p=mmap(nullptr,total_bytes+HUGE,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
            if(p==MAP_FAILED)return false;
            uintptr_t addr=reinterpret_cast<uintptr_t>(p);
            uintptr_t aligned=(addr+HUGE-1)&~(HUGE-1);
            size_t lead=aligned-addr,tail=(addr+total_bytes+HUGE)-(aligned+total_bytes);
            if(lead)munmap(p,lead);
            if(tail)munmap(reinterpret_cast<void*>(aligned+total_bytes),tail);
            raw=reinterpret_cast<void*>(aligned);
            unsigned long mask=gpu_local_node_mask(device);
            if(mask)syscall(SYS_mbind,raw,total_bytes,MPOL_INTERLEAVE,&mask,sizeof(mask)*8,0);
            madvise(raw,total_bytes,MADV_HUGEPAGE);
            std::memset(raw,0,total_bytes);
            if(cudaHostRegister(raw,total_bytes,cudaHostRegisterDefault)!=cudaSuccess) {
                munmap(raw,total_bytes);raw=nullptr;total_bytes=0;slab_bytes=0;
                return false;
            }
            for(int i=0;i<SLABS;i++) {
                if(cudaEventCreateWithFlags(&ev[i],cudaEventDisableTiming)!=cudaSuccess) {
                    for(int j=0;j<i;j++)cudaEventDestroy(ev[j]);
                    cudaHostUnregister(raw);munmap(raw,total_bytes);raw=nullptr;total_bytes=0;slab_bytes=0;
                    return false;
                }
                used[i]=false;
            }
            ready=true;
            std::fprintf(stderr,"[xtier] XTier cache coalesced DMA ring: %d slabs x %.2f MiB (%.1f MiB total, numa_mask=0x%lx)\n",
                         SLABS,double(slab_bytes)/(1<<20),double(total_bytes)/(1<<20),mask);
            return true;
        }
    };
    StageRing stage;
    struct ScaleStageRing {
        static constexpr int SLABS=8;
        std::mutex mu;
        void *raw=nullptr;
        size_t slab_bytes=0;
        cudaEvent_t ev[SLABS]{};
        bool used[SLABS]{};
        int cursor=0;
        bool ensure(size_t need) {
            if(!need)return false;
            if(raw&&need<=slab_bytes)return true;
            if(raw)return false;   // initialized once for max scale size
            size_t page=size_t(sysconf(_SC_PAGESIZE));
            slab_bytes=(need+page-1)/page*page;
            if(cudaHostAlloc(&raw,slab_bytes*SLABS,cudaHostAllocPortable)!=cudaSuccess){raw=nullptr;slab_bytes=0;return false;}
            for(int i=0;i<SLABS;i++) {
                if(cudaEventCreateWithFlags(&ev[i],cudaEventDisableTiming)!=cudaSuccess) {
                    for(int j=0;j<i;j++)cudaEventDestroy(ev[j]);
                    cudaFreeHost(raw);raw=nullptr;slab_bytes=0;return false;
                }
                used[i]=false;
            }
            return true;
        }
    };
    ScaleStageRing scale_stage;
    int copy_device=0;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::unique_ptr<PoolLayer>> layers;   // by layer index
    PoolCmd *ring=nullptr;uint32_t *seqs=nullptr;     // mapped host: ring, [posted, applied, landed] (64 B apart)
    CUdeviceptr dev_ring=0,dev_seqs=0;
    cudaStream_t copy=nullptr;
    int every=4,budget=16;float decay=0.7f,min_gain=1.5f;
    // W-TinyLFU + hysteresis + cooldown + latency weighting + coalesced staging + L3 prestash (all model-agnostic)
    bool tinylfu=true;
    int coalesce_mode=-1;   // -1=auto (<4 MiB experts coalesce; >=4 MiB direct GPU DMA), 0=off, 1=force on
    int cooldown_rounds=6,round_cap=16,prestash_k=0;
    float ratio=1.25f,bias=0.9f;
    double gpu_guard_us=170.0;
    double hit_fast=-1.0,hit_slow=-1.0,obs_hit=0.0,obs_n=0.0;
    int burst_left=0,burst_cooldown=0;
    long bursts=0;
    std::atomic<long> prestash_calls{0},prestash_aborts{0};
    bool running=false,quit=false;
    long windows=0,idle_window=0,round_at=0,swaps=0,rounds=0;
    // Prompt warm-up (XTIER_CACHE_PROMPT, pool.py record_prompt): a prefill's route counts, scaled to warm_windows
    // decode windows' worth, blend into the counts (the old ones x warm_keep), and the next warm_rounds rounds run
    // at once (from the next decode window) with up to warm_budget swaps each: the decode that follows finds the
    // prompt's hot experts instead of the previous request's (the idea of Strata 0.2.4's cache_settle).
    float warm_keep=0.7f,warm_windows=10.f;int warm_rounds=4,warm_budget=256;
    std::atomic<int> warm_left{0};
    double route_avg=0.;   // routes per pool layer call of decode: the size of a window's counts
    long prompts=0;
    // Elastic slots (cache/elastic.py): no rounds while paused. round_mu is held by a round and, from
    // xtier_mailbox_pool_quiesce to _resume, by the scheduler thread that releases slots (same thread both).
    std::atomic<bool> paused{false};
    std::timed_mutex round_mu;
    bool held=false;
    uint32_t next_seq=0;
    std::thread worker;
    uint32_t *posted(){return seqs;}uint32_t *applied(){return seqs+16;}uint32_t *landed(){return seqs+32;}
    void ensure_ring() {
        if(ring)return;
        check(cudaHostAlloc(reinterpret_cast<void**>(&ring),sizeof(PoolCmd)*POOL_RING,cudaHostAllocMapped));
        check(cudaHostAlloc(reinterpret_cast<void**>(&seqs),256,cudaHostAllocMapped));
        std::memset(ring,0,sizeof(PoolCmd)*POOL_RING);std::memset(seqs,0,256);
        // test only: start close to the wrap of the sequence numbers (a server's copy test across it)
        if(const char *v=std::getenv("XTIER_DEBUG_SEQ_START"))next_seq=seqs[0]=seqs[16]=seqs[32]=uint32_t(std::stoul(v,nullptr,0));
        void *d=nullptr;
        check(cudaHostGetDevicePointer(&d,ring,0));dev_ring=reinterpret_cast<CUdeviceptr>(d);
        check(cudaHostGetDevicePointer(&d,seqs,0));dev_seqs=reinterpret_cast<CUdeviceptr>(d);
    }
    // dispatcher thread, every pool layer call: count the routes as routed + update W-TinyLFU sketch and CPU latency EMA
    void observe(int layer,const int32_t *orig,int n,const int *uniq,int n_uniq,int hit,double wall_us) {
        std::unique_lock<std::mutex> lock(mu,std::try_to_lock);
        if(!lock.owns_lock())return;   // the policy holds the counts for a moment: drop this call's counts
        if(layer<0||size_t(layer)>=layers.size()||!layers[layer])return;
        auto *L=layers[layer].get();
        auto &u=L->usage;
        for(int i=0;i<n;i++)if(orig[i]>=0&&orig[i]<int(u.size()))u[orig[i]]+=1.f;
        for(int i=0;i<n_uniq;i++) {
            int e=uniq[i];
            if(e<0||e>=int(L->doorkeeper.size()))continue;
            if(!L->doorkeeper[e])L->doorkeeper[e]=1;
            else if(L->sketch[e]<7)L->sketch[e]++;
        }
        obs_hit+=double(hit);obs_n+=double(n_uniq);
        L->cpu_us_ema=0.95*L->cpu_us_ema+0.05*wall_us;
        route_avg=route_avg>0.?0.99*route_avg+0.01*n:double(n);
        if(layer==0&&running&&(++windows-round_at>=every||warm_left.load(std::memory_order_relaxed)>0)) {
            if(obs_n>0.0) {
                const double wh=obs_hit/obs_n;
                hit_fast=(hit_fast<0.0)?wh:(0.85*hit_fast+0.15*wh);
                hit_slow=(hit_slow<0.0)?wh:(0.985*hit_slow+0.015*wh);
                obs_hit=0.0;obs_n=0.0;
            }
            round_at=windows;lock.unlock();cv.notify_one();
        }
    }
    void mark_idle() {
        std::lock_guard<std::mutex> lock(mu);
        idle_window=windows;
    }
    // a prefill's route counts per pool layer (row l of `stride` floats), from a CUDA host function after their copy
    void prompt(const float *counts,int n_layers,int stride) {
        std::lock_guard<std::mutex> lock(mu);
        const double window=route_avg>0.?route_avg:36.;
        const bool busy_decode=(windows>idle_window);
        const float eff_keep=busy_decode?std::max(warm_keep,0.96f):warm_keep;
        bool any=false;
        for(int l=0;l<n_layers&&size_t(l)<layers.size();l++) {
            auto *L=layers[l].get();if(!L)continue;
            const float *row=counts+size_t(l)*stride;
            const int E=std::min(L->E,stride);
            double total=0.;for(int e=0;e<E;e++)total+=row[e];
            if(total<=0.)continue;
            const float scale=float(warm_windows*window/total);
            for(int e=0;e<E;e++) {
                float raw_add=row[e]*scale;
                float add=busy_decode?(raw_add*0.25f):raw_add;
                L->usage[e]=L->usage[e]*eff_keep+add;
                if(raw_add>=2.f) {
                    L->doorkeeper[e]=1;
                    if(!busy_decode)L->sketch[e]=uint8_t(std::min(7,int(L->sketch[e])+2));
                }
            }
            any=true;
        }
        if(any){if(!busy_decode)warm_left.store(warm_rounds,std::memory_order_relaxed);prompts++;}
    }
    // ram: the RAM slot holding the expert (xtier_slot_pin; the expert itself without cold experts)
    void upload(PoolLayer &L,int ram,int slot,char *const *arena,cudaStream_t stream) {
        const size_t H=L.H,I=L.I,IN=I/L.nodes,HN=H/L.nodes;
        // (arena, first row, rows per node, total rows, bytes per row) of each shard tensor, as prefill._shard_layout
        const size_t lay[6][5]={{0,0,IN,2*I,H/L.wdiv},{0,I,IN,2*I,H/L.wdiv},{2,0,IN,2*I,H/L.group},{2,I,IN,2*I,H/L.group},
                                {1,0,HN,H,I/L.wdiv},{3,0,HN,H,I/L.group}};
        if(!L.s2b) {
            for(int node=0;node<L.nodes;node++)for(int j=0;j<6;j++) {
                const size_t *q=lay[j];
                char *dst=arena[q[0]]+size_t(slot)*q[3]*q[4]+(q[1]+node*q[2])*q[4];
                const char *src=L.shard[node][j]+size_t(ram)*q[2]*q[4];
                check(cudaMemcpyAsync(dst,src,q[2]*q[4],cudaMemcpyHostToDevice,stream));
            }
            return;
        }
        // s2b compressed scales: zero-copy DMA for weight pieces (0,1,4), decode scale pieces (2,3,5) into small pinned slab.
        for(int node=0;node<L.nodes;node++)for(int j:{0,1,4}) {
            const size_t *q=lay[j];
            char *dst=arena[q[0]]+size_t(slot)*q[3]*q[4]+(q[1]+node*q[2])*q[4];
            const char *src=L.shard[node][j]+size_t(ram)*q[2]*q[4];
            check(cudaMemcpyAsync(dst,src,q[2]*q[4],cudaMemcpyHostToDevice,stream));
        }
        const size_t s13_sz=2*I*(H/L.group),s2_sz=H*(I/L.group);
        const size_t s13_p=StageRing::up256(s13_sz),need=s13_p+StageRing::up256(s2_sz);
        int cur_dev=0;check(cudaGetDevice(&cur_dev));
        auto decode_into=[&](uint8_t *b13,uint8_t *b2) {
            for(int node=0;node<L.nodes;node++) {
                const size_t ng=IN*(H/L.group),nd=HN*(I/L.group);
                if(xtier_decode_scales(L.bridge->plan,ram,node,2,b13+size_t(node)*ng,ng)<0||
                   xtier_decode_scales(L.bridge->plan,ram,node,3,b13+(I+size_t(node)*IN)*(H/L.group),ng)<0||
                   xtier_decode_scales(L.bridge->plan,ram,node,5,b2+size_t(node)*nd,nd)<0)
                    throw std::runtime_error(xtier_last_error());
            }
        };
        if(cur_dev==copy_device) {
            std::lock_guard<std::mutex> lk(scale_stage.mu);
            if(scale_stage.ensure(need)) {
                const int idx=scale_stage.cursor;
                scale_stage.cursor=(idx+1)%ScaleStageRing::SLABS;
                if(scale_stage.used[idx])check(cudaEventSynchronize(scale_stage.ev[idx]));
                auto *b13=static_cast<uint8_t*>(scale_stage.raw)+size_t(idx)*scale_stage.slab_bytes;
                auto *b2=b13+s13_p;
                decode_into(b13,b2);
                check(cudaMemcpyAsync(arena[2]+size_t(slot)*s13_sz,b13,s13_sz,cudaMemcpyHostToDevice,stream));
                check(cudaMemcpyAsync(arena[3]+size_t(slot)*s2_sz,b2,s2_sz,cudaMemcpyHostToDevice,stream));
                check(cudaEventRecord(scale_stage.ev[idx],stream));
                scale_stage.used[idx]=true;
                return;
            }
        }
        std::vector<uint8_t> tmp(need);
        decode_into(tmp.data(),tmp.data()+s13_p);
        check(cudaMemcpyAsync(arena[2]+size_t(slot)*s13_sz,tmp.data(),s13_sz,cudaMemcpyHostToDevice,stream));
        check(cudaMemcpyAsync(arena[3]+size_t(slot)*s2_sz,tmp.data()+s13_p,s2_sz,cudaMemcpyHostToDevice,stream));
        check(cudaStreamSynchronize(stream));
    }
    // Coalesce 6*nodes NUMA shard copies into 4 bulk contiguous DMAs from a GPU-local pinned staging slab.
    bool should_coalesce(size_t bytes) const {
        return coalesce_mode>0||(coalesce_mode<0&&bytes<(size_t(4)<<20));
    }
    void upload_coalesced(PoolLayer &L,int ram,int slot,char *const *arena,cudaStream_t stream) {
        const size_t need=StageRing::layer_need(L);
        if(!should_coalesce(need)||!stage.ready||need>stage.slab_bytes) {
            upload(L,ram,slot,arena,stream);
            return;
        }
        const int idx=stage.cursor;
        stage.cursor=(idx+1)%StageRing::SLABS;
        if(stage.used[idx])check(cudaEventSynchronize(stage.ev[idx]));
        const size_t H=L.H,I=L.I,IN=I/L.nodes,HN=H/L.nodes;
        const size_t sz[4]={2*I*(H/L.wdiv),H*(I/L.wdiv),2*I*(H/L.group),H*(I/L.group)};
        char *buf=static_cast<char*>(stage.raw)+size_t(idx)*stage.slab_bytes;
        char *dst4[4]={
            buf,
            buf+StageRing::up256(sz[0]),
            buf+StageRing::up256(sz[0])+StageRing::up256(sz[1]),
            buf+StageRing::up256(sz[0])+StageRing::up256(sz[1])+StageRing::up256(sz[2]),
        };
        const size_t lay[6][4]={{0,0,IN,H/L.wdiv},{0,I,IN,H/L.wdiv},{2,0,IN,H/L.group},{2,I,IN,H/L.group},
                                {1,0,HN,I/L.wdiv},{3,0,HN,I/L.group}};
        for(int node=0;node<L.nodes;node++)for(int j=0;j<6;j++) {
            const size_t *q=lay[j];
            char *dst=dst4[q[0]]+(q[1]+node*q[2])*q[3];
            if(L.s2b&&(j==2||j==3||j==5)) {
                if(xtier_decode_scales(L.bridge->plan,ram,node,j,reinterpret_cast<uint8_t*>(dst),q[2]*q[3])<0)
                    throw std::runtime_error(xtier_last_error());
            } else {
                const char *src=L.shard[node][j]+size_t(ram)*q[2]*q[3];
                std::memcpy(dst,src,q[2]*q[3]);
            }
        }
        for(int a=0;a<4;a++)
            check(cudaMemcpyAsync(arena[a]+size_t(slot)*sz[a],dst4[a],sz[a],cudaMemcpyHostToDevice,stream));
        check(cudaEventRecord(stage.ev[idx],stream));
        stage.used[idx]=true;
    }
    struct Copy {PoolLayer *L;int in,slot,ram;uint32_t seq;};
    // RAM slots pinned for the copies in flight (cold experts): (seq, plan, RAM slot), released once landed
    struct Pin {uint32_t seq;void *plan;int ram;};
    std::vector<Pin> pins;
    void release_pins(uint32_t done) {
        size_t kept=0;
        for(auto &p:pins) {
            if(int32_t(done-p.seq)>=0)xtier_slot_unpin(p.plan,p.ram);
            else pins[kept++]=p;
        }
        pins.resize(kept);
    }
    uint32_t post(PoolLayer &L,int in,int slot) {
        int out=L.resident[slot];
        uint32_t seq=++next_seq;
        ring[seq%POOL_RING]=PoolCmd{L.layer,in,out,slot};
        __atomic_store_n(posted(),seq,__ATOMIC_RELEASE);
        if(out>=0)L.slot_of[out]=-1;
        L.resident[slot]=in;L.slot_of[in]=slot;L.busy[slot]=seq?seq:1;   // busy 0 is "no copy in flight"
        return seq;
    }
    // After the GPU acknowledged the evictions (next decode window): upload, then mark each command landed.
    void copy_after_applied(const std::vector<Copy> &todo) {
        if(todo.empty())return;
        const uint32_t last=todo.back().seq;
        while(int32_t(__atomic_load_n(applied(),__ATOMIC_ACQUIRE)-last)<0) {
            if(quit)return;
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        if(coalesce_mode!=0&&!stage.tried) {
            size_t max_need=0;
            for(auto &L:layers)if(L)max_need=std::max(max_need,StageRing::layer_need(*L));
            if(should_coalesce(max_need))stage.ensure(max_need,copy_device);
            else stage.tried=true;
        }
        for(auto &c:todo) {
            upload_coalesced(*c.L,c.ram,c.slot,c.L->arena,copy);
            driver(cuStreamWriteValue32(reinterpret_cast<CUstream>(copy),dev_seqs+32*4,c.seq,0));
        }
    }
    void publish_prestash(PoolLayer &L,const std::vector<float> *u_ptr) {
        if(prestash_k<=0)return;
        const int cap=std::min(prestash_k,16);
        std::pair<float,int> best[16];
        int n=0;
        auto push=[&](float sc,int e){
            if(n<cap){best[n++]={sc,e};if(n==cap)std::sort(best,best+n,[](auto&a,auto&b){return a.first>b.first;});}
            else if(sc>best[cap-1].first){best[cap-1]={sc,e};for(int j=cap-1;j>0&&best[j].first>best[j-1].first;--j)std::swap(best[j],best[j-1]);}
        };
        const float E_f=float(std::max(1,L.E));
        for(int e=0;e<L.E;e++) {
            if(L.slot_of[e]>=0||(L.g2_table&&L.g2_table[e].load(std::memory_order_relaxed)>=0))continue;
            float sc=u_ptr?(*u_ptr)[e]:0.f;
            if(!L.seed_rank.empty()&&L.seed_rank[e]>=0)sc+=0.05f*(1.f-float(L.seed_rank[e])/E_f);
            if(sc>0.f)push(sc,e);
        }
        if(n<cap)std::sort(best,best+n,[](auto&a,auto&b){return a.first>b.first;});
        uint32_t v=L.prestash_seq.load(std::memory_order_relaxed);
        L.prestash_seq.store(v+1,std::memory_order_release);
        for(int i=0;i<n;i++)L.prestash_ids[i]=best[i].second;
        L.prestash_n=n;
        L.prestash_seq.store(v+2,std::memory_order_release);
    }
    int get_prestash(int layer,int32_t *out,int cap) {
        if(layer<0||size_t(layer)>=layers.size()||!layers[layer])return 0;
        auto *L=layers[layer].get();
        for(int tries=0;tries<4;tries++) {
            uint32_t v0=L->prestash_seq.load(std::memory_order_acquire);
            if(v0&1)continue;
            int n=std::min(L->prestash_n,std::min(cap,16));
            for(int i=0;i<n;i++)out[i]=L->prestash_ids[i];
            std::atomic_thread_fence(std::memory_order_acquire);
            if(L->prestash_seq.load(std::memory_order_relaxed)==v0)return n;
        }
        return 0;
    }
    int layer_count() const{return int(layers.size());}
    void round() {
        struct Swap {float gain;int layer,in,slot;bool empty;};
        std::vector<Swap> swaps_round;
        std::vector<std::vector<float>> u;
        std::vector<std::vector<uint8_t>> dk,sk;
        std::vector<double> lat;
        double sum_lat=0.0,max_lat=0.0;int n_lat=0;
        const bool warm=warm_left.load(std::memory_order_relaxed)>0;
        if(warm)warm_left.fetch_sub(1,std::memory_order_relaxed);
        double hf=-1.0,hs=-1.0;
        bool burst=false;
        {
            std::lock_guard<std::mutex> lock(mu);
            hf=hit_fast;hs=hit_slow;
            const bool shift_now=tinylfu&&!warm&&burst_left==0&&burst_cooldown==0&&rounds>=12&&hf>=0.0
                                 &&((hs-hf>=0.055)||hf<0.58);
            if(shift_now){burst_left=12;burst_cooldown=20;bursts++;}
            if(burst_left>0&&hf>=0.68&&(hs-hf)<=0.015)burst_left=0;
            burst=burst_left>0;
            if(burst)burst_left--;
            else if(burst_cooldown>0)burst_cooldown--;
            const bool do_age=tinylfu&&((rounds>0&&(rounds%64==0))||shift_now);
            for(auto &L:layers) {
                if(!L){u.emplace_back();dk.emplace_back();sk.emplace_back();lat.push_back(0.0);continue;}
                if(do_age) {
                    for(auto &v:L->sketch)v>>=1;
                    std::fill(L->doorkeeper.begin(),L->doorkeeper.end(),uint8_t(0));
                }
                u.push_back(L->usage);
                dk.push_back(L->doorkeeper);
                sk.push_back(L->sketch);
                lat.push_back(L->cpu_us_ema);
                sum_lat+=L->cpu_us_ema;max_lat=std::max(max_lat,L->cpu_us_ema);n_lat++;
            }
        }
        const double avg_lat=n_lat>0?std::max(1.0,sum_lat/n_lat):250.0;
        const uint32_t done=__atomic_load_n(landed(),__ATOMIC_ACQUIRE);
        release_pins(done);
        std::vector<std::pair<float,int>> cand,vict;
        size_t n_empty=0;
        for(size_t l=0;l<layers.size();l++) {
            auto *L=layers[l].get();if(!L)continue;
            cand.clear();vict.clear();
            const bool slow_guard=tinylfu&&!warm&&!burst&&gpu_guard_us>0.0&&max_lat>gpu_guard_us*1.25
                                  &&lat[l]<gpu_guard_us&&lat[l]<0.7*max_lat;
            const double lat_w=tinylfu?std::max(0.25,std::min(4.0,lat[l]/avg_lat)):1.0;
            const int A=L->active.load(std::memory_order_acquire);
            bool has_empty=false;
            for(int s=0;s<A;s++) {
                if(L->busy[s]&&int32_t(L->busy[s]-done)>0)continue;   // its copy has not landed yet
                L->busy[s]=0;
                if(L->resident[s]<0){has_empty=true;vict.emplace_back(-1.f,s);continue;}
                if(slow_guard)continue;
                if(tinylfu&&!warm&&!burst&&rounds<L->slot_until[s])continue;   // slot cooldown
                vict.emplace_back(u[l][L->resident[s]],s);
            }
            if(vict.empty())continue;
            const float E_f=float(std::max(1,L->E));
            for(int e=0;e<L->E;e++) {
                if(L->slot_of[e]>=0||(L->g2_table&&L->g2_table[e].load(std::memory_order_relaxed)>=0))continue;
                float ue=u[l][e];
                if(has_empty) {
                    // Seed-prioritized elastic fill: populate freshly expanded slots with top profile experts + live hits.
                    float seed_bonus=(!L->seed_rank.empty()&&L->seed_rank[e]>=0)?(0.5f+0.4f*(1.f-float(L->seed_rank[e])/E_f)):0.f;
                    float eff=ue+seed_bonus;
                    if(eff<0.5f)continue;
                    cand.emplace_back(eff,e);
                    continue;
                }
                if(ue<(burst?1.5f:2.f))continue;
                // W-TinyLFU Doorkeeper: reject one-hit wonders for non-empty evictions unless warm or domain-shift burst.
                if(tinylfu&&!warm&&!burst&&sk[l][e]==0&&ue<6.f)continue;
                cand.emplace_back(ue,e);
            }
            if(cand.empty())continue;
            size_t nc=std::min(cand.size(),vict.size());
            std::partial_sort(cand.begin(),cand.begin()+nc,cand.end(),[](auto&a,auto&b){return a.first>b.first;});
            std::partial_sort(vict.begin(),vict.begin()+nc,vict.end(),[](auto&a,auto&b){return a.first<b.first;});
            for(size_t i=0;i<nc;i++) {
                const float cu=cand[i].first,vu=vict[i].first;
                const int ce=cand[i].second,vs=vict[i].second;
                if(vu<0.f) {
                    swaps_round.push_back({1e6f+cu,int(l),ce,vs,true});
                    n_empty++;
                    continue;
                }
                if(tinylfu&&!warm&&!burst) {
                    if(cu<2.f)break;
                    if(sk[l][ce]==0&&cu<6.f)continue;
                    if(cu<vu*ratio+bias)continue;
                    const int ve=L->resident[vs];
                    const bool shift_escape=(cu>=vu*1.8f+1.5f);
                    if(ve>=0&&sk[l][ce]<sk[l][ve]&&!shift_escape)continue;
                    swaps_round.push_back({float((cu-vu)*lat_w),int(l),ce,vs,false});
                } else if(tinylfu&&burst) {
                    if(cu<vu*1.15f+0.5f)continue;
                    swaps_round.push_back({float((cu-vu)*lat_w),int(l),ce,vs,false});
                } else {
                    if(cu<vu+min_gain)break;
                    swaps_round.push_back({float((cu-vu)*lat_w),int(l),ce,vs,false});
                }
            }
        }
        std::sort(swaps_round.begin(),swaps_round.end(),[](const Swap&a,const Swap&b){return a.gain>b.gain;});
        const size_t full_cap=size_t(std::max(0,budget*every));
        const size_t steady_cap=(tinylfu&&round_cap>0)?size_t(round_cap):full_cap;
        const size_t active_cap=burst?std::max(steady_cap,std::min(size_t(48),full_cap)):steady_cap;
        size_t limit=warm?size_t(std::max(0,warm_budget)):std::max(active_cap,std::min(n_empty,full_cap));
        // never more commands in flight than the ring holds
        uint32_t applied_now=__atomic_load_n(applied(),__ATOMIC_ACQUIRE);
        size_t room=POOL_RING/2>next_seq-applied_now?POOL_RING/2-(next_seq-applied_now):0;
        limit=std::min(limit,room);
        if(swaps_round.size()>limit)swaps_round.resize(limit);
        std::vector<Copy> todo;
        for(auto &s:swaps_round) {
            auto *L=layers[s.layer].get();
            // the RAM slot the copy reads, kept until it lands; an expert not in RAM (cold experts) is not swapped in
            const int ram=xtier_slot_pin(L->bridge->plan,s.in);
            if(ram<0)continue;
            const uint32_t seq=post(*L,s.in,s.slot);
            if(tinylfu)L->slot_until[s.slot]=rounds+(burst?1:cooldown_rounds);
            todo.push_back({L,s.in,s.slot,ram,seq});
            pins.push_back({seq,L->bridge->plan,ram});
        }
        {std::lock_guard<std::mutex> lock(mu);for(auto &L:layers)if(L)for(auto &v:L->usage)v*=decay;}
        if(prestash_k>0) {
            for(size_t l=0;l<layers.size();l++)if(layers[l])publish_prestash(*layers[l],&u[l]);
        }
        swaps+=long(todo.size());rounds++;
        copy_after_applied(todo);
    }
    void start() {
        if(running)return;
        if(const char *v=std::getenv("XTIER_CACHE_TINYLFU"))tinylfu=std::string(v)!="0";
        if(const char *v=std::getenv("XTIER_CACHE_COALESCE_DMA"))coalesce_mode=(std::string(v)=="0")?0:1;
        if(const char *v=std::getenv("XTIER_CACHE_COOLDOWN"))cooldown_rounds=std::max(0,std::stoi(v));
        if(const char *v=std::getenv("XTIER_CACHE_ROUND_CAP"))round_cap=std::max(0,std::stoi(v));
        if(const char *v=std::getenv("XTIER_CACHE_RATIO"))ratio=std::max(1.f,std::stof(v));
        if(const char *v=std::getenv("XTIER_CACHE_BIAS"))bias=std::max(0.f,std::stof(v));
        if(const char *v=std::getenv("XTIER_CACHE_GPU_GUARD_US"))gpu_guard_us=std::max(0.0,std::stod(v));
        if(const char *v=std::getenv("XTIER_PRESTASH_K"))prestash_k=std::max(0,std::min(16,std::stoi(v)));
        if(prestash_k>0)for(auto &L:layers)if(L)publish_prestash(*L,nullptr);
        int lo=0,hi=0;check(cudaDeviceGetStreamPriorityRange(&lo,&hi));
        check(cudaStreamCreateWithPriority(&copy,cudaStreamNonBlocking,lo));   // lowest priority
        running=true;
        // The policy thread uploads with the CUDA runtime and driver: give it this caller's device
        // (one process per tensor-parallel rank, each on its own GPU; a new thread starts on device 0).
        int device=0;check(cudaGetDevice(&device));
        copy_device=device;
        worker=std::thread([this,device]{
            if(cudaSetDevice(device)!=cudaSuccess){std::fprintf(stderr,"[xtier] XTier cache policy stopped: cannot select device %d\n",device);return;}
            for(;;) {
                std::unique_lock<std::mutex> lock(mu);
                cv.wait(lock);
                if(quit)return;
                lock.unlock();
                std::unique_lock<std::timed_mutex> rl(round_mu);
                if(paused.load(std::memory_order_acquire))continue;
                try{round();}
                catch(const std::exception &e){std::fprintf(stderr,"[xtier] XTier cache policy stopped: %s\n",e.what());return;}
            }
        });
        worker.detach();   // runs until the process exits (copies may wait on a stopped decode stream)
    }
};
PoolManager &pool_manager(){static PoolManager *m=new PoolManager();return *m;}

// ---- Second GPU as a hot expert pool (XTIER_GPU2_SLOTS, cache/second.py) -----------------------------------------
// The dispatcher splits a call before the CPU starts: routes the first GPU left to the CPU and this GPU holds get -1
// and go to a graph captured per layer and shape, whose kernels read the control block and x from pinned host memory
// (not the copy engine: the policy's uploads occupy it), run the pool kernels and write the part to host memory, then
// a flag; the part joins the CPU output before the mailbox answer. The GPUs hold different experts: the first GPU's
// policy leaves this one's experts alone, and this one's evicts first what the first has taken before.
// Calls are serial (one dispatcher), so one control block serves every layer. The residency table lives on the host.
struct G2Control {int32_t rslot[128],list[128],expert[128];float routing[128];};   // then x: BF16 [MAX_SLOT_M, H]
// (cache/second.py stages 8 rows of it: with the second GPU backend/method.py keeps the slots at 8 tokens)
static_assert(sizeof(G2Control)==2048,"cache/second.py CONTROL");
struct G2Layer {
    PoolLayer *L=nullptr;
    int S=0,k=0;
    std::unique_ptr<std::atomic<int32_t>[]> table;   // expert -> slot, -1 = not here
    std::vector<int> resident;                       // slot -> expert, -1 = empty (policy thread)
    char *arena[4]{};
    cudaGraphExec_t exec[MAX_SLOT_M]{};
};
struct G2State {
    int device=-1,H=0;
    cudaStream_t stream=nullptr,copy=nullptr;
    G2Control *control=nullptr;float *out=nullptr;uint32_t *flag=nullptr;CUdeviceptr device_flag=0;
    std::atomic<uint64_t> calls{0};   // odd from the first table read of a call to its graph's end
    std::vector<G2Layer*> layers;
    int budget=64;float min_gain=.25f,min_use=.5f;
    // Balance (XTIER_GPU2_BALANCE=1, default): at most `cap` experts per call here, the others stay with the CPU. A
    // call ends with the later of the two: every 256 calls the cap goes down when this GPU was last in most of them,
    // up when the CPU was. So a slow GPU or a fast CPU never makes a call later than it needs to be.
    bool balance=true;int cap=128,window=0,late=0,peak=0;
    std::atomic<long> swaps{0};
    double n=0,routes=0,launch=0,total=0,wait=0;   // dispatcher thread: since the last log line
    std::chrono::steady_clock::time_point start;
};
G2State &g2_state(){static G2State *g=new G2State();return *g;}
// Dispatcher thread, before the CPU reads the routes. True: a graph runs and g2_finish must follow.
// Called from execute, which is noexcept: a driver error here ends the process (its message is the exception's), on
// purpose: the routes of this call are already taken from the CPU, a result without them would be wrong.
bool g2_launch(Slot *s) {
    G2Layer *g=s->owner->g2;
    if(!g)return false;
    const int m=s->m,n=m*s->k;
    const cudaGraphExec_t exec=__atomic_load_n(&g->exec[m-1],__ATOMIC_ACQUIRE);
    if(!exec||g->k!=s->k)return false;
    auto &G=g2_state();
    static thread_local bool selected=false;
    if(!selected){check(cudaSetDevice(G.device));selected=true;}
    auto *c=G.control;
    int used=0;
    G.calls.fetch_add(1);
    for(int i=0;i<n;i++) {
        int rank=-1;
        const int e=s->ids[i];
        if(e>=0) {
            const int slot=g->table[e].load();
            if(slot>=0) {
                for(int j=0;j<used;j++)if(c->list[j]==slot){rank=j;break;}
                if(rank<0&&used<G.cap){c->list[used]=slot;c->expert[used]=e;rank=used++;}
                if(rank>=0)s->ids[i]=-1;
            }
        }
        c->rslot[i]=rank;
    }
    if(!used){G.calls.fetch_add(1);return false;}
    G.peak=std::max(G.peak,used);
    for(int i=used;i<n;i++)c->list[i]=-1;
    std::memcpy(c->routing,s->routing,size_t(n)*4);
    std::memcpy(c+1,s->x,size_t(m)*s->H*2);
    __atomic_store_n(G.flag,0,__ATOMIC_RELAXED);
    G.start=std::chrono::steady_clock::now();
    check(cudaGraphLaunch(exec,G.stream));
    G.n++;G.routes+=used;
    G.launch+=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-G.start).count();
    return true;
}
void g2_finish(Slot *s) {
    auto &G=g2_state();
    const auto cpu_done=std::chrono::steady_clock::now();
    if(G.balance) {
        G.late+=!__atomic_load_n(G.flag,__ATOMIC_ACQUIRE);
        if(++G.window>=256) {
            if(G.late>154)G.cap=std::max(std::min(G.cap,G.peak)-1,1);   // this GPU last in over 60% of the calls
            else if(G.late<102)G.cap=std::min(G.cap+1,128);               // in under 40%
            G.window=G.late=G.peak=0;
        }
    }
    while(!__atomic_load_n(G.flag,__ATOMIC_ACQUIRE))_mm_pause();
    const auto end=std::chrono::steady_clock::now();
    G.wait+=std::chrono::duration<double,std::micro>(end-cpu_done).count();
    G.total+=std::chrono::duration<double,std::micro>(end-G.start).count();
    const size_t cells=size_t(s->m)*s->H;
    for(size_t i=0;i<cells;i++)s->out[i]+=G.out[i];
    G.calls.fetch_add(1);
}
// Policy thread of the second GPU, after each round of the first one: the most routed experts in neither GPU replace
// this GPU's coldest (first of all those the first GPU has taken over). Out of the table first, then wait for a call
// that may have read the table before; upload on a low-priority stream; into the table when landed.
void g2_policy() {
    auto &G=g2_state();auto &pm=pool_manager();
    try {
        check(cudaSetDevice(G.device));
        int lo=0,hi=0;check(cudaDeviceGetStreamPriorityRange(&lo,&hi));
        check(cudaStreamCreateWithPriority(&G.copy,cudaStreamNonBlocking,lo));
        struct Swap {float gain;G2Layer *g;int in,slot,ram;};
        std::vector<Swap> todo;
        std::vector<float> u;
        std::vector<std::pair<float,int>> cand,vict;
        long seen=0;
        for(;;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            const long now=__atomic_load_n(&pm.rounds,__ATOMIC_ACQUIRE);
            if(now==seen)continue;
            seen=now;
            todo.clear();
            for(auto *g:G.layers) {
                auto &L=*g->L;
                {std::lock_guard<std::mutex> lock(pm.mu);u=L.usage;}
                cand.clear();vict.clear();
                for(int e=0;e<L.E;e++)if(u[e]>=G.min_use&&L.slot_of[e]<0&&g->table[e].load(std::memory_order_relaxed)<0)cand.emplace_back(u[e],e);
                if(cand.empty())continue;
                for(int s=0;s<g->S;s++) {
                    const int e=g->resident[s];
                    vict.emplace_back(e<0?-2.f:L.slot_of[e]>=0?-1.f:u[e],s);
                }
                const size_t nc=std::min(cand.size(),vict.size());
                std::partial_sort(cand.begin(),cand.begin()+nc,cand.end(),[](auto&a,auto&b){return a.first>b.first;});
                std::partial_sort(vict.begin(),vict.begin()+nc,vict.end(),[](auto&a,auto&b){return a.first<b.first;});
                for(size_t i=0;i<nc;i++) {
                    if(cand[i].first<vict[i].first+G.min_gain)break;
                    todo.push_back({cand[i].first-vict[i].first,g,cand[i].second,vict[i].second,-1});
                }
            }
            if(todo.empty())continue;
            std::sort(todo.begin(),todo.end(),[](const Swap&a,const Swap&b){return a.gain>b.gain;});
            if(todo.size()>size_t(G.budget))todo.resize(G.budget);
            for(auto &t:todo) {
                t.ram=xtier_slot_pin(t.g->L->bridge->plan,t.in);
                if(t.ram<0)continue;
                const int out=t.g->resident[t.slot];
                if(out>=0)t.g->table[out].store(-1);
                t.g->resident[t.slot]=-1;
            }
            const uint64_t c=G.calls.load();
            if(c&1)while(G.calls.load()==c)_mm_pause();
            for(auto &t:todo)if(t.ram>=0)pm.upload(*t.g->L,t.ram,t.slot,t.g->arena,G.copy);
            check(cudaStreamSynchronize(G.copy));
            for(auto &t:todo)if(t.ram>=0) {
                t.g->table[t.in].store(t.slot);t.g->resident[t.slot]=t.in;
                xtier_slot_unpin(t.g->L->bridge->plan,t.ram);
                G.swaps.fetch_add(1,std::memory_order_relaxed);
            }
        }
    }catch(const std::exception &e){std::fprintf(stderr,"[xtier] second GPU policy stopped: %s\n",e.what());}
}

void CUDART_CB execute(void *p) noexcept {
    auto *s=static_cast<Slot*>(p);auto *b=s->owner;
    // Test hook for the watchdog only; unset in normal use.
    static const long stall_us=[]{const char *v=std::getenv("XTIER_DEBUG_STALL_US");return v?std::strtol(v,nullptr,0):0L;}();
    if(stall_us)std::this_thread::sleep_for(std::chrono::microseconds(stall_us));
    timespec real{};if(trace_file())clock_gettime(CLOCK_REALTIME,&real);
    const bool second=g2_launch(s);
    auto begin=std::chrono::steady_clock::now();
    // Tokens whose route ids are -1 were skipped on the GPU (XTIER_ACTIVE_FLAGS: e.g. a truncated
    // speculative verify): compute only the others, in order, and return zero rows for them.
    const int m=s->m,k=s->k,H=s->H;
    // A token is computed when any of its routes is >= 0: with the expert pool, routes served by the
    // GPU are -1 too, and a token whose routes are all on the GPU gets a zero CPU row.
    auto live=[&](int t){for(int q=0;q<k;q++)if(s->ids[t*k+q]>=0)return true;return false;};
    int active=0;bool holes=false;
    for(int t=0;t<m;t++)if(live(t)){holes|=active!=t;active++;}
    int rc=0;
    // xtier_forward_decode: the decode path's forward (XTIER_TAIL_SKIP applies to these calls only)
    if(active==m)rc=xtier_forward_decode(b->plan,m,k,s->x,s->ids,s->routing,s->out);
    else if(!holes) {
        if(active)rc=xtier_forward_decode(b->plan,active,k,s->x,s->ids,s->routing,s->out);
        std::fill(s->out+size_t(active)*H,s->out+size_t(m)*H,0.f);
    } else {
        s->cx.resize(size_t(m)*H);s->cids.resize(m*k);s->croute.resize(m*k);s->cout.resize(size_t(m)*H);
        int n=0;
        for(int t=0;t<m;t++)if(live(t)) {
            std::copy(s->x+size_t(t)*H,s->x+size_t(t+1)*H,s->cx.data()+size_t(n)*H);
            std::copy(s->ids+t*k,s->ids+(t+1)*k,s->cids.data()+n*k);
            std::copy(s->routing+t*k,s->routing+(t+1)*k,s->croute.data()+n*k);n++;
        }
        rc=xtier_forward_decode(b->plan,n,k,s->cx.data(),s->cids.data(),s->croute.data(),s->cout.data());
        n=0;
        for(int t=0;t<m;t++) {
            float *row=s->out+size_t(t)*H;
            if(live(t)){std::copy(s->cout.data()+size_t(n)*H,s->cout.data()+size_t(n+1)*H,row);n++;}
            else std::fill(row,row+H,0.f);
        }
    }
    double phases[2]{};
    if(rc>=0)xtier_last_timings(b->plan,phases);
    double wall=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-begin).count();
    if(rc<0) {
        // The step's experts could not be computed (a cold read that failed, say). A CUDA graph replay never looks at a
        // return code: the model would go on with made-up outputs. Stop, as the row tables and the watchdog do
        // (2026-11-10 audit R7; before, the output was set to NaN and only the next call outside a graph failed).
        std::fprintf(stderr,"[xtier] FATAL: CPU forward failed in a decode call (m=%d k=%d): %s; aborting\n",
                     s->m,s->k,xtier_last_error());
        std::fflush(stderr);
        b->failed.store(1,std::memory_order_release);
        std::abort();
    }
    if(second)g2_finish(s);
    if(s->shadow) {
        double d2=0,r2=0,mx=0,bad=0;
        for(int i=0;i<s->m*s->H;i++) {
            double a=s->out[i],r=s->reference[i],d=a-r;
            if(!std::isfinite(a)||!std::isfinite(r)){bad++;continue;}
            d2+=d*d;r2+=r*r;mx=std::max(mx,std::abs(d));
        }
        std::lock_guard<std::mutex> lock(b->stats_mutex);
        auto &t=b->stats;t[0]++;t[1]+=s->m*s->H;t[2]+=d2;t[3]+=r2;
        t[4]=std::max(t[4],mx);t[5]=std::max(t[5],std::sqrt(d2/std::max(r2,1e-30)));t[6]+=bad;
    } else {
        std::lock_guard<std::mutex> lock(b->stats_mutex);b->stats[0]++;b->stats[1]+=s->m*s->H;
    }
    if(rc>=0&&active>0) {
        std::lock_guard<std::mutex> lock(b->stats_mutex);
        double *t=b->timing.data()+4*(active-1);t[0]++;t[1]+=wall;t[2]+=phases[0];t[3]+=phases[1];
    }
    const bool pool=b->pool.load(std::memory_order_relaxed)!=0;
    if(pool) {
        // distinct experts of the call (original routes; skipped tokens are -1) and how many the GPU served
        int seen[MAX_SLOT_M*16],n=0,hit=0;
        for(int i=0;i<m*k;i++) {
            int e=s->orig[i];if(e<0)continue;
            bool dup=false;for(int j=0;j<n;j++)if(seen[j]==e){dup=true;break;}
            if(dup)continue;
            seen[n++]=e;if(s->ids[i]<0)hit++;
        }
        {std::lock_guard<std::mutex> lock(b->stats_mutex);auto &ps=b->pool_stats;ps[0]++;ps[1]+=n;ps[2]+=hit;}
        if(b->pool_layer>=0)pool_manager().observe(b->pool_layer,s->orig,m*k,seen,n,hit,wall);
        static const long every=[]{const char *v=std::getenv("XTIER_CACHE_LOG");return v?std::strtol(v,nullptr,0):0L;}();
        static double win_n=0,win_hit=0,win_wall=0,win_calls=0;static long windows=0;
        win_n+=n;win_hit+=hit;win_wall+=wall;win_calls++;
        if(every>0&&b->index==0&&++windows%every==0) {
            auto &pm=pool_manager();
            char slots[48]="";
            for(auto &L:pm.layers)if(L&&L->elastic){std::snprintf(slots,sizeof slots,", +%d of +%d slots",L->active.load()-L->base,L->S-L->base);break;}
            char ps_buf[64]="";
            const long pc=pm.prestash_calls.load(std::memory_order_relaxed);
            if(pc>0)std::snprintf(ps_buf,sizeof ps_buf,", prestash %ld (abort %.0f%%)",pc,100.0*pm.prestash_aborts.load(std::memory_order_relaxed)/std::max(pc,1L));
            std::fprintf(stderr,"[xtier] XTier cache: %ld windows, hit %.3f, %.1f distinct experts and %.0f us CPU per layer call; %ld swaps in %ld rounds so far, %ld prompts%s%s\n",
                         every,win_hit/std::max(win_n,1.0),win_n/std::max(win_calls,1.0),win_wall/std::max(win_calls,1.0),pm.swaps,pm.rounds,pm.prompts,slots,ps_buf);
            win_n=win_hit=win_wall=win_calls=0;
            // XTIER_TAIL_SKIP (the engine's counts, summed over the layers; their forwards all run on this thread)
            static double tail_last[3]{};
            double tail_now[3]{};
            for(auto &L:pm.layers)if(L&&L->bridge){double t[3]{};xtier_tail_stats(L->bridge->plan,t);for(int j=0;j<3;j++)tail_now[j]+=t[j];}
            if(tail_now[0]>tail_last[0]) {
                const double calls=tail_now[0]-tail_last[0],seen=tail_now[1]-tail_last[1],out=tail_now[2]-tail_last[2];
                static const char *keep=std::getenv("XTIER_TAIL_SKIP");   // K/N (the engine counts only when it is set)
                std::fprintf(stderr,"[xtier] tail skip %s: %ld windows, %.2f of %.2f CPU experts per layer call left out (%.1f%%)\n",
                             keep?keep:"?",every,out/calls,seen/calls,100.*out/std::max(seen,1.0));
                std::copy(tail_now,tail_now+3,tail_last);
            }
            auto &G=g2_state();
            if(G.device>=0&&G.n>0) {
                std::fprintf(stderr,"[xtier] second GPU: %.0f%% of calls, %.1f experts, %.0f us launch, %.0f us total, %.0f us waited for after the CPU; cap %d; %ld swaps so far\n",
                             100.*G.n/std::max(double(every)*std::max(pm.layers.size(),size_t(1)),1.0),G.routes/G.n,G.launch/G.n,G.total/G.n,G.wait/G.n,G.cap,G.swaps.load());
                G.n=G.routes=G.launch=G.total=G.wait=0;
            }
        }
    }
    if(std::FILE *f=trace_file()) {
        static uint32_t seq=0;
        TraceHead h{uint64_t(real.tv_sec)*1000000000ull+uint64_t(real.tv_nsec),uint32_t(wall*1e3),
                    uint32_t(phases[0]*1e3),uint32_t(phases[1]*1e3),uint16_t(b->index),uint8_t(m),uint8_t(k),
                    int16_t(rc),uint8_t(active),0,seq++};
        std::fwrite(&h,sizeof h,1,f);std::fwrite(pool?s->orig:s->ids,4,size_t(m)*k,f);
    }
}

Dispatcher::Dispatcher() {
    int cpu=-1;
    if(const char *v=std::getenv("XTIER_PROBE_DISPATCH_CPU")) {
        cpu=std::stoi(v);
    } else {
        // Pick the highest CPU allowed by the current affinity mask so <=80-CPU hosts
        // and restricted containers work out of the box without XTIER_PROBE_DISPATCH_CPU.
        cpu_set_t allowed;
        CPU_ZERO(&allowed);
        if(sched_getaffinity(0,sizeof(allowed),&allowed)==0) {
            for(int i=CPU_SETSIZE-1;i>=0;--i) {
                if(CPU_ISSET(i,&allowed)){cpu=i;break;}
            }
        }
        if(cpu<0) {
            long n=sysconf(_SC_NPROCESSORS_ONLN);
            cpu=n>0?static_cast<int>(n-1):0;
        }
    }
    // The caller's own mask may exclude this CPU (e.g. a pinned scheduler thread);
    // the dispatcher thread sets its affinity itself and reports rejection below.
    if(cpu<0||cpu>=CPU_SETSIZE)throw std::runtime_error("Dispatcher CPU unavailable");
    long idle_ms=100,idle_sleep_us=50;
    if(const char *v=std::getenv("XTIER_DISPATCH_IDLE_MS"))idle_ms=std::stol(v);
    if(const char *v=std::getenv("XTIER_DISPATCH_IDLE_SLEEP_US"))idle_sleep_us=std::stol(v);
    std::atomic<int> ready{0};
    worker=std::thread([this,cpu,idle_ms,idle_sleep_us,&ready]{
        cpu_set_t set;CPU_ZERO(&set);CPU_SET(cpu,&set);
        if(pthread_setaffinity_np(pthread_self(),sizeof(set),&set)){ready.store(-1);return;}
        ready.store(1,std::memory_order_release);
        auto active=std::chrono::steady_clock::now();
        bool trace_dirty=false;
        const timespec nap{0,idle_sleep_us*1000};
        const int prestash_k=[]{const char *v=std::getenv("XTIER_PRESTASH_K");return v?std::max(0,std::min(16,std::stoi(v))):0;}();
        while(!quit.load(std::memory_order_relaxed)) {
            bool served=false;
            {
                // Serializes registration/removal with every dereference: no
                // stale slots during close, and no locks held by a CUDA callback.
                std::lock_guard<std::mutex> lock(mutex);
                Slot *last_served=nullptr;
                for(auto *s:slots)if(__atomic_load_n(s->mailbox,__ATOMIC_ACQUIRE)==1) {
                    busy_since.store(std::chrono::steady_clock::now().time_since_epoch().count(),std::memory_order_relaxed);
                    execute(s);
                    busy_since.store(0,std::memory_order_relaxed);
                    // x86 coherent WB host memory. Publish only after all worker
                    // output stores and stats complete; GPU then copies output.
                    __atomic_store_n(s->mailbox,2,__ATOMIC_RELEASE);
                    served=true;
                    last_served=s;
                }
                if(last_served&&prestash_k>0&&last_served->m>=18&&last_served->owner->pool_layer>=0&&!last_served->shadow) {
                    Slot *ns=last_served->next_slot;
                    auto &pm=pool_manager();
                    if(!ns) {
                        const int n_layers=pm.layer_count();
                        if(n_layers>1) {
                            const int target_layer=(last_served->owner->pool_layer+1)%n_layers;
                            for(auto *cand:slots) {
                                if(cand->owner->pool_layer==target_layer&&cand->stream==last_served->stream&&
                                   cand->m==last_served->m&&cand->k==last_served->k&&!cand->shadow) {
                                    ns=cand;last_served->next_slot=cand;break;
                                }
                            }
                        }
                    }
                    if(ns&&__atomic_load_n(ns->mailbox,__ATOMIC_ACQUIRE)==0) {
                        int32_t ids[16];
                        int cnt=pm.get_prestash(ns->owner->pool_layer,ids,prestash_k);
                        if(cnt>0) {
                            int ab=xtier_prestash_l3(ns->owner->plan,ids,cnt,ns->mailbox,last_served->mailbox);
                            pm.prestash_calls.fetch_add(1,std::memory_order_relaxed);
                            if(ab>0)pm.prestash_aborts.fetch_add(1,std::memory_order_relaxed);
                        }
                    }
                }
            }
            if(idle_ms>0) {
                // Full-rate polling while tokens are flowing; after idle_ms without a
                // request, poll every idle_sleep_us instead of burning the SMT sibling.
                auto now=std::chrono::steady_clock::now();
                if(served){active=now;trace_dirty=true;}
                else if(now-active>std::chrono::milliseconds(idle_ms)) {
                    if(trace_dirty){if(std::FILE *f=trace_file())std::fflush(f);trace_dirty=false;}
                    nanosleep(&nap,nullptr);continue;
                }
            }
            _mm_pause();
        }
    });
    while(!ready.load(std::memory_order_acquire))_mm_pause();
    if(ready.load()<0){worker.join();throw std::runtime_error("Dispatcher affinity rejected");}
    long timeout_s=60;
    if(const char *v=std::getenv("XTIER_CPU_TIMEOUT_S"))timeout_s=std::stol(v);
    if(timeout_s>0)watchdog=std::thread([this,timeout_s]{
        // The GPU stream waits on the mailbox without a timeout. Turn a stuck CPU call
        // or an unserved request into an immediate, logged abort instead of a silent
        // hang until the framework watchdog (default 1200 s).
        const int64_t limit=int64_t(timeout_s)*1000000000;
        while(!quit.load(std::memory_order_relaxed)) {
            for(int i=0;i<10&&!quit.load(std::memory_order_relaxed);i++)std::this_thread::sleep_for(std::chrono::milliseconds(100));
            int64_t now=std::chrono::steady_clock::now().time_since_epoch().count();
            int64_t busy=busy_since.load(std::memory_order_relaxed);
            const char *what=nullptr;
            if(busy&&now-busy>limit)what="a CPU expert call is still running";
            else if(std::unique_lock<std::mutex> lock(mutex,std::try_to_lock);lock.owns_lock()) {
                for(auto *s:slots) {
                    if(__atomic_load_n(s->mailbox,__ATOMIC_ACQUIRE)!=1){s->pending_since=0;continue;}
                    if(!s->pending_since)s->pending_since=now;
                    else if(now-s->pending_since>limit)what="a GPU request is waiting unserved";
                }
            }
            if(what) {
                std::fprintf(stderr,"[xtier] FATAL: %s for more than %ld s (XTIER_CPU_TIMEOUT_S); aborting\n",what,timeout_s);
                std::fflush(stderr);std::abort();
            }
        }
    });
}
Dispatcher::~Dispatcher(){quit.store(true);if(worker.joinable())worker.join();if(watchdog.joinable())watchdog.join();}
void Dispatcher::add(Slot *s){std::lock_guard<std::mutex> lock(mutex);slots.push_back(s);}
void Dispatcher::remove(Slot *s){std::lock_guard<std::mutex> lock(mutex);for(auto *x:slots)if(x->next_slot==s)x->next_slot=nullptr;slots.erase(std::remove(slots.begin(),slots.end(),s),slots.end());}
std::shared_ptr<Dispatcher> get_dispatcher() {
    static std::mutex mutex;static std::weak_ptr<Dispatcher> existing;
    std::lock_guard<std::mutex> lock(mutex);auto p=existing.lock();
    if(!p){p=std::make_shared<Dispatcher>();existing=p;}return p;
}

// Mailbox handshake as stream memory operations (one batch node when captured).
// parts: 1 = request (write 1), 2 = wait for the CPU (wait 2, write 0), 3 = both.
void notify_and_wait(cudaStream_t stream,Slot *s,int parts=3) {
    CUstreamBatchMemOpParams all[3]{};
    all[0].writeValue.operation=CU_STREAM_MEM_OP_WRITE_VALUE_32;
    all[0].writeValue.address=s->device_mailbox;all[0].writeValue.value=1;
    all[1].waitValue.operation=CU_STREAM_MEM_OP_WAIT_VALUE_32;
    all[1].waitValue.address=s->device_mailbox;all[1].waitValue.value=2;
    all[1].waitValue.flags=CU_STREAM_WAIT_VALUE_EQ;
    all[2].writeValue.operation=CU_STREAM_MEM_OP_WRITE_VALUE_32;
    all[2].writeValue.address=s->device_mailbox;all[2].writeValue.value=0;
    CUstreamBatchMemOpParams *ops=parts==2?all+1:all;
    const unsigned nops=parts==1?1:parts==2?2:3;
    cudaStreamCaptureStatus status;cudaGraph_t graph=nullptr;
    const cudaGraphNode_t *deps=nullptr;size_t count=0;
    check(cudaStreamGetCaptureInfo(stream,&status,nullptr,&graph,&deps,nullptr,&count));
    if(status==cudaStreamCaptureStatusNone) {
        driver(cuStreamBatchMemOp(reinterpret_cast<CUstream>(stream),nops,ops,0));return;
    }
    if(status!=cudaStreamCaptureStatusActive)throw std::runtime_error("Invalid capture state");
    CUDA_BATCH_MEM_OP_NODE_PARAMS params{};driver(cuCtxGetCurrent(&params.ctx));
    params.count=nops;params.paramArray=ops;
    CUgraphNode node;
    driver(cuGraphAddBatchMemOpNode(&node,reinterpret_cast<CUgraph>(graph),
                                  reinterpret_cast<const CUgraphNode*>(deps),count,&params));
    cudaGraphNode_t runtime_node=reinterpret_cast<cudaGraphNode_t>(node);
    check(cudaStreamUpdateCaptureDependencies(stream,&runtime_node,nullptr,1,cudaStreamSetCaptureDependencies));
}
struct PromptCounts {const float *host;int layers,stride;};
void CUDART_CB prompt_counts(void *p) noexcept {   // (a host function: no CUDA calls)
    auto *c=static_cast<PromptCounts*>(p);
    try{pool_manager().prompt(c->host,c->layers,c->stride);}catch(...){}
    delete c;
}
// ---- elastic expert arenas (XTIER_CACHE_ELASTIC, cache/elastic.py) ------------------------------------------------
// Device address space reserved for an arena's most slots, physical granules mapped for the slots in use
// (cuMemAddressReserve / cuMemCreate / cuMemMap, one allocation per granule so any tail can go back). The arena
// pointers captured in the decode graphs stay valid while slots are released and mapped again; released granules
// return to the driver, where a prefill's activations take them.
struct VmmRegion {
    CUdeviceptr va=0;size_t size=0,gran=0;int device=0;
    std::vector<CUmemGenericAllocationHandle> handle;   // per granule, 0 = not mapped
};
std::mutex vmm_mu;
std::vector<std::unique_ptr<VmmRegion>> vmm_regions;
VmmRegion *vmm_find(void *va) {
    for(auto &r:vmm_regions)if(r->va==reinterpret_cast<CUdeviceptr>(va))return r.get();
    throw std::runtime_error("Unknown elastic arena");
}
CUmemAllocationProp vmm_prop(int device) {
    CUmemAllocationProp prop{};
    prop.type=CU_MEM_ALLOCATION_TYPE_PINNED;prop.location.type=CU_MEM_LOCATION_TYPE_DEVICE;prop.location.id=device;
    return prop;
}
}
extern "C" {
const char *xtier_mailbox_error(){return error.c_str();}
void *xtier_mailbox_create(void *plan) {
    try {return new Bridge(plan);}catch(const std::exception&e){error=e.what();return nullptr;}
}
int xtier_mailbox_prepare(void *bridge,void *stream,int m,int k,int shadow) {
    try {
        if(!bridge||m<1||m>MAX_SLOT_M||k<1||k>16)throw std::runtime_error("Invalid bridge shape");
        auto*b=static_cast<Bridge*>(bridge);std::lock_guard<std::mutex> lock(b->slot_mutex);
        b->find(static_cast<cudaStream_t>(stream),m,k,shadow!=0);return 0;
    }catch(const std::exception&e){error=e.what();return -1;}
}
int xtier_mailbox_enqueue(void *bridge,void *stream,int m,int k,const void *x,const void *ids,
                       const void *routing,void *output,int shadow) {
    try {
        if(!bridge||!x||!ids||!routing||!output||m<1||m>MAX_SLOT_M||k<1||k>16)
            throw std::runtime_error("Invalid enqueue arguments");
        auto*b=static_cast<Bridge*>(bridge);
        if(b->failed.load(std::memory_order_acquire))throw std::runtime_error("Prior CPU callback failed");
        auto st=static_cast<cudaStream_t>(stream);std::lock_guard<std::mutex> lock(b->slot_mutex);
        auto*s=b->find(st,m,k,shadow!=0);
        check(cudaMemcpyAsync(s->x,x,m*s->H*2,cudaMemcpyDeviceToHost,st));
        check(cudaMemcpyAsync(s->ids,ids,m*k*4,cudaMemcpyDeviceToHost,st));
        check(cudaMemcpyAsync(s->routing,routing,m*k*4,cudaMemcpyDeviceToHost,st));
        if(shadow)check(cudaMemcpyAsync(s->reference,output,m*s->H*4,cudaMemcpyDeviceToHost,st));
        notify_and_wait(st,s);
        if(!shadow)check(cudaMemcpyAsync(output,s->out,m*s->H*4,cudaMemcpyHostToDevice,st));
        return 0;
    }catch(const std::exception&e){error=e.what();return -1;}
}
int xtier_mailbox_slot(void *bridge,void *stream,int m,int k,void **pointers) {
    try {
        if(!bridge||!pointers||m<1||m>MAX_SLOT_M||k<1||k>16)throw std::runtime_error("Invalid slot query");
        auto*b=static_cast<Bridge*>(bridge);std::lock_guard<std::mutex> lock(b->slot_mutex);
        auto*s=b->find(static_cast<cudaStream_t>(stream),m,k,false);
        auto *base=static_cast<char*>(s->storage);
        void *host[4]={s->x,s->ids,s->routing,s->out};
        for(int j=0;j<4;j++)pointers[j]=s->device_storage+(static_cast<char*>(host[j])-base);
        return 0;
    }catch(const std::exception&e){error=e.what();return -1;}
}
int xtier_mailbox_notify(void *bridge,void *stream,int m,int k) {
    try {
        if(!bridge||m<1||m>MAX_SLOT_M||k<1||k>16)throw std::runtime_error("Invalid notify arguments");
        auto*b=static_cast<Bridge*>(bridge);
        if(b->failed.load(std::memory_order_acquire))throw std::runtime_error("Prior CPU callback failed");
        auto st=static_cast<cudaStream_t>(stream);std::lock_guard<std::mutex> lock(b->slot_mutex);
        notify_and_wait(st,b->find(st,m,k,false));
        return 0;
    }catch(const std::exception&e){error=e.what();return -1;}
}
int xtier_mailbox_slot2(void *bridge,void *stream,int m,int k,void **pointers) {
    try {
        if(!bridge||!pointers||m<1||m>MAX_SLOT_M||k<1||k>16)throw std::runtime_error("Invalid slot query");
        auto*b=static_cast<Bridge*>(bridge);std::lock_guard<std::mutex> lock(b->slot_mutex);
        auto*s=b->find(static_cast<cudaStream_t>(stream),m,k,false);
        auto *base=static_cast<char*>(s->storage);
        void *host[5]={s->x,s->ids,s->routing,s->out,s->orig};
        for(int j=0;j<5;j++)pointers[j]=s->device_storage+(static_cast<char*>(host[j])-base);
        return 0;
    }catch(const std::exception&e){error=e.what();return -1;}
}
int xtier_mailbox_signal(void *bridge,void *stream,int m,int k,int part) {
    try {
        if(!bridge||m<1||m>MAX_SLOT_M||k<1||k>16||part<1||part>2)throw std::runtime_error("Invalid signal arguments");
        auto*b=static_cast<Bridge*>(bridge);
        if(b->failed.load(std::memory_order_acquire))throw std::runtime_error("Prior CPU callback failed");
        auto st=static_cast<cudaStream_t>(stream);std::lock_guard<std::mutex> lock(b->slot_mutex);
        notify_and_wait(st,b->find(st,m,k,false),part);
        return 0;
    }catch(const std::exception&e){error=e.what();return -1;}
}
// Second GPU (cache/second.py). All with the second GPU current on the calling thread.
int xtier_mailbox_gpu2_init(void *stream,int H,void **pointers) {
    try {
        auto &G=g2_state();
        if(G.device>=0)throw std::runtime_error("Second GPU initialized twice");
        check(cudaGetDevice(&G.device));
        G.H=H;G.stream=static_cast<cudaStream_t>(stream);
        if(const char *v=std::getenv("XTIER_GPU2_BALANCE"))G.balance=std::atoi(v)!=0;
        check(cudaHostAlloc(reinterpret_cast<void**>(&G.control),sizeof(G2Control)+size_t(MAX_SLOT_M)*H*2,cudaHostAllocMapped));
        check(cudaHostAlloc(reinterpret_cast<void**>(&G.out),size_t(MAX_SLOT_M)*H*4,cudaHostAllocMapped));
        check(cudaHostAlloc(reinterpret_cast<void**>(&G.flag),256,cudaHostAllocMapped));
        *G.flag=0;
        void *d=nullptr;check(cudaHostGetDevicePointer(&d,G.flag,0));G.device_flag=reinterpret_cast<CUdeviceptr>(d);
        check(cudaHostGetDevicePointer(&d,G.control,0));pointers[0]=d;
        check(cudaHostGetDevicePointer(&d,G.out,0));pointers[1]=d;
        return 0;
    }catch(const std::exception&e){error=e.what();return -1;}
}
// slots of this bridge's layer (pool_attach first); resident: their experts, loaded now
int xtier_mailbox_gpu2_attach(void *bridge,int slots,void **arena,const int32_t *resident) {
    try {
        auto *b=static_cast<Bridge*>(bridge);auto &G=g2_state();auto &m=pool_manager();
        if(b->pool_layer<0||G.device<0)throw std::runtime_error("Second GPU: layer without adaptive residency");
        auto *g=new G2Layer();
        g->L=m.layers[b->pool_layer].get();g->S=slots;
        for(int j=0;j<4;j++)g->arena[j]=static_cast<char*>(arena[j]);
        g->table.reset(new std::atomic<int32_t>[g->L->E]);
        for(int e=0;e<g->L->E;e++)g->table[e].store(-1);
        g->resident.assign(resident,resident+slots);
        for(int s=0;s<slots;s++) {
            const int e=g->resident[s];
            if(e<0)continue;
            const int ram=xtier_slot_pin(b->plan,e);
            if(ram<0)throw std::runtime_error("Second GPU: expert not in RAM");
            m.upload(*g->L,ram,s,g->arena,G.stream);
            xtier_slot_unpin(b->plan,ram);
            g->table[e].store(s);
        }
        check(cudaStreamSynchronize(G.stream));
        g->L->g2_table=g->table.get();
        G.layers.push_back(g);b->g2=g;
        return 0;
    }catch(const std::exception&e){error=e.what();return -1;}
}
int xtier_mailbox_gpu2_capture_begin(void *stream) {
    try {
        check(cudaStreamBeginCapture(static_cast<cudaStream_t>(stream),cudaStreamCaptureModeRelaxed));
        return 0;
    }catch(const std::exception&e){error=e.what();return -1;}
}
int xtier_mailbox_gpu2_capture_end(void *bridge,void *stream,int m,int k) {
    try {
        auto *b=static_cast<Bridge*>(bridge);auto &G=g2_state();auto st=static_cast<cudaStream_t>(stream);
        if(!b->g2||m<1||m>MAX_SLOT_M)throw std::runtime_error("Second GPU: invalid capture");
        CUstreamBatchMemOpParams op{};
        op.writeValue.operation=CU_STREAM_MEM_OP_WRITE_VALUE_32;op.writeValue.address=G.device_flag;op.writeValue.value=1;
        cudaStreamCaptureStatus status;cudaGraph_t graph=nullptr;
        const cudaGraphNode_t *deps=nullptr;size_t count=0;
        check(cudaStreamGetCaptureInfo(st,&status,nullptr,&graph,&deps,nullptr,&count));
        CUDA_BATCH_MEM_OP_NODE_PARAMS params{};driver(cuCtxGetCurrent(&params.ctx));
        params.count=1;params.paramArray=&op;
        CUgraphNode node;
        driver(cuGraphAddBatchMemOpNode(&node,reinterpret_cast<CUgraph>(graph),reinterpret_cast<const CUgraphNode*>(deps),count,&params));
        cudaGraphNode_t runtime_node=reinterpret_cast<cudaGraphNode_t>(node);
        check(cudaStreamUpdateCaptureDependencies(st,&runtime_node,nullptr,1,cudaStreamSetCaptureDependencies));
        graph=nullptr;
        check(cudaStreamEndCapture(st,&graph));
        cudaGraphExec_t exec=nullptr;
        const cudaError_t rc=cudaGraphInstantiate(&exec,graph,0);
        check(cudaGraphDestroy(graph));check(rc);
        b->g2->k=k;__atomic_store_n(&b->g2->exec[m-1],exec,__ATOMIC_RELEASE);
        return 0;
    }catch(const std::exception&e){error=e.what();return -1;}
}
// a capture that failed: end it, its nodes are dropped (a capture already ended: an error, ignored by the caller)
int xtier_mailbox_gpu2_capture_abort(void *stream) {
    try {
        cudaGraph_t graph=nullptr;
        check(cudaStreamEndCapture(static_cast<cudaStream_t>(stream),&graph));
        if(graph)check(cudaGraphDestroy(graph));
        return 0;
    }catch(const std::exception&e){error=e.what();return -1;}
}
int xtier_mailbox_gpu2_start(int budget,float min_gain,float min_use) {
    try {
        auto &G=g2_state();
        G.budget=budget;G.min_gain=min_gain;G.min_use=min_use;
        std::thread(g2_policy).detach();
        return 0;
    }catch(const std::exception&e){error=e.what();return -1;}
}
int xtier_mailbox_pool_enable(void *bridge,int on) {
    if(!bridge)return -1;
    static_cast<Bridge*>(bridge)->pool.store(on!=0,std::memory_order_release);return 0;
}
int xtier_mailbox_pool_ring(void **pointers) {
    try {
        auto &m=pool_manager();std::lock_guard<std::mutex> lock(m.mu);m.ensure_ring();
        pointers[0]=reinterpret_cast<void*>(m.dev_ring);pointers[1]=reinterpret_cast<void*>(m.dev_seqs);
        return 0;
    }catch(const std::exception&e){error=e.what();return -1;}
}
int xtier_mailbox_pool_attach(void *bridge,int layer,int slots,int active,int experts,void **arena,const int32_t *resident) {
    try {
        if(!bridge||layer<0||layer>4095||slots<1||active<1||active>slots||experts<1||!arena||!resident)
            throw std::runtime_error("Invalid pool attach");
        auto*b=static_cast<Bridge*>(bridge);
        auto L=std::make_unique<PoolLayer>();
        int shape[4];if(xtier_shape(b->plan,shape)<0)throw std::runtime_error(xtier_last_error());
        if(shape[2]!=experts)throw std::runtime_error("Pool attach: expert count mismatch");
        L->bridge=b;L->layer=layer;L->S=slots;L->E=experts;L->H=shape[0];L->I=shape[1];
        L->active.store(active);L->base=active;L->elastic=active<slots;
        for(int j=0;j<4;j++)L->arena[j]=static_cast<char*>(arena[j]);
        L->nodes=xtier_nodes(b->plan);
        if(L->nodes<1||L->nodes>16)throw std::runtime_error("Pool attach: invalid worker node count");
        // the shards hold the RAM slots of the plan (fewer than its experts with cold experts)
        std::vector<int32_t> table;table.resize(size_t(experts));
        const int ram_slots=xtier_slot_table(b->plan,table.data());
        if(ram_slots<1)throw std::runtime_error(xtier_last_error());
        for(int node=0;node<L->nodes;node++) {
            void *ptr[6];size_t bytes[6];
            if(xtier_shard(b->plan,node,ptr,bytes)<0)throw std::runtime_error(xtier_last_error());
            const size_t weight_width=bytes[0]/(size_t(ram_slots)*(L->I/L->nodes));
            if(!weight_width || size_t(L->H)%weight_width)throw std::runtime_error("Invalid weight shard width");
            const int wdiv=L->H/weight_width;
            if((wdiv!=1&&wdiv!=2)||(node&&wdiv!=L->wdiv))throw std::runtime_error("Invalid weight width");
            L->wdiv=wdiv;
            const int group=xtier_scale_group(b->plan);
            if((group!=16&&group!=32)||(node&&group!=L->group))throw std::runtime_error("Invalid scale group");
            L->group=group;
            L->s2b=xtier_scales_compressed(b->plan)>0;
            for(int j=0;j<6;j++)L->shard[node][j]=static_cast<const char*>(ptr[j]);
        }
        L->resident.assign(resident,resident+slots);L->slot_of.assign(experts,-1);L->busy.assign(slots,0);
        L->usage.assign(experts,0.f);L->doorkeeper.assign(experts,0);L->sketch.assign(experts,0);L->slot_until.assign(slots,0);
        for(int s=0;s<slots;s++)if(L->resident[s]>=0&&L->resident[s]<experts)L->slot_of[L->resident[s]]=s;
        auto &m=pool_manager();std::lock_guard<std::mutex> lock(m.mu);m.ensure_ring();
        if(m.layers.size()<=size_t(layer))m.layers.resize(layer+1);
        m.layers[layer]=std::move(L);b->pool_layer=layer;
        return 0;
    }catch(const std::exception&e){error=e.what();return -1;}
}
int xtier_mailbox_pool_seed(int layer,const int32_t *ranking,int count) {
    try {
        if(layer<0||!ranking||count<1)throw std::runtime_error("Invalid pool seed");
        auto &m=pool_manager();std::lock_guard<std::mutex> lock(m.mu);
        if(size_t(layer)>=m.layers.size()||!m.layers[layer])throw std::runtime_error("Pool seed: layer not attached");
        auto &L=*m.layers[layer];
        L.seed_rank.assign(L.E,-1);
        L.seed_order.clear();L.seed_order.reserve(std::min(count,L.E));
        for(int i=0;i<count;i++) {
            int e=ranking[i];
            if(e>=0&&e<L.E&&L.seed_rank[e]<0){L.seed_rank[e]=int(L.seed_order.size());L.seed_order.push_back(e);}
        }
        m.publish_prestash(L,nullptr);
        return 0;
    }catch(const std::exception&e){error=e.what();return -1;}
}
int xtier_mailbox_pool_start(int every,int budget,float decay,float min_gain) {
    try {
        auto &m=pool_manager();std::lock_guard<std::mutex> lock(m.mu);
        if(every<1||budget<0||!(decay>0.f&&decay<=1.f))throw std::runtime_error("Invalid pool policy");
        m.every=every;m.budget=budget;m.decay=decay;m.min_gain=min_gain;m.start();
        return 0;
    }catch(const std::exception&e){error=e.what();return -1;}
}
// the prompt counts in pinned host memory once the stream reaches this point (after their copy): blended in then
int xtier_mailbox_pool_prompt(void *stream,const float *host,int layers,int stride) {
    try {
        if(!host||layers<1||stride<1)throw std::runtime_error("Invalid pool prompt counts");
        check(cudaLaunchHostFunc(static_cast<cudaStream_t>(stream),prompt_counts,new PromptCounts{host,layers,stride}));
        return 0;
    }catch(const std::exception&e){error=e.what();return -1;}
}
int xtier_mailbox_pool_warm(float keep,float windows,int rounds,int budget) {
    try {
        if(!(keep>=0.f&&keep<=1.f)||!(windows>0.f)||rounds<0||budget<0)throw std::runtime_error("Invalid pool warm-up");
        auto &m=pool_manager();std::lock_guard<std::mutex> lock(m.mu);
        m.warm_keep=keep;m.warm_windows=windows;m.warm_rounds=rounds;m.warm_budget=budget;
        return 0;
    }catch(const std::exception&e){error=e.what();return -1;}
}
int xtier_mailbox_pool_mark_idle(void) {
    try {
        pool_manager().mark_idle();
        return 0;
    }catch(const std::exception&e){error=e.what();return -1;}
}
int xtier_mailbox_pool_stats(void *bridge,double *out) {
    if(!bridge||!out)return -1;
    auto*b=static_cast<Bridge*>(bridge);
    std::lock_guard<std::mutex> lock(b->stats_mutex);std::copy(b->pool_stats.begin(),b->pool_stats.end(),out);
    return 0;
}
int xtier_mailbox_stats(void *bridge,double *out) {
    if(!bridge||!out)return -1;
    auto*b=static_cast<Bridge*>(bridge);
    std::lock_guard<std::mutex> lock(b->stats_mutex);std::copy(b->stats.begin(),b->stats.end(),out);
    return b->failed.load(std::memory_order_acquire) ? -1 : 0;
}
int xtier_mailbox_timing(void *bridge,double *out) {
    if(!bridge||!out)return -1;
    auto*b=static_cast<Bridge*>(bridge);
    std::lock_guard<std::mutex> lock(b->stats_mutex);std::copy(b->timing.begin(),b->timing.end(),out);
    return 0;
}
int xtier_mailbox_destroy(void *bridge) {
    try {
        if(!bridge)return 0;
        // Caller must destroy graphs referring to this bridge before close.
        // Synchronize before releasing pinned memory and the retained plan.
        check(cudaDeviceSynchronize());delete static_cast<Bridge*>(bridge);return 0;
    }catch(const std::exception&e){error=e.what();return -1;}
}
// Elastic slots (cache/elastic.py), releasing before a prefill that needs their memory, all on the scheduler thread:
// pause (no new rounds); quiesce until 0 (1: a round still runs, 2: copies in flight; the caller runs a commit kernel
// on its stream, synchronizes and asks again; a round waits for that commit); shrink to `extra` slots over each
// layer's base (evictions of the experts in the slots above, without an upload: landed at once; the caller's next
// commit kernel takes them out of the table, then the granules can go); resume. Growing only raises the usable count
// over mapped granules: the new slots are empty and the policy fills them like any victim.
int xtier_mailbox_pool_pause(int on) {
    pool_manager().paused.store(on!=0,std::memory_order_release);return 0;
}
int xtier_mailbox_pool_quiesce(int timeout_ms) {
    try {
        auto &m=pool_manager();
        if(!m.held) {
            if(!m.round_mu.try_lock_for(std::chrono::milliseconds(timeout_ms)))return 1;
            m.held=true;
        }
        if(!m.ring)return 0;
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::milliseconds(timeout_ms);
        while(int32_t(__atomic_load_n(m.applied(),__ATOMIC_ACQUIRE)-m.next_seq)<0||
              int32_t(__atomic_load_n(m.landed(),__ATOMIC_ACQUIRE)-m.next_seq)<0) {
            if(std::chrono::steady_clock::now()>deadline)return 2;
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        return 0;
    }catch(const std::exception&e){error=e.what();return -1;}
}
int xtier_mailbox_pool_shrink(int extra) {
    try {
        auto &m=pool_manager();
        if(!m.held)throw std::runtime_error("Pool shrink without quiesce");
        std::lock_guard<std::mutex> lock(m.mu);
        uint32_t last=0;size_t n=0;
        for(auto &L:m.layers) {
            if(!L||!L->elastic)continue;
            const int A=L->active.load(),keep=std::min(A,L->base+std::max(0,extra));
            for(int s=keep;s<A;s++)if(L->resident[s]>=0)n++;
        }
        if(n>POOL_RING/2)throw std::runtime_error("Pool shrink: too many evictions for the command ring");
        for(auto &L:m.layers) {
            if(!L||!L->elastic)continue;
            const int A=L->active.load(),keep=std::min(A,L->base+std::max(0,extra));
            for(int s=keep;s<A;s++) {
                const int out=L->resident[s];
                if(out<0)continue;
                const uint32_t seq=++m.next_seq;
                m.ring[seq%POOL_RING]=PoolCmd{L->layer,-1,out,s};
                L->slot_of[out]=-1;L->resident[s]=-1;L->busy[s]=seq?seq:1;last=seq;
            }
            L->active.store(keep,std::memory_order_release);
        }
        if(n) {
            __atomic_store_n(m.posted(),last,__ATOMIC_RELEASE);
            if(m.copy)driver(cuStreamWriteValue32(reinterpret_cast<CUstream>(m.copy),m.dev_seqs+32*4,last,0));
            else __atomic_store_n(m.landed(),last,__ATOMIC_RELEASE);
        }
        return int(n);
    }catch(const std::exception&e){error=e.what();return -1;}
}
int xtier_mailbox_pool_resume() {
    auto &m=pool_manager();
    m.paused.store(false,std::memory_order_release);
    if(m.held){m.held=false;m.round_mu.unlock();}
    return 0;
}
int xtier_mailbox_pool_grow(int extra) {
    try {
        auto &m=pool_manager();std::lock_guard<std::mutex> lock(m.mu);
        for(auto &L:m.layers) {
            if(!L||!L->elastic)continue;
            const int t=std::min(L->S,L->base+std::max(0,extra));
            if(t>L->active.load())L->active.store(t,std::memory_order_release);
        }
        return 0;
    }catch(const std::exception&e){error=e.what();return -1;}
}
// extra slots of the first elastic layer (all move together), -1 without one
int xtier_mailbox_pool_active() {
    auto &m=pool_manager();
    for(auto &L:m.layers)if(L&&L->elastic)return L->active.load()-L->base;
    return -1;
}
// mapping granularity of the current device (0 on error)
size_t xtier_mailbox_vmm_granularity() {
    try {
        check(cudaFree(nullptr));
        int device=0;check(cudaGetDevice(&device));
        auto prop=vmm_prop(device);size_t gran=0;
        driver(cuMemGetAllocationGranularity(&gran,&prop,CU_MEM_ALLOC_GRANULARITY_MINIMUM));
        return gran;
    }catch(const std::exception&e){error=e.what();return 0;}
}
// address space of `bytes` (rounded up to the granularity) for an elastic arena; nothing mapped yet
int xtier_mailbox_vmm_reserve(size_t bytes,void **va,size_t *granularity) {
    try {
        if(!bytes||!va)throw std::runtime_error("Invalid elastic reserve");
        check(cudaFree(nullptr));   // the runtime's primary context is current on this thread
        int device=0;check(cudaGetDevice(&device));
        auto prop=vmm_prop(device);size_t gran=0;
        driver(cuMemGetAllocationGranularity(&gran,&prop,CU_MEM_ALLOC_GRANULARITY_MINIMUM));
        auto r=std::make_unique<VmmRegion>();
        r->gran=gran;r->size=(bytes+gran-1)/gran*gran;r->device=device;
        driver(cuMemAddressReserve(&r->va,r->size,gran,0,0));
        r->handle.assign(r->size/gran,0);
        *va=reinterpret_cast<void*>(r->va);if(granularity)*granularity=gran;
        std::lock_guard<std::mutex> lock(vmm_mu);vmm_regions.push_back(std::move(r));
        return 0;
    }catch(const std::exception&e){error=e.what();return -1;}
}
// physical granules over [offset, offset + bytes) of a reserved arena (those already mapped stay)
int xtier_mailbox_vmm_map(void *va,size_t offset,size_t bytes) {
    try {
        std::lock_guard<std::mutex> lock(vmm_mu);
        auto *r=vmm_find(va);
        check(cudaSetDevice(r->device));   // its primary context current on this thread (a background one too)
        if(offset>r->size||bytes>r->size-offset)throw std::runtime_error("Elastic map out of range");
        auto prop=vmm_prop(r->device);
        CUmemAccessDesc access{};access.location=prop.location;access.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        for(size_t g=offset/r->gran;g<(offset+bytes+r->gran-1)/r->gran;g++) {
            if(r->handle[g])continue;
            CUmemGenericAllocationHandle h=0;
            driver(cuMemCreate(&h,r->gran,&prop,0));
            const CUdeviceptr at=r->va+g*r->gran;
            CUresult rc=cuMemMap(at,r->gran,0,h,0);
            if(rc!=CUDA_SUCCESS){cuMemRelease(h);driver(rc);}
            rc=cuMemSetAccess(at,r->gran,&access,1);
            if(rc!=CUDA_SUCCESS){cuMemUnmap(at,r->gran);cuMemRelease(h);driver(rc);}
            r->handle[g]=h;
        }
        return 0;
    }catch(const std::exception&e){error=e.what();return -1;}
}
// release the granules wholly at or above `offset` (the one holding offset stays: it holds lower slots too)
int xtier_mailbox_vmm_unmap(void *va,size_t offset) {
    try {
        std::lock_guard<std::mutex> lock(vmm_mu);
        auto *r=vmm_find(va);
        check(cudaSetDevice(r->device));
        for(size_t g=(offset+r->gran-1)/r->gran;g<r->handle.size();g++) {
            if(!r->handle[g])continue;
            driver(cuMemUnmap(r->va+g*r->gran,r->gran));
            driver(cuMemRelease(r->handle[g]));
            r->handle[g]=0;
        }
        return 0;
    }catch(const std::exception&e){error=e.what();return -1;}
}
// mapped bytes of an elastic arena
long long xtier_mailbox_vmm_mapped(void *va) {
    try {
        std::lock_guard<std::mutex> lock(vmm_mu);
        auto *r=vmm_find(va);
        long long n=0;for(auto h:r->handle)if(h)n++;
        return n*(long long)r->gran;
    }catch(const std::exception&e){error=e.what();return -1;}
}
}
