#pragma once
// Replay a captured linear HIP graph as direct launches (NIB_DIRECT; 2 by default on gfx1100 builds, 0 = graph replay).
//   NIB_DIRECT=1 : every node launched with hipExtLaunchKernel(flags 0) = same ordering as the graph
//   NIB_DIRECT=2 : a chain-capable consumer (NIB_CHAIN_WAIT) whose predecessor can signal (NIB_CHAIN_SIGNAL)
//                  is launched with hipExtAnyOrderLaunch (AQL barrier bit cleared) and waits in-kernel
//                  (nib_chain.h); everything else keeps the barrier bit.
// HIP graphs drop hipExtAnyOrderLaunch (CLR ihipExtLaunchKernel ignores `flags` while capturing), hence
// the direct replay.
#include <hip/hip_runtime.h>
#include "nib_chain.h"
// hip_ext.h's templates need HIP-Clang; this file is also compiled by g++ (engine.cpp) -> declare the C API.
extern "C" hipError_t hipExtLaunchKernel(const void * function_address, dim3 numBlocks, dim3 dimBlocks, void ** args,
                                         size_t sharedMemBytes, hipStream_t stream, hipEvent_t startEvent,
                                         hipEvent_t stopEvent, int flags);
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace inkling {
void nib_chain_kernels_step7h(std::vector<NibChainKernel> & out);
void nib_chain_kernels_decode_fused(std::vector<NibChainKernel> & out);
void nib_chain_kernels_verify_batch(std::vector<NibChainKernel> & out);
void nib_chain_kernels_core(std::vector<NibChainKernel> & out);
void nib_chain_kernels_fa_v4(std::vector<NibChainKernel> & out);
void nib_chain_kernels_fa_v2(std::vector<NibChainKernel> & out);
void nib_chain_kernels_mtp_verify(std::vector<NibChainKernel> & out);
void nib_chain_kernels_fdot2(std::vector<NibChainKernel> & out);
void nib_sub_kernels_verify_batch(std::vector<NibSubKernel> & out);

// Runtime chain policy: "MODE[:none=a,b][:nowait=c,d]". MODE 0 = launch the HIP graph, 1 = direct replay with
// barrier launches, 2 = any-order chain. none = plain launch (no wait, no signal); nowait = barrier launch that
// still signals (its successor can still chain on it). Policies can be switched between any two launches:
// every node counts its own signalled launches and a consumer's target uses its predecessor's count.
struct DirectPolicy {
    int mode = 2;
    std::string none, nowait;
    int skip = -1;   // late-block poll skip: 0 = off (DEFAULT: exact by protocol alone), 1 = 2x the hard wave-slot
                     // bound (exact in tests, relies on in-order dispatch), 2/3 = 1x/2x the HIP occupancy-API bound:
                     // UNSAFE (the API underestimates WGP occupancy; 3 raced in a session replay); -1 = NIB_DIRECT_SKIP
    int inv = -1;    // NibChain::inv_flags; -1 = NIB_DIRECT_INV (default 8 = relaxed polls; 1/2/4 are unsafe timing-only)
    std::string sub; // nodes whose kernel base is listed launch the registered substitute (NibSubKernel)
    static DirectPolicy parse(const char * s) {
        DirectPolicy p;
        if (!(s && s[0])) return p;
        p.mode = std::atoi(s);
        const std::string str(s);
        size_t pos = str.find(':');
        while (pos != std::string::npos) {
            const size_t nx = str.find(':', pos + 1);
            const std::string kv = str.substr(pos + 1, nx == std::string::npos ? std::string::npos : nx - pos - 1);
            if (kv.rfind("none=", 0) == 0) p.none = kv.substr(5);
            else if (kv.rfind("nowait=", 0) == 0) p.nowait = kv.substr(7);
            else if (kv.rfind("skip=", 0) == 0) p.skip = std::atoi(kv.c_str() + 5);
            else if (kv.rfind("inv=", 0) == 0) p.inv = std::atoi(kv.c_str() + 4);
            else if (kv.rfind("sub=", 0) == 0) p.sub = kv.substr(4);
            else std::fprintf(stderr, "[direct] policy '%s': ignoring '%s'\n", s, kv.c_str());
            pos = nx;
        }
        return p;
    }
    static bool listed(const std::string & list, const std::string & base) {
        if (list.empty() || base.empty()) return false;
        return ("," + list + ",").find("," + base + ",") != std::string::npos;
    }
};

struct DirectReplay {
    struct Node {
        const void * func = nullptr;
        dim3 grid, block;
        unsigned shmem = 0;
        void ** params = nullptr;          // captured kernelParams (owned by the graph)
        std::vector<void *> patched;       // chain-capable nodes: copy with the last entry -> &ch
        std::string base;                  // kernel base name
        int role0 = 0;                     // registered role (before the policy)
        bool any_order = false;
        long long pred_blocks = 0;
        long long sigv[2] = {0, 0};        // launches in which this node signalled, per variant (counter epoch)
        int var = 0;                       // 0 = captured kernel, 1 = substitute (own counter block: other grid)
        int resident = 0;                  // max co-resident blocks of this kernel (occupancy API x #MPs)
        const void * func0 = nullptr;      // captured kernel / grid (func, grid = what launch() uses)
        dim3 grid0;
        int resident0 = 0;
        const NibSubKernel * subk = nullptr;   // registered substitute for func0, if any
        int resident_sub = 0;
        NibChain ch{};
    };
    std::vector<Node> nodes;
    std::vector<NibSubKernel> subs;        // substitutes (Node::subk points into this)
    int * d_ctr = nullptr;
    int * d_err = nullptr;
    int mode = 0;                          // current policy mode (0 = the engine launches the HIP graph)
    bool built = false;
    const char * tag_ = "decode";

    bool build(hipGraph_t g, int mode_, const char * tag = "decode") {
        mode = 0;
        built = false;
        std::vector<NibChainKernel> reg;
        nib_chain_kernels_step7h(reg);
        nib_chain_kernels_decode_fused(reg);
        nib_chain_kernels_verify_batch(reg);
        nib_chain_kernels_core(reg);
        nib_chain_kernels_fa_v4(reg);
        nib_chain_kernels_fa_v2(reg);
        nib_chain_kernels_mtp_verify(reg);
        nib_chain_kernels_fdot2(reg);
        subs.clear();
        nib_sub_kernels_verify_batch(subs);
        // Itanium mangling: _Z[N]{[L]<len><id>}... then 'I' (template args) or 'E' (end of nested name);
        // the kernel's own identifier is the last component.
        auto base_of = [](const char * mg) -> std::string {
            if (!mg || std::strncmp(mg, "_Z", 2) != 0) return std::string();
            const char * p = mg + 2;
            const bool nested = (*p == 'N');
            if (nested) ++p;
            std::string last;
            while (*p) {
                if (*p == 'L') { ++p; continue; }
                if (*p < '0' || *p > '9') break;
                int n = 0;
                while (*p >= '0' && *p <= '9') n = n * 10 + (*p++ - '0');
                last.assign(p, (size_t)n);
                p += n;
                if (!nested || *p == 'I' || *p == 'E') break;
            }
            return last;
        };
        auto lookup = [&](const char * mangled) -> const NibChainKernel * {
            const std::string b = base_of(mangled);
            for (auto & k : reg) if (b == k.base) return &k;
            return nullptr;
        };

        size_t n = 0;
        if (hipGraphGetNodes(g, nullptr, &n) != hipSuccess || n == 0) return false;
        std::vector<hipGraphNode_t> all(n);
        if (hipGraphGetNodes(g, all.data(), &n) != hipSuccess) return false;
        // walk the chain from its root
        hipGraphNode_t cur = nullptr;
        for (auto nd : all) {
            size_t np = 0;
            (void)hipGraphNodeGetDependencies(nd, nullptr, &np);
            if (np == 0) { if (cur) { std::fprintf(stderr, "[direct] graph has several roots\n"); return false; } cur = nd; }
        }
        nodes.clear();
        while (cur) {
            hipGraphNodeType ty;
            if (hipGraphNodeGetType(cur, &ty) != hipSuccess || ty != hipGraphNodeTypeKernel) {
                std::fprintf(stderr, "[direct] non-kernel node (type %d): unsupported\n", (int)ty);
                return false;
            }
            hipKernelNodeParams kp{};
            if (hipGraphKernelNodeGetParams(cur, &kp) != hipSuccess || kp.kernelParams == nullptr) {
                std::fprintf(stderr, "[direct] cannot read kernel params\n");
                return false;
            }
            Node d;
            d.func = kp.func; d.grid = kp.gridDim; d.block = kp.blockDim; d.shmem = kp.sharedMemBytes;
            d.params = kp.kernelParams;
            d.base = base_of(hipKernelNameRefByPtr(kp.func, nullptr));
            if (const NibChainKernel * k = lookup(hipKernelNameRefByPtr(kp.func, nullptr))) {
                d.role0 = k->role;
                d.patched.assign(kp.kernelParams, kp.kernelParams + k->nargs);
            }
            nodes.push_back(std::move(d));
            size_t ns = 0;
            (void)hipGraphNodeGetDependentNodes(cur, nullptr, &ns);
            if (ns > 1) { std::fprintf(stderr, "[direct] graph is not a linear chain\n"); return false; }
            hipGraphNode_t nx = nullptr;
            if (ns == 1) (void)hipGraphNodeGetDependentNodes(cur, &nx, &ns);
            cur = nx;
        }
        if (nodes.size() != n) { std::fprintf(stderr, "[direct] walked %zu of %zu nodes\n", nodes.size(), n); return false; }
        if (!d_ctr) {
            if (hipMalloc(&d_ctr, (2 * n + 1) * NIB_CHAIN_LANES * NIB_CHAIN_STRIDE * sizeof(int)) != hipSuccess) return false;
            if (hipMalloc(&d_err, sizeof(int)) != hipSuccess) return false;
        }
        (void)hipMemset(d_ctr, 0, (2 * n + 1) * NIB_CHAIN_LANES * NIB_CHAIN_STRIDE * sizeof(int));
        (void)hipMemset(d_err, 0, sizeof(int));
        (void)hipDeviceSynchronize();   // counters must be zero before the first chained launch
        int n_chainable = 0;
        for (size_t i = 0; i < nodes.size(); ++i) {
            Node & d = nodes[i];
            d.sigv[0] = d.sigv[1] = 0; d.var = 0;
            d.ch = NibChain{nullptr, 0, 0, nullptr, d_err, 0, 0};
            {
                int per_mp = 0, n_mp = 0, dev = 0;
                (void)hipGetDevice(&dev);
                (void)hipDeviceGetAttribute(&n_mp, hipDeviceAttributeMultiprocessorCount, dev);
                if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_mp, d.func, (int)(d.block.x * d.block.y * d.block.z),
                                                                 d.shmem) != hipSuccess) per_mp = 0;
                d.resident = per_mp * n_mp;
                d.func0 = d.func; d.grid0 = d.grid; d.resident0 = d.resident;
                d.subk = nullptr; d.resident_sub = 0;
                for (auto & sk : subs) if (sk.orig == d.func0) d.subk = &sk;
                if (d.subk && hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_mp, d.subk->sub,
                        (int)(d.block.x * d.block.y * d.block.z), d.shmem) == hipSuccess) d.resident_sub = per_mp * n_mp;
            }
            if (d.role0 & NIB_CHAIN_WAIT) ++n_chainable;
        }
        tag_ = tag;
        built = true;
        // default policy: NIB_DIRECT's mode + the legacy NIB_DIRECT_NONE / NIB_DIRECT_NOWAIT lists
        DirectPolicy pol;
        pol.mode = mode_;
        if (const char * e = std::getenv("NIB_DIRECT_NONE")) pol.none = e;
        if (const char * e = std::getenv("NIB_DIRECT_NOWAIT")) pol.nowait = e;
        int n_any = 0, n_sig = 0;
        apply(pol, &n_any, &n_sig);
        if (std::getenv("NIB_DIRECT_DUMP")) {   // EXPERIMENT: per-kernel grid histogram of this graph
            std::map<std::string, std::pair<int, long long>> h;
            std::vector<std::string> order;
            for (auto & d : nodes) {
                std::string nm = base_of(hipKernelNameRefByPtr(d.func, nullptr));
                const long long b = (long long)d.grid.x * d.grid.y * d.grid.z;
                char key[256];
                std::snprintf(key, sizeof key, "%s grid=%lldx%d", nm.c_str(), b, (int)(d.block.x * d.block.y * d.block.z));
                if (!h.count(key)) order.push_back(key);
                h[key].first++;
            }
            for (auto & k : order) std::fprintf(stderr, "[direct-dump] %s %4d  %s\n", tag, h[k].first, k.c_str());
            if (std::atoi(std::getenv("NIB_DIRECT_DUMP")) >= 2)   // node sequence (first 48 nodes)
                for (size_t i = 0; i < nodes.size() && i < 48; ++i) {
                    const Node & d = nodes[i];
                    std::fprintf(stderr, "[direct-seq] %s %3zu %-48s grid=%lld block=%u role=%d resident=%d\n", tag, i, d.base.c_str(),
                                 (long long)d.grid.x * d.grid.y * d.grid.z, d.block.x * d.block.y * d.block.z, d.role0, d.resident);
                }
        }
        std::fprintf(stderr, "[direct] %s graph -> %zu direct launches (mode %d): %d any-order consumers, "
                     "%d signalling producers, %d wait-capable nodes\n", tag, nodes.size(), mode, n_any, n_sig, n_chainable);
        return true;
    }

    // Re-wire the chain for a policy (host only; takes effect at the next launch()).
    void apply(const DirectPolicy & pol, int * n_any_out = nullptr, int * n_sig_out = nullptr) {
        if (!built) return;
        int n_any = 0, n_sig = 0;
        for (size_t i = 0; i < nodes.size(); ++i) {
            Node & d = nodes[i];
            int r = (pol.mode >= 2) ? d.role0 : 0;
            if (pol.mode >= 1 && d.subk && DirectPolicy::listed(pol.sub, d.base)) {
                d.func = d.subk->sub; d.grid = dim3(d.subk->grid_x, 1, 1); d.resident = d.resident_sub; d.var = 1;
            } else {
                d.func = d.func0; d.grid = d.grid0; d.resident = d.resident0; d.var = 0;
            }
            {
                static const int skip_env = [] { const char * e = std::getenv("NIB_DIRECT_SKIP"); return (e && e[0]) ? std::atoi(e) : 0; }();
                static const int inv_env = [] { const char * e = std::getenv("NIB_DIRECT_INV"); return (e && e[0]) ? std::atoi(e) : 8; }();
                const int sk = pol.skip >= 0 ? pol.skip : skip_env;
                const int waves = (int)((d.block.x * d.block.y * d.block.z + 31) / 32);
                d.ch.skip_from = 0;
                if (sk == 1 && waves > 0) d.ch.skip_from = 2 * (96 * 32 / waves);
                else if (sk == 2 && d.resident > 0) d.ch.skip_from = d.resident;
                else if (sk == 3 && d.resident > 0) d.ch.skip_from = 2 * d.resident;
                d.ch.inv_flags = pol.inv >= 0 ? pol.inv : inv_env;
            }
            if (DirectPolicy::listed(pol.nowait, d.base)) r &= ~NIB_CHAIN_WAIT;
            if (DirectPolicy::listed(pol.none, d.base)) r = 0;
            // a counter block only ever sees one grid size: the substitute variant counts in block n + i
            d.ch.self = (r & NIB_CHAIN_SIGNAL) ? d_ctr + (i + (size_t)d.var * nodes.size()) * NIB_CHAIN_LANES * NIB_CHAIN_STRIDE : nullptr;
            if (d.ch.self) ++n_sig;
            d.any_order = false; d.ch.prev = nullptr; d.pred_blocks = 0; d.ch.pred_blocks = 0;
            if ((r & NIB_CHAIN_WAIT) && i > 0 && nodes[i - 1].ch.self) {
                d.any_order = true;
                d.ch.prev = nodes[i - 1].ch.self;
                const Node & p = nodes[i - 1];
                d.pred_blocks = (long long)p.grid.x * p.grid.y * p.grid.z;
                d.ch.pred_blocks = (int)d.pred_blocks;
                ++n_any;
            }
            if (!d.patched.empty()) d.patched.back() = &d.ch;
        }
        mode = pol.mode;
        if (n_any_out) *n_any_out = n_any;
        if (n_sig_out) *n_sig_out = n_sig;
    }
    void apply(const char * spec) { apply(DirectPolicy::parse(spec)); }

    void launch(hipStream_t st) {
        for (size_t i = 0; i < nodes.size(); ++i) {
            Node & d = nodes[i];
            if (d.ch.self) ++d.sigv[d.var];
            unsigned flags = 0;
            if (d.any_order) { const Node & p = nodes[i - 1]; d.ch.epoch = (int)p.sigv[p.var]; flags = hipExtAnyOrderLaunch; }
            void ** args = d.patched.empty() ? d.params : d.patched.data();
            const hipError_t e = hipExtLaunchKernel(d.func, d.grid, d.block, args, d.shmem, st, nullptr, nullptr, (int)flags);
            if (e != hipSuccess) { std::fprintf(stderr, "[direct] launch failed: %s\n", hipGetErrorString(e)); std::abort(); }
        }
    }

    int errors() {
        int h = 0;
        if (d_err) (void)hipMemcpy(&h, d_err, sizeof(int), hipMemcpyDeviceToHost);
        return h;
    }
};

} // namespace inkling
