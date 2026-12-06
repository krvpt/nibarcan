// ============================================================================
// kernels_moe_dec2.hip — decode-MoE bandwidth work (see include/kernels_moe_dec2.h).
// ============================================================================

#include "kernels_moe_dec2.h"

namespace inkling {
namespace {

typedef int v4i __attribute__((ext_vector_type(4)));

__device__ __forceinline__ v4i ld_nt_b128(const void * p) {
    return __builtin_nontemporal_load(reinterpret_cast<const v4i *>(p));
}

// Per expert, in 16-byte units: gate_up qs | gate_up scales | down qs | down scales.
constexpr uint32_t PB_GQ = (uint32_t)N_GATE_UP_EXP * (N_EMBD / 2) / 16;    // 165,888
constexpr uint32_t PB_GS = (uint32_t)N_GATE_UP_EXP * (N_EMBD / 16) / 16;   //  20,736
constexpr uint32_t PB_DQ = (uint32_t)N_EMBD * (N_FF_EXP / 2) / 16;         //  82,944
constexpr uint32_t PB_DS = (uint32_t)N_EMBD * (N_FF_EXP / 16) / 16;        //  10,368
constexpr uint32_t PB_EXP = PB_GQ + PB_GS + PB_DQ + PB_DS;                // 279,936 (4,478,976 B)

__global__ void __launch_bounds__(256)
moe_bw_probe_kernel(const uint8_t * __restrict__ gq, const uint8_t * __restrict__ gs,
                    const uint8_t * __restrict__ dq, const uint8_t * __restrict__ ds,
                    const int32_t * __restrict__ topk_ids, unsigned * __restrict__ sink) {
    // Each block streams a contiguous range of one (expert, region) at a time: grid-stride over the
    // 8 * PB_EXP units with 4 independent 16-byte loads in flight per thread.
    const uint32_t nthreads = gridDim.x * blockDim.x;
    const uint32_t gid      = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total    = (uint32_t)TOP_K * PB_EXP;
    unsigned acc = 0u;
    for (uint32_t u0 = gid; u0 < total; u0 += 4u * nthreads) {
        v4i v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t u = u0 + (uint32_t)j * nthreads;
            if (u < total) {
                const uint32_t k   = u / PB_EXP;
                uint32_t       off = u - k * PB_EXP;
                const int      ex  = topk_ids[k] & (N_EXPERT - 1);
                const uint8_t * p;
                if (off < PB_GQ) {
                    p = gq + ((size_t)ex * PB_GQ + off) * 16;
                } else if ((off -= PB_GQ) < PB_GS) {
                    p = gs + ((size_t)ex * PB_GS + off) * 16;
                } else if ((off -= PB_GS) < PB_DQ) {
                    p = dq + ((size_t)ex * PB_DQ + off) * 16;
                } else {
                    off -= PB_DQ;
                    p = ds + ((size_t)ex * PB_DS + off) * 16;
                }
                v[j] = ld_nt_b128(p);
            } else {
                v[j] = v4i{0, 0, 0, 0};
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc ^= (unsigned)(v[j].x ^ v[j].y ^ v[j].z ^ v[j].w);
        }
    }
    sink[gid] = acc;
}

// ~64 KB of straight-line code: every WGP that runs one wave of this kernel ends up with an
// instruction cache (32 KB/WGP) holding none of the previous kernel's code. Timing harness only.
template <int NFMA>
__global__ void __launch_bounds__(32) icache_flush_kernel(const float * __restrict__ in, float * __restrict__ out,
                                                         unsigned long long * __restrict__ ts) {
    float x = in[threadIdx.x];
    const float y = in[32 + threadIdx.x];
#pragma unroll NFMA
    for (int i = 0; i < NFMA; ++i) {
        x = fmaf(x, y, (float)i * 0.0009765625f + 0.5f);
    }
    out[blockIdx.x * 32 + threadIdx.x] = x;
    if (ts != nullptr && threadIdx.x == 0) ts[blockIdx.x] = wall_clock64();
}

// Same harness kernel shape (192 x 1 wave) with ~200 B of code: the warm-code control for the flush.
__global__ void __launch_bounds__(32) tiny_kernel(const float * __restrict__ in, float * __restrict__ out,
                                                  unsigned long long * __restrict__ ts) {
    out[blockIdx.x * 32 + threadIdx.x] = in[threadIdx.x] * 2.0f;
    if (ts != nullptr && threadIdx.x == 0) ts[blockIdx.x] = wall_clock64();
}

// Normal (allocating) 16-byte loads over `n16` units: evicts L2 / Infinity Cache contents. Timing harness only.
__global__ void __launch_bounds__(256) l2_thrash_kernel(const v4i * __restrict__ p, uint32_t n16, unsigned * __restrict__ sink) {
    unsigned acc = 0u;
    for (uint32_t u = blockIdx.x * blockDim.x + threadIdx.x; u < n16; u += gridDim.x * blockDim.x) {
        const v4i v = p[u];
        acc ^= (unsigned)(v.x ^ v.y ^ v.z ^ v.w);
    }
    sink[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}

} // namespace

void launch_l2_thrash(const void * buf, size_t bytes, unsigned * sink, hipStream_t stream) {
    l2_thrash_kernel<<<384, 256, 0, stream>>>(reinterpret_cast<const v4i *>(buf), (uint32_t)(bytes / 16), sink);
}

void launch_l2_prefetch(const void * buf, size_t bytes, unsigned * sink, int grid, hipStream_t stream) {
    l2_thrash_kernel<<<grid, 256, 0, stream>>>(reinterpret_cast<const v4i *>(buf), (uint32_t)(bytes / 16), sink);
}

void launch_icache_flush(const float * in, float * out, int grid, hipStream_t stream, unsigned long long * ts, int kind) {
    if (kind == 1) {
        tiny_kernel<<<grid, 32, 0, stream>>>(in, out, ts);
    } else if (kind == 2) {
        icache_flush_kernel<2048><<<grid, 32, 0, stream>>>(in, out, ts);
    } else {
        icache_flush_kernel<8192><<<grid, 32, 0, stream>>>(in, out, ts);
    }
}

void launch_moe_bw_probe(const SoaNVFP4Experts & gate_up, const SoaNVFP4Experts & down,
                         const int32_t * topk_ids, unsigned * sink, int grid, hipStream_t stream) {
    moe_bw_probe_kernel<<<grid, 256, 0, stream>>>(gate_up.qs, gate_up.scales, down.qs, down.scales,
                                                  topk_ids, sink);
}

} // namespace inkling
