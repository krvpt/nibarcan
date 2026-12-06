#pragma once
// "PDL on AMD": dependent kernels launched with the AQL barrier bit cleared
// (hipExtAnyOrderLaunch) so the consumer's blocks become resident while the producer still runs, stage
// their first weights, and only then wait in-kernel for the producer's completion counter.
//
// Every chain-capable kernel takes a trailing `NibChain ch` argument. Captured graphs pass NibChain{}
// (all null) -> nib_chain_wait / nib_chain_signal are no-ops and the kernel is unchanged. The direct
// replayer (nib_direct.h, NIB_DIRECT=2) patches the argument per node:
//   prev/target : the predecessor node's counter and the value it reaches when the predecessor is done
//                 (epoch * predecessor grid size; counters are monotonic, never reset)
//   self        : this node's counter, +1 per block when the block has finished all its stores
//   err         : incremented when a wait times out (the run is then invalid, but the GPU never hangs)
#include <hip/hip_runtime.h>

// Counters are spread over NIB_CHAIN_LANES cache lines (block b adds to line b % LANES) so thousands of
// small blocks don't serialize on one L2 atomic address; the waiter checks all lines with one wave load.
#define NIB_CHAIN_LANES 32
#define NIB_CHAIN_STRIDE 32   // ints between lines (128 B)
struct NibChain {
    const int * prev;        // predecessor's counter block (LANES lines)
    int         epoch;       // replay count (counters are monotonic)
    int         pred_blocks; // predecessor grid size
    int *       self;        // this node's counter block
    int *       err;
    int         skip_from;   // > 0: blocks with linear id >= skip_from skip the poll (see nib_chain_wait)
    int         inv_flags;   // EXPERIMENT switches: 8 = relaxed polls, 16 = wave-0-only GL1 inv, 32 = wave-0-only
                             // s_dcache_inv; timing-only (unsafe): 1 = late blocks skip s_dcache_inv, 2 = late blocks skip
                             // gl0/gl1 inv, 4 = no block does s_dcache_inv
};

#if defined(__HIP__) || defined(__HIPCC__)   // device helpers: HIP-Clang only (engine.cpp is built by g++)
#include "nib_arch.h"

// Wait until the predecessor finished; then make its stores visible to every lane of this block.
static __device__ __forceinline__ void nib_chain_wait(const NibChain & c) {
    if (c.prev == nullptr) return;
    // Workgroups are dispatched in linear-id order and at most `skip_from / 2` of this kernel's blocks fit on
    // the GPU at once (the replayer passes 2x the wave-slot bound), so a block with id >= skip_from can only
    // have been dispatched after an earlier block of this kernel exited -- i.e. after that block saw the
    // producer complete. Such late blocks skip the L2 round trip (they still invalidate their caches below).
    const unsigned lin = blockIdx.x + blockIdx.y * gridDim.x + blockIdx.z * gridDim.x * gridDim.y;
    const bool late = c.skip_from > 0 && lin >= (unsigned)c.skip_from;
    const int f = c.inv_flags;
    if (!late) {
        if (threadIdx.y == 0 && threadIdx.x < 32) {   // wave 0: lane j watches line j
            const int j = (int)threadIdx.x;
            const int nb = c.pred_blocks;
            const int cnt_j = (j < nb) ? ((nb - 1 - j) / NIB_CHAIN_LANES + 1) : 0;
            const int tgt = c.epoch * cnt_j;
            int it = 0;
            while (true) {
                // bit 8: relaxed polls (agent-scope atomic loads read L2 without invalidating GL1/L0 per spin);
                // the acquire invalidations below then run once.
                const int v = (cnt_j <= 0) ? tgt
                            : (f & 8) ? __hip_atomic_load(c.prev + j * NIB_CHAIN_STRIDE, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)
                                      : __hip_atomic_load(c.prev + j * NIB_CHAIN_STRIDE, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                if (__all(v >= tgt)) break;
                __builtin_amdgcn_s_sleep(1);
                if (++it > (1 << 22)) {   // ~0.1-0.3 s: give up (wrong output, flagged) instead of hanging the GPU
                    if (j == 0 && c.err) __hip_atomic_fetch_add(c.err, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    break;
                }
            }
            // relaxed polls: one acquire after the observed release (formal happens-before for the barrier below)
            if (f & 8) __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    // EXPERIMENT bits 16 / 32: only wave 0 invalidates GL1 (shared by the shader array) / the scalar cache
    // (shared by the WGP), before the barrier; the other waves then only drop their CU's L0.
    const bool w0 = (threadIdx.x + threadIdx.y * blockDim.x) < 32;
    if ((f & (16 | 32)) && w0) {
        if ((f & 16) && !(late && (f & 2))) asm volatile("s_waitcnt vmcnt(0)\n\tbuffer_gl1_inv\n\tbuffer_gl0_inv" ::: "memory");
        if ((f & 32) && !(f & 4) && !(late && (f & 1))) asm volatile("s_dcache_inv\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
    }
    if (!late || (f & (16 | 32))) __syncthreads();
    if (!(late && (f & 2))) {
        if (f & 16) asm volatile("buffer_gl0_inv" ::: "memory");
        else inkling::nib_inv_l0_l1();
    }
    // The CP's dispatch-time acquire ran before the producer finished: also drop scalar-cache lines that
    // uniform (s_load) reads of producer data could otherwise hit.
    if (!(f & 32) && !(f & 4) && !(late && (f & 1))) asm volatile("s_dcache_inv\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
}

// Called by every thread of the block after its last global store.
static __device__ __forceinline__ void nib_chain_signal(const NibChain & c) {
    if (c.self == nullptr) return;
    inkling::nib_flush_stores();
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        const unsigned lin = blockIdx.x + blockIdx.y * gridDim.x + blockIdx.z * gridDim.x * gridDim.y;
        __hip_atomic_fetch_add(c.self + (lin % NIB_CHAIN_LANES) * NIB_CHAIN_STRIDE, 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
}
#endif

// Host side: chain-capable kernels register (host stub pointer -> #params, role).
enum NibChainRole { NIB_CHAIN_WAIT = 1, NIB_CHAIN_SIGNAL = 2 };
// Matched by kernel base name (every instantiation of a template has the same parameter count).
struct NibChainKernel { const char * base; int nargs; int role; };
// EXPERIMENT: a kernel with the same parameter list that the direct replayer may launch instead of `orig`
// (policy `sub=BASE`), with grid (grid_x, 1, 1).
struct NibSubKernel { const char * base; const void * orig; const void * sub; unsigned grid_x; };
template <typename... A> constexpr int nib_nargs(void (*)(A...)) { return (int)sizeof...(A); }
