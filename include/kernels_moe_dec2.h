#pragma once

// ============================================================================
// kernels_moe_dec2.h — decode-MoE bandwidth work (2026-11-29).
//   * launch_moe_bw_probe: pure streaming read of exactly the bytes one decode MoE call touches
//     (8 experts x {gate_up qs, gate_up scales, down qs, down scales}); the practical roofline.
// Implemented in src/kernels_moe_dec2.hip.
// ============================================================================

#include "inkling_engine.h"

namespace inkling {

// Reads every byte of the 8 experts named in topk_ids[0..7] (NVFP4 layout) with 16-byte non-temporal
// loads and XOR-folds them into sink[0..grid*256) so the loads cannot be elided. grid = #blocks of 256.
void launch_moe_bw_probe(const SoaNVFP4Experts & gate_up, const SoaNVFP4Experts & down,
                         const int32_t * topk_ids, unsigned * sink, int grid, hipStream_t stream);

// Runs ~64 KB of straight-line code on `grid` single-wave blocks (>= 2 waves per WGP at grid 192) so the
// next kernel starts with a cold instruction cache, as in the real decode graph. in: 64 floats; out: grid*32.
// kind 0 = ~64 KB of code, 1 = tiny (~200 B, warm-code control), 2 = ~16 KB. ts (optional): per-block end stamps.
void launch_icache_flush(const float * in, float * out, int grid, hipStream_t stream,
                         unsigned long long * ts = nullptr, int kind = 0);

// Reads `bytes` of `buf` with normal (L2/MALL-allocating) loads; sink needs 384*256 entries.
void launch_l2_thrash(const void * buf, size_t bytes, unsigned * sink, hipStream_t stream);
// Same kernel with a chosen grid (blocks of 256); sink needs grid*256 entries.
void launch_l2_prefetch(const void * buf, size_t bytes, unsigned * sink, int grid, hipStream_t stream);

} // namespace inkling
