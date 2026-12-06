// nib (exact, default ON via cmake option NIB_DPP_SHFL): force-included into every HIP kernel TU.
// Disable with cmake -DNIB_DPP_SHFL=OFF. Routes __shfl_xor(var, laneMask, width) for 4-byte types to
// DPP when laneMask is a compile-time constant below width: row_xmask (1/2/4/8, xor inside a row of 16) and
// v_permlanex16 (16, swaps the two rows of a wave32). Each lane receives the value of lane ^ laneMask -- the same
// partner the ds_bpermute-based HIP implementation reads -> results are bit-identical; only the latency changes.
// Anything else (non-constant mask, mask >= width, 8-byte types) calls the original HIP __shfl_xor.
#pragma once
#include <hip/hip_runtime.h>

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1100__)
template <typename T>
static __device__ __forceinline__ T nib_shfl_xor_dpp(T var, int laneMask, int width = 32) {
    if constexpr (sizeof(T) == 4) {
        if (__builtin_constant_p(laneMask) && __builtin_constant_p(width) && laneMask > 0 && laneMask < width && width <= 32) {
            const int v = __builtin_bit_cast(int, var);
            int r;
            switch (laneMask) {
                case 1:  r = __builtin_amdgcn_update_dpp(0, v, 0x161, 0xF, 0xF, false); return __builtin_bit_cast(T, r);
                case 2:  r = __builtin_amdgcn_update_dpp(0, v, 0x162, 0xF, 0xF, false); return __builtin_bit_cast(T, r);
                case 4:  r = __builtin_amdgcn_update_dpp(0, v, 0x164, 0xF, 0xF, false); return __builtin_bit_cast(T, r);
                case 8:  r = __builtin_amdgcn_update_dpp(0, v, 0x168, 0xF, 0xF, false); return __builtin_bit_cast(T, r);
                case 16: r = __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, false, false); return __builtin_bit_cast(T, r);
                default: break;
            }
        }
    }
    return (__shfl_xor)(var, laneMask, width);
}
#define __shfl_xor(...) nib_shfl_xor_dpp(__VA_ARGS__)
#endif
