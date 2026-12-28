#pragma once

// Loyal Puli's 512-point normalized Sylvester Hadamard transform with the per-row input scale:
// the rotation every Puli projection applies to its activations before the quantized product.
// The fused activation quantizers of ggml_bridge.cu use this warp form, which runs the exact
// butterfly order of the standalone rotate kernel (one warp per 512-value block, lane l holding
// e = r * 256 + l * 8 + j, j-butterflies 1/2/4, lane butterflies 1..16, then the r pair, the
// 2^-4.5 normalisation and a BF16 round), so the quantized bytes are those of rotating into a
// BF16 buffer and quantizing it. Free of the ggml headers.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace ninfer::ops::gguf::detail {

inline constexpr float kPuliHadamardNorm = 0.044194173824159216f; // 2^-4.5

// Rotates the 512-value block `x` (H_norm(in_scale * x)) with one warp and writes the BF16-rounded
// values to `out[512]` (shared memory). Every lane of the warp takes part; `lane` is the lane id.
__device__ __forceinline__ void puli_rotate_512_warp(const __nv_bfloat16* __restrict__ x,
                                                     const float* __restrict__ in_scale, int lane,
                                                     float* __restrict__ out) {
    float v[2][8];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int e = r * 256 + lane * 8 + j;
            v[r][j]     = __fmul_rn(__bfloat162float(x[e]), in_scale[e]);
        }
    }
    // Butterfly within j (strides 1, 2, 4 inside the 8 elements held by a lane).
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int s = 1; s < 8; s <<= 1) {
            float u[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (j & s) {
                    u[j] = v[r][j - s] - v[r][j];
                } else {
                    u[j] = v[r][j] + v[r][j + s];
                }
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) { v[r][j] = u[j]; }
        }
    }
    // Butterfly across lanes (strides 1, 2, 4, 8, 16).
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float peer = __shfl_xor_sync(0xFFFFFFFFu, v[r][j], s);
                v[r][j]          = (lane & s) ? (peer - v[r][j]) : (v[r][j] + peer);
            }
        }
    }
    // Butterfly on r (bit 8 of the 512 index: element index difference 256).
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float a = v[0][j] + v[1][j];
        const float b = v[0][j] - v[1][j];
        v[0][j]       = a;
        v[1][j]       = b;
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int e = r * 256 + lane * 8 + j;
            out[e]      = __bfloat162float(__float2bfloat16(__fmul_rn(v[r][j], kPuliHadamardNorm)));
        }
    }
}

} // namespace ninfer::ops::gguf::detail
