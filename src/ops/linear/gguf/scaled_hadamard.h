#pragma once

#include "core/arena.h"
#include "core/matrix_basis.h"

#include <cuda_bf16.h>

namespace ninfer::ops::detail {

[[nodiscard]] std::size_t scaled_project_bytes(const Weight& w, int columns);

// Write N values per column into a possibly wider FP32 plane. Keep the transformed
// activations and decoded gains FP32 through the product, including prompt GEMMs.
void scaled_project(const Weight& w, ScaledHadamard scales, const __nv_bfloat16* x, int columns,
                    float* out, int stride, WorkspaceArena& workspace, cudaStream_t stream);

// The inverse order for a token table: diag(input) H times each gathered row. The main
// model consumes FP32 rows, the shared drafter consumes BF16 rows before normalization.
void scaled_embed(const Weight& table, ScaledHadamard scales, const std::int32_t* ids, int columns,
                  float* rows, __nv_bfloat16* draft_rows, cudaStream_t stream);

// Fast path for a 512-point scaled projection whose matrix is a resident GGUF block matrix
// (TQ1_G, Q8_0, Q4_0 or Q4_1, whole 128-row tiles): the rotation and the channel factors are
// fused into the GGUF activation quantizers and the output store (ggml's q8_1 arithmetic, the
// same product gguf_project runs), instead of the FP32 exact path above. Tensor-core products
// above the type's vector width; the vector kernel at or below it.
[[nodiscard]] bool scaled_gguf_supported(const Weight& w, ScaledHadamard scales);
[[nodiscard]] std::size_t scaled_gguf_project_bytes(const Weight& w, int columns);
void scaled_gguf_project(const Weight& w, ScaledHadamard scales, const __nv_bfloat16* x,
                         int columns, float* out, int stride, WorkspaceArena& workspace,
                         cudaStream_t stream);

} // namespace ninfer::ops::detail
