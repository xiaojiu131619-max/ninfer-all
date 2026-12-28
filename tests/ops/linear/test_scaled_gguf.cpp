// Tests for the fused 512-point scaled Hadamard GGUF projection (scaled_gguf_project): the fused
// rotated activation quantizers must produce exactly the bytes of rotating the BF16 rows with
// rotate_bf16_rows and quantizing the result with the plain quantizer, and the projection must
// equal the explicit product of that rotated activation and the matrix (vector kernel at or below
// the type's vector width, integer matrix kernel above it), including the output row scale.

#include "core/arena.h"
#include "core/device_buffer.h"
#include "core/layout.h"
#include "core/qtype.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/gguf_linear.h"
#include "ops/linear/gguf/scaled_hadamard.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace ninfer;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

Weight make_weight(QType qtype, const void* data, int n, int k) {
    const auto block = gguf_block_shape(qtype);
    Weight w;
    w.qtype   = qtype;
    w.layout  = QuantLayout::GgufBlocks;
    w.qdata   = data;
    w.payload = data;
    w.n = w.shape[0] = w.padded_shape[0] = n;
    w.k = w.shape[1] = w.padded_shape[1] = k;
    w.ndim       = 2;
    w.group_size = block.elements;
    w.group      = block.elements;
    return w;
}

struct Case {
    QType type;
    int n;
    int k;
};

// Random matrices: every byte of the blocks is random (the decoders accept any byte), which
// exercises all three chunk paths and both scales.
int run_quantize_and_project(const Case& c, std::mt19937& rng) {
    namespace g = ops::gguf;
    const auto block = gguf_block_shape(c.type);
    const int row_bytes = (c.k / block.elements) * block.bytes;
    std::vector<std::uint8_t> wbytes(std::size_t(c.n) * row_bytes);
    for (auto& b : wbytes) { b = std::uint8_t(rng() & 0xFF); }
    DeviceBuffer wdev(wbytes.size());
    wdev.copy_from_host(wbytes.data(), wbytes.size());
    const Weight w = make_weight(c.type, wdev.p, c.n, c.k);

    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> in_scale(c.k), out_scale(c.n);
    for (auto& s : in_scale) { s = nd(rng) * 0.75f; }
    for (auto& s : out_scale) { s = nd(rng) * 0.75f + 1.0f; }
    DeviceBuffer in_dev(in_scale.size() * 4), out_dev(out_scale.size() * 4);
    in_dev.copy_from_host(in_scale.data(), in_scale.size() * 4);
    out_dev.copy_from_host(out_scale.data(), out_scale.size() * 4);

    const bool ternary = c.type == QType::GGUF_TQ1_G;
    const ScaledHadamard scales{static_cast<const float*>(in_dev.p),
                                ternary ? static_cast<const float*>(out_dev.p) : nullptr, 512};
    if (!ops::detail::scaled_gguf_supported(w, scales)) {
        std::cerr << "FAIL scaled_gguf_supported rejected a supported case\n";
        return 1;
    }

    const int max_t = 40;
    std::vector<__nv_bfloat16> xh(std::size_t(c.k) * max_t);
    for (auto& v : xh) { v = __float2bfloat16(nd(rng)); }
    DeviceBuffer xdev(xh.size() * 2);
    xdev.copy_from_host(xh.data(), xh.size() * 2);

    int failures = 0;
    for (const int t : {1, 3, 8, 9, 17, 33}) {
        // 1) Fused activation quantizers vs. explicit rotate then plain quantize: bit-exact bytes.
        DeviceBuffer rotated(std::size_t(c.k) * t * 2);
        ops::gguf::rotate_bf16_rows(static_cast<const __nv_bfloat16*>(xdev.p),
                                    static_cast<const float*>(in_dev.p),
                                    static_cast<__nv_bfloat16*>(rotated.p), c.k, t, nullptr);

        const auto type       = ops::detail::gguf_type(c.type);
        const bool vector     = t <= g::vector_columns(type);
        const std::size_t abytes =
            vector ? g::vector_activation_bytes(c.k, t)
                   : g::matrix_activation_bytes(c.k, t);
        std::vector<std::uint8_t> act_ref(abytes), act_fused(abytes);
        DeviceBuffer ref_dev(abytes), fused_dev(abytes);
        if (vector) {
            g::quantize_vector_activation(static_cast<const __nv_bfloat16*>(rotated.p), c.k, t,
                                          nullptr, ref_dev.p, nullptr, false);
            g::quantize_vector_activation_rotated(
                static_cast<const __nv_bfloat16*>(xdev.p), static_cast<const float*>(in_dev.p),
                c.k, t, fused_dev.p, nullptr);
        } else {
            g::quantize_matrix_activation(type,
                                          static_cast<const __nv_bfloat16*>(rotated.p), c.k, t,
                                          nullptr, ref_dev.p, nullptr);
            g::quantize_matrix_activation_rotated(
                type, static_cast<const __nv_bfloat16*>(xdev.p),
                static_cast<const float*>(in_dev.p), c.k, t, fused_dev.p, nullptr);
        }
        check(cudaDeviceSynchronize(), "activation quantize");
        ref_dev.copy_to_host(act_ref.data(), act_ref.size());
        fused_dev.copy_to_host(act_fused.data(), act_fused.size());
        // The matrix activation carries a slack tail past its last block, which neither quantizer
        // writes; compare the bytes of the columns' blocks alone.
        const std::size_t used = vector ? act_ref.size() : std::size_t(t) * (c.k / 128) * 144;
        if (std::memcmp(act_ref.data(), act_fused.data(), used) != 0) {
            std::cerr << "FAIL fused quantizer bytes differ: type=" << int(c.type) << " k=" << c.k
                      << " T=" << t << (vector ? " (vector)" : " (matrix)") << '\n';
            ++failures;
        }

        // 2) Projection vs. explicit vector/matrix product of the rotated activation.
        const std::size_t bytes = ops::detail::scaled_gguf_project_bytes(w, t);
        WorkspaceArena work(bytes);
        DeviceBuffer got(std::size_t(c.n) * t * 4);
        ops::detail::scaled_gguf_project(w, scales, static_cast<const __nv_bfloat16*>(xdev.p), t,
                                         static_cast<float*>(got.p), c.n, work, nullptr);
        check(cudaDeviceSynchronize(), "scaled_gguf_project");

        DeviceBuffer ref(std::size_t(c.n) * t * 4);
        if (vector) {
            g::VectorOutput o;
            o.f32           = static_cast<float*>(ref.p);
            o.column_stride = c.n;
            o.row_scale     = ternary ? static_cast<const float*>(out_dev.p) : nullptr;
            g::vector_product(type, w.qdata, row_bytes, c.n, c.k, ref_dev.p, t, o, nullptr);
        } else {
            DeviceBuffer fixup(g::matrix_fixup_capacity_bytes());
            g::matrix_product(type, w.qdata, row_bytes, c.n, c.k, ref_dev.p, t,
                              static_cast<float*>(ref.p), c.n, fixup.p, nullptr, false, nullptr);
            if (ternary) {
                g::scale_out_rows(static_cast<float*>(ref.p),
                                  static_cast<const float*>(out_dev.p), c.n, t, c.n, nullptr);
            }
        }
        check(cudaDeviceSynchronize(), "reference product");
        std::vector<float> gh(std::size_t(c.n) * t), rh(std::size_t(c.n) * t);
        got.copy_to_host(gh.data(), gh.size() * 4);
        ref.copy_to_host(rh.data(), rh.size() * 4);
        std::size_t mismatches = 0;
        float worst            = 0;
        for (std::size_t i = 0; i < gh.size(); ++i) {
            // Random bytes of a block'd type may encode a NaN half scale; two NaNs compare equal here.
            if (std::isnan(gh[i]) && std::isnan(rh[i])) { continue; }
            if (gh[i] != rh[i]) {
                ++mismatches;
                worst = std::max(worst, std::abs(gh[i] - rh[i]));
            }
        }
        if (mismatches != 0) {
            std::cerr << "FAIL scaled_gguf_project differs from explicit product: type="
                      << int(c.type) << " k=" << c.k << " n=" << c.n << " T=" << t
                      << " mismatches=" << mismatches << " worst=" << worst << '\n';
            ++failures;
        }
        std::cout << "  type=" << int(c.type) << " n=" << c.n << " k=" << c.k << " T=" << t
                  << (vector ? " vector" : " matrix") << " ok\n";
    }
    return failures;
}

} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::cout << "SKIP: no CUDA device\n";
        return 77;
    }
    int failures = 0;
    std::mt19937 rng(20261228);
    // Shapes of the Puli projections and the token head, over the vector and matrix widths.
    for (const Case& c : {Case{QType::GGUF_TQ1_G, 128, 512}, Case{QType::GGUF_TQ1_G, 256, 1536},
                          Case{QType::GGUF_TQ1_G, 128, 6656}, Case{QType::GGUF_Q8_0, 128, 512},
                          Case{QType::GGUF_Q4_1, 128, 512}, Case{QType::GGUF_Q4_0, 128, 512}}) {
        failures += run_quantize_and_project(c, rng);
    }
    if (failures != 0) {
        std::cerr << "FAILED: " << failures << " checks\n";
        return 1;
    }
    std::cout << "ALL scaled GGUF tests passed\n";
    return 0;
}
