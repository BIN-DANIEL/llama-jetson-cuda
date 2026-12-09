#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static bool run_case(ggml_backend_t backend, int cols, int rows, int layout,
                     bool inplace, int pattern, bool scalar_weight,
                     double & max_abs, double & max_scaled) {
    const float eps = 1e-5f;
    const int offset = layout == 2 ? 1 : 0;
    const int stride = layout == 0 ? cols : cols * 2 + (layout == 2 ? 1 : 0);
    ggml_init_params params = { 2 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, rows);
    ggml_tensor * storage = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, offset + stride * rows);
    ggml_tensor * residual = ggml_view_2d(ctx, storage, cols, rows, stride * sizeof(float), offset * sizeof(float));
    ggml_tensor * weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, scalar_weight ? 1 : cols);
    ggml_tensor * x = ggml_scale(ctx, input, 1.0f);
    ggml_tensor * sum = inplace ? ggml_add_inplace(ctx, x, residual) : ggml_add(ctx, x, residual);
    ggml_tensor * norm = ggml_rms_norm(ctx, sum, eps);
    ggml_tensor * y = ggml_mul(ctx, norm, weight);
    ggml_tensor * consumer = ggml_scale(ctx, sum, 0.5f);
    ggml_set_name(sum, "test_residual_sum");
    ggml_set_name(y, "test_normalized");
    ggml_set_output(sum);
    ggml_set_output(y);
    ggml_set_output(consumer);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    ggml_build_forward_expand(graph, consumer);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) { std::fprintf(stderr, "allocation failed\n"); std::exit(2); }

    std::mt19937 rng(42 + cols + rows);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const float scales[] = { 1.0f, 0.0f, 1e-4f, 1e4f };
    std::vector<float> a(cols * rows), b(offset + stride * rows, 123.0f);
    std::vector<float> w(scalar_weight ? 1 : cols), ref_sum(a.size()), ref_y(a.size());
    for (float & v : a) v = dist(rng) * scales[pattern];
    for (float & v : w) v = dist(rng);
    for (int row = 0; row < rows; ++row) {
        double squares = 0;
        for (int col = 0; col < cols; ++col) {
            const int i = row * cols + col;
            b[offset + row * stride + col] = dist(rng) * scales[pattern];
            ref_sum[i] = a[i] + b[offset + row * stride + col];
            squares += double(ref_sum[i]) * ref_sum[i];
        }
        const double scale = 1.0 / std::sqrt(squares / cols + double(eps));
        for (int col = 0; col < cols; ++col) {
            const int i = row * cols + col;
            ref_y[i] = float(double(ref_sum[i]) * scale * w[scalar_weight ? 0 : col]);
        }
    }
    ggml_backend_tensor_set(input, a.data(), 0, a.size() * sizeof(float));
    ggml_backend_tensor_set(storage, b.data(), 0, b.size() * sizeof(float));
    ggml_backend_tensor_set(weight, w.data(), 0, w.size() * sizeof(float));
    bool ok = true;
    std::vector<float> actual_sum(a.size()), actual_y(a.size()), actual_consumer(a.size());
    for (int repeat = 0; repeat < 3; ++repeat) {
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) std::exit(3);
        ggml_backend_tensor_get(sum, actual_sum.data(), 0, a.size() * sizeof(float));
        ggml_backend_tensor_get(y, actual_y.data(), 0, a.size() * sizeof(float));
        ggml_backend_tensor_get(consumer, actual_consumer.data(), 0, a.size() * sizeof(float));
        for (size_t i = 0; i < a.size(); ++i) {
            const double error = std::abs(double(actual_y[i]) - ref_y[i]);
            const double tolerance = 1e-6 + 1e-5 * std::abs(double(ref_y[i]));
            max_abs = std::max(max_abs, error);
            max_scaled = std::max(max_scaled, error / tolerance);
            if (!std::isfinite(actual_y[i]) || error > tolerance || actual_sum[i] != ref_sum[i] ||
                actual_consumer[i] != ref_sum[i] * 0.5f) {
                std::fprintf(stderr, "FAIL cols=%d rows=%d layout=%d inplace=%d pattern=%d scalar=%d repeat=%d i=%zu sum=%g/%g y=%g/%g consumer=%g\n",
                    cols, rows, layout, inplace, pattern, scalar_weight, repeat, i,
                    actual_sum[i], ref_sum[i], actual_y[i], ref_y[i], actual_consumer[i]);
                ok = false;
                break;
            }
        }
        if (!ok) break;
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

int main() {
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) return 2;
    int cases = 0, failed = 0;
    double max_abs = 0, max_scaled = 0;
    for (int cols : { 31, 128, 512, 1024, 2048, 2559, 2560, 4096, 16384, 16388 })
    for (int rows : { 1, 7 })
    for (int layout : { 0, 1, 2 })
    for (bool inplace : { false, true })
    for (int pattern : { 0, 1, 2, 3 })
    for (bool scalar_weight : { false, true }) {
        ++cases;
        if (!run_case(backend, cols, rows, layout, inplace, pattern, scalar_weight, max_abs, max_scaled)) ++failed;
    }
    ggml_backend_free(backend);
    std::printf("cases=%d executions=%d failed=%d max_abs_error=%.9g max_tolerance_ratio=%.9g\n",
        cases, cases * 3, failed, max_abs, max_scaled);
    return failed ? 1 : 0;
}
