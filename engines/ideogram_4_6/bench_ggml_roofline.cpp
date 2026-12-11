#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-metal.h"
#include <cstdio>
#include <chrono>
#include <vector>

static double bench_mm(ggml_backend_t backend, ggml_type wtype, int K, int N, int M, int iters) {
    ggml_context* ctx = ggml_init({ 64 * 1024 * 1024, NULL, true });
    ggml_tensor* W = ggml_new_tensor_2d(ctx, wtype, K, N);
    ggml_tensor* X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    std::vector<uint8_t> z(ggml_nbytes(W), 0); ggml_backend_tensor_set(W, z.data(), 0, z.size());
    std::vector<float> xf(size_t(K)*M, 0.01f); ggml_backend_tensor_set(X, xf.data(), 0, xf.size()*4);

    ggml_context* gctx = ggml_init({ 16 * 1024 * 1024, NULL, true });
    ggml_tensor* Y = ggml_mul_mat(gctx, W, X);
    ggml_cgraph* gf = ggml_new_graph(gctx);
    ggml_build_forward_expand(gf, Y);
    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    ggml_gallocr_alloc_graph(allocr, gf);
    ggml_backend_graph_compute(backend, gf);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) ggml_backend_graph_compute(backend, gf);
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iters;
    ggml_gallocr_free(allocr); ggml_free(gctx); ggml_backend_buffer_free(buf); ggml_free(ctx);
    return dt;
}

static double bench_fa(ggml_backend_t backend, int D, int H, int M, int iters) {
    ggml_context* ctx = ggml_init({ 64 * 1024 * 1024, NULL, true });
    ggml_tensor* Q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, M, H, 1);
    ggml_tensor* K = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, M, H, 1);
    ggml_tensor* V = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, M, H, 1);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    std::vector<uint8_t> z1(ggml_nbytes(Q), 0); ggml_backend_tensor_set(Q, z1.data(), 0, z1.size());
    std::vector<uint8_t> z2(ggml_nbytes(K), 0); ggml_backend_tensor_set(K, z2.data(), 0, z2.size());
    ggml_backend_tensor_set(V, z2.data(), 0, z2.size());

    ggml_context* gctx = ggml_init({ 16 * 1024 * 1024, NULL, true });
    ggml_tensor* Y = ggml_flash_attn_ext(gctx, Q, K, V, NULL, 1.0f / 16.0f, 0.0f, 0.0f);
    ggml_cgraph* gf = ggml_new_graph(gctx);
    ggml_build_forward_expand(gf, Y);
    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    ggml_gallocr_alloc_graph(allocr, gf);
    ggml_backend_graph_compute(backend, gf);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) ggml_backend_graph_compute(backend, gf);
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iters;
    ggml_gallocr_free(allocr); ggml_free(gctx); ggml_backend_buffer_free(buf); ggml_free(ctx);
    return dt;
}

int main() {
    ggml_backend_t backend = ggml_backend_metal_init();
    const int M = 1041;
    // Exact 5 GEMMs per layer in Ideogram 4.6:
    struct Shape { const char* name; int K, N; };
    Shape shapes[] = {
        {"qkv (4608->13824)", 4608, 13824},
        {"o   (4608->4608) ", 4608, 4608},
        {"w1  (4608->12288)", 4608, 12288},
        {"w3  (4608->12288)", 4608, 12288},
        {"w2  (12288->4608)", 12288, 4608},
    };
    double sum_q4k = 0, sum_q40 = 0, sum_q80 = 0, sum_f16 = 0;
    for (auto& s : shapes) {
        double d_q4k = bench_mm(backend, GGML_TYPE_Q4_K, s.K, s.N, M, 6);
        double d_q40 = bench_mm(backend, GGML_TYPE_Q4_0, s.K, s.N, M, 6);
        double d_q80 = bench_mm(backend, GGML_TYPE_Q8_0, s.K, s.N, M, 6);
        double d_f16 = bench_mm(backend, GGML_TYPE_F16,  s.K, s.N, M, 6);
        sum_q4k += d_q4k; sum_q40 += d_q40; sum_q80 += d_q80; sum_f16 += d_f16;
        double fl = 2.0 * M * s.K * s.N / 1e12;
        printf("%-18s | Q4_K=%5.1fms (%.2fT) | Q4_0=%5.1fms (%.2fT) | Q8_0=%5.1fms (%.2fT) | F16=%5.1fms (%.2fT)\n",
               s.name, d_q4k*1e3, fl/d_q4k, d_q40*1e3, fl/d_q40, d_q80*1e3, fl/d_q80, d_f16*1e3, fl/d_f16);
    }
    double fa = bench_fa(backend, 256, 18, M, 10);
    printf("\nFlashAttn (dk=256, H=18, M=%d): %.2f ms/layer -> 34L = %.2f s\n", M, fa*1e3, fa*34);
    printf("34-Layer GEMMs total:\n");
    printf("  Q4_K: %.2f s (+ FA = %.2f s)\n", sum_q4k*34, (sum_q4k+fa)*34);
    printf("  Q4_0: %.2f s (+ FA = %.2f s)\n", sum_q40*34, (sum_q40+fa)*34);
    printf("  Q8_0: %.2f s (+ FA = %.2f s)\n", sum_q80*34, (sum_q80+fa)*34);
    printf("  F16 : %.2f s (+ FA = %.2f s)\n", sum_f16*34, (sum_f16+fa)*34);
    ggml_backend_free(backend);
    return 0;
}
