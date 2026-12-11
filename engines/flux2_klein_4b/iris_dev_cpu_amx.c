/*
 * iris_dev_cpu_amx.c — Turbo Pure-CPU Apple Silicon AMX (BNNS bf16) + Resident .sq4 Backend
 *
 * Zero Metal, zero GPU. Optimizations:
 *   - 8-stripe coarse Apple GCD parallelism (zero fine-grained dispatch thrashing)
 *   - 16-entry per-group bf16 LUT for .sq4 unpack + bit-shift group indexing for sparse columns
 *   - Zero nested BLAS oversubscription in attention (sequential Accelerate cblas_sgemm per head)
 *   - Cached bf16 L1/L2 low-rank factors (converted once per weight handle, not every call)
 *   - Fused .sq4 sparse-column unpack -> dense AMX BNNSMatMul for Post-SwiGLU active neurons
 *   - Reusable im2col scratch + 8-stripe conv2d for fast CPU AMX VAE
 *   - Optional IRIS_CPU_PROF=1 per-op wall-clock breakdown
 */
#include "iris_dev.h"
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

void iris_dev_linear_sq4_sparse_cols_f32(float *y, const uint16_t *x_compact,
                                         const iris_sq4_dev_weight_t *W,
                                         int rows, const int *keep_cols, int n_keep);
void iris_cpu_prof_reset_and_print(const char *tag);

#define N_STRIPES 8

static inline double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}

static struct {
    double unpack_ms, bnns_ms, lowrank_ms, sp_unpack_ms, sp_bnns_ms;
    double attn_ms, norm_ms, swiglu_ms, conv_ms, other_ms;
} g_prof;

void iris_cpu_prof_reset_and_print(const char *tag) {
    if (getenv("IRIS_CPU_PROF")) {
        fprintf(stderr,
                "[CPU_PROF %s] unpack=%.1fms bnns=%.1fms lr=%.1fms | sp_unp=%.1fms sp_bnns=%.1fms | attn=%.1fms norm=%.1fms swiglu=%.1fms conv=%.1fms\n",
                tag, g_prof.unpack_ms, g_prof.bnns_ms, g_prof.lowrank_ms,
                g_prof.sp_unpack_ms, g_prof.sp_bnns_ms,
                g_prof.attn_ms, g_prof.norm_ms, g_prof.swiglu_ms, g_prof.conv_ms);
    }
    memset(&g_prof, 0, sizeof(g_prof));
}

/* ========================================================================
 * Conversion helpers
 * ======================================================================== */
static inline float bf2f(uint16_t v) {
    uint32_t u = ((uint32_t)v) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f2bf(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static inline float fp16_to_f32(uint16_t h) {
    __fp16 v;
    memcpy(&v, &h, 2);
    return (float)v;
}

static inline BNNSNDArrayDescriptor bnns_mat(void *p, size_t rows, size_t cols, BNNSDataType dt) {
    BNNSNDArrayDescriptor d;
    memset(&d, 0, sizeof(d));
    d.flags = BNNSNDArrayFlagBackpropSet;
    d.layout = BNNSDataLayoutRowMajorMatrix;
    d.size[0] = cols;
    d.size[1] = rows;
    d.data = p;
    d.data_type = dt;
    d.data_scale = 1.0f;
    return d;
}

/* ========================================================================
 * Memory & Reusable Scratch
 * ======================================================================== */
typedef struct { const uint8_t *base; size_t bytes; } wrap_reg_t;
static wrap_reg_t g_wraps[64];
static int g_num_wraps = 0;

static uint16_t *g_w_bf16 = NULL;    static size_t g_w_bf16_cap = 0;
static float    *g_tmp_f32 = NULL;   static size_t g_tmp_f32_cap = 0;
static uint16_t *g_lr_bf16 = NULL;   static size_t g_lr_bf16_cap = 0;
static float    *g_lr_t = NULL;      static size_t g_lr_t_cap = 0;
static float    *g_lr_y = NULL;      static size_t g_lr_y_cap = 0;
static uint16_t *g_im2col = NULL;    static size_t g_im2col_cap = 0;

/* Small cache mapping W->l1 / W->l2 pointers -> pre-converted bf16 arrays (avoids per-call fp16->bf16!) */
#define LR_CACHE_MAX 512
typedef struct { const uint16_t *key; uint16_t *bf16; size_t n; } lr_cache_t;
static lr_cache_t g_lrc[LR_CACHE_MAX];
static int g_lrc_len = 0;

static uint16_t *get_cached_fp16_as_bf16(const uint16_t *src, size_t n) {
    for (int i = 0; i < g_lrc_len; i++) {
        if (g_lrc[i].key == src && g_lrc[i].n == n) return g_lrc[i].bf16;
    }
    if (g_lrc_len < LR_CACHE_MAX) {
        uint16_t *buf = aligned_alloc(64, ((n * 2 + 63) & ~(size_t)63));
        if (buf) {
            for (size_t i = 0; i < n; i++) buf[i] = f2bf(fp16_to_f32(src[i]));
            g_lrc[g_lrc_len].key = src;
            g_lrc[g_lrc_len].bf16 = buf;
            g_lrc[g_lrc_len].n = n;
            g_lrc_len++;
            return buf;
        }
    }
    return NULL;
}

static uint16_t *ensure_u16(uint16_t **p, size_t *cap, size_t n) {
    if (n > *cap) {
        free(*p);
        *p = aligned_alloc(64, ((n * 2 + 63) & ~(size_t)63));
        *cap = *p ? n : 0;
    }
    return *p;
}

static float *ensure_f32(float **p, size_t *cap, size_t n) {
    if (n > *cap) {
        free(*p);
        *p = aligned_alloc(64, ((n * 4 + 63) & ~(size_t)63));
        *cap = *p ? n : 0;
    }
    return *p;
}

int iris_dev_init(void) {
    fprintf(stderr, "CPU-AMX: Pure-CPU Apple Silicon BNNS bf16 + Resident .sq4 backend (8-stripe turbo)\n");
    return 1;
}
int iris_dev_available(void) { return 1; }
const char *iris_dev_name(void) { return "Apple Silicon CPU (BNNS bf16 AMX + .sq4)"; }

void iris_dev_cleanup(void) {
    iris_cpu_prof_reset_and_print("cleanup");
    free(g_w_bf16); g_w_bf16 = NULL; g_w_bf16_cap = 0;
    free(g_tmp_f32); g_tmp_f32 = NULL; g_tmp_f32_cap = 0;
    free(g_lr_bf16); g_lr_bf16 = NULL; g_lr_bf16_cap = 0;
    free(g_lr_t); g_lr_t = NULL; g_lr_t_cap = 0;
    free(g_lr_y); g_lr_y = NULL; g_lr_y_cap = 0;
    free(g_im2col); g_im2col = NULL; g_im2col_cap = 0;
    for (int i = 0; i < g_lrc_len; i++) free(g_lrc[i].bf16);
    g_lrc_len = 0;
    g_num_wraps = 0;
}

void *iris_dev_alloc(size_t bytes) {
    if (bytes == 0) bytes = 64;
    return aligned_alloc(64, (bytes + 63) & ~(size_t)63);
}
int iris_dev_wrap_region(void *base, size_t bytes) {
    if (g_num_wraps < 64) {
        g_wraps[g_num_wraps].base = (const uint8_t *)base;
        g_wraps[g_num_wraps].bytes = bytes;
        g_num_wraps++;
        return 1;
    }
    return 0;
}
int iris_dev_is_wrapped(const void *p) {
    const uint8_t *u = (const uint8_t *)p;
    for (int i = 0; i < g_num_wraps; i++) {
        if (u >= g_wraps[i].base && u < g_wraps[i].base + g_wraps[i].bytes) return 1;
    }
    return 0;
}
void iris_dev_free(void *p) { if (p && !iris_dev_is_wrapped(p)) free(p); }
void iris_dev_upload(void *dst, const void *src, size_t bytes) { if (dst != src && bytes > 0) memcpy(dst, src, bytes); }
void iris_dev_download(void *dst, const void *src, size_t bytes) { if (dst != src && bytes > 0) memcpy(dst, src, bytes); }
void iris_dev_upload_2d(void *dst, size_t dst_stride, const void *src, size_t src_stride, size_t row_bytes, size_t rows) {
    uint8_t *d = (uint8_t *)dst; const uint8_t *s = (const uint8_t *)src;
    for (size_t r = 0; r < rows; r++) memcpy(d + r * dst_stride, s + r * src_stride, row_bytes);
}
void iris_dev_sync(void) {}

void iris_dev_f32_to_bf16(uint16_t *dst, const float *src, size_t n) {
    for (size_t i = 0; i < n; i++) dst[i] = f2bf(src[i]);
}

/* ========================================================================
 * Dense BF16 Linear on Apple AMX (BNNSMatMul: A=bf16, B=bf16 -> C=f32)
 * ======================================================================== */
static void bnns_gemm_bf16_f32(float *y, const uint16_t *x, const uint16_t *W,
                               int rows, int in, int out) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    BNNSNDArrayDescriptor da = bnns_mat((void *)x, (size_t)rows, (size_t)in, BNNSDataTypeBFloat16);
    BNNSNDArrayDescriptor db = bnns_mat((void *)W, (size_t)out, (size_t)in, BNNSDataTypeBFloat16);
    BNNSNDArrayDescriptor dc = bnns_mat((void *)y, (size_t)rows, (size_t)out, BNNSDataTypeFloat32);
    if (BNNSMatMul(false, true, 1.0f, &da, &db, &dc, NULL, NULL) == 0) return;
#pragma clang diagnostic pop
    for (int r = 0; r < rows; r++) {
        for (int o = 0; o < out; o++) {
            float acc = 0.0f;
            const uint16_t *xr = x + (size_t)r * in;
            const uint16_t *wr = W + (size_t)o * in;
            for (int k = 0; k < in; k++) acc += bf2f(xr[k]) * bf2f(wr[k]);
            y[(size_t)r * out + o] = acc;
        }
    }
}

void iris_dev_linear_f32(float *y, const uint16_t *x, const uint16_t *W, int rows, int in, int out) {
    double t0 = now_ms();
    bnns_gemm_bf16_f32(y, x, W, rows, in, out);
    g_prof.bnns_ms += now_ms() - t0;
}

static void f32_to_bf16_striped(uint16_t *dst, const float *src, size_t n) {
    if (n < 32768) {
        for (size_t i = 0; i < n; i++) dst[i] = f2bf(src[i]);
        return;
    }
    dispatch_apply(N_STRIPES, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) {
        size_t i0 = (t * n) / N_STRIPES;
        size_t i1 = ((t + 1) * n) / N_STRIPES;
        for (size_t i = i0; i < i1; i++) dst[i] = f2bf(src[i]);
    });
}

void iris_dev_linear_bf16(uint16_t *y, const uint16_t *x, const uint16_t *W, int rows, int in, int out) {
    size_t n = (size_t)rows * out;
    float *tmp = ensure_f32(&g_tmp_f32, &g_tmp_f32_cap, n);
    iris_dev_linear_f32(tmp, x, W, rows, in, out);
    f32_to_bf16_striped(y, tmp, n);
}

/* ========================================================================
 * 8-Stripe .sq4 -> bf16 Unpacker + Cached Low-Rank Branch
 * ======================================================================== */
static void sq8_unpack_to_bf16_striped(uint16_t *dst, const iris_sq4_dev_weight_t *W) {
    const int out_f = (int)W->out_f;
    const int in_f = (int)W->in_f;
    const int gs = (int)W->group_size;
    const int ng = in_f / gs;
    const int8_t *qw = (const int8_t *)W->qweight;
    const uint16_t *sc = W->scales;
    dispatch_apply(N_STRIPES, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t stripe) {
        int r0 = (int)((stripe * (size_t)out_f) / N_STRIPES);
        int r1 = (int)(((stripe + 1) * (size_t)out_f) / N_STRIPES);
        for (int r = r0; r < r1; r++) {
            uint16_t *dr = dst + (size_t)r * in_f;
            const int8_t *qr = qw + (size_t)r * in_f;
            const uint16_t *sr = sc + (size_t)r * ng;
            for (int g = 0; g < ng; g++) {
                float s = fp16_to_f32(sr[g]);
                const int8_t *qg = qr + (size_t)g * gs;
                uint16_t *dg = dr + (size_t)g * gs;
                for (int k = 0; k < gs; k++) dg[k] = f2bf((float)qg[k] * s);
            }
        }
    });
}

static void sq4_unpack_to_bf16_striped(uint16_t *dst, const iris_sq4_dev_weight_t *W) {
    const int out_f = (int)W->out_f;
    const int in_f = (int)W->in_f;
    const int gs = (int)W->group_size;
    const int gs_half = gs >> 1;
    const int ng = in_f / gs;
    const int in_half = in_f >> 1;
    const uint8_t *qw = W->qweight;
    const uint16_t *sc = W->scales;

    dispatch_apply(N_STRIPES, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t stripe) {
        int r0 = (int)((stripe * (size_t)out_f) / N_STRIPES);
        int r1 = (int)(((stripe + 1) * (size_t)out_f) / N_STRIPES);
        uint16_t lut[16];
        for (int r = r0; r < r1; r++) {
            uint16_t *dr = dst + (size_t)r * in_f;
            const uint8_t *qr = qw + (size_t)r * in_half;
            const uint16_t *sr = sc + (size_t)r * ng;
            for (int g = 0; g < ng; g++) {
                float s = fp16_to_f32(sr[g]);
                for (int v = 0; v < 16; v++) lut[v] = f2bf((float)(v - 8) * s);
                const uint8_t *qg = qr + (size_t)g * gs_half;
                uint16_t *dg = dr + (size_t)g * gs;
                for (int k = 0; k < gs_half; k++) {
                    uint8_t b = qg[k];
                    dg[2 * k]     = lut[b & 0x0Fu];
                    dg[2 * k + 1] = lut[b >> 4];
                }
            }
        }
    });
}

static void add_sq4_lowrank_branch(float *y, const uint16_t *x, const iris_sq4_dev_weight_t *W, int rows) {
    if (!W->rank || !W->l1 || !W->l2) return;
    double t0 = now_ms();
    int R = (int)W->rank, K = (int)W->in_f, N = (int)W->out_f;

    uint16_t *l2_bf = get_cached_fp16_as_bf16(W->l2, (size_t)R * K);
    uint16_t *l1_bf = get_cached_fp16_as_bf16(W->l1, (size_t)N * R);
    uint16_t *t_bf  = ensure_u16(&g_lr_bf16, &g_lr_bf16_cap, (size_t)rows * R);
    float    *t_f32 = ensure_f32(&g_lr_t, &g_lr_t_cap, (size_t)rows * R);
    float    *y_lr  = ensure_f32(&g_lr_y, &g_lr_y_cap, (size_t)rows * N);

    bnns_gemm_bf16_f32(t_f32, x, l2_bf, rows, K, R);
    for (size_t i = 0; i < (size_t)rows * R; i++) t_bf[i] = f2bf(t_f32[i]);
    bnns_gemm_bf16_f32(y_lr, t_bf, l1_bf, rows, R, N);
    vDSP_vadd(y, 1, y_lr, 1, y, 1, (vDSP_Length)((size_t)rows * N));
    g_prof.lowrank_ms += now_ms() - t0;
}

void iris_dev_linear_sq4_f32(float *y, const uint16_t *x, const iris_sq4_dev_weight_t *W, int rows) {
    double t0 = now_ms();
    uint16_t *wb = ensure_u16(&g_w_bf16, &g_w_bf16_cap, (size_t)W->out_f * W->in_f);
    if (W->magic == 0x53513831u) sq8_unpack_to_bf16_striped(wb, W); else sq4_unpack_to_bf16_striped(wb, W);
    double t1 = now_ms();
    g_prof.unpack_ms += t1 - t0;
    bnns_gemm_bf16_f32(y, x, wb, rows, (int)W->in_f, (int)W->out_f);
    g_prof.bnns_ms += now_ms() - t1;
    add_sq4_lowrank_branch(y, x, W, rows);
}

void iris_dev_linear_sq4_bf16(uint16_t *y, const uint16_t *x, const iris_sq4_dev_weight_t *W, int rows) {
    size_t n = (size_t)rows * W->out_f;
    float *tmp = ensure_f32(&g_tmp_f32, &g_tmp_f32_cap, n);
    iris_dev_linear_sq4_f32(tmp, x, W, rows);
    f32_to_bf16_striped(y, tmp, n);
}

/* FUSED 8-STRIPE .sq4 SPARSE-COLUMN UNPACK -> DENSE AMX GEMM
 * Uses bit-shift group index (col >> gshift) and per-row precomputed 16-entry LUTs per group! */
void iris_dev_linear_sq4_sparse_cols_f32(float *y, const uint16_t *x_compact,
                                         const iris_sq4_dev_weight_t *W,
                                         int rows, const int *keep_cols, int n_keep) {
    double t0 = now_ms();
    const int out_f = (int)W->out_f;
    const int in_f = (int)W->in_f;
    const int gs = (int)W->group_size;
    int gshift = 6;
    while ((1 << gshift) < gs) gshift++;
    const int ng = in_f >> gshift;
    const int in_half = in_f >> 1;
    const uint8_t *qw = W->qweight;
    const uint16_t *sc = W->scales;

    uint16_t *wb = ensure_u16(&g_w_bf16, &g_w_bf16_cap, (size_t)out_f * n_keep);
    dispatch_apply(N_STRIPES, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t stripe) {
        int r0 = (int)((stripe * (size_t)out_f) / N_STRIPES);
        int r1 = (int)(((stripe + 1) * (size_t)out_f) / N_STRIPES);
        /* Precompute full per-row group LUT table [ng][16] (~6 KB, stays in L1!) */
        uint16_t lut[256][16];
        for (int r = r0; r < r1; r++) {
            uint16_t *dr = wb + (size_t)r * n_keep;
            const uint8_t *qr = qw + (size_t)r * in_half;
            const uint16_t *sr = sc + (size_t)r * ng;
            for (int g = 0; g < ng; g++) {
                float s = fp16_to_f32(sr[g]);
                for (int v = 0; v < 16; v++) lut[g][v] = f2bf((float)(v - 8) * s);
            }
            for (int j = 0; j < n_keep; j++) {
                int col = keep_cols[j];
                uint8_t b = qr[col >> 1];
                int nib = (col & 1) ? (b >> 4) : (b & 0x0Fu);
                dr[j] = lut[col >> gshift][nib];
            }
        }
    });
    double t1 = now_ms();
    g_prof.sp_unpack_ms += t1 - t0;

    bnns_gemm_bf16_f32(y, x_compact, wb, rows, n_keep, out_f);
    double t2 = now_ms();
    g_prof.sp_bnns_ms += t2 - t1;

    if (W->rank && W->l1 && W->l2) {
        int R = (int)W->rank, N = out_f;
        uint16_t *l2_full = get_cached_fp16_as_bf16(W->l2, (size_t)R * in_f);
        uint16_t *l1_bf   = get_cached_fp16_as_bf16(W->l1, (size_t)N * R);
        uint16_t *l2_sp   = ensure_u16(&g_lr_bf16, &g_lr_bf16_cap, (size_t)R * n_keep + (size_t)rows * R);
        uint16_t *t_bf    = l2_sp + (size_t)R * n_keep;
        float    *t_f32   = ensure_f32(&g_lr_t, &g_lr_t_cap, (size_t)rows * R);
        float    *y_lr    = ensure_f32(&g_lr_y, &g_lr_y_cap, (size_t)rows * N);

        for (int rr = 0; rr < R; rr++) {
            const uint16_t *src_r = l2_full + (size_t)rr * in_f;
            uint16_t *dst_r = l2_sp + (size_t)rr * n_keep;
            for (int j = 0; j < n_keep; j++) dst_r[j] = src_r[keep_cols[j]];
        }
        bnns_gemm_bf16_f32(t_f32, x_compact, l2_sp, rows, n_keep, R);
        for (size_t i = 0; i < (size_t)rows * R; i++) t_bf[i] = f2bf(t_f32[i]);
        bnns_gemm_bf16_f32(y_lr, t_bf, l1_bf, rows, R, N);
        vDSP_vadd(y, 1, y_lr, 1, y, 1, (vDSP_Length)((size_t)rows * N));
        g_prof.lowrank_ms += now_ms() - t2;
    }
}

/* ========================================================================
 * 8-Stripe Norms, RoPE, SwiGLU, Residuals
 * ======================================================================== */
void iris_dev_layer_norm_mod(uint16_t *out, const float *x,
                             const float *shift, const float *scale,
                             int rows, int dim, float eps) {
    double t0 = now_ms();
    dispatch_apply(N_STRIPES, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t st) {
        int r0 = (int)((st * (size_t)rows) / N_STRIPES);
        int r1 = (int)(((st + 1) * (size_t)rows) / N_STRIPES);
        for (int r = r0; r < r1; r++) {
            const float *xr = x + (size_t)r * dim;
            uint16_t *o = out + (size_t)r * dim;
            float sum = 0.0f;
            for (int i = 0; i < dim; i++) sum += xr[i];
            float mean = sum / (float)dim;
            float var = 0.0f;
            for (int i = 0; i < dim; i++) { float d = xr[i] - mean; var += d * d; }
            float inv = 1.0f / sqrtf(var / (float)dim + eps);
            for (int i = 0; i < dim; i++) {
                float n = (xr[i] - mean) * inv;
                if (scale) n *= (1.0f + scale[i]);
                if (shift) n += shift[i];
                o[i] = f2bf(n);
            }
        }
    });
    g_prof.norm_ms += now_ms() - t0;
}

void iris_dev_rms_norm_mod(uint16_t *out, const float *x, const float *w,
                           const float *scale, int rows, int dim, float eps) {
    double t0 = now_ms();
    dispatch_apply(N_STRIPES, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t st) {
        int r0 = (int)((st * (size_t)rows) / N_STRIPES);
        int r1 = (int)(((st + 1) * (size_t)rows) / N_STRIPES);
        for (int r = r0; r < r1; r++) {
            const float *xr = x + (size_t)r * dim;
            uint16_t *o = out + (size_t)r * dim;
            float s = 0.0f;
            for (int i = 0; i < dim; i++) s += xr[i] * xr[i];
            float inv = 1.0f / sqrtf(s / (float)dim + eps);
            for (int i = 0; i < dim; i++) {
                float v = xr[i] * inv * w[i];
                if (scale) v *= (1.0f + scale[i]);
                o[i] = f2bf(v);
            }
        }
    });
    g_prof.norm_ms += now_ms() - t0;
}

void iris_dev_rms_norm(uint16_t *out, const float *x, const float *w, int rows, int dim, float eps) {
    iris_dev_rms_norm_mod(out, x, w, NULL, rows, dim, eps);
}

void iris_dev_rms_norm_residual(float *x, const float *a, const float *w,
                                const float *gate, int rows, int dim, float eps) {
    dispatch_apply(N_STRIPES, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t st) {
        int r0 = (int)((st * (size_t)rows) / N_STRIPES);
        int r1 = (int)(((st + 1) * (size_t)rows) / N_STRIPES);
        for (int r = r0; r < r1; r++) {
            const float *ar = a + (size_t)r * dim;
            float *xr = x + (size_t)r * dim;
            float s = 0.0f;
            for (int i = 0; i < dim; i++) s += ar[i] * ar[i];
            float inv = 1.0f / sqrtf(s / (float)dim + eps);
            for (int i = 0; i < dim; i++) xr[i] += (gate ? tanhf(gate[i]) : 1.0f) * ar[i] * inv * w[i];
        }
    });
}

void iris_dev_head_norm_rope(uint16_t *x, int ld, const float *w,
                             const float *rope_cos, const float *rope_sin,
                             int seq, int heads, int head_dim, float eps, int split_half) {
    double t0 = now_ms();
    const int half = head_dim / 2;
    dispatch_apply(N_STRIPES, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t st) {
        int s0 = (int)((st * (size_t)seq) / N_STRIPES);
        int s1 = (int)(((st + 1) * (size_t)seq) / N_STRIPES);
        float vf[256];
        for (int s = s0; s < s1; s++) {
            const float *rc = rope_cos + (size_t)s * half;
            const float *rs = rope_sin + (size_t)s * half;
            for (int h = 0; h < heads; h++) {
                uint16_t *v = x + (size_t)s * ld + (size_t)h * head_dim;
                float sum2 = 0.0f;
                for (int d = 0; d < head_dim; d++) { float val = bf2f(v[d]); vf[d] = val; sum2 += val * val; }
                float inv = 1.0f / sqrtf(sum2 / (float)head_dim + eps);
                for (int i = 0; i < half; i++) {
                    int i0 = split_half ? i : 2 * i;
                    int i1 = split_half ? i + half : 2 * i + 1;
                    float a = vf[i0] * inv * w[i0];
                    float b = vf[i1] * inv * w[i1];
                    float c = rc[i], sn = rs[i];
                    v[i0] = f2bf(a * c - b * sn);
                    v[i1] = f2bf(b * c + a * sn);
                }
            }
        }
    });
    g_prof.norm_ms += now_ms() - t0;
}

/* Attention: Sequential per-head Accelerate cblas_sgemm (NO nested GCD oversubscription!) */
void iris_dev_attention(uint16_t *out, int ldo,
                        const uint16_t *q, const uint16_t *k, const uint16_t *v,
                        int ldi, int seq_q, int seq_k, int heads, int kv_heads,
                        int head_dim, float scale, int causal, const int *key_mask) {
    double t0 = now_ms();
    const int heads_per_kv = heads / kv_heads;
    float *Qh = aligned_alloc(64, (((size_t)seq_q * head_dim * 4 + 63) & ~(size_t)63));
    float *Kh = aligned_alloc(64, (((size_t)seq_k * head_dim * 4 + 63) & ~(size_t)63));
    float *Vh = aligned_alloc(64, (((size_t)seq_k * head_dim * 4 + 63) & ~(size_t)63));
    float *S  = aligned_alloc(64, (((size_t)seq_q * seq_k * 4 + 63) & ~(size_t)63));
    float *Oh = aligned_alloc(64, (((size_t)seq_q * head_dim * 4 + 63) & ~(size_t)63));

    int last_kv = -1;
    for (int h = 0; h < heads; h++) {
        int kv_h = h / heads_per_kv;
        for (int i = 0; i < seq_q; i++) {
            const uint16_t *qr = q + (size_t)i * ldi + (size_t)h * head_dim;
            float *dst = Qh + (size_t)i * head_dim;
            for (int d = 0; d < head_dim; d++) dst[d] = bf2f(qr[d]);
        }
        if (kv_h != last_kv) {
            for (int j = 0; j < seq_k; j++) {
                const uint16_t *kr = k + (size_t)j * ldi + (size_t)kv_h * head_dim;
                const uint16_t *vr = v + (size_t)j * ldi + (size_t)kv_h * head_dim;
                float *dk = Kh + (size_t)j * head_dim;
                float *dv = Vh + (size_t)j * head_dim;
                for (int d = 0; d < head_dim; d++) { dk[d] = bf2f(kr[d]); dv[d] = bf2f(vr[d]); }
            }
            last_kv = kv_h;
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    seq_q, seq_k, head_dim, scale, Qh, head_dim, Kh, head_dim, 0.0f, S, seq_k);

        dispatch_apply(N_STRIPES, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t st) {
            int i0 = (int)((st * (size_t)seq_q) / N_STRIPES);
            int i1 = (int)(((st + 1) * (size_t)seq_q) / N_STRIPES);
            for (int i = i0; i < i1; i++) {
                float *sr = S + (size_t)i * seq_k;
                float mx = -1e30f;
                for (int j = 0; j < seq_k; j++) {
                    int keep = (!causal || j <= i) && (!key_mask || key_mask[j] != 0 || (causal && j == 0));
                    if (!keep) sr[j] = -1e30f;
                    else if (sr[j] > mx) mx = sr[j];
                }
                float sum = 0.0f;
                for (int j = 0; j < seq_k; j++) {
                    float e = (sr[j] <= -1e29f) ? 0.0f : expf(sr[j] - mx);
                    sr[j] = e;
                    sum += e;
                }
                float inv = 1.0f / (sum + 1e-30f);
                for (int j = 0; j < seq_k; j++) sr[j] *= inv;
            }
        });

        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    seq_q, head_dim, seq_k, 1.0f, S, seq_k, Vh, head_dim, 0.0f, Oh, head_dim);

        for (int i = 0; i < seq_q; i++) {
            uint16_t *dst = out + (size_t)i * ldo + (size_t)h * head_dim;
            const float *src = Oh + (size_t)i * head_dim;
            for (int d = 0; d < head_dim; d++) dst[d] = f2bf(src[d]);
        }
    }
    free(Qh); free(Kh); free(Vh); free(S); free(Oh);
    g_prof.attn_ms += now_ms() - t0;
}

void iris_dev_swiglu(uint16_t *out, int ldo, const uint16_t *gate,
                     const uint16_t *up, int ldi, int rows, int cols) {
    double t0 = now_ms();
    dispatch_apply(N_STRIPES, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t st) {
        int r0 = (int)((st * (size_t)rows) / N_STRIPES);
        int r1 = (int)(((st + 1) * (size_t)rows) / N_STRIPES);
        for (int r = r0; r < r1; r++) {
            const uint16_t *gr = gate + (size_t)r * ldi;
            const uint16_t *ur = up + (size_t)r * ldi;
            uint16_t *dr = out + (size_t)r * ldo;
            for (int c = 0; c < cols; c++) {
                float g = bf2f(gr[c]);
                dr[c] = f2bf((g / (1.0f + expf(-g))) * bf2f(ur[c]));
            }
        }
    });
    g_prof.swiglu_ms += now_ms() - t0;
}

void iris_dev_residual(float *x, const float *a, const float *gate, int rows, int dim) {
    dispatch_apply(N_STRIPES, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t st) {
        int r0 = (int)((st * (size_t)rows) / N_STRIPES);
        int r1 = (int)(((st + 1) * (size_t)rows) / N_STRIPES);
        for (int r = r0; r < r1; r++) {
            float *xr = x + (size_t)r * dim;
            const float *ar = a + (size_t)r * dim;
            if (gate) {
                for (int c = 0; c < dim; c++) xr[c] += gate[c] * ar[c];
            } else {
                for (int c = 0; c < dim; c++) xr[c] += ar[c];
            }
        }
    });
}

void iris_dev_silu(float *x, size_t n) {
    for (size_t i = 0; i < n; i++) x[i] = x[i] / (1.0f + expf(-x[i]));
}
void iris_dev_add(float *x, const float *a, size_t n) { vDSP_vadd(x, 1, a, 1, x, 1, (vDSP_Length)n); }
void iris_dev_add_bias(float *y, const float *bias, int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        float *yr = y + (size_t)r * cols;
        vDSP_vadd(yr, 1, bias, 1, yr, 1, (vDSP_Length)cols);
    }
}
void iris_dev_fill_rows(float *out, const float *row, int rows, int dim) {
    for (int r = 0; r < rows; r++) memcpy(out + (size_t)r * dim, row, (size_t)dim * sizeof(float));
}

/* ========================================================================
 * 8-Stripe VAE Ops (Reused im2col buffer + BNNS bf16 AMX)
 * ======================================================================== */
void iris_dev_conv2d(float *out, const float *in, const uint16_t *w, const float *bias,
                     int h, int width, int cin, int cout, int k, int stride,
                     int pad_before, int pad_after) {
    double t0 = now_ms();
    int oh = (h + pad_before + pad_after - k) / stride + 1;
    int ow = (width + pad_before + pad_after - k) / stride + 1;
    int out_hw = oh * ow;
    int col_k = k * k * cin;

    uint16_t *col = ensure_u16(&g_im2col, &g_im2col_cap, (size_t)out_hw * col_k);
    if (!col) return;

    dispatch_apply(N_STRIPES, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t st) {
        int y0 = (int)((st * (size_t)oh) / N_STRIPES);
        int y1 = (int)(((st + 1) * (size_t)oh) / N_STRIPES);
        for (int oy = y0; oy < y1; oy++) {
            for (int ox = 0; ox < ow; ox++) {
                uint16_t *dst = col + ((size_t)oy * ow + ox) * (size_t)col_k;
                int idx = 0;
                for (int ky = 0; ky < k; ky++) {
                    int iy = oy * stride + ky - pad_before;
                    for (int kx = 0; kx < k; kx++) {
                        int ix = ox * stride + kx - pad_before;
                        if (iy >= 0 && iy < h && ix >= 0 && ix < width) {
                            const float *src = in + ((size_t)iy * width + ix) * (size_t)cin;
                            for (int c = 0; c < cin; c++) dst[idx++] = f2bf(src[c]);
                        } else {
                            memset(dst + idx, 0, (size_t)cin * 2);
                            idx += cin;
                        }
                    }
                }
            }
        }
    });

    bnns_gemm_bf16_f32(out, col, w, out_hw, col_k, cout);
    if (bias) iris_dev_add_bias(out, bias, out_hw, cout);
    g_prof.conv_ms += now_ms() - t0;
}

void iris_dev_group_norm(float *out, const float *in, const float *gamma, const float *beta,
                         int hw, int c, int groups, float eps, int silu) {
    int cg = c / groups;
    dispatch_apply(N_STRIPES, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t st) {
        int g0 = (int)((st * (size_t)groups) / N_STRIPES);
        int g1 = (int)(((st + 1) * (size_t)groups) / N_STRIPES);
        for (int g = g0; g < g1; g++) {
            int c0 = g * cg;
            double sum = 0.0;
            for (int p = 0; p < hw; p++) {
                const float *pr = in + (size_t)p * c + c0;
                for (int i = 0; i < cg; i++) sum += pr[i];
            }
            float mean = (float)(sum / ((double)hw * cg));
            double var = 0.0;
            for (int p = 0; p < hw; p++) {
                const float *pr = in + (size_t)p * c + c0;
                for (int i = 0; i < cg; i++) { float d = pr[i] - mean; var += (double)d * d; }
            }
            float inv = 1.0f / sqrtf((float)(var / ((double)hw * cg)) + eps);
            for (int p = 0; p < hw; p++) {
                const float *pr = in + (size_t)p * c + c0;
                float *orow = out + (size_t)p * c + c0;
                for (int i = 0; i < cg; i++) {
                    float v = (pr[i] - mean) * inv * gamma[c0 + i] + beta[c0 + i];
                    if (silu) v = v / (1.0f + expf(-v));
                    orow[i] = v;
                }
            }
        }
    });
}

void iris_dev_upsample2x(float *out, const float *in, int h, int width, int c) {
    int ow = width * 2;
    dispatch_apply(N_STRIPES, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t st) {
        int y0 = (int)((st * (size_t)h) / N_STRIPES);
        int y1 = (int)(((st + 1) * (size_t)h) / N_STRIPES);
        for (int y = y0; y < y1; y++) {
            for (int x = 0; x < width; x++) {
                const float *src = in + ((size_t)y * width + x) * (size_t)c;
                float *d00 = out + ((size_t)(2 * y) * ow + 2 * x) * (size_t)c;
                float *d01 = out + ((size_t)(2 * y) * ow + 2 * x + 1) * (size_t)c;
                float *d10 = out + ((size_t)(2 * y + 1) * ow + 2 * x) * (size_t)c;
                float *d11 = out + ((size_t)(2 * y + 1) * ow + 2 * x + 1) * (size_t)c;
                memcpy(d00, src, (size_t)c * sizeof(float));
                memcpy(d01, src, (size_t)c * sizeof(float));
                memcpy(d10, src, (size_t)c * sizeof(float));
                memcpy(d11, src, (size_t)c * sizeof(float));
            }
        }
    });
}
