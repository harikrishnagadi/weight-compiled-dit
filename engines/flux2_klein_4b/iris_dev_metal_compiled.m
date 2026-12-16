/*
 * Iris device backend for Apple GPUs (Metal).
 *
 * Implements iris_dev.h on Metal. Apple GPUs use unified memory, so device
 * "pointers" are the CPU addresses of shared-storage MTLBuffers: a sorted
 * allocation table maps any pointer inside a buffer back to (buffer, offset)
 * when an operation is encoded. Work is encoded in order into one command
 * buffer, which iris_dev_sync() / iris_dev_download() commit and wait for
 * (uploads wait too, since they write the buffers from the CPU). GEMMs and
 * attention use MPSGraph (bf16 inputs, f32 accumulation); the other
 * operations are compute kernels compiled at init.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include "iris_dev.h"
#include <stdio.h>
#include <string.h>

#define EW_THREADS 256
#define ROW_THREADS 256
#define CONV_SCRATCH ((size_t)256 << 20)   /* im2col buffer budget (bytes) */
#define GN_BLOCKS 64

static int g_ready = 0;
static char g_name[256] = "none";
static id<MTLDevice> g_device;
static id<MTLCommandQueue> g_queue;
static id<MTLCommandBuffer> g_cmd;              /* open command buffer, or nil */
static NSMutableArray<id<MTLBuffer>> *g_buffers; /* sorted by contents address */
static NSMutableArray<id<MTLBuffer>> *g_nocopy;  /* wrapped host regions, not owned */
static id<MTLBuffer> g_dummy;                   /* bound for NULL arguments */
static NSMutableDictionary *g_graphs;           /* MPSGraph cache by shape key */
static NSMutableDictionary *g_mpsmm;            /* MPSMatrixMultiplication cache */

/* Scratch for attention (contiguous q, k, v, out), convolution, GroupNorm. */
static uint16_t *g_attn_scratch = NULL;
static size_t g_attn_scratch_elems = 0;
static uint16_t *g_conv_scratch = NULL;
/* f32 scratch for the wide multiply: x, W and (for bf16 results) y. Fixed
 * buffers, grown to the largest shape seen and then reused, because a fresh
 * 340 MB allocation per multiply swaps the machine when memory is full. */
static float *g_wide[3];
static size_t g_wide_cap[3];
static float *g_lr_scratch[2];
static size_t g_lr_cap[2];
static uint16_t *g_sq4_h[3];       /* fp16 scratch for .sq4: x_h, w_h (half of f32!), t_h */
static size_t g_sq4_h_cap[3];
static float *g_gn_scratch = NULL;
static size_t g_gn_scratch_size = 0;

static id<MTLComputePipelineState> p_f32_to_bf16, p_bf16_to_f32, p_bf16_to_fp16, p_fp16_to_f32,
    p_sq4_dequant_f32, p_sq4_dequant_fp16_v4, p_nf4_dequant_fp16_v4, p_sq8_dequant_fp16_v4,
    p_sq4_fused_64x64x16, p_nunchaku_w4_r32_fused, p_nunchaku_nf4_r32_fused, p_mfa_sdpa_d128,
    p_mpp_nf4_f32, p_mpp_nf4_bf16, p_mpp_w4_f32, p_mpp_w4_bf16, p_mpp_sq8_f32, p_mpp_sq8_bf16,
    p_silu, p_add, p_add_bias, p_swiglu,
    p_residual, p_fill_rows, p_layer_norm_mod, p_rms_norm, p_rms_norm_residual,
    p_key_mask_bias, p_causal_mask_bias,
    p_head_norm_rope, p_copy_2d, p_im2col,
    p_gn_partial, p_gn_finalize, p_gn_apply, p_upsample2x;

/* ========================================================================
 * Kernels
 * ======================================================================== */

static NSString *kernel_source = @R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float bf2f(ushort v) { return as_type<float>(uint(v) << 16); }
inline ushort f2bf(float f) {
    uint u = as_type<uint>(f);
    u += 0x7FFF + ((u >> 16) & 1);
    return ushort(u >> 16);
}

/* Sum (or max) over the threadgroup; the size must be a power of two. */
inline float group_reduce(float v, threadgroup float *sh, uint tid, uint n, bool is_max) {
    sh[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = n / 2; s > 0; s >>= 1) {
        if (tid < s) sh[tid] = is_max ? max(sh[tid], sh[tid + s]) : sh[tid] + sh[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float r = sh[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

kernel void f32_to_bf16(device ushort *dst, device const float *src, constant ulong &n,
                        uint i [[thread_position_in_grid]]) {
    if (i < n) dst[i] = f2bf(src[i]);
}

kernel void bf16_to_f32(device float *dst, device const ushort *src, constant ulong &n,
                        uint i [[thread_position_in_grid]]) {
    if (i < n) dst[i] = as_type<float>(((uint)src[i]) << 16);
}

kernel void bf16_to_fp16(device half *dst, device const ushort *src, constant ulong &n,
                         uint i [[thread_position_in_grid]]) {
    if (i < n) dst[i] = half(clamp(as_type<float>(((uint)src[i]) << 16), -65504.0f, 65504.0f));
}

kernel void fp16_to_f32(device float *dst, device const half *src, constant ulong &n,
                        uint i [[thread_position_in_grid]]) {
    if (i < n) dst[i] = float(src[i]);
}

kernel void sq4_dequant_f32(device float *dst, device const uchar *qw, device const half *scales,
                            constant uint &K_half, constant uint &group_shift,
                            constant uint &num_groups, constant ulong &total_bytes,
                            uint idx [[thread_position_in_grid]]) {
    if (idx >= total_bytes) return;
    uint row = idx / K_half;
    uint col_h = idx % K_half;
    uint g = (col_h << 1) >> group_shift;
    float s = float(scales[(ulong)row * num_groups + g]);
    uchar b = qw[idx];
    float v0 = float(int(b & 0x0Fu) - 8) * s;
    float v1 = float(int((b >> 4) & 0x0Fu) - 8) * s;
    ulong out_i = ((ulong)row * (K_half << 1)) + (col_h << 1);
    dst[out_i] = v0;
    dst[out_i + 1] = v1;
}

/* Vectorized INT8 -> FP16 dequant: 1 thread unpacks char4 -> half4 (lossless 38+ dB!). */
kernel void sq8_dequant_fp16_v4(device half4 *dst, device const char4 *qw,
                                device const half *scales, constant uint &K_c4,
                                constant uint &gshift_c4, constant uint &num_groups,
                                constant ulong &total_c4, uint idx [[thread_position_in_grid]]) {
    if (idx >= total_c4) return;
    uint row = idx / K_c4;
    uint col_c4 = idx % K_c4;
    half s = scales[(ulong)row * num_groups + (col_c4 >> gshift_c4)];
    dst[idx] = half4(qw[idx]) * s;
}

/* Exact NormalFloat4 quantiles in [-1, 1] (QLoRA / SVDQuant NF4) */
constant half NF4_LUT[16] = {
    half(-1.0000000f), half(-0.6961928f), half(-0.5250731f), half(-0.3949175f),
    half(-0.2844414f), half(-0.1847734f), half(-0.0910500f), half( 0.0000000f),
    half( 0.0795803f), half( 0.1609302f), half( 0.2461123f), half( 0.3379152f),
    half( 0.4407098f), half( 0.5626170f), half( 0.7229568f), half( 1.0000000f)
};

/* Vectorized NF4 -> FP16 dequant: 1 thread unpacks uchar4 (8 weights) -> half4 x 2 via LUT. */
kernel void nf4_dequant_fp16_v4(device half4 *dst, device const uchar4 *qw,
                                device const half *scales, constant uint &K_u4,
                                constant uint &gshift_u4, constant uint &num_groups,
                                constant ulong &total_u4, uint idx [[thread_position_in_grid]]) {
    if (idx >= total_u4) return;
    uint row = idx / K_u4;
    uint col_u4 = idx % K_u4;
    half s = scales[(ulong)row * num_groups + (col_u4 >> gshift_u4)];
    uchar4 b = qw[idx];
    dst[idx * 2]     = half4(NF4_LUT[b.x & 0xFu], NF4_LUT[b.x >> 4], NF4_LUT[b.y & 0xFu], NF4_LUT[b.y >> 4]) * s;
    dst[idx * 2 + 1] = half4(NF4_LUT[b.z & 0xFu], NF4_LUT[b.z >> 4], NF4_LUT[b.w & 0xFu], NF4_LUT[b.w >> 4]) * s;
}

/* Nunchaku-Metal: Single-Pass Fused (W4 or NF4) + Low-Rank FP16 (Z @ L1^T) in registers (BK=32). */
template<bool USE_NF4>
inline void nunchaku_fused_impl(device float *Y, device const half *X,
                                device const uchar *QW, device const half *Scales,
                                device const half *Z, device const half *L1,
                                threadgroup half *As, threadgroup half *Bs,
                                threadgroup float (*Cs)[64],
                                uint M, uint N, uint K, uint R, uint gshift,
                                uint2 tgid, uint tid, uint sg_id, uint lane) {
    constexpr uint BM = 64, BN = 64, BK = 32, STR = 40;
    uint tg_m = tgid.x * BM, tg_n = tgid.y * BN;
    uint sg_m = (sg_id >> 1) * 32, sg_n = (sg_id & 1) * 32;

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; i++)
        #pragma unroll
        for (uint j = 0; j < 4; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint row = tid >> 1, col = (tid & 1u) * 16u;
    uint gm = tg_m + row, gn = tg_n + row;
    bool m_ok = (gm < M), n_ok = (gn < N);
    uint Kh = K >> 1, ng = K >> gshift;

    for (uint kb = 0; kb < K; kb += BK) {
        threadgroup half4 *ad = (threadgroup half4 *)(As + row * STR + col);
        if (m_ok) {
            device const half4 *xp = (device const half4 *)(X + (ulong)gm * K + kb + col);
            ad[0] = xp[0]; ad[1] = xp[1]; ad[2] = xp[2]; ad[3] = xp[3];
        } else {
            ad[0] = half4(0); ad[1] = half4(0); ad[2] = half4(0); ad[3] = half4(0);
        }
        threadgroup half4 *bd = (threadgroup half4 *)(Bs + row * STR + col);
        if (n_ok) {
            half s = Scales[(ulong)gn * ng + (kb >> gshift)];
            device const uchar4 *qp = (device const uchar4 *)(QW + (ulong)gn * Kh + (kb >> 1) + (col >> 1));
            uchar4 b0 = qp[0], b1 = qp[1];
            if (USE_NF4) {
                bd[0] = half4(NF4_LUT[b0.x & 0xFu], NF4_LUT[b0.x >> 4], NF4_LUT[b0.y & 0xFu], NF4_LUT[b0.y >> 4]) * s;
                bd[1] = half4(NF4_LUT[b0.z & 0xFu], NF4_LUT[b0.z >> 4], NF4_LUT[b0.w & 0xFu], NF4_LUT[b0.w >> 4]) * s;
                bd[2] = half4(NF4_LUT[b1.x & 0xFu], NF4_LUT[b1.x >> 4], NF4_LUT[b1.y & 0xFu], NF4_LUT[b1.y >> 4]) * s;
                bd[3] = half4(NF4_LUT[b1.z & 0xFu], NF4_LUT[b1.z >> 4], NF4_LUT[b1.w & 0xFu], NF4_LUT[b1.w >> 4]) * s;
            } else {
                half n8 = half(-8.0f) * s;
                bd[0] = fma(half4(b0.x & 0xFu, b0.x >> 4, b0.y & 0xFu, b0.y >> 4), s, n8);
                bd[1] = fma(half4(b0.z & 0xFu, b0.z >> 4, b0.w & 0xFu, b0.w >> 4), s, n8);
                bd[2] = fma(half4(b1.x & 0xFu, b1.x >> 4, b1.y & 0xFu, b1.y >> 4), s, n8);
                bd[3] = fma(half4(b1.z & 0xFu, b1.z >> 4, b1.w & 0xFu, b1.w >> 4), s, n8);
            }
        } else {
            bd[0] = half4(0); bd[1] = half4(0); bd[2] = half4(0); bd[3] = half4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0; ks < BK; ks += 8) {
            simdgroup_half8x8 ma[4], mb[4];
            #pragma unroll
            for (uint i = 0; i < 4; i++) {
                simdgroup_load(ma[i], As + (sg_m + i * 8) * STR + ks, STR, ulong2(0,0), false);
                simdgroup_load(mb[i], Bs + (sg_n + i * 8) * STR + ks, STR, ulong2(0,0), true);
            }
            #pragma unroll
            for (uint i = 0; i < 4; i++)
                #pragma unroll
                for (uint j = 0; j < 4; j++)
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint rb = 0; rb < R; rb += BK) {
        threadgroup half4 *ad = (threadgroup half4 *)(As + row * STR + col);
        if (m_ok) {
            device const half4 *zp = (device const half4 *)(Z + (ulong)gm * R + rb + col);
            ad[0] = zp[0]; ad[1] = zp[1]; ad[2] = zp[2]; ad[3] = zp[3];
        } else {
            ad[0] = half4(0); ad[1] = half4(0); ad[2] = half4(0); ad[3] = half4(0);
        }
        threadgroup half4 *bd = (threadgroup half4 *)(Bs + row * STR + col);
        if (n_ok) {
            device const half4 *l1p = (device const half4 *)(L1 + (ulong)gn * R + rb + col);
            bd[0] = l1p[0]; bd[1] = l1p[1]; bd[2] = l1p[2]; bd[3] = l1p[3];
        } else {
            bd[0] = half4(0); bd[1] = half4(0); bd[2] = half4(0); bd[3] = half4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0; ks < BK; ks += 8) {
            simdgroup_half8x8 ma[4], mb[4];
            #pragma unroll
            for (uint i = 0; i < 4; i++) {
                simdgroup_load(ma[i], As + (sg_m + i * 8) * STR + ks, STR, ulong2(0,0), false);
                simdgroup_load(mb[i], Bs + (sg_n + i * 8) * STR + ks, STR, ulong2(0,0), true);
            }
            #pragma unroll
            for (uint i = 0; i < 4; i++)
                #pragma unroll
                for (uint j = 0; j < 4; j++)
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tg_m + BM <= M && tg_n + BN <= N) {
        #pragma unroll
        for (uint i = 0; i < 4; i++)
            #pragma unroll
            for (uint j = 0; j < 4; j++)
                simdgroup_store(acc[i][j], Y + (ulong)(tg_m + sg_m + i * 8) * N + (tg_n + sg_n + j * 8), N, ulong2(0,0), false);
    } else {
        for (uint i = 0; i < 4; i++) {
            for (uint j = 0; j < 4; j++) {
                simdgroup_store(acc[i][j], Cs[sg_id], 8, ulong2(0,0), false);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                uint bm = tg_m + sg_m + i * 8, bn = tg_n + sg_n + j * 8;
                for (uint e = lane; e < 64; e += 32) {
                    uint rm = bm + (e >> 3), cn = bn + (e & 7u);
                    if (rm < M && cn < N) Y[(ulong)rm * N + cn] = Cs[sg_id][e];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void nunchaku_w4_r32_fused(device float *Y, device const half *X,
                                  device const uchar *QW, device const half *Scales,
                                  device const half *Z, device const half *L1,
                                  constant uint &M, constant uint &N,
                                  constant uint &K, constant uint &R, constant uint &gshift,
                                  uint2 tgid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint sg_id [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half As[64 * 40];
    threadgroup half Bs[64 * 40];
    threadgroup float Cs[4][64];
    nunchaku_fused_impl<false>(Y, X, QW, Scales, Z, L1, As, Bs, Cs, M, N, K, R, gshift, tgid, tid, sg_id, lane);
}

kernel void nunchaku_nf4_r32_fused(device float *Y, device const half *X,
                                   device const uchar *QW, device const half *Scales,
                                   device const half *Z, device const half *L1,
                                   constant uint &M, constant uint &N,
                                   constant uint &K, constant uint &R, constant uint &gshift,
                                   uint2 tgid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint sg_id [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half As[64 * 40];
    threadgroup half Bs[64 * 40];
    threadgroup float Cs[4][64];
    nunchaku_fused_impl<true>(Y, X, QW, Scales, Z, L1, As, Bs, Cs, M, N, K, R, gshift, tgid, tid, sg_id, lane);
}

/* Vectorized INT4 -> FP16 dequant: 1 thread unpacks uchar4 (8 weights) -> half4 x 2 via FMA. */
kernel void sq4_dequant_fp16_v4(device half4 *dst, device const uchar4 *qw,
                                device const half *scales, constant uint &K_u4,
                                constant uint &gshift_u4, constant uint &num_groups,
                                constant ulong &total_u4, uint idx [[thread_position_in_grid]]) {
    if (idx >= total_u4) return;
    uint row = idx / K_u4;
    uint col_u4 = idx % K_u4;
    half s = scales[(ulong)row * num_groups + (col_u4 >> gshift_u4)];
    half n8 = half(-8.0f) * s;
    uchar4 b = qw[idx];
    dst[idx * 2]     = fma(half4(b.x & 0xFu, b.x >> 4, b.y & 0xFu, b.y >> 4), s, n8);
    dst[idx * 2 + 1] = fma(half4(b.z & 0xFu, b.z >> 4, b.w & 0xFu, b.w >> 4), s, n8);
}

/* Zero-weight-scratch fused W4A16 GEMM (BM=64, BN=64, BK=16, 6.14 KB TG mem, 4 SGs). */
kernel void sq4_fused_64x64x16(device float *Y, device const half *X,
                               device const uchar *QW, device const half *Scales,
                               constant uint &M, constant uint &N,
                               constant uint &K, constant uint &gshift,
                               uint2 tgid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint sg_id [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint BM = 64, BN = 64, BK = 16, STR = 24;
    threadgroup half As[BM * STR];
    threadgroup half Bs[BN * STR];
    threadgroup float Cs[4][64];
    uint tg_m = tgid.x * BM, tg_n = tgid.y * BN;
    uint sg_m = (sg_id >> 1) * 32, sg_n = (sg_id & 1) * 32;

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; i++)
        #pragma unroll
        for (uint j = 0; j < 4; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint row = tid >> 1, col = (tid & 1u) * 8u;
    uint gm = tg_m + row, gn = tg_n + row;
    bool m_ok = (gm < M), n_ok = (gn < N);
    uint Kh = K >> 1, ng = K >> gshift;

    for (uint kb = 0; kb < K; kb += BK) {
        threadgroup half4 *ad = (threadgroup half4 *)(As + row * STR + col);
        if (m_ok) {
            device const half4 *xp = (device const half4 *)(X + (ulong)gm * K + kb + col);
            ad[0] = xp[0]; ad[1] = xp[1];
        } else {
            ad[0] = half4(0); ad[1] = half4(0);
        }

        threadgroup half4 *bd = (threadgroup half4 *)(Bs + row * STR + col);
        if (n_ok) {
            half s = Scales[(ulong)gn * ng + (kb >> gshift)];
            half n8 = half(-8.0f) * s;
            uchar4 b = *(device const uchar4 *)(QW + (ulong)gn * Kh + (kb >> 1) + (col >> 1));
            bd[0] = fma(half4(b.x & 0xFu, b.x >> 4, b.y & 0xFu, b.y >> 4), s, n8);
            bd[1] = fma(half4(b.z & 0xFu, b.z >> 4, b.w & 0xFu, b.w >> 4), s, n8);
        } else {
            bd[0] = half4(0); bd[1] = half4(0);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0; ks < BK; ks += 8) {
            simdgroup_half8x8 ma[4], mb[4];
            #pragma unroll
            for (uint i = 0; i < 4; i++) {
                simdgroup_load(ma[i], As + (sg_m + i * 8) * STR + ks, STR, ulong2(0,0), false);
                simdgroup_load(mb[i], Bs + (sg_n + i * 8) * STR + ks, STR, ulong2(0,0), true);
            }
            #pragma unroll
            for (uint i = 0; i < 4; i++)
                #pragma unroll
                for (uint j = 0; j < 4; j++)
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tg_m + BM <= M && tg_n + BN <= N) {
        #pragma unroll
        for (uint i = 0; i < 4; i++)
            #pragma unroll
            for (uint j = 0; j < 4; j++)
                simdgroup_store(acc[i][j], Y + (ulong)(tg_m + sg_m + i * 8) * N + (tg_n + sg_n + j * 8), N, ulong2(0,0), false);
    } else {
        for (uint i = 0; i < 4; i++) {
            for (uint j = 0; j < 4; j++) {
                simdgroup_store(acc[i][j], Cs[sg_id], 8, ulong2(0,0), false);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                uint bm = tg_m + sg_m + i * 8, bn = tg_n + sg_n + j * 8;
                for (uint e = lane; e < 64; e += 32) {
                    uint rm = bm + (e >> 3), cn = bn + (e & 7u);
                    if (rm < M && cn < N) Y[(ulong)rm * N + cn] = Cs[sg_id][e];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void silu(device float *x, constant ulong &n, uint i [[thread_position_in_grid]]) {
    if (i < n) x[i] = x[i] / (1.0f + exp(-x[i]));
}

kernel void add(device float *x, device const float *a, constant ulong &n,
                uint i [[thread_position_in_grid]]) {
    if (i < n) x[i] += a[i];
}

kernel void add_bias(device float *y, device const float *bias, constant int &cols,
                     constant ulong &n, uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] += bias[i % cols];
}

kernel void swiglu(device ushort *out, device const ushort *gate, device const ushort *up,
                   constant int &ldo, constant int &ldi, constant int &cols, constant ulong &n,
                   uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    ulong r = i / cols, c = i % cols;
    float g = bf2f(gate[r * ldi + c]);
    out[r * ldo + c] = f2bf(g / (1.0f + exp(-g)) * bf2f(up[r * ldi + c]));
}

kernel void fill_rows(device float *out, device const float *row, constant int &dim,
                      constant ulong &n, uint i [[thread_position_in_grid]]) {
    if (i < n) out[i] = row[i % dim];
}

kernel void residual(device float *x, device const float *a, device const float *gate,
                     constant int &dim, constant int &has_gate, constant ulong &n,
                     uint i [[thread_position_in_grid]]) {
    if (i < n) x[i] += (has_gate ? gate[i % dim] : 1.0f) * a[i];
}

kernel void layer_norm_mod(device ushort *out, device const float *x, device const float *shift,
                           device const float *scale, constant int &dim, constant float &eps,
                           constant int &has_shift, constant int &has_scale,
                           uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]],
                           uint nt [[threads_per_threadgroup]]) {
    threadgroup float sh[256];
    device const float *xr = x + (ulong)row * dim;
    device ushort *o = out + (ulong)row * dim;
    float s = 0;
    for (int i = tid; i < dim; i += nt) s += xr[i];
    float mean = group_reduce(s, sh, tid, nt, false) / dim;
    float v = 0;
    for (int i = tid; i < dim; i += nt) { float d = xr[i] - mean; v += d * d; }
    float inv = rsqrt(group_reduce(v, sh, tid, nt, false) / dim + eps);
    for (int i = tid; i < dim; i += nt) {
        float n = (xr[i] - mean) * inv;
        if (has_scale) n *= 1.0f + scale[i];
        if (has_shift) n += shift[i];
        o[i] = f2bf(n);
    }
}

kernel void rms_norm(device ushort *out, device const float *x, device const float *w,
                     device const float *scale, constant int &dim, constant float &eps,
                     constant int &has_scale,
                     uint row [[threadgroup_position_in_grid]],
                     uint tid [[thread_position_in_threadgroup]],
                     uint nt [[threads_per_threadgroup]]) {
    threadgroup float sh[256];
    device const float *xr = x + (ulong)row * dim;
    device ushort *o = out + (ulong)row * dim;
    float s = 0;
    for (int i = tid; i < dim; i += nt) s += xr[i] * xr[i];
    float inv = rsqrt(group_reduce(s, sh, tid, nt, false) / dim + eps);
    for (int i = tid; i < dim; i += nt) {
        float v = xr[i] * inv * w[i];
        if (has_scale) v *= 1.0f + scale[i];
        o[i] = f2bf(v);
    }
}

kernel void rms_norm_residual(device float *x, device const float *a, device const float *w,
                              device const float *gate, constant int &dim, constant float &eps,
                              constant int &has_gate, uint row [[threadgroup_position_in_grid]],
                              uint tid [[thread_position_in_threadgroup]],
                              uint nt [[threads_per_threadgroup]]) {
    threadgroup float sh[256];
    device const float *ar = a + (ulong)row * dim;
    device float *xr = x + (ulong)row * dim;
    float s = 0;
    for (int i = tid; i < dim; i += nt) s += ar[i] * ar[i];
    float inv = rsqrt(group_reduce(s, sh, tid, nt, false) / dim + eps);
    for (int i = tid; i < dim; i += nt)
        xr[i] += (has_gate ? precise::tanh(gate[i]) : 1.0f) * ar[i] * inv * w[i];
}

/* Additive attention mask: 0 for kept keys, -inf for masked ones. */
kernel void key_mask_bias(device ushort *bias, device const int *mask, constant ulong &n,
                          uint i [[thread_position_in_grid]]) {
    if (i < n) bias[i] = mask[i] ? 0 : 0xFF80;
}

kernel void causal_mask_bias(device ushort *bias, device const int *mask,
                             constant int &has_mask, constant int &seq_k, constant ulong &n,
                             uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    int r = int(i / (ulong)seq_k);
    int c = int(i % (ulong)seq_k);
    bool keep = (c <= r) && (!has_mask || mask[c] != 0 || c == 0);
    bias[i] = keep ? 0 : 0xFF80;
}

kernel void head_norm_rope(device ushort *x, device const float *w, device const float *rc,
                           device const float *rs, constant int &ld, constant int &head_dim,
                           constant float &eps, constant int &split_half,
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint2 tid [[thread_position_in_threadgroup]],
                           uint2 ntg [[threads_per_threadgroup]]) {
    threadgroup float sh[128];
    uint i = tid.x, nt = ntg.x;
    int half_dim = head_dim / 2;
    device ushort *v = x + (ulong)tg.x * ld + (ulong)tg.y * head_dim;
    int i0 = split_half ? int(i) : 2 * int(i);
    int i1 = split_half ? int(i) + half_dim : 2 * int(i) + 1;
    float a = bf2f(v[i0]), b = bf2f(v[i1]);
    float inv = rsqrt(group_reduce(a * a + b * b, sh, i, nt, false) / head_dim + eps);
    a *= inv * w[i0];
    b *= inv * w[i1];
    float c = rc[(ulong)tg.x * half_dim + i], s = rs[(ulong)tg.x * half_dim + i];
    v[i0] = f2bf(a * c - b * s);
    v[i1] = f2bf(b * c + a * s);
}

/* dst[r * ldd + c] = src[r * lds + c] (bf16) */
kernel void copy_2d(device ushort *dst, device const ushort *src, constant int &ldd,
                    constant int &lds, constant int &cols, constant ulong &n,
                    uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    ulong r = i / cols, c = i % cols;
    dst[r * ldd + c] = src[r * lds + c];
}

/* Custom strided Metal FlashAttention-2 for head_dim = 128 (BQ=32, BK=32, 4 SGs, reg-resident O).
 * Eliminates 3x copy_2d unstriding, mask bias buffer, and MPSGraph SDPA command-buffer splits. */
kernel void mfa_sdpa_d128(device ushort *Out, device const ushort *Q,
                          device const ushort *K, device const ushort *V,
                          device const int *key_mask,
                          constant int &ldo, constant int &ldi,
                          constant int &seq_q, constant int &seq_k,
                          constant int &heads_per_kv, constant float &scale,
                          constant int &causal, constant int &has_mask,
                          uint2 tgid [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    constexpr int BQ = 32, BK = 32, D = 128;
    threadgroup half  Qs[BQ * D];
    threadgroup half  KVs[BK * D];
    threadgroup float Ss[4][8 * BK];
    threadgroup half  Ps[4][8 * BK];
    threadgroup uint  sg_res[4];

    int q_base = int(tgid.x) * BQ;
    int head = int(tgid.y);
    int kv_head = head / heads_per_kv;
    int sg_q = int(sg) * 8;

    {
        int r = int(tid >> 2);
        int c = int((tid & 3u) * 32u);
        int gq = q_base + r;
        threadgroup half4 *qdst = (threadgroup half4 *)(Qs + r * D + c);
        if (gq < seq_q) {
            device const ushort4 *qp = (device const ushort4 *)(Q + (ulong)gq * ldi + head * D + c);
            #pragma unroll
            for (int t = 0; t < 8; t++) {
                ushort4 x = qp[t];
                qdst[t] = half4(half(clamp(bf2f(x.x), -65504.0f, 65504.0f)),
                                half(clamp(bf2f(x.y), -65504.0f, 65504.0f)),
                                half(clamp(bf2f(x.z), -65504.0f, 65504.0f)),
                                half(clamp(bf2f(x.w), -65504.0f, 65504.0f))) * half(scale);
            }
        } else {
            #pragma unroll
            for (int t = 0; t < 8; t++) qdst[t] = half4(0);
        }
    }

    simdgroup_float8x8 o_acc[16];
    #pragma unroll
    for (int d = 0; d < 16; d++) o_acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    float m_i[8], l_i[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) { m_i[r] = -1e30f; l_i[r] = 0.0f; }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    int k_limit = causal ? min(seq_k, q_base + BQ) : seq_k;

    for (int kb = 0; kb < k_limit; kb += BK) {
        {
            int r = int(tid >> 2);
            int c = int((tid & 3u) * 32u);
            int gk = kb + r;
            threadgroup half4 *kdst = (threadgroup half4 *)(KVs + r * D + c);
            if (gk < seq_k) {
                device const ushort4 *kp = (device const ushort4 *)(K + (ulong)gk * ldi + kv_head * D + c);
                #pragma unroll
                for (int t = 0; t < 8; t++) {
                    ushort4 x = kp[t];
                    kdst[t] = half4(half(clamp(bf2f(x.x), -65504.0f, 65504.0f)),
                                    half(clamp(bf2f(x.y), -65504.0f, 65504.0f)),
                                    half(clamp(bf2f(x.z), -65504.0f, 65504.0f)),
                                    half(clamp(bf2f(x.w), -65504.0f, 65504.0f)));
                }
            } else {
                #pragma unroll
                for (int t = 0; t < 8; t++) kdst[t] = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s_acc[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) s_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        #pragma unroll
        for (int dk = 0; dk < D; dk += 8) {
            simdgroup_half8x8 mq;
            simdgroup_load(mq, Qs + sg_q * D + dk, D, ulong2(0,0), false);
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                simdgroup_half8x8 mk;
                simdgroup_load(mk, KVs + (j * 8) * D + dk, D, ulong2(0,0), true);
                simdgroup_multiply_accumulate(s_acc[j], mq, mk, s_acc[j]);
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; j++)
            simdgroup_store(s_acc[j], Ss[sg] + j * 8, BK, ulong2(0,0), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int k_pos = kb + int(lane);
        bool k_valid = (k_pos < seq_k) && (!has_mask || key_mask[k_pos] != 0 || (causal && k_pos == 0));
        float alpha_r[8];
        bool need_rescale = false;
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            int q_pos = q_base + sg_q + r;
            bool keep = k_valid && (!causal || k_pos <= q_pos);
            float val = keep ? Ss[sg][r * BK + int(lane)] : -1e30f;
            float rmax = simd_max(val);
            float nm = max(m_i[r], rmax);
            float a = (nm < -1e20f) ? 0.0f : exp(m_i[r] - nm);
            float p = (keep && !(nm < -1e20f)) ? exp(val - nm) : 0.0f;
            float rsum = simd_sum(p);
            if (kb > 0 && a != 1.0f) need_rescale = true;
            m_i[r] = nm;
            l_i[r] = l_i[r] * a + rsum;
            alpha_r[r] = a;
            Ps[sg][r * BK + int(lane)] = half(p);
        }
        if (lane == 0) sg_res[sg] = need_rescale ? 1u : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((sg_res[0] | sg_res[1] | sg_res[2] | sg_res[3]) != 0u) {
            for (int db = 0; db < 16; db += 4) {
                #pragma unroll
                for (int j = 0; j < 4; j++)
                    simdgroup_store(o_acc[db + j], Ss[sg] + j * 8, 32, ulong2(0,0), false);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (int r = 0; r < 8; r++)
                    Ss[sg][r * 32 + int(lane)] *= alpha_r[r];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (int j = 0; j < 4; j++)
                    simdgroup_load(o_acc[db + j], Ss[sg] + j * 8, 32, ulong2(0,0), false);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        {
            int r = int(tid >> 2);
            int c = int((tid & 3u) * 32u);
            int gk = kb + r;
            threadgroup half4 *vdst = (threadgroup half4 *)(KVs + r * D + c);
            if (gk < seq_k) {
                device const ushort4 *vp = (device const ushort4 *)(V + (ulong)gk * ldi + kv_head * D + c);
                #pragma unroll
                for (int t = 0; t < 8; t++) {
                    ushort4 x = vp[t];
                    vdst[t] = half4(half(clamp(bf2f(x.x), -65504.0f, 65504.0f)),
                                    half(clamp(bf2f(x.y), -65504.0f, 65504.0f)),
                                    half(clamp(bf2f(x.z), -65504.0f, 65504.0f)),
                                    half(clamp(bf2f(x.w), -65504.0f, 65504.0f)));
                }
            } else {
                #pragma unroll
                for (int t = 0; t < 8; t++) vdst[t] = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 mp;
            simdgroup_load(mp, Ps[sg] + kk, BK, ulong2(0,0), false);
            #pragma unroll
            for (int d = 0; d < 16; d++) {
                simdgroup_half8x8 mv;
                simdgroup_load(mv, KVs + kk * D + d * 8, D, ulong2(0,0), false);
                simdgroup_multiply_accumulate(o_acc[d], mp, mv, o_acc[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int db = 0; db < 16; db += 4) {
        #pragma unroll
        for (int j = 0; j < 4; j++)
            simdgroup_store(o_acc[db + j], Ss[sg] + j * 8, 32, ulong2(0,0), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            int gq = q_base + sg_q + r;
            if (gq < seq_q) {
                float inv_l = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
                Out[(ulong)gq * ldo + head * D + db * 8 + int(lane)] = f2bf(Ss[sg][r * 32 + int(lane)] * inv_l);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void im2col(device ushort *cols, device const float *in, constant int &h, constant int &w,
                   constant int &cin, constant int &k, constant int &stride, constant int &pad,
                   constant int &ow, constant int &p0, constant ulong &n,
                   uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    int row_len = k * k * cin;
    int p = p0 + int(i / row_len);
    int r = int(i % row_len);
    int tap = r / cin, c = r % cin;
    int y = (p / ow) * stride + tap / k - pad;
    int x = (p % ow) * stride + tap % k - pad;
    float v = (y >= 0 && y < h && x >= 0 && x < w) ? in[((ulong)y * w + x) * cin + c] : 0.0f;
    cols[i] = f2bf(v);
}

kernel void gn_partial(device float *part, device const float *in, device const float *mean,
                       constant int &hw, constant int &c, constant int &cg, constant int &pass,
                       uint2 tg [[threadgroup_position_in_grid]],
                       uint2 ng [[threadgroups_per_grid]],
                       uint2 tid2 [[thread_position_in_threadgroup]],
                       uint2 ntg [[threads_per_threadgroup]]) {
    threadgroup float sh[256];
    uint g = tg.x, b = tg.y, tid = tid2.x, nt = ntg.x;
    ulong n = (ulong)hw * cg;
    ulong per = (n + ng.y - 1) / ng.y;
    ulong start = (ulong)b * per, end = min(start + per, n);
    float m = pass ? mean[g] : 0.0f;
    float s = 0;
    for (ulong i = start + tid; i < end; i += nt) {
        float v = in[(i / cg) * c + (ulong)g * cg + i % cg];
        s += pass ? (v - m) * (v - m) : v;
    }
    s = group_reduce(s, sh, tid, nt, false);
    if (tid == 0) part[(ulong)g * ng.y + b] = s;
}

kernel void gn_finalize(device float *stats, device const float *part, constant int &groups,
                        constant int &nblocks, constant float &count, constant float &eps,
                        constant int &pass, uint g [[thread_position_in_grid]]) {
    if (int(g) >= groups) return;
    float s = 0;
    for (int b = 0; b < nblocks; b++) s += part[(ulong)g * nblocks + b];
    if (pass == 0) stats[g] = s / count;
    else stats[groups + g] = rsqrt(s / count + eps);
}

kernel void gn_apply(device float *out, device const float *in, device const float *stats,
                     device const float *gamma, device const float *beta, constant int &c,
                     constant int &cg, constant int &groups, constant int &silu_act,
                     constant ulong &n, uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    int ch = int(i % c), g = ch / cg;
    float v = (in[i] - stats[g]) * stats[groups + g] * gamma[ch] + beta[ch];
    out[i] = silu_act ? v / (1.0f + exp(-v)) : v;
}

kernel void upsample2x(device float *out, device const float *in, constant int &w,
                       constant int &c, constant ulong &n, uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    int ch = int(i % c);
    ulong p = i / c;
    int x = int(p % (2 * w)), y = int(p / (2 * w));
    out[i] = in[((ulong)(y / 2) * w + x / 2) * c + ch];
}
)MSL";

/* ========================================================================
 * Metal 4 MPP (tensor_ops::matmul2d) Zero-Scratch Coalesced Fused Kernels
 * Compiled separately with MTLLanguageVersion 4.0 (graceful fallback on macOS < 26).
 * Eliminates 170 MB FP16 weight scratch (SQ8) + 127 MB FP32 output scratch (BF16).
 * ======================================================================== */
static NSString *mpp_kernel_source = @R"MSL4(
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include <metal_tensor>
using namespace metal;
using namespace mpp::tensor_ops;

constant half MPP_NF4_LUT[16] = {
    half(-1.0000000f), half(-0.6961928f), half(-0.5250731f), half(-0.3949175f),
    half(-0.2844414f), half(-0.1847734f), half(-0.0910500f), half( 0.0000000f),
    half( 0.0795803f), half( 0.1609302f), half( 0.2461123f), half( 0.3379152f),
    half( 0.4407098f), half( 0.5626170f), half( 0.7229568f), half( 1.0000000f)
};

struct MppGemmParams { uint M, N, K, R, gshift; };

/* QMODE: 0 = INT4 (SQ4), 1 = NF4, 2 = INT8 (SQ8); OUT_BF16: direct bfloat store */
template<int QMODE, bool OUT_BF16, typename OutT>
inline void mpp_quant_fused_impl(device OutT *Y, device half *X,
                                 device const uchar *QW, device const half *Scales,
                                 device half *Z, device half *L1,
                                 threadgroup half *Bs,
                                 constant MppGemmParams &p,
                                 uint2 tgid, uint tid) {
    constexpr uint BM = 64, BN = 64, BK = 64;

    uint tg_m = tgid.x * BM;
    uint tg_n = tgid.y * BN;
    uint ng = p.K >> p.gshift;

    auto a_full = tensor<device half, dextents<int, 2>, tensor_inline>(X, dextents<int, 2>(p.K, p.M));
    auto b_tile = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(Bs, extents<int, BK, BN>());

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto l0 = a_full.slice<BK, BM>(0, tg_m);
    auto acc = mm.get_destination_cooperative_tensor<decltype(l0), decltype(b_tile), float>();
    #pragma unroll
    for (uint i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;

    if (QMODE == 2) {
        /* SQ8: 128 threads = 8 rows x 16 threads/row; 16 lanes read 64 contiguous bytes! */
        uint r0 = tid >> 4;
        uint c4 = (tid & 15u) * 4u;
        device const char *QW8 = (device const char *)QW;
        for (uint kb = 0; kb < p.K; kb += BK) {
            uint g_idx = (kb + c4) >> p.gshift;
            #pragma unroll
            for (uint step = 0; step < 8; ++step) {
                uint row = r0 + step * 8;
                uint gn = tg_n + row;
                threadgroup half4 *bd = (threadgroup half4 *)(Bs + row * BK + c4);
                if (gn < p.N) {
                    half s = Scales[(ulong)gn * ng + g_idx];
                    char4 q = *(device const char4 *)(QW8 + (ulong)gn * p.K + kb + c4);
                    *bd = half4(q) * s;
                } else {
                    *bd = half4(0);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto left = a_full.slice<BK, BM>(kb, tg_m);
            mm.run(left, b_tile, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        /* NF4 / SQ4: 128 threads = 16 rows x 8 threads/row; 8 lanes read 32 contiguous bytes! */
        uint r0 = tid >> 3;
        uint c8 = (tid & 7u) * 8u;
        uint c_byte = (tid & 7u) * 4u;
        uint Kh = p.K >> 1;
        for (uint kb = 0; kb < p.K; kb += BK) {
            uint g_idx = (kb + c8) >> p.gshift;
            uint k_byte = (kb >> 1) + c_byte;
            #pragma unroll
            for (uint step = 0; step < 4; ++step) {
                uint row = r0 + step * 16;
                uint gn = tg_n + row;
                threadgroup half4 *bd = (threadgroup half4 *)(Bs + row * BK + c8);
                if (gn < p.N) {
                    half s = Scales[(ulong)gn * ng + g_idx];
                    uchar4 b = *(device const uchar4 *)(QW + (ulong)gn * Kh + k_byte);
                    if (QMODE == 1) {
                        bd[0] = half4(MPP_NF4_LUT[b.x & 0xFu], MPP_NF4_LUT[b.x >> 4], MPP_NF4_LUT[b.y & 0xFu], MPP_NF4_LUT[b.y >> 4]) * s;
                        bd[1] = half4(MPP_NF4_LUT[b.z & 0xFu], MPP_NF4_LUT[b.z >> 4], MPP_NF4_LUT[b.w & 0xFu], MPP_NF4_LUT[b.w >> 4]) * s;
                    } else {
                        half n8 = half(-8.0f) * s;
                        bd[0] = fma(half4(b.x & 0xFu, b.x >> 4, b.y & 0xFu, b.y >> 4), s, n8);
                        bd[1] = fma(half4(b.z & 0xFu, b.z >> 4, b.w & 0xFu, b.w >> 4), s, n8);
                    }
                } else {
                    bd[0] = half4(0); bd[1] = half4(0);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto left = a_full.slice<BK, BM>(kb, tg_m);
            mm.run(left, b_tile, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (QMODE != 2 && p.R > 0) {
        constexpr auto desc_lr = matmul2d_descriptor(BM, BN, 32, false, true, false,
                                                     matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_lr, execution_simdgroups<4>> mm_lr;
        auto z_full  = tensor<device half, dextents<int, 2>, tensor_inline>(Z, dextents<int, 2>(p.R, p.M));
        auto l1_full = tensor<device half, dextents<int, 2>, tensor_inline>(L1, dextents<int, 2>(p.R, p.N));
        for (uint rb = 0; rb < p.R; rb += 32) {
            auto zl  = z_full.slice<32, BM>(rb, tg_m);
            auto l1r = l1_full.slice<32, BN>(rb, tg_n);
            mm_lr.run(zl, l1r, acc);
        }
    }

    if (OUT_BF16) {
        #pragma unroll
        for (uint i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto pos = acc.get_multidimensional_index(i);
                uint col = tg_n + pos[0], row = tg_m + pos[1];
                if (col < p.N && row < p.M) Y[(ulong)row * p.N + col] = OutT(acc[i]);
            }
        }
    } else {
        auto y_full = tensor<device float, dextents<int, 2>, tensor_inline>((device float *)Y, dextents<int, 2>(p.N, p.M));
        auto y_tile = y_full.slice(tg_n, tg_m);
        acc.store(y_tile);
    }
}

kernel void mpp_nf4_f32(device float *Y [[buffer(0)]], device half *X [[buffer(1)]],
                        device const uchar *QW [[buffer(2)]], device const half *Scales [[buffer(3)]],
                        device half *Z [[buffer(4)]], device half *L1 [[buffer(5)]],
                        constant MppGemmParams &p [[buffer(6)]],
                        uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half Bs[64 * 64];
    mpp_quant_fused_impl<1, false>(Y, X, QW, Scales, Z, L1, Bs, p, tgid, tid);
}
kernel void mpp_nf4_bf16(device bfloat *Y [[buffer(0)]], device half *X [[buffer(1)]],
                         device const uchar *QW [[buffer(2)]], device const half *Scales [[buffer(3)]],
                         device half *Z [[buffer(4)]], device half *L1 [[buffer(5)]],
                         constant MppGemmParams &p [[buffer(6)]],
                         uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half Bs[64 * 64];
    mpp_quant_fused_impl<1, true>(Y, X, QW, Scales, Z, L1, Bs, p, tgid, tid);
}
kernel void mpp_w4_f32(device float *Y [[buffer(0)]], device half *X [[buffer(1)]],
                       device const uchar *QW [[buffer(2)]], device const half *Scales [[buffer(3)]],
                       device half *Z [[buffer(4)]], device half *L1 [[buffer(5)]],
                       constant MppGemmParams &p [[buffer(6)]],
                       uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half Bs[64 * 64];
    mpp_quant_fused_impl<0, false>(Y, X, QW, Scales, Z, L1, Bs, p, tgid, tid);
}
kernel void mpp_w4_bf16(device bfloat *Y [[buffer(0)]], device half *X [[buffer(1)]],
                        device const uchar *QW [[buffer(2)]], device const half *Scales [[buffer(3)]],
                        device half *Z [[buffer(4)]], device half *L1 [[buffer(5)]],
                        constant MppGemmParams &p [[buffer(6)]],
                        uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half Bs[64 * 64];
    mpp_quant_fused_impl<0, true>(Y, X, QW, Scales, Z, L1, Bs, p, tgid, tid);
}
kernel void mpp_sq8_f32(device float *Y [[buffer(0)]], device half *X [[buffer(1)]],
                        device const uchar *QW [[buffer(2)]], device const half *Scales [[buffer(3)]],
                        device half *Z [[buffer(4)]], device half *L1 [[buffer(5)]],
                        constant MppGemmParams &p [[buffer(6)]],
                        uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half Bs[64 * 64];
    mpp_quant_fused_impl<2, false>(Y, X, QW, Scales, Z, L1, Bs, p, tgid, tid);
}
kernel void mpp_sq8_bf16(device bfloat *Y [[buffer(0)]], device half *X [[buffer(1)]],
                         device const uchar *QW [[buffer(2)]], device const half *Scales [[buffer(3)]],
                         device half *Z [[buffer(4)]], device half *L1 [[buffer(5)]],
                         constant MppGemmParams &p [[buffer(6)]],
                         uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half Bs[64 * 64];
    mpp_quant_fused_impl<2, true>(Y, X, QW, Scales, Z, L1, Bs, p, tgid, tid);
}
)MSL4";

/* ========================================================================
 * Setup, Memory, Command Buffer
 * ======================================================================== */

static id<MTLComputePipelineState> pipeline(id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    id<MTLComputePipelineState> p = fn ? [g_device newComputePipelineStateWithFunction:fn error:&err] : nil;
    if (!p) fprintf(stderr, "iris_dev: Metal kernel %s failed\n", name.UTF8String);
    return p;
}

int iris_dev_init(void) {
    if (g_ready) return 1;
    @autoreleasepool {
        g_device = MTLCreateSystemDefaultDevice();
        if (!g_device || !NSClassFromString(@"MPSGraph")) return 0;
        g_queue = [g_device newCommandQueue];
        NSError *err = nil;
        id<MTLLibrary> lib = [g_device newLibraryWithSource:kernel_source options:nil error:&err];
        if (!lib) {
            fprintf(stderr, "iris_dev: Metal kernels failed to compile: %s\n",
                    err.localizedDescription.UTF8String);
            return 0;
        }
        p_f32_to_bf16 = pipeline(lib, @"f32_to_bf16");
        p_bf16_to_f32 = pipeline(lib, @"bf16_to_f32");
        p_bf16_to_fp16 = pipeline(lib, @"bf16_to_fp16");
        p_fp16_to_f32 = pipeline(lib, @"fp16_to_f32");
        p_sq4_dequant_f32 = pipeline(lib, @"sq4_dequant_f32");
        p_sq4_dequant_fp16_v4 = pipeline(lib, @"sq4_dequant_fp16_v4");
        p_nf4_dequant_fp16_v4 = pipeline(lib, @"nf4_dequant_fp16_v4");
        p_sq8_dequant_fp16_v4 = pipeline(lib, @"sq8_dequant_fp16_v4");
        p_sq4_fused_64x64x16 = pipeline(lib, @"sq4_fused_64x64x16");
        p_nunchaku_w4_r32_fused = pipeline(lib, @"nunchaku_w4_r32_fused");
        p_nunchaku_nf4_r32_fused = pipeline(lib, @"nunchaku_nf4_r32_fused");
        p_mfa_sdpa_d128 = pipeline(lib, @"mfa_sdpa_d128");
        p_silu = pipeline(lib, @"silu");
        p_add = pipeline(lib, @"add");
        p_add_bias = pipeline(lib, @"add_bias");
        p_swiglu = pipeline(lib, @"swiglu");
        p_residual = pipeline(lib, @"residual");
        p_fill_rows = pipeline(lib, @"fill_rows");
        p_layer_norm_mod = pipeline(lib, @"layer_norm_mod");
        p_rms_norm = pipeline(lib, @"rms_norm");
        p_rms_norm_residual = pipeline(lib, @"rms_norm_residual");
        p_key_mask_bias = pipeline(lib, @"key_mask_bias");
        p_causal_mask_bias = pipeline(lib, @"causal_mask_bias");
        p_head_norm_rope = pipeline(lib, @"head_norm_rope");
        p_copy_2d = pipeline(lib, @"copy_2d");
        p_im2col = pipeline(lib, @"im2col");
        p_gn_partial = pipeline(lib, @"gn_partial");
        p_gn_finalize = pipeline(lib, @"gn_finalize");
        p_gn_apply = pipeline(lib, @"gn_apply");
        p_upsample2x = pipeline(lib, @"upsample2x");

        /* Optional Metal 4 MPP (tensor_ops::matmul2d) coalesced zero-scratch kernels */
        {
            MTLCompileOptions *mpp_opts = [[MTLCompileOptions alloc] init];
            mpp_opts.languageVersion = (MTLLanguageVersion)(4 << 16);
            NSError *mpp_err = nil;
            id<MTLLibrary> mpp_lib = [g_device newLibraryWithSource:mpp_kernel_source
                                                            options:mpp_opts
                                                              error:&mpp_err];
            if (mpp_lib) {
                p_mpp_nf4_f32  = pipeline(mpp_lib, @"mpp_nf4_f32");
                p_mpp_nf4_bf16 = pipeline(mpp_lib, @"mpp_nf4_bf16");
                p_mpp_w4_f32   = pipeline(mpp_lib, @"mpp_w4_f32");
                p_mpp_w4_bf16  = pipeline(mpp_lib, @"mpp_w4_bf16");
                p_mpp_sq8_f32  = pipeline(mpp_lib, @"mpp_sq8_f32");
                p_mpp_sq8_bf16 = pipeline(mpp_lib, @"mpp_sq8_bf16");
                fprintf(stderr, "iris_dev: Metal 4 MPP kernels ready (nf4=%d sq8=%d)\n",
                        p_mpp_nf4_f32 != nil, p_mpp_sq8_f32 != nil);
            } else {
                fprintf(stderr, "iris_dev: Metal 4 MPP compile FAILED: %s\n",
                        mpp_err ? mpp_err.localizedDescription.UTF8String : "unknown");
            }
        }
        if (!p_f32_to_bf16 || !p_bf16_to_f32 || !p_bf16_to_fp16 || !p_fp16_to_f32 ||
            !p_sq4_dequant_f32 || !p_sq4_dequant_fp16_v4 || !p_sq4_fused_64x64x16 || !p_mfa_sdpa_d128 ||
            !p_silu || !p_add || !p_add_bias || !p_swiglu || !p_residual ||
            !p_fill_rows || !p_layer_norm_mod || !p_rms_norm || !p_rms_norm_residual ||
            !p_key_mask_bias || !p_causal_mask_bias || !p_head_norm_rope || !p_copy_2d || !p_im2col ||
            !p_gn_partial || !p_gn_finalize || !p_gn_apply || !p_upsample2x)
            return 0;
        g_buffers = [NSMutableArray array];
        g_graphs = [NSMutableDictionary dictionary];
        g_mpsmm = [NSMutableDictionary dictionary];
        g_dummy = [g_device newBufferWithLength:16 options:MTLResourceStorageModeShared];
        snprintf(g_name, sizeof(g_name), "%s", g_device.name.UTF8String);
    }
    g_ready = 1;
    return 1;
}

int iris_dev_available(void) { return g_ready; }
const char *iris_dev_name(void) { return g_name; }

/* Commit the open command buffer and wait for it. */
static void flush(void) {
    if (!g_cmd) return;
    [g_cmd commit];
    [g_cmd waitUntilCompleted];
    if (g_cmd.status == MTLCommandBufferStatusError)
        fprintf(stderr, "iris_dev: Metal command buffer failed: %s\n",
                g_cmd.error.localizedDescription.UTF8String);
    g_cmd = nil;
}

static id<MTLCommandBuffer> cmd(void) {
    if (!g_cmd) g_cmd = [g_queue commandBuffer];
    return g_cmd;
}

void iris_dev_sync(void) {
    @autoreleasepool { flush(); }
}

void iris_dev_cleanup(void) {
    if (!g_ready) return;
    iris_dev_sync();
    iris_dev_free(g_attn_scratch);
    iris_dev_free(g_conv_scratch);
    for (int i = 0; i < 3; i++) { iris_dev_free(g_wide[i]); g_wide[i] = NULL; g_wide_cap[i] = 0; }
    for (int i = 0; i < 2; i++) { iris_dev_free(g_lr_scratch[i]); g_lr_scratch[i] = NULL; g_lr_cap[i] = 0; }
    for (int i = 0; i < 3; i++) { iris_dev_free(g_sq4_h[i]); g_sq4_h[i] = NULL; g_sq4_h_cap[i] = 0; }
    iris_dev_free(g_gn_scratch);
    g_attn_scratch = NULL;
    g_conv_scratch = NULL;
    g_gn_scratch = NULL;
    g_attn_scratch_elems = g_gn_scratch_size = 0;
    g_graphs = nil;
    g_mpsmm = nil;
    g_buffers = nil;
    g_ready = 0;
}

/* Index of the first buffer starting after address a. */
static NSUInteger upper_bound(uintptr_t a) {
    NSUInteger lo = 0, hi = g_buffers.count;
    while (lo < hi) {
        NSUInteger mid = (lo + hi) / 2;
        if ((uintptr_t)g_buffers[mid].contents <= a) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

/* The buffer containing p and p's offset in it. */
static id<MTLBuffer> find_buffer(const void *p, NSUInteger *offset) {
    uintptr_t a = (uintptr_t)p;
    NSUInteger i = upper_bound(a);
    if (i == 0) return nil;
    id<MTLBuffer> b = g_buffers[i - 1];
    uintptr_t start = (uintptr_t)b.contents;
    if (a >= start + b.length) return nil;
    *offset = a - start;
    return b;
}

void *iris_dev_alloc(size_t bytes) {
    @autoreleasepool {
        id<MTLBuffer> b = [g_device newBufferWithLength:(bytes ? bytes : 16)
                                               options:MTLResourceStorageModeShared];
        if (!b) return NULL;
        [g_buffers insertObject:b atIndex:upper_bound((uintptr_t)b.contents)];
        return b.contents;
    }
}

/* ---- zero-copy weight residency ------------------------------------- */

static BOOL is_nocopy(id<MTLBuffer> b) {
    for (id<MTLBuffer> n in g_nocopy) if (n == b) return YES;
    return NO;
}

int iris_dev_wrap_region(void *base, size_t bytes) {
    if (!g_ready || !base || !bytes) return 0;
    /* BROKEN, OPT-IN ONLY. Metal accepts a NoCopy buffer over a file-backed
     * read-only mmap and then reads ZEROS from it: the GPU cannot fault those
     * pages in the way the CPU can, and buffer creation succeeds silently so
     * the failure is invisible until the image comes out black (verified:
     * pixel std 0.0, a flat frame). Kept behind IRIS_NOCOPY=1 because the
     * timing it produced -- transformer load 15.3s -> 2.5s -- shows what
     * removing the copy is worth IF the pages are made GPU-resident.
     * See node 7d: the viable fix is to read() the file directly into one
     * Metal buffer, which removes the DUPLICATE without needing the mapping
     * to be GPU-addressable. */
    if (!getenv("IRIS_NOCOPY")) return 0;
    @autoreleasepool {
        size_t pg = (size_t)getpagesize();
        if ((uintptr_t)base % pg) return 0;          /* must be page-aligned */
        size_t len = (bytes + pg - 1) / pg * pg;     /* mmap rounds up, so valid */
        if (len > g_device.maxBufferLength) return 0;

        NSUInteger off;
        if (find_buffer(base, &off)) return 1;       /* already covered */

        /* deallocator nil: Metal must NOT free this -- the mapping is ours. */
        id<MTLBuffer> b = [g_device newBufferWithBytesNoCopy:base
                                                      length:len
                                                     options:MTLResourceStorageModeShared
                                                 deallocator:nil];
        if (!b) return 0;
        [g_buffers insertObject:b atIndex:upper_bound((uintptr_t)b.contents)];
        if (!g_nocopy) g_nocopy = [NSMutableArray new];
        [g_nocopy addObject:b];
        return 1;
    }
}

int iris_dev_is_wrapped(const void *p) {
    if (!p || !g_nocopy.count) return 0;
    NSUInteger off;
    id<MTLBuffer> b = find_buffer(p, &off);
    return (b && is_nocopy(b)) ? 1 : 0;
}

void iris_dev_free(void *p) {
    if (!p) return;
    @autoreleasepool {
        flush();   /* pending work may still use the buffer */
        NSUInteger off;
        id<MTLBuffer> b = find_buffer(p, &off);
        /* Never release a wrapped host region: we do not own that memory and
         * other weights live in the same mapping. */
        if (b && !is_nocopy(b)) [g_buffers removeObjectIdenticalTo:b];
    }
}

/* Weights come from mmapped safetensors; reading through the mapping costs a
 * page fault per 16KB (~0.5 GB/s measured), pread is ~4x faster. Anything not
 * inside an open safetensors file falls back to memcpy. */
extern int safetensors_pread_any(void *dst, const void *src, size_t bytes);

void iris_dev_upload(void *dst, const void *src, size_t bytes) {
    @autoreleasepool { flush(); }
    if (!safetensors_pread_any(dst, src, bytes)) memcpy(dst, src, bytes);
}

void iris_dev_upload_2d(void *dst, size_t dst_stride, const void *src, size_t src_stride,
                        size_t row_bytes, size_t rows) {
    @autoreleasepool { flush(); }
    for (size_t r = 0; r < rows; r++)
{
        char *d = (char *)dst + r * dst_stride;
        const char *sp = (const char *)src + r * src_stride;
        if (!safetensors_pread_any(d, sp, row_bytes)) memcpy(d, sp, row_bytes);
    }
}

void iris_dev_download(void *dst, const void *src, size_t bytes) {
    @autoreleasepool { flush(); }
    memcpy(dst, src, bytes);
}

/* ========================================================================
 * Kernel Encoding Helpers
 * ======================================================================== */

static id<MTLComputeCommandEncoder> begin(id<MTLComputePipelineState> p) {
    id<MTLComputeCommandEncoder> e = [cmd() computeCommandEncoder];
    [e setComputePipelineState:p];
    return e;
}

static void arg_ptr(id<MTLComputeCommandEncoder> e, const void *p, int index) {
    NSUInteger off = 0;
    id<MTLBuffer> b = p ? find_buffer(p, &off) : nil;
    if (p && !b) fprintf(stderr, "iris_dev: pointer %p is not a device buffer\n", p);
    [e setBuffer:(b ? b : g_dummy) offset:off atIndex:index];
}

static void arg_int(id<MTLComputeCommandEncoder> e, int v, int index) {
    [e setBytes:&v length:sizeof(v) atIndex:index];
}

static void arg_float(id<MTLComputeCommandEncoder> e, float v, int index) {
    [e setBytes:&v length:sizeof(v) atIndex:index];
}

static void arg_ulong(id<MTLComputeCommandEncoder> e, uint64_t v, int index) {
    [e setBytes:&v length:sizeof(v) atIndex:index];
}

/* One thread per element of n. */
static void end_elementwise(id<MTLComputeCommandEncoder> e, size_t n) {
    [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(EW_THREADS, 1, 1)];
    [e endEncoding];
}

/* One threadgroup per row. */
static void end_rows(id<MTLComputeCommandEncoder> e, int rows) {
    [e dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(ROW_THREADS, 1, 1)];
    [e endEncoding];
}

/* ========================================================================
 * Elementwise and Normalization
 * ======================================================================== */

void iris_dev_f32_to_bf16(uint16_t *dst, const float *src, size_t n) {
    if (!n) return;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> e = begin(p_f32_to_bf16);
        arg_ptr(e, dst, 0);
        arg_ptr(e, src, 1);
        arg_ulong(e, n, 2);
        end_elementwise(e, n);
    }
}

void iris_dev_silu(float *x, size_t n) {
    if (!n) return;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> e = begin(p_silu);
        arg_ptr(e, x, 0);
        arg_ulong(e, n, 1);
        end_elementwise(e, n);
    }
}

void iris_dev_add(float *x, const float *a, size_t n) {
    if (!n) return;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> e = begin(p_add);
        arg_ptr(e, x, 0);
        arg_ptr(e, a, 1);
        arg_ulong(e, n, 2);
        end_elementwise(e, n);
    }
}

void iris_dev_add_bias(float *y, const float *bias, int rows, int cols) {
    size_t n = (size_t)rows * cols;
    if (!n) return;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> e = begin(p_add_bias);
        arg_ptr(e, y, 0);
        arg_ptr(e, bias, 1);
        arg_int(e, cols, 2);
        arg_ulong(e, n, 3);
        end_elementwise(e, n);
    }
}

void iris_dev_swiglu(uint16_t *out, int ldo, const uint16_t *gate, const uint16_t *up,
                     int ldi, int rows, int cols) {
    size_t n = (size_t)rows * cols;
    if (!n) return;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> e = begin(p_swiglu);
        arg_ptr(e, out, 0);
        arg_ptr(e, gate, 1);
        arg_ptr(e, up, 2);
        arg_int(e, ldo, 3);
        arg_int(e, ldi, 4);
        arg_int(e, cols, 5);
        arg_ulong(e, n, 6);
        end_elementwise(e, n);
    }
}

void iris_dev_fill_rows(float *out, const float *row, int rows, int dim) {
    size_t n = (size_t)rows * dim;
    if (!n) return;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> e = begin(p_fill_rows);
        arg_ptr(e, out, 0);
        arg_ptr(e, row, 1);
        arg_int(e, dim, 2);
        arg_ulong(e, n, 3);
        end_elementwise(e, n);
    }
}

void iris_dev_residual(float *x, const float *a, const float *gate, int rows, int dim) {
    size_t n = (size_t)rows * dim;
    if (!n) return;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> e = begin(p_residual);
        arg_ptr(e, x, 0);
        arg_ptr(e, a, 1);
        arg_ptr(e, gate, 2);
        arg_int(e, dim, 3);
        arg_int(e, gate != NULL, 4);
        arg_ulong(e, n, 5);
        end_elementwise(e, n);
    }
}

void iris_dev_layer_norm_mod(uint16_t *out, const float *x, const float *shift,
                             const float *scale, int rows, int dim, float eps) {
    if (rows <= 0) return;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> e = begin(p_layer_norm_mod);
        arg_ptr(e, out, 0);
        arg_ptr(e, x, 1);
        arg_ptr(e, shift, 2);
        arg_ptr(e, scale, 3);
        arg_int(e, dim, 4);
        arg_float(e, eps, 5);
        arg_int(e, shift != NULL, 6);
        arg_int(e, scale != NULL, 7);
        end_rows(e, rows);
    }
}

void iris_dev_rms_norm_mod(uint16_t *out, const float *x, const float *w, const float *scale,
                           int rows, int dim, float eps) {
    if (rows <= 0) return;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> e = begin(p_rms_norm);
        arg_ptr(e, out, 0);
        arg_ptr(e, x, 1);
        arg_ptr(e, w, 2);
        arg_ptr(e, scale, 3);
        arg_int(e, dim, 4);
        arg_float(e, eps, 5);
        arg_int(e, scale != NULL, 6);
        end_rows(e, rows);
    }
}

void iris_dev_rms_norm(uint16_t *out, const float *x, const float *w, int rows, int dim,
                       float eps) {
    iris_dev_rms_norm_mod(out, x, w, NULL, rows, dim, eps);
}

void iris_dev_rms_norm_residual(float *x, const float *a, const float *w, const float *gate,
                                int rows, int dim, float eps) {
    if (rows <= 0) return;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> e = begin(p_rms_norm_residual);
        arg_ptr(e, x, 0);
        arg_ptr(e, a, 1);
        arg_ptr(e, w, 2);
        arg_ptr(e, gate, 3);
        arg_int(e, dim, 4);
        arg_float(e, eps, 5);
        arg_int(e, gate != NULL, 6);
        end_rows(e, rows);
    }
}

void iris_dev_head_norm_rope(uint16_t *x, int ld, const float *w, const float *rope_cos,
                             const float *rope_sin, int seq, int heads, int head_dim,
                             float eps, int split_half) {
    if (seq <= 0) return;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> e = begin(p_head_norm_rope);
        arg_ptr(e, x, 0);
        arg_ptr(e, w, 1);
        arg_ptr(e, rope_cos, 2);
        arg_ptr(e, rope_sin, 3);
        arg_int(e, ld, 4);
        arg_int(e, head_dim, 5);
        arg_float(e, eps, 6);
        arg_int(e, split_half, 7);
        [e dispatchThreadgroups:MTLSizeMake(seq, heads, 1)
          threadsPerThreadgroup:MTLSizeMake(head_dim / 2, 1, 1)];
        [e endEncoding];
    }
}

static void copy_2d(uint16_t *dst, int ldd, const uint16_t *src, int lds, int rows, int cols) {
    size_t n = (size_t)rows * cols;
    id<MTLComputeCommandEncoder> e = begin(p_copy_2d);
    arg_ptr(e, dst, 0);
    arg_ptr(e, src, 1);
    arg_int(e, ldd, 2);
    arg_int(e, lds, 3);
    arg_int(e, cols, 4);
    arg_ulong(e, n, 5);
    end_elementwise(e, n);
}

/* ========================================================================
 * MPSGraph: GEMM and Attention
 * ======================================================================== */

@interface IrisDevGraph : NSObject
@property(strong) MPSGraph *graph;
@property(strong) NSArray<MPSGraphTensor *> *inputs;
@property(strong) NSArray<NSArray<NSNumber *> *> *shapes;
@property(strong) MPSGraphTensor *output;
@property(strong) NSArray<NSNumber *> *outShape;
@property MPSDataType outType;
@property MPSDataType inType;
@end
@implementation IrisDevGraph
@end

/* Graph data for a device pointer, as a tensor of the given shape. */
static MPSGraphTensorData *tensor_data(const void *p, NSArray<NSNumber *> *shape, MPSDataType type) {
    NSUInteger off = 0;
    id<MTLBuffer> b = find_buffer(p, &off);
    if (!b) return nil;
    if (off == 0) return [[MPSGraphTensorData alloc] initWithMTLBuffer:b shape:shape dataType:type];
    MPSNDArrayDescriptor *d = [MPSNDArrayDescriptor descriptorWithDataType:type shape:shape];
    MPSNDArray *a = [[MPSNDArray alloc] initWithBuffer:b offset:off descriptor:d];
    return [[MPSGraphTensorData alloc] initWithMPSNDArray:a];
}

static void run_graph(IrisDevGraph *g, NSArray *ptrs, void *out) {
    NSMutableDictionary *feeds = [NSMutableDictionary dictionary];
    for (NSUInteger i = 0; i < g.inputs.count; i++)
        feeds[g.inputs[i]] = tensor_data([ptrs[i] pointerValue], g.shapes[i],
                                         g.inType ? g.inType : MPSDataTypeBFloat16);
    NSDictionary *results = @{g.output : tensor_data(out, g.outShape, g.outType)};
    MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferWithCommandBuffer:cmd()];
    [g.graph encodeToCommandBuffer:mcb feeds:feeds targetOperations:nil
                 resultsDictionary:results executionDescriptor:nil];
    /* MPSGraph may commit and continue: keep encoding into the live buffer. */
    g_cmd = mcb.rootCommandBuffer;
}

static IrisDevGraph *linear_graph(int rows, int in, int out, MPSDataType in_type,
                                  MPSDataType out_type) {
    NSString *key = [NSString stringWithFormat:@"lin %d %d %d %d %d", rows, in, out, (int)in_type,
                                               (int)out_type];
    IrisDevGraph *g = g_graphs[key];
    if (g) return g;
    g = [IrisDevGraph new];
    g.graph = [MPSGraph new];
    NSArray *xs = @[@(rows), @(in)], *ws = @[@(out), @(in)];
    MPSGraphTensor *x = [g.graph placeholderWithShape:xs dataType:in_type name:nil];
    MPSGraphTensor *w = [g.graph placeholderWithShape:ws dataType:in_type name:nil];
    MPSGraphTensor *wt = [g.graph transposeTensor:w dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *y = [g.graph matrixMultiplicationWithPrimaryTensor:x secondaryTensor:wt name:nil];
    if (out_type != in_type) y = [g.graph castTensor:y toType:out_type name:nil];
    g.inType = in_type;
    g.inputs = @[x, w];
    g.shapes = @[xs, ws];
    g.output = y;
    g.outShape = @[@(rows), @(out)];
    g.outType = out_type;
    g_graphs[key] = g;
    return g;
}

static float *wide_scratch(int which, size_t n) {
    if (g_wide_cap[which] < n) {
        iris_dev_free(g_wide[which]);
        g_wide[which] = iris_dev_alloc(n * sizeof(float));
        g_wide_cap[which] = g_wide[which] ? n : 0;
    }
    return g_wide[which];
}

static void widen(float *dst, const uint16_t *src, size_t n) {
    id<MTLComputeCommandEncoder> e = begin(p_bf16_to_f32);
    arg_ptr(e, dst, 0);
    arg_ptr(e, src, 1);
    arg_ulong(e, n, 2);
    end_elementwise(e, n);
}

/* y = x W^T. With IRIS_GEMM=f32 both operands are widened first: this GPU
 * multiplies f32 1.3-1.5x faster than bf16 even after paying for that, and
 * the result is bit-identical. Opt-in because it needs ~0.5 GB of scratch,
 * and on a machine with no free memory that turns a 4 s step into 60 s. */
static void linear(void *y, MPSDataType type, const uint16_t *x, const uint16_t *W, int rows,
                   int in, int out) {
    static int wide = -1;
    if (wide < 0) { const char *e = getenv("IRIS_GEMM"); wide = e && !strcmp(e, "f32"); }
    @autoreleasepool {
        size_t xn = (size_t)rows * in, wn = (size_t)in * out, yn = (size_t)rows * out;
        float *xf = wide ? wide_scratch(0, xn) : NULL, *wf = wide ? wide_scratch(1, wn) : NULL;
        float *yf = !wide ? NULL : type == MPSDataTypeFloat32 ? y : wide_scratch(2, yn);
        if (xf && wf && yf) {
            widen(xf, x, xn);
            widen(wf, W, wn);
            IrisDevGraph *g = linear_graph(rows, in, out, MPSDataTypeFloat32, MPSDataTypeFloat32);
            run_graph(g, @[[NSValue valueWithPointer:xf], [NSValue valueWithPointer:wf]], yf);
            if (type != MPSDataTypeFloat32) iris_dev_f32_to_bf16(y, yf, yn);
            return;
        }
        IrisDevGraph *g = linear_graph(rows, in, out, MPSDataTypeBFloat16, type);
        run_graph(g, @[[NSValue valueWithPointer:x], [NSValue valueWithPointer:W]], y);
    }
}

void iris_dev_linear_f32(float *y, const uint16_t *x, const uint16_t *W, int rows, int in,
                         int out) {
    linear(y, MPSDataTypeFloat32, x, W, rows, in, out);
}

void iris_dev_linear_bf16(uint16_t *y, const uint16_t *x, const uint16_t *W, int rows, int in,
                          int out) {
    linear(y, MPSDataTypeBFloat16, x, W, rows, in, out);
}

static float *lr_scratch(int which, size_t n) {
    if (g_lr_cap[which] < n) {
        iris_dev_free(g_lr_scratch[which]);
        g_lr_scratch[which] = iris_dev_alloc(n * sizeof(float));
        g_lr_cap[which] = g_lr_scratch[which] ? n : 0;
    }
    return g_lr_scratch[which];
}

static void widen_fp16(float *dst, const uint16_t *src, size_t n) {
    id<MTLComputeCommandEncoder> e = begin(p_fp16_to_f32);
    arg_ptr(e, dst, 0);
    arg_ptr(e, src, 1);
    arg_ulong(e, n, 2);
    end_elementwise(e, n);
}

static IrisDevGraph *linear_sq4_graph(int rows, int in, int out, int rank) {
    NSString *key = [NSString stringWithFormat:@"sq4 %d %d %d %d", rows, in, out, rank];
    IrisDevGraph *g = g_graphs[key];
    if (g) return g;
    g = [IrisDevGraph new];
    g.graph = [MPSGraph new];
    NSArray *xs = @[@(rows), @(in)], *ws = @[@(out), @(in)];
    MPSGraphTensor *x = [g.graph placeholderWithShape:xs dataType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *w = [g.graph placeholderWithShape:ws dataType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *wt = [g.graph transposeTensor:w dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *y = [g.graph matrixMultiplicationWithPrimaryTensor:x secondaryTensor:wt name:nil];
    if (rank > 0) {
        NSArray *l1s = @[@(out), @(rank)], *l2s = @[@(rank), @(in)];
        MPSGraphTensor *l1 = [g.graph placeholderWithShape:l1s dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *l2 = [g.graph placeholderWithShape:l2s dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *l2t = [g.graph transposeTensor:l2 dimension:0 withDimension:1 name:nil];
        MPSGraphTensor *xl2 = [g.graph matrixMultiplicationWithPrimaryTensor:x secondaryTensor:l2t name:nil];
        MPSGraphTensor *l1t = [g.graph transposeTensor:l1 dimension:0 withDimension:1 name:nil];
        MPSGraphTensor *ylr = [g.graph matrixMultiplicationWithPrimaryTensor:xl2 secondaryTensor:l1t name:nil];
        y = [g.graph additionWithPrimaryTensor:y secondaryTensor:ylr name:nil];
        g.inputs = @[x, w, l1, l2];
        g.shapes = @[xs, ws, l1s, l2s];
    } else {
        g.inputs = @[x, w];
        g.shapes = @[xs, ws];
    }
    g.inType = MPSDataTypeFloat32;
    g.output = y;
    g.outShape = @[@(rows), @(out)];
    g.outType = MPSDataTypeFloat32;
    g_graphs[key] = g;
    return g;
}

static uint16_t *sq4_h_scratch(int which, size_t n) {
    if (g_sq4_h_cap[which] < n) {
        iris_dev_free(g_sq4_h[which]);
        g_sq4_h[which] = iris_dev_alloc(n * sizeof(uint16_t));
        g_sq4_h_cap[which] = g_sq4_h[which] ? n : 0;
    }
    return g_sq4_h[which];
}

static MPSMatrix *wrap_mps_matrix(const void *p, int rows, int cols, MPSDataType dt) {
    NSUInteger off = 0;
    id<MTLBuffer> b = find_buffer(p, &off);
    if (!b) return nil;
    size_t elem = (dt == MPSDataTypeFloat32) ? 4 : 2;
    MPSMatrixDescriptor *d = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)rows
                                                                   columns:(NSUInteger)cols
                                                                  rowBytes:(NSUInteger)cols * elem
                                                                  dataType:dt];
    return [[MPSMatrix alloc] initWithBuffer:b offset:off descriptor:d];
}

static MPSMatrixMultiplication *cached_mpsmm(int m, int n, int k, int beta_one) {
    NSString *key = [NSString stringWithFormat:@"%d %d %d %d", m, n, k, beta_one];
    MPSMatrixMultiplication *mm = g_mpsmm[key];
    if (mm) return mm;
    mm = [[MPSMatrixMultiplication alloc] initWithDevice:g_device
                                           transposeLeft:NO
                                          transposeRight:YES
                                              resultRows:(NSUInteger)m
                                           resultColumns:(NSUInteger)n
                                         interiorColumns:(NSUInteger)k
                                                   alpha:1.0
                                                    beta:(beta_one ? 1.0 : 0.0)];
    g_mpsmm[key] = mm;
    return mm;
}

static void linear_sq4(void *y, MPSDataType type, const uint16_t *x,
                       const iris_sq4_dev_weight_t *W, int rows) {
    /* IRIS_SQ4_KERNEL: "mpp" (Metal 4 MPP coalesced 0-scratch NF4/SQ8 + direct BF16),
     * "nunchaku" (simdgroup NF4+r32), "mps16" (default fp16 dequant + MPS), "fused", or "f32". */
    static int mode = -1;
    if (mode < 0) {
        const char *k = getenv("IRIS_SQ4_KERNEL");
        if (k && !strcmp(k, "f32")) mode = 2;
        else if (k && !strcmp(k, "mpp")) mode = 4;
        else if (k && !strcmp(k, "nunchaku")) mode = 3;
        else if (k && !strcmp(k, "fused")) mode = 1;
        else mode = 0;
    }

    int in = (int)W->in_f, out = (int)W->out_f, rank = (int)W->rank;
    @autoreleasepool {
        size_t xn = (size_t)rows * in, wn = (size_t)out * in, yn = (size_t)rows * out;

        /* Fast zero-scratch Metal 4 MPP path (skips 170 MB weight scratch AND 127 MB FP32 Y scratch!) */
        if (mode == 4 && p_mpp_nf4_f32 && (in % 64 == 0) && (out % 2 == 0) &&
            (rank % 32 == 0) && W->group_size >= 8 && (rank == 0 || (W->l1 && W->l2))) {
            uint16_t *xh = sq4_h_scratch(0, xn);
            if (!xh) return;
            id<MTLComputeCommandEncoder> e = begin(p_bf16_to_fp16);
            arg_ptr(e, xh, 0);
            arg_ptr(e, x, 1);
            arg_ulong(e, xn, 2);
            end_elementwise(e, xn);

            int is_sq8 = (W->magic == 0x53513831u);
            int is_nf4 = (W->magic == 0x4E463431u);
            int out_bf16 = (type != MPSDataTypeFloat32);
            uint16_t *th = (!is_sq8 && rank > 0) ? sq4_h_scratch(2, (size_t)rows * rank) : NULL;
            if (!is_sq8 && rank > 0) {
                if (!th) return;
                MPSMatrix *mX  = wrap_mps_matrix(xh, rows, in, MPSDataTypeFloat16);
                MPSMatrix *mL2 = wrap_mps_matrix(W->l2, rank, in, MPSDataTypeFloat16);
                MPSMatrix *mT  = wrap_mps_matrix(th, rows, rank, MPSDataTypeFloat16);
                [cached_mpsmm(rows, rank, in, 0) encodeToCommandBuffer:cmd() leftMatrix:mX rightMatrix:mL2 resultMatrix:mT];
            }

            id<MTLComputePipelineState> pso = is_sq8 ? (out_bf16 ? p_mpp_sq8_bf16 : p_mpp_sq8_f32)
                                            : is_nf4 ? (out_bf16 ? p_mpp_nf4_bf16 : p_mpp_nf4_f32)
                                                     : (out_bf16 ? p_mpp_w4_bf16  : p_mpp_w4_f32);
            struct { uint32_t M, N, K, R, gshift; } mp = {
                (uint32_t)rows, (uint32_t)out, (uint32_t)in,
                (uint32_t)(is_sq8 ? 0 : rank), (uint32_t)__builtin_ctz(W->group_size)
            };
            e = begin(pso);
            arg_ptr(e, y, 0);
            arg_ptr(e, xh, 1);
            arg_ptr(e, W->qweight, 2);
            arg_ptr(e, W->scales, 3);
            if (!is_sq8 && rank > 0) { arg_ptr(e, th, 4); arg_ptr(e, W->l1, 5); }
            else { [e setBuffer:g_dummy offset:0 atIndex:4]; [e setBuffer:g_dummy offset:0 atIndex:5]; }
            [e setBytes:&mp length:sizeof(mp) atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake((rows + 63) / 64, (out + 63) / 64, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e endEncoding];
            return;
        }

        float *yf = (type == MPSDataTypeFloat32) ? (float *)y : wide_scratch(2, yn);
        if (!yf) return;

        if (mode != 2 && (in % 16 == 0) && (out % 2 == 0) && (rank == 0 || rank % 2 == 0) &&
            W->group_size >= 8) {
            uint16_t *xh = sq4_h_scratch(0, xn);
            if (!xh) return;
            id<MTLComputeCommandEncoder> e = begin(p_bf16_to_fp16);
            arg_ptr(e, xh, 0);
            arg_ptr(e, x, 1);
            arg_ulong(e, xn, 2);
            end_elementwise(e, xn);

            int lr_already_fused = 0;
            if (mode == 3 && W->magic != 0x53513831u && (in % 32 == 0) && (rank % 32 == 0) &&
                (rank == 0 || (W->l1 && W->l2))) {
                /* Nunchaku-Metal: Single-pass fused W4/NF4 + Low-Rank FP16 in registers (0 MB weight scratch) */
                uint16_t *th = (rank > 0) ? sq4_h_scratch(2, (size_t)rows * rank) : NULL;
                if (rank > 0) {
                    if (!th) return;
                    MPSMatrix *mX  = wrap_mps_matrix(xh, rows, in, MPSDataTypeFloat16);
                    MPSMatrix *mL2 = wrap_mps_matrix(W->l2, rank, in, MPSDataTypeFloat16);
                    MPSMatrix *mT  = wrap_mps_matrix(th, rows, rank, MPSDataTypeFloat16);
                    [cached_mpsmm(rows, rank, in, 0) encodeToCommandBuffer:cmd() leftMatrix:mX rightMatrix:mL2 resultMatrix:mT];
                }
                uint32_t uM = (uint32_t)rows, uN = (uint32_t)out, uK = (uint32_t)in, uR = (uint32_t)rank;
                uint32_t g_shift = (uint32_t)__builtin_ctz(W->group_size);
                e = begin((W->magic == 0x4E463431u) ? p_nunchaku_nf4_r32_fused : p_nunchaku_w4_r32_fused);
                arg_ptr(e, yf, 0);
                arg_ptr(e, xh, 1);
                arg_ptr(e, W->qweight, 2);
                arg_ptr(e, W->scales, 3);
                if (rank > 0) { arg_ptr(e, th, 4); arg_ptr(e, W->l1, 5); }
                else { [e setBuffer:g_dummy offset:0 atIndex:4]; [e setBuffer:g_dummy offset:0 atIndex:5]; }
                [e setBytes:&uM length:4 atIndex:6];
                [e setBytes:&uN length:4 atIndex:7];
                [e setBytes:&uK length:4 atIndex:8];
                [e setBytes:&uR length:4 atIndex:9];
                [e setBytes:&g_shift length:4 atIndex:10];
                [e dispatchThreadgroups:MTLSizeMake((rows + 63) / 64, (out + 63) / 64, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
                lr_already_fused = 1;
            } else if (mode == 1 && W->magic != 0x53513831u && W->magic != 0x4E463431u) {
                /* Zero-weight-scratch fused Metal simdgroup_matrix W4A16 GEMM */
                uint32_t uM = (uint32_t)rows, uN = (uint32_t)out, uK = (uint32_t)in;
                uint32_t g_shift = (uint32_t)__builtin_ctz(W->group_size);
                e = begin(p_sq4_fused_64x64x16);
                arg_ptr(e, yf, 0);
                arg_ptr(e, xh, 1);
                arg_ptr(e, W->qweight, 2);
                arg_ptr(e, W->scales, 3);
                [e setBytes:&uM length:4 atIndex:4];
                [e setBytes:&uN length:4 atIndex:5];
                [e setBytes:&uK length:4 atIndex:6];
                [e setBytes:&g_shift length:4 atIndex:7];
                [e dispatchThreadgroups:MTLSizeMake((rows + 63) / 64, (out + 63) / 64, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            } else if (W->magic == 0x53513831u) {
                /* Group-64 symmetric INT8 -> half4 dequant + MPSMatrixMultiplication FP16->FP32 */
                uint16_t *wh = sq4_h_scratch(1, wn);
                if (!wh) return;
                uint32_t k_c4 = (uint32_t)(in / 4);
                uint32_t g_shift_c4 = (uint32_t)__builtin_ctz(W->group_size) - 2u;
                uint32_t num_g = (uint32_t)(in / W->group_size);
                uint64_t total_c4 = (uint64_t)out * k_c4;
                e = begin(p_sq8_dequant_fp16_v4);
                arg_ptr(e, wh, 0);
                arg_ptr(e, W->qweight, 1);
                arg_ptr(e, W->scales, 2);
                [e setBytes:&k_c4 length:4 atIndex:3];
                [e setBytes:&g_shift_c4 length:4 atIndex:4];
                [e setBytes:&num_g length:4 atIndex:5];
                [e setBytes:&total_c4 length:8 atIndex:6];
                end_elementwise(e, (size_t)total_c4);

                MPSMatrix *mX = wrap_mps_matrix(xh, rows, in, MPSDataTypeFloat16);
                MPSMatrix *mW = wrap_mps_matrix(wh, out, in, MPSDataTypeFloat16);
                MPSMatrix *mY = wrap_mps_matrix(yf, rows, out, MPSDataTypeFloat32);
                MPSMatrixMultiplication *mmW = cached_mpsmm(rows, out, in, 0);
                [mmW encodeToCommandBuffer:cmd() leftMatrix:mX rightMatrix:mW resultMatrix:mY];
            } else {
                /* Default: vectorized uchar4 -> half4x2 dequant (SQ4 or NF4) + MPSMatrixMultiplication FP16->FP32 */
                uint16_t *wh = sq4_h_scratch(1, wn);
                if (!wh) return;
                uint32_t k_u4 = (uint32_t)(in / 8);
                uint32_t g_shift_u4 = (uint32_t)__builtin_ctz(W->group_size) - 3u;
                uint32_t num_g = (uint32_t)(in / W->group_size);
                uint64_t total_u4 = (uint64_t)out * k_u4;
                e = begin((W->magic == 0x4E463431u) ? p_nf4_dequant_fp16_v4 : p_sq4_dequant_fp16_v4);
                arg_ptr(e, wh, 0);
                arg_ptr(e, W->qweight, 1);
                arg_ptr(e, W->scales, 2);
                [e setBytes:&k_u4 length:4 atIndex:3];
                [e setBytes:&g_shift_u4 length:4 atIndex:4];
                [e setBytes:&num_g length:4 atIndex:5];
                [e setBytes:&total_u4 length:8 atIndex:6];
                end_elementwise(e, (size_t)total_u4);

                MPSMatrix *mX = wrap_mps_matrix(xh, rows, in, MPSDataTypeFloat16);
                MPSMatrix *mW = wrap_mps_matrix(wh, out, in, MPSDataTypeFloat16);
                MPSMatrix *mY = wrap_mps_matrix(yf, rows, out, MPSDataTypeFloat32);
                MPSMatrixMultiplication *mmW = cached_mpsmm(rows, out, in, 0);
                [mmW encodeToCommandBuffer:cmd() leftMatrix:mX rightMatrix:mW resultMatrix:mY];
            }

            if (!lr_already_fused && rank > 0 && W->l1 && W->l2) {
                uint16_t *th = sq4_h_scratch(2, (size_t)rows * rank);
                if (!th) return;
                MPSMatrix *mX  = wrap_mps_matrix(xh, rows, in, MPSDataTypeFloat16);
                MPSMatrix *mL2 = wrap_mps_matrix(W->l2, rank, in, MPSDataTypeFloat16);
                MPSMatrix *mT  = wrap_mps_matrix(th, rows, rank, MPSDataTypeFloat16);
                MPSMatrix *mL1 = wrap_mps_matrix(W->l1, out, rank, MPSDataTypeFloat16);
                MPSMatrix *mY  = wrap_mps_matrix(yf, rows, out, MPSDataTypeFloat32);
                [cached_mpsmm(rows, rank, in, 0) encodeToCommandBuffer:cmd() leftMatrix:mX rightMatrix:mL2 resultMatrix:mT];
                [cached_mpsmm(rows, out, rank, 1) encodeToCommandBuffer:cmd() leftMatrix:mT rightMatrix:mL1 resultMatrix:mY];
            }
            if (type != MPSDataTypeFloat32) iris_dev_f32_to_bf16((uint16_t *)y, yf, yn);
            return;
        }

        float *xf = wide_scratch(0, xn);
        float *wf = wide_scratch(1, wn);
        if (!xf || !wf) return;

        widen(xf, x, xn);

        uint32_t k_half = (uint32_t)(in / 2);
        uint32_t g_shift = (uint32_t)__builtin_ctz(W->group_size);
        uint32_t num_g = (uint32_t)(in / W->group_size);
        uint64_t total_bytes = (uint64_t)out * k_half;
        id<MTLComputeCommandEncoder> e = begin(p_sq4_dequant_f32);
        arg_ptr(e, wf, 0);
        arg_ptr(e, W->qweight, 1);
        arg_ptr(e, W->scales, 2);
        [e setBytes:&k_half length:sizeof(uint32_t) atIndex:3];
        [e setBytes:&g_shift length:sizeof(uint32_t) atIndex:4];
        [e setBytes:&num_g length:sizeof(uint32_t) atIndex:5];
        [e setBytes:&total_bytes length:sizeof(uint64_t) atIndex:6];
        end_elementwise(e, (size_t)total_bytes);

        if (rank > 0 && W->l1 && W->l2) {
            size_t nl1 = (size_t)out * rank, nl2 = (size_t)rank * in;
            float *l1f = lr_scratch(0, nl1);
            float *l2f = lr_scratch(1, nl2);
            if (!l1f || !l2f) return;
            widen_fp16(l1f, W->l1, nl1);
            widen_fp16(l2f, W->l2, nl2);
            IrisDevGraph *g = linear_sq4_graph(rows, in, out, rank);
            run_graph(g, @[[NSValue valueWithPointer:xf], [NSValue valueWithPointer:wf],
                           [NSValue valueWithPointer:l1f], [NSValue valueWithPointer:l2f]], yf);
        } else {
            IrisDevGraph *g = linear_sq4_graph(rows, in, out, 0);
            run_graph(g, @[[NSValue valueWithPointer:xf], [NSValue valueWithPointer:wf]], yf);
        }
        if (type != MPSDataTypeFloat32) iris_dev_f32_to_bf16((uint16_t *)y, yf, yn);
    }
}

void iris_dev_linear_sq4_f32(float *y, const uint16_t *x, const iris_sq4_dev_weight_t *W, int rows) {
    linear_sq4(y, MPSDataTypeFloat32, x, W, rows);
}

void iris_dev_linear_sq4_bf16(uint16_t *y, const uint16_t *x, const iris_sq4_dev_weight_t *W, int rows) {
    linear_sq4(y, MPSDataTypeBFloat16, x, W, rows);
}

static IrisDevGraph *sdpa_graph(int seq_q, int seq_k, int heads, int kv_heads, int head_dim,
                                float scale, int mask_mode) {
    /* mask_mode: 0 = none, 1 = [1,1,1,seq_k] key mask, 2 = [1,1,seq_q,seq_k] causal(+key) mask */
    NSString *key = [NSString stringWithFormat:@"sdpa %d %d %d %d %d %a %d", seq_q, seq_k, heads,
                                               kv_heads, head_dim, scale, mask_mode];
    IrisDevGraph *g = g_graphs[key];
    if (g) return g;
    g = [IrisDevGraph new];
    g.graph = [MPSGraph new];
    NSArray *qs = @[@1, @(seq_q), @(heads), @(head_dim)];
    NSArray *ks = @[@1, @(seq_k), @(kv_heads), @(head_dim)];
    MPSGraphTensor *q = [g.graph placeholderWithShape:qs dataType:MPSDataTypeBFloat16 name:nil];
    MPSGraphTensor *k = [g.graph placeholderWithShape:ks dataType:MPSDataTypeBFloat16 name:nil];
    MPSGraphTensor *v = [g.graph placeholderWithShape:ks dataType:MPSDataTypeBFloat16 name:nil];
    MPSGraphTensor *qt = [g.graph transposeTensor:q dimension:1 withDimension:2 name:nil];
    MPSGraphTensor *kt = [g.graph transposeTensor:k dimension:1 withDimension:2 name:nil];
    MPSGraphTensor *vt = [g.graph transposeTensor:v dimension:1 withDimension:2 name:nil];
    if (kv_heads != heads) {
        int rep = heads / kv_heads;
        NSArray *s5 = @[@1, @(kv_heads), @1, @(seq_k), @(head_dim)];
        NSArray *sb = @[@1, @(kv_heads), @(rep), @(seq_k), @(head_dim)];
        NSArray *sf = @[@1, @(heads), @(seq_k), @(head_dim)];
        kt = [g.graph reshapeTensor:[g.graph broadcastTensor:[g.graph reshapeTensor:kt withShape:s5 name:nil]
                                                     toShape:sb name:nil] withShape:sf name:nil];
        vt = [g.graph reshapeTensor:[g.graph broadcastTensor:[g.graph reshapeTensor:vt withShape:s5 name:nil]
                                                     toShape:sb name:nil] withShape:sf name:nil];
    }
    MPSGraphTensor *o;
    if (mask_mode > 0) {
        NSArray *ms = (mask_mode == 2) ? @[@1, @1, @(seq_q), @(seq_k)] : @[@1, @1, @1, @(seq_k)];
        MPSGraphTensor *m = [g.graph placeholderWithShape:ms dataType:MPSDataTypeBFloat16 name:nil];
        o = [g.graph scaledDotProductAttentionWithQueryTensor:qt keyTensor:kt valueTensor:vt
                                                   maskTensor:m scale:scale name:nil];
        g.inputs = @[q, k, v, m];
        g.shapes = @[qs, ks, ks, ms];
    } else {
        o = [g.graph scaledDotProductAttentionWithQueryTensor:qt keyTensor:kt valueTensor:vt
                                                        scale:scale name:nil];
        g.inputs = @[q, k, v];
        g.shapes = @[qs, ks, ks];
    }
    o = [g.graph transposeTensor:o dimension:1 withDimension:2 name:nil];
    g.output = o;
    g.outShape = qs;
    g.outType = MPSDataTypeBFloat16;
    g_graphs[key] = g;
    return g;
}

/* Attention through MPSGraph's fused SDPA (supports MHA, GQA, causal, and key masks). */
void iris_dev_attention(uint16_t *out, int ldo, const uint16_t *q, const uint16_t *k,
                        const uint16_t *v, int ldi, int seq_q, int seq_k, int heads,
                        int kv_heads, int head_dim, float scale, int causal,
                        const int *key_mask) {
    if (kv_heads <= 0 || heads % kv_heads != 0) {
        fprintf(stderr, "iris_dev: invalid head config %d / %d\n", heads, kv_heads);
        return;
    }
    static int use_mfa = -1;
    if (use_mfa < 0) { const char *e = getenv("IRIS_MFA"); use_mfa = !(e && !strcmp(e, "0")); }
    if (use_mfa && head_dim == 128 && (ldi % 4 == 0) && seq_q > 0 && seq_k > 0) {
        @autoreleasepool {
            int hpkv = heads / kv_heads;
            int has_mask = (key_mask != NULL);
            id<MTLComputeCommandEncoder> e = begin(p_mfa_sdpa_d128);
            arg_ptr(e, out, 0);
            arg_ptr(e, q, 1);
            arg_ptr(e, k, 2);
            arg_ptr(e, v, 3);
            arg_ptr(e, key_mask, 4);
            arg_int(e, ldo, 5);
            arg_int(e, ldi, 6);
            arg_int(e, seq_q, 7);
            arg_int(e, seq_k, 8);
            arg_int(e, hpkv, 9);
            arg_float(e, scale, 10);
            arg_int(e, causal, 11);
            arg_int(e, has_mask, 12);
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(seq_q + 31) / 32, (NSUInteger)heads, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e endEncoding];
            return;
        }
    }
    @autoreleasepool {
        int dim = heads * head_dim;
        int kdim = kv_heads * head_dim;
        int q_strided = ldi != dim;
        int kv_strided = ldi != kdim;
        int out_strided = ldo != dim;
        int mask_mode = causal ? 2 : (key_mask ? 1 : 0);
        size_t mask_elems = (mask_mode == 2) ? (size_t)seq_q * seq_k : (mask_mode == 1 ? (size_t)seq_k : 0);
        size_t need = (size_t)(q_strided ? seq_q : 0) * dim +
                      (size_t)(kv_strided ? 2 * seq_k : 0) * kdim +
                      (size_t)(out_strided ? seq_q : 0) * dim + mask_elems;
        if (need > g_attn_scratch_elems) {
            iris_dev_free(g_attn_scratch);
            g_attn_scratch = iris_dev_alloc(need * sizeof(uint16_t));
            g_attn_scratch_elems = g_attn_scratch ? need : 0;
            if (!g_attn_scratch) return;
        }
        uint16_t *s = g_attn_scratch;
        const uint16_t *qc = q, *kc = k, *vc = v;
        if (q_strided) {
            copy_2d(s, dim, q, ldi, seq_q, dim);
            qc = s;
            s += (size_t)seq_q * dim;
        }
        if (kv_strided) {
            copy_2d(s, kdim, k, ldi, seq_k, kdim);
            kc = s;
            s += (size_t)seq_k * kdim;
            copy_2d(s, kdim, v, ldi, seq_k, kdim);
            vc = s;
            s += (size_t)seq_k * kdim;
        }
        uint16_t *oc = out_strided ? s : out;
        if (out_strided) s += (size_t)seq_q * dim;
        NSMutableArray *ptrs = [NSMutableArray arrayWithObjects:[NSValue valueWithPointer:qc],
                                [NSValue valueWithPointer:kc], [NSValue valueWithPointer:vc], nil];
        if (mask_mode == 1) {
            id<MTLComputeCommandEncoder> e = begin(p_key_mask_bias);
            arg_ptr(e, s, 0);
            arg_ptr(e, key_mask, 1);
            arg_ulong(e, seq_k, 2);
            end_elementwise(e, seq_k);
            [ptrs addObject:[NSValue valueWithPointer:s]];
        } else if (mask_mode == 2) {
            id<MTLComputeCommandEncoder> e = begin(p_causal_mask_bias);
            arg_ptr(e, s, 0);
            arg_ptr(e, key_mask, 1);
            arg_int(e, key_mask != NULL, 2);
            arg_int(e, seq_k, 3);
            arg_ulong(e, mask_elems, 4);
            end_elementwise(e, mask_elems);
            [ptrs addObject:[NSValue valueWithPointer:s]];
        }
        IrisDevGraph *g = sdpa_graph(seq_q, seq_k, heads, kv_heads, head_dim, scale, mask_mode);
        run_graph(g, ptrs, oc);
        if (out_strided) copy_2d(out, ldo, oc, dim, seq_q, dim);
    }
}

/* ========================================================================
 * Convolution Layers (channels-last images)
 * ======================================================================== */

void iris_dev_conv2d(float *out, const float *in, const uint16_t *w, const float *bias,
                     int h, int width, int cin, int cout, int k, int stride, int pad_before,
                     int pad_after) {
    int oh = (h + pad_before + pad_after - k) / stride + 1;
    int ow = (width + pad_before + pad_after - k) / stride + 1;
    int ohw = oh * ow, row_len = k * k * cin;
    if (!g_conv_scratch) g_conv_scratch = iris_dev_alloc(CONV_SCRATCH);
    if (!g_conv_scratch) return;
    int chunk = (int)(CONV_SCRATCH / ((size_t)row_len * sizeof(uint16_t)));
    if (chunk > ohw) chunk = ohw;
    for (int p0 = 0; p0 < ohw; p0 += chunk) {
        int np = ohw - p0 < chunk ? ohw - p0 : chunk;
        size_t n = (size_t)np * row_len;
        @autoreleasepool {
            id<MTLComputeCommandEncoder> e = begin(p_im2col);
            arg_ptr(e, g_conv_scratch, 0);
            arg_ptr(e, in, 1);
            arg_int(e, h, 2);
            arg_int(e, width, 3);
            arg_int(e, cin, 4);
            arg_int(e, k, 5);
            arg_int(e, stride, 6);
            arg_int(e, pad_before, 7);
            arg_int(e, ow, 8);
            arg_int(e, p0, 9);
            arg_ulong(e, n, 10);
            end_elementwise(e, n);
        }
        linear(out + (size_t)p0 * cout, MPSDataTypeFloat32, g_conv_scratch, w, np, row_len, cout);
    }
    if (bias) iris_dev_add_bias(out, bias, ohw, cout);
}

void iris_dev_group_norm(float *out, const float *in, const float *gamma, const float *beta,
                         int hw, int c, int groups, float eps, int silu_act) {
    size_t need = (size_t)groups * GN_BLOCKS + 2 * groups;
    if (need > g_gn_scratch_size) {
        iris_dev_free(g_gn_scratch);
        g_gn_scratch = iris_dev_alloc(need * sizeof(float));
        g_gn_scratch_size = g_gn_scratch ? need : 0;
        if (!g_gn_scratch) return;
    }
    float *part = g_gn_scratch, *stats = g_gn_scratch + (size_t)groups * GN_BLOCKS;
    int cg = c / groups;
    @autoreleasepool {
        for (int pass = 0; pass < 2; pass++) {
            id<MTLComputeCommandEncoder> e = begin(p_gn_partial);
            arg_ptr(e, part, 0);
            arg_ptr(e, in, 1);
            arg_ptr(e, stats, 2);
            arg_int(e, hw, 3);
            arg_int(e, c, 4);
            arg_int(e, cg, 5);
            arg_int(e, pass, 6);
            [e dispatchThreadgroups:MTLSizeMake(groups, GN_BLOCKS, 1)
              threadsPerThreadgroup:MTLSizeMake(ROW_THREADS, 1, 1)];
            [e endEncoding];
            e = begin(p_gn_finalize);
            arg_ptr(e, stats, 0);
            arg_ptr(e, part, 1);
            arg_int(e, groups, 2);
            arg_int(e, GN_BLOCKS, 3);
            arg_float(e, (float)hw * cg, 4);
            arg_float(e, eps, 5);
            arg_int(e, pass, 6);
            end_elementwise(e, groups);
        }
        size_t n = (size_t)hw * c;
        id<MTLComputeCommandEncoder> e = begin(p_gn_apply);
        arg_ptr(e, out, 0);
        arg_ptr(e, in, 1);
        arg_ptr(e, stats, 2);
        arg_ptr(e, gamma, 3);
        arg_ptr(e, beta, 4);
        arg_int(e, c, 5);
        arg_int(e, cg, 6);
        arg_int(e, groups, 7);
        arg_int(e, silu_act, 8);
        arg_ulong(e, n, 9);
        end_elementwise(e, n);
    }
}

void iris_dev_upsample2x(float *out, const float *in, int h, int width, int c) {
    size_t n = (size_t)4 * h * width * c;
    if (!n) return;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> e = begin(p_upsample2x);
        arg_ptr(e, out, 0);
        arg_ptr(e, in, 1);
        arg_int(e, width, 2);
        arg_int(e, c, 3);
        arg_ulong(e, n, 4);
        end_elementwise(e, n);
    }
}
