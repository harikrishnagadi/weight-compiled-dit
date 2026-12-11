// Nunchaku-Metal: Single-Pass Fused W4/NF4 + Rank-32 FP16 Outlier-Absorbing GEMM for Apple Silicon
// Benchmarks:
//   1. MPS FP16 GEMM (hardware roof)
//   2. Unfused W4 dequant -> FP16 scratch + MPS + separate MPS L1/L2 (current iris.c default)
//   3. W4 fused GEMM + separate MPS L1/L2 (double Y write/read)
//   4. Nunchaku-Metal Single-Pass Fused W4 + r=32 (0 MB weight scratch, single Y store)
//   5. Nunchaku-Metal Single-Pass Fused NF4 + r=32 (NormalFloat4 LUT + fused r=32 in registers)
//
// Build:
//   clang++ -O3 -std=c++17 -fobjc-arc bench_nunchaku_metal.mm \
//     -framework Foundation -framework Metal -framework MetalPerformanceShaders \
//     -o bench_nunchaku_metal

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>

static const char *kMetalSrc = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Exact NormalFloat4 (Dettmers et al. QLoRA / SVDQuant NF4) quantiles in [-1, 1]
constant half NF4_LUT[16] = {
    half(-1.0000000f), half(-0.6961928f), half(-0.5250731f), half(-0.3949175f),
    half(-0.2844414f), half(-0.1847734f), half(-0.0910500f), half( 0.0000000f),
    half( 0.0795803f), half( 0.1609302f), half( 0.2461123f), half( 0.3379152f),
    half( 0.4407098f), half( 0.5626170f), half( 0.7229568f), half( 1.0000000f)
};

// Vectorized INT4 -> FP16 dequant (baseline unfused path)
kernel void sq4_dequant_fp16_v4(device half4 *dst [[buffer(0)]],
                                device const uchar4 *qw [[buffer(1)]],
                                device const half *scales [[buffer(2)]],
                                constant uint &K_u4 [[buffer(3)]],
                                constant uint &gshift_u4 [[buffer(4)]],
                                constant uint &num_groups [[buffer(5)]],
                                constant ulong &total_u4 [[buffer(6)]],
                                uint idx [[thread_position_in_grid]]) {
    if (idx >= total_u4) return;
    uint row = idx / K_u4;
    uint col_u4 = idx % K_u4;
    half s = scales[(ulong)row * num_groups + (col_u4 >> gshift_u4)];
    half n8 = half(-8.0f) * s;
    uchar4 b = qw[idx];
    dst[idx * 2]     = fma(half4(b.x & 0xFu, b.x >> 4, b.y & 0xFu, b.y >> 4), s, n8);
    dst[idx * 2 + 1] = fma(half4(b.z & 0xFu, b.z >> 4, b.w & 0xFu, b.w >> 4), s, n8);
}

// Baseline W4 fused GEMM (NO low-rank fusion -> requires separate L1/L2 pass)
kernel void sq4_fused_64x64x16(device float *Y [[buffer(0)]],
                               device const half *X [[buffer(1)]],
                               device const uchar *QW [[buffer(2)]],
                               device const half *Scales [[buffer(3)]],
                               constant uint &M [[buffer(4)]],
                               constant uint &N [[buffer(5)]],
                               constant uint &K [[buffer(6)]],
                               constant uint &gshift [[buffer(7)]],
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

// =========================================================================
// NUNCHAKU-METAL: Single-Pass Fused (W4 or NF4) + Low-Rank FP16 (Z @ L1^T)
// Reuses As/Bs threadgroup memory for the low-rank epilogue directly into
// live simdgroup_float8x8 accumulators -> 0 MB weight scratch, 1x Y write!
// =========================================================================
template<bool USE_NF4>
inline void nunchaku_fused_impl(device float *Y,
                                device const half *X,
                                device const uchar *QW,
                                device const half *Scales,
                                device const half *Z,    // [M, R] = X @ L2^T
                                device const half *L1,   // [N, R]
                                threadgroup half *As,
                                threadgroup half *Bs,
                                threadgroup float (*Cs)[64],
                                uint M, uint N, uint K, uint R, uint gshift,
                                uint2 tgid, uint tid, uint sg_id, uint lane) {
    // Optimized BK=32 tile (halves threadgroup barriers vs BK=16; 10.24 KB TG mem, 4 SGs = 128 threads)
    constexpr uint BM = 64, BN = 64, BK = 32, STR = 40;
    uint tg_m = tgid.x * BM, tg_n = tgid.y * BN;
    uint sg_m = (sg_id >> 1) * 32, sg_n = (sg_id & 1) * 32;

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; i++)
        #pragma unroll
        for (uint j = 0; j < 4; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // 128 threads load 64 rows x 32 cols = 16 halfs per thread (2 threads per row)
    uint row = tid >> 1, col = (tid & 1u) * 16u;
    uint gm = tg_m + row, gn = tg_n + row;
    bool m_ok = (gm < M), n_ok = (gn < N);
    uint Kh = K >> 1, ng = K >> gshift;

    // 1. Main 4-bit quantized GEMM loop: acc += X @ dequant(QW)^T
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

    // 2. FUSED LOW-RANK EPILOGUE IN REGISTERS: acc += Z @ L1^T (R multiple of 32, e.g. 32/64)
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

    // 3. Single write to Y!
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

kernel void nunchaku_w4_r32_fused(device float *Y [[buffer(0)]],
                                  device const half *X [[buffer(1)]],
                                  device const uchar *QW [[buffer(2)]],
                                  device const half *Scales [[buffer(3)]],
                                  device const half *Z [[buffer(4)]],
                                  device const half *L1 [[buffer(5)]],
                                  constant uint &M [[buffer(6)]],
                                  constant uint &N [[buffer(7)]],
                                  constant uint &K [[buffer(8)]],
                                  constant uint &R [[buffer(9)]],
                                  constant uint &gshift [[buffer(10)]],
                                  uint2 tgid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint sg_id [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half As[64 * 40];
    threadgroup half Bs[64 * 40];
    threadgroup float Cs[4][64];
    nunchaku_fused_impl<false>(Y, X, QW, Scales, Z, L1, As, Bs, Cs, M, N, K, R, gshift, tgid, tid, sg_id, lane);
}

kernel void nunchaku_nf4_r32_fused(device float *Y [[buffer(0)]],
                                   device const half *X [[buffer(1)]],
                                   device const uchar *QW [[buffer(2)]],
                                   device const half *Scales [[buffer(3)]],
                                   device const half *Z [[buffer(4)]],
                                   device const half *L1 [[buffer(5)]],
                                   constant uint &M [[buffer(6)]],
                                   constant uint &N [[buffer(7)]],
                                   constant uint &K [[buffer(8)]],
                                   constant uint &R [[buffer(9)]],
                                   constant uint &gshift [[buffer(10)]],
                                   uint2 tgid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint sg_id [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half As[64 * 40];
    threadgroup half Bs[64 * 40];
    threadgroup float Cs[4][64];
    nunchaku_fused_impl<true>(Y, X, QW, Scales, Z, L1, As, Bs, Cs, M, N, K, R, gshift, tgid, tid, sg_id, lane);
}
)MSL";

static double bench_ms(id<MTLCommandQueue> q, int warmup, int iters, void (^encode)(id<MTLCommandBuffer>)) {
    for (int i = 0; i < warmup; i++) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            encode(cb);
            [cb commit];
            [cb waitUntilCompleted];
        }
    }
    std::vector<double> times;
    times.reserve(iters);
    for (int i = 0; i < iters; i++) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            encode(cb);
            CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
            [cb commit];
            [cb waitUntilCompleted];
            times.push_back((CFAbsoluteTimeGetCurrent() - t0) * 1000.0);
        }
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

static void run_shape(id<MTLDevice> dev, id<MTLCommandQueue> q,
                      id<MTLComputePipelineState> p_deq,
                      id<MTLComputePipelineState> p_sq4,
                      id<MTLComputePipelineState> p_nun_w4,
                      id<MTLComputePipelineState> p_nun_nf4,
                      const char *tag, uint32_t M, uint32_t N, uint32_t K, uint32_t R) {
    uint32_t gs = 64, gshift = 6, ng = K / gs;
    id<MTLBuffer> bX  = [dev newBufferWithLength:(size_t)M * K * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bQW = [dev newBufferWithLength:(size_t)N * (K / 2) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bSc = [dev newBufferWithLength:(size_t)N * ng * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bWh = [dev newBufferWithLength:(size_t)N * K * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bL2 = [dev newBufferWithLength:(size_t)R * K * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bL1 = [dev newBufferWithLength:(size_t)N * R * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bZ  = [dev newBufferWithLength:(size_t)M * R * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bY1 = [dev newBufferWithLength:(size_t)M * N * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bY2 = [dev newBufferWithLength:(size_t)M * N * 4 options:MTLResourceStorageModeShared];

    // Deterministic init
    __fp16 *px = (__fp16 *)bX.contents;
    for (size_t i = 0; i < (size_t)M * K; i++) px[i] = (__fp16)(((int)(i % 17) - 8) * 0.05f);
    uint8_t *pqw = (uint8_t *)bQW.contents;
    for (size_t i = 0; i < (size_t)N * (K / 2); i++) pqw[i] = (uint8_t)((i * 73 + 19) & 0xFF);
    __fp16 *psc = (__fp16 *)bSc.contents;
    for (size_t i = 0; i < (size_t)N * ng; i++) psc[i] = (__fp16)(0.02f + (i % 7) * 0.003f);
    __fp16 *pl2 = (__fp16 *)bL2.contents;
    for (size_t i = 0; i < (size_t)R * K; i++) pl2[i] = (__fp16)(((int)(i % 13) - 6) * 0.02f);
    __fp16 *pl1 = (__fp16 *)bL1.contents;
    for (size_t i = 0; i < (size_t)N * R; i++) pl1[i] = (__fp16)(((int)(i % 11) - 5) * 0.02f);

    MPSMatrix *mX  = [[MPSMatrix alloc] initWithBuffer:bX  descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:M columns:K rowBytes:K*2 dataType:MPSDataTypeFloat16]];
    MPSMatrix *mW  = [[MPSMatrix alloc] initWithBuffer:bWh descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:N columns:K rowBytes:K*2 dataType:MPSDataTypeFloat16]];
    MPSMatrix *mL2 = [[MPSMatrix alloc] initWithBuffer:bL2 descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:R columns:K rowBytes:K*2 dataType:MPSDataTypeFloat16]];
    MPSMatrix *mZ  = [[MPSMatrix alloc] initWithBuffer:bZ  descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:M columns:R rowBytes:R*2 dataType:MPSDataTypeFloat16]];
    MPSMatrix *mL1 = [[MPSMatrix alloc] initWithBuffer:bL1 descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:N columns:R rowBytes:R*2 dataType:MPSDataTypeFloat16]];
    MPSMatrix *mY1 = [[MPSMatrix alloc] initWithBuffer:bY1 descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N rowBytes:N*4 dataType:MPSDataTypeFloat32]];
    MPSMatrix *mY2 = [[MPSMatrix alloc] initWithBuffer:bY2 descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N rowBytes:N*4 dataType:MPSDataTypeFloat32]];

    MPSMatrixMultiplication *mmW  = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:M resultColumns:N interiorColumns:K alpha:1.0 beta:0.0];
    MPSMatrixMultiplication *mmL2 = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:M resultColumns:R interiorColumns:K alpha:1.0 beta:0.0];
    MPSMatrixMultiplication *mmL1 = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:M resultColumns:N interiorColumns:R alpha:1.0 beta:1.0];

    uint32_t k_u4 = K / 8, gshift_u4 = gshift - 3;
    uint64_t total_u4 = (uint64_t)N * k_u4;
    MTLSize tgGrid = MTLSizeMake((M + 63) / 64, (N + 63) / 64, 1);
    MTLSize tgSize = MTLSizeMake(128, 1, 1);

    // 1. Unfused W4 dequant -> MPS + separate MPS L1/L2 (iris.c default)
    double t_unfused_mps = bench_ms(q, 2, 8, ^(id<MTLCommandBuffer> cb) {
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_deq];
        [e setBuffer:bWh offset:0 atIndex:0];
        [e setBuffer:bQW offset:0 atIndex:1];
        [e setBuffer:bSc offset:0 atIndex:2];
        [e setBytes:&k_u4 length:4 atIndex:3];
        [e setBytes:&gshift_u4 length:4 atIndex:4];
        [e setBytes:&ng length:4 atIndex:5];
        [e setBytes:&total_u4 length:8 atIndex:6];
        [e dispatchThreads:MTLSizeMake(total_u4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        [mmW  encodeToCommandBuffer:cb leftMatrix:mX rightMatrix:mW  resultMatrix:mY1];
        [mmL2 encodeToCommandBuffer:cb leftMatrix:mX rightMatrix:mL2 resultMatrix:mZ];
        [mmL1 encodeToCommandBuffer:cb leftMatrix:mZ rightMatrix:mL1 resultMatrix:mY1];
    });

    // 2. Pure MPS FP16 (roofline)
    double t_mps_fp16 = bench_ms(q, 2, 8, ^(id<MTLCommandBuffer> cb) {
        [mmW encodeToCommandBuffer:cb leftMatrix:mX rightMatrix:mW resultMatrix:mY1];
    });

    // 3. W4 fused + separate MPS L1/L2 (unfused LR epilogue)
    double t_fused_sep_lr = bench_ms(q, 2, 8, ^(id<MTLCommandBuffer> cb) {
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_sq4];
        [e setBuffer:bY2 offset:0 atIndex:0];
        [e setBuffer:bX  offset:0 atIndex:1];
        [e setBuffer:bQW offset:0 atIndex:2];
        [e setBuffer:bSc offset:0 atIndex:3];
        [e setBytes:&M length:4 atIndex:4];
        [e setBytes:&N length:4 atIndex:5];
        [e setBytes:&K length:4 atIndex:6];
        [e setBytes:&gshift length:4 atIndex:7];
        [e dispatchThreadgroups:tgGrid threadsPerThreadgroup:tgSize];
        [e endEncoding];
        [mmL2 encodeToCommandBuffer:cb leftMatrix:mX rightMatrix:mL2 resultMatrix:mZ];
        [mmL1 encodeToCommandBuffer:cb leftMatrix:mZ rightMatrix:mL1 resultMatrix:mY2];
    });

    // 4. Nunchaku-Metal Single-Pass Fused W4 + r=32 in registers!
    double t_nunchaku_w4 = bench_ms(q, 2, 8, ^(id<MTLCommandBuffer> cb) {
        [mmL2 encodeToCommandBuffer:cb leftMatrix:mX rightMatrix:mL2 resultMatrix:mZ];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_nun_w4];
        [e setBuffer:bY2 offset:0 atIndex:0];
        [e setBuffer:bX  offset:0 atIndex:1];
        [e setBuffer:bQW offset:0 atIndex:2];
        [e setBuffer:bSc offset:0 atIndex:3];
        [e setBuffer:bZ  offset:0 atIndex:4];
        [e setBuffer:bL1 offset:0 atIndex:5];
        [e setBytes:&M length:4 atIndex:6];
        [e setBytes:&N length:4 atIndex:7];
        [e setBytes:&K length:4 atIndex:8];
        [e setBytes:&R length:4 atIndex:9];
        [e setBytes:&gshift length:4 atIndex:10];
        [e dispatchThreadgroups:tgGrid threadsPerThreadgroup:tgSize];
        [e endEncoding];
    });

    // Verify exact numerical match: unfused MPS (bY1) vs Nunchaku-Metal W4 (bY2)
    // Re-run unfused once into bY1 (since mps_fp16 overwrote bY1)
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        [mmW  encodeToCommandBuffer:cb leftMatrix:mX rightMatrix:mW  resultMatrix:mY1];
        [mmL2 encodeToCommandBuffer:cb leftMatrix:mX rightMatrix:mL2 resultMatrix:mZ];
        [mmL1 encodeToCommandBuffer:cb leftMatrix:mZ rightMatrix:mL1 resultMatrix:mY1];
        [cb commit]; [cb waitUntilCompleted];
    }
    const float *y1 = (const float *)bY1.contents;
    const float *y2 = (const float *)bY2.contents;
    float max_err = 0.0f;
    for (size_t i = 0; i < (size_t)M * N; i++) {
        float d = fabsf(y1[i] - y2[i]);
        if (d > max_err) max_err = d;
    }

    // 5. Nunchaku-Metal Single-Pass Fused NF4 + r=32 in registers!
    double t_nunchaku_nf4 = bench_ms(q, 2, 8, ^(id<MTLCommandBuffer> cb) {
        [mmL2 encodeToCommandBuffer:cb leftMatrix:mX rightMatrix:mL2 resultMatrix:mZ];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_nun_nf4];
        [e setBuffer:bY2 offset:0 atIndex:0];
        [e setBuffer:bX  offset:0 atIndex:1];
        [e setBuffer:bQW offset:0 atIndex:2];
        [e setBuffer:bSc offset:0 atIndex:3];
        [e setBuffer:bZ  offset:0 atIndex:4];
        [e setBuffer:bL1 offset:0 atIndex:5];
        [e setBytes:&M length:4 atIndex:6];
        [e setBytes:&N length:4 atIndex:7];
        [e setBytes:&K length:4 atIndex:8];
        [e setBytes:&R length:4 atIndex:9];
        [e setBytes:&gshift length:4 atIndex:10];
        [e dispatchThreadgroups:tgGrid threadsPerThreadgroup:tgSize];
        [e endEncoding];
    });

    double flops = 2.0 * (double)M * N * (K + R) + 2.0 * (double)M * R * K;
    double scratch_mb = (double)N * K * 2.0 / (1024.0 * 1024.0);
    printf("%-22s | M=%4u N=%5u K=%5u R=%2u | Scratch=%5.1fMB | MPS-FP16=%6.2fms | UnfusedW4+LR=%6.2fms | FusedW4+SepLR=%6.2fms | Nunchaku-W4=%6.2fms (%.2fT) | Nunchaku-NF4=%6.2fms (%.2fT) | max_err=%.2e\n",
           tag, M, N, K, R, scratch_mb, t_mps_fp16, t_unfused_mps, t_fused_sep_lr,
           t_nunchaku_w4, flops / (t_nunchaku_w4 * 1e9),
           t_nunchaku_nf4, flops / (t_nunchaku_nf4 * 1e9), max_err);
}

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        printf("Device: %s\n", dev.name.UTF8String);
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalSrc] options:nil error:&err];
        if (!lib) { fprintf(stderr, "Metal compile error: %s\n", err.localizedDescription.UTF8String); return 1; }
        auto mk = [&](NSString *n) { return [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:n] error:&err]; };
        id<MTLComputePipelineState> p_deq     = mk(@"sq4_dequant_fp16_v4");
        id<MTLComputePipelineState> p_sq4     = mk(@"sq4_fused_64x64x16");
        id<MTLComputePipelineState> p_nun_w4  = mk(@"nunchaku_w4_r32_fused");
        id<MTLComputePipelineState> p_nun_nf4 = mk(@"nunchaku_nf4_r32_fused");

        printf("\n=== Nunchaku-Metal Microbenchmark (Single-Pass Fused W4/NF4 + Rank-32 FP16) ===\n");
        run_shape(dev, q, p_deq, p_sq4, p_nun_w4, p_nun_nf4, "FLUX2 sgl W_in  512", 1152, 27648,  3072, 32);
        run_shape(dev, q, p_deq, p_sq4, p_nun_w4, p_nun_nf4, "FLUX2 sgl W_out 512", 1152,  3072, 12288, 32);
        run_shape(dev, q, p_deq, p_sq4, p_nun_w4, p_nun_nf4, "IDEO46 FFN w1   512", 1041, 12288,  4608, 32);
        run_shape(dev, q, p_deq, p_sq4, p_nun_w4, p_nun_nf4, "IDEO46 FFN w2   512", 1041,  4608, 12288, 32);
        run_shape(dev, q, p_deq, p_sq4, p_nun_w4, p_nun_nf4, "IDEO46 Attn O   512", 1041,  4608,  4608, 32);
    }
    return 0;
}
