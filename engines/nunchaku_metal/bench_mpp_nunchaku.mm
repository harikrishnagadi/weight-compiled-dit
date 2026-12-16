#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cmath>
#include <cstdint>

static const char *kSrc = R"METAL(
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include <metal_tensor>
using namespace metal;
using namespace mpp::tensor_ops;

constant half NF4_LUT[16] = {
    half(-1.0000000f), half(-0.6961928f), half(-0.5250731f), half(-0.3949175f),
    half(-0.2844414f), half(-0.1847734f), half(-0.0910500f), half( 0.0000000f),
    half( 0.0795803f), half( 0.1609302f), half( 0.2461123f), half( 0.3379152f),
    half( 0.4407098f), half( 0.5626170f), half( 0.7229568f), half( 1.0000000f)
};

struct GemmParams { uint M, N, K, R, gshift; };

/* A. Coalesced K-load NF4+r32 (64x64x64, 4 SGs = 128 threads, 8 threads/row -> 100% coalesced 32B/row!) */
kernel void mpp_nf4_coal_64x64x64_4sg(
    device float *Y              [[buffer(0)]],
    device half *X               [[buffer(1)]],
    device const uchar *QW       [[buffer(2)]],
    device const half *Scales    [[buffer(3)]],
    device half *Z               [[buffer(4)]],
    device half *L1              [[buffer(5)]],
    constant GemmParams &p       [[buffer(6)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]) {
    constexpr uint BM = 64, BN = 64, BK = 64;
    threadgroup half Bs[BN * BK];

    uint tg_m = tgid.x * BM;
    uint tg_n = tgid.y * BN;
    // 128 threads = 16 rows x 8 threads/row; each thread handles 8 K weights (4 bytes = uchar4)!
    // 8 consecutive lanes read 32 contiguous bytes = 1 row of 64 NF4 weights!
    uint r0 = tid >> 3;           // 0..15
    uint c8 = (tid & 7u) * 8u;    // 0, 8, 16, ..., 56
    uint c_byte = (tid & 7u) * 4u;
    uint Kh = p.K >> 1, ng = p.K >> p.gshift;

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

    for (uint kb = 0; kb < p.K; kb += BK) {
        uint g_idx = kb >> p.gshift;
        uint k_byte = (kb >> 1) + c_byte;
        #pragma unroll
        for (uint step = 0; step < 4; ++step) {
            uint row = r0 + step * 16;
            uint gn = tg_n + row;
            threadgroup half4 *bd = (threadgroup half4 *)(Bs + row * BK + c8);
            if (gn < p.N) {
                half s = Scales[(ulong)gn * ng + g_idx];
                uchar4 b = *(device const uchar4 *)(QW + (ulong)gn * Kh + k_byte);
                bd[0] = half4(NF4_LUT[b.x & 0xFu], NF4_LUT[b.x >> 4], NF4_LUT[b.y & 0xFu], NF4_LUT[b.y >> 4]) * s;
                bd[1] = half4(NF4_LUT[b.z & 0xFu], NF4_LUT[b.z >> 4], NF4_LUT[b.w & 0xFu], NF4_LUT[b.w >> 4]) * s;
            } else {
                bd[0] = half4(0); bd[1] = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto left = a_full.slice<BK, BM>(kb, tg_m);
        mm.run(left, b_tile, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.R > 0) {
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

    auto y_full = tensor<device float, dextents<int, 2>, tensor_inline>(Y, dextents<int, 2>(p.N, p.M));
    auto y_tile = y_full.slice(tg_n, tg_m);
    acc.store(y_tile);
}

/* B. Coalesced K-load NF4+r32 (64x128x64, 4 SGs = 128 threads, 8 threads/row) */
kernel void mpp_nf4_coal_64x128x64_4sg(
    device float *Y              [[buffer(0)]],
    device half *X               [[buffer(1)]],
    device const uchar *QW       [[buffer(2)]],
    device const half *Scales    [[buffer(3)]],
    device half *Z               [[buffer(4)]],
    device half *L1              [[buffer(5)]],
    constant GemmParams &p       [[buffer(6)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]) {
    constexpr uint BM = 64, BN = 128, BK = 64;
    threadgroup half Bs[BN * BK];

    uint tg_m = tgid.x * BM;
    uint tg_n = tgid.y * BN;
    uint r0 = tid >> 3;           // 0..15
    uint c8 = (tid & 7u) * 8u;
    uint c_byte = (tid & 7u) * 4u;
    uint Kh = p.K >> 1, ng = p.K >> p.gshift;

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

    for (uint kb = 0; kb < p.K; kb += BK) {
        uint g_idx = kb >> p.gshift;
        uint k_byte = (kb >> 1) + c_byte;
        #pragma unroll
        for (uint step = 0; step < 8; ++step) {
            uint row = r0 + step * 16;
            uint gn = tg_n + row;
            threadgroup half4 *bd = (threadgroup half4 *)(Bs + row * BK + c8);
            if (gn < p.N) {
                half s = Scales[(ulong)gn * ng + g_idx];
                uchar4 b = *(device const uchar4 *)(QW + (ulong)gn * Kh + k_byte);
                bd[0] = half4(NF4_LUT[b.x & 0xFu], NF4_LUT[b.x >> 4], NF4_LUT[b.y & 0xFu], NF4_LUT[b.y >> 4]) * s;
                bd[1] = half4(NF4_LUT[b.z & 0xFu], NF4_LUT[b.z >> 4], NF4_LUT[b.w & 0xFu], NF4_LUT[b.w >> 4]) * s;
            } else {
                bd[0] = half4(0); bd[1] = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto left = a_full.slice<BK, BM>(kb, tg_m);
        mm.run(left, b_tile, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.R > 0) {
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

    auto y_full = tensor<device float, dextents<int, 2>, tensor_inline>(Y, dextents<int, 2>(p.N, p.M));
    auto y_tile = y_full.slice(tg_n, tg_m);
    acc.store(y_tile);
}

/* C. Coalesced K-load NF4+r32 (128x64x64, 4 SGs = 128 threads) -> 2x reuse of dequantized B! */
kernel void mpp_nf4_coal_128x64x64_4sg(
    device float *Y              [[buffer(0)]],
    device half *X               [[buffer(1)]],
    device const uchar *QW       [[buffer(2)]],
    device const half *Scales    [[buffer(3)]],
    device half *Z               [[buffer(4)]],
    device half *L1              [[buffer(5)]],
    constant GemmParams &p       [[buffer(6)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]) {
    constexpr uint BM = 128, BN = 64, BK = 64;
    threadgroup half Bs[BN * BK];

    uint tg_m = tgid.x * BM;
    uint tg_n = tgid.y * BN;
    uint r0 = tid >> 3;
    uint c8 = (tid & 7u) * 8u;
    uint c_byte = (tid & 7u) * 4u;
    uint Kh = p.K >> 1, ng = p.K >> p.gshift;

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

    for (uint kb = 0; kb < p.K; kb += BK) {
        uint g_idx = kb >> p.gshift;
        uint k_byte = (kb >> 1) + c_byte;
        #pragma unroll
        for (uint step = 0; step < 4; ++step) {
            uint row = r0 + step * 16;
            uint gn = tg_n + row;
            threadgroup half4 *bd = (threadgroup half4 *)(Bs + row * BK + c8);
            if (gn < p.N) {
                half s = Scales[(ulong)gn * ng + g_idx];
                uchar4 b = *(device const uchar4 *)(QW + (ulong)gn * Kh + k_byte);
                bd[0] = half4(NF4_LUT[b.x & 0xFu], NF4_LUT[b.x >> 4], NF4_LUT[b.y & 0xFu], NF4_LUT[b.y >> 4]) * s;
                bd[1] = half4(NF4_LUT[b.z & 0xFu], NF4_LUT[b.z >> 4], NF4_LUT[b.w & 0xFu], NF4_LUT[b.w >> 4]) * s;
            } else {
                bd[0] = half4(0); bd[1] = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto left = a_full.slice<BK, BM>(kb, tg_m);
        mm.run(left, b_tile, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.R > 0) {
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

    auto y_full = tensor<device float, dextents<int, 2>, tensor_inline>(Y, dextents<int, 2>(p.N, p.M));
    auto y_tile = y_full.slice(tg_n, tg_m);
    acc.store(y_tile);
}

/* D. Coalesced K-load NF4+r32 (128x64x64, 8 SGs = 256 threads) */
kernel void mpp_nf4_coal_128x64x64_8sg(
    device float *Y              [[buffer(0)]],
    device half *X               [[buffer(1)]],
    device const uchar *QW       [[buffer(2)]],
    device const half *Scales    [[buffer(3)]],
    device half *Z               [[buffer(4)]],
    device half *L1              [[buffer(5)]],
    constant GemmParams &p       [[buffer(6)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]) {
    constexpr uint BM = 128, BN = 64, BK = 64;
    threadgroup half Bs[BN * BK];

    uint tg_m = tgid.x * BM;
    uint tg_n = tgid.y * BN;
    // 256 threads = 32 rows x 8 threads/row -> only 2 steps!
    uint r0 = tid >> 3;           // 0..31
    uint c8 = (tid & 7u) * 8u;
    uint c_byte = (tid & 7u) * 4u;
    uint Kh = p.K >> 1, ng = p.K >> p.gshift;

    auto a_full = tensor<device half, dextents<int, 2>, tensor_inline>(X, dextents<int, 2>(p.K, p.M));
    auto b_tile = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(Bs, extents<int, BK, BN>());

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> mm;
    auto l0 = a_full.slice<BK, BM>(0, tg_m);
    auto acc = mm.get_destination_cooperative_tensor<decltype(l0), decltype(b_tile), float>();
    #pragma unroll
    for (uint i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;

    for (uint kb = 0; kb < p.K; kb += BK) {
        uint g_idx = kb >> p.gshift;
        uint k_byte = (kb >> 1) + c_byte;
        #pragma unroll
        for (uint step = 0; step < 2; ++step) {
            uint row = r0 + step * 32;
            uint gn = tg_n + row;
            threadgroup half4 *bd = (threadgroup half4 *)(Bs + row * BK + c8);
            if (gn < p.N) {
                half s = Scales[(ulong)gn * ng + g_idx];
                uchar4 b = *(device const uchar4 *)(QW + (ulong)gn * Kh + k_byte);
                bd[0] = half4(NF4_LUT[b.x & 0xFu], NF4_LUT[b.x >> 4], NF4_LUT[b.y & 0xFu], NF4_LUT[b.y >> 4]) * s;
                bd[1] = half4(NF4_LUT[b.z & 0xFu], NF4_LUT[b.z >> 4], NF4_LUT[b.w & 0xFu], NF4_LUT[b.w >> 4]) * s;
            } else {
                bd[0] = half4(0); bd[1] = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto left = a_full.slice<BK, BM>(kb, tg_m);
        mm.run(left, b_tile, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.R > 0) {
        constexpr auto desc_lr = matmul2d_descriptor(BM, BN, 32, false, true, false,
                                                     matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_lr, execution_simdgroups<8>> mm_lr;
        auto z_full  = tensor<device half, dextents<int, 2>, tensor_inline>(Z, dextents<int, 2>(p.R, p.M));
        auto l1_full = tensor<device half, dextents<int, 2>, tensor_inline>(L1, dextents<int, 2>(p.R, p.N));
        for (uint rb = 0; rb < p.R; rb += 32) {
            auto zl  = z_full.slice<32, BM>(rb, tg_m);
            auto l1r = l1_full.slice<32, BN>(rb, tg_n);
            mm_lr.run(zl, l1r, acc);
        }
    }

    auto y_full = tensor<device float, dextents<int, 2>, tensor_inline>(Y, dextents<int, 2>(p.N, p.M));
    auto y_tile = y_full.slice(tg_n, tg_m);
    acc.store(y_tile);
}

/* E. Coalesced K-load SQ8 (128x64x64, 4 SGs = 128 threads, 16 threads/row -> 64B coalesced!) */
kernel void mpp_sq8_coal_128x64x64_4sg(
    device float *Y              [[buffer(0)]],
    device half *X               [[buffer(1)]],
    device const char *QW        [[buffer(2)]],
    device const half *Scales    [[buffer(3)]],
    constant GemmParams &p       [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]) {
    constexpr uint BM = 128, BN = 64, BK = 64;
    threadgroup half Bs[BN * BK];

    uint tg_m = tgid.x * BM;
    uint tg_n = tgid.y * BN;
    // 128 threads = 8 rows x 16 threads/row; each thread reads 4 bytes (char4)!
    // 16 consecutive lanes read 64 contiguous bytes = 1 full row!
    uint r0 = tid >> 4;           // 0..7
    uint c4 = (tid & 15u) * 4u;   // 0, 4, ..., 60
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

    for (uint kb = 0; kb < p.K; kb += BK) {
        uint g_idx = kb >> p.gshift;
        #pragma unroll
        for (uint step = 0; step < 8; ++step) {
            uint row = r0 + step * 8;
            uint gn = tg_n + row;
            threadgroup half4 *bd = (threadgroup half4 *)(Bs + row * BK + c4);
            if (gn < p.N) {
                half s = Scales[(ulong)gn * ng + g_idx];
                char4 q = *(device const char4 *)(QW + (ulong)gn * p.K + kb + c4);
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

    auto y_full = tensor<device float, dextents<int, 2>, tensor_inline>(Y, dextents<int, 2>(p.N, p.M));
    auto y_tile = y_full.slice(tg_n, tg_m);
    acc.store(y_tile);
}

/* F. Coalesced K-load SQ8 (128x64x64, 8 SGs = 256 threads) */
kernel void mpp_sq8_coal_128x64x64_8sg(
    device float *Y              [[buffer(0)]],
    device half *X               [[buffer(1)]],
    device const char *QW        [[buffer(2)]],
    device const half *Scales    [[buffer(3)]],
    constant GemmParams &p       [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]) {
    constexpr uint BM = 128, BN = 64, BK = 64;
    threadgroup half Bs[BN * BK];

    uint tg_m = tgid.x * BM;
    uint tg_n = tgid.y * BN;
    uint r0 = tid >> 4;           // 0..15
    uint c4 = (tid & 15u) * 4u;
    uint ng = p.K >> p.gshift;

    auto a_full = tensor<device half, dextents<int, 2>, tensor_inline>(X, dextents<int, 2>(p.K, p.M));
    auto b_tile = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(Bs, extents<int, BK, BN>());

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> mm;
    auto l0 = a_full.slice<BK, BM>(0, tg_m);
    auto acc = mm.get_destination_cooperative_tensor<decltype(l0), decltype(b_tile), float>();
    #pragma unroll
    for (uint i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;

    for (uint kb = 0; kb < p.K; kb += BK) {
        uint g_idx = kb >> p.gshift;
        #pragma unroll
        for (uint step = 0; step < 4; ++step) {
            uint row = r0 + step * 16;
            uint gn = tg_n + row;
            threadgroup half4 *bd = (threadgroup half4 *)(Bs + row * BK + c4);
            if (gn < p.N) {
                half s = Scales[(ulong)gn * ng + g_idx];
                char4 q = *(device const char4 *)(QW + (ulong)gn * p.K + kb + c4);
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

    auto y_full = tensor<device float, dextents<int, 2>, tensor_inline>(Y, dextents<int, 2>(p.N, p.M));
    auto y_tile = y_full.slice(tg_n, tg_m);
    acc.store(y_tile);
}

/* G. Direct BF16-out NF4+r32 (128x64x64, 4 SGs) — zero FP32 Y scratch & zero f32_to_bf16 pass! */
kernel void mpp_nf4_bf16_128x64x64_4sg(
    device bfloat *Y             [[buffer(0)]],
    device half *X               [[buffer(1)]],
    device const uchar *QW       [[buffer(2)]],
    device const half *Scales    [[buffer(3)]],
    device half *Z               [[buffer(4)]],
    device half *L1              [[buffer(5)]],
    constant GemmParams &p       [[buffer(6)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]) {
    constexpr uint BM = 128, BN = 64, BK = 64;
    threadgroup half Bs[BN * BK];

    uint tg_m = tgid.x * BM;
    uint tg_n = tgid.y * BN;
    uint r0 = tid >> 3;
    uint c8 = (tid & 7u) * 8u;
    uint c_byte = (tid & 7u) * 4u;
    uint Kh = p.K >> 1, ng = p.K >> p.gshift;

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

    for (uint kb = 0; kb < p.K; kb += BK) {
        uint g_idx = kb >> p.gshift;
        uint k_byte = (kb >> 1) + c_byte;
        #pragma unroll
        for (uint step = 0; step < 4; ++step) {
            uint row = r0 + step * 16;
            uint gn = tg_n + row;
            threadgroup half4 *bd = (threadgroup half4 *)(Bs + row * BK + c8);
            if (gn < p.N) {
                half s = Scales[(ulong)gn * ng + g_idx];
                uchar4 b = *(device const uchar4 *)(QW + (ulong)gn * Kh + k_byte);
                bd[0] = half4(NF4_LUT[b.x & 0xFu], NF4_LUT[b.x >> 4], NF4_LUT[b.y & 0xFu], NF4_LUT[b.y >> 4]) * s;
                bd[1] = half4(NF4_LUT[b.z & 0xFu], NF4_LUT[b.z >> 4], NF4_LUT[b.w & 0xFu], NF4_LUT[b.w >> 4]) * s;
            } else {
                bd[0] = half4(0); bd[1] = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto left = a_full.slice<BK, BM>(kb, tg_m);
        mm.run(left, b_tile, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.R > 0) {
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

    #pragma unroll
    for (uint i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto pos = acc.get_multidimensional_index(i);
            uint col = tg_n + pos[0], row = tg_m + pos[1];
            if (col < p.N && row < p.M) Y[(ulong)row * p.N + col] = bfloat(acc[i]);
        }
    }
}
)METAL";

struct GemmParams { uint32_t M, N, K, R, gshift; };

static void bench(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> lib,
                  uint32_t M, uint32_t N, uint32_t K, uint32_t R, const char *tag) {
    NSError *err = nil;
    auto mk = [&](const char *fn) -> id<MTLComputePipelineState> {
        id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:fn]];
        if (!f) return nil;
        return [dev newComputePipelineStateWithFunction:f error:&err];
    };

    uint32_t gshift = 6, ng = K >> gshift;
    GemmParams P = {M, N, K, R, gshift};
    id<MTLBuffer> bX   = [dev newBufferWithLength:(size_t)M * K * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bQW4 = [dev newBufferWithLength:(size_t)N * (K / 2) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bQW8 = [dev newBufferWithLength:(size_t)N * K options:MTLResourceStorageModeShared];
    id<MTLBuffer> bSc  = [dev newBufferWithLength:(size_t)N * ng * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bZ   = [dev newBufferWithLength:(size_t)M * R * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bL1  = [dev newBufferWithLength:(size_t)N * R * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bY0  = [dev newBufferWithLength:(size_t)M * N * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bY1  = [dev newBufferWithLength:(size_t)M * N * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bYbf = [dev newBufferWithLength:(size_t)M * N * 2 options:MTLResourceStorageModeShared];

    __fp16 *x_p = (__fp16 *)bX.contents;
    uint8_t *q4 = (uint8_t *)bQW4.contents;
    int8_t  *q8 = (int8_t  *)bQW8.contents;
    __fp16 *sc_p = (__fp16 *)bSc.contents;
    __fp16 *z_p = (__fp16 *)bZ.contents;
    __fp16 *l1_p = (__fp16 *)bL1.contents;
    for (size_t i = 0; i < (size_t)M * K; ++i) x_p[i] = (__fp16)(((int)(i % 17) - 8) * 0.05f);
    for (size_t i = 0; i < (size_t)N * (K / 2); ++i) q4[i] = (uint8_t)((i * 37 + 11) & 0xFF);
    for (size_t i = 0; i < (size_t)N * K; ++i) q8[i] = (int8_t)(((int)(i * 29 + 7) % 127) - 63);
    for (size_t i = 0; i < (size_t)N * ng; ++i) sc_p[i] = (__fp16)(0.01f + (i % 7) * 0.002f);
    for (size_t i = 0; i < (size_t)M * R; ++i) z_p[i] = (__fp16)(((int)(i % 13) - 6) * 0.03f);
    for (size_t i = 0; i < (size_t)N * R; ++i) l1_p[i] = (__fp16)(((int)(i % 11) - 5) * 0.04f);

    double flops_nf4 = 2.0 * M * N * (double)(K + R);
    double flops_sq8 = 2.0 * M * N * (double)K;
    int iters = 15;
    printf("\n=== %s: M=%u, N=%u, K=%u, R=%u ===\n", tag, M, N, K, R);

    struct Entry { const char *name; const char *fn; uint32_t bm, bn, tg; bool is_sq8, is_bf16; };
    Entry list[] = {
        {"NF4 coal 64x64x64   (4sg)", "mpp_nf4_coal_64x64x64_4sg",   64,  64, 128, false, false},
        {"NF4 coal 64x128x64  (4sg)", "mpp_nf4_coal_64x128x64_4sg",  64, 128, 128, false, false},
        {"NF4 coal 128x64x64  (4sg)", "mpp_nf4_coal_128x64x64_4sg", 128,  64, 128, false, false},
        {"NF4 coal 128x64x64  (8sg)", "mpp_nf4_coal_128x64x64_8sg", 128,  64, 256, false, false},
        {"NF4 BF16 128x64x64  (4sg)", "mpp_nf4_bf16_128x64x64_4sg", 128,  64, 128, false, true},
        {"SQ8 coal 128x64x64  (4sg)", "mpp_sq8_coal_128x64x64_4sg", 128,  64, 128, true,  false},
        {"SQ8 coal 128x64x64  (8sg)", "mpp_sq8_coal_128x64x64_8sg", 128,  64, 256, true,  false},
    };

    for (auto &c : list) {
        id<MTLComputePipelineState> pso = mk(c.fn);
        if (!pso) { printf("  %-26s : SKIP (nil PSO)\n", c.name); continue; }
        auto run = [&]() {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pso];
            [e setBuffer:(c.is_bf16 ? bYbf : bY1) offset:0 atIndex:0];
            [e setBuffer:bX offset:0 atIndex:1];
            [e setBuffer:(c.is_sq8 ? bQW8 : bQW4) offset:0 atIndex:2];
            [e setBuffer:bSc offset:0 atIndex:3];
            if (!c.is_sq8) {
                [e setBuffer:bZ offset:0 atIndex:4];
                [e setBuffer:bL1 offset:0 atIndex:5];
                [e setBytes:&P length:sizeof(P) atIndex:6];
            } else {
                [e setBytes:&P length:sizeof(P) atIndex:4];
            }
            [e dispatchThreadgroups:MTLSizeMake((M + c.bm - 1) / c.bm, (N + c.bn - 1) / c.bn, 1)
              threadsPerThreadgroup:MTLSizeMake(c.tg, 1, 1)];
            [e endEncoding];
            [cb commit]; [cb waitUntilCompleted];
        };
        run();
        double t0 = CFAbsoluteTimeGetCurrent();
        for (int i = 0; i < iters; ++i) run();
        double dt = (CFAbsoluteTimeGetCurrent() - t0) / iters;
        double fl = c.is_sq8 ? flops_sq8 : flops_nf4;
        printf("  %-26s : %6.2f ms | %.2f TFLOPs\n", c.name, dt * 1e3, (fl / dt) / 1e12);
    }
}

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = static_cast<MTLLanguageVersion>(4 << 16);
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kSrc] options:opts error:&err];
        if (!lib) { printf("Compile err:\n%s\n", err.localizedDescription.UTF8String); return 1; }
        bench(dev, q, lib, 1152, 27648, 3072, 32, "FLUX sgl W_in ");
        bench(dev, q, lib, 1152,  3072, 12288, 32, "FLUX sgl W_out");
        bench(dev, q, lib, 1024,  9216, 3072, 32, "FLUX dbl FFN  ");
    }
    return 0;
}
