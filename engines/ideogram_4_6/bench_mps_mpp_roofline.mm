#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <cstdio>
#include <cmath>
#include <vector>

static const char* kMppSrc = R"METAL(
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include <metal_tensor>
using namespace metal;
using namespace mpp::tensor_ops;

struct Params { uint M, N, K; };

kernel void mpp_i8_gemm(device int8_t* A [[buffer(0)]],
                        device int8_t* B [[buffer(1)]],
                        device float* C  [[buffer(2)]],
                        constant Params& p [[buffer(3)]],
                        uint2 tile [[threadgroup_position_in_grid]]) {
    auto a = tensor<device int8_t, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(p.K, p.M));
    auto b = tensor<device int8_t, dextents<int, 2>, tensor_inline>(B, dextents<int, 2>(p.K, p.N));
    constexpr int chunk = 1024;
    constexpr auto desc = matmul2d_descriptor(32, 32, chunk, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto l0 = a.slice(0, tile.y * 32);
    auto r0 = b.slice(0, tile.x * 32);
    auto acc  = mm.get_destination_cooperative_tensor<decltype(l0), decltype(r0), int>();
    auto sums = mm.get_destination_cooperative_tensor<decltype(l0), decltype(r0), int>();
    for (uint i = 0; i < sums.get_capacity(); ++i) if (sums.is_valid_element(i)) sums[i] = 0;
    for (uint k = 0; k < p.K; k += chunk) {
        auto left  = a.slice(k, tile.y * 32);
        auto right = b.slice(k, tile.x * 32);
        mm.run(left, right, acc);
        for (uint i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i)) sums[i] += acc[i];
    }
    for (uint i = 0; i < sums.get_capacity(); ++i) {
        if (sums.is_valid_element(i)) {
            auto pos = sums.get_multidimensional_index(i);
            uint col = tile.x * 32 + pos[0], row = tile.y * 32 + pos[1];
            if (col < p.N && row < p.M) C[ulong(row) * p.N + col] = float(sums[i]) * 1e-4f;
        }
    }
}

kernel void mpp_f16_gemm(device half* A [[buffer(0)]],
                         device half* B [[buffer(1)]],
                         device half* C [[buffer(2)]],
                         constant Params& p [[buffer(3)]],
                         uint2 tile [[threadgroup_position_in_grid]]) {
    auto a = tensor<device half, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(p.K, p.M));
    auto b = tensor<device half, dextents<int, 2>, tensor_inline>(B, dextents<int, 2>(p.K, p.N));
    constexpr auto desc = matmul2d_descriptor(64, 64, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto left  = a.slice(0, tile.y * 64);
    auto right = b.slice(0, tile.x * 64);
    auto acc = mm.get_destination_cooperative_tensor<decltype(left), decltype(right), float>();
    for (uint i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
    mm.run(left, right, acc);
    for (uint i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto pos = acc.get_multidimensional_index(i);
            uint col = tile.x * 64 + pos[0], row = tile.y * 64 + pos[1];
            if (col < p.N && row < p.M) C[ulong(row) * p.N + col] = half(acc[i]);
        }
    }
}

// Simulate Q4_K -> FP16 streaming dequant (32 MB -> 113 MB)
kernel void dequant_q4_to_f16(device const uint8_t* src [[buffer(0)]],
                              device half* dst [[buffer(1)]],
                              constant uint& n_pairs [[buffer(2)]],
                              uint gid [[thread_position_in_grid]]) {
    if (gid >= n_pairs) return;
    uint8_t b = src[gid];
    half s = half(0.01f);
    dst[gid * 2]     = half(int(b & 0xF) - 8) * s;
    dst[gid * 2 + 1] = half(int(b >> 4)  - 8) * s;
}
)METAL";

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        const uint M = 273, K = 4608, N = 12288;
        const double flops_one = 2.0 * M * K * N;
        const double full_step_ratio = (8.66e9) / (double(K) * N);
        int iters = 20;

        id<MTLBuffer> a16 = [dev newBufferWithLength:size_t(M)*K*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b16 = [dev newBufferWithLength:size_t(N)*K*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> c16 = [dev newBufferWithLength:size_t(M)*N*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bq4 = [dev newBufferWithLength:size_t(N)*K/2 options:MTLResourceStorageModeShared];

        MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:a16 descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:M columns:K rowBytes:K*2 dataType:MPSDataTypeFloat16]];
        MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:b16 descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:N columns:K rowBytes:K*2 dataType:MPSDataTypeFloat16]];
        MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:c16 descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N rowBytes:N*2 dataType:MPSDataTypeFloat16]];
        MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:M resultColumns:N interiorColumns:K alpha:1.0 beta:0.0];

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = static_cast<MTLLanguageVersion>(4 << 16);
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMppSrc] options:opts error:&err];
        if (!lib) { printf("MPP compile err: %s\n", err.localizedDescription.UTF8String); return 1; }

        id<MTLComputePipelineState> pI8  = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mpp_i8_gemm"] error:&err];
        id<MTLComputePipelineState> pF16 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mpp_f16_gemm"] error:&err];
        id<MTLComputePipelineState> pDq  = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"dequant_q4_to_f16"] error:&err];

        struct Params { uint M, N, K; } P = {M, N, K};
        uint n_pairs = (N * K) / 2;

        // 1. MPS FP16 alone
        auto runMps = [&]() {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            [mm encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
            [cb commit]; [cb waitUntilCompleted];
        };
        runMps();
        double t0 = CFAbsoluteTimeGetCurrent();
        for (int i = 0; i < iters; ++i) runMps();
        double dt = (CFAbsoluteTimeGetCurrent() - t0) / iters;
        printf("1. MPS FP16xFP16         : %6.2f ms | %.2f TFLOPs | est 34L step = %5.2f s\n", dt*1e3, (flops_one/dt)/1e12, dt*full_step_ratio);

        // 2. Dequant Q4->F16 + MPS FP16 (single command buffer!)
        auto runDqMps = [&]() {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pDq];
            [enc setBuffer:bq4 offset:0 atIndex:0];
            [enc setBuffer:b16 offset:0 atIndex:1];
            [enc setBytes:&n_pairs length:sizeof(n_pairs) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(n_pairs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [mm encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
            [cb commit]; [cb waitUntilCompleted];
        };
        runDqMps();
        t0 = CFAbsoluteTimeGetCurrent();
        for (int i = 0; i < iters; ++i) runDqMps();
        dt = (CFAbsoluteTimeGetCurrent() - t0) / iters;
        printf("2. Q4->F16 + MPS FP16    : %6.2f ms | %.2f TFLOPs | est 34L step = %5.2f s\n", dt*1e3, (flops_one/dt)/1e12, dt*full_step_ratio);

        // 3. MPP FP16xFP16
        if (pF16) {
            auto runF16 = [&]() {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pF16];
                [enc setBuffer:a16 offset:0 atIndex:0];
                [enc setBuffer:b16 offset:0 atIndex:1];
                [enc setBuffer:c16 offset:0 atIndex:2];
                [enc setBytes:&P length:sizeof(P) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((N+63)/64, (M+63)/64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            };
            runF16();
            t0 = CFAbsoluteTimeGetCurrent();
            for (int i = 0; i < iters; ++i) runF16();
            dt = (CFAbsoluteTimeGetCurrent() - t0) / iters;
            printf("3. MPP FP16xFP16 (64x64) : %6.2f ms | %.2f TFLOPs | est 34L step = %5.2f s\n", dt*1e3, (flops_one/dt)/1e12, dt*full_step_ratio);
        }

        // 4. MPP INT8xINT8
        if (pI8) {
            id<MTLBuffer> a8 = [dev newBufferWithLength:size_t(M)*K options:MTLResourceStorageModeShared];
            id<MTLBuffer> b8 = [dev newBufferWithLength:size_t(N)*K options:MTLResourceStorageModeShared];
            id<MTLBuffer> cf = [dev newBufferWithLength:size_t(M)*N*4 options:MTLResourceStorageModeShared];
            auto runI8 = [&]() {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pI8];
                [enc setBuffer:a8 offset:0 atIndex:0];
                [enc setBuffer:b8 offset:0 atIndex:1];
                [enc setBuffer:cf offset:0 atIndex:2];
                [enc setBytes:&P length:sizeof(P) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((N+31)/32, (M+31)/32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            };
            runI8();
            t0 = CFAbsoluteTimeGetCurrent();
            for (int i = 0; i < iters; ++i) runI8();
            dt = (CFAbsoluteTimeGetCurrent() - t0) / iters;
            printf("4. MPP INT8xINT8 (32x32) : %6.2f ms | %.2f TOPS   | est 34L step = %5.2f s\n", dt*1e3, (flops_one/dt)/1e12, dt*full_step_ratio);
        }
    }
    return 0;
}
