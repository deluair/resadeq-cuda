#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "screen_io.h"

// Runtime compilation keeps this executable independent of the offline Metal SDK.
#define SOURCE(...) #__VA_ARGS__
static NSString *kernelSource = @"#include <metal_stdlib>\n" SOURCE(
using namespace metal;
kernel void screen(const device int *residual [[buffer(0)]],
                   device int *annual [[buffer(1)]],
                   constant uint &seed [[buffer(2)]],
                   constant int &block [[buffer(3)]],
                   constant int &power [[buffer(4)]],
                   uint year [[thread_position_in_grid]]) {
    int soc = 4 * power, days = 0, hours = 0, energy = 0;
    bool down = false;
    for (uint day = 0; day < 365; day++) {
        int before = hours;
        for (uint h = 0; h < 24; h++) {
            uint t = day * 24 + h;
            uint x = (year * 8760u + t) ^ seed;
            x = (x ^ (x >> 16)) * 0x7feb352du;
            x = (x ^ (x >> 15)) * 0x846ca68bu;
            x ^= x >> 16;
            uint limit = t == 0 ? 0xffffffffu / 17u : (down ? 0xf8000000u : 0x00800000u);
            down = x < limit;
            int gap = residual[t] - (down ? 0 : block);
            int used = min(soc, clamp(gap, -power, power));
            soc = min(4 * power, soc - used);
            energy += max(gap - used, 0);
            hours += int(gap > used);
        }
        days += int(hours != before);
    }
    annual[3 * year] = days;
    annual[3 * year + 1] = hours;
    annual[3 * year + 2] = energy;
}
);

int main(void) {
    @autoreleasepool {
        if (!read_screen()) return 2;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) { fprintf(stderr, "No Metal device\n"); return 3; }
        NSError *err = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:kernelSource options:nil error:&err];
        if (!lib) { NSLog(@"%@", err); return 4; }
        id<MTLComputePipelineState> pipeline =
            [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"screen"] error:&err];
        if (!pipeline) { NSLog(@"%@", err); return 5; }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLBuffer> load = [device newBufferWithBytes:residual length:sizeof residual
                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> out = [device newBufferWithLength:years * sizeof(Annual)
                                               options:MTLResourceStorageModeShared];
        if (!queue || !load || !out) return 6;
        for (unsigned i = 0; i <= repeats; i++) {
            double start = now_ms();
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pipeline];
            [enc setBuffer:load offset:0 atIndex:0];
            [enc setBuffer:out offset:0 atIndex:1];
            [enc setBytes:&seed length:sizeof seed atIndex:2];
            [enc setBytes:&block length:sizeof block atIndex:3];
            [enc setBytes:&power length:sizeof power atIndex:4];
            [enc dispatchThreads:MTLSizeMake(years, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth, 1, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            double elapsed = now_ms() - start;
            if (cmd.status != MTLCommandBufferStatusCompleted) { NSLog(@"%@", cmd.error); return 7; }
            if (i) printf("%.9f\n", elapsed);
        }
        write_annual(out.contents);
    }
    return 0;
}
