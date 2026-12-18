#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <string>

static thread_local std::string error_text;
extern "C" const char *methyl_error() { return error_text.c_str(); }
extern "C" const char *methyl_gpu(const char *code, const float *x, float *y,
                              const float *c, unsigned count, unsigned mode, double *timer) {
    @autoreleasepool {
        static thread_local std::string device_name;
        static id<MTLDevice> device;
        static id<MTLCommandQueue> queue;
        static id<MTLComputePipelineState> pipeline;
        if (!pipeline) {
            device=MTLCreateSystemDefaultDevice();
            if(!device) {error_text="No Metal device"; return nullptr;}
            device_name=device.name.UTF8String;
            queue=[device newCommandQueue];
            if(!queue) {error_text="No command queue";return nullptr;}
            NSError *error=nil;
            MTLCompileOptions *options=[MTLCompileOptions new];
            options.fastMathEnabled=NO;
            id<MTLLibrary> library=[device newLibraryWithSource:[NSString stringWithUTF8String:code]
                                        options:options error:&error];
            if(!library) { error_text=error.localizedDescription.UTF8String;return nullptr; }
            pipeline=[device newComputePipelineStateWithFunction:[library newFunctionWithName:@"methyl"]
                                       error:&error];
            if(!pipeline) { error_text=error.localizedDescription.UTF8String;return nullptr; }
        }
#ifdef PIVOT
#ifdef PIVOT_TRACK
        constexpr unsigned width=651;
#else
        constexpr unsigned width=649;
#endif
        unsigned input=mode==2?24:48,output=mode==2?1:8;
#else
        constexpr unsigned width=612;
        constexpr unsigned input=48,output=8;
#endif
        auto in=[device newBufferWithBytes:x length:count*input*sizeof(float) options:MTLResourceStorageModeShared];
        auto out=[device newBufferWithLength:count*output*sizeof(float) options:MTLResourceStorageModeShared];
        auto params=[device newBufferWithBytes:c length:width*sizeof(float) options:MTLResourceStorageModeShared];
        if(!in||!out||!params) {error_text="Buffer allocation failed";return nullptr;}
        auto cmd=[queue commandBuffer];
        auto enc=[cmd computeCommandEncoder];
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:in offset:0 atIndex:0];
        [enc setBuffer:out offset:0 atIndex:1];
        [enc setBuffer:params offset:0 atIndex:2];
        [enc setBytes:&mode length:sizeof(mode) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth,1,1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if(cmd.status!=MTLCommandBufferStatusCompleted) {
            error_text=cmd.error.localizedDescription.UTF8String;
            return nullptr;
        }
        *timer+=cmd.GPUEndTime-cmd.GPUStartTime;
        memcpy(y,out.contents,count*output*sizeof(float));
        return device_name.c_str();
    }
}
