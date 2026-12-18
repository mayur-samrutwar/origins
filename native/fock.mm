// Shared-memory AO integrals stay on the device during one SCF solve.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cmath>
#include <stdexcept>
#include <string>
struct Split { float head,tail; };

static void check(bool ok,const char *message) {
    if(!ok) throw std::runtime_error(message);
}
static void split(const double *values, Split *out, size_t count) {
    for(size_t i=0;i<count;++i) {
        float hi=float(values[i]);
        out[i]={hi,float(values[i]-double(hi))};
    }
}
struct Fock {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    id<MTLComputePipelineState> pipe;
    id<MTLBuffer> eri, dm, result;
    unsigned n=0;
    explicit Fock(const char *src) {
        dev=MTLCreateSystemDefaultDevice();
        check(dev!=nil,"No Metal device");
        q=[dev newCommandQueue];
        NSError *error=nil;
        auto options=[MTLCompileOptions new];
        options.fastMathEnabled=NO;
        auto library=[dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:options error:&error];
        if(!library) throw std::runtime_error(error.localizedDescription.UTF8String);
        pipe=[dev newComputePipelineStateWithFunction:[library newFunctionWithName:@"fock"] error:&error];
        if(!pipe) throw std::runtime_error(error.localizedDescription.UTF8String);
        check(q && pipe.threadExecutionWidth==32,"Requires 32-wide Metal SIMD");
    }
    id<MTLBuffer> buffer(size_t count) {
        auto b=[dev newBufferWithLength:count*sizeof(Split) options:MTLResourceStorageModeShared];
        check(b!=nil,"Cannot allocate AO matrices");
        return b;
    }
    void integrals(const double *p,size_t count,unsigned size) {
        check(size>0 && size<=96,"Use at most 96 AO functions");
        size_t pairs=size*(size+1)/2;
        check(count==pairs*(pairs+1)/2,"Incorrect eightfold packed integrals");
        if(n!=size) {
            n=0;
            eri=buffer(count);
            dm=buffer(size*size*2);
            result=buffer(size*size*2);
            n=size;
        }
        split(p,(Split *)eri.contents,count);
    }
    double evaluate(const double *p,double *out, unsigned size) {
        check(n && n==size,"Wrong density size");
        unsigned count=2*n*n;
        split(p,(Split *)dm.contents,count);
        auto cmd=[q commandBuffer];
        auto enc=[cmd computeCommandEncoder];
        [enc setComputePipelineState:pipe];
        [enc setBuffer:eri offset:0 atIndex:0];
        [enc setBuffer:dm offset:0 atIndex:1];
        [enc setBuffer:result offset:0 atIndex:2];
        [enc setBytes:&n length:sizeof(n) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(n*n*32,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if(cmd.status!=MTLCommandBufferStatusCompleted)
            throw std::runtime_error(cmd.error.localizedDescription.UTF8String);
        const Split *r=(const Split *)result.contents;
        for(unsigned i=0;i<count;++i) out[i]=double(r[i].head)+r[i].tail;
        return cmd.GPUEndTime-cmd.GPUStartTime;
    }
};
static thread_local std::string message;
extern "C" const char *fock_error(){ return message.c_str(); }
extern "C" const char *fock_device(Fock *g) {
    static thread_local std::string device;
    device=g->dev.name.UTF8String;
    return device.c_str();
}
extern "C" Fock *fock_create(const char *source) {
    @autoreleasepool {
        try {return new Fock(source);}
        catch(const std::exception &e) {message=e.what();return nullptr;}
    }
}
extern "C" int fock_eri(Fock *g,const double *p,size_t length,unsigned size) {
    @autoreleasepool {
        try {g->integrals(p,length,size);return 0;}
        catch(const std::exception &e) {message=e.what();return -1;}
    }
}
extern "C" double fock_eval(Fock *g,const double *dm,double *out,unsigned size) {
    @autoreleasepool {
        try {return g->evaluate(dm,out,size);}
        catch(const std::exception &e) {message=e.what();return -1.;}
    }
}
extern "C" void fock_free(Fock *g) {
    @autoreleasepool {delete g;}
}
