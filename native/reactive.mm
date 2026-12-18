// Native Apple Silicon solver. The MPS layers and the descriptor derivatives
// execute on the GPU. Neighbor geometry, sums and time integration use fp64.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <vector>
#include <array>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <cstring>
using std::vector;
using Buf = id<MTLBuffer>;
using Pipe = id<MTLComputePipelineState>;
using CB = id<MTLCommandBuffer>;
constexpr double EV = 27.211386245988;
constexpr double R = 5.2, SKIN = 1.6;
struct Vec {
    double x, y, z;
};
struct Edge {
    float x, y, z, type;
};
struct Close {
    int i, j;
    double r;
};
struct Block {
    unsigned first, n, m, edges;
};
struct Shape {
    unsigned width, n;
};
static inline double norm2(Vec v) { return v.x * v.x + v.y * v.y + v.z * v.z; }
static inline Vec minusv(Vec a, Vec b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline Vec delta(Vec a, Vec b, double L) {
    Vec t = minusv(a, b);
    return {t.x - L * nearbyint(t.x / L), t.y - L * nearbyint(t.y / L), t.z - L * nearbyint(t.z / L)};
}
static void require(bool v, const char *msg) {
    if (!v)
        throw std::runtime_error(msg);
}

struct Net {
    Block b;
    unsigned capacity = 0, dim[4];
    MPSMatrix *x[4], *w[3];
    Buf bias[4], slope[3], last, e;
    MPSMatrixMultiplication *forward[3], *reverse[3];
};
struct Solver {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    Pipe feat, back, act, chain, read;
    Net nets[4]{};
    unsigned n, m;
    double box;
    Buf first, edges, owner, der;
    vector<Vec> ref;
    vector<vector<unsigned>> candidates;
    vector<unsigned> partner, original, which, multiplicity, offsets;
    unsigned used = 0;
    bool compress = true;
    vector<Close> close;
    vector<unsigned> type;
    unsigned cap = 0, nedges = 0, rebuilds = 0;
    double minDist = 0;
    Buf alloc(size_t bytes) {
        require(bytes <= dev.maxBufferLength, "Metal buffer too large");
        Buf buf = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        require(buf != nil, "Metal allocation failed");
        return buf;
    }
    Buf upload(const float *&p, size_t count) {
        Buf b = alloc(count * 4);
        memcpy(b.contents, p, count * 4);
        p += count;
        return b;
    }
    MPSMatrix *matrix(unsigned rows, unsigned cols, Buf b) {
        auto d = [MPSMatrixDescriptor matrixDescriptorWithRows:rows
                                                       columns:cols
                                                      matrices:m
                                                      rowBytes:cols * 4
                                                   matrixBytes:size_t(rows) * cols * 4
                                                      dataType:MPSDataTypeFloat32];
        return [[MPSMatrix alloc] initWithBuffer:b descriptor:d];
    }
    MPSMatrixMultiplication *gemm(unsigned rows, unsigned cols, unsigned k, bool transpose) {
        auto op = [[MPSMatrixMultiplication alloc] initWithDevice:dev
                                                    transposeLeft:NO
                                                   transposeRight:transpose
                                                       resultRows:rows
                                                    resultColumns:cols
                                                  interiorColumns:k
                                                            alpha:1.0
                                                             beta:0.0];
        op.batchSize = m;
        return op;
    }
    explicit Solver(const char *source, const unsigned *counts, unsigned members, const float *p,
                    size_t total, double L)
        : m(members), box(L) {
        require(L > 3 * (R + SKIN) && m >= 1 && m <= 8, "Unsupported cell length or ensemble size");
        dev = MTLCreateSystemDefaultDevice();
        require(dev != nil, "No Metal device. Run on a Mac with GPU access.");
        require(MPSSupportsMTLDevice(dev), "Metal Performance Shaders unavailable");
        queue = [dev newCommandQueue];
        NSError *err = nil;
        auto options = [MTLCompileOptions new];
        options.fastMathEnabled = NO;
        auto library = [dev newLibraryWithSource:[NSString stringWithUTF8String:source]
                                         options:options
                                           error:&err];
        if (!library)
            throw std::runtime_error(err.localizedDescription.UTF8String);
        auto kernel = [&](NSString *name) {
            NSError *why = nil;
            auto t = [dev newComputePipelineStateWithFunction:[library newFunctionWithName:name]
                                                        error:&why];
            if (!t)
                throw std::runtime_error(why.localizedDescription.UTF8String);
            require(t.threadExecutionWidth == 32, "Kernel requires 32-wide SIMD groups");
            return t;
        };
        feat = kernel(@"features");
        back = kernel(@"reverseEdges");
        act = kernel(@"activate");
        chain = kernel(@"chain");
        read = kernel(@"readout");
        n = counts[0] + counts[1] + counts[2] + counts[3];
        require(n > 0 && n <= 120000 && n * m <= 760000,
                "Atom count exceeds the native allocation guard");
        const unsigned dims[4][4] = {
            {448, 256, 192, 160}, {448, 224, 192, 160}, {448, 192, 160, 128}, {448, 192, 160, 128}};
        const float *stop = p + total;
        for (unsigned t = 0; t < 4; t++) {
            Net &a = nets[t];
            unsigned size = counts[t];
            a.capacity = size;
            a.b = {unsigned(type.size()), size, m, 0};
            if (!size)
                continue;
            type.insert(type.end(), size, t);
            std::copy(dims[t], dims[t] + 4, a.dim);
            for (int k = 0; k < 4; k++) {
                unsigned d = a.dim[k], next = k == 3 ? 1 : a.dim[k + 1];
                size_t num = size_t(size) * m * d;
                a.x[k] = matrix(size, d, alloc(num * 4));
                require(size_t(stop - p) >= size_t(m) * next * (d + 1), "Truncated model data");
                Buf par = upload(p, size_t(m) * next * d);
                a.bias[k] = upload(p, m * next);
                if (k < 3) {
                    a.w[k] = matrix(next, d, par);
                    a.slope[k] = alloc(size_t(size) * m * next * 4);
                    a.forward[k] = gemm(size, next, d, true);
                    a.reverse[k] = gemm(size, d, next, false);
                } else {
                    a.last = par;
                    a.e = alloc(size_t(size) * m * 4);
                }
            }
        }
        require(p == stop, "Unexpected trailing model data");
        first = alloc((n + 1) * 4);
        candidates.resize(n);
        original.resize(n);
        which.resize(n);
        multiplicity.resize(n);
        offsets.resize(n + 1);
    }
    // Rebuild before any missed pair can enter the 5.2 A interaction range.
    void rebuild(const Vec *x) {
        ++rebuilds;
        ref.assign(x, x + n);
        int nc = std::min(96, int(box / (R + SKIN)));
        vector<int> head(nc * nc * nc, -1), next(n);
        auto cell = [&](double v) {
            double z = v / box;
            return std::min(nc - 1, int(nc * (z - std::floor(z))));
        };
        auto idx = [&](int i, int j, int k) {
            return ((i + nc) % nc * nc + (j + nc) % nc) * nc + (k + nc) % nc;
        };
        size_t size = 0;
        for (unsigned i = 0; i < n; i++)
            candidates[i].clear();
        for (unsigned i = 0; i < n; i++) {
            int a = cell(x[i].x), b = cell(x[i].y), c = cell(x[i].z);
            for (int u = -1; u < 2; u++)
                for (int v = -1; v < 2; v++)
                    for (int w = -1; w < 2; w++) {
                        for (int j = head[idx(a + u, b + v, c + w)]; j >= 0; j = next[j]) {
                            if (norm2(delta(x[i], x[j], box)) < (R + SKIN) * (R + SKIN)) {
                                candidates[i].push_back(j);
                                candidates[j].push_back(i);
                                size += 2;
                            }
                        }
                    }
            int slot = idx(a, b, c);
            next[i] = head[slot];
            head[slot] = i;
        }
        if (!cap || size > cap) {
            require(size * m < 80000000, "Too many neighbors");
            cap = unsigned(size + size / 4 + 64);
            edges = alloc(size_t(cap) * 16);
            owner = alloc(size_t(cap) * 4);
            der = alloc(size_t(cap) * 16 * m);
            partner.resize(cap);
        }
        for (auto &v : candidates)
            std::sort(v.begin(), v.end());
    }
    void geometry(const Vec *x, bool always) {
        double motion = 0;
        for (unsigned i = 0; i < n; i++) {
            require(std::isfinite(norm2(x[i])), "Nonfinite position");
            if (!ref.empty())
                motion = std::max(motion, norm2(minusv(x[i], ref[i])));
        }
        if (always || ref.empty() || motion >= SKIN * SKIN / 4)
            rebuild(x);
        auto offset = (unsigned *)first.contents;
        auto src = (unsigned *)owner.contents;
        auto e = (Edge *)edges.contents;
        nedges = 0;
        close.clear();
        minDist = R;
        for (unsigned i = 0; i < n; i++) {
            offset[i] = nedges;
            for (unsigned j : candidates[i]) {
                Vec d = delta(x[j], x[i], box);
                double rr = norm2(d);
                if (rr >= R * R)
                    continue;
                require(rr > .04, "Overlapping atoms");
                auto k = nedges++;
                e[k] = {float(d.x), float(d.y), float(d.z), float(type[j])};
                src[k] = i;
                partner[k] = j;
                if (i < j) {
                    const double r = std::sqrt(rr);
                    minDist = std::min(minDist, r);
                    if (r < 2.5)
                        close.push_back({int(i), int(j), r});
                }
            }
        }
        offset[n] = nedges;
    }
    // An isolated homonuclear pair has two identical radial environments.
    // Evaluate one row, then include its energy and both force contributions
    // twice. Recheck the full 5.2 A neighborhood every step. No distance bins,
    // interpolation, or assumptions about which molecules stay intact.
    void pack() {
        auto begin = (unsigned *)first.contents;
        auto src = (unsigned *)owner.contents;
        auto e = (Edge *)edges.contents;
        used = 0;
        std::copy(begin, begin + n + 1, offsets.begin());
        for (Net &a : nets)
            if (a.capacity) {
                unsigned low = a.b.first, rows = 0;
                for (unsigned i = low; i < low + a.capacity; i++) {
                    unsigned start = offsets[i], stop = offsets[i + 1];
                    bool dimer = false;
                    if (compress && start + 1 == stop) {
                        unsigned j = partner[start];
                        // Geometry contains both directions. The earlier slot may
                        // already have been overwritten during compaction.
                        dimer = type[j] == type[i] && offsets[j] + 1 == offsets[j + 1];
                        if (dimer && j < i) {
                            which[i] = which[j];
                            continue;
                        }
                    }
                    unsigned dest = low + rows++;
                    which[i] = dest;
                    original[dest] = i;
                    multiplicity[dest] = dimer ? 2 : 1;
                    begin[dest] = used;
                    for (unsigned k = start; k < stop; k++, used++) {
                        src[used] = dest;
                        if (used != k) {
                            e[used] = e[k];
                            partner[used] = partner[k];
                        }
                    }
                }
                // Pad matrix heights for reuse as molecules enter and leave range.
                unsigned height = std::min(a.capacity, ((rows + 127) / 128) * 128);
                for (unsigned i = rows; i <= height; i++)
                    begin[low + i] = used;
                if (a.b.n != height) {
                    a.b.n = height;
                    for (unsigned k = 0; k < 4; k++) {
                        unsigned d = a.dim[k];
                        a.x[k] = matrix(height, d, a.x[k].data);
                        if (k < 3) {
                            a.forward[k] = gemm(height, a.dim[k + 1], d, true);
                            a.reverse[k] = gemm(height, d, a.dim[k + 1], false);
                        }
                    }
                }
            }
    }
    void eval(const Vec *x, double *energy, Vec *force, double *timing, bool always) {
        geometry(x, always);
        pack();
        auto begin = (unsigned *)first.contents;
        CB cmd = [queue commandBuffer];
        auto dispatch = [&](Pipe pipe, size_t count, std::initializer_list<Buf> buffers,
                            const void *data, size_t bytes) {
            if (!count)
                return;
            auto enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pipe];
            unsigned index = 0;
            for (Buf b : buffers) {
                [enc setBuffer:b offset:0 atIndex:index];
                index++;
            }
            if (bytes)
                [enc setBytes:data length:bytes atIndex:index];
            [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
        };
        for (Net &a : nets) {
            unsigned size = a.b.n;
            if (!size)
                continue;
            unsigned batch = m * size;
            a.b.edges = begin[a.b.first + size] - begin[a.b.first];
            dispatch(feat, 32 * size, {first, edges, a.x[0].data}, &a.b, sizeof(Block));
            for (int k = 0; k < 3; k++) {
                [a.forward[k] encodeToCommandBuffer:cmd
                                         leftMatrix:a.x[k]
                                        rightMatrix:a.w[k]
                                       resultMatrix:a.x[k + 1]];
                Shape s = {a.dim[k + 1], size};
                dispatch(act, batch * s.width, {a.x[k + 1].data, a.slope[k], a.bias[k]}, &s, sizeof(s));
            }
            Shape last = {a.dim[3], size};
            dispatch(read, 32 * batch, {a.x[3].data, a.slope[2], a.last, a.bias[3], a.e}, &last,
                     sizeof(last));
            for (int k = 2; k >= 0; k--) {
                [a.reverse[k] encodeToCommandBuffer:cmd
                                         leftMatrix:a.x[k + 1]
                                        rightMatrix:a.w[k]
                                       resultMatrix:a.x[k]];
                if (k)
                    dispatch(chain, batch * a.dim[k], {a.x[k].data, a.slope[k - 1]}, nullptr, 0);
            }
            dispatch(back, 32 * m * a.b.edges, {first, edges, owner, a.x[0].data, der}, &a.b,
                     sizeof(Block));
        }
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
            throw std::runtime_error(cmd.error.localizedDescription.UTF8String);
        std::fill(energy, energy + m, 0.);
        std::fill(force, force + size_t(m) * n, Vec{0., 0., 0.});
        for (Net &a : nets)
            if (a.b.n) {
                auto e = (float *)a.e.contents;
                for (unsigned k = 0; k < m; k++)
                    for (unsigned j = 0; j < a.capacity; j++)
                        energy[k] += e[k * a.b.n + which[a.b.first + j] - a.b.first] * EV;
            }
        auto d = (Edge *)der.contents;
        auto src = (unsigned *)owner.contents;
        for (unsigned i = 0; i < used; i++)
            for (unsigned k = 0; k < m; k++) {
                Edge q = d[i * m + k];
                Vec &a = force[n * k + original[src[i]]], &b = force[n * k + partner[i]];
                const double factor = EV * multiplicity[src[i]];
                a.x += q.x * factor;
                a.y += q.y * factor;
                a.z += q.z * factor;
                b.x -= q.x * factor;
                b.y -= q.y * factor;
                b.z -= q.z * factor;
            }
        timing[0] = cmd.GPUEndTime - cmd.GPUStartTime;
        timing[1] = nedges;
        timing[2] = rebuilds;
        timing[3] = minDist;
    }
};
static thread_local std::string why;
extern "C" const char *metal_error() { return why.c_str(); }
extern "C" Solver *metal_start(const char *src, const unsigned *counts, unsigned m, const float *w,
                               size_t size, double box) {
    @autoreleasepool {
        try {
            return new Solver(src, counts, m, w, size, box);
        } catch (const std::exception &e) {
            why = e.what();
            return nullptr;
        }
    }
}
extern "C" void metal_compress(Solver *s, int on) { s->compress = on; }
extern "C" const char *metal_device(Solver *s) {
    static thread_local std::string name;
    name = s->dev.name.UTF8String;
    return name.c_str();
}
extern "C" int metal_evaluate(Solver *s, const Vec *x, double *e, Vec *f, double *timing, int always) {
    @autoreleasepool {
        try {
            s->eval(x, e, f, timing, always);
            return int(s->close.size());
        } catch (const std::exception &exc) {
            why = exc.what();
            return -1;
        }
    }
}
extern "C" void metal_contacts(Solver *s, Close *dest) {
    if (s->close.size())
        memcpy(dest, s->close.data(), s->close.size() * sizeof(Close));
}
extern "C" void metal_destroy(Solver *s) {
    @autoreleasepool {
        delete s;
    }
}
