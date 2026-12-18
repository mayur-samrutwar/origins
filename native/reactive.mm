// Native Apple Silicon solver. The MPS layers and the descriptor derivatives
// execute on the GPU. Neighbor geometry, sums and time integration use fp64.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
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

constexpr unsigned Cached = 0x80000000u;
constexpr unsigned RadiusCount = 1u << 20;
struct Net {
    Block b;
    unsigned capacity = 0, rows = 0, scratch = 0, stride = 0, dim[4];
    MPSMatrix *x[4], *w[3];
    Buf bias[4], slope[3], last, e;
    MPSMatrixMultiplication *forward[3], *reverse[3];
};
struct Solver {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    Pipe feat, back, act, chain, read, inputs, outputs, lookup;
    Buf radiusGrad, radiusE, displacement, memoResult;
    vector<std::array<unsigned, 2>> isolated;
    unsigned tile;
    bool memo;

    Net nets[4]{};
    unsigned n, m;
    double box;
    Buf first, edges, owner, der;
    vector<Vec> ref;
    vector<vector<unsigned>> candidates;
    vector<unsigned> partner, original, which, multiplicity, offsets;
    unsigned used = 0;
    // Optional disconnected scattering trials in local Cartesian coordinates.
    // The default periodic solver has an empty group array and is unchanged.
    vector<unsigned> group;
    vector<double> groupE;
    // Periodic boxes are mutually isolated. Each contains a tagged subsystem.
    vector<unsigned> tagged;
    vector<double> taggedE;
    vector<Close> bathNear;
    vector<vector<unsigned>> boxes, targets;
    vector<unsigned> prototype, same;
    bool reuse = false;
    unsigned trials = 0;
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
                    size_t total, double L, unsigned block, bool cache)
        : tile(block), memo(cache && counts[2] > 0), m(members), box(L) {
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
        if (memo) {
            inputs = kernel(@"radialInputs");
            outputs = kernel(@"radialOutputs");
            lookup = kernel(@"radialLookup");
        }
        n = counts[0] + counts[1] + counts[2] + counts[3];
        require(n > 0 && n <= 1000000, "Atom count exceeds the native allocation guard");
        require(tile >= 1024 && tile <= 32768 && (tile & (tile - 1)) == 0,
                "Invalid matrix block height");
        const unsigned dims[4][4] = {
            {448, 256, 192, 160}, {448, 224, 192, 160}, {448, 192, 160, 128}, {448, 192, 160, 128}};
        const float *stop = p + total;
        for (unsigned t = 0; t < 4; t++) {
            Net &a = nets[t];
            unsigned size = counts[t];
            a.capacity = size;
            a.scratch = memo && t == 2 ? std::min(8192u, tile) : std::min(tile, size);
            a.stride = std::max(size, a.scratch);
            a.b = {unsigned(type.size()), a.scratch, m, 0};
            if (!size)
                continue;
            type.insert(type.end(), size, t);
            size = a.scratch;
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
                    a.e = alloc(size_t(a.stride) * m * 4);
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
        if (memo) {
            displacement = alloc(size_t(counts[2] / 2 + 1) * 16);
            memoResult = alloc(size_t(counts[2] / 2 + 1) * m * 16);
            buildTable(nets[2]);
        }
    }
    void reserveEdges(size_t size) {
        if (!cap || size > cap) {
            require(size * m < 80000000, "Too many neighbors");
            cap = unsigned(size + size / 4 + 64);
            edges = alloc(size_t(cap) * 16);
            owner = alloc(size_t(cap) * 4);
            der = alloc(size_t(cap) * 16 * m);
            partner.resize(cap);
        }
    }
    void trialsSetup(const unsigned *ids, unsigned count, const unsigned *core = nullptr) {
        require(count > 0 && count <= n && !trials && !rebuilds && (!memo || core),
                "Group trials once before evaluation. Radial cache requires periodic boxes");
        vector<vector<unsigned>> clusters(count);
        for (unsigned i = 0; i < n; i++) {
            require(ids[i] < count, "Invalid trial id");
            clusters[ids[i]].push_back(i);
        }
        size_t total = 0;
        for (const auto &set : clusters) {
            require(set.size() && set.size() <= 64, "Expected 1 to 64 atoms per trial");
            total += set.size() * (set.size() - 1);
        }
        reserveEdges(total);
        for (const auto &set : clusters)
            for (unsigned i : set)
                for (unsigned j : set)
                    if (j != i)
                        candidates[i].push_back(j);
        group.assign(ids, ids + n);
        groupE.resize(size_t(count) * m);
        if (core) {
            tagged.assign(core, core + n);
            taggedE.resize(size_t(count) * m);
            bathNear.resize(count);
            boxes = std::move(clusters);
            targets.resize(count);
            prototype.resize(count);
            std::map<vector<unsigned>, unsigned> firstTarget;
            for (unsigned t = 0; t < count; t++) {
                vector<unsigned> composition;
                for (unsigned i : boxes[t])
                    if (tagged[i]) {
                        targets[t].push_back(i);
                        composition.push_back(type[i]);
                    }
                prototype[t] = firstTarget.emplace(composition, t).first->second;
            }
        }
        trials = count;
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
        reserveEdges(size);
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
        if (always || ref.empty() || motion >= SKIN * SKIN / 4) {
            if (!trials) {
                rebuild(x);
            } else if (reuse) {
                ref.assign(x, x + n);
                rebuilds++;
                for (const auto &cell : boxes)
                    for (unsigned i : cell) {
                        auto &v = candidates[i];
                        v.clear();
                        for (unsigned j : cell)
                            if (i != j && norm2(delta(x[i], x[j], box)) < (R + SKIN) * (R + SKIN))
                                v.push_back(j);
                    }
            }
        }
        auto offset = (unsigned *)first.contents;
        auto src = (unsigned *)owner.contents;
        auto e = (Edge *)edges.contents;
        nedges = 0;
        close.clear();
        std::fill(bathNear.begin(), bathNear.end(), Close{-1, -1, R});
        minDist = R;
        for (unsigned i = 0; i < n; i++) {
            offset[i] = nedges;
            for (unsigned j : candidates[i]) {
                Vec d = trials && tagged.empty() ? minusv(x[j], x[i]) : delta(x[j], x[i], box);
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
                    if (!tagged.empty() && tagged[i] != tagged[j] && r < bathNear[group[i]].r)
                        bathNear[group[i]] =
                            tagged[i] ? Close{int(i), int(j), r} : Close{int(j), int(i), r};
                    minDist = std::min(minDist, r);
                    if (r < 2.5)
                        close.push_back({int(i), int(j), r});
                }
            }
        }
        offset[n] = nedges;
        // Reuse only an entire disconnected component with byte-identical
        // positions, species and neighbour ordering. Never approximate a match.
        if (reuse) {
            same.assign(n, n);
            for (unsigned t = 0; t < trials; t++) {
                unsigned p = prototype[t];
                if (p == t || bathNear[t].r < R || bathNear[p].r < R)
                    continue;
                const auto &v = targets[t], &u = targets[p];
                bool match = true;
                for (unsigned k = 0; k < v.size(); k++)
                    if (v[k] <= u[k] || std::memcmp(&x[v[k]], &x[u[k]], sizeof(Vec))) {
                        match = false;
                        break;
                    }
                if (match)
                    for (unsigned k = 0; k < v.size(); k++)
                        same[v[k]] = u[k];
            }
        }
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
        isolated.clear();
        auto memoEdges = memo ? (Edge *)displacement.contents : nullptr;
        std::copy(begin, begin + n + 1, offsets.begin());
        for (Net &a : nets)
            if (a.capacity) {
                unsigned low = a.b.first, rows = 0;
                for (unsigned i = low; i < low + a.capacity; i++) {
                    if (reuse && same[i] != n) {
                        which[i] = which[same[i]];
                        continue;
                    }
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
                        if (memo && dimer && type[i] == 2) {
                            Edge v = e[start];
                            double r2 = norm2({v.x, v.y, v.z});
                            // Leave a generous margin for the GPU length calculation.
                            if (r2 >= 1.04 * 1.04 && r2 <= 1.16 * 1.16) {
                                unsigned slot = unsigned(isolated.size());
                                memoEdges[slot] = v;
                                isolated.push_back({i, j});
                                which[i] = Cached | slot;
                                continue;
                            }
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
                a.rows = height;
            }
    }
    void resize(Net &a, unsigned size) {
        if (a.b.n == size)
            return;
        require(size <= a.scratch && size > 0, "Invalid tile");
        a.b.n = size;
        for (unsigned k = 0; k < 4; k++) {
            unsigned d = a.dim[k];
            a.x[k] = matrix(size, d, a.x[k].data);
            if (k < 3) {
                a.forward[k] = gemm(size, a.dim[k + 1], d, true);
                a.reverse[k] = gemm(size, d, a.dim[k + 1], false);
            }
        }
    }
    void dispatch(CB cmd, Pipe pipe, size_t count, std::initializer_list<Buf> buffers, const void *data,
                  size_t bytes) {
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
    }
    void network(CB cmd, Net &a, unsigned offset) {
        unsigned size = a.b.n, batch = m * size;
        for (int k = 0; k < 3; k++) {
            [a.forward[k] encodeToCommandBuffer:cmd
                                     leftMatrix:a.x[k]
                                    rightMatrix:a.w[k]
                                   resultMatrix:a.x[k + 1]];
            Shape s = {a.dim[k + 1], size};
            dispatch(cmd, act, batch * s.width, {a.x[k + 1].data, a.slope[k], a.bias[k]}, &s, sizeof(s));
        }
        unsigned last[4] = {a.dim[3], size, a.stride, offset};
        dispatch(cmd, read, 32 * batch, {a.x[3].data, a.slope[2], a.last, a.bias[3], a.e}, &last,
                 sizeof(last));
        for (int k = 2; k >= 0; k--) {
            [a.reverse[k] encodeToCommandBuffer:cmd
                                     leftMatrix:a.x[k + 1]
                                    rightMatrix:a.w[k]
                                   resultMatrix:a.x[k]];
            if (k)
                dispatch(cmd, chain, batch * a.dim[k], {a.x[k].data, a.slope[k - 1]}, nullptr, 0);
        }
    }
    void complete(CB cmd) {
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
            throw std::runtime_error(cmd.error.localizedDescription.UTF8String);
    }
    void buildTable(Net &a) {
        radiusGrad = alloc(size_t(RadiusCount) * m * 16 * 4);
        radiusE = alloc(size_t(RadiusCount) * m * 4);
        unsigned rows = a.b.n;
        for (unsigned base = 0; base < RadiusCount; base += rows) {
            @autoreleasepool {
                CB cmd = [queue commandBuffer];
                unsigned b[4] = {base, rows, m, a.stride};
                dispatch(cmd, inputs, 32 * rows, {a.x[0].data}, b, sizeof(b));
                network(cmd, a, 0);
                dispatch(cmd, outputs, 32 * rows * m, {a.x[0].data, a.e, radiusGrad, radiusE}, b,
                         sizeof(b));
                complete(cmd);
            }
        }
        const float *values = (float *)radiusE.contents;
        for (unsigned i = 0; i < RadiusCount * m; i++)
            require(std::isfinite(values[i]), "Invalid nitrogen cache");
    }
    void eval(const Vec *x, double *energy, Vec *force, double *timing, bool always) {
        geometry(x, always);
        pack();
        auto begin = (unsigned *)first.contents;
        CB cmd = [queue commandBuffer];
        // Only network rows are tiled. The periodic neighbor graph and the
        // force/energy accumulations span the entire gas at the same instant.
        for (Net &a : nets) {
            for (unsigned row = 0; row < a.rows; row += a.scratch) {
                unsigned size = std::min(a.scratch, a.rows - row);
                resize(a, size);
                unsigned low = a.b.first + row;
                Block b = {low, size, m, begin[low + size] - begin[low]};
                dispatch(cmd, feat, 32 * size, {first, edges, a.x[0].data}, &b, sizeof(b));
                network(cmd, a, row);
                dispatch(cmd, back, 32ull * m * b.edges, {first, edges, owner, a.x[0].data, der}, &b,
                         sizeof(b));
            }
        }
        if (!isolated.empty())
            dispatch(cmd, lookup, 32ull * m * isolated.size(),
                     {displacement, radiusGrad, radiusE, memoResult}, &m, sizeof(m));
        complete(cmd);
        const Edge *cache = memo ? (Edge *)memoResult.contents : nullptr;
        std::fill(energy, energy + m, 0.);
        std::fill(groupE.begin(), groupE.end(), 0.);
        std::fill(taggedE.begin(), taggedE.end(), 0.);
        std::fill(force, force + size_t(m) * n, Vec{0., 0., 0.});
        for (Net &a : nets)
            if (a.capacity) {
                auto e = (float *)a.e.contents;
                for (unsigned k = 0; k < m; k++)
                    for (unsigned j = 0; j < a.capacity; j++) {
                        unsigned id = which[a.b.first + j];
                        float val = (id & Cached) ? cache[(id ^ Cached) * m + k].type
                                                  : e[k * a.stride + id - a.b.first];
                        energy[k] += val * EV;
                        if (trials)
                            groupE[k * trials + group[a.b.first + j]] += val * EV;
                        if (!tagged.empty() && tagged[a.b.first + j])
                            taggedE[k * trials + group[a.b.first + j]] += val * EV;
                    }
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
        for (unsigned i = 0; i < isolated.size(); i++)
            for (unsigned k = 0; k < m; k++) {
                const Edge q = cache[i * m + k];
                Vec f = {q.x * (2 * EV), q.y * (2 * EV), q.z * (2 * EV)};
                force[k * n + isolated[i][0]] = f;
                force[k * n + isolated[i][1]] = {-f.x, -f.y, -f.z};
            }
        if (reuse)
            for (unsigned i = 0; i < n; i++)
                if (same[i] != n)
                    for (unsigned k = 0; k < m; k++)
                        force[k * n + i] = force[k * n + same[i]];
        timing[4] = isolated.size();
        timing[0] = cmd.GPUEndTime - cmd.GPUStartTime;
        timing[1] = nedges;
        timing[2] = rebuilds;
        timing[3] = minDist;
    }
};
static thread_local std::string why;
extern "C" const char *metal_error() { return why.c_str(); }
extern "C" Solver *metal_start_v2(const char *src, const unsigned *counts, unsigned m, const float *w,
                                  size_t size, double box, unsigned tile, int memo) {
    @autoreleasepool {
        try {
            return new Solver(src, counts, m, w, size, box, tile, memo);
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
extern "C" int metal_trials(Solver *s, const unsigned *ids, unsigned count) {
    @autoreleasepool {
        try {
            s->trialsSetup(ids, count);
            return 0;
        } catch (const std::exception &exc) {
            why = exc.what();
            return -1;
        }
    }
}
extern "C" void metal_trial_energy(Solver *s, double *dest) {
    std::copy(s->groupE.begin(), s->groupE.end(), dest);
}
extern "C" int metal_bath(Solver *s, const unsigned *ids, unsigned count, const unsigned *core) {
    @autoreleasepool {
        try {
            s->trialsSetup(ids, count, core);
            return 0;
        } catch (const std::exception &exc) {
            why = exc.what();
            return -1;
        }
    }
}
extern "C" void metal_bath_output(Solver *s, double *energy, Close *nearest) {
    std::copy(s->taggedE.begin(), s->taggedE.end(), energy);
    std::copy(s->bathNear.begin(), s->bathNear.end(), nearest);
}
extern "C" void metal_bath_reuse(Solver *s) {
    if (!s->tagged.empty())
        s->reuse = true;
}
