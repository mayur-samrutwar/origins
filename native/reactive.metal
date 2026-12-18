#include <metal_stdlib>
using namespace metal;
// ANI-1xnr descriptors, in NeuroChem HCNO order. A SIMD group covers one
// 32-entry radial block or one 8x4 angular block. Positions are in angstrom.
struct Block {
    uint first, n, m, edges;
};
constant float angles[4] = {.39269908f, 1.1780972f, 1.9634954f, 2.7488936f};
inline uint pairType(uint j, uint k) {
    uint lo = min(j, k);
    return (lo * (7 - lo)) / 2 + max(j, k);
}
inline float cutoff(float r, float rc) { return 0.5f + 0.5f * cos(M_PI_F * r / rc); }
inline float dc(float r, float rc) { return -(0.5f * M_PI_F / rc) * sin(M_PI_F * r / rc); }
inline float square(float x) { return x * x; }
inline float angle(float3 u, float3 v) { return acos(.95f * clamp(dot(u, v), -1.f, 1.f)); }

kernel void features(device const uint *begin [[buffer(0)]], device const float4 *edge [[buffer(1)]],
                     device float *a [[buffer(2)]], constant Block &b [[buffer(3)]],
                     uint index [[thread_position_in_grid]]) {
    uint lane = index % 32, i = index / 32, center = b.first + i;
    float values[14];
    for (uint j = 0; j < 14; j++)
        values[j] = 0;
    float radialShift = .5f + .146875f * lane;
    float angularShift = .5f + .375f * (lane / 4);
    float theta = angles[lane % 4];
    uint end = begin[center + 1];
    for (uint j = begin[center]; j < end; j++) {
        float4 e = edge[j];
        float r = length(e.xyz);
        uint tj = uint(e.w);
        if (r < 5.2f)
            values[tj] += .25f * exp(-65.7f * square(r - radialShift)) * cutoff(r, 5.2f);
        if (r >= 3.5f)
            continue;
        for (uint k = j + 1; k < end; k++) {
            float4 h = edge[k];
            float s = length(h.xyz);
            if (s >= 3.5f)
                continue;
            float diff = angle(e.xyz / r, h.xyz / s) - theta;
            float radius = .5f * (r + s) - angularShift;
            float z = .5f * (1.f + cos(diff));
            values[4 + pairType(tj, uint(h.w))] +=
                2.f * pow(z, 14.1f) * exp(-10.1f * radius * radius) * cutoff(r, 3.5f) * cutoff(s, 3.5f);
        }
    }
    for (uint member = 0; member < b.m; member++) {
        uint offset = (member * b.n + i) * 448 + lane;
        for (uint j = 0; j < 14; j++)
            a[offset + 32 * j] = values[j];
    }
}

// The derivatives are with respect to directed displacements r_j - r_i.
// The host applies each contribution with opposite signs to its two atoms.
kernel void reverseEdges(device const uint *begin [[buffer(0)]], device const float4 *edge [[buffer(1)]],
                         device const uint *owner [[buffer(2)]], device const float *grad [[buffer(3)]],
                         device float4 *out [[buffer(4)]], constant Block &b [[buffer(5)]],
                         uint index [[thread_position_in_grid]]) {
    uint lane = index % 32;
    uint j = begin[b.first] + (index / 32) / b.m, member = (index / 32) % b.m;
    uint i = owner[j];
    device const float *g = grad + (member * b.n + i - b.first) * 448 + lane;
    float4 e = edge[j];
    uint tj = uint(e.w);
    float r = length(e.xyz);
    float3 u = e.xyz / r;
    float dr = r - (.5f + .146875f * lane);
    float3 result =
        u * (g[tj * 32] * .25f * exp(-65.7f * dr * dr) * (dc(r, 5.2f) - 131.4f * dr * cutoff(r, 5.2f)));
    if (r < 3.5f) {
        float fc = cutoff(r, 3.5f), dfc = dc(r, 3.5f);
        for (uint k = begin[i]; k < begin[i + 1]; k++) {
            if (k == j)
                continue;
            float4 h = edge[k];
            float s = length(h.xyz);
            if (s >= 3.5f)
                continue;
            float3 v = h.xyz / s;
            float c = clamp(dot(u, v), -1.f, 1.f);
            float diff = angle(u, v) - angles[lane % 4];
            float x = .5f * (r + s) - (.5f + .375f * (lane / 4));
            float z = .5f * (1.f + cos(diff));
            float scale = g[32 * (4 + pairType(tj, uint(h.w)))] * exp(-10.1f * x * x) * cutoff(s, 3.5f) *
                          pow(z, 13.1f);
            float3 dtheta = (-.95f / (r * sqrt(1.f - square(.95f * c)))) * (v - c * u);
            result +=
                scale * (u * (2.f * z * (dfc - 10.1f * x * fc)) - dtheta * (14.1f * fc * sin(diff)));
        }
    }
    float3 total = simd_sum(result);
    if (lane == 0)
        out[j * b.m + member] = float4(total, 0.f);
}

struct Shape {
    uint width, n;
};
kernel void activate(device float *x [[buffer(0)]], device float *slope [[buffer(1)]],
                     device const float *bias [[buffer(2)]], constant Shape &shape [[buffer(3)]],
                     uint index [[thread_position_in_grid]]) {
    uint row = index / shape.width;
    float v = x[index] + bias[(row / shape.n) * shape.width + index % shape.width];
    float d = exp(10.f * min(v, 0.f));
    x[index] = v >= 0.f ? v : .1f * (d - 1.f);
    slope[index] = d;
}
kernel void chain(device float *x [[buffer(0)]], device const float *slope [[buffer(1)]],
                  uint index [[thread_position_in_grid]]) {
    x[index] *= slope[index];
}
struct ReadShape {
    uint width, n, stride, offset;
};
kernel void readout(device float *x [[buffer(0)]], device const float *slope [[buffer(1)]],
                    device const float *weights [[buffer(2)]], device const float *bias [[buffer(3)]],
                    device float *e [[buffer(4)]], constant ReadShape &shape [[buffer(5)]],
                    uint index [[thread_position_in_grid]]) {
    uint row = index / 32, lane = index % 32, net = row / shape.n;
    float val = 0;
    for (uint col = lane; col < shape.width; col += 32) {
        uint idx = row * shape.width + col;
        float w = weights[net * shape.width + col];
        val += x[idx] * w;
        x[idx] = slope[idx] * w;
    }
    float total = simd_sum(val);
    if (lane == 0)
        e[net * shape.stride + shape.offset + row % shape.n] = total + bias[net];
}

inline float radial(float r, float shift) {
    return .25f * exp(-65.7f * square(r - shift)) * cutoff(r, 5.2f);
}
inline float radialDerivative(float r, float dr, float grad) {
    return grad * .25f * exp(-65.7f * dr * dr) * (dc(r, 5.2f) - 131.4f * dr * cutoff(r, 5.2f));
}
// Reuse exactly the same radial features and derivatives for an isolated N-N
// environment. The table key is the full binary32 bit pattern of length(e.xyz).
// The band includes every binary32 radius in [1.0390625, 1.1640625).
constant uint firstRadius = 0x3f850000u;
constant uint radiusCount = 1u << 20;
struct Band { uint base, n, m, stride; };
kernel void radialInputs(device float *x [[buffer(0)]], constant Band &b [[buffer(1)]],
                         uint index [[thread_position_in_grid]]) {
    uint lane = index % 32, i = index / 32;
    float r = as_type<float>(firstRadius + b.base + i);
    float v = radial(r, .5f + .146875f * lane);
    for (uint k = 0; k < b.m; k++) {
        uint at = (k * b.n + i) * 448 + lane;
        for (uint j = 0; j < 14; j++)
            x[at + 32 * j] = j == 2 ? v : 0.f;
    }
}
kernel void radialOutputs(device const float *grad [[buffer(0)]],
                          device const float *energy [[buffer(1)]],
                          device float *deriv [[buffer(2)]], device float *potential [[buffer(3)]],
                          constant Band &b [[buffer(4)]], uint index [[thread_position_in_grid]]) {
    uint lane = index % 32, row = index / 32, k = row / b.n, i = row % b.n;
    uint slot = (b.base + i) * b.m + k;
    float r = as_type<float>(firstRadius + b.base + i);
    float g = radialDerivative(r, r - (.5f + .146875f * lane), grad[row * 448 + 64 + lane]);
    // For lane >= 16 the exponent is below -186 throughout the band.
    // Verify zero at construction and fail closed on any discrepancy.
    if (lane < 16)
        deriv[slot * 16 + lane] = g;
    bool failed = simd_any((lane >= 16 && g != 0.f) || !isfinite(g));
    if (!lane)
        potential[slot] = failed ? NAN : energy[k * b.stride + i];
}
kernel void radialLookup(device const float4 *displacement [[buffer(0)]],
                         device const float *deriv [[buffer(1)]],
                         device const float *potential [[buffer(2)]],
                         device float4 *out [[buffer(3)]], constant uint &m [[buffer(4)]],
                         uint index [[thread_position_in_grid]]) {
    uint lane = index % 32, row = index / 32;
    float3 v = displacement[row / m].xyz;
    float r = length(v);
    uint key = as_type<uint>(r) - firstRadius;
    if (key >= radiusCount) {
        if (!lane) out[row] = float4(NAN);
        return;
    }
    uint slot = key * m + row % m;
    float g = lane < 16 ? deriv[slot * 16 + lane] : 0.f;
    float3 total = simd_sum((v / r) * g);
    if (!lane)
        out[row] = float4(total, potential[slot]);
}
