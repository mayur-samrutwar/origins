// Unrestricted Hartree-Fock Coulomb and exchange, in the real AO basis.
// Each value is represented by a leading float and its rounded residual.
// The host finishes SCF in double precision before accepting an energy.
#include <metal_stdlib>
using namespace metal;

inline uint pairIndex(uint i, uint j) {
    uint hi = max(i,j);
    return (hi * (hi+1)) / 2 + min(i,j);
}
inline float2 plus2(float2 a, float2 b) {
    float s = a.x + b.x;
    float z = s - a.x;
    float r = ((a.x - (s - z)) + (b.x - z)) + (a.y + b.y);
    float t = s + r;
    return float2(t, r - (t - s));
}
inline float2 times2(float2 a, float2 b) {
    float p = a.x * b.x;
    return float2(p, fma(a.x,b.x,-p) + (a.x*b.y + a.y*b.x));
}
kernel void fock(device const float2 *integral [[buffer(0)]],
                 device const float2 *density [[buffer(1)]],
                 device float2 *potential [[buffer(2)]],
                 constant uint &n [[buffer(3)]],
                 uint ix [[thread_position_in_grid]]) {
    uint lane = ix % 32, dest = ix / 32, n2 = n*n;
    uint i = dest / n, j = dest % n;
    if (j>i) return;
    uint ij = pairIndex(i,j);
    float2 a = 0.f, b = 0.f;
    for (uint t=lane; t<n2; t+=32) {
        uint k = t / n, l = t % n;
        float2 coulomb = integral[pairIndex(ij,pairIndex(k,l))];
        float2 exchange = integral[pairIndex(pairIndex(i,k),pairIndex(j,l))];
        float2 da = density[t], db = density[t+n2];
        float2 v = times2(coulomb,plus2(da,db));
        a = plus2(a,plus2(v,-times2(exchange,da)));
        b = plus2(b,plus2(v,-times2(exchange,db)));
    }
    for (ushort k=16;k>0;k/=2) {
        a = plus2(a,simd_shuffle_down(a,k));
        b = plus2(b,simd_shuffle_down(b,k));
    }
    if (lane==0) {
        potential[dest] = a;
        potential[dest+n2] = b;
        if (i!=j) {
            potential[j*n+i] = a;
            potential[j*n+i+n2] = b;
        }
    }
}
