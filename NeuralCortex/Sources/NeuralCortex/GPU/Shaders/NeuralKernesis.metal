// NeuralKernesis.metal — NeuralCortex
// Fused/quantised GPU kernels. Metal 3.0, AMD FirePro D700 (GCN 1.0).
#include <metal_stdlib>
using namespace metal;

constant float NEG_INF_K = -1e9f;

inline float h2f(ushort h) {
    uint s = (uint(h) & 0x8000u) << 16u;
    uint e = (uint(h) & 0x7C00u) >> 10u;
    uint m = uint(h) & 0x03FFu;
    if (e == 0u)  return as_type<float>(s | (m == 0u ? 0u : ((m<<13u) | ((127u-15u)<<23u))));
    if (e == 31u) return as_type<float>(s | 0x7F800000u | (m<<13u));
    return as_type<float>(s | ((e+112u)<<23u) | (m<<13u));
}

kernel void matVecQ4(
    device const uchar*  W    [[ buffer(0) ]],
    device const float*  x    [[ buffer(1) ]],
    device       float*  y    [[ buffer(2) ]],
    constant     uint2&  dims [[ buffer(3) ]],
    uint row [[ thread_position_in_grid ]])
{
    if (row >= dims.x) return;
    const uint cols = dims.y, bpb = 18u, nb = cols / 32u;
    const uint rowStart = row * nb * bpb;
    float acc = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        uint off = rowStart + b*bpb;
        float sc = h2f((ushort(W[off+1])<<8u)|ushort(W[off]));
        for (uint i = 0; i < 16u; ++i) {
            uchar byte = W[off+2+i];
            acc += float(int(byte & 0x0Fu)-8) * sc * x[b*32+i*2];
            acc += float(int(byte >> 4u)  -8) * sc * x[b*32+i*2+1];
        }
    }
    y[row] = acc;
}

kernel void matVecQ8(
    device const uchar*  W    [[ buffer(0) ]],
    device const float*  x    [[ buffer(1) ]],
    device       float*  y    [[ buffer(2) ]],
    constant     uint2&  dims [[ buffer(3) ]],
    uint row [[ thread_position_in_grid ]])
{
    if (row >= dims.x) return;
    const uint cols = dims.y, bpb = 34u, nb = cols / 32u;
    const uint rowStart = row * nb * bpb;
    float acc = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        uint off = rowStart + b*bpb;
        float sc = h2f((ushort(W[off+1])<<8u)|ushort(W[off]));
        for (uint i = 0; i < 32u; ++i)
            acc += float(as_type<char>(W[off+2+i])) * sc * x[b*32+i];
    }
    y[row] = acc;
}

kernel void flashAttention(
    device const float*  Q   [[ buffer(0) ]],
    device const float*  K   [[ buffer(1) ]],
    device const float*  V   [[ buffer(2) ]],
    device       float*  O   [[ buffer(3) ]],
    constant     uint4&  cfg [[ buffer(4) ]],
    uint qIdx [[ thread_position_in_grid ]])
{
    if (qIdx >= cfg.x) return;
    const uint kvLen = cfg.y, hd = cfg.z;
    const float scale = rsqrt(float(hd));
    float m_i = NEG_INF_K, l_i = 0.0f;
    float acc[128];
    for (uint d = 0; d < hd && d < 128u; ++d) acc[d] = 0.0f;
    float qRow[128];
    for (uint d = 0; d < hd && d < 128u; ++d) qRow[d] = Q[qIdx*hd+d];
    for (uint kp = 0; kp <= min(qIdx, kvLen-1); ++kp) {
        float dot = 0.0f;
        for (uint d = 0; d < hd && d < 128u; ++d) dot += qRow[d] * K[kp*hd+d];
        dot *= scale;
        float m_new   = max(m_i, dot);
        float exp_old = exp(m_i - m_new), exp_dot = exp(dot - m_new);
        for (uint d = 0; d < hd && d < 128u; ++d) acc[d] *= exp_old;
        l_i = l_i*exp_old + exp_dot; m_i = m_new;
        for (uint d = 0; d < hd && d < 128u; ++d) acc[d] += exp_dot * V[kp*hd+d];
    }
    float inv = (l_i > 0.0f) ? 1.0f/l_i : 0.0f;
    for (uint d = 0; d < hd && d < 128u; ++d) O[qIdx*hd+d] = acc[d]*inv;
}

kernel void gqaExpandKV(
    device const float*  src [[ buffer(0) ]],
    device       float*  dst [[ buffer(1) ]],
    constant     uint4&  cfg [[ buffer(2) ]],
    uint3 gid [[ thread_position_in_grid ]])
{
    uint pos = gid.z, qH = gid.y, d = gid.x;
    if (pos >= cfg.x || qH >= cfg.y || d >= cfg.w) return;
    uint kvH = qH / (cfg.y / cfg.z);
    dst[pos*cfg.y*cfg.w + qH*cfg.w + d] = src[pos*cfg.z*cfg.w + kvH*cfg.w + d];
}

kernel void fusedResidualRMSNorm(
    device       float*  x      [[ buffer(0) ]],
    device const float*  delta  [[ buffer(1) ]],
    device const float*  weight [[ buffer(2) ]],
    device       float*  normed [[ buffer(3) ]],
    constant     uint&   dim    [[ buffer(4) ]],
    constant     float&  eps    [[ buffer(5) ]],
    uint row [[ thread_position_in_grid ]])
{
    uint base = row * dim;
    float ssq = 0.0f;
    for (uint i = 0; i < dim; ++i) { x[base+i] += delta[base+i]; ssq += x[base+i]*x[base+i]; }
    float inv = rsqrt(ssq/float(dim) + eps);
    for (uint i = 0; i < dim; ++i) normed[base+i] = x[base+i] * inv * weight[i];
}

kernel void buildCausalMask(
    device       float*  mask [[ buffer(0) ]],
    constant     uint4&  cfg  [[ buffer(1) ]],
    uint2 gid [[ thread_position_in_grid ]])
{
    uint qPos = gid.y, kPos = gid.x;
    if (qPos >= cfg.x || kPos >= cfg.y) return;
    mask[qPos*cfg.y + kPos] = (kPos <= qPos + cfg.z) ? 0.0f : NEG_INF_K;
}
