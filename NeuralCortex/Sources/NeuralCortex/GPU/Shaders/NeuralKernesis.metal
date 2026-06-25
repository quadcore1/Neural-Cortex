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

// ── Q4_K MatVec ───────────────────────────────────────────────────────────────
// Real k-quant superblock format: 256 elements per block.
// block_q4_K layout: d:f16(2B) dmin:f16(2B) scales[12B] qs[128B] = 144B total.
// Each superblock has 8 independent 6-bit-packed (scale,min) sub-block pairs —
// NOT a single global scale. Mirrors ggml's get_scale_min_k4() exactly.
kernel void matVecQ4K(
    device const uchar*  W    [[ buffer(0) ]],
    device const float*  x    [[ buffer(1) ]],
    device       float*  y    [[ buffer(2) ]],
    constant     uint2&  dims [[ buffer(3) ]],   // (rows, cols)
    uint row [[ thread_position_in_grid ]])
{
    if (row >= dims.x) return;
    const uint cols = dims.y;
    const uint QK_K = 256u;
    const uint blockBytes = 144u;
    const uint nb = cols / QK_K;
    const uint rowStart = row * nb * blockBytes;

    float acc = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        uint off    = rowStart + b * blockBytes;
        float d     = h2f((ushort(W[off+1])<<8u) | ushort(W[off]));
        float dmin  = h2f((ushort(W[off+3])<<8u) | ushort(W[off+2]));
        uint scOff  = off + 4u;     // 12 bytes of packed 6-bit scale/min pairs
        uint qsOff  = off + 16u;    // 128 bytes of 4-bit nibbles
        uint xBase  = b * QK_K;

        uint qOff = 0u, isIdx = 0u;
        for (uint j = 0; j < QK_K; j += 64u) {
            uchar sc1, m1, sc2, m2;
            // get_scale_min_k4(isIdx, scales)
            {
                uint jj = isIdx;
                if (jj < 4u) {
                    sc1 = W[scOff+jj]      & 0x3Fu;
                    m1  = W[scOff+jj+4u]   & 0x3Fu;
                } else {
                    sc1 = (W[scOff+jj+4u] & 0x0Fu) | ((W[scOff+jj-4u] >> 6u) << 4u);
                    m1  = (W[scOff+jj+4u] >> 4u)   | ((W[scOff+jj]    >> 6u) << 4u);
                }
            }
            // get_scale_min_k4(isIdx+1, scales)
            {
                uint jj = isIdx + 1u;
                if (jj < 4u) {
                    sc2 = W[scOff+jj]      & 0x3Fu;
                    m2  = W[scOff+jj+4u]   & 0x3Fu;
                } else {
                    sc2 = (W[scOff+jj+4u] & 0x0Fu) | ((W[scOff+jj-4u] >> 6u) << 4u);
                    m2  = (W[scOff+jj+4u] >> 4u)   | ((W[scOff+jj]    >> 6u) << 4u);
                }
            }
            float d1 = d * float(sc1), mm1 = dmin * float(m1);
            float d2 = d * float(sc2), mm2 = dmin * float(m2);

            for (uint l = 0; l < 32u; ++l) {
                uchar byte = W[qsOff + qOff + l];
                float v1 = d1 * float(byte & 0x0Fu) - mm1;
                float v2 = d2 * float(byte >> 4u)   - mm2;
                acc += v1 * x[xBase + j + l];
                acc += v2 * x[xBase + j + 32u + l];
            }
            qOff += 32u; isIdx += 2u;
        }
    }
    y[row] = acc;
}

// ── Q6_K MatVec ───────────────────────────────────────────────────────────────
// block_q6_K layout: ql[128B] qh[64B] scales[16B,int8] d:f16(2B) = 210B / 256 elem.
// Used by k-quant mixes (e.g. Q4_K_M) for select tensors — commonly the
// output/lm_head projection — for slightly higher precision than Q4_K.
kernel void matVecQ6K(
    device const uchar*  W    [[ buffer(0) ]],
    device const float*  x    [[ buffer(1) ]],
    device       float*  y    [[ buffer(2) ]],
    constant     uint2&  dims [[ buffer(3) ]],
    uint row [[ thread_position_in_grid ]])
{
    if (row >= dims.x) return;
    const uint cols = dims.y;
    const uint QK_K = 256u;
    const uint blockBytes = 210u;
    const uint nb = cols / QK_K;
    const uint rowStart = row * nb * blockBytes;

    float acc = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        uint off   = rowStart + b * blockBytes;
        uint qlOff = off;
        uint qhOff = off + 128u;
        uint scOff = off + 192u;
        float d    = h2f((ushort(W[off+209])<<8u) | ushort(W[off+208]));
        uint xBase = b * QK_K;

        uint qlBase = 0u, qhBase = 0u, scBase = 0u;
        for (uint n = 0; n < 2u; ++n) {
            for (uint l = 0; l < 32u; ++l) {
                uint isIdx = l / 16u;
                uchar qh   = W[qhOff + qhBase + l];
                uchar ql0  = W[qlOff + qlBase + l];
                uchar ql32 = W[qlOff + qlBase + l + 32u];

                int q1 = int((ql0  & 0x0Fu) | (((qh >> 0u) & 3u) << 4u)) - 32;
                int q2 = int((ql32 & 0x0Fu) | (((qh >> 2u) & 3u) << 4u)) - 32;
                int q3 = int((ql0  >> 4u)   | (((qh >> 4u) & 3u) << 4u)) - 32;
                int q4 = int((ql32 >> 4u)   | (((qh >> 6u) & 3u) << 4u)) - 32;

                char sc0 = as_type<char>(W[scOff + scBase + isIdx + 0u]);
                char sc2 = as_type<char>(W[scOff + scBase + isIdx + 2u]);
                char sc4 = as_type<char>(W[scOff + scBase + isIdx + 4u]);
                char sc6 = as_type<char>(W[scOff + scBase + isIdx + 6u]);

                uint xo = xBase + n*128u;
                acc += d * float(sc0) * float(q1) * x[xo + l +  0u];
                acc += d * float(sc2) * float(q2) * x[xo + l + 32u];
                acc += d * float(sc4) * float(q3) * x[xo + l + 64u];
                acc += d * float(sc6) * float(q4) * x[xo + l + 96u];
            }
            qlBase += 64u; qhBase += 32u; scBase += 8u;
        }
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
