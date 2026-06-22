// NeuralKernels.metal — NeuralCortex
// Primitive GPU kernels. Metal 3.0, targets AMD FirePro D700 (GCN 1.0).
#include <metal_stdlib>
using namespace metal;

constant float NEG_INF = -1e9f;

kernel void matVecMul(
    device const float* W      [[ buffer(0) ]],
    device const float* x      [[ buffer(1) ]],
    device       float* y      [[ buffer(2) ]],
    constant     uint&  cols   [[ buffer(3) ]],
    uint row [[ thread_position_in_grid ]])
{
    float acc = 0.0f;
    uint base = row * cols;
    for (uint c = 0; c < cols; ++c) acc += W[base + c] * x[c];
    y[row] = acc;
}

constant uint TILE = 16u;
kernel void matMulTiled(
    device const float*  A    [[ buffer(0) ]],
    device const float*  B    [[ buffer(1) ]],
    device       float*  C    [[ buffer(2) ]],
    constant     uint3&  dims [[ buffer(3) ]],
    uint2 gid [[ thread_position_in_grid ]],
    uint2 tid [[ thread_position_in_threadgroup ]])
{
    threadgroup float tA[TILE][TILE], tB[TILE][TILE];
    uint M = dims.x, K = dims.y, N = dims.z;
    uint row = gid.y, col = gid.x;
    float acc = 0.0f;
    for (uint t = 0; t < (K + TILE - 1) / TILE; ++t) {
        tA[tid.y][tid.x] = (row < M && t*TILE+tid.x < K) ? A[row*K + t*TILE+tid.x] : 0.0f;
        tB[tid.y][tid.x] = (t*TILE+tid.y < K && col < N) ? B[(t*TILE+tid.y)*N + col] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < TILE; ++k) acc += tA[tid.y][k] * tB[k][tid.x];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < M && col < N) C[row*N + col] = acc;
}

kernel void rmsNorm(
    device const float*  x      [[ buffer(0) ]],
    device const float*  weight [[ buffer(1) ]],
    device       float*  y      [[ buffer(2) ]],
    constant     uint&   dim    [[ buffer(3) ]],
    constant     float&  eps    [[ buffer(4) ]],
    uint row [[ thread_position_in_grid ]])
{
    uint base = row * dim;
    float ssq = 0.0f;
    for (uint i = 0; i < dim; ++i) ssq += x[base+i] * x[base+i];
    float inv = rsqrt(ssq / float(dim) + eps);
    for (uint i = 0; i < dim; ++i) y[base+i] = x[base+i] * inv * weight[i];
}

kernel void siluGate(
    device       float*  gate [[ buffer(0) ]],
    device const float*  up   [[ buffer(1) ]],
    constant     uint&   n    [[ buffer(2) ]],
    uint idx [[ thread_position_in_grid ]])
{
    if (idx >= n) return;
    float g   = gate[idx];
    gate[idx] = g / (1.0f + exp(-g)) * up[idx];
}

kernel void residualAdd(
    device       float*  a [[ buffer(0) ]],
    device const float*  b [[ buffer(1) ]],
    constant     uint&   n [[ buffer(2) ]],
    uint idx [[ thread_position_in_grid ]])
{
    if (idx < n) a[idx] += b[idx];
}

kernel void softmax(
    device       float*  x      [[ buffer(0) ]],
    constant     uint&   rowLen [[ buffer(1) ]],
    uint row [[ thread_position_in_grid ]])
{
    uint base = row * rowLen;
    float mx = NEG_INF;
    for (uint i = 0; i < rowLen; ++i) mx = max(mx, x[base+i]);
    float s = 0.0f;
    for (uint i = 0; i < rowLen; ++i) { x[base+i] = exp(x[base+i]-mx); s += x[base+i]; }
    float inv = 1.0f / s;
    for (uint i = 0; i < rowLen; ++i) x[base+i] *= inv;
}

kernel void embeddingLookup(
    device const float*    vocab [[ buffer(0) ]],
    device const uint32_t* ids   [[ buffer(1) ]],
    device       float*    out   [[ buffer(2) ]],
    constant     uint&     dim   [[ buffer(3) ]],
    uint pos [[ thread_position_in_grid ]])
{
    uint id = ids[pos], srcB = id*dim, dstB = pos*dim;
    for (uint i = 0; i < dim; ++i) out[dstB+i] = vocab[srcB+i];
}
