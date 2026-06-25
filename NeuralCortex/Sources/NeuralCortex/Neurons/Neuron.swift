// Neuron.swift — NeuralCortex
// GPU-accelerated forward pass via NeuralKernals, with CPU fallback.
import Foundation
import Metal

// MARK: - NeuronContext

public final class NeuronContext: @unchecked Sendable {
    public var position:  Int           = 0
    public var seqLen:    Int           = 1
    public var isPrompt:  Bool          = true
    public var ropeTheta: Float         = 10_000.0
    public let kvCache:   KVCache
    public var kernals:   NeuralKernals?   // GPU bridge — nil = CPU-only

    public init(kvCache: KVCache, kernals: NeuralKernals? = nil) {
        self.kvCache = kvCache
        self.kernals = kernals
    }
}

// MARK: - Neuron Protocol

public protocol Neuron: AnyObject, Sendable {
    var name:  String { get }
    var layer: Int    { get }
    func fire(x: [Float], context: NeuronContext) async -> [Float]
}

// MARK: - NormNeuron (RMS LayerNorm — always CPU, tiny compute)

public final class NormNeuron: Neuron {
    public let name:  String
    public let layer: Int
    let weight: Tensor
    let eps:    Float

    public init(name: String, layer: Int, weight: Tensor, eps: Float = 1e-5) {
        self.name = name; self.layer = layer; self.weight = weight; self.eps = eps
    }

    public func fire(x: [Float], context: NeuronContext) async -> [Float] {
        let cpu = AVXAccelerateEngine.shared
        let dim = weight.count
        let seq = x.count / dim
        let w   = weight.floats
        var out = [Float](repeating: 0, count: seq * dim)
        for t in 0..<seq {
            let base   = t * dim
            let normed = cpu.rmsNorm(x: Array(x[base..<base+dim]), weight: w, eps: eps)
            out.replaceSubrange(base..<base+dim, with: normed)
        }
        return out
    }
}

// MARK: - AttentionNeuron

public final class AttentionNeuron: Neuron {
    public let name:  String
    public let layer: Int
    let config: CortexConfig
    let wQ, wK, wV, wO: Synapse

    public init(layer: Int, config: CortexConfig,
                wQ: Synapse, wK: Synapse, wV: Synapse, wO: Synapse) {
        self.layer = layer; self.config = config
        self.name = "attn[\(layer)]"
        self.wQ = wQ; self.wK = wK; self.wV = wV; self.wO = wO
    }

    public func fire(x: [Float], context: NeuronContext) async -> [Float] {
        let cpu  = AVXAccelerateEngine.shared
        let cfg  = config
        let pos  = context.position
        let seq  = context.seqLen
        let hd   = cfg.headDim
        let nH   = cfg.nHeads
        let nKVH = cfg.nKVHeads

        var Q: [Float]
        var K: [Float]
        var V: [Float]

        if let k = context.kernals {
            do {
                if seq == 1 {
                    // Decode/prefill (single token): cached weight buffers — uploaded
                    // ONCE per device on first use, never re-uploaded after.
                    let xBuf = try k.upload(x)
                    guard let wQBuf = wQ.weightBuffer(on: k.device),
                          let wKBuf = wK.weightBuffer(on: k.device),
                          let wVBuf = wV.weightBuffer(on: k.device) else {
                        throw NCError.gpuDispatch("weight buffer cache miss")
                    }
                    let qBuf = try await k.matVec(weightBuffer: wQBuf, dtype: wQ.tensor.dtype,
                                                  x: xBuf, rows: wQ.outFeatures, cols: wQ.inFeatures)
                    let kBuf = try await k.matVec(weightBuffer: wKBuf, dtype: wK.tensor.dtype,
                                                  x: xBuf, rows: wK.outFeatures, cols: wK.inFeatures)
                    let vBuf = try await k.matVec(weightBuffer: wVBuf, dtype: wV.tensor.dtype,
                                                  x: xBuf, rows: wV.outFeatures, cols: wV.inFeatures)
                    Q = k.download(qBuf, count: nH   * hd)
                    K = k.download(kBuf, count: nKVH * hd)
                    V = k.download(vBuf, count: nKVH * hd)
                } else {
                    // Batched prefill (multiple tokens at once): cached F32 buffers.
                    let xBuf  = try k.upload(x)
                    guard let wQBuf = wQ.gpuBuffer(on: k.device),
                          let wKBuf = wK.gpuBuffer(on: k.device),
                          let wVBuf = wV.gpuBuffer(on: k.device) else {
                        throw NCError.gpuDispatch("weight buffer cache miss")
                    }
                    let qBuf  = try await k.matMulTiled(A: xBuf, B: wQBuf, M: seq, K: cfg.dim, N: nH*hd)
                    let kBuf  = try await k.matMulTiled(A: xBuf, B: wKBuf, M: seq, K: cfg.dim, N: nKVH*hd)
                    let vBuf  = try await k.matMulTiled(A: xBuf, B: wVBuf, M: seq, K: cfg.dim, N: nKVH*hd)
                    Q = k.download(qBuf, count: seq * nH   * hd)
                    K = k.download(kBuf, count: seq * nKVH * hd)
                    V = k.download(vBuf, count: seq * nKVH * hd)
                }
            } catch {
                Q = wQ.forwardBatch(X: x, batchSize: seq)
                K = wK.forwardBatch(X: x, batchSize: seq)
                V = wV.forwardBatch(X: x, batchSize: seq)
            }
        } else {
            Q = wQ.forwardBatch(X: x, batchSize: seq)
            K = wK.forwardBatch(X: x, batchSize: seq)
            V = wV.forwardBatch(X: x, batchSize: seq)
        }

        cpu.applyRoPE(x: &Q, offset: pos, nHeads: nH,   headDim: hd, seqLen: seq, theta: context.ropeTheta)
        cpu.applyRoPE(x: &K, offset: pos, nHeads: nKVH, headDim: hd, seqLen: seq, theta: context.ropeTheta)

        for t in 0..<seq {
            for h in 0..<nKVH {
                let base = t * nKVH * hd + h * hd
                await context.kvCache.append(layer: layer, head: h,
                    key:   Array(K[base..<base+hd]),
                    value: Array(V[base..<base+hd]))
            }
            await context.kvCache.commit()
        }
        let fullK = await context.kvCache.keys(layer: layer)
        let fullV = await context.kvCache.values(layer: layer)
        let kvLen = await context.kvCache.filledLen

        let eK = nH > nKVH ? expandHeads(fullK, nKVH: nKVH, nH: nH, kvLen: kvLen, hd: hd) : fullK
        let eV = nH > nKVH ? expandHeads(fullV, nKVH: nKVH, nH: nH, kvLen: kvLen, hd: hd) : fullV

        let attn = cpu.scaledDotProductAttention(
            Q: Q, K: eK, V: eV, seqLen: seq, kvLen: kvLen, nHeads: nH, headDim: hd)

        if let k = context.kernals {
            do {
                let aBuf = try k.upload(attn)
                if seq == 1 {
                    guard let wOBuf = wO.weightBuffer(on: k.device) else {
                        throw NCError.gpuDispatch("weight buffer cache miss")
                    }
                    let oBuf = try await k.matVec(weightBuffer: wOBuf, dtype: wO.tensor.dtype,
                                                  x: aBuf, rows: wO.outFeatures, cols: wO.inFeatures)
                    return k.download(oBuf, count: cfg.dim)
                } else {
                    guard let wOBuf = wO.gpuBuffer(on: k.device) else {
                        throw NCError.gpuDispatch("weight buffer cache miss")
                    }
                    let oBuf = try await k.matMulTiled(A: aBuf, B: wOBuf, M: seq, K: nH*hd, N: cfg.dim)
                    return k.download(oBuf, count: seq * cfg.dim)
                }
            } catch {
                // fall through to CPU
            }
        }
        return wO.forwardBatch(X: attn, batchSize: seq)
    }

    private func expandHeads(_ x: [Float], nKVH: Int, nH: Int, kvLen: Int, hd: Int) -> [Float] {
        let ratio = nH / nKVH
        var out   = [Float](repeating: 0, count: kvLen * nH * hd)
        for t in 0..<kvLen {
            for h in 0..<nH {
                let src = t*nKVH*hd + (h/ratio)*hd
                let dst = t*nH*hd  + h*hd
                out.replaceSubrange(dst..<dst+hd, with: x[src..<src+hd])
            }
        }
        return out
    }
}

// MARK: - FFNNeuron (SwiGLU)

public final class FFNNeuron: Neuron {
    public let name:  String
    public let layer: Int
    let wGate, wUp, wDown: Synapse

    public init(layer: Int, wGate: Synapse, wUp: Synapse, wDown: Synapse) {
        self.layer = layer; self.name = "ffn[\(layer)]"
        self.wGate = wGate; self.wUp = wUp; self.wDown = wDown
    }

    public func fire(x: [Float], context: NeuronContext) async -> [Float] {
        let cpu    = AVXAccelerateEngine.shared
        let seq    = context.seqLen
        let ffnDim = wGate.outFeatures
        let dim    = wGate.inFeatures

        if let k = context.kernals {
            do {
                let xBuf = try k.upload(x)
                var gateBuf: MTLBuffer
                var upBuf:   MTLBuffer

                if seq == 1 {
                    guard let wGBuf = wGate.weightBuffer(on: k.device),
                          let wUBuf = wUp.weightBuffer(on: k.device) else {
                        throw NCError.gpuDispatch("weight buffer cache miss")
                    }
                    gateBuf = try await k.matVec(weightBuffer: wGBuf, dtype: wGate.tensor.dtype,
                                                 x: xBuf, rows: ffnDim, cols: dim)
                    upBuf   = try await k.matVec(weightBuffer: wUBuf, dtype: wUp.tensor.dtype,
                                                 x: xBuf, rows: ffnDim, cols: dim)
                } else {
                    guard let wGBuf = wGate.gpuBuffer(on: k.device),
                          let wUBuf = wUp.gpuBuffer(on: k.device) else {
                        throw NCError.gpuDispatch("weight buffer cache miss")
                    }
                    gateBuf = try await k.matMulTiled(A: xBuf, B: wGBuf, M: seq, K: dim, N: ffnDim)
                    upBuf   = try await k.matMulTiled(A: xBuf, B: wUBuf, M: seq, K: dim, N: ffnDim)
                }

                try await k.siluGate(gate: gateBuf, up: upBuf, n: seq * ffnDim)

                if seq == 1 {
                    guard let wDBuf = wDown.weightBuffer(on: k.device) else {
                        throw NCError.gpuDispatch("weight buffer cache miss")
                    }
                    let dBuf = try await k.matVec(weightBuffer: wDBuf, dtype: wDown.tensor.dtype,
                                                  x: gateBuf, rows: dim, cols: ffnDim)
                    return k.download(dBuf, count: dim)
                } else {
                    guard let wDBuf = wDown.gpuBuffer(on: k.device) else {
                        throw NCError.gpuDispatch("weight buffer cache miss")
                    }
                    let dBuf = try await k.matMulTiled(A: gateBuf, B: wDBuf, M: seq, K: ffnDim, N: dim)
                    return k.download(dBuf, count: seq * dim)
                }
            } catch {
                // fall through to CPU
            }
        }

        let gate  = wGate.forwardBatch(X: x, batchSize: seq)
        let up    = wUp.forwardBatch(X: x, batchSize: seq)
        let siluG = cpu.silu(gate)
        var fused = [Float](repeating: 0, count: seq * ffnDim)
        for i in 0..<(seq * ffnDim) { fused[i] = siluG[i] * up[i] }
        return wDown.forwardBatch(X: fused, batchSize: seq)
    }
}
