// Synapse.swift — NeuralCortex
import Foundation
import Metal

public final class Synapse: @unchecked Sendable {
    public let name:   String
    public let tensor: Tensor
    public let bias:   Tensor?

    public var outFeatures: Int { tensor.shape.rows }
    public var inFeatures:  Int { tensor.shape.cols }

    private let lock = NSLock()
    private var gpuBuffers:    [UInt64: MTLBuffer] = [:]   // dequantised F32 (for matMulTiled / unquantised tensors)
    private var rawGPUBuffers: [UInt64: MTLBuffer] = [:]   // raw quantised bytes (for matVecQ4/Q8 — no CPU dequant)

    public init(name: String, tensor: Tensor, bias: Tensor? = nil) {
        self.name = name; self.tensor = tensor; self.bias = bias
    }

    /// Cached dequantised-F32 GPU buffer. Uploaded once per device, reused after.
    public func gpuBuffer(on dev: NeuralDevice) -> MTLBuffer? {
        let id = dev.device.registryID
        lock.lock(); defer { lock.unlock() }
        if let b = gpuBuffers[id] { return b }
        let b = autoreleasepool { dev.buffer(floats: tensor.floats) }
        if let b = b { gpuBuffers[id] = b }
        return b
    }

    /// Cached raw-quantised-bytes GPU buffer (Q4_0/Q4_K/Q8_0). Uploaded once per device.
    /// No CPU-side dequantisation — the GPU kernel reads packed nibbles/bytes directly.
    public func rawGPUBuffer(on dev: NeuralDevice) -> MTLBuffer? {
        let id = dev.device.registryID
        lock.lock(); defer { lock.unlock() }
        if let b = rawGPUBuffers[id] { return b }
        let b = autoreleasepool { dev.buffer(data: tensor.rawBytes) }
        if let b = b { rawGPUBuffers[id] = b }
        return b
    }

    /// Returns the correct cached GPU buffer for this weight: raw quantised
    /// bytes for formats with a native GPU kernel (Q4_0, Q4_K, Q6_K, Q8_0/1 —
    /// read directly by their matching kernel), or dequantised F32 for
    /// everything else (norms, and any format without a hand-written kernel).
    /// Always cached — never re-uploads on repeat calls.
    public func weightBuffer(on dev: NeuralDevice) -> MTLBuffer? {
        tensor.dtype.hasNativeGPUKernel ? rawGPUBuffer(on: dev) : gpuBuffer(on: dev)
    }

    public func forward(x: [Float]) -> [Float] {
        let cpu = AVXAccelerateEngine.shared
        var y   = cpu.matVec(W: tensor.floats, x: x, rows: outFeatures, cols: inFeatures)
        if let b = bias { y = cpu.add(y, b.floats) }
        return y
    }

    public func forwardBatch(X: [Float], batchSize: Int) -> [Float] {
        let cpu = AVXAccelerateEngine.shared
        var Y   = cpu.matMul(A: X, B: tensor.floats, M: batchSize, K: inFeatures, N: outFeatures)
        if let b = bias {
            for row in 0..<batchSize {
                let base = row * outFeatures
                Y[base..<base+outFeatures] = ArraySlice(
                    cpu.add(Array(Y[base..<base+outFeatures]), b.floats))
            }
        }
        return Y
    }
}

public actor KVCache {
    public let maxSeqLen: Int
    public let nLayers:   Int
    public let nKVHeads:  Int
    public let headDim:   Int
    public private(set) var filledLen: Int = 0

    private var keyData:   [[[Float]]]
    private var valueData: [[[Float]]]

    public init(maxSeqLen: Int, nLayers: Int, nKVHeads: Int, headDim: Int) {
        self.maxSeqLen = maxSeqLen; self.nLayers = nLayers
        self.nKVHeads  = nKVHeads;  self.headDim = headDim
        let emptyHead  = [[Float]](repeating: [Float](repeating: 0, count: maxSeqLen * headDim),
                                   count: nKVHeads)
        keyData   = [[[Float]]](repeating: emptyHead, count: nLayers)
        valueData = [[[Float]]](repeating: emptyHead, count: nLayers)
    }

    public func append(layer: Int, head: Int, key: [Float], value: [Float]) {
        guard filledLen < maxSeqLen else { return }
        let base = filledLen * headDim
        keyData[layer][head].replaceSubrange(base..<base+headDim, with: key)
        valueData[layer][head].replaceSubrange(base..<base+headDim, with: value)
    }

    public func commit() { filledLen += 1 }
    public func keys(layer: Int)   -> [Float] { flatten(keyData[layer]) }
    public func values(layer: Int) -> [Float] { flatten(valueData[layer]) }

    public func reset() {
        for l in 0..<nLayers { for h in 0..<nKVHeads {
            keyData[l][h]   = [Float](repeating: 0, count: maxSeqLen * headDim)
            valueData[l][h] = [Float](repeating: 0, count: maxSeqLen * headDim)
        }}
        filledLen = 0
    }

    private func flatten(_ kv: [[Float]]) -> [Float] {
        var out = [Float](repeating: 0, count: filledLen * nKVHeads * headDim)
        for pos in 0..<filledLen {
            for h in 0..<nKVHeads {
                let src = pos * headDim, dst = pos * nKVHeads * headDim + h * headDim
                out.replaceSubrange(dst..<dst+headDim, with: kv[h][src..<src+headDim])
            }
        }
        return out
    }
}
