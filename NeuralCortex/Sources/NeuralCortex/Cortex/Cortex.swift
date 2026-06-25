// Cortex.swift — NeuralCortex
// Contains NeuralCluster, CortexConfig, and Cortex.
// This is the ONLY file defining these three types.
import Foundation
import Metal

// MARK: - NeuralCluster (one transformer decoder block)

public final class NeuralCluster: @unchecked Sendable {
    public let index:   Int
    public let config:  CortexConfig
    let normPre:   NormNeuron
    let attention: AttentionNeuron
    let normPost:  NormNeuron
    let ffn:       FFNNeuron

    public init(index: Int, config: CortexConfig,
                normPre: NormNeuron, attention: AttentionNeuron,
                normPost: NormNeuron, ffn: FFNNeuron) {
        self.index = index; self.config = config
        self.normPre = normPre; self.attention = attention
        self.normPost = normPost; self.ffn = ffn
    }

    public func fire(x: [Float], context: NeuronContext) async -> [Float] {
        let cpu  = AVXAccelerateEngine.shared
        let nx   = await normPre.fire(x: x, context: context)
        let attn = await attention.fire(x: nx, context: context)
        var h    = cpu.add(x, attn)
        let nh   = await normPost.fire(x: h, context: context)
        let ffnO = await ffn.fire(x: nh, context: context)
        h        = cpu.add(h, ffnO)
        return h
    }
}

// MARK: - CortexConfig (model hyperparameters)

public struct CortexConfig: Sendable, Codable {
    public var dim:          Int    = 4096
    public var ffnDim:       Int    = 11008
    public var nLayers:      Int    = 32
    public var nHeads:       Int    = 32
    public var nKVHeads:     Int    = 32
    public var vocabSize:    Int    = 32000
    public var maxSeqLen:    Int    = 4096
    public var rmsEps:       Float  = 1e-5
    public var ropeTheta:    Float  = 10_000.0
    public var architecture: String = "llama"
    public var modelName:    String = "Unknown"
    public var dtype:        TensorDType = .q4_0
    public var bosToken:     Int    = 1
    public var eosToken:     Int    = 2

    public var headDim: Int { dim / nHeads }
    public var kvDim:   Int { nKVHeads * headDim }
    public init() {}

    public var summary: String {
        "[\(modelName)] \(architecture) · \(nLayers)L · dim=\(dim) · \(nHeads)H/\(nKVHeads)KV · vocab=\(vocabSize) · maxSeq=\(maxSeqLen)"
    }
    public func vramGB() -> Double {
        let p = Double(vocabSize*dim) +
                Double(nLayers) * (Double(dim*dim)*4 + Double(dim*ffnDim)*3)
        return p * dtype.bytesPerElement / 1_073_741_824
    }
}

// MARK: - Cortex (full model)

public final class Cortex: @unchecked Sendable {
    public let config:   CortexConfig
    public let clusters: [NeuralCluster]
    let tokenEmbedding:  Tensor
    let outputNorm:      NormNeuron
    let lmHead:          Synapse
    let gpuCoord:        DualGPUCoordinator?

    private var kernalsCache: [Int: NeuralKernals] = [:]
    private let kernalsLock = NSLock()

    private var _totalTokens: Int    = 0
    private var _avgMs:       Double = 0
    public var totalTokensGenerated: Int {
        kernalsLock.lock(); defer { kernalsLock.unlock() }; return _totalTokens
    }
    public var averageTokenMs: Double {
        kernalsLock.lock(); defer { kernalsLock.unlock() }; return _avgMs
    }

    public init(config: CortexConfig, clusters: [NeuralCluster],
                tokenEmbedding: Tensor, outputNorm: NormNeuron,
                lmHead: Synapse, gpuCoord: DualGPUCoordinator? = nil) {
        self.config         = config
        self.clusters       = clusters
        self.tokenEmbedding = tokenEmbedding
        self.outputNorm     = outputNorm
        self.lmHead         = lmHead
        self.gpuCoord       = gpuCoord
        printSummary()
    }

    /// Returns the NeuralKernals for the GPU assigned to `layer` (cached per device).
    private func kernals(forLayer layer: Int) async -> NeuralKernals? {
        guard let coord = gpuCoord else { return nil }
        let dev = coord.gpu(forLayer: layer)   // nonisolated — safe, set once at init
        let idx = dev.index
        kernalsLock.lock()
        if let k = kernalsCache[idx] { kernalsLock.unlock(); return k }
        kernalsLock.unlock()
        let k = await NeuralKernals(device: dev)
        kernalsLock.lock(); kernalsCache[idx] = k; kernalsLock.unlock()
        return k
    }

    /// Proactively uploads every layer's weights to its assigned GPU and caches
    /// the resulting MTLBuffers on each Synapse. Without this, the FIRST chat
    /// message would silently re-upload all ~4GB of weights to the GPU on every
    /// single token (since nothing would be cached yet), which is what made
    /// "preloading" feel like it took minutes. Call this once right after the
    /// model loads — it parallelises across both FirePro D700s.
    public func preloadWeights() async {
        guard gpuCoord != nil else { return }
        let t0 = Date()
        let total = clusters.count
        Swift.print("📦 Preloading weights to GPU (both FirePro D700s)…")

        let progress = ProgressCounter(total: total)
        await withTaskGroup(of: Void.self) { group in
            for (i, cluster) in clusters.enumerated() {
                group.addTask { [weak self] in
                    guard let self = self,
                          let k = await self.kernals(forLayer: i) else { return }
                    // Each call here either uploads-and-caches (first time) or
                    // returns the already-cached buffer (no-op on repeat).
                    _ = cluster.attention.wQ.weightBuffer(on: k.device)
                    _ = cluster.attention.wK.weightBuffer(on: k.device)
                    _ = cluster.attention.wV.weightBuffer(on: k.device)
                    _ = cluster.attention.wO.weightBuffer(on: k.device)
                    _ = cluster.ffn.wGate.weightBuffer(on: k.device)
                    _ = cluster.ffn.wUp.weightBuffer(on: k.device)
                    _ = cluster.ffn.wDown.weightBuffer(on: k.device)

                    let n = await progress.increment()
                    if n % 8 == 0 || n == total {
                        Swift.print("   GPU cache: \(n)/\(total) layers")
                    }
                }
            }
        }
        let ms = -t0.timeIntervalSinceNow * 1_000
        Swift.print("   ✓ Preload complete in \(String(format: "%.1f", ms / 1_000))s")
    }

    private actor ProgressCounter {
        private var done = 0
        private let total: Int
        init(total: Int) { self.total = total }
        func increment() -> Int { done += 1; return done }
    }

    public func makeKVCache() -> KVCache {
        KVCache(maxSeqLen: config.maxSeqLen, nLayers: config.nLayers,
                nKVHeads: config.nKVHeads, headDim: config.headDim)
    }

    public func forward(tokenId: Int, context: NeuronContext) async -> [Float] {
        let t0 = Date()
        var h  = embed(tokenId)
        context.seqLen = 1

        for (i, cluster) in clusters.enumerated() {
            context.kernals = await kernals(forLayer: i)
            h = await cluster.fire(x: h, context: context)
        }
        context.position += 1

        context.seqLen  = 1
        context.kernals = nil
        h = await outputNorm.fire(x: h, context: context)
        let logits = lmHead.forward(x: h)

        let ms = -t0.timeIntervalSinceNow * 1_000
        kernalsLock.lock()
        _totalTokens += 1
        _avgMs = (_avgMs * Double(_totalTokens-1) + ms) / Double(_totalTokens)
        kernalsLock.unlock()
        return logits
    }

    public func prefill(tokenIds: [Int], context: NeuronContext) async -> [Float] {
        guard !tokenIds.isEmpty else { return [] }
        var logits = [Float]()
        for id in tokenIds { logits = await forward(tokenId: id, context: context) }
        return logits
    }

    private func embed(_ id: Int) -> [Float] {
        let dim  = config.dim
        let base = id * dim
        let embs = tokenEmbedding.floats
        guard base + dim <= embs.count else { return [Float](repeating: 0, count: dim) }
        return Array(embs[base..<base+dim])
    }

    private func printSummary() {
        Swift.print("╔══════════════════════════════════════════╗")
        Swift.print("║  NeuralCortex · Model Loaded             ║")
        Swift.print("╚══════════════════════════════════════════╝")
        Swift.print("  \(config.summary)")
        Swift.print("  VRAM est. : \(String(format: "%.1f", config.vramGB())) GB")
        Swift.print(gpuCoord != nil ? "  Compute   : AMD FirePro D700 (Metal GPU)"
                                    : "  Compute   : Intel Xeon (CPU/AVX)")
        Swift.print("")
    }
}
