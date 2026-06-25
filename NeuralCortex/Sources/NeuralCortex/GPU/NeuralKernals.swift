// NeuralKernals.swift — NeuralCortex
import Metal
import Foundation

public final class NeuralKernals: Sendable {
    public let device: NeuralDevice

    private actor PSO {
        private var cache: [String: MTLComputePipelineState] = [:]
        private let lib: MTLLibrary
        private let dev: MTLDevice
        init(lib: MTLLibrary, dev: MTLDevice) { self.lib = lib; self.dev = dev }
        func get(_ name: String) throws -> MTLComputePipelineState {
            if let p = cache[name] { return p }
            guard let fn = lib.makeFunction(name: name) else {
                throw NCError.gpuDispatch("Kernel '\(name)' not found")
            }
            let p = try dev.makeComputePipelineState(function: fn)
            cache[name] = p; return p
        }
    }
    private let pso: PSO

    public init(device: NeuralDevice) async {
        self.device = device
        self.pso    = PSO(lib: device.library, dev: device.device)
        await withTaskGroup(of: Void.self) { g in
            for n in ["matVecMul","matVecQ4","matVecQ8","matVecQ4K","matVecQ6K","rmsNorm",
                      "residualAdd","siluGate","flashAttention",
                      "fusedResidualRMSNorm","softmax","embeddingLookup"] {
                g.addTask { _ = try? await self.pso.get(n) }
            }
        }
    }

    public func alloc(floats n: Int) throws -> MTLBuffer {
        guard let b = device.makeBuffer(length: n * 4) else {
            throw NCError.gpuDispatch("alloc \(n) floats failed")
        }
        return b
    }
    public func upload(_ floats: [Float]) throws -> MTLBuffer {
        guard let b = device.buffer(floats: floats) else {
            throw NCError.gpuDispatch("upload \(floats.count) floats failed")
        }
        return b
    }
    public func upload(data: Data) throws -> MTLBuffer {
        guard let b = device.buffer(data: data) else {
            throw NCError.gpuDispatch("upload data failed")
        }
        return b
    }
    public func upload(uint32s: [UInt32]) throws -> MTLBuffer {
        try uint32s.withUnsafeBytes { ptr in
            guard let b = device.makeBuffer(bytes: ptr.baseAddress!, length: ptr.count) else {
                throw NCError.gpuDispatch("upload uint32 failed")
            }
            return b
        }
    }
    public func download(_ buf: MTLBuffer, count: Int) -> [Float] {
        device.readFloats(buf, count: count)
    }
    public func scalar<T>(_ v: inout T) throws -> MTLBuffer {
        guard let b = withUnsafeBytes(of: &v, { ptr in
            device.makeBuffer(bytes: ptr.baseAddress!, length: ptr.count)
        }) else { throw NCError.gpuDispatch("scalar buffer failed") }
        return b
    }

    private func enc1D(_ name: String, bufs: [MTLBuffer?], threads: Int, tg: Int = 64) async throws {
        let p = try await pso.get(name)
        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
            guard let cmd = device.commandQueue.makeCommandBuffer(),
                  let enc = cmd.makeComputeCommandEncoder() else {
                cont.resume(throwing: NCError.gpuDispatch("\(name): cmd")); return
            }
            enc.setComputePipelineState(p)
            for (i, b) in bufs.enumerated() { enc.setBuffer(b, offset: 0, index: i) }
            let w = min(tg, p.maxTotalThreadsPerThreadgroup)
            enc.dispatchThreadgroups(MTLSize(width: (threads + w - 1) / w, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: w, height: 1, depth: 1))
            enc.endEncoding()
            cmd.addCompletedHandler { b in
                if let e = b.error { cont.resume(throwing: NCError.gpuDispatch("\(name): \(e)")) }
                else { cont.resume() }
            }
            cmd.commit()
        }
    }

    private func enc2D(_ name: String, bufs: [MTLBuffer?], gW: Int, gH: Int,
                        tW: Int = 16, tH: Int = 16) async throws {
        let p = try await pso.get(name)
        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
            guard let cmd = device.commandQueue.makeCommandBuffer(),
                  let enc = cmd.makeComputeCommandEncoder() else {
                cont.resume(throwing: NCError.gpuDispatch("\(name) 2D: cmd")); return
            }
            enc.setComputePipelineState(p)
            for (i, b) in bufs.enumerated() { enc.setBuffer(b, offset: 0, index: i) }
            enc.dispatchThreadgroups(
                MTLSize(width: (gW+tW-1)/tW, height: (gH+tH-1)/tH, depth: 1),
                threadsPerThreadgroup: MTLSize(width: tW, height: tH, depth: 1))
            enc.endEncoding()
            cmd.addCompletedHandler { b in
                if let e = b.error { cont.resume(throwing: NCError.gpuDispatch("\(name) 2D: \(e)")) }
                else { cont.resume() }
            }
            cmd.commit()
        }
    }

    private func enc3D(_ name: String, bufs: [MTLBuffer?], gX: Int, gY: Int, gZ: Int,
                        tX: Int = 8, tY: Int = 8, tZ: Int = 1) async throws {
        let p = try await pso.get(name)
        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
            guard let cmd = device.commandQueue.makeCommandBuffer(),
                  let enc = cmd.makeComputeCommandEncoder() else {
                cont.resume(throwing: NCError.gpuDispatch("\(name) 3D: cmd")); return
            }
            enc.setComputePipelineState(p)
            for (i, b) in bufs.enumerated() { enc.setBuffer(b, offset: 0, index: i) }
            enc.dispatchThreadgroups(
                MTLSize(width: (gX+tX-1)/tX, height: (gY+tY-1)/tY, depth: (gZ+tZ-1)/tZ),
                threadsPerThreadgroup: MTLSize(width: tX, height: tY, depth: tZ))
            enc.endEncoding()
            cmd.addCompletedHandler { b in
                if let e = b.error { cont.resume(throwing: NCError.gpuDispatch("\(name) 3D: \(e)")) }
                else { cont.resume() }
            }
            cmd.commit()
        }
    }

    public func matVecMul(W: MTLBuffer, x: MTLBuffer, rows: Int, cols: Int) async throws -> MTLBuffer {
        let out = try alloc(floats: rows)
        var c   = UInt32(cols); let cBuf = try scalar(&c)
        try await enc1D("matVecMul", bufs: [W, x, out, cBuf], threads: rows)
        return out
    }
    public func matVecMul(W: [Float], x: [Float], rows: Int, cols: Int) async throws -> [Float] {
        let wB = try upload(W); let xB = try upload(x)
        return download(try await matVecMul(W: wB, x: xB, rows: rows, cols: cols), count: rows)
    }
    public func matMulTiled(A: MTLBuffer, B: MTLBuffer, M: Int, K: Int, N: Int) async throws -> MTLBuffer {
        let C = try alloc(floats: M * N)
        var d = SIMD3<UInt32>(UInt32(M), UInt32(K), UInt32(N)); let dBuf = try scalar(&d)
        try await enc2D("matMulTiled", bufs: [A, B, C, dBuf], gW: N, gH: M)
        return C
    }
    public func rmsNorm(x: MTLBuffer, weight: MTLBuffer, rows: Int, dim: Int,
                        eps: Float = 1e-5) async throws -> MTLBuffer {
        let out = try alloc(floats: rows * dim)
        var d = UInt32(dim); var e = eps
        let dBuf = try scalar(&d); let eBuf = try scalar(&e)
        try await enc1D("rmsNorm", bufs: [x, weight, out, dBuf, eBuf], threads: rows)
        return out
    }
    public func siluGate(gate: MTLBuffer, up: MTLBuffer, n: Int) async throws {
        var nu = UInt32(n); let cBuf = try scalar(&nu)
        try await enc1D("siluGate", bufs: [gate, up, cBuf], threads: n)
    }
    public func residualAdd(a: MTLBuffer, b: MTLBuffer, n: Int) async throws {
        var nu = UInt32(n); let cBuf = try scalar(&nu)
        try await enc1D("residualAdd", bufs: [a, b, cBuf], threads: n)
    }
    public func softmax(buf: MTLBuffer, rows: Int, rowLen: Int) async throws {
        var rl = UInt32(rowLen); let cBuf = try scalar(&rl)
        try await enc1D("softmax", bufs: [buf, cBuf], threads: rows)
    }
    public func matVecQ4(W_q4: MTLBuffer, x: MTLBuffer, rows: Int, cols: Int) async throws -> MTLBuffer {
        let out = try alloc(floats: rows)
        var dims = SIMD2<UInt32>(UInt32(rows), UInt32(cols)); let dBuf = try scalar(&dims)
        try await enc1D("matVecQ4", bufs: [W_q4, x, out, dBuf], threads: rows)
        return out
    }
    public func matVecQ8(W_q8: MTLBuffer, x: MTLBuffer, rows: Int, cols: Int) async throws -> MTLBuffer {
        let out = try alloc(floats: rows)
        var dims = SIMD2<UInt32>(UInt32(rows), UInt32(cols)); let dBuf = try scalar(&dims)
        try await enc1D("matVecQ8", bufs: [W_q8, x, out, dBuf], threads: rows)
        return out
    }
    public func matVecQ4K(W_q4k: MTLBuffer, x: MTLBuffer, rows: Int, cols: Int) async throws -> MTLBuffer {
        let out = try alloc(floats: rows)
        var dims = SIMD2<UInt32>(UInt32(rows), UInt32(cols)); let dBuf = try scalar(&dims)
        try await enc1D("matVecQ4K", bufs: [W_q4k, x, out, dBuf], threads: rows)
        return out
    }
    public func matVecQ6K(W_q6k: MTLBuffer, x: MTLBuffer, rows: Int, cols: Int) async throws -> MTLBuffer {
        let out = try alloc(floats: rows)
        var dims = SIMD2<UInt32>(UInt32(rows), UInt32(cols)); let dBuf = try scalar(&dims)
        try await enc1D("matVecQ6K", bufs: [W_q6k, x, out, dBuf], threads: rows)
        return out
    }
    public func matVec(tensor: Tensor, x: MTLBuffer, rows: Int, cols: Int) async throws -> MTLBuffer {
        switch tensor.dtype {
        case .q4_0:
            return try await matVecQ4(W_q4: try upload(data: tensor.rawBytes), x: x, rows: rows, cols: cols)
        case .q4_K:
            return try await matVecQ4K(W_q4k: try upload(data: tensor.rawBytes), x: x, rows: rows, cols: cols)
        case .q6_K:
            return try await matVecQ6K(W_q6k: try upload(data: tensor.rawBytes), x: x, rows: rows, cols: cols)
        case .q8_0, .q8_1:
            return try await matVecQ8(W_q8: try upload(data: tensor.rawBytes), x: x, rows: rows, cols: cols)
        default:
            return try await matVecMul(W: try upload(tensor.floats), x: x, rows: rows, cols: cols)
        }
    }

    /// Same dispatch as matVec(tensor:), but takes an ALREADY-UPLOADED weight
    /// buffer (e.g. from Synapse.weightBuffer(on:)) — avoids re-uploading the
    /// same weights to the GPU on every single token. This is the hot path.
    /// dtype determines which kernel reads the buffer's byte layout:
    ///   .q4_0          → matVecQ4   (simple 32-elem block, single scale)
    ///   .q4_K          → matVecQ4K  (256-elem superblock, 8 packed sub-scales)
    ///   .q6_K          → matVecQ6K  (256-elem superblock, 6-bit + 2-bit split)
    ///   .q8_0/.q8_1    → matVecQ8   (32-elem block, int8 + scale)
    ///   anything else  → matVecMul  (plain F32 dot product)
    public func matVec(weightBuffer: MTLBuffer, dtype: TensorDType, x: MTLBuffer,
                       rows: Int, cols: Int) async throws -> MTLBuffer {
        switch dtype {
        case .q4_0:
            return try await matVecQ4(W_q4: weightBuffer, x: x, rows: rows, cols: cols)
        case .q4_K:
            return try await matVecQ4K(W_q4k: weightBuffer, x: x, rows: rows, cols: cols)
        case .q6_K:
            return try await matVecQ6K(W_q6k: weightBuffer, x: x, rows: rows, cols: cols)
        case .q8_0, .q8_1:
            return try await matVecQ8(W_q8: weightBuffer, x: x, rows: rows, cols: cols)
        default:
            return try await matVecMul(W: weightBuffer, x: x, rows: rows, cols: cols)
        }
    }
    public func flashAttention(Q: MTLBuffer, K: MTLBuffer, V: MTLBuffer, seqLen: Int, kvLen: Int,
                               headDim: Int, headIdx: Int) async throws -> MTLBuffer {
        let out = try alloc(floats: seqLen * headDim)
        var cfg = SIMD4<UInt32>(UInt32(seqLen), UInt32(kvLen), UInt32(headDim), UInt32(headIdx))
        let cBuf = try scalar(&cfg)
        try await enc1D("flashAttention", bufs: [Q, K, V, out, cBuf], threads: seqLen, tg: 1)
        return out
    }
    public func gqaExpandKV(src: MTLBuffer, seqLen: Int, nQH: Int, nKVH: Int,
                            headDim: Int) async throws -> MTLBuffer {
        let dst = try alloc(floats: seqLen * nQH * headDim)
        var cfg = SIMD4<UInt32>(UInt32(seqLen), UInt32(nQH), UInt32(nKVH), UInt32(headDim))
        let cBuf = try scalar(&cfg)
        try await enc3D("gqaExpandKV", bufs: [src, dst, cBuf], gX: headDim, gY: nQH, gZ: seqLen)
        return dst
    }
    public func fusedResidualRMSNorm(x: MTLBuffer, delta: MTLBuffer, weight: MTLBuffer,
                                     normedOut: MTLBuffer, rows: Int, dim: Int,
                                     eps: Float = 1e-5) async throws {
        var d = UInt32(dim); var e = eps
        let dBuf = try scalar(&d); let eBuf = try scalar(&e)
        try await enc1D("fusedResidualRMSNorm",
                        bufs: [x, delta, weight, normedOut, dBuf, eBuf], threads: rows)
    }
    public func buildCausalMask(seqLen: Int, kvLen: Int, kvOffset: Int) async throws -> MTLBuffer {
        let mask = try alloc(floats: seqLen * kvLen)
        var cfg  = SIMD4<UInt32>(UInt32(seqLen), UInt32(kvLen), UInt32(kvOffset), 0)
        let cBuf = try scalar(&cfg)
        try await enc2D("buildCausalMask", bufs: [mask, cBuf], gW: kvLen, gH: seqLen)
        return mask
    }

    private nonisolated(unsafe) var ropeCache: [RopeKey: (MTLBuffer, MTLBuffer)] = [:]
    private struct RopeKey: Hashable { let maxSeq, headDim: Int; let theta: Float }
    public func ropeFreqs(maxSeq: Int, headDim: Int, theta: Float) throws -> (MTLBuffer, MTLBuffer) {
        let key = RopeKey(maxSeq: maxSeq, headDim: headDim, theta: theta)
        if let c = ropeCache[key] { return c }
        let n = maxSeq * (headDim / 2)
        var cosV = [Float](repeating: 0, count: n)
        var sinV = [Float](repeating: 0, count: n)
        for pos in 0..<maxSeq {
            for i in 0..<(headDim / 2) {
                let angle = Float(pos) / pow(theta, Float(i * 2) / Float(headDim))
                cosV[pos * (headDim/2) + i] = Foundation.cos(angle)
                sinV[pos * (headDim/2) + i] = Foundation.sin(angle)
            }
        }
        let cB = try upload(cosV), sB = try upload(sinV)
        ropeCache[key] = (cB, sB)
        return (cB, sB)
    }
}
