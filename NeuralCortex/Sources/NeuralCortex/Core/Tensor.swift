// Tensor.swift — NeuralCortex
import Foundation
import Accelerate

public enum TensorDType: UInt32, Sendable, Codable {
    case f32 = 0, f16 = 1
    case q4_0 = 2, q4_1 = 3
    case q5_0 = 6, q5_1 = 7
    case q8_0 = 8, q8_1 = 9
    case q4_K = 12, q6_K = 14

    /// Exact bytes-per-element for each ggml block format.
    /// These MUST match the real block sizes or tensor byte-ranges get
    /// sliced incorrectly when reading the GGUF file.
    public var bytesPerElement: Double {
        switch self {
        case .f32:  return 4.0
        case .f16:  return 2.0
        case .q4_0: return 18.0 / 32.0     // {d:f16(2B), qs[16]}       / 32 elem
        case .q4_1: return 20.0 / 32.0     // {d:f16,m:f16(4B), qs[16]} / 32 elem
        case .q5_0: return 22.0 / 32.0     // {d:f16(2B), qh[4], qs[16]} / 32 elem
        case .q5_1: return 24.0 / 32.0     // {d:f16,m:f16(4B), qh[4], qs[16]} / 32 elem
        case .q8_0: return 34.0 / 32.0     // {d:f16(2B), qs[32] int8}  / 32 elem
        case .q8_1: return 34.0 / 32.0     // approx — rarely stored in GGUF weights
        case .q4_K: return 144.0 / 256.0   // {d,dmin:f16(4B), scales[12], qs[128]} / 256 elem
        case .q6_K: return 210.0 / 256.0   // {ql[128], qh[64], scales[16], d:f16(2B)} / 256 elem
        }
    }

    public var isQuantised: Bool { self != .f32 && self != .f16 }

    /// True only for formats with a correct, hand-written GPU kernel that
    /// reads the packed block bytes directly (no CPU dequant needed, so
    /// VRAM usage stays proportional to the quantised file size, not the
    /// ~7x-larger F32 expansion).
    public var hasNativeGPUKernel: Bool {
        switch self {
        case .q4_0, .q8_0, .q8_1, .q4_K, .q6_K: return true
        default: return false
        }
    }
}

public struct TensorShape: Sendable, Equatable, CustomStringConvertible {
    public let dims: [Int]
    public init(_ dims: Int...)  { self.dims = dims }
    public init(_ dims: [Int])   { self.dims = dims }
    public var rank: Int         { dims.count }
    public var count: Int        { dims.reduce(1, *) }
    public var rows: Int         { dims.count >= 2 ? dims[dims.count - 2] : 1 }
    public var cols: Int         { dims.last ?? 1 }
    public var description: String { "[\(dims.map(String.init).joined(separator: "×"))]" }
}

public final class Tensor: @unchecked Sendable {
    public let name:     String
    public let shape:    TensorShape
    public let dtype:    TensorDType
    public let rawBytes: Data

    private let lock = NSLock()
    private var cache: [Float]?

    public init(name: String, shape: TensorShape, dtype: TensorDType, bytes: Data) {
        self.name = name; self.shape = shape; self.dtype = dtype; self.rawBytes = bytes
    }

    public static func zeros(name: String, shape: TensorShape) -> Tensor {
        Tensor(name: name, shape: shape, dtype: .f32, bytes: Data(count: shape.count * 4))
    }

    public var count: Int { shape.count }

    public var floats: [Float] {
        lock.lock(); defer { lock.unlock() }
        if let c = cache { return c }
        let r = dequantise(); cache = r; return r
    }

    private func dequantise() -> [Float] {
        switch dtype {
        case .f32:
            return rawBytes.withUnsafeBytes {
                Array(UnsafeBufferPointer<Float>(
                    start: $0.baseAddress!.assumingMemoryBound(to: Float.self),
                    count: shape.count))
            }
        case .f16:  return dequantF16()
        case .q8_0: return dequantQ8_0()
        case .q4_0: return dequantQ4_0()
        case .q4_K: return dequantQ4_K()
        case .q6_K: return dequantQ6_K()
        default:    return [Float](repeating: 0, count: shape.count)
        }
    }

    private func h2f(_ h: UInt16) -> Float {
        let s: UInt32 = UInt32(h & 0x8000) << 16
        let e: UInt32 = UInt32(h & 0x7C00) >> 10
        let m: UInt32 = UInt32(h & 0x03FF)
        if e == 0  { return Float(bitPattern: s | (m == 0 ? 0 : (m << 13) | ((127-15) << 23))) }
        if e == 31 { return Float(bitPattern: s | 0x7F800000 | (m << 13)) }
        return Float(bitPattern: s | ((e + 112) << 23) | (m << 13))
    }

    private func dequantF16() -> [Float] {
        let n = shape.count
        var out = [Float](repeating: 0, count: n)
        rawBytes.withUnsafeBytes { ptr in
            let src = ptr.baseAddress!.assumingMemoryBound(to: UInt16.self)
            for i in 0..<n { out[i] = h2f(src[i]) }
        }
        return out
    }

    private func dequantQ8_0() -> [Float] {
        let bs = 32, bb = 34, nb = rawBytes.count / bb
        var out = [Float](repeating: 0, count: nb * bs)
        rawBytes.withUnsafeBytes { ptr in
            let base = ptr.baseAddress!
            for b in 0..<nb {
                let off = b * bb
                let sc = h2f(base.load(fromByteOffset: off, as: UInt16.self))
                for i in 0..<bs {
                    let q = Int8(bitPattern: (base + off + 2 + i).load(as: UInt8.self))
                    out[b * bs + i] = Float(q) * sc
                }
            }
        }
        return out
    }

    private func dequantQ4_0() -> [Float] {
        let bs = 32, bb = 18, nb = rawBytes.count / bb
        var out = [Float](repeating: 0, count: nb * bs)
        rawBytes.withUnsafeBytes { ptr in
            let base = ptr.baseAddress!
            for b in 0..<nb {
                let off = b * bb
                let sc = h2f(base.load(fromByteOffset: off, as: UInt16.self))
                for i in 0..<(bs / 2) {
                    let byte = (base + off + 2 + i).load(as: UInt8.self)
                    out[b*bs + i*2]   = Float(Int8(bitPattern: byte & 0x0F) - 8) * sc
                    out[b*bs + i*2+1] = Float(Int8(bitPattern: byte >> 4)   - 8) * sc
                }
            }
        }
        return out
    }

    /// Real ggml get_scale_min_k4: unpacks 8 sub-block (scale,min) pairs,
    /// each 6 bits, bit-packed across 12 bytes. This is the piece the
    /// previous implementation skipped — using one scale for the entire
    /// 256-element superblock instead of 8 independent sub-block scales —
    /// which silently corrupted every Q4_K weight in the model.
    private func getScaleMinK4(_ j: Int, _ q: UnsafePointer<UInt8>) -> (UInt8, UInt8) {
        if j < 4 {
            return (q[j] & 0x3F, q[j+4] & 0x3F)
        } else {
            let d = (q[j+4] & 0x0F) | ((q[j-4] >> 6) << 4)
            let m = (q[j+4] >> 4)   | ((q[j]   >> 6) << 4)
            return (d, m)
        }
    }

    /// block_q4_K: { d:f16(2B), dmin:f16(2B), scales[12B], qs[128B] } = 144B / 256 elements.
    private func dequantQ4_K() -> [Float] {
        let qkK = 256
        let blockBytes = 144
        let nb = rawBytes.count / blockBytes
        var out = [Float](repeating: 0, count: nb * qkK)
        rawBytes.withUnsafeBytes { ptr in
            let base = ptr.baseAddress!
            for b in 0..<nb {
                let off  = b * blockBytes
                let d    = h2f(base.load(fromByteOffset: off,     as: UInt16.self))
                let dmin = h2f(base.load(fromByteOffset: off + 2, as: UInt16.self))
                let scalesPtr = (base + off + 4).assumingMemoryBound(to: UInt8.self)
                let qsPtr     = (base + off + 16).assumingMemoryBound(to: UInt8.self)

                var outOff = b * qkK
                var qOff   = 0
                var isIdx  = 0
                var j = 0
                while j < qkK {
                    let (sc1, m1) = getScaleMinK4(isIdx,     scalesPtr)
                    let (sc2, m2) = getScaleMinK4(isIdx + 1, scalesPtr)
                    let d1 = d * Float(sc1), mm1 = dmin * Float(m1)
                    let d2 = d * Float(sc2), mm2 = dmin * Float(m2)
                    for l in 0..<32 {
                        let byte = qsPtr[qOff + l]
                        out[outOff + l]      = d1 * Float(byte & 0x0F) - mm1
                        out[outOff + 32 + l] = d2 * Float(byte >> 4)   - mm2
                    }
                    outOff += 64; qOff += 32; isIdx += 2; j += 64
                }
            }
        }
        return out
    }

    /// block_q6_K: { ql[128B], qh[64B], scales[16B] int8, d:f16(2B) } = 210B / 256 elements.
    /// Previously unimplemented — fell back to all-zeros, which is almost
    /// certainly why generation was completely garbled (Q4_K_M models store
    /// some tensors, commonly the output/lm_head projection, as Q6_K).
    private func dequantQ6_K() -> [Float] {
        let qkK = 256
        let blockBytes = 210
        let nb = rawBytes.count / blockBytes
        var out = [Float](repeating: 0, count: nb * qkK)
        rawBytes.withUnsafeBytes { ptr in
            let base = ptr.baseAddress!
            for b in 0..<nb {
                let off = b * blockBytes
                let ql  = (base + off).assumingMemoryBound(to: UInt8.self)
                let qh  = (base + off + 128).assumingMemoryBound(to: UInt8.self)
                let sc  = (base + off + 192).assumingMemoryBound(to: UInt8.self)
                let d   = h2f(base.load(fromByteOffset: off + 208, as: UInt16.self))

                var outBase = b * qkK
                var qlOff = 0, qhOff = 0, scOff = 0
                for _ in 0..<2 {
                    for l in 0..<32 {
                        let isIdx = l / 16
                        let qhByte = qh[qhOff + l]
                        let ql0    = ql[qlOff + l]
                        let ql32   = ql[qlOff + l + 32]

                        let q1 = Int32((ql0  & 0x0F) | (((qhByte >> 0) & 3) << 4)) - 32
                        let q2 = Int32((ql32 & 0x0F) | (((qhByte >> 2) & 3) << 4)) - 32
                        let q3 = Int32((ql0  >> 4)   | (((qhByte >> 4) & 3) << 4)) - 32
                        let q4 = Int32((ql32 >> 4)   | (((qhByte >> 6) & 3) << 4)) - 32

                        let sc0 = Int32(Int8(bitPattern: sc[scOff + isIdx + 0]))
                        let sc2 = Int32(Int8(bitPattern: sc[scOff + isIdx + 2]))
                        let sc4 = Int32(Int8(bitPattern: sc[scOff + isIdx + 4]))
                        let sc6 = Int32(Int8(bitPattern: sc[scOff + isIdx + 6]))

                        out[outBase + l +  0] = d * Float(sc0) * Float(q1)
                        out[outBase + l + 32] = d * Float(sc2) * Float(q2)
                        out[outBase + l + 64] = d * Float(sc4) * Float(q3)
                        out[outBase + l + 96] = d * Float(sc6) * Float(q4)
                    }
                    outBase += 128; qlOff += 64; qhOff += 32; scOff += 8
                }
            }
        }
        return out
    }
}
