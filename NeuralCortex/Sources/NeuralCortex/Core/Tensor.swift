// Tensor.swift — NeuralCortex
import Foundation
import Accelerate

public enum TensorDType: UInt32, Sendable, Codable {
    case f32 = 0, f16 = 1
    case q4_0 = 2, q4_1 = 3
    case q5_0 = 6, q5_1 = 7
    case q8_0 = 8, q8_1 = 9
    case q4_K = 12, q6_K = 14

    public var bytesPerElement: Double {
        switch self {
        case .f32:           return 4.0
        case .f16:           return 2.0
        case .q4_0, .q4_1:  return 0.5625
        case .q5_0, .q5_1:  return 0.625
        case .q8_0, .q8_1:  return 1.0625
        case .q4_K:          return 0.5625
        case .q6_K:          return 0.75
        }
    }
    public var isQuantised: Bool { self != .f32 && self != .f16 }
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

    private func dequantQ4_K() -> [Float] {
        let sup = 256, sub = 32, nsub = sup / sub
        let bb  = 4 + 12 + sup / 2
        let nb  = rawBytes.count / bb
        var out = [Float](repeating: 0, count: nb * sup)
        rawBytes.withUnsafeBytes { ptr in
            let base = ptr.baseAddress!
            for b in 0..<nb {
                let off  = b * bb
                let d    = h2f(base.load(fromByteOffset: off,     as: UInt16.self))
                let dMin = h2f(base.load(fromByteOffset: off + 2, as: UInt16.self))
                let nib  = off + 16
                for s in 0..<nsub {
                    for i in 0..<(sub / 2) {
                        let byte  = (base + nib + s*(sub/2) + i).load(as: UInt8.self)
                        let base2 = b*sup + s*sub + i*2
                        out[base2]   = Float(byte & 0x0F) * d - dMin
                        out[base2+1] = Float(byte >> 4)   * d - dMin
                    }
                }
            }
        }
        return out
    }
}
