// AVXAccelerateEngine.swift — NeuralCortex
import Accelerate
import Foundation

public final class AVXAccelerateEngine: Sendable {
    public static let shared = AVXAccelerateEngine()
    private init() {}

    public func matVec(W: [Float], x: [Float], rows: Int, cols: Int) -> [Float] {
        var y = [Float](repeating: 0, count: rows)
        W.withUnsafeBufferPointer { wP in
            x.withUnsafeBufferPointer { xP in
                y.withUnsafeMutableBufferPointer { yP in
                    vDSP_mmul(wP.baseAddress!, 1, xP.baseAddress!, 1, yP.baseAddress!, 1,
                              vDSP_Length(rows), 1, vDSP_Length(cols))
                }
            }
        }
        return y
    }

    public func matMul(A: [Float], B: [Float], M: Int, K: Int, N: Int) -> [Float] {
        var C = [Float](repeating: 0, count: M * N)
        A.withUnsafeBufferPointer { aP in
            B.withUnsafeBufferPointer { bP in
                C.withUnsafeMutableBufferPointer { cP in
                    vDSP_mmul(aP.baseAddress!, 1, bP.baseAddress!, 1, cP.baseAddress!, 1,
                              vDSP_Length(M), vDSP_Length(N), vDSP_Length(K))
                }
            }
        }
        return C
    }

    public func rmsNorm(x: [Float], weight: [Float], eps: Float = 1e-5) -> [Float] {
        let n = x.count
        var ssq: Float = 0
        vDSP_svesq(x, 1, &ssq, vDSP_Length(n))
        var inv = 1.0 / sqrt(ssq / Float(n) + eps)
        var scaled = [Float](repeating: 0, count: n)
        vDSP_vsmul(x, 1, &inv, &scaled, 1, vDSP_Length(n))
        var out = [Float](repeating: 0, count: n)
        vDSP_vmul(scaled, 1, weight, 1, &out, 1, vDSP_Length(n))
        return out
    }

    public func silu(_ x: [Float]) -> [Float] {
        let n = x.count
        let neg = x.map { -$0 }
        var expNeg = [Float](repeating: 0, count: n)
        var n32 = Int32(n)
        vvexpf(&expNeg, neg, &n32)
        var one: Float = 1.0
        var denom = [Float](repeating: 0, count: n)
        vDSP_vsadd(expNeg, 1, &one, &denom, 1, vDSP_Length(n))
        var sigm = [Float](repeating: 0, count: n)
        vDSP_svdiv(&one, denom, 1, &sigm, 1, vDSP_Length(n))
        var out = [Float](repeating: 0, count: n)
        vDSP_vmul(x, 1, sigm, 1, &out, 1, vDSP_Length(n))
        return out
    }

    public func softmax(_ x: [Float]) -> [Float] {
        var mx: Float = -.greatestFiniteMagnitude
        vDSP_maxv(x, 1, &mx, vDSP_Length(x.count))
        var shifted = x.map { $0 - mx }
        var n32 = Int32(x.count)
        vvexpf(&shifted, shifted, &n32)
        var sum: Float = 0
        vDSP_sve(shifted, 1, &sum, vDSP_Length(x.count))
        return shifted.map { $0 / sum }
    }

    public func add(_ a: [Float], _ b: [Float]) -> [Float] {
        var c = [Float](repeating: 0, count: a.count)
        vDSP_vadd(a, 1, b, 1, &c, 1, vDSP_Length(a.count))
        return c
    }

    public func dot(_ a: [Float], _ b: [Float]) -> Float {
        var r: Float = 0
        vDSP_dotpr(a, 1, b, 1, &r, vDSP_Length(a.count))
        return r
    }

    public func applyRoPE(x: inout [Float], offset: Int, nHeads: Int, headDim: Int,
                          seqLen: Int, theta: Float = 10_000.0) {
        for pos in 0..<seqLen {
            for h in 0..<nHeads {
                for pair in 0..<(headDim / 2) {
                    let angle = Float(pos + offset) / pow(theta, Float(pair*2) / Float(headDim))
                    let c = cos(angle), s = sin(angle)
                    let base = pos * nHeads * headDim + h * headDim + pair * 2
                    let x0 = x[base], x1 = x[base + 1]
                    x[base] = x0*c - x1*s
                    x[base + 1] = x0*s + x1*c
                }
            }
        }
    }

    public func scaledDotProductAttention(Q: [Float], K: [Float], V: [Float],
                                          seqLen: Int, kvLen: Int, nHeads: Int,
                                          headDim: Int) -> [Float] {
        let scale = 1.0 / sqrt(Float(headDim))
        var out   = [Float](repeating: 0, count: seqLen * nHeads * headDim)
        for h in 0..<nHeads {
            var scores = [Float](repeating: -1e9, count: seqLen * kvLen)
            for qp in 0..<seqLen {
                for kp in 0...min(qp, kvLen - 1) {
                    let qOff = qp * nHeads * headDim + h * headDim
                    let kOff = kp * nHeads * headDim + h * headDim
                    scores[qp*kvLen+kp] = dot(Array(Q[qOff..<qOff+headDim]),
                                              Array(K[kOff..<kOff+headDim])) * scale
                }
                let row  = Array(scores[qp*kvLen..<qp*kvLen+kvLen])
                let soft = softmax(row)
                scores.replaceSubrange(qp*kvLen..<qp*kvLen+kvLen, with: soft)
            }
            for qp in 0..<seqLen {
                for d in 0..<headDim {
                    var acc: Float = 0
                    for kp in 0..<kvLen {
                        acc += scores[qp*kvLen+kp] * V[kp*nHeads*headDim+h*headDim+d]
                    }
                    out[qp*nHeads*headDim+h*headDim+d] = acc
                }
            }
        }
        return out
    }
}
