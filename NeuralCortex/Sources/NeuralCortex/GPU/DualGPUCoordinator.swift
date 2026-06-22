// DualGPUCoordinator.swift — NeuralCortex
import Metal
import QuartzCore
import Foundation

public enum NCError: Error, CustomStringConvertible, Sendable {
    case gpuInit(String), gpuDispatch(String)
    case modelLoad(String), tokenizer(String), inference(String)

    public var description: String {
        switch self {
        case .gpuInit(let m):     return "GPU Init: \(m)"
        case .gpuDispatch(let m): return "GPU Dispatch: \(m)"
        case .modelLoad(let m):   return "Model Load: \(m)"
        case .tokenizer(let m):   return "Tokenizer: \(m)"
        case .inference(let m):   return "Inference: \(m)"
        }
    }
}

public final class NeuralDevice: @unchecked Sendable {
    public let device:       MTLDevice
    public let commandQueue: MTLCommandQueue
    public let library:      MTLLibrary
    public let name:         String
    public let index:        Int

    private var pipelineCache: [String: MTLComputePipelineState] = [:]

    init(device: MTLDevice, library: MTLLibrary, index: Int) throws {
        self.device  = device
        self.name    = device.name
        self.index   = index
        self.library = library
        guard let q  = device.makeCommandQueue() else {
            throw NCError.gpuInit("makeCommandQueue failed on \(device.name)")
        }
        self.commandQueue = q
        Swift.print("  [GPU\(index)] \(device.name)")
    }

    func pipeline(named name: String) throws -> MTLComputePipelineState {
        if let p = pipelineCache[name] { return p }
        guard let fn = library.makeFunction(name: name) else {
            throw NCError.gpuInit("Kernel '\(name)' not found")
        }
        let p = try device.makeComputePipelineState(function: fn)
        pipelineCache[name] = p
        return p
    }

    func makeBuffer(bytes: UnsafeRawPointer, length: Int) -> MTLBuffer? {
        device.makeBuffer(bytes: bytes, length: length, options: .storageModeShared)
    }
    func makeBuffer(length: Int) -> MTLBuffer? {
        device.makeBuffer(length: length, options: .storageModeShared)
    }
    func buffer(floats: [Float]) -> MTLBuffer? {
        floats.withUnsafeBytes { makeBuffer(bytes: $0.baseAddress!, length: $0.count) }
    }
    func buffer(data: Data) -> MTLBuffer? {
        data.withUnsafeBytes { makeBuffer(bytes: $0.baseAddress!, length: $0.count) }
    }
    func readFloats(_ buf: MTLBuffer, count: Int) -> [Float] {
        Array(UnsafeBufferPointer(
            start: buf.contents().assumingMemoryBound(to: Float.self),
            count: count))
    }
}

public actor DualGPUCoordinator {

    public private(set) var gpus: [NeuralDevice] = []
    nonisolated(unsafe) private var gpuSnapshot: [NeuralDevice] = []

    public var primaryGPU: NeuralDevice    { gpus[0] }
    public var secondaryGPU: NeuralDevice? { gpus.count > 1 ? gpus[1] : nil }

    public init() async throws {
        Swift.print("🧠 NeuralCortex — GPU Discovery")
        Swift.print("─────────────────────────────────────────")

        let devices = MTLCopyAllDevices()
            .filter { !$0.isLowPower && !$0.isRemovable }
            .sorted { !$0.isHeadless && $1.isHeadless }

        guard !devices.isEmpty else {
            throw NCError.gpuInit("No discrete Metal devices found")
        }

        for (i, dev) in devices.prefix(2).enumerated() {
            let lib = try await DualGPUCoordinator.compileLibrary(for: dev)
            gpus.append(try NeuralDevice(device: dev, library: lib, index: i))
        }
        gpuSnapshot = gpus

        if gpus.count >= 2 {
            Swift.print("  ✅ Pipeline-parallel: GPU0=\(gpus[0].name)  GPU1=\(gpus[1].name)")
        } else {
            Swift.print("  ⚠️  Single-GPU: \(gpus[0].name)")
        }
        Swift.print("─────────────────────────────────────────")
    }

    public nonisolated func gpu(forLayer layer: Int) -> NeuralDevice {
        gpuSnapshot.count > 1 ? gpuSnapshot[layer & 1] : gpuSnapshot[0]
    }

    @discardableResult
    public func dispatch(on dev: NeuralDevice, kernel: String,
                         buffers: [MTLBuffer?], threads: Int,
                         groupSize: Int = 64) async throws -> Double {
        let pso = try dev.pipeline(named: kernel)
        return try await withCheckedThrowingContinuation { cont in
            guard let cmd = dev.commandQueue.makeCommandBuffer(),
                  let enc = cmd.makeComputeCommandEncoder() else {
                cont.resume(throwing: NCError.gpuDispatch("\(kernel): command buffer")); return
            }
            enc.setComputePipelineState(pso)
            for (i, buf) in buffers.enumerated() { enc.setBuffer(buf, offset: 0, index: i) }
            let tgW  = min(groupSize, pso.maxTotalThreadsPerThreadgroup)
            enc.dispatchThreadgroups(
                MTLSize(width: (threads + tgW - 1) / tgW, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: tgW, height: 1, depth: 1))
            enc.endEncoding()
            cmd.addCompletedHandler { b in
                if let e = b.error { cont.resume(throwing: NCError.gpuDispatch("\(kernel): \(e)")) }
                else { cont.resume(returning: (b.gpuEndTime - b.gpuStartTime) * 1_000) }
            }
            cmd.commit()
        }
    }

    public func blit(from src: MTLBuffer, to dst: MTLBuffer) {
        memcpy(dst.contents(), src.contents(), min(src.length, dst.length))
    }

    private static func compileLibrary(for device: MTLDevice) async throws -> MTLLibrary {
        if let lib = device.makeDefaultLibrary() { return lib }
        var combined = ""
        for name in ["NeuralKernels", "NeuralKernesis"] {
            if let url = Bundle.module.url(forResource: name, withExtension: "metal"),
               let src = try? String(contentsOf: url) { combined += src + "\n" }
        }
        guard !combined.isEmpty else {
            throw NCError.gpuInit("No Metal shaders found for \(device.name)")
        }
        let opts = MTLCompileOptions()
        opts.fastMathEnabled = true
        opts.languageVersion = .version3_0
        return try await withCheckedThrowingContinuation { cont in
            device.makeLibrary(source: combined, options: opts) { lib, err in
                if let lib = lib { cont.resume(returning: lib) }
                else { cont.resume(throwing: NCError.gpuInit(err?.localizedDescription ?? "compile failed")) }
            }
        }
    }
}
