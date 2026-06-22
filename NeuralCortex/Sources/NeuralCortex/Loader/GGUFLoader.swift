// GGUFLoader.swift — NeuralCortex
// Loads GGUF model files and also defines the Tokenizer, FiringPattern,
// NeuronSampler, GenerationConfig, InferenceStats, and InferenceEngine —
// kept together to avoid duplicate-declaration drift across files.
import Foundation
import Accelerate

// ============================================================
// MARK: - GGUFLoader
// ============================================================

public final class GGUFLoader: Sendable {
    private let url:  URL
    private let data: Data

    public init(url: URL) throws {
        self.url = url
        let sz = (try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
        Swift.print("📂 \(url.lastPathComponent)  \(sz / 1_048_576) MB")
        self.data = try Data(contentsOf: url, options: .mappedIfSafe)
        Swift.print("   Mapped ✓")
    }

    public func load(gpuCoord: DualGPUCoordinator? = nil) throws -> (Cortex, NeuronTokenizer) {
        var pos = 0
        func u8()  -> UInt8  { let v = data[pos]; pos += 1; return v }
        func u32() -> UInt32 { let v = data.ld32(pos); pos += 4; return v }
        func u64() -> UInt64 { let v = data.ld64(pos); pos += 8; return v }
        func str() -> String {
            let n = Int(u64())
            let s = String(bytes: data[pos..<pos+n], encoding: .utf8) ?? ""
            pos += n; return s
        }

        guard u32() == 0x46554747 else { throw NCError.modelLoad("Not a GGUF file") }
        let version = u32()
        guard version >= 2 else { throw NCError.modelLoad("GGUF version < 2") }
        let tensorCount = Int(u64())
        let kvCount     = Int(u64())
        Swift.print("   GGUF v\(version) · \(tensorCount) tensors · \(kvCount) KV")

        enum GVal { case str(String), i(Int), f(Float), arr([GVal]), bool(Bool) }
        func readVal(_ t: UInt32) -> GVal {
            switch t {
            case 0, 1: pos += 1; return .i(0)
            case 2, 3: pos += 2; return .i(0)
            case 4:    return .i(Int(u32()))
            case 5:    return .i(Int(Int32(bitPattern: u32())))
            case 6:    return .f(Float(bitPattern: u32()))
            case 7:    return .bool(u8() != 0)
            case 8:    return .str(str())
            case 9:
                let et = u32(); let c = Int(u64())
                return .arr((0..<c).map { _ in readVal(et) })
            case 10, 11, 12: pos += 8; return .i(0)
            default: pos += 4; return .i(0)
            }
        }

        var meta: [String: GVal] = [:]
        for _ in 0..<kvCount {
            let k = str()
            meta[k] = readVal(u32())
        }

        // ── Build config ──────────────────────────────────────
        var cfg = CortexConfig()
        cfg.architecture = { if case .str(let s) = meta["general.architecture"] { return s }; return "llama" }()
        cfg.modelName    = { if case .str(let s) = meta["general.name"]         { return s }; return "Unknown" }()
        let pfx = cfg.architecture
        func mi(_ k: String) -> Int?   { if case .i(let v) = meta[k] { return v }; return nil }
        func mf(_ k: String) -> Float? { if case .f(let v) = meta[k] { return v }; return nil }
        cfg.dim       = mi("\(pfx).embedding_length")        ?? cfg.dim
        cfg.ffnDim    = mi("\(pfx).feed_forward_length")     ?? cfg.ffnDim
        cfg.nLayers   = mi("\(pfx).block_count")             ?? cfg.nLayers
        cfg.nHeads    = mi("\(pfx).attention.head_count")    ?? cfg.nHeads
        cfg.nKVHeads  = mi("\(pfx).attention.head_count_kv") ?? cfg.nKVHeads
        cfg.maxSeqLen = mi("\(pfx).context_length")          ?? cfg.maxSeqLen
        cfg.rmsEps    = mf("\(pfx).attention.layer_norm_rms_epsilon") ?? cfg.rmsEps
        cfg.ropeTheta = mf("\(pfx).rope.freq_base")          ?? cfg.ropeTheta
        cfg.bosToken  = mi("tokenizer.ggml.bos_token_id")    ?? cfg.bosToken
        cfg.eosToken  = mi("tokenizer.ggml.eos_token_id")    ?? cfg.eosToken
        if case .arr(let toks) = meta["tokenizer.ggml.tokens"] { cfg.vocabSize = toks.count }
        Swift.print("   \(cfg.summary)")

        // ── Tokenizer ─────────────────────────────────────────
        var tokStrings: [String] = []
        var tokScores:  [Float]  = []
        var mergesList: [String] = []
        if case .arr(let toks) = meta["tokenizer.ggml.tokens"] {
            tokStrings = toks.compactMap { if case .str(let s) = $0 { return s }; return nil }
        }
        if case .arr(let sc) = meta["tokenizer.ggml.scores"] {
            tokScores = sc.compactMap { if case .f(let v) = $0 { return v }; return nil }
        }
        if case .arr(let mg) = meta["tokenizer.ggml.merges"] {
            mergesList = mg.compactMap { if case .str(let s) = $0 { return s }; return nil }
        }
        let tokenizer = NeuronTokenizer(tokens: tokStrings,
                                        scores: tokScores.isEmpty ? nil : tokScores,
                                        merges: mergesList.isEmpty ? nil : mergesList,
                                        bosId: cfg.bosToken, eosId: cfg.eosToken)

        // ── Tensor infos ──────────────────────────────────────
        struct TInfo { let name: String; let shape: [Int]; let dtype: TensorDType; let offset: UInt64 }
        var tInfos: [TInfo] = []
        for _ in 0..<tensorCount {
            let tName = str()
            let nDims = Int(u32())
            var dims  = [Int]()
            for _ in 0..<nDims { dims.append(Int(u64())) }
            let dtype = TensorDType(rawValue: u32()) ?? .f32
            let off   = u64()
            tInfos.append(TInfo(name: tName, shape: dims.reversed(), dtype: dtype, offset: off))
        }
        pos = (pos + 31) & ~31
        let dataStart = pos

        // ── Load tensor bytes ─────────────────────────────────
        var tensors: [String: Tensor] = [:]
        for info in tInfos {
            let shape     = TensorShape(info.shape)
            let byteCount = Int(ceil(Double(shape.count) * info.dtype.bytesPerElement))
            let start     = dataStart + Int(info.offset)
            guard start + byteCount <= data.count else { continue }
            tensors[info.name] = Tensor(name: info.name, shape: shape, dtype: info.dtype,
                                        bytes: data[start..<start+byteCount])
        }
        Swift.print("   Loaded \(tensors.count)/\(tensorCount) tensors ✓")

        func get(_ keys: String...) -> Tensor? {
            for k in keys { if let t = tensors[k] { return t } }
            return nil
        }

        // ── Embedding, output norm, lm head ───────────────────
        let embT = get("token_embd.weight", "model.embed_tokens.weight")
            ?? Tensor.zeros(name: "embed", shape: TensorShape(cfg.vocabSize, cfg.dim))
        let outNormW = get("output_norm.weight", "model.norm.weight")
            ?? Tensor.zeros(name: "out_norm", shape: TensorShape(cfg.dim))
        let lmHeadW = get("output.weight", "lm_head.weight") ?? embT

        let outputNorm = NormNeuron(name: "output_norm", layer: cfg.nLayers,
                                    weight: outNormW, eps: cfg.rmsEps)
        let lmHead = Synapse(name: "lm_head", tensor: lmHeadW)

        // ── Transformer blocks ─────────────────────────────────
        var clusters: [NeuralCluster] = []
        for i in 0..<cfg.nLayers {
            let b = "blk.\(i)"
            let npW  = get("\(b).attn_norm.weight", "\(b).attention_norm.weight")
                ?? Tensor.zeros(name: "\(b).np", shape: TensorShape(cfg.dim))
            let npoW = get("\(b).ffn_norm.weight")
                ?? Tensor.zeros(name: "\(b).npo", shape: TensorShape(cfg.dim))
            let wQT = get("\(b).attn_q.weight", "\(b).attention.wq.weight")
                ?? Tensor.zeros(name: "\(b).wQ", shape: TensorShape(cfg.nHeads*cfg.headDim, cfg.dim))
            let wKT = get("\(b).attn_k.weight", "\(b).attention.wk.weight")
                ?? Tensor.zeros(name: "\(b).wK", shape: TensorShape(cfg.nKVHeads*cfg.headDim, cfg.dim))
            let wVT = get("\(b).attn_v.weight", "\(b).attention.wv.weight")
                ?? Tensor.zeros(name: "\(b).wV", shape: TensorShape(cfg.nKVHeads*cfg.headDim, cfg.dim))
            let wOT = get("\(b).attn_output.weight", "\(b).attention.wo.weight")
                ?? Tensor.zeros(name: "\(b).wO", shape: TensorShape(cfg.dim, cfg.nHeads*cfg.headDim))
            let wGT = get("\(b).ffn_gate.weight", "\(b).feed_forward.w1.weight")
                ?? Tensor.zeros(name: "\(b).gate", shape: TensorShape(cfg.ffnDim, cfg.dim))
            let wUT = get("\(b).ffn_up.weight", "\(b).feed_forward.w3.weight")
                ?? Tensor.zeros(name: "\(b).up", shape: TensorShape(cfg.ffnDim, cfg.dim))
            let wDT = get("\(b).ffn_down.weight", "\(b).feed_forward.w2.weight")
                ?? Tensor.zeros(name: "\(b).down", shape: TensorShape(cfg.dim, cfg.ffnDim))

            let cluster = NeuralCluster(
                index: i, config: cfg,
                normPre: NormNeuron(name: "\(b).np", layer: i, weight: npW, eps: cfg.rmsEps),
                attention: AttentionNeuron(
                    layer: i, config: cfg,
                    wQ: Synapse(name: "\(b).wQ", tensor: wQT),
                    wK: Synapse(name: "\(b).wK", tensor: wKT),
                    wV: Synapse(name: "\(b).wV", tensor: wVT),
                    wO: Synapse(name: "\(b).wO", tensor: wOT)),
                normPost: NormNeuron(name: "\(b).npo", layer: i, weight: npoW, eps: cfg.rmsEps),
                ffn: FFNNeuron(
                    layer: i,
                    wGate: Synapse(name: "\(b).gate", tensor: wGT),
                    wUp:   Synapse(name: "\(b).up",   tensor: wUT),
                    wDown: Synapse(name: "\(b).down", tensor: wDT))
            )
            clusters.append(cluster)
            if (i+1) % 8 == 0 || i == cfg.nLayers-1 {
                Swift.print("   Clusters: \(i+1)/\(cfg.nLayers)")
            }
        }

        let cortex = Cortex(config: cfg, clusters: clusters,
                            tokenEmbedding: embT, outputNorm: outputNorm,
                            lmHead: lmHead, gpuCoord: gpuCoord)
        return (cortex, tokenizer)
    }
}

private extension Data {
    func ld32(_ o: Int) -> UInt32 { withUnsafeBytes { $0.load(fromByteOffset: o, as: UInt32.self) } }
    func ld64(_ o: Int) -> UInt64 { withUnsafeBytes { $0.load(fromByteOffset: o, as: UInt64.self) } }
}

// ============================================================
// MARK: - NeuronTokenizer
// ============================================================

public final class NeuronTokenizer: Sendable {
    private let vocab:   [String: Int]
    private let idToTok: [Int: String]
    private let merges:  [(String, String)]
    public  let bosId:   Int
    public  let eosId:   Int
    private let isSP:    Bool

    public var size: Int { vocab.count }

    public init(tokens: [String], scores: [Float]?, merges: [String]?,
                bosId: Int = 1, eosId: Int = 2) {
        self.bosId = bosId; self.eosId = eosId
        var v = [String: Int](); var id = [Int: String]()
        for (i, t) in tokens.enumerated() { v[t] = i; id[i] = t }
        self.vocab = v; self.idToTok = id
        self.isSP  = tokens.contains { $0.hasPrefix("▁") }
        self.merges = merges?.compactMap { line -> (String, String)? in
            let p = line.split(separator: " ", maxSplits: 1)
            guard p.count == 2 else { return nil }
            return (String(p[0]), String(p[1]))
        } ?? []
        Swift.print("  [Tokenizer] vocab=\(tokens.count) style=\(self.isSP ? "SentencePiece" : "BPE") bos=\(bosId) eos=\(eosId)")
    }

    public func encode(_ text: String, addBOS: Bool = true) -> [Int] {
        var ids = addBOS ? [bosId] : []
        let prep = isSP ? "▁" + text.replacingOccurrences(of: " ", with: "▁") : text
        ids += merges.isEmpty ? fallback(prep) : bpe(prep)
        return ids
    }

    public func decode(id: Int) -> String {
        guard let t = idToTok[id] else { return "" }
        if isSP { return t.replacingOccurrences(of: "▁", with: " ") }
        if t.hasPrefix("<0x") && t.hasSuffix(">"),
           let b = UInt8(t.dropFirst(3).dropLast(), radix: 16) {
            return String(bytes: [b], encoding: .utf8) ?? t
        }
        return t
    }

    public func decode(ids: [Int]) -> String { ids.map { decode(id: $0) }.joined() }
    public func isSpecial(_ id: Int) -> Bool { id == bosId || id == eosId }

    private func bpe(_ text: String) -> [Int] {
        var syms = text.map { String($0) }
        // Tuples can't be Dictionary keys — use a null-separated String key.
        let mergeIdx: [String: Int] = Dictionary(
            uniqueKeysWithValues: merges.enumerated().map {
                ("\($0.element.0)\u{0}\($0.element.1)", $0.offset)
            })
        var changed = true
        while changed {
            changed = false
            var i = 0
            while i < syms.count - 1 {
                let key = "\(syms[i])\u{0}\(syms[i+1])"
                if mergeIdx[key] != nil {
                    syms[i] += syms[i+1]
                    syms.remove(at: i+1)
                    changed = true
                } else { i += 1 }
            }
        }
        return syms.map { vocab[$0] ?? 0 }
    }

    private func fallback(_ text: String) -> [Int] {
        var res = [Int]()
        var rem = text[text.startIndex...]
        while !rem.isEmpty {
            var matched = false
            for len in stride(from: min(rem.count, 32), through: 1, by: -1) {
                let end = rem.index(rem.startIndex, offsetBy: len)
                let sub = String(rem[..<end])
                if let id = vocab[sub] { res.append(id); rem = rem[end...]; matched = true; break }
            }
            if !matched { res.append(0); rem = rem.dropFirst() }
        }
        return res
    }
}

// ============================================================
// MARK: - FiringPattern + NeuronSampler
// ============================================================

public struct FiringPattern: Sendable {
    public var temperature:   Float = 0.8
    public var topK:          Int   = 40
    public var topP:          Float = 0.95
    public var minP:          Float = 0.05
    public var repeatPenalty: Float = 1.1
    public var repeatLastN:   Int   = 64
    public var greedy:        Bool  = false
    public init() {}

    public static var creative:      FiringPattern { var p = FiringPattern(); p.temperature = 1.0; return p }
    public static var balanced:      FiringPattern { FiringPattern() }
    public static var precise:       FiringPattern { var p = FiringPattern(); p.temperature = 0.2; p.topK = 10; return p }
    public static var deterministic: FiringPattern { var p = FiringPattern(); p.greedy = true; return p }
}

public final class NeuronSampler: Sendable {
    public init() {}

    public func sample(logits: [Float], pattern: FiringPattern, history: [Int] = []) -> Int {
        if pattern.greedy { return logits.enumerated().max { $0.element < $1.element }!.offset }
        var l = penalty(logits, history: history, n: pattern.repeatLastN, p: pattern.repeatPenalty)
        let inv = pattern.temperature > 0 ? 1.0 / pattern.temperature : 1.0
        l = l.map { $0 * inv }
        var probs = softmax(l)
        if pattern.minP > 0 {
            let top = (probs.max() ?? 0) * pattern.minP
            probs = normalise(probs.map { $0 < top ? 0 : $0 })
        }
        if pattern.topK > 0 { probs = topK(probs, k: pattern.topK) }
        if pattern.topP < 1 { probs = topP(probs, p: pattern.topP) }
        return categorical(probs)
    }

    private func softmax(_ x: [Float]) -> [Float] {
        var mx: Float = -.greatestFiniteMagnitude
        vDSP_maxv(x, 1, &mx, vDSP_Length(x.count))
        var s = x.map { $0 - mx }
        var n = Int32(x.count)
        vvexpf(&s, s, &n)
        var sum: Float = 0
        vDSP_sve(s, 1, &sum, vDSP_Length(x.count))
        return s.map { $0 / sum }
    }
    private func normalise(_ x: [Float]) -> [Float] {
        let s = x.reduce(0, +)
        return s > 0 ? x.map { $0 / s } : x
    }
    private func topK(_ probs: [Float], k: Int) -> [Float] {
        guard k < probs.count else { return probs }
        let cut = probs.sorted(by: >)[k-1]
        return normalise(probs.map { $0 >= cut ? $0 : 0 })
    }
    private func topP(_ probs: [Float], p: Float) -> [Float] {
        let sorted = probs.sorted(by: >)
        var cum: Float = 0
        var cut = sorted.last!
        for v in sorted { cum += v; if cum >= p { cut = v; break } }
        return normalise(probs.map { $0 >= cut ? $0 : 0 })
    }
    private func penalty(_ l: [Float], history: [Int], n: Int, p: Float) -> [Float] {
        guard p != 1 else { return l }
        var out = l
        for id in Set(history.suffix(n)) {
            guard id < out.count else { continue }
            out[id] = out[id] > 0 ? out[id] / p : out[id] * p
        }
        return out
    }
    private func categorical(_ probs: [Float]) -> Int {
        let r = Float.random(in: 0..<1)
        var cum: Float = 0
        for (i, p) in probs.enumerated() { cum += p; if r <= cum { return i } }
        return probs.count - 1
    }
}

// ============================================================
// MARK: - GenerationConfig + InferenceStats
// ============================================================

public struct GenerationConfig: Sendable {
    public var maxNewTokens: Int           = 512
    public var pattern:      FiringPattern = .balanced
    public var systemPrompt: String?
    public var stopStrings:  [String]      = []
    public init() {}
}

public struct InferenceStats: Sendable {
    public var promptTokens: Int    = 0
    public var outputTokens: Int    = 0
    public var prefillMs:    Double = 0
    public var decodeMs:     Double = 0
    public var tokensPerSec: Double { Double(outputTokens) / max(decodeMs / 1_000, 0.001) }
    public init() {}
}

// ============================================================
// MARK: - InferenceEngine
// ============================================================

public final class InferenceEngine: Sendable {
    public let cortex:    Cortex
    public let tokenizer: NeuronTokenizer
    public let sampler:   NeuronSampler

    public init(cortex: Cortex, tokenizer: NeuronTokenizer) {
        self.cortex = cortex; self.tokenizer = tokenizer; self.sampler = NeuronSampler()
    }

    @discardableResult
    public func generate(prompt: String, config: GenerationConfig = GenerationConfig(),
                         stream: ((String) -> Void)? = nil) async -> (text: String, stats: InferenceStats) {
        var stats = InferenceStats()
        let full  = buildPrompt(user: prompt, system: config.systemPrompt)
        let ids   = tokenizer.encode(full, addBOS: true)
        stats.promptTokens = ids.count
        Swift.print("\n🔤 \(ids.count) prompt tokens")
        Swift.print("⚡ Prefilling…")

        let cache   = cortex.makeKVCache()
        let context = NeuronContext(kvCache: cache)
        context.ropeTheta = cortex.config.ropeTheta

        let t0 = Date()
        var logits = await cortex.prefill(tokenIds: ids, context: context)
        stats.prefillMs = -t0.timeIntervalSinceNow * 1_000
        Swift.print("   \(String(format: "%.0f", stats.prefillMs)) ms prefill")

        context.isPrompt = false
        var output = ""
        var history = ids
        let t1 = Date()
        Swift.print("🧠 Generating…\n")

        for _ in 0..<config.maxNewTokens {
            let id   = sampler.sample(logits: logits, pattern: config.pattern, history: history)
            let text = tokenizer.decode(id: id)
            if id == tokenizer.eosId { break }
            if config.stopStrings.contains(where: { output.hasSuffix($0) }) { break }
            output += text; history.append(id); stats.outputTokens += 1
            stream?(text)
            Swift.print(text, terminator: "")
            fflush(stdout)
            logits = await cortex.forward(tokenId: id, context: context)
        }
        stats.decodeMs = -t1.timeIntervalSinceNow * 1_000
        Swift.print("\n\n📊 \(stats.outputTokens) tokens · \(String(format: "%.1f", stats.tokensPerSec)) tok/s · \(String(format: "%.0f", stats.prefillMs + stats.decodeMs)) ms total")
        return (output, stats)
    }

    public actor ChatSession {
        private let engine: InferenceEngine
        private var history: [(String, String)] = []
        public var config: GenerationConfig

        public init(engine: InferenceEngine, config: GenerationConfig) {
            self.engine = engine; self.config = config
        }
        public func chat(_ msg: String) async -> String {
            history.append(("user", msg))
            let prompt = engine.buildChatPrompt(history: history)
            let (reply, _) = await engine.generate(prompt: prompt, config: config)
            history.append(("assistant", reply))
            return reply
        }
        public func reset() { history.removeAll() }
    }

    public func startChat(config: GenerationConfig = GenerationConfig()) -> ChatSession {
        ChatSession(engine: self, config: config)
    }

    func buildPrompt(user: String, system: String?) -> String {
        switch cortex.config.architecture {
        case "llama", "mistral":
            if let s = system { return "[INST] <<SYS>>\n\(s)\n<</SYS>>\n\n\(user) [/INST]" }
            return "[INST] \(user) [/INST]"
        case "phi3":
            return "<|system|>\n\(system ?? "You are a helpful assistant.")<|end|>\n<|user|>\n\(user)<|end|>\n<|assistant|>"
        case "gemma":
            return "<start_of_turn>user\n\(user)<end_of_turn>\n<start_of_turn>model\n"
        default:
            return user
        }
    }

    func buildChatPrompt(history: [(String, String)]) -> String {
        history.map { (role, content) in
            (cortex.config.architecture == "llama" || cortex.config.architecture == "mistral")
                ? (role == "user" ? "[INST] \(content) [/INST]" : " \(content) </s>")
                : "\(role): \(content)\n"
        }.joined()
    }
}
