// main.swift — NeuralCortex
// Top-level executable entry point. No @main attribute — this file
// itself IS the entry point per Swift's top-level-code convention.
import Foundation

// MARK: - Args

struct Args {
    var modelPath:     String?
    var prompt:        String?
    var systemPrompt:  String?
    var temperature:   Float  = 0.8
    var topK:          Int    = 40
    var topP:          Float  = 0.95
    var repeatPenalty: Float  = 1.1
    var maxTokens:     Int    = 512
    var greedy:        Bool   = false
    var noGPU:         Bool   = false
    var chatMode:      Bool   = true

    static func parse() -> Args {
        var a    = Args()
        var argv = ArraySlice(CommandLine.arguments.dropFirst())
        while !argv.isEmpty {
            switch argv.removeFirst() {
            case "--model":          a.modelPath     = argv.popFirst()
            case "--prompt":         a.prompt        = argv.popFirst(); a.chatMode = false
            case "--system":         a.systemPrompt  = argv.popFirst()
            case "--temp":           a.temperature   = Float(argv.popFirst() ?? "") ?? 0.8
            case "--top-k":          a.topK          = Int(argv.popFirst()   ?? "") ?? 40
            case "--top-p":          a.topP          = Float(argv.popFirst() ?? "") ?? 0.95
            case "--repeat-penalty": a.repeatPenalty = Float(argv.popFirst() ?? "") ?? 1.1
            case "--max-tokens":     a.maxTokens     = Int(argv.popFirst()   ?? "") ?? 512
            case "--greedy":         a.greedy        = true
            case "--no-gpu":         a.noGPU         = true
            case "--chat":           a.chatMode      = true
            case "--help", "-h":     printHelp(); exit(0)
            default:                 break
            }
        }
        return a
    }
}

func printHelp() {
    print("""
    ┌──────────────────────────────────────────────────────────┐
    │  NeuralCortex · Dual FirePro D700 · Intel Xeon AVX       │
    └──────────────────────────────────────────────────────────┘
    Usage: NeuralCortex --model <path.gguf> [options]

      --model  <path>       .gguf model file  (required)
      --prompt <text>       Single prompt (non-interactive)
      --system <text>       System prompt prefix
      --temp   <float>      Temperature        (default 0.8)
      --top-k  <int>        Top-K sampling     (default 40)
      --top-p  <float>      Nucleus sampling   (default 0.95)
      --repeat-penalty <f>  Repeat penalty     (default 1.1)
      --max-tokens <int>    Max new tokens     (default 512)
      --greedy              Greedy decoding
      --no-gpu              CPU-only (Accelerate/AVX)
      --help                Show this message
    """)
}

func printBanner() {
    print("""

    ╔══════════════════════════════════════════════════════════╗
    ║  NeuralCortex  ·  Biologically-inspired local LLM       ║
    ║  AMD FirePro D700 Dual GPU  ·  Intel Xeon AVX           ║
    ║  macOS Sonoma/Sequoia  ·  Swift 5.10                    ║
    ╚══════════════════════════════════════════════════════════╝
    """)
}

func printErr(_ msg: String) {
    FileHandle.standardError.write((msg + "\n").data(using: .utf8)!)
}

func run(args: Args, modelURL: URL) async throws {
    var gpuCoord: DualGPUCoordinator? = nil
    if !args.noGPU {
        do { gpuCoord = try await DualGPUCoordinator() }
        catch { print("⚠️  GPU init failed (\(error)) — CPU-only fallback") }
    } else {
        print("ℹ️  GPU disabled — CPU-only mode (Accelerate/AVX)")
    }

    print("📂 Loading model…")
    let loader = try GGUFLoader(url: modelURL)
    let (cortex, tokenizer) = try loader.load(gpuCoord: gpuCoord)

    // Warm the GPU weight-buffer cache now, while the user is reading the
    // banner — not silently on the first chat message. This is the fix for
    // the "5 minute preload" issue: weights get uploaded to GPU exactly once,
    // here, instead of being re-uploaded on every token afterward.
    await cortex.preloadWeights()

    var pattern           = FiringPattern()
    pattern.temperature   = args.temperature
    pattern.topK          = args.topK
    pattern.topP          = args.topP
    pattern.repeatPenalty = args.repeatPenalty
    pattern.greedy        = args.greedy

    var genConfig          = GenerationConfig()
    genConfig.maxNewTokens  = args.maxTokens
    genConfig.pattern       = pattern
    genConfig.systemPrompt  = args.systemPrompt

    let engine = InferenceEngine(cortex: cortex, tokenizer: tokenizer)

    if !args.chatMode, let prompt = args.prompt {
        _ = await engine.generate(prompt: prompt, config: genConfig)
    } else {
        await runChatLoop(engine: engine, config: genConfig)
    }
}

func runChatLoop(engine: InferenceEngine, config: GenerationConfig) async {
    let session = engine.startChat(config: config)
    print("""

    ┌──────────────────────────────────────────────────────────┐
    │  NeuralCortex · Interactive Chat                         │
    │  Commands: /reset  /stats  /quit                         │
    └──────────────────────────────────────────────────────────┘
    """)

    while true {
        print("You: ", terminator: ""); fflush(stdout)
        guard let line = readLine(strippingNewline: true), !line.isEmpty else { continue }

        switch line.lowercased() {
        case "/quit", "/q", "/exit":
            print("Bye!"); exit(0)
        case "/reset":
            await session.reset(); print("  [Context cleared]"); continue
        case "/stats":
            print("  Tokens generated : \(engine.cortex.totalTokensGenerated)")
            print("  Avg ms/token     : \(String(format: "%.1f", engine.cortex.averageTokenMs))")
            continue
        default: break
        }

        print("\nAssistant: ", terminator: ""); fflush(stdout)
        _ = await session.chat(line)
        print("\n")
    }
}

// MARK: - Entry point (top-level code; no @main)

printBanner()
let args = Args.parse()

guard let modelPath = args.modelPath else {
    printErr("Error: --model <path> is required. Run --help for usage.")
    exit(1)
}
let modelURL = URL(fileURLWithPath: (modelPath as NSString).expandingTildeInPath)
guard FileManager.default.fileExists(atPath: modelURL.path) else {
    printErr("Error: model file not found at \(modelPath)")
    exit(1)
}

Task.detached(priority: .userInitiated) {
    do { try await run(args: args, modelURL: modelURL) }
    catch { printErr("Fatal: \(error)") }
    exit(0)
}

dispatchMain()
