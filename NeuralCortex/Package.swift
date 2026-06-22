// swift-tools-version: 5.10
import PackageDescription

let package = Package(
    name: "NeuralCortex",
    platforms: [.macOS(.v14)],
    products: [
        .executable(name: "NeuralCortex", targets: ["NeuralCortex"])
    ],
    dependencies: [],
    targets: [
        .executableTarget(
            name: "NeuralCortex",
            resources: [.process("GPU/Shaders")],
            swiftSettings: [
                .enableExperimentalFeature("StrictConcurrency"),
                .unsafeFlags(["-Onone", "-g"],
                             .when(configuration: .debug)),
                .unsafeFlags(["-O", "-whole-module-optimization"],
                             .when(configuration: .release))
            ],
            linkerSettings: [
                .linkedFramework("Metal"),
                .linkedFramework("MetalPerformanceShaders"),
                .linkedFramework("MetalPerformanceShadersGraph"),
                .linkedFramework("Accelerate"),
                .linkedFramework("Foundation"),
                .linkedFramework("QuartzCore"),
                .linkedFramework("IOKit")
            ]
        )
    ]
)
