// swift-tools-version:5.10
import PackageDescription

let package = Package(
    name: "NotaRecorder",
    platforms: [.macOS("14.4")],   // first release with the complete process-tap API
    targets: [
        // Everything that can be tested without a menu bar.
        .target(name: "RecorderCore"),
        .executableTarget(name: "NotaRecorder", dependencies: ["RecorderCore"]),
        .testTarget(name: "RecorderCoreTests", dependencies: ["RecorderCore"]),
    ]
)
