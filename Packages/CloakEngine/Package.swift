// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "CloakEngine",
    platforms: [.macOS("27.0")],
    products: [
        .library(name: "CloakEngine", targets: ["CloakEngine"]),
        .executable(name: "cloak-cli", targets: ["cloak-cli"]),
    ],
    targets: [
        .target(
            name: "CloakEngine",
            swiftSettings: [.unsafeFlags(["-warnings-as-errors"])]
        ),
        .executableTarget(name: "cloak-cli", dependencies: ["CloakEngine"]),
        .testTarget(name: "CloakEngineTests", dependencies: ["CloakEngine"]),
    ]
)
