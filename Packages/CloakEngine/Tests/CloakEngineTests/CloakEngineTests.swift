import CoreGraphics
import Foundation
import Testing
@testable import CloakEngine

/// The converted model is not in source control. Tests that need it look for it in the
/// project's Model folder and are skipped when it is missing.
private let modelBase: URL? = {
    let url = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().deletingLastPathComponent()
        .appending(path: "Model/extractor_2")
    return FileManager.default.fileExists(atPath: url.path + ".json") ? url : nil
}()

/// A smooth synthetic square picture (no face needed for the optimiser itself).
private func syntheticFace(side: Int = 112) -> [Float] {
    var out = [Float](repeating: 0, count: side * side * 3)
    for y in 0 ..< side { for x in 0 ..< side {
        let i = (y * side + x) * 3
        out[i] = 128 + 90 * sin(Float(x) / 9)
        out[i + 1] = 128 + 80 * cos(Float(y) / 11)
        out[i + 2] = 128 + 60 * sin(Float(x + y) / 15)
    } }
    return out
}

@Test func photoRoundTripDropsNothingVisible() throws {
    var px = [UInt8](repeating: 0, count: 8 * 6 * 4)
    for i in stride(from: 0, to: px.count, by: 4) { px[i] = UInt8(i % 256); px[i + 1] = 40; px[i + 2] = 200; px[i + 3] = 255 }
    let photo = Photo(width: 8, height: 6, pixels: px)
    let back = try Photo(data: photo.pngData())
    #expect(back.width == 8 && back.height == 6)
    #expect(back.pixels == px)
}

@Test func resizeKeepsFlatColour() {
    let flat = [Float](repeating: 77, count: 50 * 40 * 3)
    let r = ImageOps.resize(flat, w: 50, h: 40, to: 112, 112)
    #expect(r.allSatisfy { abs($0 - 77) < 0.01 })
}

@Test func rngIsDeterministic() {
    var a = SplitMix64(seed: 7), b = SplitMix64(seed: 7)
    #expect((0 ..< 5).map { _ in a.next() } == (0 ..< 5).map { _ in b.next() })
}

@Test(.enabled(if: modelBase != nil)) func embeddingIsUnitLength() async throws {
    let engine = try CloakEngine(weightsBase: modelBase!)
    let e = try await engine.embedding(ofFace: syntheticFace())
    #expect(e.count == 512)
    #expect(abs(e.map { $0 * $0 }.reduce(0, +) - 1) < 1e-3)
}

@Test(.enabled(if: modelBase != nil)) func cloakMovesEmbeddingWithinBudget() async throws {
    let engine = try CloakEngine(weightsBase: modelBase!)
    for strength in CloakStrength.allCases {
        let input = syntheticFace(side: engine.layout.context)
        let r = try await engine.cloakAligned(input, strength: strength)
        // No pixel changes by more than the strength's cap (no fallback past the budget either).
        let maxChange = zip(r.face, input).map { abs($0 - $1) }.max() ?? 0
        #expect(maxChange <= strength.maxChange + 0.01, "\(strength) changed a pixel by \(maxChange)")
        // Squared distance between unit vectors: 0 = same, 2 = unrelated. The cloak should go far.
        // Subtle (low) trades reach for looks since 0.3.0, so it only has to clear the weak line.
        let reach: Float = strength == .low ? 0.6 : 1
        #expect(r.distance > reach, "\(strength) reached only \(r.distance)")
        #expect(r.dssim <= strength.threshold * 1.1 + 1e-4, "\(strength) DSSIM \(r.dssim)")
    }
}
