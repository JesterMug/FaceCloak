import Foundation
import MetalPerformanceShadersGraph

/// How hard to push. Mirrors the reference "low / mid / high" modes:
/// a DSSIM budget, a step count and an Adadelta learning rate.
public enum CloakStrength: String, CaseIterable, Sendable, Codable, Identifiable {
    case low, mid, high
    public var id: String { rawValue }

    public var threshold: Float {
        switch self { case .low: 0.004; case .mid: 0.012; case .high: 0.017 }
    }
    public var steps: Int {
        switch self { case .low: 80; case .mid: 100; case .high: 150 }
    }
    public var learningRate: Float {
        switch self { case .low: 25; case .mid: 20; case .high: 15 }
    }
    /// Largest change to any pixel and channel, in 0...255 levels, at the working resolution.
    /// The reference allows 15 at every strength. On large faces the change is scaled up into
    /// broad patches of light and shade, and 15 levels there reads as a change of face shape,
    /// which DSSIM barely notices. So each strength gets its own cap. Since 0.3.0 the change is
    /// also smoothed, mostly brightening, and kept out of the zones where shade reads as age
    /// (see `AgeMask`), so these caps can sit a little higher than 0.2.0's 4/6/10.
    public var maxChange: Float {
        if let v = ProcessInfo.processInfo.environment["FACECLOAK_LIMIT_\(rawValue.uppercased())"].flatMap(Float.init) { return v }
        return switch self { case .low: 8; case .mid: 11; case .high: 15 }
    }
}

public struct CloakProgress: Sendable {
    public let step: Int
    public let totalSteps: Int
    public let dssim: Float
    public let featureDistance: Float
}

/// Fawkes' optimisation loop (maximise mode): Adadelta in tanh space, with the
/// feature weight doubled or halved to keep DSSIM near the budget, keeping the
/// best result that stays within 1.1x the budget.
struct CloakOptimizer {
    static let penalty: Float = 1e6   // reference CLI default for "sd"

    struct Result {
        var cloaked: [Float]      // working square, CxCx3, 0...255
        var featureDistance: Float
        var dssim: Float
    }

    let net: FaceNetGraph
    let strength: CloakStrength
    var seed: UInt64 = 0x5EED
    /// The loop is sensitive to its random start. A run takes a second or two on the GPU,
    /// so try a few starts and keep the best. (The reference does one.)
    var attempts = 3

    /// `mask`: C x C, where the change may go (0...1). Nil = the layout's default.
    func run(face: [Float], mask: [Float]? = nil, progress: (CloakProgress) -> Void,
             isCancelled: () -> Bool) throws -> Result {
        let side = NSNumber(value: net.context)
        let maskData = net.tensorData(mask ?? net.layout.maskValues(), shape: [1, side, side, 2])
        let envSeed = ProcessInfo.processInfo.environment["FACECLOAK_SEED"].flatMap { UInt64($0) }
        let envAttempts = ProcessInfo.processInfo.environment["FACECLOAK_ATTEMPTS"].flatMap { Int($0) }
        let count = max(1, envAttempts ?? attempts)
        var best: Result?
        for a in 0 ..< count {
            let r = try runOnce(face: face, mask: maskData, seed: (envSeed ?? seed) &+ UInt64(a),
                                isCancelled: isCancelled) { p in
                progress(CloakProgress(step: a * strength.steps + p.step, totalSteps: count * strength.steps,
                                       dssim: p.dssim, featureDistance: p.featureDistance))
            }
            if best == nil || r.featureDistance > best!.featureDistance { best = r }
        }
        return best!
    }

    private func runOnce(face: [Float], mask: MPSGraphTensorData, seed: UInt64, isCancelled: () -> Bool,
                         progress: (CloakProgress) -> Void) throws -> Result {
        let n = face.count
        let c = FaceNetGraph.tanhConstant
        let sourceTanh = face.map { atanh(($0 / 255 - 0.5) * c) }
        let side = NSNumber(value: net.context)
        let sourceTanhData = net.tensorData(sourceTanh, shape: [1, side, side, 3])
        let sourceRaw = sourceTanh.map { (tanh($0) / c + 0.5) * 255 }
        let sourceEmbedding = net.viewEmbeddings(of: sourceRaw)
        let embeddingData = net.tensorData(sourceEmbedding, shape: [NSNumber(value: net.layout.views.count), 512])

        var rng = SplitMix64(seed: seed)
        var modifier = (0 ..< n).map { _ in Float.random(in: -1 ... 1, using: &rng) * 1e-4 }

        // Adadelta (rho 0.95, epsilon 1e-7), as in Keras.
        let rho: Float = 0.95, eps: Float = 1e-7, lr = strength.learningRate
        var accGrad = [Float](repeating: 0, count: n)
        var accDelta = [Float](repeating: 0, count: n)

        let th = strength.threshold
        let limit = net.layout.strengthLimits ? strength.maxChange : 15
        var featureWeight: Float = 1
        var outside: Float = 1
        var best = Result(cloaked: sourceRaw, featureDistance: 0, dssim: 0)

        let trace = ProcessInfo.processInfo.environment["FACECLOAK_TRACE"] != nil
        var t = Date()
        for it in 1 ... strength.steps {
            if isCancelled() { throw CloakError.cancelled }
            let r = net.step(modifier: modifier, sourceTanh: sourceTanhData, sourceEmbedding: embeddingData,
                             penalty: Self.penalty, featureWeight: featureWeight, threshold: th, limit: limit,
                             mask: mask)
            let g = r.gradient
            if trace {
                let gn = g.map { $0 * $0 }.reduce(0, +).squareRoot()
                print(String(format: "  it %3d loss %.4g dssim %.5f fd %.4f fw %.4g |g| %.3g  %.0f ms",
                             it, r.loss, r.dssim, r.featureDistance, featureWeight, gn, Date().timeIntervalSince(t) * 1000))
                t = Date()
            }
            for i in 0 ..< n {
                accGrad[i] = rho * accGrad[i] + (1 - rho) * g[i] * g[i]
                let d = -(accDelta[i] + eps).squareRoot() * g[i] / (accGrad[i] + eps).squareRoot()
                accDelta[i] = rho * accDelta[i] + (1 - rho) * d * d
                modifier[i] += lr * d
            }
            if it == 1 {
                for i in 0 ..< n { modifier[i] -= (g[i] > 0 ? 1 : (g[i] < 0 ? -1 : 0)) * 0.01 }
                // The reference swaps in a new variable here, so Adadelta starts over.
                accGrad = [Float](repeating: 0, count: n)
                accDelta = [Float](repeating: 0, count: n)
            }

            if r.dssim <= th * 0.9 && featureWeight <= 129 {
                featureWeight *= 2
                if outside == -1 { featureWeight = 1 }
                outside = 1
            } else if r.dssim >= th * 1.1 && featureWeight >= 1.0 / 129 {
                featureWeight /= 2
                if outside == 1 { featureWeight = 1 }
                outside = -1
            } else {
                featureWeight = 1
                outside = 0
            }
            if r.dssim <= th * 1.1 && r.featureDistance > best.featureDistance {
                best = Result(cloaked: r.cloaked, featureDistance: r.featureDistance, dssim: r.dssim)
            }
            progress(CloakProgress(step: it, totalSteps: strength.steps, dssim: r.dssim,
                                   featureDistance: r.featureDistance))
        }
        // No fallback past the budget: the reference keeps the last step when nothing within the
        // budget moved the face far (save_last_on_failed), which let Low spend up to ~4x its budget.
        // A strength never goes over its own budget. A weak result is reported as weak instead.
        best.cloaked = best.cloaked.map { min(max($0, 0), 255) }
        return best
    }
}

/// Small deterministic RNG so a given photo and strength always give the same cloak.
struct SplitMix64: RandomNumberGenerator {
    var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}
