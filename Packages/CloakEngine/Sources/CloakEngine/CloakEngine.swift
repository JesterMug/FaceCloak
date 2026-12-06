import CoreGraphics
import Foundation
import Vision

/// Where the face is and which square around it was cloaked.
public struct FaceRegion: Sendable, CustomStringConvertible {
    /// The detected face box, in photo pixels (origin top left).
    public let x: Int, y: Int, width: Int, height: Int
    /// The working square in photo pixels. It may reach past the photo's edges.
    let squareX: Int, squareY: Int, squareSide: Int
    public var rect: CGRect { CGRect(x: x, y: y, width: width, height: height) }
    public var description: String { "\(width)x\(height)@\(x),\(y)" }
}

public struct CloakResult: Sendable {
    public let original: Photo
    public let cloaked: Photo
    public let faceRect: FaceRegion
    public let strength: CloakStrength
    /// Squared embedding distance the optimiser reached (averaged over its views). 0 = same, 2 = unrelated.
    public let optimizedFeatureDistance: Float
    /// Structural dissimilarity of the working square (0 = identical).
    public let dssim: Float
    /// Cosine similarity of the face embedding before and after, on a reference-style crop of the same box.
    public let cropCosine: Float
    /// Squared embedding distance after saving the full-size 8-bit photo, finding the face again
    /// and cropping it the reference way.
    public let roundTripDistance: Float?
    public let seconds: Double
    /// The change made to the photo, brightened 10x around mid-grey so it can be seen.
    public let changes: Photo

    public func pngData() throws -> Data { try cloaked.pngData() }

    /// How alike the face model finds the saved photo and the original: cosine similarity,
    /// from the round trip when the face was found again. 1 = unchanged.
    public var matchScore: Float {
        roundTripDistance.map { 1 - $0 / 2 } ?? cropCosine
    }

    /// The cloak stayed within its budget but barely moved the face. Shown as weak protection
    /// rather than quietly spending more than the strength allows.
    public var isWeak: Bool { matchScore >= 0.6 }
}

/// Fully on-device face cloaking. One instance holds the GPU graph, so make one and reuse it.
public actor CloakEngine {
    static let margin = 30   // pixels of padding around the face box in the reference crop
    private let net: FaceNetGraph
    public nonisolated let layout: CloakLayout

    public init(weightsBase: URL, layout: CloakLayout = .robust) throws {
        let weights = try ExtractorWeights(base: weightsBase)
        self.layout = layout
        net = try FaceNetGraph(weights: weights, layout: layout)
    }

    /// Looks for the bundled model (`extractor_2.json` / `.bin`) in `bundle`.
    public init(bundle: Bundle, layout: CloakLayout = .robust) throws {
        guard let url = bundle.url(forResource: "extractor_2", withExtension: "json", subdirectory: "Model")
            ?? bundle.url(forResource: "extractor_2", withExtension: "json") else {
            throw CloakError.graphBuild("model file missing from the app")
        }
        try self.init(weightsBase: url.deletingPathExtension(), layout: layout)
    }

    public func loadPhoto(_ url: URL) throws -> Photo {
        try Photo(data: Data(contentsOf: url))
    }

    /// Embedding of one aligned 112x112 face (HWC, 0...255).
    public func embedding(ofFace face: [Float]) throws -> [Float] {
        Self.assertOffMain()
        return net.embedding(of: face)
    }

    // MARK: Face finding

    public nonisolated func detectFace(_ photo: Photo) async throws -> CGRect {
        try await Self.detectFace(photo)
    }

    /// The largest face in the photo, in pixel coordinates with the origin at the top left.
    /// Needs no model, so it also works where cloaking does not.
    public static func detectFace(_ photo: Photo) async throws -> CGRect {
        let request = DetectFaceRectanglesRequest()
        let faces = try await request.perform(on: photo.cgImage)
        let size = CGSize(width: photo.width, height: photo.height)
        let rects = faces.map { $0.boundingBox.toImageCoordinates(size, origin: .upperLeft) }
            .filter { $0.width >= 30 && $0.height >= 30 }
        guard let best = rects.max(by: { $0.width * $0.height < $1.width * $1.height }) else {
            throw CloakError.noFace
        }
        return best
    }

    // MARK: Squares and crops

    /// The face box clipped to the photo, and the working square for `layout`.
    func region(for rect: CGRect, in photo: Photo, layout: CloakLayout) -> FaceRegion {
        let x0 = max(0, Int(rect.minX.rounded())), y0 = max(0, Int(rect.minY.rounded()))
        let x1 = min(photo.width, Int(rect.maxX.rounded())), y1 = min(photo.height, Int(rect.maxY.rounded()))
        let w = x1 - x0, h = y1 - y0
        let side: Int, sx: Int, sy: Int
        if layout.contextScale > 0 {
            side = Int((Double(max(w, h)) * layout.contextScale).rounded())
            sx = x0 + w / 2 - side / 2
            sy = y0 + h / 2 - side / 2
        } else {
            // Reference: longest side plus a margin, face centred.
            side = max(w, h) + Self.margin
            sx = x0 - (side - w) / 2
            sy = y0 - (side - h) / 2
        }
        return FaceRegion(x: x0, y: y0, width: w, height: h, squareX: sx, squareY: sy, squareSide: side)
    }

    /// The working square scaled to `size` (HWC, 0...255). Outside the face box (reference) or outside
    /// the photo (robust), it is filled with the mean colour, as the reference does.
    func square(_ photo: Photo, _ r: FaceRegion, size: Int, faceOnly: Bool) -> [Float] {
        let s = r.squareSide
        func inside(_ px: Int, _ py: Int) -> Bool {
            if faceOnly { return px >= r.x && px < r.x + r.width && py >= r.y && py < r.y + r.height }
            return px >= 0 && px < photo.width && py >= 0 && py < photo.height
        }
        var mean: [Float] = [0, 0, 0]
        var count: Float = 0
        for row in 0 ..< s { for col in 0 ..< s {
            let px = r.squareX + col, py = r.squareY + row
            guard inside(px, py) else { continue }
            let p = (py * photo.width + px) * 4
            for c in 0 ..< 3 { mean[c] += Float(photo.pixels[p + c]) }
            count += 1
        } }
        mean = mean.map { $0 / max(count, 1) }
        var sq = [Float](repeating: 0, count: s * s * 3)
        for row in 0 ..< s { for col in 0 ..< s {
            let px = r.squareX + col, py = r.squareY + row
            let d = (row * s + col) * 3
            if inside(px, py) {
                let p = (py * photo.width + px) * 4
                for c in 0 ..< 3 { sq[d + c] = Float(photo.pixels[p + c]) }
            } else {
                for c in 0 ..< 3 { sq[d + c] = mean[c] }
            }
        } }
        return ImageOps.resize(sq, w: s, h: s, to: size, size).map { min(max($0, 0), 255) }
    }

    /// The reference crop of a face: box plus a 30 pixel margin, mean-filled, 112x112.
    /// Used to measure results the same way whatever layout cloaked them.
    func referenceCrop(_ photo: Photo, _ rect: CGRect) -> [Float] {
        square(photo, region(for: rect, in: photo, layout: .reference), size: 112, faceOnly: true)
    }

    public func alignedFace(_ photo: Photo) async throws -> [Float] {
        referenceCrop(photo, try await detectFace(photo))
    }

    // MARK: Cloaking

    /// Runs only the optimiser on a ready working square (C x C x 3, C = layout.context).
    /// For tests and the reference comparison.
    public func cloakAligned(_ square: [Float], strength: CloakStrength) throws -> (face: [Float], distance: Float, dssim: Float) {
        Self.assertOffMain()
        let r = try CloakOptimizer(net: net, strength: strength).run(face: square, progress: { _ in }, isCancelled: { false })
        return (r.cloaked, r.featureDistance, r.dssim)
    }

    /// Debug: one optimiser step's loss, gradient, DSSIM and feature distance for a given modifier.
    public func gradientCheck(face: [Float], modifier: [Float], featureWeight: Float, threshold: Float)
        -> (loss: Float, gradient: [Float], dssim: Float, distance: Float) {
        let c = FaceNetGraph.tanhConstant
        let side = NSNumber(value: net.context)
        let st = face.map { atanh(($0 / 255 - 0.5) * c) }
        let raw = st.map { (tanh($0) / c + 0.5) * 255 }
        let e = net.viewEmbeddings(of: raw)
        let r = net.step(modifier: modifier, sourceTanh: net.tensorData(st, shape: [1, side, side, 3]),
                         sourceEmbedding: net.tensorData(e, shape: [NSNumber(value: net.layout.views.count), 512]),
                         penalty: CloakOptimizer.penalty, featureWeight: featureWeight, threshold: threshold, limit: 15,
                         mask: net.tensorData(net.layout.maskValues(), shape: [1, side, side, 2]))
        return (r.loss, r.gradient, r.dssim, r.featureDistance)
    }

    public func cloak(_ photo: Photo, strength: CloakStrength,
                      progress: @Sendable (CloakProgress) -> Void = { _ in }) async throws -> CloakResult {
        let start = Date()
        let rect = try await detectFace(photo)
        Self.assertOffMain()
        let r = region(for: rect, in: photo, layout: layout)
        let c = layout.context
        let source = square(photo, r, size: c, faceOnly: layout.pasteInsideFaceOnly)

        let mask = await changeMask(photo, rect: rect, region: r)
        let optimizer = CloakOptimizer(net: net, strength: strength)
        let best = try optimizer.run(face: source, mask: mask, progress: progress, isCancelled: { Task.isCancelled })

        // Scale the change back up to the square's size in photo pixels and add it.
        let deltaSmall = zip(best.cloaked, source).map { $0 - $1 }
        let s = r.squareSide
        // Scaling up can ring past the cap at sharp edges, so clamp to the strength's limit again.
        let cap = layout.strengthLimits ? strength.maxChange : 15
        let delta = ImageOps.resize(deltaSmall, w: c, h: c, to: s, s).map { min(max($0, -cap), cap) }
        var px = photo.pixels
        for row in 0 ..< s {
            for col in 0 ..< s {
                let ix = r.squareX + col, iy = r.squareY + row
                guard ix >= 0, ix < photo.width, iy >= 0, iy < photo.height else { continue }
                if layout.pasteInsideFaceOnly,
                   !(ix >= r.x && ix < r.x + r.width && iy >= r.y && iy < r.y + r.height) { continue }
                let d = (row * s + col) * 3
                let p = (iy * photo.width + ix) * 4
                for ch in 0 ..< 3 {
                    let v = Float(px[p + ch]) + delta[d + ch]
                    px[p + ch] = UInt8(min(max(v.rounded(), 0), 255))
                }
            }
        }
        let cloaked = Photo(width: photo.width, height: photo.height, pixels: px)
        var diff = [UInt8](repeating: 128, count: px.count)
        for i in stride(from: 0, to: px.count, by: 4) {
            for ch in 0 ..< 3 {
                let d = (Float(px[i + ch]) - Float(photo.pixels[i + ch])) * 10 + 128
                diff[i + ch] = UInt8(min(max(d, 0), 255))
            }
            diff[i + 3] = 255
        }
        let changes = Photo(width: photo.width, height: photo.height, pixels: diff)

        // Measure on the reference crop, before and after, so every layout is judged alike.
        let before = net.embedding(of: referenceCrop(photo, rect))
        let after = net.embedding(of: referenceCrop(cloaked, rect))
        let cosine = zip(before, after).map(*).reduce(0, +)

        // Honest check: find the face again in the saved 8-bit photo and measure it there.
        var roundTrip: Float?
        if let rect2 = try? await detectFace(cloaked) {
            let e2 = net.embedding(of: referenceCrop(cloaked, rect2))
            roundTrip = zip(before, e2).map { ($0 - $1) * ($0 - $1) }.reduce(0, +)
        }
        return CloakResult(original: photo, cloaked: cloaked, faceRect: r, strength: strength,
                           optimizedFeatureDistance: best.featureDistance, dssim: best.dssim,
                           cropCosine: cosine, roundTripDistance: roundTrip,
                           seconds: Date().timeIntervalSince(start), changes: changes)
    }

    /// Where the change may go: away from the zones that read as age, found with face landmarks.
    /// Falls back to the layout's plain oval when landmarks are not found. Nil for the reference layout.
    func changeMask(_ photo: Photo, rect: CGRect, region r: FaceRegion) async -> [Float]? {
        guard layout.faceMask, ProcessInfo.processInfo.environment["FACECLOAK_AGEMASK"] != "0" else { return nil }
        guard let lm = await FaceLandmarks.detect(in: photo, near: rect) else { return nil }
        return AgeMask.values(lm, square: r, context: layout.context)
    }

    /// Debug: the working square of a photo with the change mask drawn over it
    /// (dimmed and tinted red where the cloak may not change the photo).
    public func maskPreview(_ photo: Photo) async throws -> Photo {
        let rect = try await detectFace(photo)
        let r = region(for: rect, in: photo, layout: layout)
        let c = layout.context
        let mask = await changeMask(photo, rect: rect, region: r) ?? layout.maskValues()
        let s = r.squareSide
        // Channel 0: may brighten, 1: may darken. Shown: red where neither, amber where brighten only.
        let big = ImageOps.resize(stride(from: 0, to: mask.count, by: 2).flatMap { [mask[$0], mask[$0 + 1], 0] },
                                  w: c, h: c, to: s, s)
        var px = [UInt8](repeating: 0, count: s * s * 4)
        for row in 0 ..< s {
            for col in 0 ..< s {
                let ix = r.squareX + col, iy = r.squareY + row
                let o = (row * s + col) * 4
                px[o + 3] = 255
                guard ix >= 0, ix < photo.width, iy >= 0, iy < photo.height else { continue }
                let up = min(max(big[(row * s + col) * 3], 0), 1), down = min(max(big[(row * s + col) * 3 + 1], 0), 1)
                let p = (iy * photo.width + ix) * 4
                let tint: [Float] = [90 * (1 - down), 50 * (up - down), 0]
                for ch in 0 ..< 3 {
                    let v = Float(photo.pixels[p + ch]) * (0.45 + 0.55 * down) + max(tint[ch], 0)
                    px[o + ch] = UInt8(min(max(v, 0), 255))
                }
            }
        }
        return Photo(width: s, height: s, pixels: px)
    }

    static func assertOffMain() {
        #if DEBUG
        assert(pthread_main_np() == 0, "cloaking work must not run on the main thread")
        #endif
    }
}
