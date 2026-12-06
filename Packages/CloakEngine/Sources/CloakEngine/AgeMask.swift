import CoreGraphics
import Foundation
import Vision

/// The face landmarks FaceCloak uses, in photo pixels with the origin at the top left.
struct FaceLandmarks: Sendable {
    var leftEye: [CGPoint], rightEye: [CGPoint]
    var leftBrow: [CGPoint], rightBrow: [CGPoint]
    var nose: [CGPoint], outerLips: [CGPoint]

    /// Landmarks of the face that overlaps `rect` most, or nil if Vision finds none.
    static func detect(in photo: Photo, near rect: CGRect) async -> FaceLandmarks? {
        let request = DetectFaceLandmarksRequest()
        guard let faces = try? await request.perform(on: photo.cgImage) else { return nil }
        let size = CGSize(width: photo.width, height: photo.height)
        func overlap(_ f: FaceObservation) -> CGFloat {
            let r = f.boundingBox.toImageCoordinates(size, origin: .upperLeft).intersection(rect)
            return r.isNull ? 0 : r.width * r.height
        }
        guard let face = faces.max(by: { overlap($0) < overlap($1) }), overlap(face) > 0,
              let lm = face.landmarks else { return nil }
        func pts(_ r: FaceObservation.Landmarks2D.Region) -> [CGPoint] {
            r.pointsInImageCoordinates(size, origin: .upperLeft)
        }
        let result = FaceLandmarks(leftEye: pts(lm.leftEye), rightEye: pts(lm.rightEye),
                                   leftBrow: pts(lm.leftEyebrow), rightBrow: pts(lm.rightEyebrow),
                                   nose: pts(lm.nose), outerLips: pts(lm.outerLips))
        let all = [result.leftEye, result.rightEye, result.leftBrow, result.rightBrow, result.nose, result.outerLips]
        return all.allSatisfy({ $0.count >= 2 }) ? result : nil
    }
}

/// Where the cloak may brighten and where it may darken the photo, as soft masks over the
/// working square.
///
/// Small changes in some places read as age: shading under the eyes and in the tear troughs,
/// crow's feet, the smile lines from nose to mouth and the mouth corners, and lines across the
/// forehead and between the brows. Those read as age when they get darker. Slight brightening
/// there reads as light, not age. So in those zones the cloak may only brighten (at a share),
/// with soft edges, and elsewhere it may do both: cheeks, nose, lips, chin, jaw, brows, hair, ears and the
/// background near the face.
enum AgeMask {
    /// Mask values, C x C x 2 (may brighten, may darken), row-major, for working square `r`
    /// scaled to `c` pixels.
    static func values(_ lm: FaceLandmarks, square r: FaceRegion, context c: Int) -> [Float] {
        func centre(_ p: [CGPoint]) -> CGPoint {
            CGPoint(x: p.map(\.x).reduce(0, +) / CGFloat(p.count), y: p.map(\.y).reduce(0, +) / CGFloat(p.count))
        }
        func width(_ p: [CGPoint]) -> CGFloat { (p.map(\.x).max() ?? 0) - (p.map(\.x).min() ?? 0) }

        let eyes = [lm.leftEye, lm.rightEye]
        let ec = eyes.map(centre)
        let iod = max(hypot(ec[0].x - ec[1].x, ec[0].y - ec[1].y), 1)
        let feather = 0.25 * iod

        var zones: [(CGPoint) -> CGFloat] = []   // distance outside each zone, 0 inside

        // Eyes, lower lids, tear troughs and crow's feet: an oval from the brow line to the upper cheek.
        for (eye, c0) in zip(eyes, ec) {
            let ew = max(width(eye), 0.3 * iod)
            let cx = c0.x, cy = c0.y + 0.2 * ew, ax = 1.0 * ew, ay = 0.75 * ew
            zones.append { p in
                let t = hypot((p.x - cx) / ax, (p.y - cy) / ay)
                return max(t - 1, 0) * min(ax, ay)
            }
        }

        // Smile lines: from each side of the nose past the mouth corner, then down a little.
        let noseL = lm.nose.min(by: { $0.x < $1.x })!, noseR = lm.nose.max(by: { $0.x < $1.x })!
        let mouthL = lm.outerLips.min(by: { $0.x < $1.x })!, mouthR = lm.outerLips.max(by: { $0.x < $1.x })!
        for (wing, corner, s) in [(noseL, mouthL, CGFloat(-1)), (noseR, mouthR, CGFloat(1))] {
            let a = CGPoint(x: wing.x + s * 0.06 * iod, y: wing.y + 0.02 * iod)
            let b = CGPoint(x: corner.x + s * 0.10 * iod, y: corner.y)
            let d = CGPoint(x: corner.x + s * 0.05 * iod, y: corner.y + 0.30 * iod)
            let radius = 0.12 * iod
            zones.append { p in max(min(segment(p, a, b), segment(p, b, d)) - radius, 0) }
            zones.append { p in max(hypot(p.x - corner.x, p.y - corner.y) - 0.14 * iod, 0) }
        }

        // Forehead, above the brows, and the frown lines between them.
        let brows = lm.leftBrow + lm.rightBrow
        let browTop = brows.map(\.y).min()!
        let fx0 = brows.map(\.x).min()! - 0.15 * iod, fx1 = brows.map(\.x).max()! + 0.15 * iod
        let fy0 = browTop - 1.0 * iod, fy1 = browTop - 0.05 * iod
        zones.append { p in
            let dx = max(fx0 - p.x, p.x - fx1, 0), dy = max(fy0 - p.y, p.y - fy1, 0)
            return hypot(dx, dy)
        }
        let leftInner = (lm.leftBrow.max(by: { $0.x < $1.x })!), rightInner = (lm.rightBrow.min(by: { $0.x < $1.x })!)
        let (innerA, innerB) = leftInner.x < rightInner.x ? (leftInner, rightInner) : (rightInner, leftInner)
        let gx = (innerA.x + innerB.x) / 2, gy = browTop + 0.1 * iod
        let gax = max((innerB.x - innerA.x) / 2, 0.15 * iod) + 0.1 * iod, gay = 0.35 * iod
        zones.append { p in
            let t = hypot((p.x - gx) / gax, (p.y - gy) / gay)
            return max(t - 1, 0) * min(gax, gay)
        }

        // Evaluate on the working square, with a soft fade at its own edges.
        let side = CGFloat(r.squareSide)
        var m = [Float](repeating: 0, count: c * c * 2)
        let zoneBrighten = CGFloat(ProcessInfo.processInfo.environment["FACECLOAK_ZONEBRIGHT"].flatMap(Double.init) ?? 0.5)
        let edgeFade = 0.08 * CGFloat(c)
        for row in 0 ..< c {
            for col in 0 ..< c {
                let p = CGPoint(x: CGFloat(r.squareX) + (CGFloat(col) + 0.5) * side / CGFloat(c),
                                y: CGFloat(r.squareY) + (CGFloat(row) + 0.5) * side / CGFloat(c))
                let nearest: Int = min(min(row, col), min(c - 1 - row, c - 1 - col))
                let edge = CGFloat(nearest) + 0.5
                let base = smoothstep(0, edgeFade, edge)
                var outside: CGFloat = 1        // 1 = in no zone, 0 = deep inside one
                for z in zones { outside *= smoothstep(0, feather, z(p)) }
                // Brightening stays allowed in the zones (at a share), darkening does not.
                m[(row * c + col) * 2] = Float(base * (outside + (1 - outside) * zoneBrighten))
                m[(row * c + col) * 2 + 1] = Float(base * outside)
            }
        }
        return m
    }

    private static func segment(_ p: CGPoint, _ a: CGPoint, _ b: CGPoint) -> CGFloat {
        let abx = b.x - a.x, aby = b.y - a.y
        let len2 = max(abx * abx + aby * aby, 1e-6)
        let t = min(max(((p.x - a.x) * abx + (p.y - a.y) * aby) / len2, 0), 1)
        return hypot(p.x - (a.x + t * abx), p.y - (a.y + t * aby))
    }

    private static func smoothstep(_ e0: CGFloat, _ e1: CGFloat, _ x: CGFloat) -> CGFloat {
        let t = min(max((x - e0) / (e1 - e0), 0), 1)
        return t * t * (3 - 2 * t)
    }
}
