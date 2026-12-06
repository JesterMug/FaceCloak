import CloakEngine
import Foundation

// Developer tool for the engine spike and the comparison with the reference.
//   cloak-cli parity <weights-base> <input.f32> <expected-embedding.f32>
//   cloak-cli cloak <weights-base> <image> <low|mid|high> <out.png>
//   cloak-cli face112 <weights-base> <image> <out.f32>      (aligned 112x112 crop, for the Python judge)
setvbuf(stdout, nil, _IOLBF, 0)
let args = CommandLine.arguments.filter { $0 != "--reference" }
let allArgs = CommandLine.arguments
func fail(_ s: String) -> Never { FileHandle.standardError.write((s + "\n").data(using: .utf8)!); exit(1) }
guard args.count >= 3 else { fail("usage: cloak-cli parity|cloak|face112 <weights-base> ...") }
let weightsBase = URL(fileURLWithPath: args[2])

/// Bilinear resize of a 112x112x3 picture to side x side (for feeding test inputs to the robust layout).
func resize112(_ f: [Float], to side: Int) -> [Float] {
    var out = [Float](repeating: 0, count: side * side * 3)
    for y in 0 ..< side { for x in 0 ..< side {
        let sx = min(110.999, max(0, (Float(x) + 0.5) * 112 / Float(side) - 0.5))
        let sy = min(110.999, max(0, (Float(y) + 0.5) * 112 / Float(side) - 0.5))
        let x0 = Int(sx), y0 = Int(sy), fx = sx - Float(x0), fy = sy - Float(y0)
        for c in 0 ..< 3 {
            func at(_ xx: Int, _ yy: Int) -> Float { f[(yy * 112 + xx) * 3 + c] }
            out[(y * side + x) * 3 + c] = at(x0, y0) * (1 - fx) * (1 - fy) + at(x0 + 1, y0) * fx * (1 - fy)
                + at(x0, y0 + 1) * (1 - fx) * fy + at(x0 + 1, y0 + 1) * fx * fy
        }
    } }
    return out
}

func readFloats(_ path: String) throws -> [Float] {
    let d = try Data(contentsOf: URL(fileURLWithPath: path))
    return d.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
}

// --reference: the exact single-crop reference objective. Default: the app's robust layout.
let layout: CloakLayout = allArgs.contains("--reference") ? .reference : .robust
let engine = try CloakEngine(weightsBase: weightsBase, layout: layout)
switch args[1] {
case "parity":
    let input = try readFloats(args[3]), expected = try readFloats(args[4])
    let t0 = Date()
    let e = try await engine.embedding(ofFace: input)
    let dot = zip(e, expected).map(*).reduce(0, +)
    let maxAbs = zip(e, expected).map { abs($0 - $1) }.max() ?? 0
    print(String(format: "cosine %.6f  max|diff| %.2e  first %@  (%.0f ms)", dot, maxAbs,
                 e.prefix(4).map { String(format: "%.5f", $0) }.joined(separator: " "), Date().timeIntervalSince(t0) * 1000))
case "cloak":
    guard args.count >= 6, let strength = CloakStrength(rawValue: args[4]) else { fail("cloak <w> <img> <mode> <out>") }
    let t0 = Date()
    let photo = try await engine.loadPhoto(URL(fileURLWithPath: args[3]))
    let result = try await engine.cloak(photo, strength: strength) { p in
        if p.step == 1 || p.step % 10 == 0 || p.step == p.totalSteps {
            print(String(format: "step %3d/%d  dssim %.4f  feature %.4f", p.step, p.totalSteps, p.dssim, p.featureDistance))
        }
    }
    try result.pngData().write(to: URL(fileURLWithPath: args[5]))
    print(String(format: "done in %.1f s. face box %@. embedding distance on the 112 crop %.4f (cosine %.4f). re-detected cloaked face distance %.4f",
                 Date().timeIntervalSince(t0), "\(result.faceRect)", result.optimizedFeatureDistance,
                 result.cropCosine, result.roundTripDistance ?? -1))
case "optimize":
    guard args.count >= 6, let strength = CloakStrength(rawValue: args[4]) else { fail("optimize <w> <in.f32> <mode> <out.f32>") }
    var face = try readFloats(args[3])
    let side = engine.layout.context
    if side != 112 { face = resize112(face, to: side) }
    let t0 = Date()
    let r = try await engine.cloakAligned(face, strength: strength)
    try r.face.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: URL(fileURLWithPath: args[5]))
    print(String(format: "swift %@: feature L2^2 %.4f  dssim %.4f  (%.1f s)", args[4], r.distance, r.dssim, Date().timeIntervalSince(t0)))
case "gradcheck":
    let face = try readFloats(args[3]), mod = try readFloats(args[4])
    let r = await engine.gradientCheck(face: face, modifier: mod, featureWeight: 1, threshold: 0.004)
    try r.gradient.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: URL(fileURLWithPath: args[5]))
    print(String(format: "swift loss %.6g dssim %.6f fd %.6f", r.loss, r.dssim, r.distance))
case "mask":
    guard args.count >= 5 else { fail("mask <w> <img> <out.png>") }
    let photo = try await engine.loadPhoto(URL(fileURLWithPath: args[3]))
    try await engine.maskPreview(photo).pngData().write(to: URL(fileURLWithPath: args[4]))
    print("wrote mask preview")
case "face112":
    let photo = try await engine.loadPhoto(URL(fileURLWithPath: args[3]))
    let face = try await engine.alignedFace(photo)
    try face.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: URL(fileURLWithPath: args[4]))
    print("wrote 112x112x3 float32")
default:
    fail("unknown command")
}
