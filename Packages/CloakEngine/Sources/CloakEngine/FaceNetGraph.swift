import Foundation
import Metal
import MetalPerformanceShadersGraph

/// Which square of the photo the optimiser works on, and which crops of it the face model scores.
public struct CloakLayout: Sendable {
    public struct View: Sendable {
        public let x: Int, y: Int, size: Int
    }
    /// Side of the working square, in model pixels.
    public let context: Int
    /// Side of that square relative to the detected face box.
    public let contextScale: Double
    /// Crops of the working square, each scaled to 112 for the face model.
    public let views: [View]
    /// Reference behaviour: add the change only inside the face box.
    public let pasteInsideFaceOnly: Bool
    /// Fade the change out with a soft oval around the face, so hair, ears and background stay
    /// untouched and there is no hard edge. The optimiser sees the mask, so it plans for it.
    public let faceMask: Bool
    /// Use each strength's own cap on per-pixel change. Off means the reference's ±15 for every strength.
    public let strengthLimits: Bool
    /// How much of the change may be colour rather than brightness (1 = any, as the reference).
    /// Shifts in hue show strongly on skin, brightness changes read as lighting.
    public let colourShare: Float
    /// Gaussian blur (sigma, in working-square pixels) applied to the change, so it cannot form
    /// thin lines. At this scale thin dark lines read as wrinkles and creases. 0 = off.
    public let smoothing: Float
    /// Darkening is capped at this fraction of the brightening cap. Dark patches read as shadow,
    /// spots and age. Slight brightening reads as light. 1 = symmetric.
    public let darkenShare: Float

    /// Exactly the reference method: one 112 crop of the face box plus a 30 pixel margin.
    public static let reference = CloakLayout(context: 112, contextScale: 0, views: [View(x: 0, y: 0, size: 112)],
                                              pasteInsideFaceOnly: true, faceMask: false, strengthLimits: false,
                                              colourShare: 1, smoothing: 0, darkenShare: 1)

    /// A 1.5x face square scored through four crops (reference-like, loose and tall, tight, shifted up),
    /// so the cloak still works when someone else's face finder crops the face differently.
    public static let robust = CloakLayout(context: 160, contextScale: 1.5, views: [
        View(x: 20, y: 20, size: 120), View(x: 0, y: 0, size: 160),
        View(x: 27, y: 27, size: 106), View(x: 17, y: 6, size: 130),
    ], pasteInsideFaceOnly: false, faceMask: true, strengthLimits: true,
       colourShare: ProcessInfo.processInfo.environment["FACECLOAK_COLOUR"].flatMap(Float.init) ?? 0.15,
       smoothing: ProcessInfo.processInfo.environment["FACECLOAK_SMOOTH"].flatMap(Float.init) ?? 3,
       darkenShare: ProcessInfo.processInfo.environment["FACECLOAK_DARKEN"].flatMap(Float.init) ?? 0.25)

    /// The default change mask, C x C x 2 (may brighten, may darken), used when face landmarks
    /// are not available: a soft oval for the robust square (face box = the middle two thirds),
    /// all ones for the reference layout.
    public func maskValues() -> [Float] { ovalValues().flatMap { [$0, $0] } }

    func ovalValues() -> [Float] {
        let c = context
        guard faceMask else { return [Float](repeating: 1, count: c * c) }
        let cx = Float(c) / 2, cy = Float(c) * 0.45
        let ax = Float(c) * 0.37, ay = Float(c) * 0.47
        var m = [Float](repeating: 0, count: c * c)
        for y in 0 ..< c { for x in 0 ..< c {
            let dx = (Float(x) + 0.5 - cx) / ax, dy = (Float(y) + 0.5 - cy) / ay
            let r = (dx * dx + dy * dy).squareRoot()
            // 1 up to r = 0.8, smooth fall to 0 at r = 1.05.
            let t = min(max((1.05 - r) / 0.25, 0), 1)
            m[y * c + x] = t * t * (3 - 2 * t)
        } }
        return m
    }
}

/// Builds the face-feature extractor (ResNet50 + 512-d embedding head) and the
/// Fawkes cloak objective as one MPSGraph, so gradients come from MPSGraph autodiff.
///
/// Not thread-safe. `CloakEngine` owns one instance and uses it from a single actor.
final class FaceNetGraph {
    static let side = 112
    static let embeddingSize = 512
    /// tanh-space constant from the reference implementation (avoids atanh(±1)).
    static let tanhConstant: Float = 2 - 1e-6

    let device: MTLDevice
    let graph = MPSGraph()

    let layout: CloakLayout
    var context: Int { layout.context }

    // Embedding passes: raw 0...255 RGB -> unit embeddings.
    /// One aligned 112x112 face -> [1, 512].
    let faceInput: MPSGraphTensor
    private(set) var faceEmbedding: MPSGraphTensor
    /// A working square -> one embedding per view, [views, 512].
    let imageInput: MPSGraphTensor
    private(set) var imageEmbedding: MPSGraphTensor

    // Cloak step.
    let modifier: MPSGraphTensor
    let sourceTanh: MPSGraphTensor
    let sourceEmbedding: MPSGraphTensor
    let penaltyWeight: MPSGraphTensor     // "const" in the reference (sd)
    let featureWeight: MPSGraphTensor     // "const_diff"
    let threshold: MPSGraphTensor         // DSSIM budget
    let limit: MPSGraphTensor             // largest change per pixel and channel, 0...255 units
    let mask: MPSGraphTensor              // [1, C, C, 2], where the change may brighten / darken (0...1)
    private(set) var loss: MPSGraphTensor
    private(set) var gradient: MPSGraphTensor
    private(set) var dssim: MPSGraphTensor
    private(set) var featureDistance: MPSGraphTensor
    private(set) var cloakedImage: MPSGraphTensor

    private let weights: ExtractorWeights
    private let queue: MTLCommandQueue
    private var embedExecutable: MPSGraphExecutable?
    private var faceExecutable: MPSGraphExecutable?
    private var stepExecutable: MPSGraphExecutable?
    private var constants: [String: (MPSGraphTensor, MPSGraphTensor)] = [:]

    init(weights: ExtractorWeights, layout: CloakLayout) throws {
        self.layout = layout
        guard let device = MTLCreateSystemDefaultDevice() else { throw CloakError.noGPU }
        self.device = device
        self.weights = weights
        guard let queue = device.makeCommandQueue() else { throw CloakError.noGPU }
        self.queue = queue
        let shape: [NSNumber] = [1, NSNumber(value: layout.context), NSNumber(value: layout.context), 3]
        let k = NSNumber(value: layout.views.count)

        faceInput = graph.placeholder(shape: [1, 112, 112, 3], dataType: .float32, name: "face")
        imageInput = graph.placeholder(shape: shape, dataType: .float32, name: "image")
        modifier = graph.placeholder(shape: shape, dataType: .float32, name: "modifier")
        sourceTanh = graph.placeholder(shape: shape, dataType: .float32, name: "sourceTanh")
        sourceEmbedding = graph.placeholder(shape: [k, 512], dataType: .float32, name: "sourceEmbedding")
        penaltyWeight = graph.placeholder(shape: [1], dataType: .float32, name: "penaltyWeight")
        featureWeight = graph.placeholder(shape: [1], dataType: .float32, name: "featureWeight")
        threshold = graph.placeholder(shape: [1], dataType: .float32, name: "threshold")
        limit = graph.placeholder(shape: [1], dataType: .float32, name: "limit")
        mask = graph.placeholder(shape: [1, shape[1], shape[2], 2], dataType: .float32, name: "mask")

        // Placeholder values so the stored properties are initialised before helper calls.
        let zero = graph.constant(0, dataType: .float32)
        imageEmbedding = zero; faceEmbedding = zero; loss = zero; gradient = zero; dssim = zero
        featureDistance = zero; cloakedImage = zero

        faceEmbedding = try embed(faceInput, batch: 1)
        imageEmbedding = try embed(views(imageInput), batch: layout.views.count)

        // aimg_raw = (tanh(s + m) / c + 0.5) * 255, perturbation clipped to ±limit per pixel
        // (the reference uses 15), then faded out by the face mask.
        let sourceRaw = fromTanh(sourceTanh)
        let unclipped = fromTanh(graph.addition(sourceTanh, modifier, name: nil))
        // min/max rather than clamp: clamp's gradient came back as zero.
        var raw = graph.subtraction(unclipped, sourceRaw, name: nil)
        if layout.smoothing > 0 { raw = smooth(raw, sigma: layout.smoothing) }
        if layout.colourShare < 1 {
            // Keep the brightness part, shrink the colour part: grey + share * (change - grey).
            let grey = graph.mean(of: raw, axes: [3], name: nil)
            raw = graph.addition(grey, graph.multiplication(
                graph.subtraction(raw, grey, name: nil),
                graph.constant(Double(layout.colourShare), dataType: .float32), name: nil), name: nil)
        }
        // Split into brightening and darkening, each capped and masked on its own.
        let up = graph.maximum(raw, zero, name: nil), down = graph.minimum(raw, zero, name: nil)
        let upCapped: MPSGraphTensor, downCapped: MPSGraphTensor
        if layout.strengthLimits {
            // Smooth cap, limit * tanh(change / limit): a hard clip passes no gradient once a pixel
            // reaches the cap, and with small caps the loop then cannot bring DSSIM back down.
            func soft(_ x: MPSGraphTensor, _ cap: MPSGraphTensor) -> MPSGraphTensor {
                graph.multiplication(cap, graph.tanh(with: graph.division(x, cap, name: nil), name: nil), name: nil)
            }
            let darkCap = graph.multiplication(limit, graph.constant(Double(layout.darkenShare), dataType: .float32), name: nil)
            upCapped = soft(up, limit)
            downCapped = soft(down, darkCap)
        } else {
            upCapped = graph.minimum(up, limit, name: nil)
            downCapped = graph.maximum(down, graph.negative(with: limit, name: nil), name: nil)
        }
        let masks = graph.split(mask, numSplits: 2, axis: 3, name: nil)
        let delta = graph.addition(graph.multiplication(upCapped, masks[0], name: nil),
                                   graph.multiplication(downCapped, masks[1], name: nil), name: nil)
        let adv = graph.addition(sourceRaw, delta, name: "cloaked")
        cloakedImage = adv

        // Input-space cost: DSSIM above the budget, squared.
        let ssimValue = ssim(adv, sourceRaw)
        let d = graph.division(
            graph.subtraction(graph.constant(1, dataType: .float32), ssimValue, name: nil),
            graph.constant(2, dataType: .float32), name: "dssim")
        dssim = d
        let over = graph.maximum(graph.subtraction(d, threshold, name: nil),
                                 graph.constant(0, dataType: .float32), name: nil)

        // Feature-space gain: squared distance from the original face's embedding,
        // divided by its norm (always 1 here, kept to match the reference).
        // With several views, the average over views.
        let advEmbedding = try embed(views(adv), batch: layout.views.count)
        let diff = graph.subtraction(advEmbedding, sourceEmbedding, name: nil)
        let sq = graph.reductionSum(with: graph.square(with: diff, name: nil), axes: [1], name: nil)
        let norm = graph.squareRoot(with: graph.reductionSum(
            with: graph.square(with: sourceEmbedding, name: nil), axes: [1], name: nil), name: nil)
        let fd = graph.reshape(graph.mean(of: graph.division(sq, norm, name: nil), axes: [0], name: nil),
                               shape: [1], name: "featureDistance")
        featureDistance = fd

        // Maximise feature distance while keeping DSSIM under the budget.
        let l = graph.subtraction(
            graph.multiplication(penaltyWeight, graph.square(with: over, name: nil), name: nil),
            graph.multiplication(fd, featureWeight, name: nil), name: "loss")
        loss = l
        guard let g = graph.gradients(of: graph.reductionSum(with: l, axes: [0], name: nil),
                                      with: [modifier], name: nil)[modifier] else {
            throw CloakError.graphBuild("no gradient for modifier")
        }
        gradient = g
    }

    private func fromTanh(_ t: MPSGraphTensor) -> MPSGraphTensor {
        let scaled = graph.division(graph.tanh(with: t, name: nil),
                                    graph.constant(Double(Self.tanhConstant), dataType: .float32), name: nil)
        return graph.multiplication(graph.addition(scaled, graph.constant(0.5, dataType: .float32), name: nil),
                                    graph.constant(255, dataType: .float32), name: nil)
    }

    // MARK: SSIM (same constants and Gaussian window as tf.image.ssim)

    private lazy var gaussian: MPSGraphTensor = {
        let size = 11, sigma: Float = 1.5
        var g1 = (0 ..< size).map { i -> Float in
            let x = Float(i) - Float(size - 1) / 2
            return exp(-x * x / (2 * sigma * sigma))
        }
        let s = g1.reduce(0, +)
        g1 = g1.map { $0 / s }
        var w = [Float](repeating: 0, count: size * size)   // HWIO, one input and one output channel
        for y in 0 ..< size { for x in 0 ..< size { w[y * size + x] = g1[y] * g1[x] } }
        let data = w.withUnsafeBufferPointer { Data(buffer: $0) }
        return graph.constant(data, shape: [11, 11, 1, 1], dataType: .float32)
    }()

    /// Gaussian blur, valid padding, each colour channel on its own. (A grouped convolution
    /// gave wrong gradients here, so the channels are split and blurred one at a time.)
    /// Separable Gaussian blur of each channel, same size out (zero padded).
    private func smooth(_ t: MPSGraphTensor, sigma: Float) -> MPSGraphTensor {
        let r = Int((3 * sigma).rounded(.up))
        var k = (-r ... r).map { exp(-Float($0 * $0) / (2 * sigma * sigma)) }
        let sum = k.reduce(0, +)
        k = k.map { $0 / sum }
        let data = k.withUnsafeBufferPointer { Data(buffer: $0) }
        let n = NSNumber(value: k.count)
        let kx = graph.constant(data, shape: [1, n, 1, 1], dataType: .float32)
        let ky = graph.constant(data, shape: [n, 1, 1, 1], dataType: .float32)
        let desc = MPSGraphConvolution2DOpDescriptor(
            strideInX: 1, strideInY: 1, dilationRateInX: 1, dilationRateInY: 1, groups: 1,
            paddingLeft: 0, paddingRight: 0, paddingTop: 0, paddingBottom: 0,
            paddingStyle: .TF_SAME, dataLayout: .NHWC, weightsLayout: .HWIO)!
        let channels = graph.split(t, numSplits: 3, axis: 3, name: nil).map { c in
            graph.convolution2D(graph.convolution2D(c, weights: kx, descriptor: desc, name: nil),
                                weights: ky, descriptor: desc, name: nil)
        }
        return graph.concatTensors(channels, dimension: 3, name: nil)
    }

    private func blur(_ t: MPSGraphTensor) -> MPSGraphTensor {
        let desc = MPSGraphConvolution2DOpDescriptor(
            strideInX: 1, strideInY: 1, dilationRateInX: 1, dilationRateInY: 1, groups: 1,
            paddingLeft: 0, paddingRight: 0, paddingTop: 0, paddingBottom: 0,
            paddingStyle: .TF_VALID, dataLayout: .NHWC, weightsLayout: .HWIO)!
        let channels = graph.split(t, numSplits: 3, axis: 3, name: nil)
        let blurred = channels.map { graph.convolution2D($0, weights: gaussian, descriptor: desc, name: nil) }
        return graph.concatTensors(blurred, dimension: 3, name: nil)
    }

    private func ssim(_ x: MPSGraphTensor, _ y: MPSGraphTensor) -> MPSGraphTensor {
        let c1 = graph.constant(Double((0.01 * 255) * (0.01 * 255)), dataType: .float32)
        let c2 = graph.constant(Double((0.03 * 255) * (0.03 * 255)), dataType: .float32)
        let two = graph.constant(2, dataType: .float32)
        let mx = blur(x), my = blur(y)
        let num0 = graph.multiplication(graph.multiplication(mx, my, name: nil), two, name: nil)
        let den0 = graph.addition(graph.square(with: mx, name: nil), graph.square(with: my, name: nil), name: nil)
        let lum = graph.division(graph.addition(num0, c1, name: nil), graph.addition(den0, c1, name: nil), name: nil)
        let num1 = graph.multiplication(blur(graph.multiplication(x, y, name: nil)), two, name: nil)
        let den1 = blur(graph.addition(graph.square(with: x, name: nil), graph.square(with: y, name: nil), name: nil))
        let cs = graph.division(
            graph.addition(graph.subtraction(num1, num0, name: nil), c2, name: nil),
            graph.addition(graph.subtraction(den1, den0, name: nil), c2, name: nil), name: nil)
        let map = graph.multiplication(lum, cs, name: nil)
        return graph.reshape(graph.mean(of: map, axes: [0, 1, 2, 3], name: nil), shape: [1], name: "ssim")
    }

    // MARK: Network

    private func constant(_ name: String) throws -> (kernel: MPSGraphTensor, bias: MPSGraphTensor) {
        if let c = constants[name] { return c }
        guard let layer = weights.layers[name] else { throw CloakError.graphBuild("missing layer \(name)") }
        func make(_ b: ExtractorWeights.Blob) -> MPSGraphTensor {
            let t = graph.constant(weights.bytes(b), shape: b.shape.map { NSNumber(value: $0) },
                                   dataType: weights.isHalf ? .float16 : .float32)
            return weights.isHalf ? graph.cast(t, to: .float32, name: nil) : t
        }
        let pair = (make(layer.kernel), make(layer.bias))
        constants[name] = pair
        return pair
    }

    private func conv(_ x: MPSGraphTensor, _ name: String, relu: Bool) throws -> MPSGraphTensor {
        guard let layer = weights.layers[name] else { throw CloakError.graphBuild("missing layer \(name)") }
        let (k, b) = try constant(name)
        let stride = layer.stride ?? 1
        let style: MPSGraphPaddingStyle
        var pad = 0
        if name == "conv1" { style = .explicit; pad = 3 }       // ZeroPadding2D(3) then valid
        else if layer.padding == "same" { style = .TF_SAME }
        else { style = .TF_VALID }
        let desc = MPSGraphConvolution2DOpDescriptor(
            strideInX: stride, strideInY: stride, dilationRateInX: 1, dilationRateInY: 1, groups: 1,
            paddingLeft: pad, paddingRight: pad, paddingTop: pad, paddingBottom: pad,
            paddingStyle: style, dataLayout: .NHWC, weightsLayout: .HWIO)!
        var y = graph.convolution2D(x, weights: k, descriptor: desc, name: nil)
        y = graph.addition(y, b, name: nil)
        return relu ? graph.reLU(with: y, name: nil) : y
    }

    private func block(_ x: MPSGraphTensor, stage: Int, index: Int) throws -> MPSGraphTensor {
        let base = "conv\(stage)_block\(index)"
        var y = try conv(x, base + "_1", relu: true)
        y = try conv(y, base + "_2", relu: true)
        y = try conv(y, base + "_3", relu: false)
        let shortcut = weights.layers[base + "_0"] != nil ? try conv(x, base + "_0", relu: false) : x
        return graph.reLU(with: graph.addition(y, shortcut, name: nil), name: nil)
    }

    /// The layout's crops of a [1, C, C, 3] square, each scaled to 112, stacked as [views, 112, 112, 3].
    /// Crop and bilinear scale are one matrix per view, applied to rows and then columns
    /// (MPSGraph's resize op asserted inside its kernel when differentiated here).
    private func views(_ t: MPSGraphTensor) -> MPSGraphTensor {
        let c = layout.context
        if layout.views.count == 1, layout.views[0].size == 112, c == 112 { return t }
        // [1, C, C, 3] -> [3, C, C]
        let planes = graph.transpose(graph.reshape(t, shape: [NSNumber(value: c), NSNumber(value: c), 3], name: nil),
                                     permutation: [2, 0, 1], name: nil)
        let crops = layout.views.map { v -> MPSGraphTensor in
            let a = sampler(offset: v.y, size: v.size)          // [112, C], same for rows and columns
            let at = sampler(offset: v.x, size: v.size, transposed: true)  // [C, 112]
            let rows = graph.matrixMultiplication(primary: a, secondary: planes, name: nil)      // [3, 112, C]
            let both = graph.matrixMultiplication(primary: rows, secondary: at, name: nil)       // [3, 112, 112]
            return graph.reshape(graph.transpose(both, permutation: [1, 2, 0], name: nil),
                                 shape: [1, 112, 112, 3], name: nil)
        }
        return crops.count == 1 ? crops[0] : graph.concatTensors(crops, dimension: 0, name: nil)
    }

    /// Bilinear sampling weights (half-pixel centres) that take `size` pixels starting at `offset`
    /// out of the C-pixel square and scale them to 112. [112, C], or [C, 112] when transposed.
    private func sampler(offset: Int, size: Int, transposed: Bool = false) -> MPSGraphTensor {
        let c = layout.context
        var m = [Float](repeating: 0, count: 112 * c)
        for i in 0 ..< 112 {
            let src = Float(offset) + (Float(i) + 0.5) * Float(size) / 112 - 0.5
            let clamped = min(max(src, Float(offset)), Float(offset + size - 1))
            let i0 = Int(clamped.rounded(.down)), i1 = min(i0 + 1, offset + size - 1)
            let f = clamped - Float(i0)
            m[i * c + i0] += 1 - f
            m[i * c + i1] += f
        }
        if transposed {
            var t = [Float](repeating: 0, count: 112 * c)
            for i in 0 ..< 112 { for j in 0 ..< c { t[j * 112 + i] = m[i * c + j] } }
            m = t
        }
        let data = m.withUnsafeBufferPointer { Data(buffer: $0) }
        let shape: [NSNumber] = transposed ? [NSNumber(value: c), 112] : [112, NSNumber(value: c)]
        return graph.constant(data, shape: shape, dataType: .float32)
    }

    /// Raw 0...255 NHWC faces [batch, 112, 112, 3] -> L2-normalised 512-d embeddings [batch, 512].
    private func embed(_ raw: MPSGraphTensor, batch: Int) throws -> MPSGraphTensor {
        var x = graph.multiplication(raw, graph.constant(1.0 / 255.0, dataType: .float32), name: nil)
        x = try conv(x, "conv1", relu: true)
        // pool1: ZeroPadding2D(1) + MaxPool 3x3 / 2. Inputs are >= 0 after ReLU, so zero padding is exact.
        x = graph.padTensor(x, with: .zero, leftPadding: [0, 1, 1, 0], rightPadding: [0, 1, 1, 0],
                            constantValue: 0, name: nil)
        let pool = MPSGraphPooling2DOpDescriptor(kernelWidth: 3, kernelHeight: 3, strideInX: 2, strideInY: 2,
                                                 paddingStyle: .TF_VALID, dataLayout: .NHWC)!
        x = graph.maxPooling2D(withSourceTensor: x, descriptor: pool, name: nil)
        for (stage, count) in [(2, 3), (3, 4), (4, 6), (5, 3)] {
            for i in 1 ... count { x = try block(x, stage: stage, index: i) }
        }
        // Head: flatten (h, w, c order) -> dense 32768 -> 512 (both BatchNorms folded in).
        x = graph.reshape(x, shape: [NSNumber(value: batch), 32768], name: nil)
        let (k, b) = try constant("embedding")
        x = graph.addition(graph.matrixMultiplication(primary: x, secondary: k, name: nil), b, name: nil)
        let n = graph.squareRoot(with: graph.reductionSum(with: graph.square(with: x, name: nil), axes: [1], name: nil),
                                 name: nil)
        return graph.division(x, n, name: "embedding")
    }

    // MARK: Running

    func tensorData(_ values: [Float], shape: [NSNumber]) -> MPSGraphTensorData {
        let buffer = values.withUnsafeBytes {
            device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)!
        }
        return MPSGraphTensorData(buffer, shape: shape, dataType: .float32)
    }

    static func floats(_ d: MPSGraphTensorData) -> [Float] {
        let count = d.shape.reduce(1) { $0 * $1.intValue }
        var out = [Float](repeating: 0, count: count)
        out.withUnsafeMutableBytes { d.mpsndarray().readBytes($0.baseAddress!, strideBytes: nil) }
        return out
    }

    private static func shaped(_ t: MPSGraphTensor) -> MPSGraphShapedType {
        MPSGraphShapedType(shape: t.shape, dataType: .float32)
    }

    /// Compiles once and reuses. Running a compiled executable on our own queue avoids
    /// stalls seen with MPSGraph.run in long loops.
    private func executable(_ feeds: [MPSGraphTensor], _ targets: [MPSGraphTensor]) -> MPSGraphExecutable {
        let desc = MPSGraphCompilationDescriptor()
        desc.optimizationLevel = .level1
        // Compiled without an MPSGraphDevice and fed MTLBuffer-backed tensor data.
        return graph.compile(with: nil,
                             feeds: Dictionary(uniqueKeysWithValues: feeds.map { ($0, Self.shaped($0)) }),
                             targetTensors: targets, targetOperations: nil, compilationDescriptor: desc)
    }

    private func run(_ exe: MPSGraphExecutable, _ inputs: [MPSGraphTensor: MPSGraphTensorData]) -> [MPSGraphTensor: [Float]] {
        autoreleasepool {
            let ordered = (exe.feedTensors ?? []).map { inputs[$0]! }
            let out = exe.run(with: queue, inputs: ordered, results: nil, executionDescriptor: nil)
            var result: [MPSGraphTensor: [Float]] = [:]
            for (t, d) in zip(exe.targetTensors ?? [], out) { result[t] = Self.floats(d) }
            return result
        }
    }

    /// Embedding of one aligned 112x112 RGB face (row-major HWC, 0...255), 512 values.
    func embedding(of face: [Float]) -> [Float] {
        if faceExecutable == nil { faceExecutable = executable([faceInput], [faceEmbedding]) }
        return run(faceExecutable!, [faceInput: tensorData(face, shape: [1, 112, 112, 3])])[faceEmbedding]!
    }

    /// Embeddings of every view of a working square, views x 512 values.
    func viewEmbeddings(of square: [Float]) -> [Float] {
        if embedExecutable == nil { embedExecutable = executable([imageInput], [imageEmbedding]) }
        let c = NSNumber(value: context)
        return run(embedExecutable!, [imageInput: tensorData(square, shape: [1, c, c, 3])])[imageEmbedding]!
    }

    struct StepResult {
        var loss: Float
        var gradient: [Float]
        var dssim: Float
        var featureDistance: Float
        var cloaked: [Float]
    }

    func step(modifier m: [Float], sourceTanh s: MPSGraphTensorData, sourceEmbedding e: MPSGraphTensorData,
              penalty: Float, featureWeight fw: Float, threshold th: Float, limit lim: Float,
              mask mk: MPSGraphTensorData) -> StepResult {
        if stepExecutable == nil {
            stepExecutable = executable([modifier, sourceTanh, sourceEmbedding, penaltyWeight, featureWeight, threshold, limit, mask],
                                        [loss, gradient, dssim, featureDistance, cloakedImage])
        }
        let c = NSNumber(value: context)
        let r = run(stepExecutable!, [
            modifier: tensorData(m, shape: [1, c, c, 3]),
            sourceTanh: s,
            sourceEmbedding: e,
            penaltyWeight: tensorData([penalty], shape: [1]),
            featureWeight: tensorData([fw], shape: [1]),
            threshold: tensorData([th], shape: [1]),
            limit: tensorData([lim], shape: [1]),
            mask: mk,
        ])
        return StepResult(loss: r[loss]![0], gradient: r[gradient]!, dssim: r[dssim]![0],
                          featureDistance: r[featureDistance]![0], cloaked: r[cloakedImage]!)
    }
}

public enum CloakError: Error, LocalizedError, Sendable {
    case noGPU
    case graphBuild(String)
    case noFace
    case unreadableImage
    case cancelled

    public var errorDescription: String? {
        switch self {
        case .noGPU: "This Mac has no Metal GPU."
        case .graphBuild(let s): "The face model could not be set up (\(s))."
        case .noFace: "No face was found in this photo."
        case .unreadableImage: "This file could not be read as a photo."
        case .cancelled: "Cancelled."
        }
    }
}
