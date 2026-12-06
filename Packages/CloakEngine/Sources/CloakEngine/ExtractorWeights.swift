import Foundation

/// The converted face-feature extractor: a manifest plus one flat weight blob.
/// Made by `Tools/convert_weights.py` from a Fawkes Keras model, with BatchNorm folded in.
public struct ExtractorWeights: Sendable {
    public struct Blob: Codable, Sendable {
        public let name: String
        public let shape: [Int]
        public let offset: Int
    }

    public struct Layer: Codable, Sendable {
        public let type: String
        public let name: String
        public let stride: Int?
        public let padding: String?
        public let kernel: Blob
        public let bias: Blob
    }

    struct Manifest: Codable {
        let format: Int
        let dtype: String
        let input: [Int]
        let inputScale: Double
        let layers: [Layer]
    }

    public enum LoadError: Error, LocalizedError {
        case unsupportedFormat
        case truncated

        public var errorDescription: String? {
            switch self {
            case .unsupportedFormat: "The face model file has an unknown format."
            case .truncated: "The face model file is incomplete."
            }
        }
    }

    public let isHalf: Bool
    public let layers: [String: Layer]
    public let layerOrder: [String]
    let blob: Data

    /// - Parameter base: path without extension. Reads `<base>.json` and `<base>.bin`.
    public init(base: URL) throws {
        let manifestURL = base.appendingPathExtension("json")
        let blobURL = base.appendingPathExtension("bin")
        let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: manifestURL))
        guard manifest.format == 1, manifest.input == [112, 112, 3] else { throw LoadError.unsupportedFormat }
        isHalf = manifest.dtype == "float16"
        blob = try Data(contentsOf: blobURL, options: .alwaysMapped)
        let bytesPer = isHalf ? 2 : 4
        for layer in manifest.layers {
            for b in [layer.kernel, layer.bias] {
                let count = b.shape.reduce(1, *)
                guard b.offset + count * bytesPer <= blob.count else { throw LoadError.truncated }
            }
        }
        layers = Dictionary(uniqueKeysWithValues: manifest.layers.map { ($0.name, $0) })
        layerOrder = manifest.layers.map(\.name)
    }

    func bytes(_ b: Blob) -> Data {
        let count = b.shape.reduce(1, *) * (isHalf ? 2 : 4)
        return blob.subdata(in: b.offset ..< b.offset + count)
    }
}
