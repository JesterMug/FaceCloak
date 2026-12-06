import Accelerate
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// An upright 8-bit sRGB photo held as packed RGBA. Metadata (location, camera) is never kept.
public struct Photo: Sendable {
    public let width: Int
    public let height: Int
    /// RGBA, 4 bytes per pixel, alpha ignored.
    public let pixels: [UInt8]

    /// Longest side we work at. Larger photos are scaled down on load.
    public static let maxSide = 4096

    public init(width: Int, height: Int, pixels: [UInt8]) {
        self.width = width; self.height = height; self.pixels = pixels
    }

    /// Decodes, applies the EXIF orientation and drops all metadata.
    public init(data: Data) throws {
        guard let src = CGImageSourceCreateWithData(data as CFData, nil),
              CGImageSourceGetCount(src) > 0 else { throw CloakError.unreadableImage }
        // Decode untouched when the photo is upright and not too big, so pixels outside the
        // face stay exactly as they were. Otherwise let ImageIO rotate and scale it.
        let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any] ?? [:]
        let orientation = props[kCGImagePropertyOrientation] as? Int ?? 1
        let w = props[kCGImagePropertyPixelWidth] as? Int ?? 0, h = props[kCGImagePropertyPixelHeight] as? Int ?? 0
        if orientation == 1, max(w, h) <= Self.maxSide, let img = CGImageSourceCreateImageAtIndex(src, 0, nil) {
            try self.init(cgImage: img)
            return
        }
        let opts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: Self.maxSide,
            kCGImageSourceShouldCacheImmediately: true,
        ]
        guard let img = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) else {
            throw CloakError.unreadableImage
        }
        try self.init(cgImage: img)
    }

    public init(cgImage img: CGImage) throws {
        let w = img.width, h = img.height
        var px = [UInt8](repeating: 0, count: w * h * 4)
        let ok = px.withUnsafeMutableBytes { buf -> Bool in
            guard let ctx = CGContext(data: buf.baseAddress, width: w, height: h, bitsPerComponent: 8,
                                      bytesPerRow: w * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                      bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return false }
            ctx.interpolationQuality = .high
            ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard ok else { throw CloakError.unreadableImage }
        self.init(width: w, height: h, pixels: px)
    }

    public var cgImage: CGImage {
        let provider = CGDataProvider(data: Data(pixels) as CFData)!
        return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
                       space: CGColorSpace(name: CGColorSpace.sRGB)!,
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent)!
    }

    /// Lossless PNG with no metadata. PNG keeps the cloak intact. JPEG would soften it.
    public func pngData() throws -> Data {
        let out = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(out, UTType.png.identifier as CFString, 1, nil) else {
            throw CloakError.unreadableImage
        }
        CGImageDestinationAddImage(dest, cgImage, nil)
        guard CGImageDestinationFinalize(dest) else { throw CloakError.unreadableImage }
        return out as Data
    }
}

/// Pixel helpers for cropping, squaring and resampling float RGB planes.
enum ImageOps {
    /// Crops `rect` (pixels, clipped by the caller) into interleaved float RGB.
    static func crop(_ p: Photo, x: Int, y: Int, w: Int, h: Int) -> [Float] {
        var out = [Float](repeating: 0, count: w * h * 3)
        for row in 0 ..< h {
            let src = ((y + row) * p.width + x) * 4
            let dst = row * w * 3
            for col in 0 ..< w {
                out[dst + col * 3] = Float(p.pixels[src + col * 4])
                out[dst + col * 3 + 1] = Float(p.pixels[src + col * 4 + 1])
                out[dst + col * 3 + 2] = Float(p.pixels[src + col * 4 + 2])
            }
        }
        return out
    }

    /// Resamples interleaved float RGB (w x h) to (nw x nh) with vImage's high-quality filter.
    static func resize(_ rgb: [Float], w: Int, h: Int, to nw: Int, _ nh: Int) -> [Float] {
        var out = [Float](repeating: 0, count: nw * nh * 3)
        for c in 0 ..< 3 {
            var plane = [Float](repeating: 0, count: w * h)
            for i in 0 ..< w * h { plane[i] = rgb[i * 3 + c] }
            var dstPlane = [Float](repeating: 0, count: nw * nh)
            plane.withUnsafeMutableBytes { sb in
                dstPlane.withUnsafeMutableBytes { db in
                    var s = vImage_Buffer(data: sb.baseAddress, height: vImagePixelCount(h), width: vImagePixelCount(w),
                                          rowBytes: w * 4)
                    var d = vImage_Buffer(data: db.baseAddress, height: vImagePixelCount(nh),
                                          width: vImagePixelCount(nw), rowBytes: nw * 4)
                    _ = vImageScale_PlanarF(&s, &d, nil, vImage_Flags(kvImageHighQualityResampling))
                }
            }
            for i in 0 ..< nw * nh { out[i * 3 + c] = dstPlane[i] }
        }
        return out
    }
}
