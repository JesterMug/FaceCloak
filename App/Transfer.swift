import CoreTransferable
import SwiftUI
import UniformTypeIdentifiers

/// A photo coming in from a drop, paste or the photo library.
struct IncomingImage: Transferable {
    let data: Data
    static var transferRepresentation: some TransferRepresentation {
        DataRepresentation(importedContentType: .image) { IncomingImage(data: $0) }
    }
}

/// The cloaked photo going out, always as PNG so the cloak survives.
struct CloakedPNG: Transferable {
    let data: Data
    static var transferRepresentation: some TransferRepresentation {
        DataRepresentation(exportedContentType: .png) { $0.data }
            .suggestedFileName("Cloaked photo.png")
    }
}
