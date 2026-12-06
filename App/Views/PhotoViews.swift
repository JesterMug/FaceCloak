import CloakEngine
import SwiftUI

/// A photo scaled to fit, with an optional rectangle (in the photo's pixel space) drawn over it.
struct PhotoCanvas: View {
    let image: CGImage
    var highlight: CGRect?
    var label: Text

    var body: some View {
        Image(decorative: image, scale: 1)
            .resizable()
            .scaledToFit()
            .overlay {
                if let highlight {
                    GeometryReader { geo in
                        let sx = geo.size.width / CGFloat(image.width)
                        let sy = geo.size.height / CGFloat(image.height)
                        RoundedRectangle(cornerRadius: 6)
                            .strokeBorder(.tint, lineWidth: 2)
                            .frame(width: highlight.width * sx, height: highlight.height * sy)
                            .offset(x: highlight.minX * sx, y: highlight.minY * sy)
                    }
                    .accessibilityHidden(true)
                }
            }
            .clipShape(.rect(cornerRadius: 12))
            .accessibilityElement()
            .accessibilityLabel(label)
    }
}

extension CloakStrength {
    var title: LocalizedStringKey {
        switch self { case .low: "Subtle"; case .mid: "Balanced"; case .high: "Strong" }
    }
    var detail: LocalizedStringKey {
        switch self {
        case .low: "Recommended. Looks like you. Light protection, weak on some photos."
        case .mid: "More protection. Skin may look a touch brighter in places."
        case .high: "Most protection. Soft patches of light may show on close-ups."
        }
    }
}

struct PrepareView: View {
    @Environment(CloakModel.self) private var model
    let photo: Photo
    let face: CGRect?

    var body: some View {
        @Bindable var model = model
        PhotoCanvas(image: photo.cgImage, highlight: face,
                    label: face == nil ? Text("Your photo") : Text("Your photo, with the face found"))
            .padding()
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .safeAreaInset(edge: .bottom) {
                VStack(spacing: 12) {
                    if face == nil {
                        ProgressView { Text("Finding your face…") }
                            .controlSize(.small)
                    }
                    Picker("Strength", selection: $model.strength) {
                        ForEach(CloakStrength.allCases) { Text($0.title).tag($0) }
                    }
                    .pickerStyle(.segmented)
                    Text(model.strength.detail)
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)
                    Button {
                        model.cloak()
                    } label: {
                        Label("Cloak Photo", systemImage: "wand.and.sparkles")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.glassProminent)
                    .controlSize(.large)
                    .disabled(face == nil)
                    .keyboardShortcut(.defaultAction)
                }
                .padding(16)
                .frame(maxWidth: 480)
                .glassEffect(.regular, in: .rect(cornerRadius: 24))
                .padding()
            }
    }
}

struct WorkingView: View {
    @Environment(CloakModel.self) private var model
    let photo: Photo
    let progress: CloakProgress?

    var body: some View {
        PhotoCanvas(image: photo.cgImage, label: Text("Your photo"))
            .padding()
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .safeAreaInset(edge: .bottom) {
                VStack(spacing: 12) {
                    if let progress {
                        ProgressView(value: Double(progress.step), total: Double(progress.totalSteps)) {
                            Text("Cloaking…")
                        } currentValueLabel: {
                            Text("Step \(progress.step) of \(progress.totalSteps)")
                        }
                    } else {
                        ProgressView { Text("Getting the face model ready…") }
                    }
                    Button("Cancel", role: .cancel) { model.cancel() }
                }
                .padding(16)
                .frame(maxWidth: 480)
                .glassEffect(.regular, in: .rect(cornerRadius: 24))
                .padding()
            }
    }
}
