import CloakEngine
import SwiftUI

struct ResultView: View {
    @Environment(CloakModel.self) private var model
    let result: CloakResult
    @State private var mode: Mode = .cloaked
    @State private var showAbout = false
    @State private var zoomToFace = true

    enum Mode: Hashable { case original, cloaked, changes }

    private var shown: CGImage {
        let full: CGImage = switch mode {
        case .original: result.original.cgImage
        case .cloaked: result.cloaked.cgImage
        case .changes: result.changes.cgImage
        }
        guard zoomToFace else { return full }
        // The face box with as much again around it, kept inside the photo.
        let r = result.faceRect.rect
        let side = max(r.width, r.height) * 2
        let box = CGRect(x: r.midX - side / 2, y: r.midY - side / 2, width: side, height: side)
            .intersection(CGRect(x: 0, y: 0, width: full.width, height: full.height)).integral
        return full.cropping(to: box) ?? full
    }

    /// How alike the face model finds the saved photo and the original, as a whole percentage.
    /// Uses the saved 8-bit photo, found and cropped again, when that worked.
    private var match: Int {
        Int((max(0, result.matchScore) * 100).rounded())
    }

    var body: some View {
        ScrollView {
            VStack(spacing: 16) {
                Picker("Show", selection: $mode) {
                    Text("Original").tag(Mode.original)
                    Text("Cloaked").tag(Mode.cloaked)
                    Text("Changes").tag(Mode.changes)
                }
                .pickerStyle(.segmented)
                .frame(maxWidth: 420)
                Toggle("Zoom to Face", isOn: $zoomToFace)
                    .toggleStyle(.button)
                    .controlSize(.small)

                PhotoCanvas(image: shown, label: label)
                    .frame(maxHeight: 400)
                    .contentShape(.rect)
                    .onLongPressGesture(minimumDuration: 0.2, maximumDistance: 50) {
                    } onPressingChanged: { pressing in
                        if mode == .cloaked && pressing { mode = .original }
                        else if mode == .original && !pressing { mode = .cloaked }
                    }
                if mode == .changes {
                    Text("The changes, brightened ten times so you can see them. Grey means unchanged.")
                        .font(.footnote).foregroundStyle(.secondary).multilineTextAlignment(.center)
                } else {
                    Text("Click and hold the photo to see the original.")
                        .font(.footnote).foregroundStyle(.secondary)
                }

                summary
            }
            .padding()
            .frame(maxWidth: 720)
            .frame(maxWidth: .infinity)
        }
        .safeAreaBar(edge: .bottom) { actions }
        .sheet(isPresented: $showAbout) { AboutView() }
    }

    private var label: Text {
        switch mode {
        case .original: Text("Original photo")
        case .cloaked: Text("Cloaked photo")
        case .changes: Text("The changes made to the photo, brightened")
        }
    }

    private var summary: some View {
        VStack(alignment: .leading, spacing: 10) {
            LabeledContent {
                Text("\(match)%").monospacedDigit().bold()
                    .accessibilityLabel(Text("\(match) percent"))
            } label: {
                Text("Face match to the original")
                Text("How closely the face model links the cloaked face to the original. Lower is better. An unchanged photo scores 100%.")
            }
            if result.isWeak {
                Label {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Weak protection at this strength")
                            .font(.subheadline.weight(.semibold))
                        Text(result.strength == .high
                             ? "This face is hard to move without visible changes. The cloak still helps a little."
                             : "The face model still finds this face close to the original. Try a stronger setting.")
                            .font(.footnote).foregroundStyle(.secondary)
                    }
                } icon: {
                    Image(systemName: "exclamationmark.triangle").foregroundStyle(.orange)
                }
            }
            LabeledContent("Strength") { Text(result.strength.title) }
            LabeledContent("Time") {
                Text(Duration.seconds(result.seconds), format: .units(allowed: [.seconds], width: .abbreviated))
            }
            Divider()
            Label {
                VStack(alignment: .leading, spacing: 4) {
                    Text("This raises the bar. It is not a guarantee.")
                        .font(.subheadline.weight(.semibold))
                    Text("Some face-recognition systems can see through cloaks like this. Save as PNG. Sites that recompress photos may weaken the cloak.")
                        .font(.footnote).foregroundStyle(.secondary)
                    Button("How it works") { showAbout = true }
                        .font(.footnote)
                        .buttonStyle(.borderless)
                }
            } icon: {
                Image(systemName: "exclamationmark.shield")
                    .foregroundStyle(.orange)
            }
        }
        .padding()
        .background(.background.secondary, in: .rect(cornerRadius: 16))
    }

    private var actions: some View {
        @Bindable var model = model
        return GlassEffectContainer(spacing: 12) {
            HStack(spacing: 12) {
                Button("Other Strength", systemImage: "slider.horizontal.3") { model.adjust() }
                    .buttonStyle(.glass)
                if let item = model.exportItem {
                    ShareLink(item: item, preview: SharePreview(Text("Cloaked photo"),
                                                                image: Image(decorative: result.cloaked.cgImage, scale: 1))) {
                        Label("Share", systemImage: "square.and.arrow.up")
                    }
                    .buttonStyle(.glass)
                    Button("Save…", systemImage: "square.and.arrow.down") { model.isExporting = true }
                        .buttonStyle(.glassProminent)
                }
            }
            .controlSize(.large)
            .labelStyle(.titleAndIcon)
        }
        .padding()
    }
}

struct AboutView: View {
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    section("What it does",
                            "FaceCloak finds the face in your photo. Then it makes tiny pixel changes that move how a face-recognition model sees you, while keeping the photo looking the same to people.")
                    section("Stays on this Mac",
                            "Everything happens on this Mac. FaceCloak has no account and makes no network connections. Saved photos carry no location or camera data.")
                    section("What it can’t do",
                            "Cloaking raises the bar for anyone scraping photos to build a face database. It is not a guarantee. Research has shown that newer or retrained recognition models can learn to see through cloaks. FaceCloak targets one face model, so others may be less affected. Photos you have already posted without a cloak stay matchable.")
                    section("Tips",
                            "Save as PNG and upload that file. Subtle keeps you looking like you. Balanced and Strong protect more but can leave soft patches of light on close-ups. Some sites shrink or recompress uploads, which can weaken the cloak.")
                    section("Credits",
                            "The method follows Fawkes, a research project by the SAND Lab at the University of Chicago, and uses its face model (BSD licence, Copyright 2020 SAND Lab).")
                }
                .padding()
                .frame(maxWidth: 640, alignment: .leading)
            }
            .navigationTitle("About FaceCloak")
            .toolbar {
                ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } }
            }
        }
        .frame(minWidth: 460, minHeight: 480)
    }

    private func section(_ title: LocalizedStringKey, _ body: LocalizedStringKey) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title).font(.headline)
            Text(body).foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}
