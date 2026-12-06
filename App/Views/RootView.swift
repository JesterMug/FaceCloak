import CloakEngine
import PhotosUI
import SwiftUI

struct RootView: View {
    @Environment(CloakModel.self) private var model
    @State private var pickerItem: PhotosPickerItem?
    @State private var showAbout = false

    var body: some View {
        @Bindable var model = model
        NavigationStack {
            content
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .navigationTitle("FaceCloak")
                .toolbar { toolbar }
                .overlay(alignment: .top) { savedToast }
        }
        .sheet(isPresented: $showAbout) { AboutView() }
        .fileImporter(isPresented: $model.isImporting, allowedContentTypes: [.image]) { result in
            if case .success(let url) = result { model.load(url: url) }
        }
        .fileExporter(isPresented: $model.isExporting, item: model.exportItem, contentTypes: [.png],
                      defaultFilename: String(localized: "Cloaked photo")) { model.exportFinished($0) }
        .dropDestination(for: IncomingImage.self) { items, _ in
            guard let first = items.first else { return false }
            model.load(data: first.data)
            return true
        }
        .onChange(of: pickerItem) { _, item in
            guard let item else { return }
            pickerItem = nil
            Task {
                if let image = try? await item.loadTransferable(type: IncomingImage.self) {
                    model.load(data: image.data)
                } else {
                    model.phase = .failed(String(localized: "This photo could not be opened."), photo: nil)
                }
            }
        }
    }

    @ViewBuilder private var content: some View {
        switch model.phase {
        case .empty:
            EmptyStateView(pickerItem: $pickerItem)
        case .loading:
            ProgressView("Opening photo…")
        case .ready(let photo, let face):
            PrepareView(photo: photo, face: face)
        case .working(let photo, let progress):
            WorkingView(photo: photo, progress: progress)
        case .done(let result):
            ResultView(result: result)
        case .failed(let message, let photo):
            ContentUnavailableView {
                Label("Can’t Cloak This Photo", systemImage: "exclamationmark.triangle")
            } description: {
                Text(message)
            } actions: {
                PhotosPicker(selection: $pickerItem, matching: .images) {
                    Text("Choose Another Photo")
                }
                .buttonStyle(.glassProminent)
                if photo == nil {
                    Button("Start Over") { model.startOver() }
                }
            }
        }
    }

    @ToolbarContentBuilder private var toolbar: some ToolbarContent {
        ToolbarItem(placement: .navigation) {
            Button("About FaceCloak", systemImage: "info.circle") { showAbout = true }
        }
        if model.photo != nil {
            ToolbarItem(placement: .primaryAction) {
                Menu("New Photo", systemImage: "photo.badge.plus") {
                    Button("Choose from Files…", systemImage: "folder") { model.isImporting = true }
                    Button("Start Over", systemImage: "arrow.counterclockwise") { model.startOver() }
                }
            }
        }
    }

    @ViewBuilder private var savedToast: some View {
        if let message = model.savedMessage {
            Text(message)
                .font(.callout.weight(.medium))
                .padding(.horizontal, 16).padding(.vertical, 10)
                .glassEffect(.regular, in: .capsule)
                .padding(.top, 8)
                .transition(.move(edge: .top).combined(with: .opacity))
                .task {
                    try? await Task.sleep(for: .seconds(3))
                    withAnimation { model.savedMessage = nil }
                }
                .accessibilityAddTraits(.isStaticText)
        }
    }
}

struct EmptyStateView: View {
    @Environment(CloakModel.self) private var model
    @Binding var pickerItem: PhotosPickerItem?

    var body: some View {
        ContentUnavailableView {
            Label("Protect a Profile Photo", systemImage: "face.dashed")
        } description: {
            Text("Choose a photo of yourself. FaceCloak changes it in small ways people barely notice, so face-recognition systems link it to you less well. Your photo never leaves this device.")
        } actions: {
            PhotosPicker(selection: $pickerItem, matching: .images) {
                Text("Choose Photo")
            }
            .buttonStyle(.glassProminent)
            .controlSize(.large)
            Button("Choose from Files…") { model.isImporting = true }
            Text("Or drop a photo here.")
                .font(.callout)
                .foregroundStyle(.secondary)
        }
    }
}
