import SwiftUI

@main
struct FaceCloakApp: App {
    @State private var model = CloakModel()

    init() {
        #if DEBUG
        EngineCheck.runIfRequested()
        #endif
    }

    var body: some Scene {
        WindowGroup {
            RootView()
                .environment(model)
                #if DEBUG
                .task {
                    // Debug: `--open <file>` starts with a photo loaded, for UI checks.
                    let args = ProcessInfo.processInfo.arguments
                    if let i = args.firstIndex(of: "--open"), i + 1 < args.count {
                        model.load(url: URL(fileURLWithPath: args[i + 1]))
                    }
                }
                #endif
        }
        .defaultSize(width: 900, height: 720)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("Open Photo…") { model.isImporting = true }
                    .keyboardShortcut("o")
            }
        }
    }
}
