import CloakEngine
import Foundation
import Observation
import os
import SwiftUI

/// Drives the one-screen flow: choose a photo, cloak it, compare, save.
@MainActor @Observable
final class CloakModel {
    enum Phase {
        case empty
        case loading
        case ready(Photo, face: CGRect?)
        case working(Photo, CloakProgress?)
        case done(CloakResult)
        case failed(String, photo: Photo?)
    }

    var phase: Phase = .empty
    var strength: CloakStrength = .mid
    var isImporting = false
    var isExporting = false
    var savedMessage: String?
    private(set) var exportItem: CloakedPNG?

    private var engine: CloakEngine?
    private var loadID = 0
    private var task: Task<Void, Never>?
    private let log = Logger(subsystem: "dev.facecloak.app", category: "cloak")

    var photo: Photo? {
        switch phase {
        case .ready(let p, _), .working(let p, _): p
        case .done(let r): r.original
        case .failed(_, let p): p
        case .empty, .loading: nil
        }
    }

    // MARK: Input

    func load(data: Data) {
        task?.cancel()
        phase = .loading
        exportItem = nil
        loadID += 1
        let id = loadID
        task = Task {
            do {
                let photo = try await Task.detached(priority: .userInitiated) { try Photo(data: data) }.value
                phase = .ready(photo, face: nil)
                log.debug("Finding face")
                let face: CGRect?
                do {
                    face = try await CloakEngine.detectFace(photo)
                } catch {
                    log.error("Face finding failed: \(error.localizedDescription, privacy: .public)")
                    face = nil
                }
                log.debug("Face finding done: \(face != nil, privacy: .public)")
                if id == loadID, case .ready = phase {
                    if let face {
                        phase = .ready(photo, face: face)
                    } else {
                        phase = .failed(String(localized: "No face was found in this photo. Try one where your face is clear and facing the camera."), photo: photo)
                    }
                }
            } catch {
                log.error("Load failed: \(error.localizedDescription, privacy: .public)")
                phase = .failed(error.localizedDescription, photo: nil)
            }
        }
    }

    func load(url: URL) {
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
        do {
            load(data: try Data(contentsOf: url))
        } catch {
            phase = .failed(String(localized: "This file could not be opened."), photo: nil)
        }
    }

    private func loadEngine() async throws -> CloakEngine {
        if let engine { return engine }
        let made = try await Task.detached(priority: .userInitiated) { try CloakEngine(bundle: .main) }.value
        engine = made
        return made
    }

    // MARK: Cloaking

    func cloak() {
        guard case .ready(let photo, _) = phase else { return }
        let strength = strength
        phase = .working(photo, nil)
        task = Task {
            do {
                let engine = try await loadEngine()
                let result = try await engine.cloak(photo, strength: strength) { p in
                    Task { @MainActor in
                        guard case .working(let ph, _) = self.phase else { return }
                        self.phase = .working(ph, p)
                    }
                }
                let png = try await Task.detached(priority: .userInitiated) { try result.pngData() }.value
                exportItem = CloakedPNG(data: png)
                phase = .done(result)
                log.info("Cloaked in \(result.seconds, privacy: .public) s, distance \(result.optimizedFeatureDistance, privacy: .public)")
            } catch CloakError.cancelled {
                phase = .ready(photo, face: nil)
            } catch is CancellationError {
                phase = .ready(photo, face: nil)
            } catch {
                log.error("Cloak failed: \(error.localizedDescription, privacy: .public)")
                phase = .failed(error.localizedDescription, photo: photo)
            }
        }
    }

    func cancel() { task?.cancel() }

    /// Back to the chosen photo to try another strength.
    func adjust() {
        if case .done(let r) = phase {
            exportItem = nil
            phase = .ready(r.original, face: r.faceRect.rect)
        }
    }

    func startOver() {
        task?.cancel()
        exportItem = nil
        phase = .empty
    }

    func exportFinished(_ result: Result<URL, Error>) {
        switch result {
        case .success(let url):
            savedMessage = String(localized: "Saved as \(url.lastPathComponent)")
        case .failure(let error):
            savedMessage = String(localized: "Could not save. \(error.localizedDescription)")
        }
    }
}
