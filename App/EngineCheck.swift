#if DEBUG
import CloakEngine
import Foundation

/// Debug launch argument `--engine-check`: runs the bundled model and the optimiser on a
/// synthetic picture at each strength and prints the results, then exits. Used to prove the
/// GPU path works without needing a face photo.
enum EngineCheck {
    static func runIfRequested() {
        guard ProcessInfo.processInfo.arguments.contains("--engine-check") else { return }
        Task.detached {
            do {
                let start = Date()
                let engine = try CloakEngine(bundle: .main)
                print("engine-check: model loaded in \(Int(Date().timeIntervalSince(start) * 1000)) ms")
                let side = engine.layout.context
                var face = [Float](repeating: 0, count: side * side * 3)
                for y in 0 ..< side { for x in 0 ..< side {
                    let i = (y * side + x) * 3
                    face[i] = 128 + 90 * sin(Float(x) / 9)
                    face[i + 1] = 128 + 80 * cos(Float(y) / 11)
                    face[i + 2] = 128 + 60 * sin(Float(x + y) / 15)
                } }
                for s in CloakStrength.allCases {
                    let t = Date()
                    let r = try await engine.cloakAligned(face, strength: s)
                    print(String(format: "engine-check: %@ distance %.3f dssim %.4f in %.1f s",
                                 s.rawValue, r.distance, r.dssim, Date().timeIntervalSince(t)))
                }
                print("engine-check: OK")
            } catch {
                print("engine-check: FAILED \(error.localizedDescription)")
            }
            exit(0)
        }
    }
}
#endif
