# FaceCloak: cloak face photos against face recognition, on the Mac

Read this first. `README.md` is the public description. Decisions and measurements live in `docs/`.

| File | What it holds |
|---|---|
| `docs/DECISIONS.md` | Every choice that departs from the reference method or fills a gap. Append when you decide something. |
| `docs/RESULTS.md` | Measurements: model parity, optimiser comparison with Python Fawkes, timings. |

## What it is

One screen: choose or drop a photo, Vision finds the largest face, the user picks Subtle (default), Balanced or Strong (`low`, `mid`, `high` in code), the app cloaks the face, shows original, cloaked and the brightened changes, and saves or shares a PNG. No accounts, no network, no analytics. The Mac app is sandboxed without the network entitlement.

The method is Fawkes 1.0 (SAND Lab, University of Chicago): gradient steps in tanh space that push the face embedding away from the original while a DSSIM budget keeps the change hard to see. It raises the bar. It is not a guarantee, and the app says so.

## Layout

| Path | What |
|---|---|
| `App/` | SwiftUI Mac app (macOS 27 only. iOS was dropped on 6 Dec 2026). `CloakModel` drives the flow. `EngineCheck.swift` is the debug `--engine-check` flag. |
| `Packages/CloakEngine/` | The engine. `FaceNetGraph` (MPSGraph ResNet50 + loss + autodiff), `CloakOptimizer` (the Fawkes loop), `CloakEngine` (actor: Vision face finding, align, paste back), `AgeMask` (Vision landmarks to brighten/darken masks). `CloakLayout.robust` is the app default, `.reference` is Fawkes' crop, `Photo` (decode, upright, PNG without metadata). `cloak-cli` for the spike and comparisons. |
| `Model/` | The converted model, `extractor_2.json` + `.bin` (fp16, 80 MB). Bundled as a folder. Git-ignored. Never publish it. |
| `Tools/` | `convert_weights.py` (Keras .h5 to the app format, BatchNorm folded), `extract_model.py` (take the .h5 out of the archived Fawkes binary, md5-checked), `fawkes_reference.py` (run Python Fawkes, judge any cloaked image, `JUDGE_BOX=x,y,w,h` to force the judge's face box), `optimizer_parity.py`. `Tools/models/` holds the original .h5 files (git-ignored). |

## The face model

The original download host is gone. The two Keras models were taken out of the archived official `fawkes_binary_linux-v1.0.zip` (a PyInstaller binary, read without running it) with `Tools/extract_model.py`. Full steps in README, "Getting the face model". md5 `extractor_2.h5` ce703d481db2b83513bbdafa27434703, `extractor_0.h5` 94854151fd9077997d69ceda107f9c6b. To rebuild `Model/`:

```bash
<python with tensorflow 2.15 + keras 2.15> Tools/convert_weights.py Tools/models/extractor_2.h5 Model/extractor_2 --dtype float16
```

## Build and test

XcodeGen is at `~/Applications/xcodegen-dl/xcodegen/bin/xcodegen`. Regenerate after changing `project.yml` or adding files.

```bash
~/Applications/xcodegen-dl/xcodegen/bin/xcodegen generate
```

```bash
xcodebuild -scheme FaceCloak -destination 'platform=macOS' -derivedDataPath build/dd CODE_SIGNING_ALLOWED=NO build
```

```bash
swift test --package-path Packages/CloakEngine
```

```bash
swift build -c release --package-path Packages/CloakEngine && Packages/CloakEngine/.build/release/cloak-cli cloak Model/extractor_2 <photo> mid out.png
```

`--reference` (anywhere in `cloak-cli` arguments) uses Fawkes' exact single crop instead of the app's robust layout. `FACECLOAK_TRACE=1` prints every optimiser step. `FACECLOAK_LIMIT_LOW|MID|HIGH` override the per-pixel caps, `FACECLOAK_COLOUR` the colour share, `FACECLOAK_SMOOTH` the blur sigma, `FACECLOAK_DARKEN` the darkening share, `FACECLOAK_ZONEBRIGHT` the brightening allowed in age zones, and `FACECLOAK_AGEMASK=0` turns the landmark zones off, for tuning. `cloak-cli mask <weights> <photo> <out.png>` tints the zones: red where darkening is not allowed. `FACECLOAK_SEED` and `FACECLOAK_ATTEMPTS` override the start.

`--open <file>` (debug) opens a photo at launch. `--engine-check` (debug) runs the model and optimiser on a synthetic picture and prints results.

## Rules (same as the owner's other apps)

- Swift 6, strict concurrency complete, zero warnings. Cloaking runs off the main thread (debug asserts check it).
- No third-party dependencies. Only Apple frameworks (MPSGraph, Vision, Accelerate, ImageIO).
- No network calls, no analytics, nothing about the photo in logs.
- Plain copy: short sentences, no semicolons. Do not name other apps as a reference for the design.
- Never redistribute the model files. Never commit them, and never publish a DMG that bundles them.
- `dist/` (git-ignored) holds local DMGs. They are signed with an Apple Development certificate and not notarized (no Developer ID yet). README, "Release builds", has the notarization steps.
- Licence: MIT for FaceCloak's code (`LICENSE`). The Fawkes BSD-3 notice is in `THIRD_PARTY_NOTICES.md` and ships in the app as `Model/FAWKES-LICENSE.txt`.
