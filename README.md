<p align="center"><img src="App/Resources/Assets.xcassets/AppIcon.appiconset/icon-512.png" width="128" alt="FaceCloak icon"></p>

# FaceCloak

A Mac app that adds a small, hard-to-see change to the faces in your photos, so face-recognition systems trained on scraped pictures are less likely to match them to you. Everything happens on your Mac. No account, no upload, no network access at all.

FaceCloak is a native SwiftUI port of [Fawkes](https://github.com/Shawn-Shan/fawkes) (SAND Lab, University of Chicago), running on the Mac's GPU through Metal Performance Shaders Graph.

> **It raises the bar. It is not a guarantee.** Read [Limits](#limits) before relying on it.

## What it does

1. Open or drop a photo (⌘O, or drag it onto the window).
2. Apple Vision finds the largest face.
3. Pick a strength: **Subtle** (the default), **Balanced** or **Strong**.
4. FaceCloak changes the face area within a fixed visibility budget, steering a face-recognition model's view of the face as far from the original as it can.
5. Compare **Original**, **Cloaked** and **Changes** (the difference, brightened 10x). Zoom to the face. Click and hold to flash the original.
6. Save or share the cloaked photo as a PNG. Location, camera and other metadata are dropped.

A typical photo takes 3 to 10 seconds on an M2 Pro.

| Strength | Visibility budget (DSSIM) | Largest change per pixel | Steps | Notes |
|---|---|---|---|---|
| Subtle | 0.004 | 8 levels | 80 | Default. Looks like you. Light protection, often reported as weak (the app says so). |
| Balanced | 0.012 | 11 levels | 100 | More protection. Skin may look a touch brighter in places. |
| Strong | 0.017 | 15 levels | 150 | Most protection. Soft patches of light on close-ups. |

No strength ever goes over its own budget. When a strength can't move a face far within it, the result screen says the protection is weak instead of quietly changing the photo more.

![Before and after the visibility fix, as a 400x400 profile picture](docs/images/before-after-400px.jpg)

*Version 0.2.0 (top) against 0.3.0 (bottom) at 400x400, on a public-domain NASA portrait with a 664 px face. 0.2.0 added shade along smile lines, under the eyes and above the lip, which read as older. 0.3.0 keeps those areas out of the change.*

## Limits

Please read these. Cloaking is an arms race, and the defender moves first.

- **Adaptive models can learn to see through it.** Radiya-Dixit, Hong, Carlini and Tramèr, ["Data Poisoning Won't Save You From Facial Recognition"](https://arxiv.org/abs/2106.14851) (ICLR 2022), show that a model trainer who knows about Fawkes-style cloaks can train robustly against them, and that newer face models, trained after the cloak was made, are often unaffected by it. A cloak you publish today must hold against every model built in the future. It probably won't.
- **It only targets one face model.** FaceCloak optimises against Fawkes' `extractor_2` (a ResNet50). Fawkes also uses a second model (`extractor_0`, EfficientNet-B5) at its Medium and High. FaceCloak does not yet. Transfer to other models is partial (see [Results](#results)).
- **Crops matter.** A cloak tuned to one face crop weakens when a scraper crops the face differently. FaceCloak optimises over four crops at once to reduce this, but it cannot cover every detector.
- **Invisible and strong pull against each other.** To keep faces looking like themselves, FaceCloak changes them less than Fawkes does. Since 0.3.0 FaceCloak gives up roughly 40% of 0.2.0's movement so that faces keep their age and shape. Subtle often barely moves the face, and the app says so.
- **Recompression weakens it.** Sites that heavily resize or JPEG-compress uploads blur the change. FaceCloak saves PNG to avoid adding loss itself.
- **One face per photo.** The largest face is cloaked. Others are left alone.
- **Photos already online stay as they are.** Cloaking helps only for photos you publish from now on, and only if most of your new photos are cloaked.

**Subtle** is the default because it keeps you looking like you. Use **Balanced** or **Strong** when protection matters more than a perfect close-up.

## How it works

| Part | What |
|---|---|
| Face finding | Apple Vision `DetectFaceRectanglesRequest`. Largest face, at least 30 px. |
| Face model | Fawkes `extractor_2`: Keras ResNet50 plus a 512-d dense head, BatchNorm folded into the convolutions at conversion time, stored as fp16 (80 MB). Rebuilt layer by layer in MPSGraph. Output matches TensorFlow to cosine 1.000000 (fp32) and 0.99998 (fp16). |
| Optimiser | The Fawkes 1.0.4 loop: perturbation in tanh space, loss = penalty × max(DSSIM − budget, 0)² − weight × feature distance, Adadelta with a sign-step restart, adaptive weighting around the budget. Gradients come from MPSGraph automatic differentiation (checked against TensorFlow: cosine 1.0000). |
| Visibility limits | Fawkes lets every pixel move ±15 levels. On a large face that change is scaled up into broad patches of light, shade and colour that read as a different face shape, and DSSIM barely notices them. FaceCloak caps the change per strength (8, 11, 15 levels) with a smooth cap that keeps gradients alive, blurs it so it reads as soft light rather than texture, keeps it mostly to brightness (colour at 15%), lets it darken only a quarter as far as it brightens, and fades it out with a soft oval around the face so hair, ears and background stay untouched. Apple Vision face landmarks mark the zones where shade reads as age (under the eyes, smile lines, mouth corners, forehead, between the brows): there the change may only brighten, at half strength. All three are part of the graph, so the optimiser plans for them. The `--reference` mode in `cloak-cli` keeps Fawkes' exact behaviour. |
| Robust crops | Instead of Fawkes' single crop, FaceCloak works on a square 1.5x the face box, scaled to 160 px, and averages the feature loss over four shifted and scaled 112 px crops of it. Crops are differentiable sampling-matrix products inside the graph. |
| Seeds | Three seeded starts per photo, keeping the one that moved the face furthest within budget. Same photo and strength give the same output. Never a fallback past the budget. |
| Output | The change is pasted back into the full-resolution photo. The rest of the photo is untouched. PNG without metadata. |
| Score | The result screen re-finds the face in the cloaked photo, crops it the way Fawkes does, and reports how closely the model still matches it to the original (100% = unchanged). |

Code map:

| Path | What |
|---|---|
| `App/` | The SwiftUI Mac app. `CloakModel` drives the flow. |
| `Packages/CloakEngine/` | The engine as a Swift package: `FaceNetGraph` (MPSGraph network, loss, autodiff), `CloakOptimizer` (the Fawkes loop), `CloakEngine` (actor: Vision, cropping, paste-back), `Photo` (decode, PNG export). Also `cloak-cli` for batch runs and comparisons. |
| `Tools/` | Python: model extraction and conversion, and the Fawkes reference harness used for the results below. |
| `docs/` | `DECISIONS.md` (every departure from Fawkes and why) and `RESULTS.md` (all measurements). |

No third-party code. Only Apple frameworks: SwiftUI, MPSGraph, Metal, Vision, Accelerate, ImageIO. The app is sandboxed without the network entitlement.

## Results

Measured on an M2 Pro against Python Fawkes 1.0.4 (TensorFlow 2.15, CPU). Full details in [docs/RESULTS.md](docs/RESULTS.md).

**Same input, same crop** (optimiser parity on a synthetic 112 px input. Squared distance between unit face embeddings, 0 = unchanged, 2 = unrelated):

| Strength | Python Fawkes (3 runs) | FaceCloak (best of 3 starts) | Time, Fawkes / FaceCloak |
|---|---|---|---|
| Low | 2.87, 3.08, 3.22 | 3.02 | 13 s / 1.8 s |
| Medium | 3.19, 3.20, 3.30 | 3.29 | 24 s / 2.8 s |
| High | 3.37, 3.46, 3.73 | 3.52 | 47 s / 4.9 s |

**Real photo, end to end** (public-domain NASA portrait, 190 px face). Each output was judged with two different face crops, the one Fawkes' own detector (MTCNN) finds and the one Apple Vision finds. Brackets: the second Fawkes model, which FaceCloak never trains against.

| Judge crop | Tool | Low | Medium | High |
|---|---|---|---|---|
| MTCNN | Python Fawkes | 0.66 (0.17) | 2.06 (2.24) | 2.78 (2.52) |
| MTCNN | FaceCloak | 0.47 (0.44) | 1.13 (0.87) | 1.71 (1.37) |
| Vision | Python Fawkes | 0.16 (0.14) | 1.60 (1.64) | 1.60 (1.55) |
| Vision | FaceCloak | 0.92 (0.43) | 1.80 (1.07) | 2.34 (1.64) |

- On the worse of the two crops: Low 0.47 against Fawkes 0.16, Medium 1.13 against 1.60, High 1.71 against 1.60. Fawkes is stronger at Medium and on its own crop.
- FaceCloak's largest change to any pixel is 4 / 6 / 10 levels. Fawkes' is 22 to 24.
- Python Fawkes took 13 / 78 / 156 s and up to 2.9 GB. FaceCloak took 3 / 5 / 8 s and under 1 GB.

**Large face** (the same portrait cropped and enlarged so the face is 664 px, like a modern headshot), MTCNN crop:

| | Low | Medium | High |
|---|---|---|---|
| FaceCloak 0.1.0 | 1.19 (0.71) | 2.14 (1.62) | 2.29 (1.77) |
| FaceCloak 0.2.0 | 0.72 (0.42) | 1.37 (0.96) | 1.94 (1.54) |
| FaceCloak 0.3.0 (Subtle / Balanced / Strong) | 0.46 (0.32) | 0.78 (0.58) | 1.11 (0.87) |
| Largest pixel change, 0.1.0 / 0.2.0 / 0.3.0 | 25 / 4 / 8 | 26 / 6 / 11 | 28 / 10 / 15 |

Version 0.1.0 visibly reshaped faces this size at every strength. 0.2.0 kept the shape but made faces look older. 0.3.0 keeps age and shape and gives up about 40% of 0.2.0's movement for it. See `docs/RESULTS.md` section 6.

These numbers come from one photo and the models the tools themselves use. They say the port is faithful and fast. They do not say any real-world system is fooled.

## Requirements

- macOS 27 on Apple Silicon (only an M2 Pro was tested).
- To build: Xcode 27 and [XcodeGen](https://github.com/yonaskolb/XcodeGen).
- To get the model: Python 3 with TensorFlow 2.15 (conversion only, not needed at runtime).

## Getting the face model

The model weights are **not** in this repository and must not be committed or published. You make them once on your own machine.

Fawkes used to download its models from `mirror.cs.uchicago.edu`, which no longer exists. The official Fawkes 1.0 Linux release is still on the Internet Archive and contains them:

1. Download the archived `fawkes_binary_linux-v1.0.zip`:
   `https://web.archive.org/web/20210523010255id_/https://mirror.cs.uchicago.edu/fawkes/files/1.0/fawkes_binary_linux-v1.0.zip`
2. Unzip it into its own folder. It holds one Linux executable, `protection`. **Do not run it.** The script below only reads it.
3. Extract and check the model:
   ```bash
   python3 -I Tools/extract_model.py /path/to/protection Tools/models extractor_2
   ```
   It prints the md5 and refuses a file that doesn't match. Expected md5 values:
   - `extractor_2.h5` `ce703d481db2b83513bbdafa27434703`
   - `extractor_0.h5` `94854151fd9077997d69ceda107f9c6b` (only for comparisons)
4. Convert it to FaceCloak's format (BatchNorm folded, fp16), in a Python environment with `tensorflow==2.15` and `h5py`:
   ```bash
   python Tools/convert_weights.py Tools/models/extractor_2.h5 Model/extractor_2 --dtype float16
   ```
   This writes `Model/extractor_2.json` and `Model/extractor_2.bin` (80 MB). Both are git-ignored.

## Build and run

```bash
~/path/to/xcodegen generate
```

```bash
xcodebuild -scheme FaceCloak -destination 'platform=macOS' -derivedDataPath build/dd build
```

Or open `FaceCloak.xcodeproj` in Xcode and run. Set your own team in `Config/Shared.xcconfig` (`DEVELOPMENT_TEAM`) to sign.

Tests (two of them need the model in `Model/` and skip without it):

```bash
swift test --package-path Packages/CloakEngine
```

Command line, for batch use and comparisons:

```bash
swift build -c release --package-path Packages/CloakEngine
```

```bash
Packages/CloakEngine/.build/release/cloak-cli cloak Model/extractor_2 photo.jpg mid cloaked.png
```

Add `--reference` to use Fawkes' exact single crop instead of the robust layout. `FACECLOAK_TRACE=1` prints every optimiser step.

## Release builds

`dist/` (git-ignored) holds locally built DMGs. They bundle the converted model, so they are for your own use and must not be published while the model's redistribution is unclear.

The current DMG is signed with an Apple Development certificate and **not notarized**. macOS will block it on other Macs. On your own Mac, right-click the app and choose Open the first time, or allow it in System Settings → Privacy & Security.

To notarize later:

1. Get a **Developer ID Application** certificate (paid Apple Developer Program) and set `DEVELOPMENT_TEAM` to its team.
2. Archive and export with Developer ID signing and the hardened runtime (already on in `Config/Shared.xcconfig`).
3. Store notary credentials once, yourself, in the keychain (it asks for an app-specific password):
   ```bash
   xcrun notarytool store-credentials facecloak-notary --apple-id <your Apple ID> --team-id <TEAMID>
   ```
4. Build the DMG from the exported app, sign it with the same identity, then submit and staple:
   ```bash
   xcrun notarytool submit dist/FaceCloak.dmg --keychain-profile facecloak-notary --wait
   ```
   ```bash
   xcrun stapler staple dist/FaceCloak.dmg
   ```

## Privacy

- No network access (the sandbox has no network entitlement).
- No analytics, no accounts, no logs of photo content.
- Photos are read only when you open them and written only where you save them.
- Output PNGs carry no EXIF, GPS or camera data.

## Credits and licence

FaceCloak's own code is under the [MIT licence](LICENSE).

The method and the face model are from Fawkes, by the SAND Lab at the University of Chicago, under the BSD 3-Clause licence (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). FaceCloak is not affiliated with or endorsed by its authors.

If you use this in research, cite the original paper:

> Shawn Shan, Emily Wenger, Jiayun Zhang, Huiying Li, Haitao Zheng, Ben Y. Zhao. **Fawkes: Protecting Privacy against Unauthorized Deep Learning Models.** *USENIX Security Symposium*, 2020.

```bibtex
@inproceedings{shan2020fawkes,
  title     = {Fawkes: Protecting Privacy against Unauthorized Deep Learning Models},
  author    = {Shan, Shawn and Wenger, Emily and Zhang, Jiayun and Li, Huiying and Zheng, Haitao and Zhao, Ben Y.},
  booktitle = {29th USENIX Security Symposium (USENIX Security 20)},
  year      = {2020}
}
```

And for the limits:

> Evani Radiya-Dixit, Sanghyun Hong, Nicholas Carlini, Florian Tramèr. **Data Poisoning Won't Save You From Facial Recognition.** *ICLR*, 2022.
