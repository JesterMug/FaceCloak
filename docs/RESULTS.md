# Results

Mac: M2 Pro, macOS 27.2.1. Python reference: Fawkes 1.0.4, TensorFlow 2.15.1 on CPU (legacy Adadelta, see DECISIONS).

## 1. Model parity (6 Dec 2026)

Same 112x112 input through the Keras model and the MPSGraph port, unit embeddings compared.

| Weights | Cosine to TensorFlow | Max abs difference |
|---|---|---|
| fp32 | 1.000000 | 6.9e-7 |
| fp16 (shipped) | 0.999984 | 2.0e-3 |

Loss gradient for one random modifier, Swift against TensorFlow: cosine 1.0000, norm ratio 1.0001.

## 2. Optimiser, same 112x112 input (synthetic, no face needed)

Metric: squared L2 between unit extractor_2 embeddings of input and output (0 = same, 2 = unrelated, 4 = opposite). Both use extractor_2 only.

| Mode | DSSIM budget | Python Fawkes, 3 runs | Python time | FaceCloak, best of 3 starts | FaceCloak time |
|---|---|---|---|---|---|
| Low | 0.004 | 2.87, 3.08, 3.22 | 13 s | 3.02 (DSSIM 0.0040) | 1.8 s |
| Mid | 0.012 | 3.19, 3.20, 3.30 | 24 s | 3.29 (DSSIM 0.0113) | 2.8 s |
| High | 0.017 | 3.37, 3.46, 3.73 | 47 s | 3.52 (DSSIM 0.0167) | 4.9 s |

Single FaceCloak starts over six seeds: Low 2.57 to 3.05, Mid 2.51 to 3.33, High 2.83 to 3.60. Same range as the reference. Both stay inside the DSSIM budget.

Sections 1 and 2 used the single Fawkes crop (`--reference`). The app now uses the robust layout (section 3). On the synthetic input the robust layout reaches 1.61 / 3.16 / 3.36 (Low / Mid / High).

## 3. Real face, end to end (6 Dec 2026)

Measured with version 0.1.0 from the JPEG (FaceCloak decoded it with ImageIO, which differs from PIL by up to 41 levels, so its DSSIM here is inflated). Current numbers are in section 5.

Photo: a public-domain NASA portrait, 2400x3000 JPEG. Face box from Vision 190x190, from MTCNN (Fawkes) 211x271, offset about 20 px.

Both tools cloak the photo, then one judge measures every output the same way: find the face, crop it the Fawkes way, embed with both extractors, compare to the original. Squared L2 between unit embeddings (0 = same, 2 = unrelated). extractor_0 is the EfficientNet FaceCloak never trains against.

| Judge crop | Tool | Low e2 (e0) | Mid e2 (e0) | High e2 (e0) |
|---|---|---|---|---|
| MTCNN box (Fawkes' own) | Python Fawkes | 0.66 (0.17) | 2.06 (2.24) | 2.78 (2.52) |
| MTCNN box | FaceCloak, robust | 1.13 (0.67) | 2.03 (1.37) | 2.07 (1.89) |
| MTCNN box | FaceCloak, single crop (old) | 0.22 | 0.61 | 0.85 |
| Vision box | Python Fawkes | 0.16 (0.14) | 1.60 (1.64) | 1.60 (1.55) |
| Vision box | FaceCloak, robust | 1.64 (0.94) | 2.29 (1.64) | 2.76 (1.92) |

What this says:
- Both cloaks depend on where the attacker crops the face. A 20 px shift of the box took Fawkes High from 2.78 to 1.60 and the old single-crop FaceCloak from 2.79 to 0.85.
- The robust layout optimises over four crops (section in DECISIONS). Its worst case across the two judge crops beats Fawkes at every strength: Low 1.13 against 0.16, Mid 2.03 against 1.60, High 2.07 against 1.60.
- On Fawkes' own crop Fawkes still leads at High (2.78 against 2.07). Fawkes Mid and High also train against extractor_0, which shows in the e0 column.
- Visible change: face-crop DSSIM on the MTCNN crop is higher for FaceCloak (Low 0.0056 against 0.0022, Mid 0.012 against 0.010, High 0.017 against 0.014). At High both leave visible blotches on the skin. Mid looks clean for both.

| | Python Fawkes (CPU) | FaceCloak (M2 Pro GPU) |
|---|---|---|
| Time, Low / Mid / High | 13 s / 78 s / 156 s | 3 s / 4 s / 8 s (CLI), 9 s Mid in the app |
| Peak memory | 1.5 / 2.9 / 2.9 GB | about 0.9 GB |

## 4. Platforms

- Mac: builds, cloaks end to end in the app (load, face box, Medium and High, result, changes view, zoom). Save panel and Share were not driven.
- iOS: dropped on 6 Dec 2026 (see DECISIONS). Before that it built and ran in the Simulator, where MPSGraph could not run the model.
- `swift test`: 5 tests pass, two of them run the model.

## 5. Visibility fix: large faces (7 Dec 2026)

The owner tried 0.1.0 on their own photo: even Low made the face look deformed. Reproduced on a realistic headshot: the NASA portrait cropped and enlarged with Lanczos to 1924x2405, face 664 px (Vision), saved as PNG so both decoders read the same pixels.

Cause: the change is computed on a 160 px square and scaled up about 6x. Fawkes' ±15 levels then become broad patches of light, shade and colour over the eyes, nose and mouth, which read as a different face shape. DSSIM hardly sees them (0.1.0 Low: 0.0033 at full size, inside its 0.004 budget). A second issue: when nothing within the budget moved the face past 0.3, the loop kept its last step, up to DSSIM 0.015 (about 4x Low's budget). It did not fire on this photo but could on others.

Fix (see DECISIONS): no fallback past the budget, a smooth per-strength cap on per-pixel change (4 / 6 / 10 levels), colour change held to a quarter of the brightness change, a soft face oval, more steps for Low and Medium, a clamp after scaling up.

Headshot, face box only. Round trip = FaceCloak re-finds the face in the saved PNG (Vision) and measures extractor_2 distance.

| | Low | Medium | High |
|---|---|---|---|
| Round trip, 0.1.0 | 1.74 | 2.67 | 2.79 |
| Round trip, now | 0.85 | 2.01 | 2.58 |
| Judge, MTCNN crop, e2 (e0), 0.1.0 | 1.19 (0.71) | 2.14 (1.62) | 2.29 (1.77) |
| Judge, MTCNN crop, e2 (e0), now | 0.72 (0.42) | 1.37 (0.96) | 1.94 (1.54) |
| DSSIM full size, 0.1.0 / now | 0.0033 / 0.0028 | 0.0085 / 0.0065 | 0.0116 / 0.0101 |
| DSSIM at 400x400, 0.1.0 / now | 0.0090 / 0.0076 | 0.0216 / 0.0223 | 0.0290 / 0.0333 |
| Largest pixel change, 0.1.0 / now | 25 / 4 | 26 / 6 | 28 / 10 |
| Time | 5.1 s | 5.8 s | 8.1 s |

Peak memory 0.96 GB (cloak-cli). DSSIM barely moves between versions, which is the point: it was never the measure that caught the problem. Judged by eye at 1:1 and at 400x400 (`docs/images/before-after-400px.jpg`): 0.1.0 reshaped the face at every strength. Now Low looks unchanged, Medium shows faint mottling, High shows patchy shading.

Original NASA photo (190 px face), redone from a PNG of the PIL-decoded pixels. The 0.1.0 numbers in section 3 were run from the JPEG, which ImageIO and PIL decode up to 41 levels apart, so FaceCloak's DSSIM there was inflated. Fawkes' were not (it decodes with PIL).

| Judge crop | Version | Low | Medium | High |
|---|---|---|---|---|
| MTCNN | 0.1.0 | 1.20 (0.77) | 1.79 (1.57) | 2.08 (1.67) |
| MTCNN | now | 0.47 (0.44) | 1.13 (0.87) | 1.71 (1.37) |
| Vision | 0.1.0 | 1.53 (0.92) | 2.41 (1.68) | 2.80 (1.89) |
| Vision | now | 0.92 (0.43) | 1.80 (1.07) | 2.34 (1.64) |

Against Fawkes on the worse crop (Fawkes 0.16 / 1.60 / 1.60): now 0.47 / 1.13 / 1.71. FaceCloak no longer beats Fawkes at Medium. It changes the photo far less: largest pixel change 4 / 6 / 10 against Fawkes' 22 / 23 / 24.


## 6. Same person, same age: 0.3.0 (7 Dec 2026)

Problem: 0.2.0 made faces look older and a bit deformed. At 1:1 its change sat as dark lines along the smile lines, under the eyes, at the mouth corners, above the lip and on the forehead. Fix in DECISIONS (7 Dec, 0.3.0). The comparison image is `docs/images/before-after-400px.jpg`.

Large face (the 664 px headshot), MTCNN judge, extractor_2 with extractor_0 in brackets. The round trip is `cloak-cli`'s own re-detect.

| | Subtle / Low | Balanced / Medium | Strong / High |
|---|---|---|---|
| 0.2.0 judge | 0.72 (0.42) | 1.37 (0.96) | 1.94 (1.54) |
| 0.3.0 judge | 0.46 (0.32) | 0.78 (0.58) | 1.11 (0.87) |
| 0.2.0 round trip | 0.85 | 2.01 | 2.58 |
| 0.3.0 round trip | 0.43 | 0.85 | 1.19 |
| 0.3.0 largest pixel change | 8 | 11 | 15 |
| 0.3.0 mean change on the face box | 2.6 | 3.7 | 4.9 |
| 0.3.0 DSSIM, face box at full size / at 400 px | 0.0011 / 0.0044 | 0.0020 / 0.0090 | 0.0027 / 0.0140 |
| 0.3.0 time | 8 s | 8 s | 14 s |

Original NASA photo (190 px face), MTCNN judge: 0.3.0 gives 0.35 (0.27) / 0.65 (0.46) / 0.91 (0.69), against 0.2.0's 0.47 / 1.13 / 1.71 and Fawkes' 0.16 / 1.60 / 1.60. 0.3.0 still beats Fawkes at Low, but is behind at Medium and High. Fawkes changes pixels by up to 24 levels to get there.

By eye at 1:1 and at 400x400, on the headshot only:
- Under the eyes: no added shading or bags at any strength. Strong is very slightly brighter there.
- Smile lines and mouth corners: no deepening. 0.2.0's dark line along the right smile line is gone.
- Forehead and between the brows: no added lines.
- Skin: no mottling or colour patches at Subtle. Balanced and Strong show soft, broad patches of light at 1:1, and the chin and jaw are a little darker at Strong. At 400x400 all three look like the original.

Peak memory footprint 1.02 GB (cloak-cli, Strong, `time -l`), up from 0.96 GB. The extra is the blur and the second mask channel.

Protection fell about 40% from 0.2.0. Subtle now nearly always shows the "Weak protection" notice (match score above 60%). That is the honest trade for the default looking like the person.
