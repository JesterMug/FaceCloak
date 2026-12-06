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
