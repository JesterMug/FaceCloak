# Decisions

**6 Dec 2026. MPSGraph, not MLX or Core ML.** Core ML cannot compute input gradients on device. MLX Swift would work but is a third-party package, and the owner's apps allow none. MPSGraph has automatic differentiation, ships with the OS on iPhone, iPad and Mac, and matched TensorFlow exactly.

**6 Dec 2026. Only extractor_2.** Fawkes uses extractor_2 alone for Low and adds extractor_0 (an EfficientNet-B5) for Medium and High. FaceCloak uses extractor_2 for all three, with Fawkes' budget, step count and learning rate per mode. Porting extractor_0 (swish, squeeze-excite, depthwise blocks) and shipping another 90 MB is possible later. extractor_0 is used as an independent judge in the comparison.

**6 Dec 2026. BatchNorm folded at conversion, fp16 weights.** The app runs a plain conv/ReLU/add/max-pool/dense graph. fp16 storage halves the bundle (80 MB) with embedding cosine 0.99998 against fp32. Compute is fp32.

**6 Dec 2026. Vision instead of MTCNN.** `DetectFaceRectanglesRequest`, largest face, at least 30 px. The crop then follows Fawkes: mean-colour square with a 30 px margin, scaled to 112.

**6 Dec 2026. Resampling.** Fawkes resizes with PIL after Keras `array_to_img`, which stretches contrast. FaceCloak uses vImage high-quality resampling without the stretch. The cloak is the difference of two resized images in both, so the effect is small.

**6 Dec 2026. Best of three starts.** The loop is sensitive to its random start (on one input, six seeds gave L2² from 2.57 to 3.05 at Low). A run takes 1 to 2 s on the M2 Pro GPU, so the app runs three seeded starts and keeps the one that moved the embedding most within budget. Results are deterministic for a given photo and strength.

**6 Dec 2026. Adadelta restarts after step 1.** Fawkes swaps in a new modifier variable after the first step (sign step of 0.01), which in TF 2.4 gives it fresh Adadelta accumulators. FaceCloak resets them at the same point. To run the reference on Keras 2.15, the tools patch in `tf.keras.optimizers.legacy.Adadelta`.

**6 Dec 2026. MPSGraph workarounds.** (1) `clamp` returned a zero gradient, so the ±15 limit is built from `maximum` and `minimum`. (2) `MPSGraph.run` in a long async loop stalled on GPU memory residency. The graph is compiled once into an `MPSGraphExecutable` and run on the engine's own queue inside an autorelease pool. (3) `MPSGraphDevice` threw in the iOS Simulator, so the graph is compiled without one and fed `MTLBuffer`-backed data.

**6 Dec 2026. Output is PNG without metadata.** JPEG would soften the cloak. Location and camera data are dropped.

**6 Dec 2026. Robust layout: optimise over several crops.** With Fawkes' single crop, the cloak held only for that exact crop: on a real photo, judging with MTCNN's box (20 px off Vision's) took High from 2.79 to 0.85. Attackers use their own detectors, so the app now works on a square 1.5x the face box, scaled to 160, and averages the feature loss over four crops of it (sizes 106 to 160, shifted). DSSIM is measured on the whole 160 square and the change is pasted over the whole square. This costs some visibility (higher DSSIM on the face itself) and wins on the worst case. `--reference` in `cloak-cli` keeps the exact Fawkes layout for comparisons.

**6 Dec 2026. Crops inside the graph are matrix products.** MPSGraph `resize` asserted on channel layout, so each crop-and-scale is `A x plane x A^T` with bilinear sampling matrices. Exact, differentiable, cheap.

**6 Dec 2026. Decode without resampling.** Photos with orientation 1 and a long side up to 4096 are decoded as they are, so the untouched parts of the output match the input exactly. Others go through an ImageIO thumbnail with the transform applied.

**6 Dec 2026. Match score from a round trip.** The result screen's percentage re-finds the face in the cloaked output, crops it the reference way and compares embeddings (cosine, floored at 0). This measures what a scraper would see, not the optimiser's own number.

**6 Dec 2026. Mac only.** The owner dropped iOS. The Simulator could not run the model, no real iPhone was available to test, and the 80 MB model plus about 0.9 GB of working memory suits a Mac better. The engine package is macOS-only too. Bringing iOS back means restoring the multiplatform target and testing memory on a device.

**6 Dec 2026. Licence.** FaceCloak's code is MIT. The method and model are Fawkes (BSD-3, SAND Lab). Its notice is in `THIRD_PARTY_NOTICES.md` and inside the app bundle. The model files stay out of the repository.

**7 Dec 2026. Visibility before strength (supersedes the ±15 limit for the app).** 0.1.0 made large faces look deformed even at Low (RESULTS section 5). Changes, all for the robust layout only (`--reference` keeps Fawkes exactly):
- No `save_last_on_failed` fallback. A strength never goes over its own DSSIM budget. If the result barely moves the face (match cosine at least 0.6), the app says "Weak protection at this strength".
- Per-strength cap on per-pixel change: Low 4, Mid 6, High 10 levels (Fawkes: 15 for all). Chosen by eye on a 664 px face. High 8 gave little over Mid (judge 1.45 against 1.37), 11 gave 1.67 with slightly more mottling.
- The cap is smooth, limit x tanh(change / limit). A hard clip gives zero gradient at the cap, and with small caps the loop got stuck above the DSSIM budget (Low fell to 0.12).
- Colour change held to a quarter of the brightness change. Hue shifts on skin were the most visible part (purple, green and grey patches).
- A soft oval around the face (1 inside, smooth fall to 0) multiplies the change inside the graph. Hair, ears and background stay untouched and there is no square edge.
- The scaled-up change is clamped to the cap again (vImage's resampling rings past it).
- Steps: Low 40 to 80, Mid 75 to 100. The cap, not the budget, now limits most runs, so more steps find a better pattern within it.
- Cost: about a third less movement on large faces, and FaceCloak no longer beats Fawkes at Medium on the worse crop. Honest trade: Fawkes' Medium and High change pixels by up to 24 levels.
- Not done: exporting at a smaller size by default, or computing the change at a higher working resolution. The network sees the face at 112 px, so the change has to live at that scale whatever the working size.

**7 Dec 2026. Same person, same age (0.3.0).** 0.2.0 made faces look older: its change settled as dark lines along the smile lines, under the eyes, at the mouth corners and on the forehead (RESULTS section 6). Changes, robust layout only:
- Gaussian blur on the change inside the graph (sigma 3 px at the 160 px working size), so it reads as soft light, not texture or creases.
- Darkening limited to a quarter of the brightening cap. Dark detail is what reads as age; broad brightening reads as lighting.
- Age zones from Apple Vision landmarks (eyes, brows, nose, lips), sized by the distance between the eyes and feathered: under-eye ellipses, nasolabial capsules, mouth corners, forehead, glabella. In them the change may only brighten, at half the cap. The mask is a second graph input with separate brighten and darken channels. Without landmarks the plain oval is used. `cloak-cli mask` draws it.
- Colour share 0.25 to 0.15.
- Caps 4/6/10 to 8/11/15. With darkening and the zones held back, the larger caps buy back some movement without visible change. Tried: caps 4/6/10 with the mask (no visible artefacts, but round trip 0.21/0.51/0.89 and dark blobs on the jaw at sigma 2), darken 0.5 (dark jaw patch), darken 0.35 (blush and bruise colour on cheeks at Medium), zone brightening 0.8 (washed-out under-eyes).
- Strengths renamed Subtle / Balanced / Strong, and Subtle is the default because it looks the most natural. Subtle usually trips the weak-protection notice, which is honest.
- Cost: about 40% less movement than 0.2.0 on the large face (MTCNN judge 0.46/0.78/1.11 against 0.72/1.37/1.94).
