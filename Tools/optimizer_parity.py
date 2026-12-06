"""Run the reference FawkesMaskGeneration on one aligned 112x112 crop (raw float32 HWC file),
with the same settings as the fawkes CLI for a mode, and report what it reaches.

  python optimizer_parity.py <model-dir> <in.f32> <low|mid|high> <out.f32> [--both]

Without --both only extractor_2 is used for every mode (what FaceCloak does).
--both uses extractor_0 + extractor_2 for mid/high as the reference does.
"""
import os, sys, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, keras
from fawkes.utils import Extractor
import tensorflow as tf
# Fawkes was written for TF 2.4, where Adadelta keeps state per variable. It swaps in a new
# modifier variable after step 1, which the Keras 2.11+ optimizer rejects. The legacy one
# behaves like TF 2.4 (fresh accumulators for the new variable).
tf.keras.optimizers.Adadelta = tf.keras.optimizers.legacy.Adadelta
from fawkes.differentiator import FawkesMaskGeneration

model_dir, inp, mode, out = sys.argv[1:5]
both = "--both" in sys.argv
th, steps, lr = {"low": (0.004, 40, 25), "mid": (0.012, 75, 20), "high": (0.017, 150, 15)}[mode]
names = ["extractor_0", "extractor_2"] if (both and mode != "low") else ["extractor_2"]
exts = [Extractor(keras.models.load_model(os.path.join(model_dir, n + ".h5"), compile=False)) for n in names]
x = np.fromfile(inp, dtype=np.float32).reshape(1, 112, 112, 3)
gen = FawkesMaskGeneration(exts, batch_size=1, mimic_img=True, intensity_range="raw", initial_const=1e6,
                           learning_rate=lr, max_iterations=steps, l_threshold=th, verbose=0, maximize=True,
                           keep_final=False, image_shape=(112, 112, 3), loss_method="features",
                           tanh_process=True, save_last_on_failed=True)
t = time.time()
adv = gen.compute(x)
dt = time.time() - t
adv.astype(np.float32).tofile(out)
import tensorflow as tf
e2 = Extractor(keras.models.load_model(os.path.join(model_dir, "extractor_2.h5"), compile=False))
ea, eb = e2.predict(x).numpy()[0], e2.predict(adv).numpy()[0]
ds = float((1 - tf.image.ssim(tf.constant(x), tf.constant(adv.astype(np.float32)), max_val=255.0)[0]) / 2)
print("python %s (%s): extractor_2 L2^2 %.4f  dssim %.4f  (%.1f s)" % (mode, "+".join(names), ((ea - eb) ** 2).sum(), ds, dt))
