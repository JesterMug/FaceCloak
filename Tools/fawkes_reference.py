"""Run the reference Fawkes 1.0.4 cloak and judge cloaked images.

Needs the TF 2.15 venv with `fawkes` installed --no-deps, and the two extractor .h5 files.

  python fawkes_reference.py cloak  <model-dir> <image> <low|mid|high> <out.png>
  python fawkes_reference.py judge  <model-dir> <original> <cloaked> [<cloaked> ...]
  (set JUDGE_BOX=x,y,w,h to judge with a given face box instead of MTCNN's)

The judge finds the face with MTCNN in the original, crops the same box from each image the
way Fawkes does (mean-colour square + 30 px margin, 112x112), and reports for each extractor
the squared L2 distance between unit embeddings (Fawkes' metric, 0..4) and the cosine.
"""
import os, sys
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import keras
import tensorflow as tf
from PIL import Image
# Fawkes targets TF 2.4. Use the legacy Adadelta, which accepts the variable swap after step 1.
tf.keras.optimizers.Adadelta = tf.keras.optimizers.legacy.Adadelta


def load_models(model_dir, names=("extractor_2", "extractor_0")):
    from fawkes.utils import Extractor
    return {n: Extractor(keras.models.load_model(os.path.join(model_dir, n + ".h5"), compile=False))
            for n in names}


def cloak(model_dir, image, mode, out):
    import fawkes.utils as fu
    import fawkes.protection as fp
    cache = {}
    def load_extractor(name):
        if name not in cache:
            cache[name] = fu.Extractor(keras.models.load_model(os.path.join(model_dir, name + ".h5"), compile=False))
        return cache[name]
    fp.load_extractor = load_extractor
    import tempfile, shutil, time
    d = tempfile.mkdtemp()
    shutil.copy(image, os.path.join(d, "face.png" if image.lower().endswith("png") else "face.jpg"))
    prot = fp.Fawkes("extractor_2", None, 1, mode=mode)
    t = time.time()
    # Same arguments as the fawkes CLI defaults (sd=1e6, png).
    prot.run_protection([os.path.join(d, f) for f in os.listdir(d)], th=0.01, sd=1e6, lr=2, max_step=1000,
                        batch_size=1, format="png", separate_target=False, debug=False, no_align=False)
    print("fawkes %s took %.1f s" % (mode, time.time() - t))
    res = [f for f in os.listdir(d) if "_cloaked" in f][0]
    shutil.copy(os.path.join(d, res), out)


def face_box(img):
    from mtcnn import MTCNN
    det = MTCNN(min_face_size=30).detect_faces(img.astype(np.uint8))
    det = [x for x in det if x["confidence"] >= 0.9]
    x, y, w, h = max(det, key=lambda d: d["box"][2] * d["box"][3])["box"]
    return max(0, x), max(0, y), w, h


def align(img, box):
    x, y, w, h = box
    crop = img[y:y + h, x:x + w, :]
    long = max(w, h) + 30
    base = np.ones((long, long, 3)) * crop.mean(axis=(0, 1))
    s1, s2 = (long - h) // 2, (long - w) // 2
    base[s1:s1 + h, s2:s2 + w] = crop
    im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).resize((112, 112), Image.BICUBIC)
    return np.asarray(im, dtype=np.float32)


def dssim(a, b):
    import tensorflow as tf
    return float((1 - tf.image.ssim(tf.constant(a[None]), tf.constant(b[None]), max_val=255.0)[0]) / 2)


def judge(model_dir, original, cloaked):
    models = load_models(model_dir)
    o = np.asarray(Image.open(original).convert("RGB"), dtype=np.float32)
    box = tuple(int(v) for v in os.environ["JUDGE_BOX"].split(",")) if os.environ.get("JUDGE_BOX") else face_box(o)
    fo = align(o, box)
    print("face box (x, y, w, h):", box)
    for path in cloaked:
        c = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
        if c.shape != o.shape:
            print(path, "size differs", c.shape, o.shape); continue
        fc = align(c, box)
        diff = np.abs(c - o)
        line = ["%-40s" % os.path.basename(path),
                "changed px %.1f%%" % (100 * (diff.max(axis=2) > 0).mean()),
                "max |d| %3d" % diff.max(),
                "face DSSIM %.4f" % dssim(fc, fo)]
        for n, m in models.items():
            ea, eb = m.predict(fo[None]).numpy()[0], m.predict(fc[None]).numpy()[0]
            line.append("%s L2^2 %.3f cos %.3f" % (n, float(((ea - eb) ** 2).sum()), float((ea * eb).sum())))
        print("  ".join(line))


if __name__ == "__main__":
    cmd, model_dir = sys.argv[1], sys.argv[2]
    if cmd == "cloak":
        cloak(model_dir, sys.argv[3], sys.argv[4], sys.argv[5])
    elif cmd == "judge":
        judge(model_dir, sys.argv[3], sys.argv[4:])
