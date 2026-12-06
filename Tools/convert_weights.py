"""Convert a Fawkes Keras extractor (.h5) into FaceCloak's weight file.

The network is Keras ResNet50 (v1) followed by BN -> Flatten -> Dense(512) -> BN.
Every BatchNormalization is folded into the conv or dense layer before it (or after,
for the head's first BN), so the app runs a plain conv/relu/add/maxpool/dense graph.

Output: <out>.json (manifest: layer list, shapes, byte offsets) and <out>.bin
(little-endian float16 or float32, conv kernels HWIO, dense kernel [in, out]).

Usage (needs the TF 2.15 venv):
  python convert_weights.py extractor_2.h5 out/extractor_2 --dtype float16
"""
import argparse, json
import numpy as np


def fold_bn(bn):
    gamma, beta, mean, var = [w.astype(np.float64) for w in bn.get_weights()]
    scale = gamma / np.sqrt(var + bn.epsilon)
    shift = beta - mean * scale
    return scale, shift


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("h5")
    ap.add_argument("out")
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    a = ap.parse_args()

    import keras
    model = keras.models.load_model(a.h5, compile=False)
    res = model.get_layer("resnet50")
    head = model.get_layer("OutputLayer")

    blobs, layers = [], []
    offset = 0
    np_dtype = np.float16 if a.dtype == "float16" else np.float32

    def add(name, arr):
        nonlocal offset
        arr = np.ascontiguousarray(arr.astype(np_dtype))
        blobs.append(arr.tobytes())
        entry = {"name": name, "shape": list(arr.shape), "offset": offset}
        offset += arr.nbytes
        return entry

    # ResNet50 convs, each followed by its BN in Keras naming (<x>_conv, <x>_bn).
    for layer in res.layers:
        if layer.__class__.__name__ != "Conv2D":
            continue
        base = layer.name[: -len("_conv")]
        bn = res.get_layer(base + "_bn")
        k, b = [w.astype(np.float64) for w in layer.get_weights()]
        scale, shift = fold_bn(bn)
        k = k * scale  # HWIO, scale per output channel
        b = b * scale + shift
        cfg = layer.get_config()
        layers.append({
            "type": "conv", "name": base,
            "stride": cfg["strides"][0], "padding": cfg["padding"],
            "kernel": add(base + ".k", k), "bias": add(base + ".b", b),
        })

    # Head: BN(2048, per channel on 4x4x2048) -> flatten -> dense -> BN(512)
    bns = [l for l in head.layers if l.__class__.__name__ == "BatchNormalization"]
    dense = [l for l in head.layers if l.__class__.__name__ == "Dense"][0]
    s1, t1 = fold_bn(bns[0])
    W, bias = [w.astype(np.float64) for w in dense.get_weights()]  # [32768, 512]
    s1f = np.tile(s1, 16)  # flatten order is (h, w, c): channel fastest
    t1f = np.tile(t1, 16)
    bias = bias + t1f @ W
    W = W * s1f[:, None]
    s2, t2 = fold_bn(bns[1])
    W = W * s2[None, :]
    bias = bias * s2 + t2
    layers.append({"type": "dense", "name": "embedding",
                   "kernel": add("embedding.k", W), "bias": add("embedding.b", bias)})

    with open(a.out + ".bin", "wb") as f:
        for blob in blobs:
            f.write(blob)
    manifest = {"format": 1, "dtype": a.dtype, "input": [112, 112, 3],
                "inputScale": 1.0 / 255.0, "layers": layers}
    with open(a.out + ".json", "w") as f:
        json.dump(manifest, f, indent=1)
    print("wrote", a.out, offset, "bytes,", len(layers), "layers")


if __name__ == "__main__":
    main()
