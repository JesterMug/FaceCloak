"""Take the Fawkes face models out of the official Fawkes 1.0 Linux binary, without running it.

The models used to download from mirror.cs.uchicago.edu, which is gone. The official
`fawkes_binary_linux-v1.0.zip` is still on the Internet Archive. Its single `protection`
file is a PyInstaller archive whose table of contents holds `fawkes/model/extractor_*.h5`
(zlib-compressed). This script reads that table and writes the requested model, then
checks its md5 against the known value.

Usage:
  python3 extract_model.py <path to the unzipped 'protection' binary> <outdir> [extractor_2 extractor_0]
"""
import hashlib
import os
import struct
import sys
import zlib

KNOWN_MD5 = {
    "extractor_2": "ce703d481db2b83513bbdafa27434703",
    "extractor_0": "94854151fd9077997d69ceda107f9c6b",
}
MAGIC = b"MEI\014\013\012\013\016"


def entries(data):
    i = data.rfind(MAGIC)
    if i < 0:
        sys.exit("Not a PyInstaller archive.")
    # Cookie: magic(8) package length(4) toc offset(4) toc length(4) python version(4) python lib(64)
    length, toc, toc_len, _ = struct.unpack("!iiii", data[i + 8:i + 24])
    pkg_start = i + 24 + 64 - length
    pos, end = pkg_start + toc, pkg_start + toc + toc_len
    while pos < end:
        e_len, off, c_len, _, compressed, _ = struct.unpack("!iiiiBc", data[pos:pos + 18])
        name = data[pos + 18:pos + e_len].rstrip(b"\0").decode()
        yield name, pkg_start + off, c_len, compressed
        pos += e_len


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    binary, outdir = sys.argv[1], sys.argv[2]
    wanted = sys.argv[3:] or ["extractor_2"]
    data = open(binary, "rb").read()
    os.makedirs(outdir, exist_ok=True)
    found = {}
    for name, off, c_len, compressed in entries(data):
        base = os.path.splitext(os.path.basename(name))[0]
        if name.endswith(".h5") and base in wanted:
            blob = data[off:off + c_len]
            found[base] = zlib.decompress(blob) if compressed else blob
    ok = True
    for model in wanted:
        if model not in found:
            print(f"{model}: not in this binary")
            ok = False
            continue
        path = os.path.join(outdir, model + ".h5")
        open(path, "wb").write(found[model])
        md5 = hashlib.md5(found[model]).hexdigest()
        match = md5 == KNOWN_MD5.get(model)
        ok &= match
        print(f"{model}: wrote {path}, md5 {md5} {'(matches)' if match else '(DOES NOT MATCH, do not use)'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
