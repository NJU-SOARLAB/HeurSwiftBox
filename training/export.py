"""Serialize one copy of each even and odd pair for the SBX8 format."""

import numpy as np, struct, argparse
from data import WORK, NAMES
from entropy import tiny, checksum, encode, quantized
from symmetry import PERM, PARITY


def pack(name, steps=80, trees=172):
    coco = len(NAMES) == 80
    f = np.load(WORK / ("fco.npz" if coco else "filter.npz"))
    book = np.load(WORK / "vs.npz")
    model = np.load(WORK / (name + ".npz"))
    h = np.load(WORK / (name + "-head.npz"))
    k = len(book["centres"])
    depth = h["feat"].shape[1]
    nt = min(trees, len(h["feat"]))
    steps = min(steps, len(f["feat"]))
    pbits, bits = int(book["bits"]), int(model["bits"])
    flag = pbits + 112
    data = bytearray(
        struct.pack("<6I", 1 if len(NAMES) == 20 else 80, k, bits, nt, depth, flag)
    )

    def fp(q):
        assert np.isfinite(q).all()
        values = np.asarray(q, dtype="<f2")
        assert np.isfinite(values).all()
        return values.tobytes()

    def forest(a, n):
        return (
            fp(a["intercept"])
            + np.asarray(a["feat"][:n], "u1").tobytes()
            + np.asarray(a["cut"][:n], "<f2").tobytes()
            + tiny(np.asarray(a["leaf"][:n], "f"), 6)
        )

    gate = f["gate"].copy()
    gate[:4] *= 0.96 if coco else 0.75
    data.extend(
        fp(gate)
        + struct.pack("<IIe", steps, f["feat"].shape[1], -1.55 if coco else -1)
        + forest(f, steps)
    )
    p = book["pca"]
    assert not p[0, 16:].any()
    data.extend(fp(p[0, :16]))
    code, _ = quantized(book["prequant"][1:].T, pbits)
    z = np.unpackbits(np.frombuffer(code, "u1", offset=64), bitorder="little").reshape(
        -1, pbits
    ) @ (1 << np.arange(pbits))
    z = z.reshape(32, 4, 4, 24)
    mid = 1 << (pbits - 1)
    assert np.array_equal(
        z[:, :, :2] - mid,
        (z[:, :, 3:1:-1][:, :, :, PERM] - mid) * PARITY[:, None, None, None],
    )
    data.extend(code[:64] + encode(z[:, :, :2].ravel(), pbits))
    assert np.array_equal(book["centres"][: k // 2] * PARITY, book["centres"][k // 2 :])
    assert np.array_equal(book["invstd"][: k // 2], book["invstd"][k // 2 :])
    data.extend(
        tiny(np.vstack([book["centres"][: k // 2], book["invstd"][: k // 2]]), 6)
    )
    edge = len(data)
    codes = model["codes"].astype(int).ravel()
    if bits == 2:
        assert (np.abs(codes) % 2 == 1).all()
        codes = (codes + 3) // 2
    else:
        codes += 1 << (bits - 1)
    scale = np.asarray(model["scale"], dtype="<f2").reshape(-1).view("u1")
    hi = scale[1::2]
    base = int(hi.min())
    width = max(1, (int(hi.max()) - base).bit_length())
    data.extend(
        bytes([base, width])
        + encode(hi - base, width)
        + scale[::2].tobytes()
        + encode(codes, bits)
    )
    geo = len(data)
    data.extend(tiny(model["W"][768:816], 6))
    data.extend(fp(model["b"]) + fp(h["stats"]) + forest(h, nt))
    output = WORK / (name + "-v8.sbx")
    output.write_bytes(struct.pack("<4sII", b"SBX8", len(data), checksum(data)) + data)
    print(
        name,
        output.stat().st_size,
        "bytes",
        edge,
        geo - edge,
        len(data) - geo,
        flush=True,
    )
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--trees", type=int, default=172)
    pack(**vars(p.parse_args()))
