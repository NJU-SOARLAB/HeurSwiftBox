"""Deterministic rANS packing for paired SBX8 projections and class templates."""

import numpy as np, struct


def checksum(data):
    h = 2166136261
    for b in data:
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h


def per_row(array, bits):
    """Uniform blocks with a per-block scale fitted against the original values."""
    maximum = 2 ** (bits - 1) - 1
    w = np.array(array, np.float32)
    scale = np.maximum(np.abs(w).max(-1) / maximum, 1.0e-12)
    best = np.full(scale.shape, np.inf)
    chosen = scale.copy()
    for clip in np.arange(1.0, 0.18 if bits == 2 else 0.58, -0.04):
        delta = scale * clip
        q = np.round(w / delta[..., None]).clip(-maximum, maximum)
        fitted = np.sum(q * w, -1) / np.maximum(1.0, np.sum(q * q, -1))
        err = np.sum((w - fitted[..., None] * q) ** 2, axis=-1)
        chosen = np.where(err < best, fitted, chosen)
        best = np.minimum(best, err)
    chosen = np.maximum(chosen, 1.0e-12)
    q = np.round(w / chosen[..., None]).clip(-maximum, maximum).astype(np.int8)
    decoded = q * chosen[..., None]
    u = (q.ravel().astype(np.int16) + 2 ** (bits - 1)).astype(np.uint8)
    return chosen.astype("<f2").tobytes(), u, decoded


def quantized(array, bits):
    scale, u, decoded = per_row(array, bits)
    raw = np.packbits(
        ((u[:, None] >> np.arange(bits, dtype=np.uint8)) & 1).ravel(), bitorder="little"
    ).tobytes()
    return scale + raw, decoded


def tiny(matrix, bits):
    scale, u, _ = per_row(matrix, bits)
    return scale + encode(u, bits)


BASE = 1 << 23


def encode(z, b):
    # rANS in reverse symbol order. Histogram total 4096.
    count = np.bincount(z, minlength=(1 << b))
    hist = np.rint(count * 4096 / len(z)).astype(int).clip(min=1)
    while hist.sum() != 4096:
        rem = count * 4096 / len(z) - hist
        if hist.sum() < 4096:
            hist[np.argmax(rem)] += 1
        else:
            hist[np.argmin(np.where(hist > 1, rem, np.inf))] -= 1
    offsets = np.r_[0, np.cumsum(hist)].tolist()
    freq = hist.tolist()
    r = BASE
    buf = bytearray()
    for x in z[::-1].tolist():
        scale = freq[x]
        while r >= (scale << 19):
            buf.append(r & 255)
            r >>= 8
        r = ((r // scale) << 12) + (r % scale) + offsets[x]
    head = hist[:-1].astype("<u2").tobytes()
    return head + struct.pack("<I", r) + bytes(reversed(buf))


def append(model, weights):
    assert model[:4] == b"SBX8"
    labels = 20 if struct.unpack_from("<I", model, 12)[0] == 1 else 80
    rows = 29 if labels == 20 else 9
    assert weights.shape == (18 + rows * labels,) and np.isfinite(weights).all()
    data = bytearray(model[12:])
    assert not data[20] & 128
    data[20] |= 128
    data.extend(np.asarray(weights[:18], dtype="<f2").tobytes())
    data.extend(tiny(weights[18:].reshape(rows, labels), 6))
    return struct.pack("<4sII", model[:4], len(data), checksum(data)) + data
