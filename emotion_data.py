"""Read the fixed EmoEEG-MC 1.0.7 video derivatives without unpickling objects."""

import hashlib
import pickletools
from pathlib import Path

import numpy as np


def decode(path, digest):
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError(f"Invalid digest for {path}")
    # The upstream .npy wraps one C-order float64 array in an object dictionary.
    # Inspect literal bytes only. Never execute the embedded pickle.
    with path.open("rb") as stream:
        if np.lib.format.read_magic(stream) != (1, 0):
            raise ValueError("Unexpected NPY version")
        np.lib.format.read_array_header_1_0(stream)
        data = [
            v
            for op, v, _ in pickletools.genops(stream)
            if op.name == "BINBYTES" and len(v) == 64 * 630 * 5 * 8
        ]
    if len(data) != 1:
        raise ValueError("Unexpected DE payload")
    x = np.frombuffer(data[0], dtype="<f8").reshape(64, 21, 30, 5).transpose(1, 3, 2, 0)
    if not np.isfinite(x).all():
        raise ValueError("Invalid DE values")
    return x.astype(np.float32)


def load_video():
    entries = [s.split() for s in Path("emo.sha256").read_text().splitlines()]
    if [s[:6] for s, _ in entries] != [f"sub-{i:02d}" for i in range(1, 55)]:
        raise ValueError("Expected participants 01 through 54 in order")
    x = np.stack([decode(Path("data/emo") / s, digest) for s, digest in entries])
    # Reordered trials: sadness, disgust, fear, neutral, joy, tenderness, inspiration.
    y = np.repeat([0, 1, 2], [9, 3, 9])
    return x, np.tile(y, (len(x), 1))


def standardize(x, axes):
    return (x - x.mean(axis=axes, keepdims=True)) / np.maximum(
        x.std(axis=axes, keepdims=True), 1e-6
    )
