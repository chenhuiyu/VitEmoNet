"""Turn SEED de_LDS trials into subject-disjoint, non-overlapping windows."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.io import loadmat

SHAPE = (5, 25, 62)
SPLITS = ("train", "val", "test")
NAMES = ["negative", "neutral", "positive"]


def windows(trial):
    """Z-score one offline trial, then drop only its incomplete final window."""
    bands, width, channels = SHAPE
    x = np.asarray(trial, dtype=np.float32)
    if x.ndim != 3 or x.shape[::2] != (channels, bands) or x.shape[1] < width:
        raise ValueError(f"Expected (62, time >= 25, 5), got {x.shape}")
    if not np.isfinite(x).all() or x.std() == 0:
        raise ValueError("Invalid or constant DE trial")
    x = (x - x.mean()) / x.std()
    frames = x.transpose(1, 2, 0)[: x.shape[1] // width * width]
    return frames.reshape(-1, width, bands, channels).transpose(0, 2, 1, 3)


def prepare(source, output, val_subject=10, test_subject=9):
    if val_subject == test_subject:
        raise ValueError("Validation and test subjects must differ")
    labels = loadmat(source / "label.mat")["label"].ravel()
    if len(labels) != 15 or set(labels) != {-1, 0, 1}:
        raise ValueError("Expected 15 SEED trial labels encoded as -1, 0, 1")
    groups = {split: [] for split in SPLITS}
    for path in sorted(source.glob("*.mat")):
        match = re.fullmatch(r"(\d+)_.+\.mat", path.name)
        if match:
            subject = int(match[1])
            split = {val_subject: "val", test_subject: "test"}.get(subject, "train")
            groups[split].append((subject, path))
    if not all(groups.values()):
        raise ValueError(
            "Need <subject>_<session>.mat files for train, validation and test"
        )
    output.mkdir(parents=True, exist_ok=False)
    manifest = {}
    for split, files in groups.items():
        xs, ys = [], []
        for subject, path in files:
            session = loadmat(path)
            for index, label in enumerate(labels, 1):
                key = f"de_LDS{index}"
                if key not in session:
                    raise ValueError(f"{path} lacks {key}")
                batch = windows(session[key])
                xs.append(batch)
                ys.extend([int(label) + 1] * len(batch))
        np.save(output / f"{split}_data.npy", np.concatenate(xs))
        np.save(output / f"{split}_label.npy", np.asarray(ys, dtype=np.int32))
        manifest[split] = {
            "subjects": sorted({s for s, _ in files}),
            "sessions": [p.name for _, p in files],
            "windows": len(ys),
        }
    (output / "splits.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def validate_features(x):
    if x.ndim != 4 or x.shape[1:] != SHAPE or not len(x):
        raise ValueError(f"Expected (N, 5, 25, 62), got {x.shape}")
    x = x.astype(np.float32, copy=False)
    if not np.isfinite(x).all():
        raise ValueError("Features contain NaN or Inf")
    return x


def load_split(root, split, offset=None):
    x = validate_features(np.load(root / f"{split}_data.npy"))
    y = np.load(root / f"{split}_label.npy").reshape(-1)
    if len(y) != len(x) or not np.isin(y, [-1, 0, 1, 2, 3]).all():
        raise ValueError(f"Invalid {split} labels or sample count")
    if offset is None:
        # Never inspect held-out labels to decide how to train.
        offset = int(y.min())
        if set(y) != set(range(offset, offset + 3)):
            raise ValueError("Training must contain all three consecutive classes")
    y = y.astype(np.int32) - offset
    if not np.isin(y, [0, 1, 2]).all():
        raise ValueError(f"Inconsistent label encoding in {split}")
    return x, y, offset


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("--output", type=Path, default=Path("input_data_1d"))
    cli.add_argument("--val-subject", type=int, default=10)
    cli.add_argument("--test-subject", type=int, default=9)
    print(prepare(**vars(cli.parse_args())))
