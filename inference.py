"""Run a saved 1D Transformer on ordered DE windows without requiring labels."""

import argparse
import csv
import json
import warnings
from pathlib import Path

import numpy as np
from tensorflow import keras

import token_transformer  # noqa: F401 - register PatchEmbedding
import transformer  # noqa: F401 - register BandTimeEmbedding for Keras deserialization
from data_1d import NAMES, validate_features


def check_normalization(model, features, declared=None):
    def read_mode(root):
        path = root / "splits.json"
        if not path.exists():
            return None
        modes = {v["normalization"] for v in json.loads(path.read_text()).values()}
        if len(modes) != 1 or not modes <= {"trial", "session"}:
            raise ValueError("Invalid normalization manifest")
        return modes.pop()

    config = model.parent / "run.json"
    expected = read_mode(model.parent)
    saved = (
        json.loads(config.read_text()).get("normalization") if config.exists() else None
    )
    actual = read_mode(features.parent)
    if len({m for m in (expected, saved, actual, declared) if m is not None}) > 1:
        raise ValueError("Training and inference normalization mismatch")
    if (expected or saved) and not (actual or declared):
        raise ValueError(
            "Missing splits.json. Specify --normalization trial or session"
        )
    if not (expected or saved):
        warnings.warn(
            "Checkpoint has no normalization metadata. Check preprocessing manually."
        )


def predict(model, features, output, batch_size=64, normalization=None):
    check_normalization(model, features, normalization)
    x = validate_features(np.load(features))
    net = keras.models.load_model(model, compile=False)
    scores = net.predict(x, batch_size=batch_size, verbose=0)
    if scores.shape != (len(x), len(NAMES)) or not np.isfinite(scores).all():
        raise ValueError("Expected three finite probabilities per window")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["window", "class_id", "emotion", *[f"p_{name}" for name in NAMES]]
        )
        for i, row in enumerate(scores):
            label = int(row.argmax())
            writer.writerow([i, label, NAMES[label], *row])
    print(f"Wrote {len(scores)} predictions to {output}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("features", type=Path)
    cli.add_argument("--output", type=Path, default=Path("predictions.csv"))
    cli.add_argument("--batch-size", type=int, default=64)
    cli.add_argument("--normalization", choices=["trial", "session"])
    predict(**vars(cli.parse_args()))
