"""Run a saved 1D Transformer on ordered DE windows without requiring labels."""

import argparse
import csv
from pathlib import Path

import numpy as np
from tensorflow import keras

import token_transformer  # noqa: F401 - register PatchEmbedding
import transformer  # noqa: F401 - register BandTimeEmbedding for Keras deserialization
from data_1d import NAMES, validate_features


def predict(model, features, output, batch_size=64):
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
    predict(**vars(cli.parse_args()))
