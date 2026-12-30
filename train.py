"""Train the 1D SEED Transformer and score the best validation checkpoint."""

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
from tensorflow import keras

from callbacks import create_callbacks
from data_1d import NAMES, SHAPE, load_split, normalization
from report import evaluate
from transformer import build_transformer


def demo_data(root, seed):
    rng = np.random.default_rng(seed)
    root.mkdir()
    for split, size in (("train", 6), ("val", 3), ("test", 3)):
        np.save(
            root / f"{split}_data.npy",
            rng.standard_normal((size, *SHAPE), dtype=np.float32),
        )
        np.save(root / f"{split}_label.npy", np.arange(size) % 3)


def train(
    data_dir, output, epochs, batch_size, learning_rate, seed, demo, encoder="band_time"
):
    keras.utils.set_random_seed(seed)
    if demo:
        epochs, batch_size = 1, 3
        data_dir = output / "synthetic"
        if output.exists():
            raise FileExistsError(f"Use a new run directory: {output}")
        output.mkdir(parents=True)
        demo_data(data_dir, seed)
    method = normalization(data_dir, "train")
    if any(normalization(data_dir, k) != method for k in ("val", "test")):
        raise ValueError("Inconsistent normalization across splits")
    x, y, offset = load_split(data_dir, "train")
    val_x, val_y, _ = load_split(data_dir, "val", offset)
    if not demo:
        output.mkdir(parents=True, exist_ok=False)
    if (data_dir / "splits.json").exists():
        shutil.copyfile(data_dir / "splits.json", output / "splits.json")
    counts = np.bincount(y, minlength=3)
    weights = dict(enumerate((len(y) / (3 * counts)).tolist()))
    if encoder == "token":
        from token_transformer import build_transformer as build_token

        model = build_token(SHAPE)
    else:
        model = build_transformer(
            SHAPE,
            head_size=32,
            num_heads=4,
            ff_dim=128,
            num_transformer_blocks=4,
            mlp_units=[128],
            mlp_dropout=0.4,
            dropout=0.25,
        )
    config = {
        "synthetic": demo,
        "encoder": encoder,
        "normalization": method,
        "ff_dim": 128,
        "head_size": 32,
        "seed": seed,
        "data_dir": str(data_dir),
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "label_offset": offset,
        "labels": NAMES,
        "train_counts": counts.tolist(),
        "parameters": model.count_params(),
    }
    (output / "run.json").write_text(json.dumps(config, indent=2) + "\n")
    with (output / "model_summary.log").open("w") as f:
        model.summary(print_fn=lambda line: print(line, file=f))
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        x,
        y,
        batch_size=batch_size,
        epochs=epochs,
        validation_data=(val_x, val_y),
        class_weight=weights,
        callbacks=create_callbacks(output),
        verbose=2,
    )
    best = keras.models.load_model(output / "best.keras", compile=False)
    test_x, test_y, _ = load_split(data_dir, "test", offset)
    probs = best.predict(test_x, batch_size=batch_size, verbose=0)
    np.save(output / "test_probabilities.npy", probs)
    evaluate(test_y, probs, NAMES, output, synthetic=demo)
    print(f"Saved run to {output}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data-dir", type=Path, default=Path("input_data_1d"))
    cli.add_argument(
        "--output",
        type=Path,
        default=Path("save") / datetime.now().strftime("%Y%m%d-%H%M%S"),
    )
    cli.add_argument("--encoder", choices=["band_time", "token"], default="band_time")
    cli.add_argument("--epochs", type=int, default=300)
    cli.add_argument("--batch-size", type=int, default=64)
    cli.add_argument("--learning-rate", type=float, default=1e-3)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument(
        "--demo", action="store_true", help="Run one epoch on synthetic windows"
    )
    train(**vars(cli.parse_args()))
