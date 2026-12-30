"""Six-fold replication of the 125-token model with session calibration."""

import argparse
import json
from pathlib import Path

import numpy as np
from tensorflow import keras

from benchmark import NAMES, partitions
from benchmark_metrics import measure, report
from emotion_data import load_video, standardize
from token_transformer import build_transformer


def one_fold(i):
    keras.backend.clear_session()
    keras.utils.set_random_seed(42)
    x, y = load_video()
    x = standardize(x, (1, 3))[:, :, :, :25]
    train, val, test = partitions(len(x), i)

    def subset(indices):
        return x[indices].reshape(-1, 5, 25, 64), y[indices].ravel()

    net = build_transformer((5, 25, 64))
    net.compile(
        optimizer=keras.optimizers.Adam(0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    X, Y = subset(train)
    weights = {j: len(Y) / (3 * float(c)) for j, c in enumerate(np.bincount(Y))}
    history = net.fit(
        X,
        Y,
        validation_data=subset(val),
        class_weight=weights,
        epochs=6,
        batch_size=32,
        verbose=2,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=6, restore_best_weights=True
            )
        ],
    )
    X, Y = subset(test)
    pred = net.predict(X, verbose=0).argmax(-1)
    result = {
        "test_subjects": (test + 1).tolist(),
        "validation_subjects": (val + 1).tolist(),
        "parameters": net.count_params(),
        "epoch": int(np.argmin(history.history["val_loss"]) + 1),
        "models": {"token_session": measure(Y, pred, 3)},
    }
    Path("data").mkdir(exist_ok=True)
    Path(f"data/token_fold{i}.json").write_text(json.dumps(result))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fold", type=int, choices=range(6))
    cli.add_argument("--aggregate", action="store_true")
    args = cli.parse_args()
    if args.fold is not None:
        one_fold(args.fold)
    else:
        folds = [
            json.loads(Path(f"data/token_fold{i}.json").read_text())
            if args.aggregate
            else one_fold(i)
            for i in range(6)
        ]
        report(
            "EmoEEG-MC / 125-token Transformer", NAMES, folds, "results/token_cv.json"
        )
