"""Matched small-cohort diagnostics, separate from the full cross-validation."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from tensorflow import keras

from emotion_data import load_video, standardize
from transformer import build_transformer


def diagnostic(mode, seed):
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    x, y = load_video()
    if mode in ("calibrated", "token_session", "wide_session"):
        x = standardize(x, (1, 3))
    else:
        x = standardize(x, (2, 3, 4))
    x = x[:18, :, :, :25].reshape(-1, 5, 25, 64)
    y = y[:18].ravel()
    tr, va, te = slice(0, 252), slice(252, 315), slice(315, None)
    if mode.startswith("token_"):
        from token_transformer import build_transformer as build_token

        model = build_token(x.shape[1:])
    else:
        model = build_transformer(
            x.shape[1:],
            32 if mode.startswith("wide_") else 256,
            4,
            128 if mode.startswith("wide_") else 4,
            4,
            [128],
            dropout=0.25,
            mlp_dropout=0.4,
            positions=mode in ("positions", "calibrated", "wide_trial", "wide_session"),
            legacy_pooling=mode == "legacy",
        )
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    weights = {i: len(y[tr]) / (3 * float(c)) for i, c in enumerate(np.bincount(y[tr]))}
    # Save the best validation weights in memory. No test access during fitting.
    hist = model.fit(
        x[tr],
        y[tr],
        validation_data=(x[va], y[va]),
        epochs=6,
        batch_size=32,
        verbose=2,
        class_weight=weights,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=6, restore_best_weights=True
            )
        ],
    )
    pred = model.predict(x[te], verbose=0).argmax(-1)
    result = dict(
        mode=mode,
        seed=seed,
        train_subjects=[1, 12],
        validation_subjects=[13, 15],
        test_subjects=[16, 18],
        parameters=model.count_params(),
        head_width=int(model.layers[-1].input.shape[-1]),
        history=hist.history,
        best_epoch=int(np.argmin(hist.history["val_loss"]) + 1),
        accuracy=float(accuracy_score(y[te], pred)),
        balanced_accuracy=float(balanced_accuracy_score(y[te], pred)),
        macro_f1=float(f1_score(y[te], pred, average="macro")),
        confusion=confusion_matrix(y[te], pred).tolist(),
    )
    print(result, flush=True)
    Path("results").mkdir(exist_ok=True)
    Path(f"results/{mode}-{seed}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "mode",
        choices=[
            "legacy",
            "pool",
            "positions",
            "calibrated",
            "token_trial",
            "wide_trial",
            "wide_session",
            "token_session",
        ],
    )
    cli.add_argument("--seed", type=int, default=42)
    diagnostic(**vars(cli.parse_args()))
