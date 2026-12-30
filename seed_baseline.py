"""Compare transformer results against a class-balanced RBF SVM on SEED DE."""

import argparse
import json
from pathlib import Path

import numpy as np

from benchmark import svm
from benchmark_metrics import measure
from data_1d import load_split


def means(x):
    return x.mean(2).reshape(len(x), -1)


def train(root, output):
    x, y, offset = load_split(root, "train")
    val, v, _ = load_split(root, "val", offset)
    x, val = means(x), means(val)
    validation = {}
    for c in (0.3, 3, 30):
        pred = svm(c).fit(x, y).predict(val)
        validation[c] = measure(v, pred, 3)["macro_f1"]
    best = max(validation, key=validation.get)
    model = svm(best).fit(x, y)
    test, t, _ = load_split(root, "test", offset)
    features = means(test)
    result = {
        "validation_macro_f1": validation,
        "C": best,
        "window": measure(t, model.predict(features), 3),
    }
    if (root / "test_trial.npy").exists():
        ids = np.load(root / "test_trial.npy")
        scores = model.decision_function(features)
        actual, pred = [], []
        for trial in np.unique(ids):
            labels = np.unique(t[ids == trial])
            if len(labels) != 1:
                raise ValueError("Mixed labels within a trial")
            actual.append(labels[0])
            pred.append(scores[ids == trial].mean(0).argmax())
        result["trial"] = measure(actual, pred, 3)
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x") as f:
        json.dump(result, f, indent=2)
    print(result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--output", type=Path, default=Path("save/svm.json"))
    train(**vars(cli.parse_args()))
