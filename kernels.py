"""Equal-weight multi-kernel ridge decoder. Each band and time scale gets its own kernel."""

import numpy as np
from scipy.linalg import solve
from sklearn.metrics import f1_score

from benchmark import NAMES, partitions
from benchmark_metrics import measure, report
from emotion_data import load_video, standardize


def kernel(x):
    # Input to this offline model is one complete, unlabeled session per person.
    centered = standardize(x, (1, 3))
    z = standardize(x.mean(3), (1,))
    kernels = []
    for b in range(5):
        signal = centered[:, :, b]
        stats = z[:, :, b]
        for view in [stats, signal.reshape(*signal.shape[:2], 6, 5, 64).mean(3)]:
            flat = view.reshape(-1, np.prod(view.shape[2:])).astype(float)
            flat /= np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-8)
            kernels.append(flat @ flat.T)
    linear = np.mean(kernels, 0)
    radial = np.mean([np.exp(k - 1) for k in kernels], 0)
    return (linear + radial) / 2


def predict(K, train, test, y, reg):
    targets = np.eye(3)[y[train]] - np.bincount(y[train], minlength=3) / len(train)
    weights = solve(
        K[np.ix_(train, train)] + reg * np.eye(len(train)), targets, assume_a="pos"
    )
    return K[np.ix_(test, train)] @ weights


def run():
    x, y = load_video()
    k = kernel(x)
    y = y.ravel()
    ids = np.repeat(np.arange(len(x)), 21)
    folds = []
    for i in range(6):
        tr, va, te = partitions(len(x), i)
        train, val, test = [np.flatnonzero(np.isin(ids, g)) for g in (tr, va, te)]
        candidates = []
        for reg in [0.03, 0.3, 3, 30]:
            scores = predict(k, train, val, y, reg)
            scale = scores.std(axis=0).clip(min=1e-8)
            for bias in [-0.8, -0.4, 0, 0.4]:
                pred = (scores / scale + [0, bias, 0]).argmax(1)
                candidates.append(
                    (f1_score(y[val], pred, average="macro"), reg, bias, scale)
                )
        _, reg, bias, scale = max(candidates, key=lambda z: z[0])
        scores = predict(k, np.r_[train, val], test, y, reg)
        pred = (scores / scale + [0, bias, 0]).argmax(1)
        metric = measure(y[test], pred, 3)
        folds.append(
            {
                "test_subjects": (te + 1).tolist(),
                "validation_subjects": (va + 1).tolist(),
                "reg": reg,
                "neutral_bias": bias,
                "models": {"kernel": metric},
            }
        )
        print(i, reg, bias, metric["accuracy"], flush=True)
    report("EmoEEG-MC / multiscale kernel ridge", NAMES, folds, "results/kernel.json")


if __name__ == "__main__":
    run()
