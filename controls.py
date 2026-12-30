"""Run the same decoder on new clips and test against session-wise shuffled labels."""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from benchmark import NAMES, partitions, svm
from benchmark_metrics import measure, report
from emotion_data import load_video, standardize


def calibrate(x):
    return standardize(x, (1, 3)).mean(3).reshape(-1, 320)


def controls(repeats=199):
    x, y = load_video()
    rng = np.random.default_rng(42)
    shuffled = np.stack([y] + [rng.permuted(y, axis=1) for _ in range(repeats)])
    pred = np.empty_like(shuffled)
    folds = []
    for i in range(6):
        tr, va, te = partitions(len(x), i)
        fit = np.r_[tr, va]
        # Reuse kernels across permutations. No labels enter preprocessing.
        scale = StandardScaler()
        train = scale.fit_transform(calibrate(x[fit])).astype(np.float64)
        test = scale.transform(calibrate(x[te])).astype(np.float64)
        gamma = 1 / (train.shape[1] * train.var())
        kernel = rbf_kernel(train, gamma=gamma)
        cross = rbf_kernel(test, train, gamma=gamma)
        for j, labels in enumerate(shuffled):
            decoder = SVC(kernel="precomputed", C=3, class_weight="balanced")
            decoder.fit(kernel, labels[fit].ravel())
            pred[j, te] = (
                decoder.decision_function(cross).argmax(1).reshape(len(te), -1)
            )
        novel = np.empty_like(y[te])
        for rotation in range(3):
            clips = np.arange(21) % 3 == rotation
            train_slice, test_slice = np.ix_(fit, ~clips), np.ix_(te, clips)
            model = svm().fit(calibrate(x[train_slice]), y[train_slice].ravel())
            novel[:, clips] = (
                model.decision_function(calibrate(x[test_slice]))
                .argmax(1)
                .reshape(len(te), -1)
            )
        results = {
            "same_clips": measure(y[te].ravel(), pred[0, te].ravel(), 3),
            "new_clips": measure(y[te].ravel(), novel.ravel(), 3),
        }
        folds.append({"test_subjects": (te + 1).tolist(), "models": results})
        print(i, flush=True)
    report("EmoEEG-MC / matched RBF control", NAMES, folds, "results/controls.json")
    scores = np.array(
        [balanced_accuracy_score(t.ravel(), p.ravel()) for t, p in zip(shuffled, pred)]
    )
    comparison = {
        "repeats": repeats,
        "seed": 42,
        "observed": scores[0],
        "null_mean": scores[1:].mean(),
        "null_95": np.percentile(scores[1:], [2.5, 97.5]).tolist(),
        "p_one_sided": float((1 + np.sum(scores[1:] >= scores[0])) / (repeats + 1)),
    }
    print(comparison)
    Path("results/permutation.json").write_text(json.dumps(comparison, indent=2) + "\n")


if __name__ == "__main__":
    controls()
