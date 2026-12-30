"""Cross-person video valence classification on EmoEEG-MC. No clip ID features."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from benchmark_metrics import measure, report
from emotion_data import load_video, standardize

NAMES = ["negative", "neutral", "positive"]


def features(x):
    trial = standardize(x, (2, 3, 4))
    calibrated = standardize(x, (1, 3))
    # Use separate scales for mean level and temporal variation in each band/channel.
    stats = np.concatenate([x.mean(3), x.std(3)], -1)
    centered = standardize(stats, (1,))
    segments = calibrated.reshape(len(x), 21, 5, 3, 10, 64).mean(4)
    return {
        "trial_z": trial.mean(3),
        "session_z": calibrated.mean(3),
        "moments": centered,
        "temporal": np.concatenate(
            [centered.reshape(len(x), 21, -1), segments.reshape(len(x), 21, -1)], 2
        ),
    }


def svm(c=3):
    return make_pipeline(
        StandardScaler(), SVC(C=c, kernel="rbf", gamma="scale", class_weight="balanced")
    )


def fit_scores(model, x, y, train, test):
    flat = x.reshape(*x.shape[:2], -1)
    model.fit(flat[train].reshape(-1, flat.shape[-1]), y[train].ravel())
    return model.decision_function(flat[test].reshape(-1, flat.shape[-1]))


def partitions(n, fold):
    ids = np.arange(n)
    groups = np.array_split(ids, 6)
    test = groups[fold]
    val = groups[(fold + 1) % 6]
    train = np.setdiff1d(ids, np.r_[test, val])
    return train, val, test


def benchmark():
    x, y = load_video()
    design = features(x)
    folds = []
    unseen = []
    for i in range(6):
        train, val, test = partitions(len(x), i)
        fit = np.r_[train, val]
        truth = y[test].ravel()
        results = {"majority": measure(truth, np.zeros_like(truth), 3)}
        for name, xx in design.items():
            scores = fit_scores(svm(), xx, y, fit, test)
            results[name] = measure(truth, scores.argmax(-1).ravel(), 3)
        # Independent trials, no session calibration. Fit all scalers on training subjects.
        raw = x.mean(3)
        linear = make_pipeline(
            StandardScaler(),
            LogisticRegression(alpha=1 / 0.03, class_weight="balanced", max_iter=1500),
        )
        pred = fit_scores(linear, raw, y, fit, test).argmax(-1)
        results["inductive"] = measure(truth, pred.ravel(), 3)
        # Hyperparameter choice only on the inner participant split.
        options = []
        for name in ("session_z", "moments", "temporal"):
            for c in (0.3, 3, 30):
                pred = fit_scores(svm(c), design[name], y, train, val).argmax(-1)
                options.append(
                    (measure(y[val].ravel(), pred.ravel(), 3)["macro_f1"], name, c)
                )
        _, name, c = max(options)
        pred = fit_scores(svm(c), design[name], y, fit, test).argmax(-1)
        results["selected"] = measure(truth, pred.ravel(), 3)
        folds.append(
            {
                "test_subjects": (test + 1).tolist(),
                "validation_subjects": (val + 1).tolist(),
                "selected": [name, c],
                "models": results,
            }
        )
        # More stringent control: never show a test clip to training participants.
        # Standardize within each cohort's available clips independently.
        novel = np.empty_like(y[test])
        for rotation in range(3):
            clips = np.arange(21) % 3 == rotation
            tr = np.ix_(fit, ~clips)
            te = np.ix_(test, clips)

            def transform(values):
                stats = np.concatenate([values.mean(3), values.std(3)], axis=-1)
                return standardize(stats, (1,)).reshape(-1, 640)

            novel[:, clips] = (
                svm()
                .fit(transform(x[tr]), y[tr].ravel())
                .predict(transform(x[te]))
                .reshape(len(test), -1)
            )
        unseen.append(
            {
                "test_subjects": (test + 1).tolist(),
                "models": {"new_clips": measure(truth, novel.ravel(), 3)},
            }
        )
        print(i, name, c, flush=True)
    report("EmoEEG-MC 1.0.7 / video", NAMES, folds)
    report(
        "EmoEEG-MC / new people and new clips", NAMES, unseen, "results/new_clips.json"
    )


if __name__ == "__main__":
    benchmark()
