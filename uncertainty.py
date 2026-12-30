"""Participant-level uncertainty for the fixed EmoEEG-MC decoders.

The benchmark reports pooled point estimates over 1,134 trials, but trials
from one person are not independent. This reruns the same six held-out
folds for three fixed decoders, keeps one confusion matrix per participant,
and cluster-bootstraps participants (not trials) for confidence intervals
and paired differences. The bootstrap is conditional on the fitted fold
models and the shared clips; it does not refit, so it understates total
uncertainty and stays exploratory.
"""

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from benchmark import features, fit_scores, partitions, svm
from benchmark_metrics import measure, scores
from emotion_data import load_video

MODELS = ["majority", "trial_z", "session_z", "inductive"]
PAIRS = [("session_z", "trial_z"), ("session_z", "inductive"),
         ("session_z", "majority")]
REPEATS = 10000
SEED = 42


def participant_confusions():
    """One 3x3 confusion matrix per participant and model, held out once."""
    x, y = load_video()
    design = features(x)
    cms = {name: np.zeros((len(x), 3, 3), dtype=int) for name in MODELS}
    for fold in range(6):
        train, val, test = partitions(len(x), fold)
        fit = np.r_[train, val]
        preds = {"majority": np.zeros_like(y[test])}
        for name in ("trial_z", "session_z"):
            preds[name] = fit_scores(svm(), design[name], y, fit, test).argmax(-1).reshape(len(test), -1)
        linear = make_pipeline(
            StandardScaler(),
            LogisticRegression(alpha=1 / 0.03, class_weight="balanced",
                               max_iter=1500),
        )
        preds["inductive"] = fit_scores(linear, x.mean(3), y, fit, test).argmax(-1).reshape(len(test), -1)
        for name, pred in preds.items():
            for row, person in enumerate(test):
                cms[name][person] = np.asarray(
                    measure(y[person], pred[row], 3)["confusion"])
    return cms


def bootstrap(cms, repeats=REPEATS, seed=SEED):
    """Cluster bootstrap over participants; returns metric samples per model."""
    rng = np.random.default_rng(seed)
    n = len(next(iter(cms.values())))
    picks = rng.integers(0, n, size=(repeats, n))
    out = {}
    for name, cm in cms.items():
        pooled = cm[picks].sum(axis=1)  # repeats x 3 x 3
        recall = np.diagonal(pooled, axis1=1, axis2=2) / pooled.sum(axis=2)
        out[name] = {
            "balanced_accuracy": recall.mean(axis=1),
            "accuracy": np.diagonal(pooled, axis1=1, axis2=2).sum(axis=1)
            / pooled.sum(axis=(1, 2)),
        }
    return out


def interval(samples):
    return [float(np.percentile(samples, q)) for q in (2.5, 97.5)]


def main():
    cms = participant_confusions()
    samples = bootstrap(cms)
    result = {
        "dataset": "EmoEEG-MC 1.0.7 / video",
        "method": "cluster bootstrap over 54 participants, conditional on "
                  "fitted fold models and shared clips; exploratory",
        "repeats": REPEATS,
        "seed": SEED,
        "models": {},
        "paired_differences_balanced_accuracy": {},
    }
    for name in MODELS:
        pooled = scores(cms[name].sum(axis=0))
        per_person = np.array(
            [scores(cm)["balanced_accuracy"] for cm in cms[name]])
        result["models"][name] = {
            "pooled": {k: pooled[k] for k in
                       ("accuracy", "balanced_accuracy", "macro_f1")},
            "balanced_accuracy_ci95": interval(
                samples[name]["balanced_accuracy"]),
            "accuracy_ci95": interval(samples[name]["accuracy"]),
            "per_participant_balanced_accuracy": {
                "median": float(np.median(per_person)),
                "q1": float(np.percentile(per_person, 25)),
                "q3": float(np.percentile(per_person, 75)),
                "fraction_above_chance": float((per_person > 1 / 3).mean()),
            },
            "participant_confusions": cms[name].tolist(),
        }
        print(name, round(pooled["balanced_accuracy"], 4),
              [round(v, 4) for v in result["models"][name]
               ["balanced_accuracy_ci95"]], flush=True)
    for a, b in PAIRS:
        diff = samples[a]["balanced_accuracy"] - samples[b]["balanced_accuracy"]
        result["paired_differences_balanced_accuracy"][f"{a}-{b}"] = {
            "difference": float(
                result["models"][a]["pooled"]["balanced_accuracy"]
                - result["models"][b]["pooled"]["balanced_accuracy"]),
            "ci95": interval(diff),
            "fraction_positive": float((diff > 0).mean()),
        }
        print(a, "-", b, round(
            result["paired_differences_balanced_accuracy"][f"{a}-{b}"]
            ["difference"], 4),
            [round(v, 4) for v in interval(diff)], flush=True)
    Path("results/uncertainty.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
