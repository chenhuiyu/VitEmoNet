import json
from pathlib import Path

import numpy as np

from benchmark_metrics import scores
from emotion_data import decode


def test_reports_are_pooled_not_fold_averages():
    for name in [
        "benchmark",
        "controls",
        "kernel",
        "compact",
        "compact_7",
        "compact_123",
        "new_clips",
        "token_cv",
    ]:
        data = json.loads(Path(f"results/{name}.json").read_text())
        ids = [s for fold in data["folds"] for s in fold["test_subjects"]]
        assert sorted(ids) == list(range(1, 55))
        for key, pooled in data["pooled"].items():
            cm = sum(np.asarray(f["models"][key]["confusion"]) for f in data["folds"])
            assert cm.sum(1).tolist() == [486, 162, 486]
            assert np.isclose(scores(cm)["macro_f1"], pooled["macro_f1"])
    assert (
        json.loads(Path("results/benchmark.json").read_text())["pooled"]["session_z"][
            "confusion"
        ]
        == json.loads(Path("results/controls.json").read_text())["pooled"][
            "same_clips"
        ]["confusion"]
    )


def test_bad_digest_rejected(tmp_path):
    import pytest

    path = tmp_path / "bad.npy"
    path.write_bytes(b"ignored")
    with pytest.raises(ValueError, match="digest"):
        decode(path, "invalid")


def test_reported_shape_collapse():
    for name, width in [
        ("legacy", 5),
        ("pool", 128),
        ("positions", 128),
        ("calibrated", 128),
        ("token_trial", 128),
        ("token_session", 128),
    ]:
        data = json.loads(Path(f"results/{name}-42.json").read_text())
        assert data["head_width"] == width
        assert np.asarray(data["confusion"]).sum() == 63


def test_uncertainty_bootstrap_matches_benchmark():
    from uncertainty import bootstrap

    data = json.loads(Path("results/uncertainty.json").read_text())
    bench = json.loads(Path("results/benchmark.json").read_text())
    cms = {}
    for name, model in data["models"].items():
        cm = np.asarray(model["participant_confusions"])
        assert cm.shape == (54, 3, 3)
        assert cm.sum(axis=0).tolist() == bench["pooled"][name]["confusion"]
        cms[name] = cm
    first = bootstrap(cms, repeats=200, seed=1)
    second = bootstrap(cms, repeats=200, seed=1)
    for name in cms:
        assert np.array_equal(
            first[name]["balanced_accuracy"], second[name]["balanced_accuracy"]
        )
    lo, hi = data["models"]["session_z"]["balanced_accuracy_ci95"]
    assert lo < bench["pooled"]["session_z"]["balanced_accuracy"] < hi


def test_wide_diagnostics_match_held_out_trials():
    for mode in ("wide_trial", "wide_session"):
        for seed in (7, 42, 123):
            d = json.loads(Path(f"results/{mode}-{seed}.json").read_text())
            assert (d["mode"], d["seed"], d["test_subjects"]) == (mode, seed, [16, 18])
            cm = np.asarray(d["confusion"])
            assert cm.sum(axis=1).tolist() == [27, 9, 27]
            for key in ("accuracy", "balanced_accuracy", "macro_f1"):
                assert np.isclose(d[key], scores(cm)[key])
