import numpy as np
import pytest
from scipy.io import savemat

from data_1d import SHAPE, load_split, prepare, validate_features, windows


def test_subject_split_and_trial_boundaries(tmp_path):
    savemat(tmp_path / "label.mat", {"label": [-1, 0, 1] * 5})
    trial = np.arange(62 * 52 * 5).reshape(62, 52, 5)
    for name in ("1_a", "1_b", "9_a", "10_a"):
        savemat(tmp_path / (name + ".mat"), {f"de_LDS{i}": trial for i in range(1, 16)})
    root = tmp_path / "features"
    manifest = prepare(tmp_path, root)
    assert [m["subjects"] for m in manifest.values()] == [[1], [10], [9]]
    x, y, offset = load_split(root, "train")
    assert offset == 0 and x.shape == (60, *SHAPE)
    np.testing.assert_array_equal(y[:6], [0, 0, 1, 1, 2, 2])
    z = (trial - trial.mean()) / trial.std()
    np.testing.assert_allclose(x[1], z[:, 25:50, :].transpose(2, 1, 0), atol=1e-6)
    with pytest.raises(ValueError):
        prepare(tmp_path, root, 9, 9)


@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_use_training_encoding_for_all_splits(tmp_path, offset):
    for split in ("train", "val"):
        np.save(tmp_path / f"{split}_data.npy", np.zeros((3, *SHAPE)))
        np.save(tmp_path / f"{split}_label.npy", np.arange(3)[:, None] + offset)
    _, _, learned = load_split(tmp_path, "train")
    assert learned == offset
    np.testing.assert_array_equal(load_split(tmp_path, "val", learned)[1], [0, 1, 2])
    np.save(tmp_path / "val_label.npy", [offset + 3] * 3)
    with pytest.raises(ValueError):
        load_split(tmp_path, "val", learned)


def test_bad_features():
    for bad in [np.zeros((62, 25, 5)), np.zeros((62, 24, 5)), np.zeros((5, 25, 62))]:
        with pytest.raises(ValueError):
            windows(bad)
    with pytest.raises(ValueError):
        validate_features(np.full((1, *SHAPE), np.nan))


def test_checkpoint_and_csv_roundtrip(tmp_path):
    from inference import predict
    from transformer import build_transformer

    net = build_transformer(SHAPE, 8, 2, 4, 1, [12])
    x = np.random.default_rng(7).normal(size=(2, *SHAPE)).astype(np.float32)
    np.save(tmp_path / "x.npy", x)
    net.save(tmp_path / "model.keras")
    predict(tmp_path / "model.keras", tmp_path / "x.npy", tmp_path / "out.csv")
    scores = np.loadtxt(
        tmp_path / "out.csv", skiprows=1, usecols=(3, 4, 5), delimiter=","
    )
    np.testing.assert_allclose(scores, net(x, training=False), atol=1e-5)
    np.testing.assert_allclose(scores.sum(1), 1, atol=1e-6)


def test_session_calibration_and_trial_vote(tmp_path):
    from data_1d import session_stats
    from seed_baseline import train

    savemat(tmp_path / "label.mat", {"label": [-1, 0, 1] * 5})
    rng = np.random.default_rng(7)
    session = {
        f"de_LDS{i}": rng.normal(size=(62, 50, 5)) + (i % 3) for i in range(1, 16)
    }
    mean, std = session_stats(session)
    assert mean.shape == std.shape == (62, 1, 5)
    for i in (1, 9, 10):
        savemat(tmp_path / f"{i}_s.mat", session)
    root = tmp_path / "features"
    prepare(tmp_path, root, normalization="session")
    x, y, _ = load_split(root, "train")
    np.testing.assert_allclose(x.mean((0, 2)), 0, atol=1e-5)
    result = train(root, tmp_path / "result.json")
    assert result["trial"]["n"] == 15 and result["window"]["n"] == 30


def test_emotion_metrics_and_subject_isolation():
    from benchmark import partitions
    from benchmark_metrics import measure

    for i in range(6):
        assert sorted(np.concatenate(partitions(54, i))) == list(range(54))
    stats = measure([0, 0, 1, 2], [0, 0, 0, 0], 3)
    assert stats["balanced_accuracy"] == pytest.approx(1 / 3)
    assert stats["accuracy"] == 0.5


def test_legacy_vs_corrected_pooling():
    from transformer import build_transformer

    for legacy, width in [(True, 5), (False, 128)]:
        model = build_transformer(SHAPE, 8, 2, 4, 1, [128], legacy_pooling=legacy)
        assert model.layers[-1].input.shape[-1] == width


def test_token_electrode_projection_round_trip(tmp_path):
    from tensorflow import keras

    from token_transformer import build_transformer

    net = build_transformer(SHAPE)
    assert net.layers[1].output.shape == (None, 125, 128)
    x = np.random.default_rng(7).normal(size=(2, *SHAPE)).astype(np.float32)
    net.save(tmp_path / "tokens.keras")
    reloaded = keras.models.load_model(tmp_path / "tokens.keras", compile=False)
    np.testing.assert_allclose(
        reloaded(x, training=False), net(x, training=False), atol=1e-5
    )


def test_bad_trial_does_not_contaminate_other_trials():
    from data_1d import session_stats

    session = {
        f"de_LDS{i}": np.random.default_rng(i).normal(size=(62, 25, 5))
        for i in range(1, 16)
    }
    session["de_LDS15"][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="de_LDS15"):
        session_stats(session)


def test_check_normalization(tmp_path):
    from inference import check_normalization

    model = tmp_path / "best.keras"
    features = tmp_path / "incoming" / "input.npy"
    features.parent.mkdir()
    (tmp_path / "run.json").write_text('{"normalization":"session"}')
    with pytest.raises(ValueError, match="Missing"):
        check_normalization(model, features)
    check_normalization(model, features, "session")
    (features.parent / "splits.json").write_text('{"test":{"normalization":"trial"}}')
    with pytest.raises(ValueError, match="mismatch"):
        check_normalization(model, features, "session")
