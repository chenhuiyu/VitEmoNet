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
