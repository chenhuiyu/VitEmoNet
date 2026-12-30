"""Synthetic validation (no real SEED data needed).

1. Shape path: (5, 25, 62) -> (3,)
2. Single-batch overfit: pipeline can memorise one batch.
3. Electrode-pattern task: class is encoded ONLY in which electrodes are
   active (mean over electrodes is identical for all classes), mimicking
   the spatial signal the old channels_first pooling destroyed.
   The fixed ViT should learn it well above chance (33%).
"""
import numpy as np
import tensorflow as tf
from tensorflow import keras

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from transformer import build_transformer, PatchEmbedding

rng = np.random.RandomState(0)
keras.utils.set_random_seed(0)


def make_model():
    model = build_transformer(
        (5, 25, 62), head_size=32, num_heads=4, ff_dim=128,
        num_transformer_blocks=4, mlp_units=[128],
        mlp_dropout=0.0, dropout=0.0, embed_dim=128,
    )
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def electrode_pattern_data(n):
    """Class c activates electrodes [c*20:(c+1)*20] in band 2.

    Total mean over electrodes is the same for every class, so a head that
    averages electrodes away sees identical inputs.
    """
    y = rng.randint(0, 3, size=n)
    x = rng.randn(n, 5, 25, 62).astype("float32") * 0.5
    for i, c in enumerate(y):
        x[i, 2, :, c * 20:(c + 1) * 20] += 2.0
    return x, y


def test_shape():
    model = make_model()
    out = model(tf.zeros((2, 5, 25, 62)))
    assert out.shape == (2, 3), out.shape
    emb = PatchEmbedding(128)
    tokens = emb(tf.zeros((2, 5, 25, 62)))
    assert tokens.shape == (2, 125, 128), tokens.shape
    print("shape ok:", out.shape, "tokens:", tokens.shape,
          "params:", model.count_params())


def test_single_batch_overfit():
    x, y = electrode_pattern_data(32)
    model = make_model()
    hist = model.fit(x, y, epochs=60, batch_size=32, verbose=0)
    acc = hist.history["accuracy"][-1]
    print(f"single-batch overfit acc: {acc:.3f}")
    assert acc > 0.9, acc


def test_electrode_pattern_learnable():
    x_train, y_train = electrode_pattern_data(600)
    x_test, y_test = electrode_pattern_data(300)
    model = make_model()
    model.fit(x_train, y_train, epochs=15, batch_size=32, verbose=0)
    _, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"electrode-pattern test acc: {acc:.3f} (chance 0.333)")
    assert acc > 0.8, acc


def test_save_load_roundtrip(tmp_path="/tmp/vitemo_model.keras"):
    model = make_model()
    model.save(tmp_path)
    loaded = keras.models.load_model(tmp_path)
    out = loaded(tf.zeros((1, 5, 25, 62)))
    assert out.shape == (1, 3), out.shape
    print("save/load ok:", out.shape)


if __name__ == "__main__":
    test_shape()
    test_save_load_roundtrip()
    test_single_batch_overfit()
    test_electrode_pattern_learnable()
    print("ALL SYNTHETIC TESTS PASSED")
