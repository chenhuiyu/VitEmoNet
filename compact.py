"""A small band Transformer that also accepts the 62-channel SEED windows."""

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

from benchmark import NAMES, partitions
from benchmark_metrics import measure, report
from emotion_data import load_video, standardize


def build_compact(channels):
    inputs = keras.Input((5, channels * 2))
    x = layers.Dropout(0.25)(inputs)
    x = layers.Dense(32)(x)
    z = layers.LayerNormalization()(x)
    z = layers.MultiHeadAttention(4, 8, dropout=0.15)(z, z)
    x = layers.Add()([x, z])
    z = layers.LayerNormalization()(x)
    z = layers.Dense(64, activation="gelu")(z)
    z = layers.Dropout(0.25)(z)
    x = layers.Add()([x, layers.Dense(32)(z)])
    x = layers.Flatten()(layers.LayerNormalization()(x))
    out = layers.Dense(3, activation="softmax")(layers.Dropout(0.4)(x))
    return keras.Model(inputs, out)


def fit(train_x, train_y, val_x, val_y, seed, epochs=30):
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    net = build_compact(train_x.shape[-1] // 2)
    net.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=0.001, weight_decay=0.01),
        loss="sparse_categorical_crossentropy",
    )
    weights = (len(train_y) / (3 * np.bincount(train_y, minlength=3))).astype(
        np.float32
    )
    val_weights = weights[val_y]
    history = net.fit(
        train_x,
        train_y,
        sample_weight=weights[train_y],
        epochs=epochs,
        batch_size=64,
        validation_data=(val_x, val_y, val_weights),
        verbose=0,
        callbacks=[
            keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)
        ],
    )
    return net, int(np.argmin(history.history["val_loss"]) + 1)


def moments(x):
    return np.concatenate([x.mean(-2), x.std(-2)], axis=-1)


def benchmark(seed=42):
    x, y = load_video()
    features = standardize(moments(x), (1,))
    folds = []
    for i in range(6):
        train, val, test = partitions(len(x), i)

        def inputs(ids):
            return features[ids].reshape(-1, 5, 128), y[ids].ravel()

        net, epoch = fit(*inputs(train), *inputs(val), seed=seed)
        te, truth = inputs(test)
        pred = net(te, training=False).numpy().argmax(1)
        metrics = measure(truth, pred, 3)
        folds.append(
            {
                "test_subjects": (test + 1).tolist(),
                "validation_subjects": (val + 1).tolist(),
                "parameters": net.count_params(),
                "epoch": epoch,
                "models": {"compact": metrics},
            }
        )
        print(i, epoch, metrics["accuracy"], flush=True)
    report(
        "EmoEEG-MC / compact Transformer",
        NAMES,
        folds,
        ("results/compact.json" if seed == 42 else f"results/compact_{seed}.json"),
    )


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("--seed", type=int, default=42)
    benchmark(cli.parse_args().seed)
