"""Choose a checkpoint using validation loss only."""

from tensorflow.keras.callbacks import (
    CSVLogger,
    EarlyStopping,
    ModelCheckpoint,
    TerminateOnNaN,
)


def create_callbacks(output):
    return [
        TerminateOnNaN(),
        CSVLogger(output / "history.csv"),
        ModelCheckpoint(output / "best.keras", monitor="val_loss", save_best_only=True),
        EarlyStopping(monitor="val_loss", patience=20),
    ]
