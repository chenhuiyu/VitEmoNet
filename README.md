# VitEmoNet

**How well does an EEG classifier transfer to a new person?** VitEmoNet predicts negative, neutral and positive stimulus labels from SEED differential entropy (DE) features. Its default experiment holds out two entire participants, one for validation and one for testing.

[中文说明](README.zh-CN.md) · [Quick start](#quick-start) · [Subject-level experiment](#subject-level-experiment) · [Model](transformer.py) · [Tests](tests/test_pipeline.py)

![A 5-band, 25-frame, 62-electrode window receives band and time embeddings, passes through four Transformer blocks and yields three class probabilities.](docs/model.svg)

## Quick start

Use Python 3.12 in a fresh environment. This example trains the full **1,041,895-parameter** model for one epoch on generated windows. It exercises checkpoint selection, reloading, evaluation and standalone inference without downloading SEED.

```bash
python -m pip install -r requirements.txt
python train.py --demo --output save/demo
python inference.py save/demo/best.keras save/demo/synthetic/test_data.npy \
  --output save/demo/predictions.csv
```

The CSV preserves input order and contains `window`, `class_id`, `emotion`, `p_negative`, `p_neutral` and `p_positive`. The demo scores have no benchmark meaning. Use a new output path for each run.

## Subject-level experiment

Start with your authorized copy of SEED’s `ExtractedFeatures` directory. It should contain `label.mat` and session files named `<subject>_<session>.mat`. Each session needs `de_LDS1` through `de_LDS15` with shape `(62, time, 5)`.

```bash
python data_1d.py /path/to/ExtractedFeatures --output input_data_1d \
  --val-subject 10 --test-subject 9
python train.py --data-dir input_data_1d --output save/subject-09 \
  --epochs 50 --batch-size 32 --learning-rate 0.001 --seed 42
python inference.py save/subject-09/best.keras input_data_1d/test_data.npy \
  --output save/subject-09/predictions.csv
```

| Stage | What happens |
| --- | --- |
| [Split](data_1d.py) | Group all sessions by participant before extracting windows. Keep subject 10 for validation, subject 9 for testing and all others for training. `splits.json` lists the assignments. |
| Window | Z-score each **whole trial** using one mean and standard deviation. Cut non-overlapping 25-frame windows and discard each trial’s incomplete tail. This is an offline protocol. |
| [Encode](transformer.py) | Add separate learned band and time embeddings to `(5, 25, 62)` features. Four Transformer blocks attend jointly over bands and frames. Pool time within each band, apply an MLP, then pool bands. |
| [Fit](train.py) | Estimate class weights from training labels. Minimize weighted sparse cross-entropy. Select `best.keras` by validation loss. |
| [Evaluate](report.py) | Load the test split after selecting the checkpoint. Report window-level accuracy, macro-F1, Cohen’s κ and per-class metrics. |

A single held-out person is one split. To estimate variability across people, rotate the test participant, choose a distinct validation participant and report the distribution of results. No SEED benchmark score is claimed here.

### Already have NumPy features?

Supply `train_data.npy`, `val_data.npy` and `test_data.npy` of shape `(N, 5, 25, 62)` with corresponding `*_label.npy` files. The training vocabulary must contain all three classes in one consistent encoding, either `{-1,0,1}`, `{0,1,2}` or `{1,2,3}` in negative-to-positive order. Inference requires only the features. For arrays created externally, verify subject separation before training.

### Inspect the run

- `run.json` records the seed, label offset, training counts and hyperparameters. `splits.json` is copied when present.
- `history.csv` and `model_summary.log` describe the fit and architecture. `metrics.json` and `confusion.png` show the final test results.
- `test_probabilities.npy` stores the three probabilities for each test window in original file order.

The current encoder adds position embeddings and uses channels-last pooling. Retrain for this architecture. Legacy HDF5 weights, the 2D feature scripts and `vivit.py` belong to separate experiments. When loading the new model in your own Python process, import `transformer` first to register `BandTimeEmbedding`.

```bash
python -m pip install pytest
python -m pytest -q tests
```

Related work by Huiyu Chen · [SleepZzNet](https://github.com/chenhuiyu/SleepZzNet) · [OpenBCI eye movement](https://github.com/chenhuiyu/OpenBCI-EOG-Movement)
