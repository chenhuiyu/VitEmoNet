# VitEmoNet

[![CI](https://github.com/chenhuiyu/VitEmoNet/actions/workflows/test.yml/badge.svg)](https://github.com/chenhuiyu/VitEmoNet/actions/workflows/test.yml) [![Last commit](https://img.shields.io/github/last-commit/chenhuiyu/VitEmoNet)](https://github.com/chenhuiyu/VitEmoNet/commits) [![Stars](https://img.shields.io/github/stars/chenhuiyu/VitEmoNet?style=flat)](https://github.com/chenhuiyu/VitEmoNet/stargazers)

**Can EEG valence predictions transfer to someone new?** This repository pairs a SEED Transformer with a reproducible public-data investigation of class collapse on [EmoEEG-MC](https://openneuro.org/datasets/ds005540/versions/1.0.7).

[中文说明](README.zh-CN.md) · [Diagnostics and experiments](docs/experiments.md) · [Fold reports](results/) · [Quick start](#quick-start) · [SEED training](#subject-level-experiment)

![On 54 participants, session-calibrated SVM scores 43.28% balanced accuracy.](docs/benchmark.svg)

## The first diagnostic to run

Count how often the classifier says *neutral*, then count the actual neutral labels. The 125-token model predicted neutral **510 times** for **162 neutral trials**. Even if it found every true neutral trial, at least **348** of those predictions must be wrong.

Use the [fold reports](results/) to ask two separate questions. Does each emotion get recalled on unseen viewers? Does that result survive when the film clips are also unseen? Report the split and the calibration data alongside any score.

## What worked

Across **1,134 real video trials**, class-balanced RBF classification on session-calibrated features achieved **47.00% accuracy, 43.28% balanced accuracy and 43.17% macro-F1**. Balanced accuracy reached 39.57% for the compact Transformer and 38.48% for the 125-token model. The latter predicted neutral 510 times across just 162 true neutral trials. Holding out both viewers and film clips reduced the SVM's balanced accuracy to 40.26%. Session calibration requires all available unlabeled trials for each person. These results are specific to the public video data.

The historical classifier compressed 128 features to five band scores. On a small, separate diagnostic split, 59 of 63 predictions landed in one class. Correcting pooling alone left balanced accuracy below chance. [Compare the six runs](docs/experiments.md) before attributing this failure to a single bug.

![Class collapse across six diagnostic runs](docs/ablation.svg)

**Compact Transformer stability.** With identical subject folds, seeds [7](results/compact_7.json) · [42](results/compact.json) · [123](results/compact_123.json) scored 37.17% / 39.57% / 37.31% balanced accuracy (mean **38.02%**). The headline uses seed 42. See the [encoder width diagnostics](docs/experiments.md#encoder-width-and-normalization) for the separate three-person test.

### Who benefits from calibration?

Across the same participants, 28 improved, 23 declined and three stayed level. The paired gain averaged **4.39 percentage points** (95% participant bootstrap interval +0.07 to +8.92).

![Individual changes in balanced accuracy](docs/participants.svg)

### Reproduce the public benchmark

```bash
python -m pip install -r requirements.txt -r requirements-benchmark.txt
python download_emo.py
python benchmark.py
```

This downloads the 54 video DE files from OpenNeuro and verifies their hashes. The [full protocol](docs/experiments.md#reproduce) includes the Transformer, ridge decoder, unseen-clip control, 199 label permutations and the six small-cohort diagnostic runs.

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

![SEED encoder for 5 bands, 25 frames and 62 electrodes.](docs/model.svg)

The following path uses the [licensed SEED dataset](https://bcmi.sjtu.edu.cn/home/seed/downloads.html). The public benchmark above uses 64-channel EmoEEG-MC features. No SEED score is inferred from it.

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

### Compare with a calibrated SEED baseline

Use a fresh conversion directory. This fits per-electrode, per-band statistics separately inside each unlabeled session. The baseline selects C with validation macro-F1, then reports window and trial scores using the saved trial IDs.

```bash
python data_1d.py /path/to/ExtractedFeatures --normalization session --output data/calibrated
python seed_baseline.py data/calibrated --output save/calibrated.json
python train.py --data-dir data/calibrated --encoder token --output save/token-seed
```

The optional `--encoder token` variant projects each band and time pair to a 128-dimensional token. It uses a 128-wide feed-forward layer and pools tokens only. [Compare its real-data diagnostic](docs/experiments.md#controlled-diagnostic) with the original encoder. To reload a token checkpoint outside the CLI, import `token_transformer` first.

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

When predicting, keep the matching splits.json beside the features. For an unlabeled file without a manifest, declare the original preprocessing with `--normalization trial` or `--normalization session`. This validates the mode and does not transform the input.

---

[Project map · 项目地图](https://github.com/chenhuiyu/chenhuiyu.github.io#项目地图--project-map) · [Eye movement](https://github.com/chenhuiyu/OpenBCI-EOG-Movement) · [Sleep staging](https://github.com/chenhuiyu/SleepZzNet)
