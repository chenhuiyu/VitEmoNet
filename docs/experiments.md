# Why can a large EEG Transformer look random?

[English overview](../README.md) · [中文说明](../README.zh-CN.md) · [All fold reports](../results/)

## A shape error and a measurable failure mode

In the [historical implementation](https://github.com/chenhuiyu/VitEmoNet/blob/0cd823/transformer.py), each band holds a matrix of 25 time points by 62 electrodes. Its first channels-first pooling averaged **electrodes**, leaving 25 values in each band. After a shared MLP created 128 features per band, the next channels-first pooling reduced **features**, leaving a vector of just five band scores. The revised head averages time, then bands, leaving 128 features. Tests assert both shapes.

The old encoder also lacked position information. Without position embeddings, permuting tokens permutes the attention output in the same way. A time average then discards temporal order. The original head could still use individual time slots through its MLP, so it would be inaccurate to call the whole historical model order-invariant. The old callback also sampled test data during training for visualizations. The checkpoint itself was selected on validation accuracy. That reporting error cannot by itself explain low test accuracy.

![Of the 63 predictions, the old head issued 59 negative, three neutral and one positive.](ablation.svg)

### Controlled diagnostic

[Run script](../diagnose.py) · OpenNeuro EmoEEG-MC video DE, 64 channels. Participants 01–12 train, 13–15 validate, 16–18 test. This split has 252 training trials, 63 validation trials and 63 test trials. Use the first 25 of 30 frames after normalization. The first four runs use four blocks, four heads of width 256 each, a four-unit feed-forward bottleneck, dropout 0.25 and MLP dropout 0.4. The last two use the [125-token variant](../token_transformer.py) adapted from [PR #2](https://github.com/chenhuiyu/VitEmoNet/pull/2). It projects each electrode vector to 128 dimensions, uses pre-normalization, four 32-dimensional heads, a 128-unit feed-forward layer and dropout 0.1/0.2. All runs use Adam 0.001, batch 32, balanced training weights and seed 42. Each run trains six epochs and restores minimum validation loss.

| Incremental change | Head width | Best epoch | Accuracy | Balanced accuracy | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Original pooling](../results/legacy-42.json) | 5 | 3 | 38.10% | 29.63% | 18.60% |
| [Correct pooling axes](../results/pool-42.json) | 128 | 1 | 34.92% | 27.16% | 24.60% |
| [Add band and time embeddings](../results/positions-42.json) | 128 | 2 | 39.68% | 30.86% | 20.76% |
| [Also calibrate by session](../results/calibrated-42.json) | 128 | 1 | 39.68% | 38.27% | 29.87% |
| [125 tokens · trial scale](../results/token_trial-42.json) | 128 | 1 | 42.86% | 33.33% | 25.31% |
| [125 tokens · session scale](../results/token_session-42.json) | 128 | 2 | 47.62% | 49.38% | 46.46% |

The old head got 24 negative trials right and no neutral or positive trials right. Axis correction alone did not fix collapse. Session calibration raised balanced accuracy in the original backbone, but even that run missed every positive trial. The token model with trial scaling never predicted neutral. With session scaling, it recovered five of nine neutral trials. Only 252 training examples are available for over one million parameters in the original network or 439,811 in the token model. This is a small-data stress test. The experiment cannot isolate a unique cause for historical SEED performance. It uses a different cohort, sample size, training duration and evaluation procedure.

### Encoder width and normalization

The band-time encoder now uses 32 dimensions per attention head and a 128-unit feed-forward layer (previously 256 and 4). Both settings changed together. The table uses the same 63 held-out video trials from people 16–18 as the diagnostic above. Each row links to training history and predictions summarized by class. This small test cannot establish a gain on SEED.

| Scaling · seed | Accuracy | Balanced accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| [trial · 7](../results/wide_trial-7.json) | 39.68% | 30.86% | 19.38% |
| [session · 7](../results/wide_session-7.json) | 46.03% | 48.15% | 43.73% |
| [trial · 42](../results/wide_trial-42.json) | 36.51% | 35.80% | 26.11% |
| [session · 42](../results/wide_session-42.json) | 49.21% | 53.09% | 50.78% |
| [trial · 123](../results/wide_trial-123.json) | 44.44% | 34.57% | 22.61% |
| [session · 123](../results/wide_session-123.json) | 41.27% | 34.57% | 34.53% |

## Full video cohort

[EmoEEG-MC](https://openneuro.org/datasets/ds005540/versions/1.0.7) by Xin Xu, Xinke Shen and colleagues · [Dataset paper](https://doi.org/10.1038/s41597-025-05349-2) · CC0 · [File hashes](../emo.sha256).

Use all 54 complete participants and only the video session. Exclude 55–60 because their trials are incomplete across contexts. The author-provided reordered DE array is 64 electrodes × 630 seconds × 5 bands. Split it into 21 consecutive 30-second trials. Apply the published **reordered** category sequence. Group sadness, disgust and fear as negative, retain neutral, and group joy, tenderness and inspiration as positive. This mapping is an experimental choice. Targets describe the clips. No clip ID or participant ID enters the model.

Six consecutive groups of nine participants each serve once as the test group. Fixed SVMs use the remaining 45 people. Models that select settings use the next nine for validation. The selected SVM and ridge refit on 45. The compact and token networks restore their best checkpoints trained on 36. The 125-token network uses 25 frames, exactly as in the diagnostic. The remaining full-cohort models use all 30 frames. The network preprocessing, training budget and training set sizes therefore differ from the fixed SVMs. Pool confusion counts over all 1,134 held-out trials. Support is 486 negative, 162 neutral and 486 positive. Balanced accuracy averages the three recalls, so an always-negative classifier gets 33.33% balanced accuracy despite 42.86% accuracy.

| Model | Accuracy | Balanced accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| Majority | 42.86% | 33.33% | 20.00% |
| Per-trial scalar z-score + RBF | 40.48% | 38.89% | 37.44% |
| Raw trial means + training-only scaler + logistic regression | 37.04% | 38.82% | 35.75% |
| Session calibration + RBF | 47.00% | **43.28%** | **43.17%** |
| Session moments + RBF | 44.62% | 37.86% | 37.90% |
| Moments and temporal segments + RBF | **47.35%** | 40.53% | 40.92% |
| Validation-selected RBF | 42.68% | 37.72% | 37.65% |
| [Compact band Transformer](../results/compact.json) | 39.07% | 39.57% | 37.29% |
| [125-token Transformer](../results/token_cv.json) | 33.25% | 38.48% | 32.93% |
| [Multiscale kernel ridge](../results/kernel.json) | 44.53% | 42.46% | 41.56% |

The two z-score RBF models differ only in normalization. The trial version uses one mean and scale over the trial. The session version estimates a mean and scale for each electrode and band across an individual's entire unlabeled session, including held-out participants separately. This is **offline, transductive calibration**. It cannot deliver first-trial predictions without calibration data. Both RBFs then average time, standardize features from training people only and use balanced weights, C=3 and the largest one-vs-rest decision score. For the session RBF, neutral recall is only 49/162 (30.25%). The best entry in a model comparison is exploratory. The lower validation-selected result is retained to show selection uncertainty.

### How consistent is the calibration gain?

[Uncertainty report](../results/uncertainty.json) — pooled trials from one person are not independent, so `uncertainty.py` reruns the same six folds for three fixed decoders, keeps one confusion matrix per participant, and cluster-bootstraps the 54 participants 10,000 times (seed 42). Pooled values reproduce the benchmark table exactly. Session calibration balanced accuracy is 43.28% with a 95% interval of 39.64–46.98%; per-trial calibration is 38.89% (36.01–41.91%) and the inductive logistic model 38.82% (35.94–41.70%). The paired session-minus-trial difference is +4.39 points (0.07–8.92), so calibration helps on these shared clips but the margin over per-trial scaling is not precise. Median per-participant balanced accuracy for session calibration is 40.74% (IQR 33.33–50.93%), and 70.4% of participants sit above the 33.33% chance level. The bootstrap is conditional on the fitted fold models and shared clips and does not refit, so it understates total uncertainty.

![Individual calibration effects](participants.svg)

### Two controls

- [Unseen clips](../results/controls.json) — hold out one of three clips per emotion in each of three rotations, alongside the held-out people. Fit with 14 clips per training person and calibrate test participants only on their seven test clips. Balanced accuracy falls to **40.26%** (accuracy 43.47%, macro-F1 40.01%). Less calibration and training data also change this comparison. A separate [moment-based control](../results/new_clips.json) reaches 34.71% balanced accuracy.
- [Permutation check](../results/permutation.json) — independently shuffle labels inside each person, retain class proportions and repeat the six folds 199 times. Null mean 33.36%, central 95% range 29.89–36.21%. The observed session RBF exceeds all 199 shuffled results. The one-sided Monte Carlo value is 0.005 for this fixed decoder. It is exploratory, unadjusted for model comparison and specific to shared clips. It cannot establish decoding of subjective feelings.

### Reproduce

Use Python 3.12, NumPy 1.26.4, SciPy 1.17.1, scikit-learn 1.10.0, TensorFlow CPU 2.18.1 and Keras 3.8.0. The original runs used one TensorFlow inter-op thread and two intra-op threads (one for the compact model). Small numerical differences can change the best epoch.

```bash
python -m pip install -r requirements.txt -r requirements-benchmark.txt
python download_emo.py
python benchmark.py
python kernels.py
for seed in 7 42 123; do
  python compact.py --seed "$seed"
  python diagnose.py wide_trial --seed "$seed"
  python diagnose.py wide_session --seed "$seed"
done
python controls.py
python uncertainty.py
python token_cv.py
for mode in legacy pool positions calibrated token_trial token_session; do
  python diagnose.py "$mode"
done
python plot_results.py
```

The scripts overwrite their own JSON reports under `results/`. Use a fresh checkout for new runs. The data loader reads the hash-checked numerical payload without unpickling the remote object. CI verifies fold totals, model shapes, MAT conversion, model reload, demo inference and regenerated charts. Full downloads and training remain explicit benchmark commands.
