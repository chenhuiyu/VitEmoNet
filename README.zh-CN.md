# VitEmoNet

**换一个人，脑电情绪分类模型还能泛化吗？** VitEmoNet 使用 SEED 的微分熵（DE）特征，预测负性、中性、正性三类刺激标签。默认实验把两名受试者的全部会话分别留作验证和测试。

[English](README.md) · [特征转换](data_1d.py) · [模型结构](transformer.py) · [测试](tests/test_pipeline.py)

![五个频带、25 帧和 62 个电极的脑电特征经过位置编码和四层 Transformer 后输出三类概率](docs/model.svg)

## 真实脑电实验

[完整实验与消融](docs/experiments.md) · [逐折数据](results/) · [公开数据来源](https://openneuro.org/datasets/ds005540/versions/1.0.7)

![54 名受试者的跨人情绪分类结果](docs/benchmark.svg)

公开对照使用 EmoEEG-MC 的 54 名完整记录参与者和 1,134 次视频试验。按人划分六折，负性、中性、正性的样本数为 486、162、486。总猜负性也能得到 42.86% 的准确率，因此主指标采用三类召回率的平均值，即平衡准确率。

- 在相同的 RBF SVM 下，逐试验标准化得到 38.89% 平衡准确率。改为在每个人的无标签会话内按电极和频带校准后，得到 **43.28% 平衡准确率、47.00% 准确率、43.17% 宏平均 F1**。这需要整场数据，适用于离线分析。
- 同时留出新受试者和新视频，平衡准确率降到 40.26%。紧凑版 Transformer 在跨人六折中得到 39.57% 平衡准确率。
- 在独立的小规模诊断中，旧版池化把 128 维压成 5 维，63 次预测里 59 次判为负性。只修池化并没有解决问题。加入位置编码并改用会话校准后，平衡准确率从旧版 29.63% 提升到 38.27%，但仍漏掉全部正性样本。具体原因不能从单次实验外推到当年的 SEED 训练。

紧凑版固定六折划分，随机种子 [7](results/compact_7.json) · [42](results/compact.json) · [123](results/compact_123.json) 的平衡准确率依次为 37.17% / 39.57% / 37.31%，平均 **38.02%**。另见[新版编码器的三人诊断](docs/experiments.md#encoder-width-and-normalization)。

另一个 125-token 编码器在同一个三人测试集上，配合会话校准后获得 49.38% 平衡准确率。小样本的单次结果波动大，扩大到 54 人六折后，平衡准确率为 **38.48%**，准确率为 33.25%。校准对 SVM 的提升也因人而异，54 人中有 28 人改善、23 人下降、3 人不变。

![六组消融实验的预测类别分布](docs/ablation.svg)

![每名参与者在会话校准前后的平衡准确率变化](docs/participants.svg)

```bash
python -m pip install -r requirements.txt -r requirements-benchmark.txt
python download_emo.py
python benchmark.py
```

如有已获授权的 SEED 数据，可使用 `python data_1d.py /path/to/ExtractedFeatures --normalization session --output data/calibrated` 转换，再用 `python seed_baseline.py data/calibrated` 检查窗口级和试验级指标。用 `python train.py --encoder token --data-dir data/calibrated --output save/token-seed` 训练 125-token 模型。

## 快速体验

在 Python 3.12 虚拟环境中运行。示例用合成数据训练一轮完整模型，选取检查点，重新加载，最后导出预测。无需 SEED 数据。

```bash
python -m pip install -r requirements.txt
python train.py --demo --output save/demo
python inference.py save/demo/best.keras save/demo/synthetic/test_data.npy \
  --output save/demo/predictions.csv
```

`predictions.csv` 按输入顺序保存窗口编号、分类结果和三类概率。合成数据只验证流程，不能用于判断模型效果。每次运行请使用新的输出路径。

## 跨受试者实验

准备已获授权的 SEED `ExtractedFeatures` 目录，内含 `label.mat` 和按 `受试者编号_会话.mat` 命名的文件。每次会话需要 `de_LDS1` 至 `de_LDS15`，形状为 `(62, 时间点数, 5)`。

```bash
python data_1d.py /path/to/ExtractedFeatures --output input_data_1d \
  --val-subject 10 --test-subject 9
python train.py --data-dir input_data_1d --output save/subject-09 \
  --epochs 50 --batch-size 32 --learning-rate 0.001 --seed 42
python inference.py save/subject-09/best.keras input_data_1d/test_data.npy \
  --output save/subject-09/predictions.csv
```

| 阶段 | 实验设计 |
| --- | --- |
| 数据划分 | 先按人分组，再切窗。10 号用于验证，9 号用于测试，其余用于训练。`splits.json` 记录每组人员和文件。 |
| 特征处理 | 在单次完整试验内标准化，再切成互不重叠的 25 帧窗口，舍弃末尾不足一窗的部分。该做法适用于离线分析。 |
| 模型 | 输入为 5 个频带 × 25 帧 × 62 个电极。分别加入频带和时间位置编码，经四层多头注意力，先沿时间池化，再经 MLP 和频带池化，输出三类概率。 |
| 评估 | 只用训练集计算类别权重。按验证损失选取 `best.keras`，再读取测试集。`metrics.json` 汇总窗口级准确率、宏平均 F1、Cohen’s κ 和各类指标。 |

一次留出实验只代表一名测试受试者。评估跨人稳定性时，可轮换测试受试者并保持验证人员独立，汇总各人的指标分布。当前版本没有报告真实 SEED 成绩。

已有 NumPy 数据可跳过转换步骤。每组需要 `{train,val,test}_data.npy` 和相应的标签文件，数据形状为 `(N, 5, 25, 62)`。标签按负性到正性排序，可使用 `-1/0/1`、`0/1/2` 或 `1/2/3`。训练集须有三类，三组编码须一致。

新版加入了可学习位置编码，并调整了池化轴，需重新训练。旧版 HDF5 权重、二维特征脚本和 `vivit.py` 属于其他实验。自行加载新模型前，先 `import transformer` 注册自定义层。

推理时，特征旁应保留对应的 splits.json。缺少清单时，用 `--normalization trial` 或 `--normalization session` 声明已有预处理方式。这个参数只做校验，不会重新标准化。
