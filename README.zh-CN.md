# VitEmoNet

**换一个人，脑电情绪分类模型还能泛化吗？** VitEmoNet 使用 SEED 的微分熵（DE）特征，预测负性、中性、正性三类刺激标签。默认实验把两名受试者的全部会话分别留作验证和测试。

[English](README.md) · [特征转换](data_1d.py) · [模型结构](transformer.py) · [测试](tests/test_pipeline.py)

![五个频带、25 帧和 62 个电极的脑电特征经过位置编码和四层 Transformer 后输出三类概率](docs/model.svg)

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
