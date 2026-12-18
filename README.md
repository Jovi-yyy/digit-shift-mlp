# 平移增强对手写数字识别稳定性的影响

把同一个数字向左、右、上或下移动一格，全连接网络还能否正确分类？本实验用 NumPy 实现含两个隐藏层的多层感知机，对比不做增强、仅水平增强、四向增强三种训练方案。训练样本数量与参数更新次数保持一致。

## 实验结果

表中数值为随机种子 7、17、27 的平均准确率，单位为 %。

| 训练方式 | 原图 | 左右平均 | 上下平均 | 四向平均 | 五图全对 |
|---|---:|---:|---:|---:|---:|
| 无增强 plain | 96.74 | 54.00 | 45.03 | 49.51 | 7.96 |
| 仅水平 horizontal | 96.25 | 95.47 | 38.04 | 66.76 | 21.91 |
| 四向 four | 96.57 | 94.73 | 93.87 | 94.30 | 87.26 |

四向平均只包含平移图，五图全对要求同一样本的原图和四个平移版本均分类正确。垂直方向更容易裁掉笔画。在左右移动均不丢失笔画的 1,559 张图上，无增强模型的原图与水平准确率分别为 97.33% 和 52.13%，四向增强后的水平准确率为 95.20%。

## 复现

原环境为 macOS ARM64、Python 3.12.16 和 NumPy 2.3.5。建议用 Python 3.12。数据已随仓库提供，装好依赖后，训练和验证均可离线完成。请先进入仓库根目录。

macOS 或 Linux 终端运行以下命令。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python check.py
.venv/bin/python experiment.py --out rerun
.venv/bin/python check.py rerun
```

Windows PowerShell 可使用以下命令。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe check.py
.\.venv\Scripts\python.exe experiment.py --out rerun
.\.venv\Scripts\python.exe check.py rerun
```

第一次执行 check.py 会核对仓库已保存的结果。第二次会检查新训练生成的 rerun 文件夹。不同平台的浮点误差可能造成少量指标差异。重新训练时请给 --out 指定新目录，直接运行 experiment.py 会覆盖 results 中的同名文件。

## 文件说明

- [experiment.py](experiment.py) 实现数据校验、零填充平移、64 → 128 → 64 → 10 网络、交叉熵、反向传播、Adam 更新和测试。每组训练 35 轮，批量为 128，学习率为 0.002。
- [check.py](check.py) 抽查梯度和边界，依据逐图预测重新计算均值、样本标准差、案例结果和无裁剪子集准确率。请使用普通 Python 模式运行，避免 -O 跳过断言。
- [data/](data/) 提供 3,823 张训练图和 1,797 张测试图，书写者互不重叠。保留原始文件名和内容，程序会校验 SHA-256。
- [results/summary.csv](results/summary.csv) 为均值和样本标准差，[runs.csv](results/runs.csv) 为 9 次训练的分项指标，[loss.csv](results/loss.csv) 为逐轮训练损失。
- [predictions.csv](results/predictions.csv) 的 row 从 1 开始，对应测试文件行号。第 1 行右移和第 525 行上移用于分析位置变化与裁剪。[ink.csv](results/ink.csv) 记录各方向丢失的笔画像素占比。

## 数据、方法与工具

- E. Alpaydin & C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 共享。optdigits.tra 和 optdigits.tes 保持原样，归一化及平移均在运行时完成。
- D. P. Kingma & J. Ba (2015), [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980), ICLR。
- OpenAI Codex 辅助实验设计、代码编写与运行、结果核验和文档撰写。
