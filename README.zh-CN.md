[English](README.md) | [**简体中文**](README.zh-CN.md)

# 随机 AdamW 的驻留与逃逸

论文 **Residence and Escape in Stochastic AdamW** 的实验复现代码，作者为 **Bangjie Wang 和 Ning Ning**。

本仓库研究随机采样如何影响 AdamW 在平衡点附近的驻留、逃逸、参数波动以及权重衰减偏差。代码可重新生成论文 `main_4.tex` 中的四幅正文图，以及附录中的指定异常批次诊断图。

## 快速开始

克隆仓库：

```bash
git clone https://github.com/patning/AdamW.git
cd AdamW
```

使用 **Python 3.12**，在仓库根目录执行：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_all.py
```

Windows 用户可用 `py -3.12 -m venv .venv` 创建环境；在 PowerShell 中运行 `.venv\Scripts\Activate.ps1`，或在命令提示符中运行 `.venv\Scripts\activate.bat` 激活环境，再执行相同的依赖安装和复现命令。

核心依赖固定为 NumPy 1.26.3、SciPy 1.12.0 和 Matplotlib 3.8.2。安装完成后，默认流程可在 CPU 上离线运行。仓库已包含所需的葡萄酒数据和冻结模型预测缓存，因此默认复现无需 GPU、PyTorch 或模型下载。请预留数百 MB 的中间文件空间。原始代码包验证耗时约两分钟，具体时间取决于硬件。

最终图片写入 `output/figures/`；中间数组、日志以及包含软件版本、耗时和图片哈希值的报告写入 `output/`。运行器先将实验源码复制到 `output/work/`，再执行实验。

```bash
python run_all.py --only example
python run_all.py --only tabular
python run_all.py --only neural
python run_all.py --only language
python run_all.py --output /path/to/results
```

其中 `neural` 会生成两幅神经网络实验图。复现论文结果时，请保留默认随机种子和迭代次数。

## 论文正文图

以下图片是随仓库提供的论文插图预览，无需运行实验即可在 GitHub 中查看。重新生成的结果单独保存到 `output/`。

### 图 1：长时间驻留、进入势阱与全状态退出

![双势阱轨迹在长时间驻留后进入损失更低的区域；二阶矩波动使全状态退出邻域，而位置仍接近零。](docs/figures/AdamW_example.png)

**左图：** 双势阱轨迹在初始平衡点附近驻留较长时间后，于累积时间 1592.08 进入损失更低的区域。**右图：** 二阶矩的大幅波动终止了全状态驻留，但位置仍接近零。

复现命令：`python run_all.py --only example`。代码使用记录的模拟参数和事件选择规则，以新的双面板布局绘图。由于原始 PNG 的排版源码不可用，复现结果的数值模拟保持一致，但字体与布局有所不同。详见[图 1 实验说明](example/README.txt)。

### 图 2：回归实验中的损失稳定与参数波动

![24 组配对随机种子下，常数步长与递减步长的训练损失及到 AdamW 平衡点的均方根距离。](docs/figures/adamw_tabular_schedule.png)

在红葡萄酒质量数据集上进行线性回归，使用 24 组配对随机种子，比较常数步长与递减步长下的 60,000 次更新。即使损失已趋于稳定，常数步长仍会产生持续的参数波动。曲线为各随机种子的中位数，阴影为逐点四分位区间；每个点汇总 500 次更新。

复现命令：`python run_all.py --only tabular`。

### 图 3：梯度尾部与优化器矩估计的波动

![有界噪声与 Student-t 标签噪声下，二阶矩和参数相对变化的经验超越比例与各随机种子的最大值。](docs/figures/adamw_neural_stationary_noise.png)

神经网络回归实验在 16 组配对随机种子下，比较均值和方差相同的有界标签噪声与 Student-t 标签噪声。较重的尾部导致二阶矩出现更大的波动，而参数增量的变化较小。两幅子图分别展示经验超越比例，以及每个随机种子对应的最大相对变化。

复现命令：`python run_all.py --only neural`。

### 图 4：目标函数不变时，采样方式引起的平衡点偏差

![冻结 GPT-2 medium 的输出 logit 偏移量在均匀采样与困难词元采样下的预测平衡点位移及实验结果。](docs/figures/adamw_language_model_sampling_bias.png)

在固定的 WikiText-2 数据切片上，保持 GPT-2 medium 主干参数冻结，仅调整 16 个输出 logit 偏移量。重要性校正使两种采样方式的期望目标函数和梯度保持一致，但不同的梯度二阶矩会在权重衰减下产生不同的平衡点。实验采用 16 个随机种子、4 个权重衰减值，每个条件运行 300,000 次更新。

复现命令：`python run_all.py --only language`。

## 图片与代码对应关系

下表中的输出文件名均相对于 `output/figures/`。

| 图片 | 输出文件 | 实验源码 |
| --- | --- | --- |
| 正文图 1 | `AdamW_example.png` | [势阱模拟](example/data/well/simulate_well.py)、[矩模拟](example/data/moment/simulate_moment.py)、[绘图](example/make_figure.py) |
| 正文图 2 | `adamw_tabular_schedule.pdf` | [回归实验](practical/tabular/run_tabular.py)、[论文绘图](practical/paper_figures/make_paper_figures.py) |
| 正文图 3 | `adamw_neural_stationary_noise.pdf` | [初始训练状态](practical/neural/run_neural.py)、[噪声实验](practical/neural/run_stationary_noise.py)、[论文绘图](practical/paper_figures/make_paper_figures.py) |
| 正文图 4 | `adamw_language_model_sampling_bias.pdf` | [语言模型实验](practical/language_model/run_experiment.py)、[论文绘图](practical/paper_figures/make_paper_figures.py) |
| 附录异常批次诊断图 | `adamw_neural_outlier_response.pdf` | [神经网络实验](practical/neural/run_neural.py) |

较早的附录图片 `double_well_selection.pdf` 和 `double_well_residence.pdf` 不在本代码包的复现范围内。

## 数据与可选的缓存重建

- [红葡萄酒质量数据](practical/data/winequality-red.csv)：包含 1,599 条观测，来自 [UCI Wine Quality 数据集](https://archive.ics.uci.edu/dataset/186/wine+quality)。
- [冻结模型预测缓存](practical/language_model/cached_predictions.npz)：包含 GPT-2 medium 对 4,096 个训练目标和 1,024 个验证目标的预测。它们是固定输入；优化器轨迹会在每次运行时重新生成。
- [practical/data/](practical/data/) 中的 WikiText-2 文本快照仅用于重建预测缓存，来源为 [Salesforce/WikiText](https://huggingface.co/datasets/Salesforce/wikitext)。
- [缓存元数据](practical/language_model/cache_metadata.json) 记录了模型版本、词元选择规则、源数据哈希值和推理环境。

如需从仓库根目录重新生成预测缓存，可执行：

```bash
python -m pip install -r requirements-cache.txt
python practical/language_model/cache_predictions.py
```

这一步额外安装 PyTorch 2.5.1 和 Transformers 4.47.1，按需下载分词器与模型权重，并覆盖随仓库提供的缓存及其元数据。推理使用 CPU float32，固定 GPT-2 medium 版本为 `6dcaa7a952f72f9298047fd5137cd6e4f05f41da`，需要额外内存。如果已有该版本的本地模型：

```bash
python practical/language_model/cache_predictions.py --model /path/to/checkpoint --local-files-only
```

详细步骤见[实际数据实验说明](practical/README.txt)。

## 可复现性说明

随机种子与数值设置均记录在脚本中。运行器将 BLAS 线程数设为 1，并记录依赖版本。不同平台的 PDF 时间戳、字体渲染和浮点结果可能存在差异。

原始代码包使用 Python 3.12.0 和上述固定依赖进行过完整验证：回归、神经网络及语言模型优化实验保存的所有数值数组均与原始数组完全一致；图 1 的数组误差不超过 `1.8e-15`，事件索引一致；使用本地固定版本模型重建的预测缓存也与原始预测数组完全一致。这些是原始验证记录，并不保证所有平台均能达到逐位一致。图 1 原始模拟使用的其他依赖版本见[图 1 实验说明](example/README.txt)。

## 上传到 GitHub

请将本目录 `reproducible_code/` 作为仓库根目录，以便 GitHub 显示 README 及顶部的语言切换链接。首次上传与后续更新步骤见[中英文上传指南](docs/GITHUB_UPLOAD.md)。随附的 `.gitignore` 会排除虚拟环境和生成的 `output/` 文件，同时保留必要的输入数据和 README 插图。
