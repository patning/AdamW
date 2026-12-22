[English](REPRODUCING.md) | [**简体中文**](REPRODUCING.zh-CN.md) · [返回 README](../README.zh-CN.md)

# 实验复现指南

本仓库可重新生成论文的四幅正文图及附录中的指定异常批次诊断图。请先按照[快速开始](../README.zh-CN.md#快速开始)安装固定版本的依赖，再从仓库根目录执行以下命令。

请预留数百 MB 的工作空间。原始验证运行耗时约两分钟，具体时间取决于硬件。

## Windows 配置

克隆仓库并进入 `AdamW` 目录后，在 PowerShell 中执行：

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run_all.py
```

如果使用命令提示符，请改用 `.venv\Scripts\activate.bat` 激活环境。

## 运行实验与查看结果

```bash
python run_all.py
python run_all.py --only example
python run_all.py --only tabular
python run_all.py --only neural
python run_all.py --only language
python run_all.py --output /path/to/results
```

默认流程生成全部五幅图片，`neural` 同时生成平稳噪声和异常批次诊断图。复现论文结果时，请保留默认随机种子和迭代次数。

运行器先将实验源码复制到 `output/work/`，再执行实验。最终图片保存到 `output/figures/`，各实验日志保存到 `output/logs/`，软件版本、耗时与图片哈希值记录在 `output/run_report_<selection>.json` 中。原始源码目录保持不变。自定义输出目录必须位于 `example/` 和 `practical/` 之外。

README 展示的是 `docs/figures/` 中选取的论文插图预览。复现脚本将结果写入 `output/`，不会覆盖预览图。双势阱与矩波动示意图的原始 PNG 排版源码不可用，因此代码使用相同的数值模拟和事件选择规则，以新的双面板布局绘图。详见[示意图实验说明](../example/README.txt)。

## 图片与代码对应关系

下表中的输出文件名均相对于 `output/figures/`。

| 图片 | 输出文件 | 实验源码 |
| --- | --- | --- |
| 正文图 1 | `AdamW_example.png` | [势阱模拟](../example/data/well/simulate_well.py)、[矩模拟](../example/data/moment/simulate_moment.py)、[绘图](../example/make_figure.py) |
| 正文图 2 | `adamw_tabular_schedule.pdf` | [回归实验](../practical/tabular/run_tabular.py)、[论文绘图](../practical/paper_figures/make_paper_figures.py) |
| 正文图 3 | `adamw_neural_stationary_noise.pdf` | [初始训练状态](../practical/neural/run_neural.py)、[噪声实验](../practical/neural/run_stationary_noise.py)、[论文绘图](../practical/paper_figures/make_paper_figures.py) |
| 正文图 4 | `adamw_language_model_sampling_bias.pdf` | [语言模型实验](../practical/language_model/run_experiment.py)、[论文绘图](../practical/paper_figures/make_paper_figures.py) |
| 附录异常批次诊断图 | `adamw_neural_outlier_response.pdf` | [神经网络实验](../practical/neural/run_neural.py) |

较早的附录图片 `double_well_selection.pdf` 和 `double_well_residence.pdf` 不在本代码包的复现范围内。

## 数据与可选的缓存重建

- [红葡萄酒质量数据](../practical/data/winequality-red.csv)：包含 1,599 条观测，来自 [UCI Wine Quality 数据集](https://archive.ics.uci.edu/dataset/186/wine+quality)。
- [冻结模型预测缓存](../practical/language_model/cached_predictions.npz)：包含 GPT-2 medium 对 4,096 个训练目标和 1,024 个验证目标的预测。它们是固定输入；优化器轨迹会在每次运行时重新生成。
- [practical/data/](../practical/data/) 中的 WikiText-2 文本快照仅用于重建预测缓存，来源为 [Salesforce/WikiText](https://huggingface.co/datasets/Salesforce/wikitext)。
- [缓存元数据](../practical/language_model/cache_metadata.json) 记录了模型版本、词元选择规则、源数据哈希值和推理环境。

如需从仓库根目录重新生成预测缓存，可执行：

```bash
python -m pip install -r requirements-cache.txt
python practical/language_model/cache_predictions.py
```

这一步额外安装 PyTorch 2.5.1 和 Transformers 4.47.1，按需下载分词器与模型权重，并覆盖随仓库提供的缓存及其元数据。推理使用 CPU float32，固定 GPT-2 medium 版本为 `6dcaa7a952f72f9298047fd5137cd6e4f05f41da`，需要额外内存。如果已有该版本的本地模型：

```bash
python practical/language_model/cache_predictions.py --model /path/to/checkpoint --local-files-only
```

详细步骤见[实际数据实验说明](../practical/README.txt)。

## 可复现性说明

随机种子与数值设置均记录在脚本中。运行器将 BLAS 线程数设为 1，并记录依赖版本。不同平台的 PDF 时间戳、字体渲染和浮点结果可能存在差异。

原始代码包使用 Python 3.12.0 和上述固定依赖进行过完整验证：回归、神经网络及语言模型优化实验保存的所有数值数组均与原始数组完全一致；图 1 的数组误差不超过 `1.8e-15`，事件索引一致；使用本地固定版本模型重建的预测缓存也与原始预测数组完全一致。这些是原始验证记录，并不保证所有平台均能达到逐位一致。图 1 原始模拟使用的其他依赖版本见[图 1 实验说明](../example/README.txt)。
