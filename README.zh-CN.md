[English](README.md) | [**简体中文**](README.zh-CN.md)

# 随机 AdamW 的驻留与逃逸

论文 **[Residence and Escape in Stochastic AdamW](https://arxiv.org/abs/2612.09576)** 的实验复现代码，作者为 **Bangjie Wang 和 Ning Ning**。

随机采样如何影响 AdamW 的长期行为？本仓库通过实验研究平衡点附近的驻留、逃逸、持续的参数波动，以及权重衰减下由采样方式引起的偏差。

[研究亮点](#研究亮点) · [快速开始](#快速开始) · [实验概览](#实验概览) · [可复现性](#可复现性) · [引用](#引用)

## 研究亮点

### 驻留与逃逸

轨迹可以在平衡点附近停留很长时间后，才进入损失更低的势阱。另一方面，即使参数仍接近平衡点，二阶矩估计的大幅波动也可能终止全状态驻留。

![左图：轨迹长时间驻留后进入损失更低的势阱。右图：二阶矩波动终止全状态驻留，而位置仍接近零。](docs/figures/AdamW_example.png)

两幅子图展示了这两种不同的机制。复现代码使用记录的模拟参数和事件选择规则，以新的布局绘图；详见[示意图实验说明](example/README.txt)。

### 采样方式改变平衡点

保持 GPT-2 medium 主干参数冻结，仅调整 16 个输出 logit 偏移量，并比较两种采样方式。重要性校正使期望目标函数与梯度保持一致，但不同的梯度二阶矩会在权重衰减下改变 AdamW 的平衡点。

![冻结 GPT-2 medium 的输出偏移量在均匀采样与困难词元采样下的预测平衡点位移和实验结果。](docs/figures/adamw_language_model_sampling_bias.png)

虚线表示理论预测的平衡点，散点汇总随机优化实验的结果。两种采样方式虽然具有相同的期望目标函数，却趋向不同的平衡点。

## 快速开始

使用 **Python 3.12**。默认流程在 CPU 上运行，安装依赖后可离线执行；所需数据与冻结模型预测缓存均已包含在仓库中。

```bash
git clone https://github.com/patning/AdamW.git
cd AdamW
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_all.py
```

结果保存在 `output/figures/`。请预留数百 MB 的工作空间。原始验证运行耗时约两分钟，具体时间取决于硬件。

<details>
<summary>Windows 环境配置</summary>

克隆仓库并进入 `AdamW` 目录后，在 PowerShell 中创建并激活环境：

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run_all.py
```

如果使用命令提示符，请改用 `.venv\Scripts\activate.bat` 激活环境。

</details>

## 实验概览

使用 `python run_all.py` 运行全部实验，或通过下表选择单个实验。完整流程生成五幅图片，其中包括附录的异常批次诊断图。

| 实验 | 研究内容 | 运行命令 |
| --- | --- | --- |
| [驻留与逃逸](example/README.txt) | 双势阱转移与矩波动导致的全状态退出 | `python run_all.py --only example` |
| [线性回归](practical/tabular/run_tabular.py) | 常数步长下持续的参数波动，以及递减步长对波动的减小作用 | `python run_all.py --only tabular` |
| [神经网络回归](practical/neural/run_stationary_noise.py) | 矩估计对噪声尾部的敏感性，以及指定异常批次诊断 | `python run_all.py --only neural` |
| [语言模型适配](practical/language_model/run_experiment.py) | 目标函数不变时，由采样方式引起的权重衰减偏差 | `python run_all.py --only language` |

运行器将中间数组、日志，以及记录软件版本、耗时和图片哈希值的报告写入 `output/`。如需更改输出位置，使用 `python run_all.py --output /path/to/results`。

## 可复现性

随机种子与数值设置均记录在脚本中。核心依赖固定为 NumPy 1.26.3、SciPy 1.12.0 和 Matplotlib 3.8.2，运行器使用单个 BLAS 线程。不同平台的浮点结果和图片渲染可能存在差异。

[实验复现指南](docs/REPRODUCING.zh-CN.md)提供完整的输出与源码对应关系、数据来源、可选的 GPT-2 缓存重建步骤，以及原始验证结果。详细实验方案见[示意模拟说明](example/README.txt)和[实际数据实验说明](practical/README.txt)。

仓库初始化与后续更新步骤见 [GitHub 上传指南](docs/GITHUB_UPLOAD.md)。

## 引用

引用本草稿时，可使用以下 BibTeX 条目：

```bibtex
@misc{wang2026residenceescape,
  title         = {Residence and Escape in Stochastic {AdamW}},
  author        = {Wang, Bangjie and Ning, Ning},
  year          = {2026},
  eprint        = {2612.09576},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.09576}
}
```
