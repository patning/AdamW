[English](README.md) | [**简体中文**](README.zh-CN.md)

# 随机 AdamW 的驻留与逃逸

论文 **[Residence and Escape in Stochastic AdamW](https://arxiv.org/abs/2612.09576)** 的实验复现代码，作者为 **Bangjie Wang 和 Ning Ning**。

## 研究亮点

### 驻留与逃逸

AdamW 可以在平衡点附近停留很长时间后，才进入损失更低的势阱。即使参数仍接近平衡点，二阶矩的大幅波动也可能终止全状态驻留。

![左图：轨迹长时间驻留后进入损失更低的势阱。右图：二阶矩波动终止全状态驻留，而位置仍接近零。](docs/figures/AdamW_example.png)

### 采样方式改变平衡点

在冻结的 GPT-2 medium 中调整 16 个输出 logit 偏移量，表明采样方式可以在权重衰减下改变 AdamW 的平衡点。重要性校正使期望目标函数与梯度保持一致，而梯度二阶矩发生变化。

![冻结 GPT-2 medium 的输出偏移量在均匀采样与困难词元采样下的预测平衡点位移和实验结果。](docs/figures/adamw_language_model_sampling_bias.png)

## 快速开始

需要 **Python 3.12** 和 CPU。仓库已包含数据与冻结模型预测，安装依赖后实验可离线运行。另见 [Windows 配置](docs/REPRODUCING.zh-CN.md#windows-配置)。

```bash
git clone https://github.com/patning/AdamW.git
cd AdamW
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_all.py
```

图片保存在 `output/figures/`；数组、日志和运行报告保存在 `output/`。

## 实验概览

完整流程生成五幅图片。单个实验的运行命令如下：

| 实验 | 研究内容 | 运行命令 |
| --- | --- | --- |
| [驻留与逃逸](example/README.txt) | 双势阱转移与矩波动导致的全状态退出 | `python run_all.py --only example` |
| [线性回归](practical/tabular/run_tabular.py) | 常数步长下持续的参数波动 | `python run_all.py --only tabular` |
| [神经网络回归](practical/neural/run_stationary_noise.py) | 矩估计对噪声尾部和异常批次的敏感性 | `python run_all.py --only neural` |
| [语言模型适配](practical/language_model/run_experiment.py) | 由采样方式引起的权重衰减偏差 | `python run_all.py --only language` |

## 可复现性

随机种子与数值设置固定在脚本中，依赖版本固定在 [requirements.txt](requirements.txt) 中。图 1 使用原始数值模拟，以新的布局绘图。

输出与源码对应关系、数据来源、可选的缓存重建步骤及验证结果见[实验复现指南](docs/REPRODUCING.zh-CN.md)。

## 引用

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
