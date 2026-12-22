[English](README.md) | [**简体中文**](README.zh-CN.md)

# 随机 AdamW 的驻留与逃逸

论文 **[Residence and Escape in Stochastic AdamW](https://arxiv.org/abs/2612.09576)** 的实验复现代码，作者为 **Bangjie Wang 和 Ning Ning**。

## 主要贡献与意义

本文将连续时间动力学对平衡点的预测与随机 AdamW 的长期行为联系起来，分析包含参数和两个矩估计的完整状态，并保留偏差校正。理论考虑学习率上界 $\eta\to0$，记忆因子以与学习率成比例的速率趋近于一；全局平衡点选择结果采用固定且充分小的正权重衰减。

- **定量刻画驻留与收敛。** 在局部梯度具有 $2p$ 阶矩、$1<p\le2$ 的条件下，进入局部渐近稳定平衡点的邻域后，在累积时间 $H\ge1$ 内离开邻域的概率上界为 $C(1+H)\eta^{p-1}$，该结论允许常数步长。在额外的全局假设下，理论还保证从零初始化的矩估计出发进入相应邻域；步长的 $p$ 次幂可求和且有效记忆速率收敛时，可高概率收敛到所选的稳定平衡点。

- **揭示噪声尾部对稳定性的关键影响。** 带重尾噪声的二次损失例子表明，仅凭有限矩假设，一般无法改进驻留时间的幂指数 $p-1$。当局部梯度有界时，退出概率上界改善为 $C(1+H)e^{-c/\eta}$，从而允许进入邻域后的指数级长时间驻留。即使参数仍在附近，罕见的大梯度波动也可能扰动矩状态。

- **说明长期驻留与最终逃逸可以共存。** 双势阱构造表明，在固定的小正步长下，位置几乎必然不收敛，同时最终进入损失更低的势阱。首次进入的平均累积时间随步长倒数呈指数级增长。在该例子中，减小步长既延长了表面上的稳定期，也推迟了后续的损失改善。

- **刻画采样方式对权重衰减偏差的影响。** 平衡点分析揭示了梯度二阶矩如何影响权重衰减引起的位移。回归、小型神经网络及冻结 GPT-2 适配的受控实验展示了持续的参数波动、矩估计对噪声尾部的敏感性，以及期望目标函数和梯度相同的采样方式所对应的不同平衡点。

这些结果说明，评估训练行为时，应同时考察损失、参数和矩估计的波动。损失曲线稳定本身不能证明收敛；学习率调度、噪声尾部和采样方式都会影响 AdamW 在平衡点附近的驻留时间及其最终位置。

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
