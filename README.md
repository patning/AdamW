[**English**](README.md) | [简体中文](README.zh-CN.md)

# Residence and Escape in Stochastic AdamW

Reproducible code for the paper **[Residence and Escape in Stochastic AdamW](https://arxiv.org/abs/2612.09576)** by **Bangjie Wang and Ning Ning**.

## Contributions and significance

The paper connects continuous-time equilibrium predictions to the long-run behavior of stochastic AdamW, tracking parameters and both moment estimates with bias correction. The analysis considers learning rates bounded by $\eta\to0$ and memory factors approaching one proportionally to the learning rate. Global equilibrium selection uses fixed, sufficiently small positive weight decay.

- **Quantitative residence and convergence guarantees.** Under local gradient moments of order $2p$, with $1<p\le2$, the probability of leaving a locally asymptotically stable equilibrium's neighborhood after entry is bounded by $C(1+H)\eta^{p-1}$ over accumulated time $H\ge1$. This permits constant steps. Under additional global assumptions, the analysis establishes entry from zero-initialized moments; summable step powers and convergent memory rates yield high-probability convergence to the selected stable equilibrium.

- **Sharp dependence on noise tails.** A quadratic example with heavy-tailed noise shows that the residence exponent $p-1$ cannot generally be improved under the finite-moment assumptions. With bounded local gradients, the exit bound improves to $C(1+H)e^{-c/\eta}$, permitting exponentially long residence after entry. Rare gradient fluctuations can disrupt the moment state even when the parameters remain nearby.

- **Long residence can precede eventual escape.** A two-well construction exhibits almost-sure position nonconvergence and eventual entry into a lower-loss well at a fixed small positive step size. Its mean accumulated hitting time grows exponentially in the inverse step size. In this example, smaller steps prolong apparent stability while delaying later improvement.

- **Sampling affects weight-decay bias.** The equilibrium analysis shows how gradient second moments influence the displacement caused by weight decay. Controlled experiments in regression, a small neural network, and frozen GPT-2 adaptation illustrate persistent parameter fluctuations, moment sensitivity to noise tails, and different equilibria under samplers with the same expected objective and gradient.

These results motivate examining parameter and moment fluctuations alongside loss. A stable loss trace alone does not establish convergence, and the learning-rate schedule, noise tails, and sampling law each affect how long AdamW stays near an equilibrium and where it settles.

## Research highlights

### Residence and escape

AdamW can remain near an equilibrium for a long time before entering a lower-loss well. Large second-moment fluctuations can also end full-state residence while the parameters stay near equilibrium.

![Left: prolonged residence followed by entry into a lower-loss well. Right: a second-moment fluctuation ends full-state residence while position stays near zero.](docs/figures/AdamW_example.png)

### Sampling changes the equilibrium

Adapting 16 output-logit offsets in frozen GPT-2 medium shows that sampling can shift the AdamW equilibrium under weight decay. Importance correction preserves the expected objective and gradient, while the gradient second moment changes.

![Predicted and observed equilibrium shifts under uniform and hard-token sampling in frozen GPT-2 medium.](docs/figures/adamw_language_model_sampling_bias.png)

## Quick start

Requires **Python 3.12** and a CPU. Data and frozen-model predictions are included; experiments run offline after dependency installation. [Windows setup](docs/REPRODUCING.md#windows-setup).

```bash
git clone https://github.com/patning/AdamW.git
cd AdamW
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_all.py
```

Figures are saved to `output/figures/`; arrays, logs, and run reports to `output/`.

## Experiments

The full run generates five figures. To run an individual experiment:

| Experiment | What it examines | Run |
| --- | --- | --- |
| [Residence and escape](example/README.txt) | Well transitions and exits through moment fluctuations | `python run_all.py --only example` |
| [Linear regression](practical/tabular/run_tabular.py) | Persistent fluctuations with constant steps | `python run_all.py --only tabular` |
| [Neural regression](practical/neural/run_stationary_noise.py) | Moment sensitivity to noise tails and outliers | `python run_all.py --only neural` |
| [Language-model adaptation](practical/language_model/run_experiment.py) | Sampling-dependent weight-decay bias | `python run_all.py --only language` |

## Reproducibility

Seeds and numerical settings are fixed in the scripts; dependencies are pinned in [requirements.txt](requirements.txt). Figure 1 reproduces the original simulations with a new layout.

See the [reproduction guide](docs/REPRODUCING.md) for output mappings, data sources, optional cache regeneration, and validation results.

## Citation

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
