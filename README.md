[**English**](README.md) | [简体中文](README.zh-CN.md)

# Residence and Escape in Stochastic AdamW

Reproducible code for the paper **[Residence and Escape in Stochastic AdamW](https://arxiv.org/abs/2612.09576)** by **Bangjie Wang and Ning Ning**.

How does stochastic sampling shape AdamW's long-run behavior? Our experiments explore residence near equilibria, escape, persistent parameter fluctuations, and sampling-dependent bias under weight decay.

[Research highlights](#research-highlights) · [Quick start](#quick-start) · [Experiments](#experiments) · [Reproducibility](#reproducibility) · [Citation](#citation)

## Research highlights

### Residence and escape

A trajectory can remain near an equilibrium for a long time before entering a lower-loss well. Separately, a large fluctuation in the second-moment estimate can end full-state residence even while the parameters remain close to equilibrium.

![Left: prolonged residence followed by entry into a lower-loss well. Right: a second-moment fluctuation ends full-state residence while position stays near zero.](docs/figures/AdamW_example.png)

The two panels illustrate these distinct mechanisms. The reproduction uses the recorded simulations and event selection with a new layout; see the [illustration protocol](example/README.txt).

### Sampling changes the equilibrium

In frozen GPT-2 medium, we adapt 16 output-logit offsets using two sampling laws. Importance correction preserves the expected objective and gradient, yet different gradient second moments shift the AdamW equilibrium when weight decay is present.

![Predicted and observed equilibrium shifts under uniform and hard-token sampling in frozen GPT-2 medium.](docs/figures/adamw_language_model_sampling_bias.png)

Dashed lines show equilibrium predictions; points summarize stochastic optimizer runs. The two samplers approach different equilibria despite sharing the same expected objective.

## Quick start

Use **Python 3.12**. The default run works on a CPU and runs offline after dependency installation; the required data and frozen-model prediction cache are included.

```bash
git clone https://github.com/patning/AdamW.git
cd AdamW
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_all.py
```

Results appear in `output/figures/`. Allow several hundred MB of working space. The original validation run took approximately two minutes; runtime depends on hardware.

<details>
<summary>Windows setup</summary>

After cloning the repository and entering `AdamW`, create and activate the environment in PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run_all.py
```

In Command Prompt, use `.venv\Scripts\activate.bat` to activate the environment.

</details>

## Experiments

Run everything with `python run_all.py`, or select an experiment below. The full run generates five figures, including the appendix outlier diagnostic.

| Experiment | What it examines | Run |
| --- | --- | --- |
| [Residence and escape](example/README.txt) | Two-well transitions and exits through moment fluctuations | `python run_all.py --only example` |
| [Linear regression](practical/tabular/run_tabular.py) | Persistent parameter fluctuations under constant steps; reduced fluctuations with decreasing steps | `python run_all.py --only tabular` |
| [Neural regression](practical/neural/run_stationary_noise.py) | Moment sensitivity to noise tails, plus a prescribed-outlier diagnostic | `python run_all.py --only neural` |
| [Language-model adaptation](practical/language_model/run_experiment.py) | Sampling-dependent weight-decay bias with an unchanged objective | `python run_all.py --only language` |

The runner writes working arrays and logs under `output/`, together with a report of versions, timings, and figure hashes. To change the destination, use `python run_all.py --output /path/to/results`.

## Reproducibility

Seeds and numerical settings are specified in the scripts. Core dependencies are pinned to NumPy 1.26.3, SciPy 1.12.0, and Matplotlib 3.8.2. The runner uses one BLAS thread. Floating-point results and figure rendering can vary across platforms.

The [reproduction guide](docs/REPRODUCING.md) provides the complete output-to-code mapping, data sources, optional GPT-2 cache regeneration, and original validation results. Detailed protocols are available for the [illustrative simulations](example/README.txt) and [data-based experiments](practical/README.txt).

For repository setup and later updates, see the [GitHub upload guide](docs/GITHUB_UPLOAD.md).

## Citation

To cite this draft, use the following BibTeX entry:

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
