[**English**](README.md) | [简体中文](README.zh-CN.md)

# Residence and Escape in Stochastic AdamW

Reproducible experiment code for **Residence and Escape in Stochastic AdamW** by **Bangjie Wang and Ning Ning**.

This repository studies how stochastic sampling affects AdamW's residence near equilibria, escape, parameter fluctuations, and weight-decay bias. It regenerates the four main-text figures and the appendix's prescribed-outlier diagnostic in the manuscript `main_4.tex`.

## Quick start

Clone the repository:

```bash
git clone https://github.com/patning/AdamW.git
cd AdamW
```

Run these commands from the repository root with **Python 3.12**:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_all.py
```

On Windows, create the environment with `py -3.12 -m venv .venv`; activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `.venv\Scripts\activate.bat` in Command Prompt, then run the same installation and reproduction commands.

Core dependencies are pinned to NumPy 1.26.3, SciPy 1.12.0, and Matplotlib 3.8.2. After installation, the default run works offline on a CPU. The required wine data and frozen-model prediction cache are included; a GPU, PyTorch, and model downloads are unnecessary for this run. Allow several hundred MB for intermediate files. The original package validation took approximately two minutes; runtime depends on hardware.

Final figures are written to `output/figures/`. Intermediate arrays, logs, and a report containing versions, timings, and figure hashes are written under `output/`. The runner copies the experiment sources into `output/work/` before execution.

```bash
python run_all.py --only example
python run_all.py --only tabular
python run_all.py --only neural
python run_all.py --only language
python run_all.py --output /path/to/results
```

The `neural` selection generates both neural figures. Keep the default seeds and horizons to reproduce the reported experiments.

## Main-text figures

The images below are bundled previews of the manuscript figures. They display on GitHub without running the experiments. Newly generated results are saved separately under `output/`.

### Figure 1. Prolonged residence, well entry, and full-state exit

![Two-well residence followed by entry into a lower-loss well, and a second-moment fluctuation that ends full-state residence while position stays near zero.](docs/figures/AdamW_example.png)

**Left:** a two-well trajectory remains near its initial equilibrium before entering a lower-loss region at accumulated time 1592.08. **Right:** a large second-moment fluctuation ends full-state residence while the position remains close to zero.

Reproduce with `python run_all.py --only example`. The code regenerates the recorded simulations and event selection in a new two-panel layout. The original PNG's layout source was unavailable, so the output is a numerical reproduction with different typography and layout. See the [Figure 1 protocol](example/README.txt).

### Figure 2. Loss stabilization and parameter fluctuations in regression

![Training loss and RMS distance to the AdamW equilibrium under constant and decreasing step sizes over 24 paired seeds.](docs/figures/adamw_tabular_schedule.png)

Linear regression on the red-wine quality dataset compares constant and decreasing steps over 60,000 updates and 24 paired seeds. Even after loss stabilization, constant steps retain parameter fluctuations. Curves show seed medians, with pointwise interquartile bands; each point summarizes 500 updates.

Reproduce with `python run_all.py --only tabular`.

### Figure 3. Gradient tails and optimizer-moment fluctuations

![Exceedance fractions and per-seed maxima of relative second-moment and parameter changes under bounded and Student-t label noise.](docs/figures/adamw_neural_stationary_noise.png)

A neural regression experiment compares bounded and Student-t label noise with equal mean and variance over 16 paired seeds. Heavier tails produce much larger second-moment fluctuations, while parameter increments change less. The panels show empirical exceedance fractions and each seed's largest relative changes.

Reproduce with `python run_all.py --only neural`.

### Figure 4. Sampling-dependent equilibrium bias with an unchanged objective

![Predicted and observed equilibrium shifts for output-logit offsets in frozen GPT-2 medium under uniform and hard-token sampling.](docs/figures/adamw_language_model_sampling_bias.png)

The experiment adapts 16 output-logit offsets in frozen GPT-2 medium using a fixed WikiText-2 slice. Importance correction preserves the expected objective and gradient across two sampling laws, while their different gradient second moments produce different equilibria under weight decay. Results use 16 seeds, four decay values, and 300,000 updates per condition.

Reproduce with `python run_all.py --only language`.

## Figure-to-code mapping

All output filenames below are relative to `output/figures/`.

| Figure | Output | Experiment sources |
| --- | --- | --- |
| Main-text Figure 1 | `AdamW_example.png` | [Well simulation](example/data/well/simulate_well.py), [moment simulation](example/data/moment/simulate_moment.py), [renderer](example/make_figure.py) |
| Main-text Figure 2 | `adamw_tabular_schedule.pdf` | [Tabular experiment](practical/tabular/run_tabular.py), [paper renderer](practical/paper_figures/make_paper_figures.py) |
| Main-text Figure 3 | `adamw_neural_stationary_noise.pdf` | [Initial training states](practical/neural/run_neural.py), [noise experiment](practical/neural/run_stationary_noise.py), [paper renderer](practical/paper_figures/make_paper_figures.py) |
| Main-text Figure 4 | `adamw_language_model_sampling_bias.pdf` | [Language-model experiment](practical/language_model/run_experiment.py), [paper renderer](practical/paper_figures/make_paper_figures.py) |
| Appendix outlier diagnostic | `adamw_neural_outlier_response.pdf` | [Neural experiment](practical/neural/run_neural.py) |

The older appendix plots `double_well_selection.pdf` and `double_well_residence.pdf` are outside this package's scope.

## Data and optional cache regeneration

- [Red-wine quality data](practical/data/winequality-red.csv): 1,599 observations from the [UCI Wine Quality dataset](https://archive.ics.uci.edu/dataset/186/wine+quality).
- [Frozen-model predictions](practical/language_model/cached_predictions.npz): GPT-2 medium predictions for 4,096 training and 1,024 validation targets. These are fixed inputs; the optimizer trajectories are regenerated on every run.
- WikiText-2 text snapshots in [practical/data/](practical/data/) are used only for rebuilding the prediction cache. Their source is [Salesforce/WikiText](https://huggingface.co/datasets/Salesforce/wikitext).
- [Cache metadata](practical/language_model/cache_metadata.json) records the checkpoint revision, token-selection rule, source-data hashes, and inference environment.

To optionally rebuild the prediction cache from the repository root:

```bash
python -m pip install -r requirements-cache.txt
python practical/language_model/cache_predictions.py
```

This additional step installs PyTorch 2.5.1 and Transformers 4.47.1, downloads the tokenizer and checkpoint if needed, and replaces the bundled cache and its metadata. It uses CPU float32 inference with GPT-2 medium revision `6dcaa7a952f72f9298047fd5137cd6e4f05f41da` and needs additional memory. For an existing local copy of that checkpoint:

```bash
python practical/language_model/cache_predictions.py --model /path/to/checkpoint --local-files-only
```

See the [practical experiment protocols](practical/README.txt) for details.

## Reproducibility notes

Seeds and numerical settings are recorded in the scripts. The runner sets one BLAS thread and records library versions. PDF timestamps, font rendering, and floating-point results may vary across platforms.

The original package validation used Python 3.12.0 and the pinned core dependencies. All saved numerical arrays for the tabular, neural, and language-model optimizer experiments matched the original arrays exactly. Figure 1's arrays agreed within `1.8e-15`, with identical event indices. The optional cache was also regenerated from the local pinned checkpoint and matched the original prediction arrays exactly. These are recorded results from the original validation, rather than guarantees for every platform. The [Figure 1 protocol](example/README.txt) records the different library versions used for its original simulations.

## Uploading to GitHub

Use this directory, `reproducible_code/`, as the repository root so that GitHub displays this README and its language links. Follow the [English / 中文 upload guide](docs/GITHUB_UPLOAD.md) for the initial upload and later updates. The included `.gitignore` excludes virtual environments and generated `output/` files while keeping the required input data and README figures.
