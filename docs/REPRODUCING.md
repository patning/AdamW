[**English**](REPRODUCING.md) | [简体中文](REPRODUCING.zh-CN.md) · [Back to README](../README.md)

# Reproducing the experiments

The repository regenerates four main-text figures and the appendix's prescribed-outlier diagnostic. Follow the [quick start](../README.md#quick-start) to install the pinned dependencies, then run commands from the repository root.

Allow several hundred MB of working space. The original validation run took approximately two minutes; runtime depends on hardware.

## Windows setup

After cloning the repository and entering `AdamW`, run in PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run_all.py
```

In Command Prompt, activate the environment with `.venv\Scripts\activate.bat`.

## Running and locating results

```bash
python run_all.py
python run_all.py --only example
python run_all.py --only tabular
python run_all.py --only neural
python run_all.py --only language
python run_all.py --output /path/to/results
```

The default run generates all five figures. The `neural` selection generates both the stationary-noise and outlier diagnostics. Keep the default seeds and horizons to reproduce the reported experiments.

The runner copies experiment sources into `output/work/` before executing them. Final figures are saved to `output/figures/`, individual logs to `output/logs/`, and versions, timings, and figure hashes to `output/run_report_<selection>.json`. The original source directories remain unchanged. A custom output directory must be outside `example/` and `practical/`.

The README displays selected manuscript previews from `docs/figures/`. The reproduction scripts write their results under `output/` and do not replace those previews. For the two-well and moment illustration, the original PNG's layout source was unavailable: the code regenerates the same numerical simulations and event selection using a new two-panel layout. See the [illustration protocol](../example/README.txt) for details.

## Figure-to-code mapping

All output filenames below are relative to `output/figures/`.

| Figure | Output | Experiment sources |
| --- | --- | --- |
| Main-text Figure 1 | `AdamW_example.png` | [Well simulation](../example/data/well/simulate_well.py), [moment simulation](../example/data/moment/simulate_moment.py), [renderer](../example/make_figure.py) |
| Main-text Figure 2 | `adamw_tabular_schedule.pdf` | [Tabular experiment](../practical/tabular/run_tabular.py), [paper renderer](../practical/paper_figures/make_paper_figures.py) |
| Main-text Figure 3 | `adamw_neural_stationary_noise.pdf` | [Initial training states](../practical/neural/run_neural.py), [noise experiment](../practical/neural/run_stationary_noise.py), [paper renderer](../practical/paper_figures/make_paper_figures.py) |
| Main-text Figure 4 | `adamw_language_model_sampling_bias.pdf` | [Language-model experiment](../practical/language_model/run_experiment.py), [paper renderer](../practical/paper_figures/make_paper_figures.py) |
| Appendix outlier diagnostic | `adamw_neural_outlier_response.pdf` | [Neural experiment](../practical/neural/run_neural.py) |

The older appendix plots `double_well_selection.pdf` and `double_well_residence.pdf` are outside this package's scope.

## Data and optional cache regeneration

- [Red-wine quality data](../practical/data/winequality-red.csv): 1,599 observations from the [UCI Wine Quality dataset](https://archive.ics.uci.edu/dataset/186/wine+quality).
- [Frozen-model predictions](../practical/language_model/cached_predictions.npz): GPT-2 medium predictions for 4,096 training and 1,024 validation targets. These are fixed inputs; the optimizer trajectories are regenerated on every run.
- WikiText-2 text snapshots in [practical/data/](../practical/data/) are used only for rebuilding the prediction cache. Their source is [Salesforce/WikiText](https://huggingface.co/datasets/Salesforce/wikitext).
- [Cache metadata](../practical/language_model/cache_metadata.json) records the checkpoint revision, token-selection rule, source-data hashes, and inference environment.

To optionally rebuild the prediction cache from the repository root:

```bash
python -m pip install -r requirements-cache.txt
python practical/language_model/cache_predictions.py
```

This additional step installs PyTorch 2.5.1 and Transformers 4.47.1, downloads the tokenizer and checkpoint if needed, and replaces the bundled cache and its metadata. It uses CPU float32 inference with GPT-2 medium revision `6dcaa7a952f72f9298047fd5137cd6e4f05f41da` and needs additional memory. For an existing local copy of that checkpoint:

```bash
python practical/language_model/cache_predictions.py --model /path/to/checkpoint --local-files-only
```

See the [practical experiment protocols](../practical/README.txt) for details.

## Reproducibility notes

Seeds and numerical settings are recorded in the scripts. The runner sets one BLAS thread and records library versions. PDF timestamps, font rendering, and floating-point results may vary across platforms.

The original package validation used Python 3.12.0 and the pinned core dependencies. All saved numerical arrays for the tabular, neural, and language-model optimizer experiments matched the original arrays exactly. Figure 1's arrays agreed within `1.8e-15`, with identical event indices. The optional cache was also regenerated from the local pinned checkpoint and matched the original prediction arrays exactly. These are recorded results from the original validation, rather than guarantees for every platform. The [Figure 1 protocol](../example/README.txt) records the different library versions used for its original simulations.
