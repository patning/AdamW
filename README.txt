REPRODUCIBLE FIGURE CODE FOR main_4.tex

The GitHub-facing documentation is README.md, with expandable English and
Simplified Chinese sections on the same page. Each language features two
selected illustrations and an experiment overview. README.zh-CN.md links to
the combined page for existing bookmarks. Detailed reproduction
guides: docs/REPRODUCING.md and docs/REPRODUCING.zh-CN.md.
Upload instructions: docs/GITHUB_UPLOAD.md.

Scope
-----
This compact package regenerates the five figures listed below. The two older
figures double_well_selection.pdf and double_well_residence.pdf are excluded
at the author's request. Four manuscript figure previews are included in
docs/figures/, with two displayed in the READMEs. No manuscript, prior optimizer
arrays, pilot experiments, pretrained weights, or build logs are distributed here.

Run (Python 3.12)
-----------------
  python3.12 -m venv .venv
  . .venv/bin/activate
  python -m pip install -r requirements.txt
  python run_all.py

On Windows, activate with .venv\Scripts\activate instead.
The run requires no downloads after dependency installation. The small original
wine dataset and the frozen-model probability cache are included as necessary
inputs; all stochastic optimizer runs and plotting are regenerated from code.

The five figures are written to output/figures/ using their manuscript filenames.
Working arrays, metadata, individual logs, and a version/timing/hash report are
written under output/. The source directories remain unchanged. Several hundred
MB of scratch space are needed. To change the destination or run a subset:
  python run_all.py --output /path/to/results
  python run_all.py --only example
  python run_all.py --only tabular
  python run_all.py --only neural
  python run_all.py --only language

Figure-to-code mapping
----------------------
AdamW_example.png
  example/data/well/simulate_well.py
  example/data/moment/simulate_moment.py
  example/make_figure.py
  Recreates the original two simulations with their recorded seeds and event
  selection, and renders them in a new two-panel layout. The supplied PNG's
  exact layout script was unavailable; this is a numerical reproduction,
  not a pixel-identical copy. See example/README.txt.

adamw_tabular_schedule.pdf
  practical/tabular/run_tabular.py
  practical/paper_figures/make_paper_figures.py (tabular)
  24 paired seeds; 60,000 updates for each step-size schedule.

adamw_neural_stationary_noise.pdf
  practical/neural/run_neural.py (generates the common initial training states)
  practical/neural/run_stationary_noise.py
  practical/paper_figures/make_paper_figures.py (neural)
  16 seeds; equal-variance bounded and Student-t label noise.

adamw_language_model_sampling_bias.pdf
  practical/language_model/run_experiment.py
  practical/paper_figures/make_paper_figures.py (language_model)
  16 seeds, two samplers, four decay values, 300,000 updates per condition.

adamw_neural_outlier_response.pdf
  practical/neural/run_neural.py
  16 paired prescribed-outlier, clean, and clipped continuations.

Frozen-model inputs
-------------------
The language-model optimizer experiment uses the included cached predictions
of the fixed GPT-2 medium backbone, not a simulation of a language model.
To regenerate that cache from the recorded WikiText slices, see
practical/README.txt and install requirements-cache.txt. This optional step
requires downloading the pinned pretrained checkpoint (or supplying a local
copy), additional memory, and a separate inference run. The exact cache is included
so ordinary figure reproduction requires neither torch nor transformers.
The cache provenance file records the model revision and source-data hashes.

Reproducibility
---------------
All seeds and numerical settings are specified in the simulation scripts.
The runner uses one BLAS thread and records library versions. The supplied
requirements match the original practical experiments. The original Figure 1
simulations used newer NumPy/SciPy/Matplotlib versions, recorded in
example/README.txt; their numerical reproduction is checked separately.
PDF timestamps and font rendering can vary across systems. Such differences
are distinct from changes in the numerical data or chosen stochastic paths.

Validation of this package
--------------------------
A full isolated run generated all five included figures using Python 3.12.0
and the pinned core dependencies. Every saved numerical array for the tabular,
neural, and language-model optimizer experiments matched the original arrays
exactly. Figure 1's arrays matched within 1.8e-15, with identical event indices.
The optional frozen-model cache was also regenerated from the local pinned
checkpoint and matched the original prediction arrays exactly. The complete
five-figure run took approximately two minutes on the validation machine.
