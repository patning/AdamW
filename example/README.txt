FIGURE 1: AdamW_example.png

Run from this directory using the Python environment described in the root README:
  python data/well/simulate_well.py
  python data/moment/simulate_moment.py
  python make_figure.py

Outputs: AdamW_example.png and a vector AdamW_example.pdf. Both simulator files
are unmodified copies of the original sources. They regenerate all plotted
arrays and metadata locally; no generated results are shipped in this folder.

The original supplied two-panel PNG had no layout source in the workspace.
make_figure.py is a new two-panel rendering of the same numerical simulations,
using plotting code adapted from the original three-panel composite. It is not
claimed to reproduce the original PNG pixel for pixel. The manuscript figure
itself is unchanged.

Left: two-well objective; a=b=epsilon=1, eta=.04, lambda=.01, seed=3,
50,000 updates. Expected first hit of x>2 and F(x)<0: update 39,802,
t=1592.08. This selected trajectory came from 24 examined parameter/seed
combinations; the simulation's metadata records that selection history.

Right: quadratic loss and the paper's finite-moment noise law; p=1.5,
a=b=epsilon=1, eta=.01, lambda=.02, seed=20261128, 200,000 updates.
The display selects the largest upward second-moment increment after t=20:
expected update 28,750, t=287.50. The interval displayed is [-5,9] relative
to this event; full-state and position deviations use the same radius r=2.
No injected shocks are used. Both panels use exact bias correction and
NumPy's default_rng (PCG64). They illustrate selected realizations, not
estimates of an asymptotic residence/hitting-time rate.

Original simulator environment: NumPy 2.3.5 and SciPy 1.17.0. The rendering
uses Matplotlib 3.10.8 in the original composite; minor typography differences
may occur across Matplotlib versions.
