"""Reproduce an illustrative stochastic AdamW trajectory from Example 1.

This path was selected after exploring 24 parameter/seed combinations.
It is a qualitative illustration, not an estimate of a typical escape time.
"""
from pathlib import Path
import json
import math

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq


def grad_mean(x):
    return math.tanh(x) * math.tanh(x - 1.0) * math.tanh(x - 3.0)


def objective(x):
    return quad(grad_mean, 0.0, float(x), epsabs=1e-12, epsrel=1e-12)[0]


def simulate(eta=0.04, weight_decay=0.01, seed=3, accumulated_horizon=2000.0):
    n_updates = int(round(accumulated_horizon / eta))
    uniforms = np.random.default_rng(seed).random(n_updates)
    x = np.zeros(n_updates + 1)
    m = np.zeros(n_updates + 1)
    v = np.full(n_updates + 1, 4.0)
    v[0] = np.nan  # Corrected discrete second moment is undefined before step 1.
    gradients = np.full(n_updates + 1, np.nan)
    corrected_weight = 0.0
    m_uncorrected = 0.0
    for k, u in enumerate(uniforms, 1):
        probability_plus = (2.0 + grad_mean(x[k - 1])) / 4.0
        g = 2.0 if u < probability_plus else -2.0
        gradients[k] = g
        m_uncorrected = (1.0 - eta) * m_uncorrected + eta * g
        corrected_weight = (1.0 - eta) * corrected_weight + eta
        m[k] = m_uncorrected / corrected_weight
        # g**2 == 4, so the bias-corrected second moment is exactly 4.
        x[k] = (1.0 - weight_decay * eta) * x[k - 1] - eta * m[k] / 3.0
    return eta * np.arange(n_updates + 1), x, m, v, gradients


if __name__ == "__main__":
    output = Path(__file__).resolve().parent
    t, x, m, v, g = simulate()
    hit_candidates = np.flatnonzero(x > 2.0)
    hit_index = next(int(k) for k in hit_candidates if objective(x[k]) < 0.0)
    saddle_index = int(np.flatnonzero(x > 1.0)[0])
    grid = np.linspace(-1.25, 4.25, 1101)
    F_grid = np.array([objective(z) for z in grid])
    stationary = np.array([0.0, 1.0, 3.0])
    decay_equilibria = np.array([
        brentq(lambda z: grad_mean(z) + 0.03*z, -0.3, 0.3),
        brentq(lambda z: grad_mean(z) + 0.03*z, 0.7, 1.4),
        brentq(lambda z: grad_mean(z) + 0.03*z, 2.5, 3.4),
    ])
    np.savez_compressed(output / "well_trajectory.npz", t=t, x=x, m=m, v=v,
                        gradients=g, landscape_x=grid, landscape_F=F_grid,
                        critical_points=stationary, decay_equilibria=decay_equilibria)
    # A compact view for inspection; the NPZ retains every update.
    stride = 10
    np.savetxt(output / "well_trajectory_plot.csv",
               np.column_stack((t[::stride], x[::stride], m[::stride])),
               delimiter=",", header="accumulated_time,x,corrected_first_moment",
               comments="")
    metadata = {
        "source": "main_2.pdf, Example 1, pages 11-12 and Appendix H",
        "eta": 0.04,
        "lambda": 0.01,
        "a": 1.0,
        "b": 1.0,
        "epsilon": 1.0,
        "alpha": 0.96,
        "beta": 0.96,
        "initial_x": 0.0,
        "initial_uncorrected_m": 0.0,
        "initial_uncorrected_v": 0.0,
        "seed": 3,
        "rng": "numpy.random.default_rng (PCG64), NumPy 2.3.5",
        "updates": len(t)-1,
        "accumulated_horizon": float(t[-1]),
        "sampling": "u iid uniform [0,1); g=+2 if u < (2+F'(x))/4, else g=-2",
        "selection": {
            "selected_for": "Long near-origin residence followed by a visible lower-loss entry",
            "explored_paths": 24,
            "exploration": [
                {"eta": 0.1, "lambda": 0.01, "seeds": list(range(12)), "max_updates": 100000},
                {"eta": 0.04, "lambda": 0.01, "seeds": list(range(4)), "max_updates": 300000},
                {"eta": 0.06, "lambda": 0.01, "seeds": list(range(4)), "max_updates": 300000},
                {"eta": 0.08, "lambda": 0.01, "seeds": list(range(4)), "max_updates": 300000}
            ],
            "disclosure": "Illustrative selected path; not a representative-path or mean-hitting-time estimate. No gradients were forced or edited."
        },
        "first_x_greater_than_1": {"index": saddle_index, "time": float(t[saddle_index])},
        "first_target_hit": {"definition": "x>2 and F(x)<0", "index": hit_index,
                             "time": float(t[hit_index]), "x": float(x[hit_index]),
                             "F": objective(x[hit_index])},
        "F_1": objective(1),
        "F_2": objective(2),
        "F_3": objective(3),
        "positive_F_root": brentq(objective, 1.01, 3.0),
        "weight_decay_equilibria": decay_equilibria.tolist(),
        "plotting_note": "Potential critical point x=3 is distinct from AdamW's shifted right equilibrium."
    }
    (output / "well_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))
