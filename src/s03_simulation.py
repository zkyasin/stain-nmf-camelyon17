"""Step 3. Simulation with known stain colours: which estimator recovers them best?

Why a simulation: on real slides we never know the true stain colours. Here we build
images from known colours (the textbook H&E colours) and add realistic photon noise,
so we can measure the error of each method exactly.

How a pixel is simulated:
  1. Draw stain concentrations h (haematoxylin) and e (eosin). Real tissue has nuclei
     (mostly haematoxylin), stroma and cytoplasm (mostly eosin) and mixed regions.
  2. Expected number of photons in channel c: lambda_c = N * exp(-(W_true @ [h, e])_c),
     where N is the photon budget (how much light reaches the camera).
  3. Observed count: I_c ~ Poisson(lambda_c). Then OD_c = -ln((I_c + 1) / (N + 1)).
  4. Keep only "tissue" pixels (OD > 0.15 in every channel), exactly as on real slides.
     Without this step, noise makes some OD values negative and NMF is no longer defined.

Prediction from Session 5: the loss should follow the noise. In OD space the noise is
approximately Gaussian with variance 1 / lambda (delta method), so the weighted NMF with
weights proportional to the intensity should do best when light is scarce (small N).
KL is designed for counts, but OD values are not counts, so we expect no advantage.

A fair comparison of weighted and unweighted losses needs care: the weights exp(-OD) are
below 1, so the same penalty alpha would act more strongly in the weighted loss. For the
"matched" comparison we rescale the weights to mean 1 and give both losses the same grid
of penalties, then compare each loss at its own best penalty.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from nmf import RUIFROK, angle_deg, macenko, nmf, order_stains, poisson_weights

N_PIXELS = 20000
BUDGETS = [20, 50, 200, 1000, 5000, None]   # photons per pixel; None = no noise
N_SEEDS = 10
GRID = [0.01, 0.03, 0.1, 0.3, 1.0]            # penalty weights alpha

METHODS = {
    "Frobenius NMF": dict(loss="frobenius"),
    "Weighted NMF": dict(loss="weighted"),
    "KL NMF": dict(loss="kl"),
    "Macenko (PCA)": None,
    "Weighted NMF from Macenko": dict(loss="weighted", start="macenko"),
    "Selected: weighted sparse NMF (a = 0.01) from Macenko":
        dict(loss="weighted", l1_h=0.01, start="macenko"),
}
for a in GRID:
    METHODS[f"Sparse NMF (a = {a})"] = dict(loss="frobenius", l1_h=a)
    METHODS[f"Weighted sparse NMF (a = {a})"] = dict(loss="weighted", l1_h=a)
    METHODS[f"Weighted sparse NMF, mean-1 weights (a = {a})"] = dict(loss="mean1", l1_h=a)


def simulate_concentrations(rng, n):
    """Mixture of three tissue types: nuclei, stroma, mixed."""
    kind = rng.choice(3, size=n, p=[0.3, 0.5, 0.2])
    h = np.where(kind == 0, rng.gamma(4, 0.25, n), rng.gamma(1, 0.1, n))
    e = np.where(kind == 1, rng.gamma(4, 0.2, n), rng.gamma(1, 0.1, n))
    mixed = kind == 2
    h[mixed] = rng.gamma(3, 0.2, mixed.sum())
    e[mixed] = rng.gamma(3, 0.2, mixed.sum())
    return np.vstack([h, e])


def simulate_od(rng, budget):
    H_true = simulate_concentrations(rng, N_PIXELS)
    od = RUIFROK @ H_true
    if budget is not None:
        counts = rng.poisson(budget * np.exp(-od))
        od = -np.log((counts + 1.0) / (budget + 1.0))
    return od[:, np.all(od > 0.15, axis=0)]


def fit(V, settings, seed):
    if settings is None:
        return macenko(V)
    settings = dict(settings)
    # Optional start from Macenko's colours instead of random values.
    W_init = macenko(V) if settings.pop("start", None) == "macenko" else None
    weights = None
    if settings["loss"] == "weighted":
        weights = poisson_weights(V)
    elif settings["loss"] == "mean1":
        weights = poisson_weights(V) / poisson_weights(V).mean()
        settings["loss"] = "weighted"
    W, _, _ = nmf(V, weights=weights, n_iter=1000, seed=seed, W_init=W_init, **settings)
    return order_stains(W)


def label(budget):
    return "no noise" if budget is None else budget


def main():
    rows = []
    for budget in BUDGETS:
        for seed in range(N_SEEDS):
            V = simulate_od(np.random.default_rng(seed), budget)
            for name, settings in METHODS.items():
                W = fit(V, settings, seed)
                rows.append({
                    "budget": label(budget), "seed": seed, "method": name,
                    "error_H": angle_deg(W[:, 0], RUIFROK[:, 0]),
                    "error_E": angle_deg(W[:, 1], RUIFROK[:, 1]),
                })
        print("done budget", budget, flush=True)
    results = pd.DataFrame(rows)
    results["error_mean"] = (results.error_H + results.error_E) / 2
    results.to_csv("../results/tables/simulation.csv", index=False)

    columns = [label(b) for b in BUDGETS]
    summary = results.pivot_table(index="method", columns="budget", values="error_mean",
                                  aggfunc="median")[columns]
    summary.round(2).to_csv("../results/tables/simulation_summary.csv")
    print("Median angle error (degrees), mean of the two stains:")
    print(summary.round(2).to_string())

    # Spread over the 10 runs (interquartile range): a large spread means that the answer
    # depends on the random start or on the noise draw.
    iqr = results.groupby(["method", "budget"]).error_mean.quantile([0.25, 0.75]).unstack()
    iqr = (iqr[0.75] - iqr[0.25]).unstack("budget")[columns].round(2)
    iqr.to_csv("../results/tables/simulation_iqr.csv")
    print("Interquartile range over runs (degrees):")
    print(iqr.loc[["Frobenius NMF", "Weighted NMF", "KL NMF", "Macenko (PCA)",
                   "Sparse NMF (a = 0.1)",
                   "Selected: weighted sparse NMF (a = 0.01) from Macenko"]].to_string())

    # Matched comparison: each loss at its own best penalty (same grid, mean-1 weights).
    matched = []
    for b in columns:
        best = {}
        for kind, prefix in [("unweighted", "Sparse NMF"),
                             ("weighted", "Weighted sparse NMF, mean-1 weights")]:
            names = [f"{prefix} (a = {a})" for a in GRID]
            best[kind] = min(names, key=lambda n: summary.loc[n, b])
        runs_u = results[(results.method == best["unweighted"]) & (results.budget == b)]
        runs_w = results[(results.method == best["weighted"]) & (results.budget == b)]
        matched.append({
            "budget": b,
            "best unweighted": best["unweighted"], "error unweighted": summary.loc[best["unweighted"], b],
            "best weighted": best["weighted"], "error weighted": summary.loc[best["weighted"], b],
            "runs where weighted wins": int((runs_w.error_mean.to_numpy()
                                             < runs_u.error_mean.to_numpy()).sum()),
        })
    matched = pd.DataFrame(matched)
    matched.to_csv("../results/tables/simulation_matched.csv", index=False)
    print(matched.round(2).to_string(index=False))

    # Figure: error against the photon budget (the last point is "no noise").
    shown = {
        "Frobenius NMF": "NMF (Frobenius)",
        "Sparse NMF (a = 0.1)": r"sparse NMF, $\alpha = 0.1$",
        "Weighted sparse NMF, mean-1 weights (a = 0.1)": r"weighted sparse NMF, $\alpha = 0.1$",
        "Macenko (PCA)": "Macenko (PCA)",
        "Selected: weighted sparse NMF (a = 0.01) from Macenko":
            r"selected (weighted, $\alpha = 0.01$, from Macenko)",
    }
    xs = [20, 50, 200, 1000, 5000, 20000]
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for name, text in shown.items():
        style = dict(color="black", linewidth=2.2) if text.startswith("selected") else {}
        ax.plot(xs, summary.loc[name, columns].to_numpy(), marker="o", label=text, **style)
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels(["20", "50", "200", "1000", "5000", "no\nnoise"])
    ax.minorticks_off()
    ax.set_xlabel("photons per pixel (less light = more noise)")
    ax.set_ylabel("median angle error (degrees)")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig("../results/figures/simulation.png", dpi=200)


if __name__ == "__main__":
    main()
