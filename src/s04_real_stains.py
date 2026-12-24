"""Step 4. Stain colours on real slides: which estimator can we trust?

On real data we do not know the true stain colours, so we use criteria we can measure:
  - border: share of slides where a stain colour has a zero coordinate. Such a colour
    absorbs no light at all in one channel, which is physically implausible for H&E;
  - split-half: angle between fits on two random halves of the patches of a slide
    (a reliable estimator gives the same colours on both halves);
  - restarts (NMF only): angle between fits from different random starts. A large value
    means the problem has several equally good solutions (not identifiable, Session 5);
  - textbook: angle to the textbook H&E colours (plausibility only: real stains vary);
  - within / between: mean angle between slides of the same / of different hospitals.

We estimate one stain matrix per slide, not per patch: a 96 x 96 patch may contain almost
no eosin or no nucleus, while a slide is stained in one batch.

Estimators compared:
  - Macenko (PCA), the classical method;
  - Frobenius NMF, no penalty;
  - weighted sparse NMF with three penalties: 0.1 (best in our simulation at low light),
    0.03 and 0.01;
  - weighted sparse NMF of rank 3 (a third component for what is neither H nor E);
  - weighted NMF without penalty, started from Macenko's colours;
  - weighted sparse NMF (l1 = 0.01) started from Macenko's colours.
What we learn (see the report): strong penalties give border solutions (wrong model for
real tissue), weak penalties with a random start depend on the start (not identifiable).
Starting from Macenko makes the result deterministic; the small penalty and the photon
weights then refine it. This last estimator is the one we use for normalisation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from nmf import RUIFROK, angle_deg, macenko, nmf, order_stains, poisson_weights, tissue_pixels

MAX_PIXELS = 20000
ESTIMATORS = ["Macenko (PCA)", "Frobenius NMF",
              "Weighted sparse NMF, l1 = 0.1", "Weighted sparse NMF, l1 = 0.03",
              "Weighted sparse NMF, l1 = 0.01", "Weighted sparse NMF, rank 3",
              "Weighted NMF from Macenko", "Weighted sparse NMF, l1 = 0.01, from Macenko"]
CHOSEN = "Weighted sparse NMF, l1 = 0.01, from Macenko"


def pick_h_and_e(W):
    """For a rank-3 fit: H = column closest to textbook H, E = closest remaining to E."""
    h = np.argmin([angle_deg(W[:, k], RUIFROK[:, 0]) for k in range(W.shape[1])])
    rest = [k for k in range(W.shape[1]) if k != h]
    e = rest[np.argmin([angle_deg(W[:, k], RUIFROK[:, 1]) for k in rest])]
    return W[:, [h, e]]


def estimate(V, name, seed=0):
    """Stain matrix (3 x 2, haematoxylin first) of one set of OD pixels."""
    if name == "Macenko (PCA)":
        return macenko(V)
    M = poisson_weights(V)
    if name == "Frobenius NMF":
        W, _, _ = nmf(V, loss="frobenius", n_iter=400, seed=seed)
    elif name == "Weighted sparse NMF, rank 3":
        W, _, _ = nmf(V, rank=3, loss="weighted", weights=M, l1_h=0.1, n_iter=400, seed=seed)
        return pick_h_and_e(W)
    elif name == "Weighted NMF from Macenko":
        W, _, _ = nmf(V, loss="weighted", weights=M, n_iter=400, W_init=macenko(V))
    elif name == "Weighted sparse NMF, l1 = 0.01, from Macenko":
        W, _, _ = nmf(V, loss="weighted", weights=M, l1_h=0.01, n_iter=400, W_init=macenko(V))
    else:  # "Weighted sparse NMF, l1 = ..."
        l1 = float(name.split("=")[1].split(",")[0])
        W, _, _ = nmf(V, loss="weighted", weights=M, l1_h=l1, n_iter=400, seed=seed)
    return order_stains(W)


def mean_angle(A, B):
    """Mean of the angle between the two H colours and between the two E colours."""
    return (angle_deg(A[:, 0], B[:, 0]) + angle_deg(A[:, 1], B[:, 1])) / 2


def pixels(images, rng):
    """Tissue pixels of a set of patches, subsampled to keep the fits fast."""
    V = tissue_pixels(images)
    return V[:, rng.choice(V.shape[1], min(MAX_PIXELS, V.shape[1]), replace=False)]


def main():
    data = np.load("../data/sample.npz")
    images, hospital, slide = data["images"], data["hospital"], data["slide"]
    slide_ids = np.unique(slide)
    slide_hospital = np.array([hospital[slide == s][0] for s in slide_ids])
    n = len(slide_ids)

    rows, all_W = [], {}
    for name in ESTIMATORS:
        rng = np.random.default_rng(0)
        Ws, split, restart = [], [], []
        for s in slide_ids:
            idx = rng.permutation(np.flatnonzero(slide == s))
            V = pixels(images[idx], rng)
            W = estimate(V, name)
            Ws.append(W)
            half_a = estimate(pixels(images[idx[: len(idx) // 2]], rng), name)
            half_b = estimate(pixels(images[idx[len(idx) // 2:]], rng), name)
            split.append(mean_angle(half_a, half_b))
            if "Macenko" not in name:  # estimators with a random start
                restart.append(max(mean_angle(W, estimate(V, name, seed=k)) for k in (1, 2)))
        same = [mean_angle(Ws[i], Ws[j]) for i in range(n) for j in range(i + 1, n)
                if slide_hospital[i] == slide_hospital[j]]
        diff = [mean_angle(Ws[i], Ws[j]) for i in range(n) for j in range(i + 1, n)
                if slide_hospital[i] != slide_hospital[j]]
        rows.append({
            "estimator": name,
            "border slides (%)": 100 * np.mean([W.min() < 0.02 for W in Ws]),
            # which stain sits on the border: haematoxylin (column 0) or eosin (column 1)
            "border H (slides)": sum(W[:, 0].min() < 0.02 for W in Ws),
            "border E (slides)": sum(W[:, 1].min() < 0.02 for W in Ws),
            "split-half (deg, median)": np.median(split),
            "restarts (deg, median)": np.median(restart) if restart else np.nan,
            "to textbook (deg, median)": np.median([mean_angle(W, RUIFROK) for W in Ws]),
            "within hospital (deg)": np.mean(same),
            "between hospitals (deg)": np.mean(diff),
        })
        all_W[name] = np.stack(Ws)
        print(name, "done", flush=True)

    table = pd.DataFrame(rows).round(2)
    table.to_csv("../results/tables/real_stain_estimators.csv", index=False)
    print(table.to_string(index=False))

    # Stain matrices used by the normalisation step: our choice and Macenko.
    np.savez("../data/stain_matrices.npz", slides=slide_ids,
             W_nmf=all_W[CHOSEN], W_macenko=all_W["Macenko (PCA)"])

    # Figure: stain colours per slide, coloured by hospital, for the penalty chosen on
    # simulated data (left) and for the selected estimator (right). A unit OD vector is
    # shown by its share of red and of green absorption (blue = the rest).
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6), sharex=True, sharey=True)
    colours = plt.cm.tab10.colors
    ref = RUIFROK / RUIFROK.sum(axis=0)
    for ax, name in zip(axes, ["Weighted sparse NMF, l1 = 0.1", CHOSEN]):
        for k, s in enumerate(slide_ids):
            share = all_W[name][k] / all_W[name][k].sum(axis=0)
            c = colours[slide_hospital[k]]
            ax.scatter(share[0, 0], share[1, 0], color=c, marker="o", s=24)
            ax.scatter(share[0, 1], share[1, 1], color=c, marker="^", s=24)
        ax.scatter(ref[0], ref[1], color="black", marker="x", s=50)
        ax.set_xlabel("share of red absorption", fontsize=9)
        ax.tick_params(labelsize=8)
    axes[0].set_title(r"weighted sparse NMF, $\alpha = 0.1$", fontsize=9)
    axes[1].set_title(r"selected ($\alpha = 0.01$, Macenko start)", fontsize=9)
    axes[0].set_ylabel("share of green absorption", fontsize=9)
    for h in range(5):
        axes[1].scatter([], [], color=colours[h], label=f"hospital {h}")
    axes[1].scatter([], [], color="black", marker="x", label="textbook H&E")
    axes[1].scatter([], [], color="grey", marker="o", label="haematoxylin")
    axes[1].scatter([], [], color="grey", marker="^", label="eosin")
    axes[1].legend(fontsize=7.5, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig("../results/figures/stain_colours_per_slide.png", dpi=200)


if __name__ == "__main__":
    main()
