"""Step 9. Do the corrections survive a different share of tumour patches?

Both corrections use the unlabelled patches of the new hospital:
  - per-hospital standardisation centres and scales each feature with the mean and spread
    of the hospital's own patches;
  - stain normalisation estimates the stain colours and the concentration scale of each
    slide from its own patches.
Our sample is balanced (50% tumour patches) in every hospital, which may favour both.
In a real hospital the share of tumour patches varies.

Test: in the "unseen hospital" protocol, keep all normal patches of the test hospital and
remove tumour patches until they make up 50%, 20% or 10% of it. Then recompute everything
that depends on the test patches, on this reduced set only: the standardisation statistics,
and for stain normalisation the stain matrix and scale of each slide (then the features).
We report the balanced accuracy (mean of sensitivity and specificity), which does not
depend on the tumour share, and the AUC, sensitivity and specificity to see what fails.
"""

import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from s04_real_stains import CHOSEN, estimate, pixels
from s05_normalise import normalise, reference_scale
from s06_features import all_features, load_networks
from s08_tumour_detection import standardise_per_hospital

SHARES = [0.5, 0.2, 0.1]
REPRESENTATIONS = ["colour", "resnet", "phikon"]
ESTIMATORS = {"nmf": CHOSEN, "macenko": "Macenko (PCA)"}
CONDITIONS = {"raw": ("raw", False), "raw + std": ("raw", True),
              "nmf": ("nmf", False), "macenko": ("macenko", False)}


def model(n_features):
    """Ridge logistic regression (fixed penalty), after scaling and PCA for deep features."""
    steps = [StandardScaler()]
    if n_features > 50:
        steps.append(PCA(n_components=50, random_state=0))
    return make_pipeline(*steps, LogisticRegression(alpha=10.0, max_iter=2000))


def renormalise(images, slide, estimator, ref_scale, rng):
    """Stain-normalise a set of patches using only these patches (slide by slide)."""
    slide_ids = np.unique(slide)
    matrices = [estimate(pixels(images[slide == s], rng), estimator) for s in slide_ids]
    return normalise(images, slide, slide_ids, matrices, ref_scale)


def main():
    data = np.load("../data/sample.npz")
    images, y, hospital, slide = data["images"], data["label"], data["hospital"], data["slide"]
    features = {v: np.load(f"../data/features_{v}.npz") for v in ["raw", "nmf", "macenko"]}

    # The common concentration level is a constant, computed once on all slides as in step 5.
    stains = np.load("../data/stain_matrices.npz")
    ref_scale = {v: reference_scale(images, slide, stains["slides"], stains[f"W_{v}"])
                 for v in ESTIMATORS}
    networks = load_networks()
    rng = np.random.default_rng(0)

    rows = []
    for share in SHARES:
        for test_h in range(5):
            normal = np.flatnonzero((hospital == test_h) & (y == 0))
            tumour = np.flatnonzero((hospital == test_h) & (y == 1))
            n_tumour = int(round(share / (1 - share) * len(normal)))
            test = np.concatenate([normal, rng.choice(tumour, n_tumour, replace=False)])
            train = np.flatnonzero(hospital != test_h)

            # Features of the test patches, recomputed on the reduced test hospital.
            test_features = {"raw": {r: features["raw"][r][test] for r in REPRESENTATIONS}}
            for version, estimator in ESTIMATORS.items():
                normed = renormalise(images[test], slide[test], estimator, ref_scale[version], rng)
                test_features[version] = all_features(normed, networks)

            for condition, (version, std) in CONDITIONS.items():
                for rep in REPRESENTATIONS:
                    X_train = features[version][rep][train]
                    X_test = test_features[version][rep]
                    if std:  # statistics of the test hospital use only the kept patches
                        X = standardise_per_hospital(np.vstack([X_train, X_test]),
                                                     np.concatenate([hospital[train], hospital[test]]))
                        X_train, X_test = X[:len(train)], X[len(train):]
                    clf = model(X_train.shape[1]).fit(X_train, y[train])
                    pred = clf.predict(X_test)
                    rows.append({
                        "tumour share": share, "test hospital": test_h,
                        "condition": condition, "representation": rep,
                        "balanced accuracy": balanced_accuracy_score(y[test], pred),
                        "AUC": roc_auc_score(y[test], clf.decision_function(X_test)),
                        "sensitivity": recall_score(y[test], pred, pos_label=1),
                        "specificity": recall_score(y[test], pred, pos_label=0),
                    })
            print("share", share, "hospital", test_h, "done", flush=True)

    results = pd.DataFrame(rows)
    results.to_csv("../results/tables/prevalence_check.csv", index=False)
    summary = (results.groupby(["representation", "condition", "tumour share"])
               [["balanced accuracy", "AUC", "sensitivity", "specificity"]].mean().round(3))
    summary.to_csv("../results/tables/prevalence_summary.csv")
    print(summary.unstack("tumour share").to_string())

    plot(summary)


def plot(summary):
    """Balanced accuracy against the tumour share of the test hospital.
    Drawn at the width of one report column so that the text prints at 7-8 pt."""
    labels = {"raw": "no correction", "nmf": "our NMF", "macenko": "Macenko",
              "raw + std": "per-hospital std"}
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.2), sharey=True)
    for ax, rep, title in zip(axes, ["colour", "phikon"], ["colour features", "Phikon"]):
        for condition, text in labels.items():
            values = [summary.loc[(rep, condition, s), "balanced accuracy"] for s in SHARES]
            ax.plot([100 * s for s in SHARES], values, marker="o", markersize=3, label=text)
        ax.set_title(title, fontsize=8)
        ax.set_xticks([10, 20, 50])
        ax.tick_params(labelsize=7)
    fig.supxlabel("tumour share in the test hospital (%)", fontsize=7.5)
    axes[0].set_ylabel("balanced accuracy", fontsize=7.5)
    axes[1].legend(fontsize=6.5, frameon=False, loc="lower right")
    fig.tight_layout(pad=0.2)
    fig.savefig("../results/figures/prevalence.png", dpi=300)


if __name__ == "__main__":
    if "--plot-only" in sys.argv:   # redraw the figure from the saved table
        plot(pd.read_csv("../results/tables/prevalence_summary.csv",
                         index_col=["representation", "condition", "tumour share"]))
    else:
        main()
