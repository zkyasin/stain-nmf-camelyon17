"""Step 7. How much of each representation is "hospital" rather than "tumour"?

Three measurements, before and after stain normalisation:
  1. Hospital classifier: an LDA predicts the hospital (5 classes, chance = 20%).
     Folds are grouped by patient: the classifier never sees the test patients (nor
     their slides), so it must recognise the hospital, not the slide.
  2. Clustering: k-means and a Gaussian mixture with 5 clusters, without labels.
     We compare the clusters with the hospitals and with the tumour labels using the
     normalised mutual information (NMI: 0 = unrelated, 1 = identical).
  3. A t-SNE map of the patches coloured by hospital (figure).
  4. A hypothesis check: after normalisation, is the remaining hospital signature in the
     image sharpness (scanner, focus) rather than in the colour?

High-dimensional features (2048 and 768 numbers for 12,000 patches) are first
standardised and reduced with PCA to 50 dimensions, which keeps the LDA covariance and
the Gaussian mixture well estimated (Sessions 2 and 9). For the classifier, scaling and
PCA are fitted inside each training fold, so the test slides are never used to fit them.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.manifold import TSNE
from sklearn.metrics import normalized_mutual_info_score as nmi
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

VERSIONS = {"raw": "raw", "nmf": "normalised (our NMF)", "macenko": "normalised (Macenko)"}
REPRESENTATIONS = {"colour": "colour features", "resnet": "ResNet-50 (ImageNet)",
                   "phikon": "Phikon (pathology)"}


def reducer(n_features, n_components=50):
    """Standardise, then PCA (only for the high-dimensional representations)."""
    steps = [StandardScaler()]
    if n_features > n_components:
        steps.append(PCA(n_components=n_components, random_state=0))
    return make_pipeline(*steps)


def main():
    meta = np.load("../data/sample.npz")
    hospital, label, slide = meta["hospital"], meta["label"], meta["slide"]
    patient = meta["patient"]
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)

    rows, embeddings = [], {}
    for version in VERSIONS:
        feats = np.load(f"../data/features_{version}.npz")
        for rep in REPRESENTATIONS:
            lda = make_pipeline(reducer(feats[rep].shape[1]), LinearDiscriminantAnalysis())
            acc = cross_val_score(lda, feats[rep], hospital, groups=patient, cv=folds).mean()
            X = reducer(feats[rep].shape[1]).fit_transform(feats[rep])  # for clustering
            km = KMeans(n_clusters=5, n_init=10, random_state=0).fit_predict(X)
            gm = GaussianMixture(n_components=5, covariance_type="diag",
                                 random_state=0).fit(X).predict(X)
            rows.append({
                "images": version, "representation": rep,
                "hospital accuracy (LDA)": acc,
                "NMI k-means vs hospital": nmi(hospital, km),
                "NMI k-means vs tumour": nmi(label, km),
                "NMI GMM vs hospital": nmi(hospital, gm),
                "NMI GMM vs tumour": nmi(label, gm),
            })
            if version in ("raw", "nmf"):
                embeddings[(version, rep)] = X
            print(rows[-1])
    table = pd.DataFrame(rows).round(3)
    table.to_csv("../results/tables/hospital_signature.csv", index=False)
    print(table.to_string(index=False))

    # Hypothesis check. The colour features hold 12 colour statistics and 2 sharpness
    # statistics (mean and spread of the gradient magnitude). If sharpness carried the
    # hospital signature, an LDA on these 2 features alone would beat chance (20%).
    for version in ["raw", "nmf"]:
        feats = np.load(f"../data/features_{version}.npz")["colour"]
        for name, cols in [("sharpness only", slice(12, 14)), ("colour only", slice(0, 12))]:
            acc = cross_val_score(LinearDiscriminantAnalysis(), feats[:, cols], hospital,
                                  groups=patient, cv=folds).mean()
            print(f"hospital accuracy from {name} ({version} images): {acc:.3f}")

    # t-SNE maps on a random subset (t-SNE is slow and crowded with 12,000 points).
    rng = np.random.default_rng(0)
    subset = rng.choice(len(hospital), 3000, replace=False)
    fig, axes = plt.subplots(2, 3, figsize=(8, 5.2))
    colours = np.array(plt.cm.tab10.colors)[:5]
    for r, version in enumerate(["raw", "nmf"]):
        for c, rep in enumerate(REPRESENTATIONS):
            Y = TSNE(perplexity=30, random_state=0).fit_transform(embeddings[(version, rep)][subset])
            ax = axes[r, c]
            ax.scatter(Y[:, 0], Y[:, 1], s=2, c=colours[hospital[subset]])
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(REPRESENTATIONS[rep], fontsize=9)
            if c == 0:
                ax.set_ylabel(VERSIONS[version], fontsize=9)
    for h in range(5):
        axes[0, 0].scatter([], [], s=12, color=colours[h], label=f"hospital {h}")
    axes[0, 0].legend(fontsize=6, frameon=False, loc="lower left")
    fig.tight_layout(pad=0.4)
    fig.savefig("../results/figures/tsne_hospitals.png", dpi=200)

    # Compact version for the report: Phikon only, raw vs normalised.
    # Drawn at the width of one report column (3.4 inches) so that the text prints at 7-8 pt.
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.0))
    for ax, version in zip(axes, ["raw", "nmf"]):
        Y = TSNE(perplexity=30, random_state=0).fit_transform(embeddings[(version, "phikon")][subset])
        ax.scatter(Y[:, 0], Y[:, 1], s=0.5, c=colours[hospital[subset]])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("raw" if version == "raw" else "normalised (our NMF)", fontsize=8)
    for h in range(5):
        axes[0].scatter([], [], s=12, color=colours[h], label=f"hosp. {h}")
    axes[0].legend(fontsize=6.5, frameon=False, loc="lower left", handletextpad=0.1,
                   borderpad=0.1, labelspacing=0.2)
    fig.tight_layout(pad=0.2)
    fig.savefig("../results/figures/tsne_phikon.png", dpi=250)


if __name__ == "__main__":
    main()
