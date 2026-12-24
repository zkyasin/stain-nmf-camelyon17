"""Step 10. Why does stain normalisation not help the deep networks?

Step 8 showed that normalised images give slightly worse deep features (ResNet in particular).
Hypothesis: the target colours are the textbook H&E colours, about 18 degrees away from the
colours of the real slides. Normalised images then look unlike the images these networks
were trained on.

Test: change only the target. For each held-out hospital, the target becomes the mean stain
colours of the slides of the four training hospitals (Macenko's estimates), and the common
concentration level is computed on these slides too. Everything else is unchanged: the same
per-slide stain matrices (Macenko), the same networks and the same five classifiers.
If the hypothesis is right, the drop seen in step 8 should shrink or disappear.
"""

import numpy as np
import pandas as pd

from nmf import RUIFROK, angle_deg
from s05_normalise import normalise, reference_scale
from s06_features import all_features, load_networks
from s08_tumour_detection import classifiers, scores


def main():
    data = np.load("../data/sample.npz")
    images, y, hospital, slide = data["images"], data["label"], data["hospital"], data["slide"]
    stains = np.load("../data/stain_matrices.npz")
    slide_ids, W_all = stains["slides"], stains["W_macenko"]
    slide_hospital = np.array([hospital[slide == s][0] for s in slide_ids])
    networks = load_networks()

    rows = []
    for test_h in range(5):
        train_slides = slide_hospital != test_h
        # Target colours: mean of the training slides' stain colours, rescaled to unit norm.
        target = W_all[train_slides].mean(axis=0)
        target /= np.linalg.norm(target, axis=0)
        print(f"hospital {test_h}: target is {angle_deg(target[:, 0], RUIFROK[:, 0]):.1f} deg "
              f"(H) and {angle_deg(target[:, 1], RUIFROK[:, 1]):.1f} deg (E) from the textbook",
              flush=True)
        ref_scale = reference_scale(images, slide, slide_ids[train_slides], W_all[train_slides])
        normed = normalise(images, slide, slide_ids, W_all, ref_scale, target)
        feats = all_features(normed, networks)

        tr, te = np.flatnonzero(hospital != test_h), np.flatnonzero(hospital == test_h)
        for rep, X in feats.items():
            for clf_name, model in classifiers(X.shape[1]).items():
                auc, acc = scores(model, X[tr], y[tr], X[te], y[te], hospital[tr])
                rows.append({"representation": rep, "test set": f"hospital {test_h}",
                             "classifier": clf_name, "AUC": auc, "accuracy": acc})

    new = pd.DataFrame(rows)
    new["condition"] = "macenko, training colours"
    new.to_csv("../results/tables/target_colours.csv", index=False)

    # Compare with step 8: no correction, and Macenko with the textbook target.
    old = pd.read_csv("../results/tables/tumour_detection_all.csv")
    old = old[(old.protocol == "unseen hospital") & old.condition.isin(["raw", "macenko"])]
    both = pd.concat([old.drop(columns="protocol"), new])
    summary = both.groupby(["representation", "condition"])[["AUC", "accuracy"]].mean().round(3)
    summary.to_csv("../results/tables/target_colours_summary.csv")
    print(summary.to_string())

    # In how many (hospital, classifier) pairs does the new target beat the textbook target?
    key = ["representation", "test set", "classifier"]
    a = new.set_index(key)
    b = old[old.condition == "macenko"].set_index(key).loc[a.index]
    print("pairs where the training-colour target beats the textbook target (of 25):")
    print(pd.DataFrame({"AUC": (a.AUC > b.AUC).groupby(level=0).sum(),
                        "accuracy": (a.accuracy > b.accuracy).groupby(level=0).sum()}).to_string())


if __name__ == "__main__":
    main()
