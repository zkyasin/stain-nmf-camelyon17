"""Step 8b. How robust are the tumour-detection results, and where do the errors come from?

1. Agreement between classifiers: for each correction, in how many of the 25 pairs
   (test hospital, classifier) does it beat "no correction", by AUC and by accuracy?
2. Spread between classifiers: lowest and highest accuracy of the five classifiers.
3. Spread between random folds: mean accuracy of each random fold.
4. Error analysis of the worst case found in step 8 (Phikon, no correction, hospital 4):
   sensitivity, specificity, and accuracy slide by slide.
5. Uncertainty from the small number of hospitals: spread of the accuracy over the five
   test hospitals, and in how many hospitals each correction beats no correction.
   With only five hospitals, no two-sided test can be significant at the 5% level (a sign
   test needs at least six), so we report these counts instead of p-values.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import recall_score

from s08_tumour_detection import standardise_per_hospital
from s09_prevalence import model


def main():
    results = pd.read_csv("../results/tables/tumour_detection_all.csv")
    unseen = results[results.protocol == "unseen hospital"]

    print("1. Pairs (hospital, classifier) where the correction beats no correction:")
    key = ["representation", "test set", "classifier"]
    base = unseen[unseen.condition == "raw"].set_index(key)
    rows = []
    for (rep, condition), group in unseen[unseen.condition != "raw"].groupby(["representation", "condition"]):
        g = group.set_index(key)
        b = base.loc[g.index]
        rows.append({"representation": rep, "condition": condition,
                     "AUC better (of 25)": int((g.AUC > b.AUC).sum()),
                     "accuracy better (of 25)": int((g.accuracy > b.accuracy).sum())})
    agreement = pd.DataFrame(rows)
    agreement.to_csv("../results/tables/tumour_agreement.csv", index=False)
    print(agreement.to_string(index=False))

    print("\n2. Accuracy on unseen hospitals: lowest and highest classifier")
    per_clf = unseen.groupby(["representation", "condition", "classifier"]).accuracy.mean()
    spread = per_clf.groupby(["representation", "condition"]).agg(["min", "max"]).round(3)
    print(spread.to_string())

    print("\n3. Random folds: mean accuracy of each fold (no correction)")
    random = results[(results.protocol == "random") & (results.condition == "raw")]
    print(random.groupby(["representation", "test set"]).accuracy.mean().unstack().round(3).to_string())

    print("\n4. Phikon on hospital 4 (logistic regression, trained on the other hospitals)")
    meta = np.load("../data/sample.npz")
    y, hospital, slide = meta["label"], meta["hospital"], meta["slide"]
    X = np.load("../data/features_raw.npz")["phikon"]
    train, test = hospital != 4, hospital == 4
    for name, feats in [("no correction", X), ("per-hospital std", standardise_per_hospital(X, hospital))]:
        clf = model(feats.shape[1]).fit(feats[train], y[train])
        pred = clf.predict(feats[test])
        print(f"  {name}: sensitivity {recall_score(y[test], pred):.3f}, "
              f"specificity {recall_score(y[test], pred, pos_label=0):.3f}")
        if name == "no correction":
            per_slide = pd.DataFrame({"slide": slide[test], "tumour": y[test],
                                      "correct": pred == y[test]})
            table = per_slide.groupby("slide").agg(patches=("correct", "size"),
                                                   tumour_patches=("tumour", "sum"),
                                                   accuracy=("correct", "mean")).round(3)
            print(table.to_string())

    print("\n5. Hospital by hospital (accuracy, mean over the five classifiers)")
    per_h = unseen.groupby(["representation", "condition", "test set"]).accuracy.mean()
    rows = []
    for (rep, condition), values in per_h.groupby(level=[0, 1]):
        base_values = per_h.loc[(rep, "raw")].to_numpy()
        diff = values.to_numpy() - base_values
        rows.append({"representation": rep, "condition": condition,
                     "mean": values.mean(), "sd over hospitals": values.std(ddof=1),
                     "hospitals better than raw": int((diff > 0).sum()) if condition != "raw" else np.nan,
                     "mean gain vs raw": diff.mean() if condition != "raw" else np.nan})
    paired = pd.DataFrame(rows).round(3)
    paired.to_csv("../results/tables/tumour_per_hospital_paired.csv", index=False)
    print(paired.to_string(index=False))


if __name__ == "__main__":
    main()
