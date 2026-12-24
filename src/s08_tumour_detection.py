"""Step 8. Tumour detection in hospitals that were not seen during training.

Two evaluation protocols (Session 8):
  - "random": 5 folds grouped by patient. Train and test come from the same 5 hospitals
    (but never from the same patient). This is the usual way to report a score.
  - "unseen hospital": train on 4 hospitals, test on the 5th, for each hospital in turn.
    This is what happens when a model is deployed in a new hospital.
The gap between the two is the price of the hospital shift.

Five ways to prepare the data:
  - raw:          raw images;
  - nmf:          images normalised with our weighted sparse NMF (pixel level);
  - macenko:      images normalised with Macenko's method (pixel level);
  - raw + std:    raw images, then each feature standardised within each hospital
                  (feature level; uses the unlabelled patches of the test hospital);
  - nmf + std:    both corrections.

Five classifiers from the course: LDA, logistic regression with a ridge penalty, RBF SVM,
random forest, gradient boosting. Scaling and PCA (50 components, deep features only) are
fitted on the training patches only. For logistic regression, the penalty strength is chosen by
cross-validation inside the training data (by hospital in the "unseen hospital" protocol),
never on the test hospital.
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPRESENTATIONS = ["colour", "resnet", "phikon"]
CONDITIONS = {"raw": ("raw", False), "nmf": ("nmf", False), "macenko": ("macenko", False),
              "raw + std": ("raw", True), "nmf + std": ("nmf", True)}


def classifiers(n_features):
    """The five classifiers, each preceded by scaling, and by PCA to 50 dimensions for the
    high-dimensional representations (ResNet-50: 2048, Phikon: 768)."""
    def with_pca(model):
        if n_features <= 50:
            return make_pipeline(StandardScaler(), model)
        return make_pipeline(StandardScaler(), PCA(n_components=50, random_state=0), model)

    # Ridge-penalised logistic regression. alpha is the penalty strength (alpha = 1 / C).
    logistic = GridSearchCV(
        LogisticRegression(max_iter=2000),
        {"alpha": [1000.0, 100.0, 10.0, 1.0]},
        cv=GroupKFold(n_splits=4), scoring="roc_auc",
    )
    return {
        "LDA": with_pca(LinearDiscriminantAnalysis()),
        "Logistic (ridge)": with_pca(logistic),
        "RBF SVM": with_pca(SVC(C=1.0, gamma="scale")),
        "Random forest": with_pca(RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                                         random_state=0)),
        "Gradient boosting": with_pca(HistGradientBoostingClassifier(random_state=0)),
    }


def standardise_per_hospital(X, hospital):
    """Z-score every feature inside each hospital. No label is used."""
    X = X.copy()
    for h in np.unique(hospital):
        rows = hospital == h
        X[rows] = (X[rows] - X[rows].mean(axis=0)) / (X[rows].std(axis=0) + 1e-8)
    return X


def scores(model, X_train, y_train, X_test, y_test, groups):
    """Fit and return (AUC, accuracy). groups is used only by the inner grid search."""
    if "gridsearchcv" in model.named_steps:
        model.fit(X_train, y_train, gridsearchcv__groups=groups)
    else:
        model.fit(X_train, y_train)
    pred = model.predict(X_test)
    if hasattr(model, "decision_function"):
        score = model.decision_function(X_test)
    else:
        score = model.predict_proba(X_test)[:, 1]
    return roc_auc_score(y_test, score), accuracy_score(y_test, pred)


def main():
    meta = np.load("../data/sample.npz")
    y, hospital, patient = meta["label"], meta["hospital"], meta["patient"]
    features = {v: np.load(f"../data/features_{v}.npz") for v in ["raw", "nmf", "macenko"]}

    # The two protocols, as lists of (name of the test set, train rows, test rows).
    random_folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    protocols = {
        "random": [(f"fold {k}", tr, te) for k, (tr, te)
                   in enumerate(random_folds.split(patient, y, groups=patient))],
        "unseen hospital": [(f"hospital {h}", np.flatnonzero(hospital != h),
                             np.flatnonzero(hospital == h)) for h in range(5)],
    }

    rows = []
    for condition, (version, per_hospital_std) in CONDITIONS.items():
        for rep in REPRESENTATIONS:
            X = features[version][rep]
            if per_hospital_std:
                X = standardise_per_hospital(X, hospital)
            for protocol, splits in protocols.items():
                for test_name, tr, te in splits:
                    # Inner folds for the grid search: by hospital in the "unseen hospital"
                    # protocol (choose the penalty for a new hospital), by patient otherwise.
                    inner_groups = hospital[tr] if protocol == "unseen hospital" else patient[tr]
                    for clf_name, model in classifiers(X.shape[1]).items():
                        auc, acc = scores(model, X[tr], y[tr], X[te], y[te], inner_groups)
                        rows.append({"condition": condition, "representation": rep,
                                     "protocol": protocol, "test set": test_name,
                                     "classifier": clf_name, "AUC": auc, "accuracy": acc})
                print(condition, rep, protocol, "done", flush=True)
    results = pd.DataFrame(rows)
    results.to_csv("../results/tables/tumour_detection_all.csv", index=False)

    # Summary: mean over test sets and classifiers; worst unseen hospital.
    summary = results.groupby(["representation", "condition", "protocol"])[["AUC", "accuracy"]].mean()
    print(summary.unstack("protocol").round(3).to_string())
    worst = (results[results.protocol == "unseen hospital"]
             .groupby(["representation", "condition", "test set"]).accuracy.mean()
             .unstack("test set").round(3))
    worst.to_csv("../results/tables/tumour_detection_per_hospital.csv")
    print(worst.to_string())


if __name__ == "__main__":
    main()
