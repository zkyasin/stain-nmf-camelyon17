"""Step 4b. Why do the sparse NMF fits give implausible stain colours on some slides?

On some slides, sparse NMF returns a "haematoxylin" colour that absorbs almost only red
light: the vector sits on the border of the non-negative region (a zero coordinate).
Two explanations:
  A. Optimisation: with multiplicative updates, a coefficient that reaches zero can never
     move again ("zero locking"), so the algorithm may stop at a poor solution.
  B. Model: real slides break the assumptions (a third absorbing substance, few pixels
     with a single stain), and the penalised loss really prefers this border solution.

Test: on each slide, fit again starting from Macenko's colours instead of random values,
and compare the loss reached. If the Macenko start reaches a lower loss and a plausible
colour, explanation A holds. If the border solution has the lower loss, explanation B holds.

Second check, on the selected estimator (weighted sparse NMF, alpha = 0.01, started from
Macenko): the loss is almost flat in some directions (several equally good solutions), so
the result may depend on how long the algorithm runs. We compare 400 and 2,000 iterations.
"""

import numpy as np
import pandas as pd

from nmf import angle_deg, macenko, nmf, objective, order_stains, poisson_weights, tissue_pixels

MAX_PIXELS = 20000


def mean_angle(A, B):
    return (angle_deg(A[:, 0], B[:, 0]) + angle_deg(A[:, 1], B[:, 1])) / 2


def fit(V, W_init=None, seed=0):
    M = poisson_weights(V)
    W, H, _ = nmf(V, loss="weighted", weights=M, l1_h=0.1, n_iter=400, seed=seed, W_init=W_init)
    return order_stains(W), objective(V, W, H, "weighted", M, 0.1)


def main():
    data = np.load("../data/sample.npz")
    images, hospital, slide = data["images"], data["hospital"], data["slide"]
    rng = np.random.default_rng(0)
    rows = []
    for s in np.unique(slide):
        V = tissue_pixels(images[slide == s])
        V = V[:, rng.choice(V.shape[1], min(MAX_PIXELS, V.shape[1]), replace=False)]
        W_mac = macenko(V)
        W_rand, loss_rand = fit(V)
        W_from_mac, loss_from_mac = fit(V, W_init=W_mac)
        rows.append({
            "slide": s, "hospital": hospital[slide == s][0],
            # smallest coordinate of the stain colours: near 0 = vector on the border
            "border (random start)": W_rand.min() < 0.02,
            "border (Macenko start)": W_from_mac.min() < 0.02,
            "loss random start": loss_rand,
            "loss Macenko start": loss_from_mac,
            "Macenko start is better": loss_from_mac < loss_rand,
            "angle between the two fits": (angle_deg(W_rand[:, 0], W_from_mac[:, 0])
                                           + angle_deg(W_rand[:, 1], W_from_mac[:, 1])) / 2,
        })
    t = pd.DataFrame(rows)
    t.to_csv("../results/tables/diagnose_border.csv", index=False)
    print("slides with a border solution, random start :", t["border (random start)"].sum())
    print("slides with a border solution, Macenko start:", t["border (Macenko start)"].sum())
    border = t[t["border (random start)"]]
    print("among border slides, Macenko start reaches a lower loss:",
          border["Macenko start is better"].sum(), "/", len(border))
    print(border[["slide", "hospital", "loss random start", "loss Macenko start",
                  "border (Macenko start)", "angle between the two fits"]].round(2).to_string(index=False))
    gap = ((border["loss random start"] - border["loss Macenko start"]).abs()
           / border["loss random start"] * 100)
    print(f"loss difference (%): median {gap.median():.3f}, max {gap.max():.3f}")

    # Second check: does the selected estimator depend on the number of iterations?
    drift, to_macenko_400, to_macenko_2000 = [], [], []
    for s in np.unique(slide):
        V = tissue_pixels(images[slide == s])
        V = V[:, rng.choice(V.shape[1], min(MAX_PIXELS, V.shape[1]), replace=False)]
        W_mac = macenko(V)
        M = poisson_weights(V)
        fits = {}
        for n_iter in (400, 2000):
            W, _, _ = nmf(V, loss="weighted", weights=M, l1_h=0.01, n_iter=n_iter, W_init=W_mac)
            fits[n_iter] = order_stains(W)
        drift.append(mean_angle(fits[400], fits[2000]))
        to_macenko_400.append(mean_angle(fits[400], W_mac))
        to_macenko_2000.append(mean_angle(fits[2000], W_mac))
    print(f"selected estimator, 400 vs 2000 iterations: median {np.median(drift):.2f} deg, "
          f"max {np.max(drift):.2f} deg")
    print(f"distance to Macenko: median {np.median(to_macenko_400):.2f} deg after 400 "
          f"iterations, {np.median(to_macenko_2000):.2f} deg after 2000")


if __name__ == "__main__":
    main()
