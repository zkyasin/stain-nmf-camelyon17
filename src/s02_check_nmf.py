"""Step 2. Check our NMF implementation before using it.

Check 1: the loss must never increase (property of multiplicative updates, Session 5).
Check 2: our Frobenius NMF must reach the same fit as scikit-learn's NMF
         (solver "mu" = the same multiplicative updates).
"""

import numpy as np
from sklearn.decomposition import NMF

from nmf import RUIFROK, angle_deg, nmf, order_stains, poisson_weights

rng = np.random.default_rng(0)

# Synthetic data from the textbook H&E colours: V = W_true @ H_true, no noise.
H_true = rng.gamma(shape=1.0, scale=0.5, size=(2, 5000))
V = RUIFROK @ H_true

print("Check 1: the loss never increases")
for loss, l1 in [("frobenius", 0.0), ("weighted", 0.0), ("kl", 0.0), ("frobenius", 0.05)]:
    weights = poisson_weights(V) if loss == "weighted" else None
    W, H, history = nmf(V, loss=loss, weights=weights, l1_h=l1, n_iter=300)
    increases = np.sum(np.diff(history) > 1e-9 * history[0])
    W = order_stains(W)
    print(
        f"  {loss:9s} l1={l1:.2f}: steps where the loss went up = {increases:3d}, "
        f"angle error H = {angle_deg(W[:, 0], RUIFROK[:, 0]):.2f} deg, "
        f"E = {angle_deg(W[:, 1], RUIFROK[:, 1]):.2f} deg"
    )

print("Check 2: same fit as scikit-learn")
W_ours, H_ours, _ = nmf(V, loss="frobenius", n_iter=2000)
sk = NMF(n_components=2, solver="mu", beta_loss="frobenius", init="random",
         max_iter=2000, tol=0, random_state=0)
W_sk = sk.fit_transform(V)  # scikit-learn factorises V (samples x features) as W H
err_ours = np.linalg.norm(V - W_ours @ H_ours) / np.linalg.norm(V)
err_sk = np.linalg.norm(V - W_sk @ sk.components_) / np.linalg.norm(V)
print(f"  relative error: ours = {err_ours:.2e}, scikit-learn = {err_sk:.2e}")
