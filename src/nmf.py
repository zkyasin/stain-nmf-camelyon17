"""Stain separation tools: optical density, NMF with multiplicative updates, Macenko.

Physical model (Beer-Lambert law)
---------------------------------
Light of intensity I0 crosses the tissue. Each stain absorbs part of it. The light that
reaches the camera in colour channel c is

    I_c = I0 * exp(-(s_c1 * h_1 + s_c2 * h_2))

where s_k = (s_Rk, s_Gk, s_Bk) is the colour (absorption spectrum) of stain k and h_k is
its concentration in the pixel. Taking the optical density OD_c = -log(I_c / I0) makes the
model linear and non-negative:

    OD = W @ H      with  W (3 x 2) = stain colours,  H (2 x n_pixels) = concentrations.

This is exactly the NMF problem of the course (Session 5), with the same reading as
hyperspectral unmixing: each pixel (a column of OD) is a weighted sum of 2 "spectra".

Notation follows the course: V ~ W H, with V = OD of shape (3, n_pixels).
"""

import numpy as np

EPS = 1e-10
I0 = 255.0  # intensity of the light source, in 8-bit units


# --------------------------------------------------------------------------------------
# From pixels to optical density and back
# --------------------------------------------------------------------------------------
def rgb_to_od(rgb):
    """Convert 8-bit RGB values to optical density, OD = -ln(I / I0).

    We add 1 to the intensity so that a black pixel does not give an infinite density.
    """
    intensity = np.asarray(rgb, dtype=np.float64) + 1.0
    return -np.log(intensity / (I0 + 1.0))


def od_to_rgb(od):
    """Inverse of rgb_to_od, clipped to valid 8-bit values."""
    rgb = (I0 + 1.0) * np.exp(-od) - 1.0
    return np.clip(rgb, 0, 255).astype(np.uint8)


def tissue_pixels(images, od_threshold=0.15):
    """Return the optical density of tissue pixels as a (3, n) matrix V.

    Background (empty glass) is almost white, so its optical density is close to 0 in all
    channels. It carries no information about the stains, so we drop pixels whose OD is
    below the threshold in at least one channel (the rule used by Macenko et al., 2009).
    """
    od = rgb_to_od(images).reshape(-1, 3)
    keep = np.all(od > od_threshold, axis=1)
    return od[keep].T


# --------------------------------------------------------------------------------------
# NMF with multiplicative updates (Lee and Seung), as derived in Session 5
# --------------------------------------------------------------------------------------
def nmf(V, rank=2, loss="frobenius", weights=None, l1_h=0.0, n_iter=500, seed=0, W_init=None):
    """Factorise V ~ W H with W >= 0, H >= 0.

    loss = "frobenius": minimise 1/2 sum (V - WH)^2.            Best if noise is Gaussian.
    loss = "weighted":  minimise 1/2 sum M * (V - WH)^2.       Gaussian noise with a
                        different variance per entry; M = 1 / variance (the weights).
    loss = "kl":        minimise the generalised Kullback-Leibler divergence.
                        Best if V holds Poisson counts.
    l1_h > 0 adds l1_h * sum(H) to the loss: it pushes most pixels to use one stain only
    (sparse NMF, as in Vahadane et al., 2016).

    Each update multiplies W or H by a ratio of the negative part over the positive part of
    the gradient, so the factors stay non-negative and the loss never increases.
    Returns W (columns scaled to unit norm), H, and the loss after each iteration.
    """
    rng = np.random.default_rng(seed)
    n_channels, n_pixels = V.shape
    W = rng.uniform(0.1, 1.0, (n_channels, rank)) if W_init is None else W_init.copy()
    H = rng.uniform(0.1, 1.0, (rank, n_pixels))
    M = np.ones_like(V) if weights is None else weights

    history = []
    for _ in range(n_iter):
        WH = W @ H + EPS
        if loss in ("frobenius", "weighted"):
            # Weighted rules; with M = 1 they reduce to the plain Frobenius rules.
            H *= (W.T @ (M * V)) / (W.T @ (M * WH) + l1_h + EPS)
            WH = W @ H + EPS
            W *= ((M * V) @ H.T) / ((M * WH) @ H.T + EPS)
        elif loss == "kl":
            H *= (W.T @ (V / WH)) / (W.T.sum(axis=1, keepdims=True) + l1_h + EPS)
            WH = W @ H + EPS
            W *= ((V / WH) @ H.T) / (H.sum(axis=1) + EPS)
        else:
            raise ValueError(loss)

        # The product W H does not change if we scale a column of W up and the matching
        # row of H down. With an l1 penalty on H, the algorithm would exploit this and let
        # W grow forever. Fixing the norm of each column of W removes this freedom.
        norms = np.linalg.norm(W, axis=0) + EPS
        W /= norms
        H *= norms[:, None]

        history.append(objective(V, W, H, loss, M, l1_h))
    return W, H, np.array(history)


def objective(V, W, H, loss, M, l1_h):
    """Value of the loss minimised by nmf()."""
    WH = W @ H + EPS
    if loss in ("frobenius", "weighted"):
        value = 0.5 * np.sum(M * (V - WH) ** 2)
    else:
        value = np.sum(V * np.log((V + EPS) / WH) - V + WH)
    return value + l1_h * H.sum()


def poisson_weights(V):
    """Weights for the weighted NMF, derived from photon noise.

    The camera counts photons: I ~ Poisson(lambda), so Var(I) = lambda.
    With OD = -ln(I / I0), the delta method gives
        Var(OD) ~ Var(I) / lambda^2 = 1 / lambda.
    Dark pixels (lots of stain) receive few photons, so their OD is noisy.
    The maximum-likelihood weights are the inverse variances, i.e. proportional to the
    intensity, which is proportional to exp(-OD). A constant camera gain does not matter.
    """
    return np.exp(-V)


# --------------------------------------------------------------------------------------
# Macenko et al. (2009): the classical method, based on PCA
# --------------------------------------------------------------------------------------
def macenko(V, percentile=1.0):
    """Estimate the 2 stain colours with the method of Macenko et al. (2009).

    1. Project the OD vectors on the plane of the first two principal directions.
    2. In that plane, every pixel has an angle. The two stains are the extreme angles.
       We use robust extremes (1st and 99th percentiles) instead of min and max.
    """
    # Principal directions of the OD cloud (Macenko uses the covariance, so it is centred).
    _, eigvecs = np.linalg.eigh(np.cov(V))
    plane = eigvecs[:, [2, 1]]          # the two largest eigenvalues come last
    plane *= np.sign(plane.sum(axis=0))  # make the directions point to positive OD
    coords = plane.T @ V                 # (2, n) coordinates in the plane
    angles = np.arctan2(coords[1], coords[0])
    low, high = np.percentile(angles, [percentile, 100 - percentile])
    stains = plane @ np.array([[np.cos(low), np.cos(high)], [np.sin(low), np.sin(high)]])
    stains = np.clip(stains, 0, None)    # a stain cannot have a negative absorption
    return order_stains(stains / np.linalg.norm(stains, axis=0))


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
# Textbook H&E colours in OD space (Ruifrok and Johnston, 2001), unit norm.
RUIFROK = np.array([[0.650, 0.072], [0.704, 0.990], [0.286, 0.105]])
RUIFROK = RUIFROK / np.linalg.norm(RUIFROK, axis=0)


def order_stains(W):
    """Put haematoxylin first. Haematoxylin (purple) absorbs red light much more than
    eosin (pink), so it is the column with the larger first (red) component."""
    return W if W[0, 0] >= W[0, 1] else W[:, ::-1]


def angle_deg(u, v):
    """Angle in degrees between two colour vectors (0 = same colour)."""
    cos = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def concentrations(V, W):
    """Stain concentrations for fixed stain colours W: least squares, then clip at 0."""
    H, *_ = np.linalg.lstsq(W, V, rcond=None)
    return np.clip(H, 0, None)
