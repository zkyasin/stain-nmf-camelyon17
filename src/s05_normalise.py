"""Step 5. Stain normalisation: give every slide the same stain colours.

For each slide we know its stain matrix W_slide (step 4). For every pixel:
  1. compute the stain concentrations with W_slide (least squares, clipped at 0);
  2. rescale the concentrations so that the slide's 99th percentile matches a reference
     (a slide stained more strongly would otherwise stay darker);
  3. rebuild the pixel with the reference colours: OD_new = W_ref @ H_rescaled.

The reference colours are the textbook H&E colours (Ruifrok and Johnston, 2001).
The reference concentration level is the median, over all slides, of the slide-level
99th percentiles. No label is used, so normalisation cannot leak tumour information.
Each slide only uses its own pixels, as it would in a new hospital.

We build two normalised versions: with the stain matrices of the selected estimator
(weighted sparse NMF started from Macenko, step 4) and with Macenko's method.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from nmf import RUIFROK, concentrations, od_to_rgb, rgb_to_od, tissue_pixels


def slide_level_scale(images, W):
    """99th percentile of each stain concentration over the tissue pixels of a slide."""
    H = concentrations(tissue_pixels(images), W)
    return np.percentile(H, 99, axis=1)


def normalise_patch(image, W, scale, ref_scale, target=RUIFROK):
    od = rgb_to_od(image).reshape(-1, 3).T          # (3, n_pixels)
    H = concentrations(od, W) * (ref_scale / scale)[:, None]
    return od_to_rgb((target @ H).T.reshape(image.shape))


def reference_scale(images, slide, slide_ids, matrices):
    """Common concentration level: median over slides of the slide-level 99th percentiles."""
    scales = [slide_level_scale(images[slide == s], W) for s, W in zip(slide_ids, matrices)]
    return np.median(np.stack(scales), axis=0)


def normalise(images, slide, slide_ids, matrices, ref_scale, target=RUIFROK):
    """Normalise every patch with the stain matrix and the scale of its own slide, then
    rebuild it with the target colours (the textbook colours by default)."""
    scales = {s: slide_level_scale(images[slide == s], W) for s, W in zip(slide_ids, matrices)}
    out = np.empty_like(images)
    for s, W in zip(slide_ids, matrices):
        for i in np.flatnonzero(slide == s):
            out[i] = normalise_patch(images[i], W, scales[s], ref_scale, target)
    return out


def main():
    data = np.load("../data/sample.npz")
    images, slide, hospital = data["images"], data["slide"], data["hospital"]
    stains = np.load("../data/stain_matrices.npz")

    versions = {"raw": images}
    for name, key in [("nmf", "W_nmf"), ("macenko", "W_macenko")]:
        ref_scale = reference_scale(images, slide, stains["slides"], stains[key])
        versions[name] = normalise(images, slide, stains["slides"], stains[key], ref_scale)
        np.save(f"../data/images_{name}.npy", versions[name])
        print("normalised with", name)

    # The common level uses all slides (no label). How much does it depend on any single
    # hospital? Recompute it without each hospital in turn.
    for key in ["W_nmf", "W_macenko"]:
        full = reference_scale(images, slide, stains["slides"], stains[key])
        changes = []
        for h in range(5):
            keep = np.array([hospital[slide == s][0] != h for s in stains["slides"]])
            part = reference_scale(images, slide, stains["slides"][keep], stains[key][keep])
            changes.append(np.max(np.abs(part / full - 1)))
        print(f"{key}: reference level changes by at most {100 * max(changes):.1f}% "
              "when one hospital is left out")

    # The scale of a slide depends on its tissue. Normal lymph tissue (packed lymphocytes)
    # may hold more haematoxylin than tumour: compare the per-patch 99th percentile of the
    # haematoxylin concentration for normal and tumour patches.
    label = data["label"]
    W_of = dict(zip(stains["slides"], stains["W_nmf"]))
    h99 = np.array([np.percentile(concentrations(tissue_pixels(images[i:i + 1]), W_of[slide[i]])[0], 99)
                    if tissue_pixels(images[i:i + 1]).shape[1] > 0 else np.nan
                    for i in range(len(images))])
    print("99th percentile of haematoxylin per patch: normal "
          f"{np.nanmean(h99[label == 0]):.2f}, tumour {np.nanmean(h99[label == 1]):.2f}")

    # Check 1: the mean colour of each hospital should move closer together.
    rows = []
    for name, imgs in versions.items():
        mean_rgb = imgs.reshape(len(imgs), -1, 3).mean(axis=1)
        per_hospital = pd.DataFrame(mean_rgb).groupby(hospital).mean()
        rows.append({"version": name,
                     "spread of hospital mean colours (std over hospitals, RGB avg)":
                         per_hospital.std(axis=0).mean()})
    print(pd.DataFrame(rows).round(2).to_string(index=False))

    # Check 2: the same patches before and after normalisation.
    rng = np.random.default_rng(1)
    picks = [rng.choice(np.flatnonzero(hospital == h)) for h in range(5) for _ in range(2)]
    fig, axes = plt.subplots(3, len(picks), figsize=(8, 2.6))
    for col, i in enumerate(picks):
        for row, name in enumerate(["raw", "nmf", "macenko"]):
            axes[row, col].imshow(versions[name][i])
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
        axes[0, col].set_title(f"hospital {hospital[i]}", fontsize=7)
    for row, label in enumerate(["raw", "our NMF", "Macenko"]):
        axes[row, 0].set_ylabel(label, fontsize=7)
    fig.tight_layout(pad=0.2)
    fig.savefig("../results/figures/normalisation_examples.png", dpi=200)


if __name__ == "__main__":
    main()
