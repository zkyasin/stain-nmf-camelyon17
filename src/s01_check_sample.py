"""Step 1c. Check the sample: counts per hospital, label and slide, and a grid of examples.

What we want to see:
  - the same number of tumour and normal patches in each hospital;
  - several slides per hospital (otherwise "hospital" and "slide" would be confounded);
  - visible colour differences between hospitals (the starting point of the project).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

data = np.load("../data/sample.npz")
meta = pd.DataFrame({k: data[k] for k in ["label", "hospital", "slide", "patient"]})

print(meta.groupby(["hospital", "label"]).size().unstack().rename(columns={0: "normal", 1: "tumour"}))
print(meta.groupby("hospital").agg(slides=("slide", "nunique"), patients=("patient", "nunique")))
print("patches per slide: min", meta.slide.value_counts().min(), "max", meta.slide.value_counts().max())

# Where do the tumour patches come from? If a few slides hold most of them, results on a
# hospital may mostly reflect one slide.
tumour = meta[meta.label == 1]
per_slide = tumour.groupby(["hospital", "slide"]).size()
print("slides with at least one tumour patch:", tumour.slide.nunique(), "of", meta.slide.nunique())
print("share of each hospital's tumour patches that come from its largest slide:")
print((per_slide.groupby(level=0).max() / per_slide.groupby(level=0).sum()).round(2).to_string())
# Some patients have several slides: folds must be grouped by patient, not only by slide.
slides_per_patient = meta.groupby("patient").slide.nunique()
print("patients with more than one slide:", (slides_per_patient > 1).sum(),
      "of", len(slides_per_patient))

# Grid: 6 random patches per hospital (3 normal, 3 tumour).
rng = np.random.default_rng(0)
fig, axes = plt.subplots(5, 6, figsize=(6, 5.2))
for h in range(5):
    for j, label in enumerate([0, 0, 0, 1, 1, 1]):
        idx = rng.choice(np.flatnonzero((meta.hospital == h) & (meta.label == label)))
        ax = axes[h, j]
        ax.imshow(data["images"][idx])
        ax.set_xticks([])
        ax.set_yticks([])
        if j == 0:
            ax.set_ylabel(f"hospital {h}", fontsize=8)
        if h == 0:
            ax.set_title("normal" if label == 0 else "tumour", fontsize=8)
fig.tight_layout(pad=0.3)
fig.savefig("../results/figures/examples.png", dpi=200)

# Mean colour per hospital: a first number for the "hospital signature".
mean_rgb = pd.DataFrame(data["images"].reshape(len(meta), -1, 3).mean(axis=1),
                        columns=["R", "G", "B"])
print(mean_rgb.groupby(meta.hospital).mean().round(1))
