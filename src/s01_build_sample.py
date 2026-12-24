"""Step 1b. Download a random subset of row groups and build a balanced sample.

The footer index (s01_index_row_groups.py) showed that most row groups mix hospitals,
labels and slides. So a random set of row groups is close to a random set of patches.
We download 270 row groups (about 0.6 GB instead of 10.7 GB), then keep the same
number of tumour and normal patches for each of the 5 hospitals.

Output: data/sample.npz with
    images   uint8 array (n, 96, 96, 3)
    label    0 = normal, 1 = tumour
    hospital 0..4
    slide, patient, node  (used to build grouped cross-validation folds)
"""

import io

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from PIL import Image

REPO = "datasets/wltjr1007/Camelyon17-WILDS/data"
PER_CLASS = 1200          # patches per hospital and per label -> 12,000 patches in total
GROUPS_PER_SPLIT = {"train": 160, "validation": 70, "test": 40}
SEED = 0


def read_row_groups(fs, shard, groups):
    """Download only the chosen row groups of one parquet file."""
    with fs.open(f"{REPO}/{shard}", block_size=2**20) as f:
        table = pq.ParquetFile(f).read_row_groups(
            groups, columns=["image", "label", "center", "slide", "patient", "node"]
        )
    return table.to_pandas()


def main():
    rng = np.random.default_rng(SEED)
    index = pd.read_csv("../data/row_group_index.csv")
    index["split"] = index.shard.str.split("-").str[0]

    fs = HfFileSystem()
    parts = []
    for split, n_groups in GROUPS_PER_SPLIT.items():
        chosen = index[index.split == split].sample(n=n_groups, random_state=SEED)
        for shard, rows in chosen.groupby("shard"):
            print(f"{split}: {shard}, {len(rows)} row groups")
            parts.append(read_row_groups(fs, shard, sorted(rows.row_group.tolist())))
    pool = pd.concat(parts, ignore_index=True)
    print(pool.groupby(["center", "label"]).size().unstack())

    # Keep PER_CLASS patches per (hospital, label), drawn at random.
    keep = []
    for (hospital, label), rows in pool.groupby(["center", "label"]):
        if len(rows) < PER_CLASS:
            raise ValueError(f"hospital {hospital}, label {label}: only {len(rows)} patches")
        keep.append(rows.iloc[rng.choice(len(rows), PER_CLASS, replace=False)])
    sample = pd.concat(keep, ignore_index=True)

    # Decode the PNG bytes into a (n, 96, 96, 3) array.
    images = np.stack(
        [np.array(Image.open(io.BytesIO(img["bytes"])).convert("RGB")) for img in sample.image]
    )
    np.savez_compressed(
        "../data/sample.npz",
        images=images,
        label=sample.label.to_numpy(),
        hospital=sample.center.to_numpy(),
        slide=sample.slide.to_numpy(),
        patient=sample.patient.to_numpy(),
        node=sample.node.to_numpy(),
    )
    print("saved", images.shape)
    print(sample.groupby("center").slide.nunique().rename("slides per hospital"))


if __name__ == "__main__":
    main()
