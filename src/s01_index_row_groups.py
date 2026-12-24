"""Step 1a. Build an index of the dataset without downloading the images.

The CAMELYON17-WILDS mirror on Hugging Face is stored as parquet files (10.7 GB in total).
Each file is cut into "row groups" of 100 patches. The footer of a parquet file stores,
for every row group, the minimum and maximum value of each column.
If min == max for the columns hospital, label and slide, we know exactly what a row group
contains without reading it. This lets us download only the row groups we need.
"""

from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

REPO = "datasets/wltjr1007/Camelyon17-WILDS/data"
OUT = "../data/row_group_index.csv"


def list_shards(fs):
    """Return the paths of all parquet files of the dataset."""
    return sorted(p for p in fs.ls(REPO, detail=False) if p.endswith(".parquet"))


def index_one_shard(path):
    """Read only the footer of one parquet file and describe each row group."""
    fs = HfFileSystem()
    meta = pq.ParquetFile(fs.open(path, block_size=2**16)).metadata
    names = [meta.row_group(0).column(i).path_in_schema for i in range(meta.num_columns)]
    rows = []
    for g in range(meta.num_row_groups):
        group = meta.row_group(g)
        info = {"shard": path.split("/")[-1], "row_group": g, "n_rows": group.num_rows}
        for col in ["center", "label", "slide"]:
            stats = group.column(names.index(col)).statistics
            info[col + "_min"] = stats.min
            info[col + "_max"] = stats.max
        info["image_bytes"] = group.column(names.index("image.bytes")).total_compressed_size
        rows.append(info)
    return rows


def main():
    fs = HfFileSystem()
    shards = list_shards(fs)
    print(f"{len(shards)} parquet files")
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(index_one_shard, shards))
    index = pd.DataFrame([row for shard_rows in results for row in shard_rows])
    index.to_csv(OUT, index=False)

    # A row group is "pure" if it holds a single hospital, label and slide.
    pure = (
        (index.center_min == index.center_max)
        & (index.label_min == index.label_max)
        & (index.slide_min == index.slide_max)
    )
    print(f"{len(index)} row groups, {pure.mean():.1%} are pure")
    print(index[pure].groupby(["center_min", "label_min"]).size().unstack())


if __name__ == "__main__":
    main()
