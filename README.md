# Unmixing the hospital: NMF stain separation and tumour detection across hospitals

Individual project, Advanced Machine Learning (MSc DSBA, CentraleSupélec), December 2026.
The 5-page report was submitted separately as a PDF; this repository holds the code
that produces every number and figure in it.

Histology slides look different from one hospital to another, mostly because of staining.
This project asks whether a non-negative matrix factorisation (NMF) built from the physics
of light absorption can separate the two stains, remove the "hospital signature" from the
images, and help a tumour detector work in a hospital it has never seen.

Data: CAMELYON17-WILDS (lymph-node patches from 5 hospitals), Hugging Face mirror
`wltjr1007/Camelyon17-WILDS`. We use a balanced sample of 12,000 patches
(1,200 tumour and 1,200 normal patches per hospital, 10 slides per hospital).

## Main findings

1. Stain separation is an NMF problem, but it has many equally good solutions. Without an
   extra principle (a sparsity penalty, or Macenko's extreme angles), NMF is wrong by about
   9 degrees even without noise, whatever the loss. With a penalty, photon-noise weights
   help, but also without noise, so not only through the noise model.
2. The penalty that is best on simulated data fails on real tissue (46% of slides get an
   implausible stain colour). A restart test shows that the model, not the optimiser, is
   at fault. The selected estimator starts from Macenko and refines with a small penalty
   and photon weights; it is more stable than Macenko but depends on the number of
   iterations.
3. Normalisation removes most of the hospital structure that clustering finds, but a
   classifier can still recognise the hospital. The pathology model Phikon carries the
   strongest hospital signature (96.7% hospital accuracy on unseen patients).
4. For colour features, normalisation repairs tumour detection in new hospitals, and the
   classical Macenko method does best. For deep features, a new hospital moves the decision
   threshold rather than the ranking. Per-hospital feature standardisation moves it back,
   but fails when the new hospital has fewer tumours.

## How to run

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
cd src
../.venv/bin/python s01_index_row_groups.py   # index the dataset from parquet footers (no images)
../.venv/bin/python s01_build_sample.py       # download ~0.6 GB and build the balanced sample
../.venv/bin/python s01_check_sample.py       # counts and example grid
../.venv/bin/python s02_check_nmf.py          # checks of our NMF implementation
../.venv/bin/python s03_simulation.py         # known stains + photon noise: which estimator works?
../.venv/bin/python s04_real_stains.py        # stain estimators on the 50 real slides
../.venv/bin/python s04b_diagnose.py          # border solutions: optimiser or model?
../.venv/bin/python s05_normalise.py          # stain normalisation (our NMF and Macenko)
../.venv/bin/python s06_features.py           # colour features, ResNet-50, Phikon
../.venv/bin/python s07_hospital_signature.py # how much "hospital" is in each representation
../.venv/bin/python s08_tumour_detection.py   # random folds vs unseen hospital
../.venv/bin/python s08b_analysis.py          # agreement between classifiers, error analysis
../.venv/bin/python s09_prevalence.py         # both corrections vs the share of tumours
../.venv/bin/python s10_target_colours.py     # does the target colour explain the drop with deep features?
```

Each script prints the numbers used in the report and saves them in `results/tables/`.
The full pipeline takes one to two hours on a laptop (Apple M4 Pro), mostly downloading
and computing deep features.

## Files

| File | Content |
| --- | --- |
| `src/nmf.py` | Optical density, NMF with multiplicative updates (Frobenius, weighted, KL, l1 penalty), Macenko |
| `src/s0*_*.py` | One script per step of the study |
| `results/figures/` | Figures (those in the report and a few extra ones) |
| `results/tables/` | All numbers used in the report |
