# DGRR-Net

Code for *DGRR-Net: derivative-guided refinement of SRTM with NAIP imagery for elevation
accuracy and drainage-line extraction* (European Journal of Remote Sensing, under review).

DGRR-Net is a residual U-Net that refines lidar-calibrated SRTM to 1 m using terrain
derivatives and NAIP imagery. It was trained and evaluated against USGS 3DEP lidar in four
Texas regions (Austin, Dallas, Houston and San Antonio).

**Data, trained models and results:** https://doi.org/10.5281/zenodo.25044551
(split, region metadata, normalization statistics, all 24 checkpoints with configurations and
training histories, per-patch and pooled metrics, and the 158 paired tests).

Release v2.0.0 is the code behind the article's results. It replaces v1.0.0 and v1.0.1,
which covered an earlier single-seed version of the experiments.

## Contents

| Path | What it does |
|---|---|
| `scripts/prepare_data.py`, `src/preprocessing.py` | Builds the 256 m patches from SRTM, 3DEP and NAIP stacks exported from Google Earth Engine |
| `scripts/train_dgrr_net.py` | Trains DGRR-Net, a conditioning variant or an input ablation for one seed |
| `scripts/evaluate.py` | Scores a checkpoint, calibrated SRTM or a null surface on the validation or test patches |
| `scripts/paired_tests.py` | Recomputes the 158 paired tests from the per-patch test metrics |
| `scripts/verify_release.py` | Checks this release against the Zenodo deposit |
| `dgrr_net/` | Model, data pipeline, losses, training step, evaluator and null surfaces |
| `configs/` | Training settings, the 15 three-seed runs and the SHA-256 of every patch |
| `baselines/` | Trainers of the seven learned baselines and the two single-seed variants |
| `provenance/` | The scripts that produced the deposited results, with their run manifests |

`PROVENANCE.md` shows how each file was tied to the deposited results, by recorded
SHA-256 or by matching saved outputs, and maps the internal run labels to the article's names.

## Setup

Python 3.13 and a CUDA GPU (the article used an NVIDIA Tesla T4 on Google Colab).

```bash
pip install -r requirements.txt
```

The article's runs used torch 2.14.1 with CUDA 13.0, numpy 2.4.6, pandas 2.2.3 and scipy 1.16.3
(`configs/training.json`, `runtime_used`). Other versions run the code but may not reproduce
the checkpoints bit for bit.

## Data

SRTM (`USGS/SRTMGL1_003`), USGS 3DEP 1 m (`USGS/3DEP/1m`) and NAIP (`USDA/NAIP/DOQQ`) are
public and are not redistributed (`THIRD_PARTY_DATA.md`). `scripts/prepare_data.py` builds the
patches from the exported stacks; the expected SHA-256 of every patch is in
`configs/patch_sha256.csv`.

Download the Zenodo deposit and unzip its folders side by side:

```
zenodo/
  split/split.csv
  metadata/roi_metadata.csv
  normalization/normalization.json
  checkpoints/*.pt, *_config.json, *_training_history.csv
  results/*.csv, validation_decisions.json, figures/
  SHA256SUMS.txt
```

## Reproduce the results

Check the release against the deposit, re-scoring the 15 three-seed checkpoints, calibrated
SRTM and the six null surfaces on the test patches, and recomputing the 158 paired tests
(about 15 minutes on a T4):

```bash
python scripts/verify_release.py --deposit zenodo/ --patches data/patches --out verify/
```

Train one model:

```bash
python scripts/train_dgrr_net.py --model dgrr_net --seed 42 \
  --split zenodo/split/split.csv --patches data/patches \
  --normalization zenodo/normalization/normalization.json --out runs/
```

Models: `dgrr_net`, `global_only_conditioning`, `local_only_conditioning`, `without_naip`,
`without_terrain_derivatives`; seeds 42, 123 and 2026 (`configs/runs.csv`).

Score a checkpoint, calibrated SRTM or a null surface:

```bash
python scripts/evaluate.py --surface checkpoint --checkpoint runs/dgrr_net_seed42/best_model.pt \
  --split zenodo/split/split.csv --patches data/patches \
  --normalization zenodo/normalization/normalization.json --partition test --out eval/dgrr_net_seed42
python scripts/evaluate.py --surface gaussian_srtm_sigma_2m ...   # or calibrated_srtm, flat_surface
```

Recompute the paired tests:

```bash
python scripts/paired_tests.py --per-patch zenodo/results/per_patch_metrics_test.csv --out paired_tests_158.csv
```

## Where the article's numbers come from

| Article | Deposit file | Code |
|---|---|---|
| Tables 5–7, S7, S8 (pooled test metrics) | `results/pooled_metrics_test.csv` | `scripts/evaluate.py` |
| Table S9 (per region) | `results/per_region_metrics.csv` | `scripts/evaluate.py` |
| Tables S11–S15 (paired tests) | `results/paired_tests_158.csv` | `scripts/paired_tests.py` |
| Table S4, validation decisions | `results/validation_decisions.json`, `results/per_patch_metrics_val.csv` | `scripts/evaluate.py --partition val` |
| Table S10 (single-seed variants) | `results/single_seed_variants_test_metrics.csv` | `baselines/single_seed_variants/` |
| Figures 5 and 6 | `results/figures/figure_patches.npz` | |

## Licence

The code in this repository is released under the MIT licence (`LICENSE`), except the adapted
third-party baselines in `baselines/fdsr/` and `baselines/dctnet/`, which keep their upstream
terms (`THIRD_PARTY_CODE.md`). The Zenodo deposit is CC BY 4.0.

## Citation

Please cite the article and the data deposit (https://doi.org/10.5281/zenodo.25044551).
