# Provenance of the code in this release

Every result in the article and the Zenodo deposit (https://doi.org/10.5281/zenodo.25044551)
was produced in Google Colab by the scripts listed here. This release keeps those
scripts unchanged and adds command-line entry points (`scripts/`) that call the same
model, data, training-step and evaluation code with local paths.

## How each file was tied to the deposited results

- **Hash-recorded.** The training and evaluation runs recorded the SHA-256 of the code
  they executed in their run manifests (`provenance/manifests/`). The files below have
  exactly those hashes.
- **Output-matched.** Older runs did not record a code hash. Their files were matched by
  the outputs saved with the code (notebook cell outputs, or the phase labels and output
  files written into the checkpoint).

## Shared code used by the release scripts

| File | SHA-256 (first 16) | Status | Role |
|---|---|---|---|
| `dgrr_net/core.py` | `df8a07e8faeeffe8` | Hash-recorded (identical to `provenance/executed/common_core.py`) | Dataset, U-Net, losses, loaders, optimizer, validation metric |
| `dgrr_net/evaluator.py` | `5f80860c6d66e3d4` | Hash-recorded (identical to `provenance/executed/unified_evaluator.py`) | Elevation, terrain and drainage metrics; Wilcoxon, bootstrap, Holm |
| `dgrr_net/training_helpers.py` | n/a | Function bodies copied unchanged from `provenance/executed/smoke_helpers.py` (`03b5471677f1f96c`) | AMP training step, state digest |
| `dgrr_net/null_surfaces.py` | n/a | `null_dem()` copied unchanged from `provenance/executed/null_surfaces_evaluation.py` | Flat and Gaussian null surfaces |

## Executed orchestration scripts (`provenance/executed/`, unchanged, Colab paths)

| File | SHA-256 (first 16) | Manifest that records it | Produced |
|---|---|---|---|
| `dgrr_net_training_runner.py` | `675b73700a946c0f` | `freeze.json`; also `runner_sha256` in every three-seed `run_spec.json` | The 15 three-seed checkpoints |
| `smoke_helpers.py` | `03b5471677f1f96c` | `freeze.json` | Training step used by the runner |
| `common_core.py`, `unified_evaluator.py` | as above | `freeze.json` | |
| `dgrr_net_inference.py` | `ed6782d2c20b8396` | `ab1.json` | Validation and test predictions of the 15 runs |
| `dgrr_net_evaluation.py` | `aafb86c85d70cebf` | `ab2.json` | Metrics of the 15 runs and calibrated SRTM |
| `learned_baselines_evaluation.py` | `cb17494ca9dfd26e` | `p3.json` | Metrics of SRCNN, EDSR-lite, Pix2Pix, RRDB-lite |
| `guided_baselines_evaluation.py` | `939e9cfa961dd888` | `guided.json` | Metrics of FDSR and DCTNet |
| `shallow_cnn_evaluation.py`, `historical_phase7FC_numeric.py` | `17c3a55e621bcce7`, `13dfdc82cb869b04` | `shallow_R1.json` | Metrics of the shallow CNN |
| `null_surfaces_evaluation.py` | `05d8b4b5c395aa60` | `null.json` | Flat and Gaussian null surfaces and their metrics |
| `consolidation.py` | `e9c639bd215153e9` | `consolidation.json` | Pooled, per-region and per-patch tables; paired tests |

`consolidation.json` records the SHA-256 of each upstream manifest, so the chain from
training to the tables is closed. `paired_tests_158.csv` in the deposit is regenerated
from the deposited per-patch metrics by `scripts/paired_tests.py`, which calls the same
`paired_effect()` and `adjust_family()`; the article pools the 48 tests of family (a)
into one Holm family.

## Baseline and variant trainers (`baselines/`, unchanged, Colab paths)

| File | SHA-256 (first 16) | Status |
|---|---|---|
| `fdsr/fdsr_dem_train.py` | `f19825426a4c0192` | Hash-recorded (`source_sha256` in the FDSR checkpoint and config) |
| `fdsr/fdsr_dem_protocolA1.py` | `da38e86dc5ddfd9e` | Hash-recorded (`adapted_source_sha256` in the FDSR checkpoint) |
| `dctnet/dctnet_dem_protocolA1.py` | `f7b8e907e7c2b319` | Hash-recorded (`adapted_source_sha256` in the DCTNet checkpoint) |
| `dctnet/dctnet_dem_train.py` | `fe62d27dd31c1f3f` | Output-matched: checks the adapted-source, source-closure and initial-checkpoint hashes recorded in the DCTNet checkpoint |
| `phase8/srcnn_dem_train.py`, `edsr_lite_dem_train.py`, `pix2pix_dem_optical_train.py`, `rrdb_lite_dem_train.py` | `8b2c377aa8d449e4`, `26284e9c860e0fe5`, `8ba79403b3117bee`, `dce0ac8f75fd5f5b` | Output-matched: write the phase label, stage and output file names stored in the checkpoints |
| `shallow_cnn/shallow_residual_cnn_cells.py` | `35aa6c538b686cec` | Output-matched: notebook cell output shows best validation MAE 2.0662 m (epoch 31) and test MAE 2.2304 m |
| `single_seed_variants/region_conditioning_film_cell.py` | `1c7fe506c7590d72` | Output-matched: cell output shows selected epoch 40, test MAE 1.911266 m |
| `single_seed_variants/patch_bias_loss_cell.py` | `0c1ccc325516b963` | Output-matched: cell output shows selected epoch 49, test MAE 1.893715 m |

These trainers read their inputs from the Colab folder set at the top of each file
(`/content/drive/MyDrive/GDEMSR/DEM_SR_Track1`). To rerun one, change that root to the
folder holding the prepared patches, split and normalization files.

## Internal labels

Scripts, manifests and checkpoints use the labels of the original runs:

| Label | Name in the article |
|---|---|
| `E2c` | DGRR-Net (dual-scale conditioning) |
| `E2a` | Global-only conditioning |
| `E2b` | Local-only conditioning |
| `no_optical` | Without NAIP |
| `no_derivatives` | Without terrain derivatives |
| `E2d` | Region conditioning (FiLM) |
| `E2e` | Patch-bias loss |
| `b4b` | Shallow residual CNN |
| `rrdb_gan_lite_dem` | RRDB-lite |
| `srtm` | Calibrated SRTM |
| `flat_patch_mean`, `gaussian_sigma_{s}m` | Flat surface, Gaussian-smoothed SRTM |
