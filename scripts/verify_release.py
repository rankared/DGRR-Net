#!/usr/bin/env python3
"""Check this release against the Zenodo deposit (https://doi.org/10.5281/zenodo.25044551).

  python scripts/verify_release.py --deposit zenodo/ --patches data/patches --out verify/

--deposit is the folder where the deposit's zip files were unzipped side by side
(split/, metadata/, normalization/, checkpoints/, results/, SHA256SUMS.txt).
--patches holds <roi_id>/<patch_name>.npz from scripts/prepare_data.py.

Checks, in order:
  1. every deposited file matches SHA256SUMS.txt;
  2. split.csv and all 188 train, validation and test patches match the published hashes;
  3. the 15 three-seed checkpoints, calibrated SRTM and the six null surfaces, re-scored on
     the 25 test patches with this release's code, reproduce pooled_metrics_test.csv;
  4. scripts/paired_tests.py reproduces results/paired_tests_158.csv.
Step 3 needs a CUDA GPU for the 15 checkpoints (about 25 minutes in all on a T4); use
--skip-models to run the CPU-only checks.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dgrr_net import data  # noqa: E402

METRICS = ["elevation_mae", "elevation_rmse", "elevation_bias", "slope_deg_rmse",
           "laplacian_m_per_m2_rmse", "stream_1000m2_tol2_f1", "log10_flow_accumulation_rmse",
           "d8_direction_agreement", "elevation_pixels"]
SURFACES = ["calibrated_srtm", "flat_surface"] + [f"gaussian_srtm_sigma_{s}m" for s in (2, 4, 8, 16, 32)]


def report(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--deposit", required=True, type=Path)
    ap.add_argument("--patches", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--skip-models", action="store_true")
    ap.add_argument("--rtol", type=float, default=1e-6)
    a = ap.parse_args()
    d, ok = a.deposit, True

    sums = [l.split("  ", 1) for l in (d / "SHA256SUMS.txt").read_text().splitlines() if l.strip()]
    bad = [p for h, p in sums if not (d / p).is_file() or data.sha256(d / p) != h]
    ok &= report(not bad, f"deposit checksums ({len(sums) - len(bad)}/{len(sums)} files)" +
                 (f"; mismatched: {bad[:5]}" if bad else ""))

    try:
        data.load_split(d / "split" / "split.csv", a.patches, ROOT / "configs" / "patch_sha256.csv")
        ok &= report(True, "split.csv and the 188 train/validation/test patches")
    except Exception as e:  # noqa: BLE001
        ok &= report(False, f"split or patches: {e}")

    ref = pd.read_csv(d / "results" / "pooled_metrics_test.csv").set_index("run")
    jobs = [(s, ["--surface", s]) for s in SURFACES]
    if not a.skip_models:
        jobs += [(f"{m}_seed{s}", ["--surface", "checkpoint", "--checkpoint",
                                   str(d / "checkpoints" / f"{m}_seed{s}_model.pt")])
                 for m in data.MODELS for s in data.SEEDS]
    for run, extra in jobs:
        out = a.out / run
        subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate.py"), *extra,
                        "--split", str(d / "split" / "split.csv"), "--patches", str(a.patches),
                        "--normalization", str(d / "normalization" / "normalization.json"),
                        "--partition", "test", "--out", str(out)], check=True)
        got = json.loads((out / "pooled_metrics.json").read_text())
        diffs = {k: (got[k], ref.loc[run, k]) for k in METRICS
                 if not np.isclose(float(got[k]), float(ref.loc[run, k]), rtol=a.rtol, atol=1e-9,
                                   equal_nan=True)}
        ok &= report(not diffs, f"re-scored {run}" + (f": {diffs}" if diffs else ""))

    tests = a.out / "paired_tests_158.csv"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "paired_tests.py"), "--per-patch",
                    str(d / "results" / "per_patch_metrics_test.csv"), "--out", str(tests)], check=True)
    new = pd.read_csv(tests)
    dep = pd.read_csv(d / "results" / "paired_tests_158.csv")
    key = ["family", "model_1", "model_2", "metric"]
    m = new.merge(dep, on=key, suffixes=("_new", "_dep"))
    cols = ["patches_model_1_better", "patches_model_1_worse", "p_raw", "p_holm",
            "mean_paired_difference", "ci95_low", "ci95_high", "rank_biserial"]
    same = len(m) == 158 and all(np.allclose(m[c + "_new"], m[c + "_dep"], rtol=1e-9, atol=1e-12,
                                             equal_nan=True) for c in cols)
    ok &= report(same, "158 paired tests")
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
