#!/usr/bin/env python3
"""Recompute the 158 paired tests reported in the article from per-patch test metrics.

Input: results/per_patch_metrics_test.csv from the Zenodo deposit
(https://doi.org/10.5281/zenodo.25044551).

Four Holm families, each corrected separately:
  (a) DGRR-Net vs calibrated SRTM and the seven learned baselines, 8 x 6 = 48 tests
  (b) DGRR-Net vs the six null surfaces, 6 x 11 = 66 tests
  (c) DGRR-Net vs the conditioning variants and input ablations, 4 x 8 = 32 tests
  (d) FDSR and DCTNet vs calibrated SRTM, 2 x 6 = 12 tests

DGRR-Net (and each variant) enters as the per-patch mean of its three seeds,
defined only where all three seed values are finite. Tests are two-sided
Wilcoxon signed-rank tests (zero_method='wilcox'); effects are mean paired
differences signed so that positive favours model_1, with 95% percentile
intervals from 10,000 region-stratified bootstrap resamples (seed 2026) and
the matched rank-biserial correlation. All statistics come from
dgrr_net/evaluator.py, the evaluator used for the article.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dgrr_net import evaluator as E  # noqa: E402

KEYS = ["split", "roi_id", "patch_name"]
SEEDS = (42, 123, 2026)
LEARNED = ["srcnn_dem", "edsr_lite_dem", "pix2pix_dem_optical", "rrdb_lite_dem"]
OTHER = ["calibrated_srtm", "fdsr_dem", "dctnet_dem", "shallow_residual_cnn"]
NULL = ["flat_surface"] + [f"gaussian_srtm_sigma_{s}m" for s in (2, 4, 8, 16, 32)]
VARIANTS = ["global_only_conditioning", "local_only_conditioning", "without_naip",
            "without_terrain_derivatives"]
GUIDED = ["fdsr_dem", "dctnet_dem"]

PRIMARY = dict(E.PRIMARY)
EXTRA = {
    "stream_f1_tol2_500m2": ("stream_500m2_tol2_f1", True),
    "stream_f1_tol2_2000m2": ("stream_2000m2_tol2_f1", True),
    "sink_recall_0p1m": ("sink_0p1m_pixel_recall", True),
    "sink_precision_0p1m": ("sink_0p1m_pixel_precision", True),
    "sink_depth_mae_reference_0p1m": ("sink_0p1m_depth_mae_reference_support_m", False),
}
NULL_METRICS = {**PRIMARY, **EXTRA}
ABLATION_METRICS = {**PRIMARY, "elevation_rmse": ("elevation_rmse", False),
                    "sink_recall_0p1m": EXTRA["sink_recall_0p1m"]}
DESCRIPTIONS = {
    "a": "DGRR-Net vs calibrated SRTM and seven learned baselines (48 tests)",
    "b": "DGRR-Net vs six null surfaces (66 tests)",
    "c": "DGRR-Net vs conditioning variants and input ablations (32 tests)",
    "d": "Guided depth SR baselines vs calibrated SRTM (12 tests)",
}


def single(frame, model, index):
    x = frame[frame.model == model].set_index(KEYS).sort_index()
    if not (x.index.is_unique and x.index.equals(index)):
        raise ValueError(f"patch identities differ for {model}")
    return x


def seed_mean(frame, model, index, cols):
    stack = np.stack([
        single(frame[frame.run == f"{model}_seed{s}"], model, index)[cols].to_numpy(float)
        for s in SEEDS
    ])
    mean = np.where(np.isfinite(stack).all(axis=0), stack.mean(axis=0), np.nan)
    return pd.DataFrame(mean, index=index, columns=cols)


def family(label, control_name, control, comparators, metrics, roi, control_is_model_1=True):
    rows = []
    for name, other in comparators.items():
        for metric, (col, higher) in metrics.items():
            if control_is_model_1:
                stats = E.paired_effect(control[col], other[col], roi, higher)
                m1, m2 = control_name, name
            else:  # guided methods vs SRTM: positive favours the guided method
                stats = E.paired_effect(other[col], control[col], roi, higher)
                m1, m2 = name, control_name
            rows.append(dict(model_1=m1, model_2=m2, metric=metric, **stats))
    rows = E.adjust_family(rows, len(comparators) * len(metrics))
    out = pd.DataFrame(rows)
    out.insert(0, "family_description", DESCRIPTIONS[label])
    out.insert(0, "family", label)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--per-patch", required=True, type=Path,
                    help="results/per_patch_metrics_test.csv from the Zenodo deposit")
    ap.add_argument("--out", required=True, type=Path, help="output CSV")
    args = ap.parse_args()

    frame = pd.read_csv(args.per_patch, low_memory=False)
    frame = frame[frame.split == "test"]
    index = frame[frame.model == "calibrated_srtm"].set_index(KEYS).sort_index().index
    if len(index) != 25:
        raise ValueError("expected 25 test patches")
    roi = index.get_level_values("roi_id")

    cols = sorted({c for m in (NULL_METRICS, ABLATION_METRICS) for c, _ in m.values()})
    dgrr = seed_mean(frame, "dgrr_net", index, cols)
    singles = {n: single(frame, n, index) for n in LEARNED + OTHER + NULL}
    variants = {v: seed_mean(frame, v, index, cols) for v in VARIANTS}

    control = "dgrr_net_seed_averaged"
    parts = [
        family("a", control, dgrr, {n: singles[n] for n in LEARNED + OTHER}, PRIMARY, roi),
        family("b", control, dgrr, {n: singles[n] for n in NULL}, NULL_METRICS, roi),
        family("c", control, dgrr, variants, ABLATION_METRICS, roi),
        family("d", "calibrated_srtm", singles["calibrated_srtm"],
               {n: singles[n] for n in GUIDED}, PRIMARY, roi, control_is_model_1=False),
    ]
    out = pd.concat(parts, ignore_index=True).rename(columns={
        "better": "patches_model_1_better", "worse": "patches_model_1_worse",
        "ties": "patches_tied", "mean_effect": "mean_paired_difference",
        "ci_low": "ci95_low", "ci_high": "ci95_high"})
    order = ["family", "family_description", "model_1", "model_2", "metric", "n_total",
             "n_paired", "n_excluded", "patches_model_1_better", "patches_model_1_worse",
             "patches_tied", "p_raw", "rank_biserial", "mean_paired_difference", "ci95_low",
             "ci95_high", "p_holm", "family_size"]
    out = out[order]
    if len(out) != 158:
        raise RuntimeError(f"expected 158 tests, got {len(out)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"Wrote {len(out)} tests to {args.out}")


if __name__ == "__main__":
    main()
